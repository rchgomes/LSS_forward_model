"""Tomographic shear from density shells on disk, with the shells streamed and the loop resumable.

`maps.compute_lensing_fields` keeps kappa, gamma and the IA field of every shell in memory and
`lensing.make_WL_sample` integrates them over the n(z). At NSIDE 4096 that does not fit. Here the shells are
read one radial slab at a time (`shell_stream.NpySeqReader`), the GLASS multi-plane recurrence advances shell
by shell, and only the n(z)-weighted sums of each tomographic bin are kept:

    g_t(p) = sum_i n_ti w_ti(p) [gamma_i(p) + IA_i(p)]        ia_density_weighted = True
    g_t(p) = sum_i n_ti w_ti(p) gamma_i(p)                    ia_density_weighted = False
    a_t(p) = sum_i n_ti IA_i(p)                               ia_density_weighted = False
    d_t(p) = sum_i n_ti w_ti(p)

with the source-clustering weight w_ti = max(0, 1 + b_t delta_i). The shear of the sources of a pixel is
g_t / d_t (density-weighted IA: the IA term then contains b delta x tidal field, the density-weighting term
of TATT with b_TA = b), or g_t / d_t + a_t / sum_i n_ti (pure NLA: the IA term carries no density weighting;
source clustering still acts on the gravitational shear). The two are the same for b = 0.

NLA: IA_i = F_nla(z_i) x shear-like transform of the density contrast, as in `lensing.make_WL_sample`, with
the density averaged over a radial slab of `ia_slab_shells` shells. A single shell at high resolution has
delta of several hundred in places, where the linear relation gives |e_IA| >> 1; averaging radially lowers
delta without changing the angular resolution. The amplitude F_nla(z_i) stays per shell. The nearest
`ia_drop_first` shells get no IA and do not enter the slab mean.

Sign convention of the outputs: g1 = -Re(gamma), g2 = +Im(gamma) of `glass.lensing.from_convergence`.

Checkpoints: after every slab the sums and the state of `glass.lensing.MultiPlaneConvergence` are written to
one of two alternating slots, with a signature of everything the sums depend on. A later call with the same
signature continues after the last finished slab; the result is bit-identical to an uninterrupted run
(tests/test_streamed_lensing.py). The state is taken from the attributes of the GLASS object, so the test
has to pass again after a GLASS update.
"""
import json
import os
import shutil
import time

import glass
import glass.lensing
import numpy as np
import pyccl as ccl
from cosmology import Cosmology

from .maps import F_nla
from .shell_stream import NpySeqReader

SUMS = ('g1', 'g2', 'd', 'ia1', 'ia2')


def last_source_shell(ngal_glass):
    """Index of the last shell with a non-zero n(z) weight in any bin (-1 if none)."""
    has_src = np.any(np.asarray(ngal_glass) != 0.0, axis=0)
    return int(np.max(np.where(has_src)[0])) if has_src.any() else -1


def nla_shell_amplitudes(zeff_glass, cosmo_pyccl, Omega_m, A_IA, eta_IA, pivot_z0, drop_first=0):
    """F_nla of every shell (C1 rho_crit = 0.0134 convention of `maps.F_nla`), zero for the nearest
    DROP_FIRST shells."""
    rho_c1 = 5e-14 * ccl.physical_constants.RHO_CRITICAL
    IA_f = np.array([F_nla(z=z, om0=Omega_m, A_ia=A_IA, rho_c1=rho_c1, eta=eta_IA, z0=pivot_z0, cosmo=cosmo_pyccl)
                     for z in zeff_glass], dtype=np.float64)
    if drop_first > 0:
        IA_f[:drop_first] = 0.0
    return IA_f


# ---------------------------------------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------------------------------------

def _conv_state(conv):
    """State of the multi-plane object: arrays, plain numbers, and names of anything else."""
    arrs, scal, other = {}, {}, []
    for k, v in vars(conv).items():
        if isinstance(v, np.ndarray):
            arrs[k] = v
        elif v is None or isinstance(v, (bool, int, float, np.integer, np.floating)):
            scal[k] = None if v is None else (v.item() if isinstance(v, (np.integer, np.floating)) else v)
        else:
            other.append(k)
    return arrs, scal, other


def _slots(checkpoint_dir):
    return [os.path.join(checkpoint_dir, 'A'), os.path.join(checkpoint_dir, 'B')]


def save_checkpoint(slot_dir, next_slab, signature, sums, conv):
    """Write the sums and the lensing state to SLOT_DIR. meta.json is written last and marks the slot
    complete. Returns False (nothing usable written) if the lensing object holds state that cannot be saved."""
    arrs, scal, other = _conv_state(conv)
    if set(other) - {'cosmo'}:
        print(f'  checkpoint skipped: lensing object has unsaveable state {other}', flush=True)
        return False
    os.makedirs(slot_dir, exist_ok=True)
    meta_path = os.path.join(slot_dir, 'meta.json')
    if os.path.exists(meta_path):
        os.remove(meta_path)                       # slot is invalid until the new meta is written
    for name, arr in sums.items():
        np.save(os.path.join(slot_dir, f'{name}.npy'), arr)
    for k, v in arrs.items():
        np.save(os.path.join(slot_dir, f'conv_{k}.npy'), v)
    meta = {'next_slab': int(next_slab), 'signature': signature, 'sums': sorted(sums), 'conv_scalars': scal,
            'conv_arrays': {k: str(v.dtype) for k, v in arrs.items()}, 'time': time.time()}
    with open(meta_path + '.tmp', 'w') as fh:
        json.dump(meta, fh)
    os.replace(meta_path + '.tmp', meta_path)
    return True


def find_checkpoint(checkpoint_dir, signature):
    """(next_slab, slot_dir, meta) of the most advanced complete checkpoint with this signature, or None."""
    best = None
    for d in _slots(checkpoint_dir):
        mp = os.path.join(d, 'meta.json')
        if not os.path.exists(mp):
            continue
        try:
            with open(mp) as fh:
                meta = json.load(fh)
        except Exception:
            continue
        if meta.get('signature') != signature:
            print(f'  checkpoint in {d} belongs to a different configuration; ignored', flush=True)
            continue
        if best is None or meta['next_slab'] > best[0]:
            best = (meta['next_slab'], d, meta)
    return best


def clear_checkpoints(checkpoint_dir):
    if checkpoint_dir and os.path.isdir(checkpoint_dir):
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        print('checkpoints removed:', checkpoint_dir, flush=True)


# ---------------------------------------------------------------------------------------------------------
# accumulation
# ---------------------------------------------------------------------------------------------------------

def accumulate_wl_fields(density, shells, zeff_glass, ngal_glass, cosmo_bundle, sims_parameters, nside_maps, *,
                         ia_pivot_z0, ia_density_weighted, ia_slab_shells=1, ia_drop_first=0,
                         checkpoint_dir=None, signature=None, lmax=None):
    """n(z)-weighted shear sums of every tomographic bin from density shells on disk.

    Parameters
    ----------
    density : str or NpySeqReader
        2-D .npy of density-contrast shells, low to high redshift (`shell_stream.write_density_shells`).
    shells : list of glass.shells.RadialWindow
        Radial windows of the shells, same order.
    zeff_glass : array (nshell,)
        Effective redshift of each shell.
    ngal_glass : array (ntomo, nshell)
        n(z) weight of each shell.
    cosmo_bundle : dict
        'pars_camb' (lensing geometry) and 'cosmo_pyccl' (growth factor of the NLA amplitude).
    sims_parameters : dict
        Omega_m, A_IA, eta_IA and bias_sc (per bin).
    nside_maps : int
        NSIDE of the shells.
    ia_pivot_z0 : float
        Pivot of the NLA redshift dependence ((1 + z) / (1 + z0))**eta_IA.
    ia_density_weighted : bool
        True: the IA term is inside the source-clustering weighted sum. False: pure NLA (module docstring).
    ia_slab_shells : int
        Number of adjacent shells averaged for the IA tidal field.
    ia_drop_first : int
        Nearest shells without IA.
    checkpoint_dir : str or None
        Directory of the checkpoints; None disables them. It is not removed here: call clear_checkpoints
        once everything derived from the sums is safely written.
    signature : dict or None
        Caller's description of the inputs (density file, run, ...). It is combined with every argument that
        enters the sums; a checkpoint is used only if the combination is identical.
    lmax : int or None
        Band limit of the shear transforms; default 3 nside - 1.

    Returns
    -------
    dict
        'g1', 'g2', 'd': float32 arrays (ntomo, npix). 'ia1', 'ia2': the same for the pure-NLA IA sum, or
        None when ia_density_weighted. 'ia_norm': sum_i n_ti (ntomo,). 'last_source_shell': int.
    """
    own_reader = not isinstance(density, NpySeqReader)
    if own_reader:
        density = NpySeqReader(density)
    n_shells = len(density)
    ngal_glass = np.asarray(ngal_glass)
    n_tomo = len(ngal_glass)
    npix = 12 * nside_maps ** 2
    if density.n_cols != npix:
        raise ValueError(f"density shells have {density.n_cols} pixels, nside {nside_maps} has {npix}")
    if len(shells) != n_shells or ngal_glass.shape[1] != n_shells or len(zeff_glass) != n_shells:
        raise ValueError(f"{n_shells} density shells, {len(shells)} windows, {len(zeff_glass)} redshifts, "
                         f"{ngal_glass.shape[1]} n(z) weights")
    if ia_slab_shells < 1 or ia_drop_first < 0:
        raise ValueError("ia_slab_shells must be >= 1 and ia_drop_first >= 0")

    cosmo = Cosmology.from_camb(cosmo_bundle['pars_camb'])
    conv = glass.lensing.MultiPlaneConvergence(cosmo)

    lmax = nside_maps * 3 - 1 if lmax is None else int(lmax)
    bias = np.asarray(sims_parameters['bias_sc'], dtype=np.float32)
    if bias.shape != (n_tomo,):
        raise ValueError(f"bias_sc must have one value per bin ({n_tomo})")
    IA_f = nla_shell_amplitudes(zeff_glass, cosmo_bundle['cosmo_pyccl'], sims_parameters['Omega_m'],
                                sims_parameters['A_IA'], sims_parameters['eta_IA'], ia_pivot_z0, ia_drop_first)

    # Shells behind the last shell with sources are neither sources nor lenses of any source: not processed.
    has_src = np.any(ngal_glass != 0.0, axis=0)
    last_src = last_source_shell(ngal_glass)
    print(f'lensing: {n_shells} shells, last shell with source galaxies = row {last_src} '
          f'(z = {zeff_glass[last_src]:.3f}); {n_shells - 1 - last_src} trailing shell(s) skipped', flush=True)

    slab_starts = [s0 for s0 in range(0, n_shells, ia_slab_shells) if s0 <= last_src]
    names = SUMS[:3] if ia_density_weighted else SUMS

    full_signature = json.dumps({
        'caller': signature, 'n_shells': int(n_shells), 'nside': int(nside_maps), 'lmax': lmax,
        'ia_slab_shells': int(ia_slab_shells), 'ia_drop_first': int(ia_drop_first),
        'ia_density_weighted': bool(ia_density_weighted),
        'A_IA': float(sims_parameters['A_IA']), 'eta_IA': float(sims_parameters['eta_IA']),
        'z0': float(ia_pivot_z0), 'Omega_m': float(sims_parameters['Omega_m']),
        'bias': [float(x) for x in bias], 'ngal_sum': float(np.sum(ngal_glass)),
        'ngal_w': float(np.sum(ngal_glass * np.arange(1, ngal_glass.shape[1] + 1))),
        'zeff_sum': float(np.sum(zeff_glass)), 'last_src': last_src}, sort_keys=True)

    first_slab = 0
    ck = find_checkpoint(checkpoint_dir, full_signature) if checkpoint_dir else None
    if ck is not None:
        first_slab, slot, meta = ck
        t0 = time.time()
        sums = {name: np.load(os.path.join(slot, f'{name}.npy')) for name in names}
        for k, v in meta['conv_scalars'].items():
            setattr(conv, k, v)
        for k in meta['conv_arrays']:
            setattr(conv, k, np.load(os.path.join(slot, f'conv_{k}.npy')))
        print(f'RESUMING from checkpoint {slot}: {first_slab} of {len(slab_starts)} slabs already done '
              f'(loaded in {time.time() - t0:.0f}s)', flush=True)
    else:
        sums = {name: np.zeros((n_tomo, npix), dtype=np.float32) for name in names}
    g1_tot, g2_tot, d_tot = sums['g1'], sums['g2'], sums['d']

    for islab, s0 in enumerate(slab_starts):
        if islab < first_slab:
            continue
        t_slab = time.time()
        s1 = min(s0 + ia_slab_shells, n_shells)

        buf = [density.read_row(ss) for ss in range(s0, s1)]

        # IA tidal field of the slab (shells without IA do not enter the mean)
        ia_rows = [ss for ss in range(s0, s1) if ss >= ia_drop_first]
        if ia_rows and np.any(IA_f[s0:s1] != 0.0):
            slab = np.zeros(npix, dtype=np.float32)
            for ss in ia_rows:
                slab += buf[ss - s0]
            slab /= np.float32(len(ia_rows))
            ia = glass.lensing.from_convergence(slab - slab.mean(), lmax=lmax, shear=True)[0]
            ia1 = np.ascontiguousarray(ia.real, dtype=np.float32)
            ia2 = np.ascontiguousarray(ia.imag, dtype=np.float32)
            del ia, slab
        else:
            ia1 = ia2 = None

        if ia1 is not None and not ia_density_weighted:
            # pure NLA: sum_i n_ti F_i IA(slab), one coefficient per bin for the whole slab
            rows = [ss for ss in range(s0, s1) if ss <= last_src]
            for tomo in range(n_tomo):
                coef = np.float32(np.sum(ngal_glass[tomo, rows] * IA_f[rows]))
                if coef != 0.0:
                    sums['ia1'][tomo] -= coef * ia1
                    sums['ia2'][tomo] += coef * ia2

        for k, ss in enumerate(range(s0, s1)):
            if ss > last_src:
                buf[k] = None
                continue
            delta_i = buf[k]

            conv.add_window(delta_i, shells[ss])
            if not has_src[ss]:               # a lens plane with no sources in it: no shear needed
                buf[k] = None
                continue
            gamma = glass.lensing.from_convergence(conv.kappa, lmax=lmax, shear=True)[0]
            g1_s = -np.ascontiguousarray(gamma.real, dtype=np.float32)
            g2_s = np.ascontiguousarray(gamma.imag, dtype=np.float32)
            del gamma

            if ia_density_weighted and ia1 is not None and IA_f[ss] != 0.0:
                f = np.float32(IA_f[ss])
                g1_s -= ia1 * f
                g2_s += ia2 * f

            for tomo in range(n_tomo):
                w = np.float32(ngal_glass[tomo, ss])
                if w == 0.0:
                    continue
                clustering = np.maximum(np.float32(1.0) + bias[tomo] * delta_i, np.float32(0.0))
                g1_tot[tomo] += w * g1_s * clustering
                g2_tot[tomo] += w * g2_s * clustering
                d_tot[tomo] += w * clustering
                del clustering

            buf[k] = None
            del delta_i, g1_s, g2_s

        del buf, ia1, ia2
        t_done = time.time()
        msg = f'slab {islab + 1}/{len(slab_starts)} (rows {s0}-{s1 - 1}) done in {(t_done - t_slab) / 60:.1f} min'
        if checkpoint_dir:
            ok = save_checkpoint(_slots(checkpoint_dir)[islab % 2], islab + 1, full_signature, sums, conv)
            msg += f'; checkpoint {"written" if ok else "NOT written"} in {time.time() - t_done:.0f}s'
        print(msg, flush=True)

    if own_reader:
        density.close()
    used = slice(0, last_src + 1)
    return {'g1': g1_tot, 'g2': g2_tot, 'd': d_tot, 'ia1': sums.get('ia1'), 'ia2': sums.get('ia2'),
            'ia_norm': ngal_glass[:, used].sum(axis=1), 'last_source_shell': last_src}

#!/usr/bin/env python3
"""Theory xi+/xi- for the Roman CPIP DC2 cosmic-shear data vectors (pyccl + CAMB).

This is the model the regenerated data vectors were validated against. Conventions (each one was checked
against the mock generator; do not change one silently):

* data vector: dc2_layout.py; the model is averaged over each theta bin (area weighting);
* Omega_m in the truth table is TOTAL matter (cdm + baryons + massive neutrinos);
* nonlinear P(k): halofit (dark matter only; no baryon model);
* IA: NLA, A(z) = A1 ((1 + z) / (1 + z0))**eta1 with pivot z0 = 0.67 (config/run_settings.json);
* shear calibration: xi_ij *= (1 + m_i)(1 + m_j);
* photo-z: n_i(z) -> n_i(z - dz_i) (the mean redshift moves by +dz_i);
* optional HEALPix pixel window of the nside-4096 shear maps (Gaussian approximation
  W_ell = exp(-ell^2 Omega_pix / 24)), applied as C_ell W_ell^2. Without it the theory xi- is about 13%
  above the mocks at 2.9 arcmin and 5% above at 4 to 5 arcmin.

    python dc2_theory.py --truth /private/truth_table.json --nz data/DC2.nz --out /private/theory_vectors \\
           [--dv 1 2 3] [--no-pixwin] [--no-ia]

writes theory_DV{NN}_{pixwin|nopixwin}.npy (1080 numbers each). The truth table (format:
config/truth_table_TEMPLATE.json) and the theory vectors are the truth of a blind challenge: keep them
outside the repository.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dc2_layout as layout                                                                  # noqa: E402

NT = layout.N_TOMO
PAIRS = layout.PAIRS
EDGES = layout.THETA_EDGES                                 # arcmin
ELL = np.unique(np.concatenate([np.arange(2, 100), np.geomspace(100, 2e5, 400)]))
TH_FINE = np.geomspace(2.0, 260.0, 400)                    # arcmin
IA_PIVOT_Z0 = 0.67


def pixel_window(nside=4096):
    """Gaussian approximation of the HEALPix pixel window (amplitude, i.e. per map)."""
    a2 = 4 * np.pi / (12 * nside ** 2)                     # pixel area [sr]
    return lambda ell: np.exp(-0.5 * (a2 / 12.0) * ell ** 2)


def _bin_average(x):
    out = np.zeros(layout.N_THETA)
    for b in range(layout.N_THETA):
        t = np.geomspace(EDGES[b], EDGES[b + 1], 40)
        y = np.interp(np.log(t), np.log(TH_FINE), x)
        out[b] = np.trapezoid(y * t, t) / np.trapezoid(t, t)
    return out


def model(p, nz, ia=True, mbias=True, dzs=True, z0=IA_PIVOT_Z0, pixwin=None):
    """
    p   : one row of the truth table (keys Om, s8, ns, h, Ob, mnu, w0, wa, A1, eta1, m[8], dz[8])
    nz  : array (n_z, 9): column 0 = z, columns 1..8 = n_i(z)
    pixwin : None or a function of ell (see pixel_window)
    """
    import pyccl as ccl
    zz = nz[:, 0]
    kw = dict(Omega_b=p['Ob'], h=p['h'], sigma8=p['s8'], n_s=p['ns'], m_nu=p['mnu'], mass_split='equal',
              w0=p['w0'], wa=p['wa'], transfer_function='boltzmann_camb', matter_power_spectrum='halofit')
    # Omega_m is total matter: take the neutrino density CCL assigns to this m_nu and remove it from cdm
    onu = ccl.Cosmology(Omega_c=0.2, **kw)['Omega_nu_mass'] if p['mnu'] > 0 else 0.0
    cosmo = ccl.Cosmology(Omega_c=p['Om'] - p['Ob'] - onu, **kw)
    tracers = []
    for i in range(NT):
        d = p['dz'][i] if dzs else 0.0
        n = np.interp(zz - d, zz, nz[:, i + 1], left=0, right=0)
        A = p['A1'] * ((1 + zz) / (1 + z0)) ** p['eta1']
        tracers.append(ccl.WeakLensingTracer(cosmo, dndz=(zz, n),
                                             ia_bias=(zz, A) if (ia and p['A1'] != 0) else None))
    xp, xm = [], []
    for (i, j) in PAIRS:
        cl = ccl.angular_cl(cosmo, tracers[i], tracers[j], ELL)
        if pixwin is not None:
            cl = cl * pixwin(ELL) ** 2
        mf = (1 + p['m'][i]) * (1 + p['m'][j]) if mbias else 1.0
        xp.append(mf * _bin_average(ccl.correlation(cosmo, ell=ELL, C_ell=cl, theta=TH_FINE / 60.0, type='GG+', method='fftlog')))
        xm.append(mf * _bin_average(ccl.correlation(cosmo, ell=ELL, C_ell=cl, theta=TH_FINE / 60.0, type='GG-', method='fftlog')))
    return np.concatenate(xp + xm)


def ia_amplitude_in_bin(p, nz, tomo=0, z0=IA_PIVOT_Z0):
    """n(z)-weighted mean of A(z) in a tomographic bin."""
    zz = nz[:, 0]
    return np.trapezoid(p['A1'] * ((1 + zz) / (1 + z0)) ** p['eta1'] * nz[:, tomo + 1], zz) / np.trapezoid(nz[:, tomo + 1], zz)


def load_truth_table(path):
    """Rows of the private truth table, keyed by final data-vector number (str)."""
    from mock_config import assert_private_location
    assert_private_location(path, 'truth table')
    with open(path) as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith('_')}


def theory_name(dv, pixwin=True, ia=True):
    return f'theory_DV{dv:02d}_{"pixwin" if pixwin else "nopixwin"}{"" if ia else "_noIA"}.npy'


if __name__ == '__main__':
    from mock_config import assert_private_location
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--nz', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dv', type=int, nargs='*', help='final DV numbers (default: all)')
    ap.add_argument('--no-pixwin', action='store_true')
    ap.add_argument('--no-ia', action='store_true')
    a = ap.parse_args()
    assert_private_location(a.out, 'theory-vector directory')
    P = load_truth_table(a.truth)
    nz = np.loadtxt(a.nz)
    os.makedirs(a.out, exist_ok=True)
    for k in (a.dv or sorted(int(x) for x in P)):
        t = model(P[str(k)], nz, ia=not a.no_ia, pixwin=None if a.no_pixwin else pixel_window(4096))
        name = theory_name(k, pixwin=not a.no_pixwin, ia=not a.no_ia)
        np.save(os.path.join(a.out, name), t)
        print('wrote', name, flush=True)

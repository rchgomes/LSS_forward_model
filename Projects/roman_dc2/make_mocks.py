#!/usr/bin/env python3
"""Roman CPIP DC2 cosmic-shear mock of one configuration: full-sky shear maps and catalogues per tomographic bin.

    python make_mocks.py INDEX --mock-configs /private/mock_configs.json --site nersc/site.json --run-tag TAG

INDEX is a key of the private mock-configuration file (mock_config.py). Stages, each with its product:

1. density    density-contrast shells of the simulation, streamed to CACHE/SIM/delta_{nside}.npy
              (shared by all mocks of the simulation). Baryonified mocks: halo lightcone
              CACHE/SIM/halo_catalog.parquet and baryonified shells CACHE/SIM/delta_b_{nside}_mock{NNN}_{TAG}.npy.
2. lensing    multi-plane lensing and NLA, n(z)-weighted sums per bin (streamed_lensing). Checkpoint after
              every slab in CACHE/SIM/wl_ckpt_mock{NNN}_{TAG}: resubmit the same command to continue.
3. sample     per bin: sources drawn from the weighted density, shape noise, maps and catalogue
              OUTPUT/mock_{NNN}_bin{t}_nside{nside}_{TAG}.npy and ..._catalog_... (synthetic_sample).

The truth of the mock (cosmology read from the simulation, every nuisance value used, the settings, the shells
that were replaced) is written by this script to OUTPUT/truth_mock_{NNN}_{TAG}.json after stage 1 and before
the lensing. It is private, like the configuration.

Particle shells that do not exist are replaced by Gaussian fields, at the far end of the lightcone only. The
run stops if more than max_nz_weight_on_replacement_shells of the n(z) weight of a bin would sit on them: a
simulation whose lightcone was not written must not become a Gaussian mock unnoticed.

A product is reused only if its record (products.py) matches the configuration of this run. A product made
with another configuration, or without record, stops the run: move it away or use --overwrite.
--adopt density,halo_catalog accepts existing files of those two kinds as they are (they do not depend on
the mock configuration).
"""
import argparse
import gc
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import mock_config as mc                                                                    # noqa: E402
import products as pr                                                                       # noqa: E402

TRUTH_SCHEMA = 'roman_dc2.truth/1'
COSMOLOGY_KEYS = ('Omega_m', 'Omega_b', 'Omega_cdm', 'Omega_nu', 'h', 'sigma_8', 'As', 'n_s', 'w0', 'wa', 'm_nu')
ADOPTABLE = ('density', 'halo_catalog')


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def load_nz(path, n_tomo):
    """(z, n_i(z) array (n_tomo, nz)) from a .npy dict {'z_rebinned', 'nz_rebinned'} (file of the November
    2026 generator) or a text table with columns z, n_1 ... n_ntomo (DC2.nz)."""
    if os.fspath(path).endswith('.npy'):
        d = np.load(path, allow_pickle=True).item()
        z, nz = np.asarray(d['z_rebinned'], dtype=float), np.asarray(d['nz_rebinned'], dtype=float)
    else:
        t = np.loadtxt(path)
        z, nz = t[:, 0], t[:, 1:].T
    if nz.shape[0] < n_tomo or nz.shape[1] != z.size:
        raise ValueError(f"{path}: n(z) of shape {nz.shape} for z of size {z.size}, {n_tomo} bins expected")
    return z, nz[:n_tomo]


def density_key(paths, settings, shells_info, seed):
    return {'kind': 'density', 'simulation': os.path.realpath(paths.simulation), 'nside': paths.nside,
            'steps': [int(s) for s in shells_info['Step']], 'missing_shells': settings['missing_shells'],
            'seed': seed}


def stage_density(paths, settings, shells_info, shells, cosmo_bundle, seed, adopt=(), overwrite=False,
                  before_build=lambda: None):
    """Dark-matter density shells of the simulation. Returns (path, record). BEFORE_BUILD is called before
    anything is made (checks that should not cost a density file)."""
    from LSS_forward_model.shell_stream import NpySeqReader, write_density_shells
    key = density_key(paths, settings, shells_info, seed)
    os.makedirs(paths.cache, exist_ok=True)
    if pr.product_state(paths.density, key) == 'unrecorded' and 'density' in adopt:
        with NpySeqReader(paths.density) as r:
            if r.shape != (len(shells_info['Step']), 12 * paths.nside ** 2):
                raise ValueError(f"{paths.density} has shape {r.shape}: not the shells of this lightcone")
        from LSS_forward_model.maps import missing_shell_rows
        rows_missing = missing_shell_rows(paths.simulation, shells_info, 'any')
        log('adopting existing density file', paths.density)
        pr.write_sidecar(paths.density, key, adopted=True, n_shells=r.shape[0], rows_missing=rows_missing,
                         steps_missing=[int(shells_info['Step'][::-1][i]) for i in rows_missing])
    if not pr.require_reusable(paths.density, key, 'density file', overwrite):
        before_build()
        log('building density shells ->', paths.density)
        info = write_density_shells(shells_info, paths.simulation, paths.density, paths.nside, shells,
                                    cosmo_bundle['pars_camb'], seed=seed, missing=settings['missing_shells'])
        if info['min_delta'] is not None and info['min_delta'] < -1 - 1e-6:
            raise RuntimeError(f"density contrast below -1 ({info['min_delta']}) in {paths.density}")
        pr.write_sidecar(paths.density, key, adopted=False, **info)
    else:
        log('density file is current:', paths.density)
    return paths.density, pr.read_sidecar(paths.density)


def stage_baryons(paths, settings, cfg, site, shells_info, shells, sims_parameters, cosmo_bundle, seed,
                  adopt=(), overwrite=False, before_build=lambda: None):
    """Halo lightcone and baryonified density shells of a baryonified mock. Returns (path, record)."""
    from LSS_forward_model.halos import load_halo_catalog, save_halocatalog
    from LSS_forward_model.maps import load_or_save_updated_params
    from LSS_forward_model.shell_stream import write_baryonified_density_shells
    b = settings['baryons']
    values = mc.baryon_values_linear(cfg['baryons'])
    os.makedirs(paths.cache, exist_ok=True)

    halo_key = {'kind': 'halo_catalog', 'simulation': os.path.realpath(paths.simulation),
                'steps': [int(s) for s in shells_info['Step']], 'max_redshift': b['max_z_halo_catalog']}
    if pr.product_state(paths.halo_catalog, halo_key) == 'unrecorded' and 'halo_catalog' in adopt:
        log('adopting existing halo lightcone', paths.halo_catalog)
        pr.write_sidecar(paths.halo_catalog, halo_key, adopted=True)
    if not pr.require_reusable(paths.halo_catalog, halo_key, 'halo lightcone', overwrite):
        before_build()
        log('creating halo lightcone ->', paths.halo_catalog)
        if os.path.exists(paths.halo_catalog):
            os.remove(paths.halo_catalog)
        tmp = paths.halo_catalog + '.partial.parquet'
        save_halocatalog(shells_info, sims_parameters, max_redshift=b['max_z_halo_catalog'],
                         halo_snapshots_path=paths.simulation, catalog_path=tmp, include_ia_shapes=False)
        os.replace(tmp, paths.halo_catalog)
        pr.write_sidecar(paths.halo_catalog, halo_key, adopted=False)

    base_sha = pr.file_sha256(site['baryon_base_params'])
    key = {'kind': 'baryonified_density', 'density': density_key(paths, settings, shells_info, seed),
           'halo_catalog': pr.read_sidecar(paths.halo_catalog)['key_hash'], 'values_linear': values,
           'base_params_sha256': base_sha, 'log10_mass_cut': b['log10_mass_cut'], 'no_calib': b['no_calib']}
    if not pr.require_reusable(paths.baryon_density, key, 'baryonified density file', overwrite):
        before_build()
        log('baryonifying shells ->', paths.baryon_density)
        bpar, _ = load_or_save_updated_params(paths.cache + '/', site['baryon_base_params'], paths.baryon_params,
                                              values, overwrite=True)
        halos = load_halo_catalog(paths.halo_catalog, cosmo_bundle['colossus_params'], sims_parameters,
                                  b['log10_mass_cut'], no_calib=b['no_calib'])
        info = write_baryonified_density_shells(
            paths.simulation, sims_parameters, cosmo_bundle['cosmo_pyccl'], halos, bpar, paths.nside, shells_info,
            shells, cosmo_bundle['pars_camb'], paths.baryon_density, seed=seed, missing=settings['missing_shells'])
        if info['min_delta'] is not None and info['min_delta'] < -1 - 1e-6:
            raise RuntimeError(f"density contrast below -1 ({info['min_delta']}) in {paths.baryon_density}")
        pr.write_sidecar(paths.baryon_density, key, store_key=False, n_halos=int(len(halos['z'])), **info)
    else:
        log('baryonified density file is current:', paths.baryon_density)
    return paths.baryon_density, pr.read_sidecar(paths.baryon_density)


def replacement_weight(ngal_glass, rows_missing, settings, simulation):
    """Fraction of the n(z) weight of each bin on the Gaussian replacement shells ROWS_MISSING; raises if it
    exceeds the limit of the settings in any bin."""
    ngal_glass = np.asarray(ngal_glass)
    weight = (ngal_glass[:, list(rows_missing)].sum(1) / ngal_glass.sum(1)).tolist()
    limit = settings['max_nz_weight_on_replacement_shells']
    if max(weight) > limit + 1e-9:
        raise RuntimeError(
            f"{len(rows_missing)} of the {ngal_glass.shape[1]} shells of {simulation} have no particle file and "
            f"would be Gaussian fields; they carry up to {max(weight):.3g} of the n(z) weight of a bin (limit "
            f"max_nz_weight_on_replacement_shells = {limit}). Is the lightcone of this simulation complete?")
    return weight


def build_truth(index, cfg, settings, paths, sims_parameters, ngal_glass, zeff_glass, nz_sha256):
    """Everything that defines the mock, from what the code uses. Private."""
    from LSS_forward_model.streamed_lensing import last_source_shell
    baryons = cfg['baryons']
    return {
        'schema': TRUTH_SCHEMA, 'mock_index': int(index), 'sim_code': cfg['sim_code'],
        'path_simulation': paths.simulation, 'run_tag': paths.run_tag, 'nside_maps': paths.nside,
        'cosmology': {k: sims_parameters[k] for k in COSMOLOGY_KEYS if k in sims_parameters},
        'A_IA': cfg['A_IA'], 'eta_IA': cfg['eta_IA'], 'IA_pivot_z0': settings['ia']['pivot_z0'],
        'IA_slab_shells': settings['ia']['slab_shells'], 'IA_drop_first': settings['ia']['drop_first'],
        'ia_density_weighted': cfg['ia_density_weighted'],
        'm': list(cfg['m']), 'dz': list(cfg['dz']), 'bias_sc': list(settings['bias_sc']),
        'baryonified': baryons is not None,
        'baryons_as_configured': baryons,
        'baryon_values_linear_as_used': None if baryons is None else mc.baryon_values_linear(baryons),
        'baryon_max_z': settings['baryons']['max_z_halo_catalog'],
        'baryon_log10_mass_cut': settings['baryons']['log10_mass_cut'],
        'neff_total_arcmin2': settings['neff_total_arcmin2'], 'sigma_e_per_component': settings['sigma_e'],
        'seed_base': settings['seed_base'], 'nz_file_sha256': nz_sha256,
        'n_shells': int(len(zeff_glass)), 'last_source_shell': last_source_shell(ngal_glass),
        'z_last_source_shell': float(zeff_glass[last_source_shell(ngal_glass)]),
        'package_git_hash': pr.git_hash(),
    }


def run_key(index, cfg, settings, paths, nz_sha256, density_record):
    """What the lensing sums and the maps of this mock depend on."""
    return {'kind': 'mock', 'mock_index': int(index), 'config': cfg, 'settings': settings,
            'simulation': os.path.realpath(paths.simulation), 'run_tag': paths.run_tag,
            'nz_sha256': nz_sha256, 'density': density_record['key_hash']}


def stage_truth(paths, truth, key, overwrite=False):
    os.makedirs(paths.output_dir, exist_ok=True)
    truth = dict(truth, config_hash=pr.key_hash(key))
    if os.path.exists(paths.truth):
        import json
        with open(paths.truth) as fh:
            old = json.load(fh)
        if old.get('config_hash') != truth['config_hash'] and not overwrite:
            raise RuntimeError(f"{paths.truth} was written for a different configuration of mock {paths.label} "
                               f"with run tag {paths.run_tag}. Use another --run-tag, move the old products "
                               "away, or run with --overwrite.")
    pr.write_json_atomic(paths.truth, truth)
    log('truth written to', paths.truth)
    return truth


def stage_sample(paths, settings, cfg, index, key, fields, ngal_glass, overwrite=False):
    """Maps and catalogue of every bin. Each bin has its own seeds, so finished bins are skipped."""
    from LSS_forward_model.synthetic_sample import sample_WL_bin, sources_per_bin
    n_sources = sources_per_bin(ngal_glass, settings['neff_total_arcmin2'])
    pure_nla = fields['ia1'] is not None
    for tomo in range(len(ngal_glass)):
        t0 = time.time()
        bin_key = dict(key, tomo=tomo, do_catalog=settings['do_catalog'])
        out = paths.maps(tomo)
        if pr.require_reusable(out, bin_key, f'map file of bin {tomo}', overwrite):
            log(f'bin {tomo}: maps are current, skipping')
            continue
        seed_sequence, rotation_seed = mc.mock_seeds(settings['seed_base'], index, tomo)
        maps_sim, cats_sim, info = sample_WL_bin(
            fields['g1'][tomo], fields['g2'][tomo], fields['d'][tomo], paths.nside, n_sources[tomo],
            sigma_e=settings['sigma_e'], rng=np.random.default_rng(seed_sequence), rotation_seed=rotation_seed,
            m=cfg['m'][tomo],
            ia1_tot=fields['ia1'][tomo] if pure_nla else None, ia2_tot=fields['ia2'][tomo] if pure_nla else None,
            ia_norm=fields['ia_norm'][tomo] if pure_nla else None, do_catalog=settings['do_catalog'])
        if cats_sim is not None:
            pr.save_npy_atomic(paths.catalog(tomo), cats_sim)
        pr.save_npy_atomic(out, maps_sim)
        pr.write_sidecar(out, bin_key, store_key=False, tomo=tomo, mock_index=int(index), **info)
        log(f'bin {tomo}: {info["n_gal"]} sources, {100 * info["empty_fraction"]:.2f}% empty pixels, '
            f'saved {out} in {time.time() - t0:.0f}s')
        del maps_sim, cats_sim
        gc.collect()


def all_bins_current(paths, settings, key, n_tomo):
    return all(pr.product_state(paths.maps(t), dict(key, tomo=t, do_catalog=settings['do_catalog'])) == 'current'
               for t in range(n_tomo))


def generate_mock(index, cfg, settings, site, run_tag, sims_parameters, cosmo_bundle, shells_info, *,
                  checkpoint=True, adopt=(), overwrite=False, stages=('density', 'lensing', 'sample')):
    """All stages of one mock, given the simulation's parameters and shell table. Returns the RunPaths."""
    from LSS_forward_model.maps import apply_nz_shifts_and_build_shells
    from LSS_forward_model.streamed_lensing import accumulate_wl_fields, clear_checkpoints

    mc.validate_mock_config(index, cfg, settings['n_tomo'])
    paths = mc.RunPaths(site, settings, index, cfg['sim_code'], run_tag)
    log(f'mock {paths.label}, run tag {run_tag}, simulation {paths.simulation}')

    z, nz = load_nz(site['nz_file'], settings['n_tomo'])
    nz_sha256 = pr.file_sha256(site['nz_file'])
    nz_shifted, shells, steps, zeff_glass, ngal_glass = apply_nz_shifts_and_build_shells(
        z_rebinned=z, nz_all=nz, dz_values=cfg['dz'], shells_info=shells_info)

    def check_lightcone():                 # which shells would be replaced, and how much they matter
        from LSS_forward_model.maps import missing_shell_rows
        rows = missing_shell_rows(paths.simulation, shells_info, settings['missing_shells'])
        replacement_weight(ngal_glass, rows, settings, paths.simulation)

    seed = mc.simulation_seed(settings['seed_base'], cfg['sim_code'])
    if cfg['baryons'] is None:
        dens_path, record = stage_density(paths, settings, shells_info, shells, cosmo_bundle, seed, adopt, overwrite,
                                          before_build=check_lightcone)
    else:
        dens_path, record = stage_baryons(paths, settings, cfg, site, shells_info, shells, sims_parameters,
                                          cosmo_bundle, seed, adopt, overwrite, before_build=check_lightcone)
    # weight of each bin on the Gaussian shells of the density file that is used
    rows_missing = record.get('rows_missing') or []
    weight_on_replacements = replacement_weight(ngal_glass, rows_missing, settings, paths.simulation)
    if rows_missing:
        log(f'{len(rows_missing)} replacement shells; fraction of the n(z) weight on them per bin:',
            ' '.join(f'{w:.2e}' for w in weight_on_replacements))

    key = run_key(index, cfg, settings, paths, nz_sha256, record)
    truth = build_truth(index, cfg, settings, paths, sims_parameters, ngal_glass, zeff_glass, nz_sha256)
    truth.update(density_file=dens_path, rows_missing=rows_missing, nz_weight_on_replacement_shells=weight_on_replacements)
    stage_truth(paths, truth, key, overwrite)
    if 'lensing' not in stages and 'sample' not in stages:
        return paths

    if all_bins_current(paths, settings, key, settings['n_tomo']):
        log('all bins are current: nothing to do')
    else:
        params = dict(sims_parameters, A_IA=cfg['A_IA'], eta_IA=cfg['eta_IA'], bias_sc=settings['bias_sc'])
        fields = accumulate_wl_fields(
            dens_path, shells, zeff_glass, ngal_glass, cosmo_bundle, params, paths.nside,
            ia_pivot_z0=settings['ia']['pivot_z0'], ia_density_weighted=cfg['ia_density_weighted'],
            ia_slab_shells=settings['ia']['slab_shells'], ia_drop_first=settings['ia']['drop_first'],
            checkpoint_dir=paths.checkpoints if checkpoint else None, signature={'run': pr.key_hash(key)})
        del shells
        gc.collect()
        if 'sample' not in stages:
            return paths
        stage_sample(paths, settings, cfg, index, key, fields, ngal_glass, overwrite)
        del fields
        gc.collect()
    clear_checkpoints(paths.checkpoints)      # everything is written; the checkpoints are no longer needed
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('index', type=int, help='mock index: a key of the private mock-configuration file')
    ap.add_argument('--mock-configs', default=os.environ.get(mc.ENV_MOCK_CONFIGS),
                    help=f'PRIVATE mock-configuration JSON, outside the repository (or ${mc.ENV_MOCK_CONFIGS})')
    ap.add_argument('--site', required=True, help='site paths (nersc/site.json)')
    ap.add_argument('--settings', default=str(HERE / 'config' / 'run_settings.json'))
    ap.add_argument('--run-tag', required=True, help='tag in the name of everything this run writes')
    ap.add_argument('--stages', default='density,lensing,sample',
                    help='stop after a stage: "density" or "density,lensing" (default: all)')
    ap.add_argument('--no-checkpoint', action='store_true', help='no checkpoints in the lensing loop')
    ap.add_argument('--adopt', default='', help=f'accept existing files without record: {",".join(ADOPTABLE)}')
    ap.add_argument('--overwrite', action='store_true', help='remake products made with another configuration')
    args = ap.parse_args(argv)

    adopt = tuple(a for a in args.adopt.split(',') if a)
    stages = tuple(s for s in args.stages.split(',') if s)
    if set(adopt) - set(ADOPTABLE):
        ap.error(f'--adopt takes {",".join(ADOPTABLE)}')
    if set(stages) - {'density', 'lensing', 'sample'}:
        ap.error('--stages takes density, lensing, sample')

    settings = mc.load_settings(args.settings)
    site = mc.load_site(args.site)
    configs = mc.load_mock_configs(args.mock_configs, settings['n_tomo'])
    if args.index not in configs:
        sys.exit(f'mock index {args.index} is not in the mock-configuration file')
    cfg = configs[args.index]

    from LSS_forward_model.cosmology import read_sims_params, recover_shell_info
    path_simulation = mc.simulation_path(site, cfg['sim_code'])
    sims_parameters, cosmo_bundle = read_sims_params(path_simulation)
    shells_info = recover_shell_info(os.path.join(path_simulation, 'z_values.txt'), max_z=settings['max_z_lightcone'])

    t0 = time.time()
    generate_mock(args.index, cfg, settings, site, args.run_tag, sims_parameters, cosmo_bundle, shells_info,
                  checkpoint=not args.no_checkpoint, adopt=adopt, overwrite=args.overwrite, stages=stages)
    log(f'done with mock {args.index} in {(time.time() - t0) / 3600:.2f} h; '
        f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.1f} GB')


if __name__ == '__main__':
    main()

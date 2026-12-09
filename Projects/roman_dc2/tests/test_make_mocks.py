"""The mock driver on a synthetic simulation (nside 16, 12 shells, 2 bins).

* products, truth and records of a run; a second run does nothing; a deleted bin is remade identically;
* a changed configuration under the same run tag stops the run (the November 2026 generator skipped finished
  bins whatever the parameters were);
* products without record are refused; existing density files can be adopted;
* density-weighted IA and pure NLA differ with source clustering and agree without it;
* a missing far shell is replaced and recorded; a missing shell inside the lightcone stops the run, and so
  does a lightcone with too much of the n(z) weight on missing shells;
* a baryonified mock is redone when its baryon parameters change.
"""
import copy
import json
import os

import camb
import healpy as hp
import numpy as np
import pyccl as ccl
import pytest

import make_mocks as mm
import mock_config as mc
import products as pr
from LSS_forward_model import maps, streamed_lensing

NSIDE = 16
NPIX = hp.nside2npix(NSIDE)
STEPS = np.arange(1, 13)                                   # high to low redshift
Z_EDGES = np.linspace(1.2, 0.0, 13)
SHELLS_INFO = {'Step': STEPS, 'z_far': Z_EDGES[:-1], 'z_near': Z_EDGES[1:]}
SETTINGS = {'nside_maps': NSIDE, 'n_tomo': 2, 'max_z_lightcone': 1.2, 'neff_total_arcmin2': 2e-3,
            'sigma_e': 0.26, 'bias_sc': [1, 1], 'ia': {'pivot_z0': 0.67, 'slab_shells': 3, 'drop_first': 1},
            'baryons': {'max_z_halo_catalog': 1.5, 'log10_mass_cut': 13, 'no_calib': True},
            'missing_shells': 'high_z', 'max_nz_weight_on_replacement_shells': 0.05, 'seed_base': 7,
            'do_catalog': True,
            'footprint': {'expected_area_deg2': 2330.0, 'area_tolerance': 0.05}}
CFG = {'sim_code': 'U000', 'A_IA': 0.8, 'eta_IA': -0.5, 'm': [0.02, -0.01], 'dz': [0.0, 0.01],
       'ia_density_weighted': True, 'baryons': None}
SIMS_PARAMETERS = {'Omega_m': 0.295, 'Omega_b': 0.045, 'h': 0.7, 'sigma_8': 0.8, 'n_s': 0.96, 'w0': -1.0, 'wa': 0.0,
                   'm_nu': 0.0}


@pytest.fixture(scope='module')
def bundle():
    return {'pars_camb': camb.set_params(H0=70, ombh2=0.022, omch2=0.12, ns=0.96, As=2e-9),
            'cosmo_pyccl': ccl.Cosmology(Omega_c=0.25, Omega_b=0.045, h=0.7, sigma8=0.8, n_s=0.96),
            'colossus_params': {}}


@pytest.fixture
def site(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    sim = tmp_path / 'sims' / 'U000'
    sim.mkdir(parents=True)
    for s in STEPS:
        g = hp.synfast(2e-3 * (np.arange(3 * NSIDE) + 10.) ** -1.0, NSIDE)
        np.save(sim / f'run.{s:05d}.lightcone.npy', rng.poisson(30. * np.exp(g - np.var(g) / 2)).astype(float))
    z = np.linspace(0, 1.5, 61)
    nz = np.array([np.exp(-0.5 * ((z - 0.45) / 0.12) ** 2), np.exp(-0.5 * ((z - 0.8) / 0.12) ** 2)])
    np.savetxt(tmp_path / 'test.nz', np.column_stack([z, nz.T]))

    def fake_add_shells(camb_pars, nside_maps=1024, missing_shells=None, seed=None):
        r = np.random.default_rng(seed)
        return [0.01 * r.standard_normal(hp.nside2npix(nside_maps)) for _ in missing_shells]
    monkeypatch.setattr(maps, 'add_shells', fake_add_shells)
    np.random.seed(3)
    return {'simulation_path': str(tmp_path / 'sims' / '{sim_code}'), 'nz_file': str(tmp_path / 'test.nz'),
            'baryon_base_params': str(tmp_path / 'base_params.npy'), 'cache_dir': str(tmp_path / 'cache'),
            'output_dir': str(tmp_path / 'out'), 'twopoint_dir': str(tmp_path / 'xi'), 'footprint': 'unused'}


def generate(site, bundle, cfg=CFG, tag='t1', index=4, settings=SETTINGS, **kw):
    return mm.generate_mock(index, cfg, settings, site, tag, SIMS_PARAMETERS, bundle, SHELLS_INFO, **kw)


def load(path):
    return np.load(path, allow_pickle=True).item()


def test_products_truth_and_rerun(site, bundle, monkeypatch):
    paths = generate(site, bundle)
    for t in range(2):
        m, c = load(paths.maps(t)), load(paths.catalog(t))
        assert set(m) == {'g1_map', 'g2_map', 'e1', 'e2', 'e1n', 'e2n', 'n_gal'}
        assert all(v.shape == (NPIX,) for v in m.values()) and m['n_gal'].sum() == len(c['ra'])
        assert set(c) == {'ra', 'dec', 'e1', 'e2', 'w'}
        assert pr.read_sidecar(paths.maps(t)).keys() >= {'key_hash', 'tomo', 'n_gal', 'empty_fraction'}
        assert 'key' not in pr.read_sidecar(paths.maps(t))             # the key holds the configuration
    assert not os.path.exists(paths.checkpoints)
    assert not [f for f in os.listdir(paths.output_dir) if 'partial' in f]

    truth = json.load(open(paths.truth))
    assert truth['schema'] == mm.TRUTH_SCHEMA and truth['mock_index'] == 4 and truth['sim_code'] == 'U000'
    assert (truth['A_IA'], truth['eta_IA'], truth['m'], truth['dz']) == (0.8, -0.5, [0.02, -0.01], [0.0, 0.01])
    assert truth['ia_density_weighted'] is True and truth['baryonified'] is False
    assert (truth['IA_pivot_z0'], truth['IA_slab_shells'], truth['IA_drop_first']) == (0.67, 3, 1)
    assert truth['cosmology']['Omega_m'] == 0.295 and truth['rows_missing'] == []
    assert truth['nz_weight_on_replacement_shells'] == [0.0, 0.0] and truth['n_shells'] == 12

    # a second run finds everything current: no lensing, no sampling
    before = {t: load(paths.maps(t)) for t in range(2)}
    with monkeypatch.context() as mp:
        mp.setattr(streamed_lensing, 'accumulate_wl_fields', lambda *a, **k: pytest.fail('lensing was redone'))
        generate(site, bundle)
    # a lost bin is remade, bit-identical (each bin has its own seeds); the other bin is not touched
    os.remove(paths.maps(1))
    mtime = os.path.getmtime(paths.maps(0))
    generate(site, bundle)
    assert os.path.getmtime(paths.maps(0)) == mtime
    after = load(paths.maps(1))
    assert all(np.array_equal(after[k], before[1][k]) for k in after)


def test_changed_configuration_under_the_same_tag_stops(site, bundle):
    paths = generate(site, bundle)
    reference = load(paths.maps(0))
    changed = dict(CFG, A_IA=0.1)
    with pytest.raises(RuntimeError, match='different configuration'):
        generate(site, bundle, cfg=changed)
    with pytest.raises(RuntimeError, match='different configuration'):
        generate(site, bundle, settings=dict(SETTINGS, sigma_e=0.3))
    assert np.array_equal(load(paths.maps(0))['e1'], reference['e1'])
    other = generate(site, bundle, cfg=changed, tag='t2')              # another tag: a new set of products
    assert other.maps(0) != paths.maps(0) and not np.array_equal(load(other.maps(0))['g1_map'], reference['g1_map'])
    generate(site, bundle, cfg=changed, overwrite=True)                # or an explicit overwrite
    assert np.array_equal(load(paths.maps(0))['g1_map'], load(other.maps(0))['g1_map'])
    assert json.load(open(paths.truth))['A_IA'] == 0.1


def test_products_without_record_are_not_reused(site, bundle):
    paths = generate(site, bundle, stages=('density',))
    assert not os.path.exists(paths.maps(0)) and os.path.exists(paths.truth)
    os.remove(pr.sidecar_path(paths.density))
    with pytest.raises(RuntimeError, match='no record'):
        generate(site, bundle)
    paths = generate(site, bundle, adopt=('density',))
    assert pr.read_sidecar(paths.density)['adopted'] is True
    os.remove(pr.sidecar_path(paths.maps(0)))                          # e.g. a map of the old generator
    with pytest.raises(RuntimeError, match='no record'):
        generate(site, bundle)


def test_density_file_of_another_lightcone_is_not_adopted(site, bundle, tmp_path):
    paths = mc.RunPaths(site, SETTINGS, 4, 'U000', 't1')
    os.makedirs(paths.cache)
    np.save(paths.density, np.zeros((5, NPIX), np.float32))
    with pytest.raises(ValueError, match='not the shells'):
        generate(site, bundle, adopt=('density',))


def test_density_weighted_ia_and_pure_nla(site, bundle):
    weighted = load(generate(site, bundle, tag='w').maps(0))
    pure = load(generate(site, bundle, cfg=dict(CFG, ia_density_weighted=False), tag='p').maps(0))
    assert np.array_equal(weighted['n_gal'], pure['n_gal'])            # same sources
    assert np.array_equal(weighted['e1n'], pure['e1n'])                # same noise
    assert not np.allclose(weighted['g1_map'], pure['g1_map'], rtol=1e-3, atol=0)
    assert json.load(open(mc.RunPaths(site, SETTINGS, 4, 'U000', 'p').truth))['ia_density_weighted'] is False
    # without source clustering the two treatments are the same mock
    flat = dict(SETTINGS, bias_sc=[0, 0])
    weighted = load(generate(site, bundle, tag='w0', settings=flat).maps(0))
    pure = load(generate(site, bundle, cfg=dict(CFG, ia_density_weighted=False), tag='p0', settings=flat).maps(0))
    scale = np.abs(weighted['g1_map']).max()
    assert np.allclose(weighted['g1_map'], pure['g1_map'], rtol=0, atol=2e-5 * scale)
    assert np.allclose(weighted['g2_map'], pure['g2_map'], rtol=0, atol=2e-5 * scale)
    # no IA: the treatment does not matter either
    no_ia = dict(CFG, A_IA=0.0)
    a = load(generate(site, bundle, cfg=no_ia, tag='a').maps(1))
    b = load(generate(site, bundle, cfg=dict(no_ia, ia_density_weighted=False), tag='b').maps(1))
    assert np.allclose(a['g1_map'], b['g1_map'], rtol=0, atol=2e-5 * np.abs(a['g1_map']).max())


def test_shear_bias_multiplies_the_signal(site, bundle):
    a = load(generate(site, bundle, tag='m0', cfg=dict(CFG, m=[0.0, 0.0])).maps(0))
    b = load(generate(site, bundle, tag='m1', cfg=dict(CFG, m=[0.1, 0.0])).maps(0))
    assert np.allclose(b['g1_map'], 1.1 * a['g1_map'], rtol=1e-6, atol=0)
    assert np.allclose(b['e1'] - b['g1_map'], a['e1'] - a['g1_map'], rtol=0, atol=1e-7)


def test_missing_shells(site, bundle):
    sim = mc.simulation_path(site, 'U000')
    os.remove(os.path.join(sim, 'run.00001.lightcone.npy'))            # the highest redshift: last row
    paths = generate(site, bundle, stages=('density',))
    truth = json.load(open(paths.truth))
    assert truth['rows_missing'] == [11] and len(truth['nz_weight_on_replacement_shells']) == 2
    low, high = truth['nz_weight_on_replacement_shells']          # the far bin has more weight out there
    assert 0 < low < high < 0.05
    record = pr.read_sidecar(paths.density)
    assert record['steps_missing'] == [1] and record['n_shells'] == 12 and record['min_delta'] >= -1
    # a lightcone that was not written must not become a Gaussian mock: the far half of the shells is missing
    for step in range(2, 7):
        os.rename(os.path.join(sim, f'run.{step:05d}.lightcone.npy'), os.path.join(sim, f'hidden.{step}.npy'))
    site3 = dict(site, cache_dir=site['cache_dir'] + '3')
    with pytest.raises(RuntimeError, match='max_nz_weight_on_replacement_shells'):
        generate(site3, bundle, tag='t3', stages=('density',))
    assert not os.path.exists(mc.RunPaths(site3, SETTINGS, 4, 'U000', 't3').density)      # nothing was built
    for step in range(2, 7):
        os.rename(os.path.join(sim, f'hidden.{step}.npy'), os.path.join(sim, f'run.{step:05d}.lightcone.npy'))
    # a shell missing inside the lightcone stops the run whatever its weight
    os.remove(os.path.join(sim, 'run.00006.lightcone.npy'))
    site2 = dict(site, cache_dir=site['cache_dir'] + '2')
    with pytest.raises(FileNotFoundError, match='inside the lightcone'):
        generate(site2, bundle, stages=('density',))
    assert not os.path.exists(mc.RunPaths(site2, SETTINGS, 4, 'U000', 't1').density)


def test_baryonified_mock_is_redone_when_its_parameters_change(site, bundle, monkeypatch):
    """Staging of the baryon branch, with the halo and BaryonForge steps replaced by stand-ins."""
    import LSS_forward_model.halos as halos
    import LSS_forward_model.shell_stream as shell_stream
    calls = {'halo': 0, 'baryonify': []}

    def save_halocatalog(shells_info, sims_parameters, max_redshift, halo_snapshots_path, catalog_path, **kw):
        calls['halo'] += 1
        open(catalog_path, 'w').write('halos')

    def write_baryonified(path_simulation, sims_parameters, cosmo_pyccl, halo_cat, bpar, nside_maps, shells_info,
                          shells, camb_pars, path_output, seed=None, missing='high_z'):
        calls['baryonify'].append((bpar['M_c'], bpar['theta_ej'], bpar['eta']))
        with shell_stream.NpySeqWriter(path_output, len(shells), 12 * nside_maps ** 2) as w:
            for i in range(len(shells)):
                w.write_row(np.full(12 * nside_maps ** 2, 1e-3 * i * np.log10(bpar['M_c']), np.float32))
        return {'n_shells': len(shells), 'rows_missing': [], 'steps_missing': [], 'min_delta': 0.0}

    monkeypatch.setattr(halos, 'save_halocatalog', save_halocatalog)
    monkeypatch.setattr(halos, 'load_halo_catalog', lambda *a, **k: {'z': np.zeros(5)})
    monkeypatch.setattr(shell_stream, 'write_baryonified_density_shells', write_baryonified)
    np.save(site['baryon_base_params'], {'M_c': 1e13, 'theta_ej': 3.0, 'eta': 0.2, 'mu_beta': 1.0})

    cfg = dict(CFG, baryons={'log10_M_c': 14.0, 'theta_ej': 5.0, 'log10_eta': -1.0})
    paths = generate(site, bundle, cfg=cfg, stages=('density',))
    assert calls['baryonify'] == [(1e14, 5.0, 0.1)] and calls['halo'] == 1      # linear values reach BaryonForge
    truth = json.load(open(paths.truth))
    assert truth['baryonified'] and truth['baryon_values_linear_as_used'] == {'M_c': 1e14, 'theta_ej': 5.0, 'eta': 0.1}
    assert truth['baryons_as_configured'] == cfg['baryons'] and truth['density_file'] == paths.baryon_density
    generate(site, bundle, cfg=cfg, stages=('density',))
    assert len(calls['baryonify']) == 1 and calls['halo'] == 1                   # current: nothing redone

    cfg2 = copy.deepcopy(cfg)
    cfg2['baryons']['log10_M_c'] = 13.5
    with pytest.raises(RuntimeError, match='different configuration'):           # same tag, other parameters
        generate(site, bundle, cfg=cfg2, stages=('density',))
    paths2 = generate(site, bundle, cfg=cfg2, tag='t2', stages=('density',))
    assert calls['baryonify'][-1][0] == pytest.approx(10 ** 13.5) and calls['halo'] == 1   # halo lightcone shared
    assert paths2.baryon_density != paths.baryon_density
    saved = np.load(os.path.join(paths2.cache, paths2.baryon_params), allow_pickle=True)
    assert saved[0]['M_c'] == pytest.approx(10 ** 13.5) and saved[0]['mu_beta'] == 1.0

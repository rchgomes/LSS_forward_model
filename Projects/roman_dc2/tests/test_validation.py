"""Theory, validation table, IA fit and the tools around them, on fake values."""
import json

import numpy as np
import pytest

import compare_truth
import compute_covariance
import dc2_layout as layout
import dc2_theory as th
import fit_ia_amplitude as fit_ia
import products as pr
import validate_dv as v

PROJECT = pr.REPOSITORY / 'Projects' / 'roman_dc2'


@pytest.fixture(scope='module')
def fake():
    """Template truth row (fake values), the DC2 n(z) and its theory vector."""
    table = json.loads((PROJECT / 'config' / 'truth_table_TEMPLATE.json').read_text())
    nz = np.loadtxt(PROJECT / 'data' / 'DC2.nz')
    return table['1'], nz, th.model(table['1'], nz)


def test_nz_file():
    nz = np.loadtxt(PROJECT / 'data' / 'DC2.nz')
    assert nz.shape == (62, 9) and nz[0, 0] == 0 and nz[-1, 0] == pytest.approx(3.05)
    mean_z = [np.trapezoid(nz[:, 0] * nz[:, i], nz[:, 0]) / np.trapezoid(nz[:, i], nz[:, 0]) for i in range(1, 9)]
    assert np.allclose(mean_z, [0.347, 0.601, 0.814, 0.982, 1.151, 1.301, 1.501, 2.099], atol=2e-3)
    assert pr.file_sha256(PROJECT / 'data' / 'DC2.nz') == \
        json.loads((PROJECT / 'config' / 'large_inputs.json').read_text())['nz']['sha256']


def test_theory_conventions(fake):
    row, nz, t0 = fake
    assert t0.shape == (1080,) and np.all(t0[:540] > 0) and np.all(np.isfinite(t0))
    # shear calibration: xi_ij (1 + m_i)(1 + m_j)
    m = [0.1, 0, 0, 0, 0, 0, 0, -0.05]
    tm = th.model(dict(row, m=m), nz)
    factor = np.repeat([(1 + m[i]) * (1 + m[j]) for (i, j) in layout.PAIRS], 15)
    assert np.allclose(tm, np.tile(factor, 2) * t0, rtol=1e-10)
    # photo-z: positive dz moves the bin to higher redshift, so its lensing signal grows
    tz = th.model(dict(row, dz=[0, 0, 0, 0.05, 0, 0, 0, 0]), nz)
    k33 = 15 * layout.PAIRS.index((3, 3))
    assert np.all(tz[k33:k33 + 15] > t0[k33:k33 + 15]) and np.allclose(tz[:15], t0[:15], rtol=1e-10)
    # NLA with positive amplitude: GI lowers the cross-correlation of a low with a high bin
    ta = th.model(dict(row, A1=1.0), nz)
    k07 = 15 * layout.PAIRS.index((0, 7))
    assert np.all(ta[k07:k07 + 15] < t0[k07:k07 + 15])
    assert th.ia_amplitude_in_bin(dict(row, A1=2.0, eta1=0.0), nz) == pytest.approx(2.0)
    # pixel window: lowers xi- at the smallest separations by more than ten per cent, nothing at degrees
    tw = th.model(row, nz, pixwin=th.pixel_window(4096))
    k77 = 540 + 15 * layout.PAIRS.index((7, 7))
    assert 0.80 < tw[k77] / t0[k77] < 0.92 and tw[k77 + 14] / t0[k77 + 14] == pytest.approx(1, abs=2e-3)
    assert th.theory_name(3) == 'theory_DV03_pixwin.npy' and th.theory_name(3, pixwin=False) == 'theory_DV03_nopixwin.npy'


def test_validation_table(fake):
    _, _, t = fake
    rng = np.random.default_rng(0)
    C = np.diag((0.05 * np.abs(t)) ** 2)
    out = v.validate(t, t, C)
    assert out['amp'] == 1.0 and out['chi2_all_1080'] == 0 and out['xim_ratio_4_12arcmin_bins4to8'] == 1.0
    assert v.validate(1.05 * t, t, C)['amp'] == pytest.approx(1.05)
    noisy = t + rng.multivariate_normal(np.zeros(1080), C)
    out = v.validate(noisy, t, C, n_real=10 ** 9)
    assert 900 < out['chi2_all_1080'] < 1270 and 350 < out['chi2_448'] < 550
    assert all(0.8 < out[k] < 1.2 for k in ('scatter_4_10', 'scatter_13_40', 'scatter_55_131'))
    # a vector with too little noise (e.g. measured over the whole sky) shows in the scatter
    quiet = t + 0.3 * (noisy - t)
    assert v.validate(quiet, t, C)['scatter_13_40'] == pytest.approx(0.3, abs=0.05)
    assert v.hartlap(448, 4560) == pytest.approx((4560 - 448 - 2) / 4559)
    assert v.chi2(C, noisy, t, np.arange(1080), 4560) == pytest.approx(
        v.hartlap(1080, 4560) * np.sum(((noisy - t) / (0.05 * np.abs(t))) ** 2))


def test_ia_fit_recovers_amplitudes():
    rng = np.random.default_rng(1)
    t0 = 1 + rng.random(1080)
    g, q = 0.2 * rng.normal(size=1080), 0.05 * rng.random(1080)
    C = np.diag(np.full(1080, 1e-4))
    d = 1.03 * t0 - 0.6 * g + 0.36 * q
    for idx in fit_ia.scale_cuts().values():
        r = fit_ia.fit(d, C, t0, g, q, idx)
        assert r['A1'] == pytest.approx(-0.6, abs=0.006) and r['amplitude'] == pytest.approx(1.03, abs=1e-3)
        assert r['A1_low'] - 1e-9 <= -0.6 <= r['A1_high'] + 1e-9
    assert [len(i) for i in fit_ia.scale_cuts().values()] == [1080, 1000, 968, 840, 448]


def test_ia_templates_reproduce_the_model_at_another_amplitude(fake):
    """xi is quadratic in A1; the three evaluations agree with a fourth to the numerical accuracy of the
    theory code (a few 1e-3 at worst, 6e-5 in the median)."""
    row, nz, _ = fake
    t0, g, q, t_truth = fit_ia.ia_templates(dict(row, A1=0.4, eta1=-1.0), nz, None)
    direct = th.model(dict(row, A1=-0.9, eta1=-1.0), nz)
    assert np.allclose(t0 - 0.9 * g + 0.81 * q, direct, rtol=5e-3, atol=0)
    assert np.allclose(t_truth, t0 + 0.4 * g + 0.16 * q, rtol=1e-9)


def test_covariance_from_realizations(tmp_path):
    rng = np.random.default_rng(2)
    sims, versions, rotations = range(10, 14), range(2), range(3)
    theta = layout.THETA * np.pi / 180 / 60
    for path in compute_covariance.expected_files(str(tmp_path), sims, versions, rotations)[:-1]:
        np.save(path, {layout.pair_key(i, j): {'theta_mean': theta, 'xi_plus': rng.normal(1, 0.1, 15),
                                               'xi_minus': rng.normal(2, 0.2, 15)} for (i, j) in layout.PAIRS})
    paths = compute_covariance.expected_files(str(tmp_path), sims, versions, rotations)
    assert paths[0].endswith('xipm_sim0010_v0_rot0.npy') and len(paths) == 24
    data, th_mean, missing = compute_covariance.load_realizations(paths)
    assert data.shape == (23, 1080) and len(missing) == 1 and np.allclose(th_mean, theta)
    cov = np.cov(data, rowvar=False, ddof=1)
    compute_covariance.write_covariance(tmp_path / 'cov.dat', cov, th_mean, 23)
    rows = np.loadtxt(tmp_path / 'cov.dat')
    assert rows.shape == (1080 * 1081 // 2, 9) and tuple(rows[541, :2]) == (0, 541)
    assert tuple(rows[15 * 8 + 3, 4:8]) == (0, 0, 1, 1)                    # element (0, 123): pairs (0,0) x (1,1)
    assert np.allclose(v.load_cov(str(tmp_path / 'cov.dat')), cov, rtol=1e-6, atol=1e-12)


def test_truth_table_is_compared_with_the_generator(fake):
    row, _, _ = fake
    truth = {'sim_code': 'U000', 'A_IA': 0.0, 'eta_IA': 0.0, 'm': [0.0] * 8, 'dz': [0.0] * 8,
             'cosmology': {'Omega_m': 0.3, 'sigma_8': 0.8, 'n_s': 0.96, 'h': 0.7, 'Omega_b': 0.045, 'm_nu': 0.06,
                           'w0': -1.0, 'wa': 0.0},
             'baryons_as_configured': None}
    assert compare_truth.differences(row, truth) == []
    wrong = dict(truth, cosmology=dict(truth['cosmology'], sigma_8=0.83, h=0.68), A_IA=0.2,
                 baryons_as_configured={'log10_M_c': 14.0, 'theta_ej': 5.0, 'log10_eta': -1.0})
    assert compare_truth.differences(row, wrong) == ['s8', 'h', 'A1', 'bary']
    bary = dict(row, bary=[14.0, 5.0, -1.0])
    assert compare_truth.differences(bary, wrong) == ['s8', 'h', 'A1']

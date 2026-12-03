"""Measurement guards: footprint from the valid pixels, area check, zero weight for empty pixels, shear sign."""
import healpy as hp
import numpy as np
import pytest

import dc2_layout as layout

hsp = pytest.importorskip('healsparse')
treecorr = pytest.importorskip('treecorr')
import measure_2pcf as m2                                                                    # noqa: E402

NSIDE = 32


def disc_footprint(path, nside, radius_deg=25.0, dtype=np.bool_):
    pix = hp.query_disc(nside, hp.ang2vec(np.radians(70.), np.radians(40.)), np.radians(radius_deg), nest=True)
    m = hsp.HealSparseMap.make_empty(4, nside, dtype=dtype)
    m.update_values_pix(pix, np.ones(pix.size, dtype=dtype))
    m.write(str(path), clobber=True)
    return pix


def test_mask_is_the_set_of_valid_pixels(tmp_path):
    pix = disc_footprint(tmp_path / 'f.hsp', NSIDE)
    mask = m2.load_footprint_mask(str(tmp_path / 'f.hsp'), NSIDE)
    assert mask.dtype == bool and mask.sum() == pix.size < mask.size         # not the whole sky
    assert np.array_equal(np.sort(hp.ring2nest(NSIDE, np.where(mask)[0])), np.sort(pix))


def test_mask_from_another_resolution_and_from_a_numeric_map(tmp_path):
    reference = m2.load_footprint_mask(str(tmp_path / 'a.hsp'), NSIDE) if disc_footprint(tmp_path / 'a.hsp', NSIDE).size else None
    disc_footprint(tmp_path / 'lo.hsp', NSIDE // 2)
    up = m2.load_footprint_mask(str(tmp_path / 'lo.hsp'), NSIDE)
    disc_footprint(tmp_path / 'hi.hsp', NSIDE * 2)
    down = m2.load_footprint_mask(str(tmp_path / 'hi.hsp'), NSIDE)
    for other in (up, down):
        assert abs(other.sum() / reference.sum() - 1) < 0.1 and (other & reference).sum() > 0.9 * reference.sum()
    pix = disc_footprint(tmp_path / 'num.hsp', NSIDE, dtype=np.float64)
    numeric = hsp.HealSparseMap.read(str(tmp_path / 'num.hsp'))
    numeric.update_values_pix(pix[:10], np.zeros(10))                        # set, but outside the footprint
    numeric.write(str(tmp_path / 'num.hsp'), clobber=True)
    assert m2.load_footprint_mask(str(tmp_path / 'num.hsp'), NSIDE).sum() == pix.size - 10


def test_area_guard():
    mask = np.zeros(hp.nside2npix(NSIDE), bool)
    mask[:int(2330.0 / m2.FULL_SKY_DEG2 * mask.size)] = True
    assert m2.check_area(mask, 2330.0, 0.05) == pytest.approx(2330.0, rel=0.01)
    with pytest.raises(ValueError, match='footprint area'):
        m2.check_area(np.ones_like(mask), 2330.0, 0.05)                      # the whole sky is not a footprint
    assert m2.check_area(np.ones_like(mask), 2330.0, 0.05, allow_mismatch=True) == pytest.approx(41253, rel=1e-3)


def test_empty_pixels_get_zero_weight():
    npix = hp.nside2npix(NSIDE)
    rng = np.random.default_rng(0)
    n_gal = rng.poisson(0.7, npix).astype(np.float32)
    e1 = np.where(n_gal > 0, rng.normal(size=npix), 0.0)
    e2 = np.where(n_gal > 0, rng.normal(size=npix), 0.0)
    foot = np.arange(1000, 3000)
    g1, g2, w, info = m2.footprint_fields({'e1': e1, 'e2': e2, 'n_gal': n_gal}, 0, foot)
    assert np.array_equal(w, n_gal[foot]) and info['weight_kind'] == 'n_gal counts'
    assert info['f_empty'] == pytest.approx(np.mean(n_gal[foot] == 0))
    # files of the old generator: no count map
    g1, g2, w, info = m2.footprint_fields({'e1': e1, 'e2': e2, 'var_': n_gal * 0.07}, 0, foot)
    assert np.array_equal(w, (n_gal[foot] > 0).astype(float))
    g1, g2, w, info = m2.footprint_fields({'e1': e1, 'e2': e2}, 0, foot)
    assert np.array_equal(w, (n_gal[foot] > 0).astype(float))
    # invalid values never carry weight
    bad = e1.copy()
    bad[foot[:5]] = np.nan
    g1, g2, w, info = m2.footprint_fields({'e1': bad, 'e2': e2, 'n_gal': np.ones(npix)}, 0, foot)
    assert info['n_bad'] == 5 and np.all(w[:5] == 0) and np.all(g1[:5] == 0)
    assert m2.footprint_fields({'e1': e1, 'e2': e2, 'n_gal': np.zeros(npix)}, 0, foot) is None
    with pytest.raises(KeyError):
        m2.footprint_fields({'e1': e1}, 0, foot)


def test_binning_is_the_layout_of_the_data_vector():
    gg = treecorr.GGCorrelation(**m2.treecorr_kwargs())
    edges = np.exp(gg.logr - 0.5 * gg.bin_size), np.exp(gg.logr + 0.5 * gg.bin_size)
    assert np.allclose(edges[0] / m2.ARCMIN, layout.THETA_EDGES[:-1]) and np.allclose(edges[1] / m2.ARCMIN, layout.THETA_EDGES[1:])
    assert gg.bin_slop == pytest.approx(0.1)


def e_mode_maps(nside, seed):
    """Shear maps of the generator's convention (g1 = -Re gamma, g2 = Im gamma of GLASS) for a Gaussian
    convergence with a known spectrum; returns (g1, g2, ell, C_ell of the shear E mode)."""
    import glass.lensing
    lmax = 2 * nside
    ell = np.arange(lmax + 1)
    cl_kappa = np.zeros(lmax + 1)
    cl_kappa[2:] = 1e-7 * (ell[2:] / 80.) ** -1.2 * np.exp(-(ell[2:] / (0.6 * nside)) ** 2)
    np.random.seed(seed)
    kappa = hp.synfast(cl_kappa, nside, lmax=lmax)
    gamma = glass.lensing.from_convergence(kappa, lmax=lmax, shear=True)[0]
    factor = np.zeros(lmax + 1)
    factor[2:] = (ell[2:] + 2.) * (ell[2:] - 1.) / (ell[2:] * (ell[2:] + 1.))
    return -gamma.real, gamma.imag, ell, cl_kappa * factor


def test_shear_sign_convention_and_weights_recover_xi_plus_and_xi_minus(tmp_path):
    """The maps of the generator, measured as the script does, give xi+ and xi- of the input spectrum: a flip
    of g2 would exchange E and B and change xi-; empty pixels with weight would dilute both."""
    from scipy.special import jv
    nside = 128
    npix = hp.nside2npix(nside)
    g1, g2, ell, cl_e = e_mode_maps(nside, seed=11)
    rng = np.random.default_rng(2)
    files = []
    for t in range(layout.N_TOMO):
        n_gal = (rng.random(npix) > 0.3).astype(np.float32)             # 30% of the pixels are empty
        path = tmp_path / f'mock_bin{t}.npy'
        np.save(path, {'e1': g1 * n_gal, 'e2': g2 * n_gal, 'n_gal': n_gal})
        files.append(str(path))
    mask = np.zeros(npix, bool)
    mask[hp.query_disc(nside, hp.ang2vec(np.radians(60.), np.radians(30.)), np.radians(50.))] = True
    results = m2.measure_mock(files, mask, str(tmp_path / 'xi' / 'xipm_test'), meta={'mock_index': 0})
    dv = layout.read_modelvector(tmp_path / 'xi' / 'xipm_test.modelvector')
    assert len(results) == 36

    k = slice(11, 15)                                                    # 71.9' to 172.8': above the pixel scale
    x = np.outer(np.radians(layout.THETA[k] / 60.), ell + 0.5)
    xip = (jv(0, x) * (2 * ell + 1) / (4 * np.pi) * cl_e).sum(1)         # flat sky: better than 1% here
    xim = (jv(4, x) * (2 * ell + 1) / (4 * np.pi) * cl_e).sum(1)
    measured_p = dv[:540].reshape(36, 15)[:, k]
    measured_m = dv[540:].reshape(36, 15)[:, k]
    assert np.allclose(measured_p, measured_p[0], rtol=0.05)              # every pair holds the same field
    assert np.allclose(measured_p.mean(0), xip, rtol=0.15)                # one realization on a fifth of the sky
    assert np.allclose(measured_m.mean(0), xim, rtol=0.25, atol=0.03 * xip.max())
    assert np.all(np.sign(measured_m.mean(0)) == np.sign(xim))

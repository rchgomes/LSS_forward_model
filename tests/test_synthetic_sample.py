"""Synthetic source sample (synthetic_sample.sample_WL_bin).

* the number of sources per bin follows the n(z) weights; the count map holds all of them;
* positions follow the weighted density and avoid pixels where it is zero;
* maps are the pixel means of the catalogue, 0 in empty pixels, and the signal carries 1 + m in both;
* shape noise has the requested dispersion (within the sampling error of 2900 pixels); e1n/e2n are independent of the noise in e1/e2;
* the same seeds give the same sample;
* pure NLA adds ia / ia_norm to the shear of every source.
"""
import healpy as hp
import numpy as np
import pytest

from LSS_forward_model.synthetic_sample import FULL_SKY_ARCMIN2, sample_WL_bin, sources_per_bin

NSIDE = 16
NPIX = hp.nside2npix(NSIDE)


@pytest.fixture(scope="module")
def sums():
    rng = np.random.default_rng(1)
    d = rng.uniform(0.2, 2.0, NPIX).astype(np.float32)
    d[:200] = 0.0                                             # no sources can fall here
    g1 = (rng.normal(0, 0.02, NPIX) * d).astype(np.float32)
    g2 = (rng.normal(0, 0.02, NPIX) * d).astype(np.float32)
    return g1, g2, d


def sample(sums, n_gal=40000, seed=3, **kw):
    kw.setdefault("sigma_e", 0.26)
    return sample_WL_bin(*sums, NSIDE, n_gal, rng=np.random.default_rng([seed, 1, 0]), rotation_seed=seed + 7,
                         do_catalog=True, **kw)


def test_sources_per_bin():
    ngal = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 2.0]])       # bin 1 holds three times the weight of bin 0
    n = sources_per_bin(ngal, 2e-5)
    assert n == [int(2e-5 * FULL_SKY_ARCMIN2 * 0.25), int(2e-5 * FULL_SKY_ARCMIN2 * 0.75)]


def test_counts_and_positions(sums):
    maps_, cat, info = sample(sums)
    n = maps_["n_gal"]
    assert n.dtype == np.float32 and n.sum() == 40000 == info["n_gal"] == len(cat["ra"])
    assert np.all(n[:200] == 0)
    assert info["empty_fraction"] == pytest.approx(np.mean(n == 0))
    # counts follow the weighted density
    d = sums[2].astype(float)
    expected = 40000 * d / d.sum()
    assert np.corrcoef(n[200:], expected[200:])[0, 1] > 0.5
    # catalogue positions lie within about a pixel of their pixel centre
    pix = hp.ang2pix(NSIDE, cat["ra"], cat["dec"], lonlat=True)
    assert np.mean(n[pix] > 0) > 0.6
    assert np.all(cat["w"] == 1) and np.all(np.abs(cat["dec"]) <= 90) and np.all((cat["ra"] >= 0) & (cat["ra"] < 360))


def test_maps_are_pixel_means_with_shear_bias(sums):
    g1, g2, d = sums
    m0, c0, _ = sample(sums, m=0.0)
    m1, c1, _ = sample(sums, m=0.05)
    occupied = m0["n_gal"] > 0
    truth1 = np.where(d > 0, g1 / np.where(d > 0, d, 1), 0)
    assert np.allclose(m0["g1_map"][occupied], truth1[occupied], rtol=1e-5, atol=1e-9)
    assert np.allclose(m1["g1_map"], 1.05 * m0["g1_map"]) and np.allclose(m1["g2_map"], 1.05 * m0["g2_map"])
    for k in ("g1_map", "g2_map", "e1", "e2", "e1n", "e2n"):
        assert np.all(m0[k][~occupied] == 0) and m0[k].shape == (NPIX,)
    # the noise is not rescaled by 1 + m, in maps and catalogue alike
    assert np.allclose(m1["e1"] - m1["g1_map"], m0["e1"] - m0["g1_map"], atol=1e-12)
    # catalogue: same sources and noise in both, signal times 1 + m
    signal = (c1["e1"] - c0["e1"]) / 0.05
    assert np.abs(signal).max() <= np.abs(truth1).max() * (1 + 1e-4)
    assert signal.sum() == pytest.approx((m0["g1_map"] * m0["n_gal"]).sum(), rel=1e-6)
    noise = c0["e1"] - signal
    assert noise.sum() == pytest.approx(((m0["e1"] - m0["g1_map"]) * m0["n_gal"]).sum(), rel=1e-6, abs=1e-6)


def test_noise(sums):
    maps_, cat, _ = sample(sums, n_gal=400000)
    n = maps_["n_gal"]
    occ = n > 0
    for a, b in (("e1", "g1_map"), ("e2", "g2_map")):
        noise = (maps_[a] - maps_[b])[occ] * np.sqrt(n[occ])       # unit: sigma_e
        assert noise.std() == pytest.approx(0.26, rel=0.05)
    for k in ("e1n", "e2n"):
        assert (maps_[k][occ] * np.sqrt(n[occ])).std() == pytest.approx(0.26, rel=0.05)
    assert abs(np.corrcoef(maps_["e1n"][occ], (maps_["e1"] - maps_["g1_map"])[occ])[0, 1]) < 0.08
    assert sample(sums, n_gal=400000, sigma_e=0.0)[0]["e1"] == pytest.approx(maps_["g1_map"])


def test_reproducible(sums):
    a, ca, _ = sample(sums)
    b, cb, _ = sample(sums)
    c, _, _ = sample(sums, seed=4)
    assert all(np.array_equal(a[k], b[k]) for k in a) and all(np.array_equal(ca[k], cb[k]) for k in ca)
    assert not np.array_equal(a["n_gal"], c["n_gal"])


def test_pure_nla_term(sums):
    rng = np.random.default_rng(2)
    ia1, ia2 = (rng.normal(0, 0.01, NPIX).astype(np.float32) for _ in range(2))
    base, cb, _ = sample(sums)
    with_ia, ci, _ = sample(sums, ia1_tot=ia1, ia2_tot=ia2, ia_norm=0.5)
    occ = base["n_gal"] > 0
    assert np.array_equal(base["n_gal"], with_ia["n_gal"])
    assert np.allclose((with_ia["g1_map"] - base["g1_map"])[occ], (ia1 / 0.5)[occ], rtol=1e-4, atol=1e-8)
    assert np.allclose((with_ia["e2"] - base["e2"])[occ], (ia2 / 0.5)[occ], rtol=1e-4, atol=1e-8)
    with pytest.raises(ValueError):
        sample(sums, ia1_tot=ia1)
    with pytest.raises(ValueError):
        sample(sums, ia1_tot=ia1, ia2_tot=ia2)

"""Streamed, resumable tomographic shear sums (streamed_lensing.accumulate_wl_fields).

* without IA and source clustering the sums are the n(z)-weighted shear of maps.iter_lensing_fields;
* a run killed inside a slab and resumed from its checkpoint is bit-identical to an uninterrupted one, a
  finished run is returned from its last checkpoint, and a checkpoint of another configuration is ignored;
* shells behind the last source shell do not change the result;
* pure NLA: the lensing sums do not depend on the IA parameters, the IA sum is linear in A_IA, and for
  b = 0 the shear equals the density-weighted one;
* the nearest shells without IA do not enter the slab mean.
"""
import camb
import glass
import glass.lensing
import glass.shells
import healpy as hp
import numpy as np
import pyccl as ccl
import pytest

from LSS_forward_model import maps
from LSS_forward_model import streamed_lensing as sl

NSIDE = 16
NPIX = hp.nside2npix(NSIDE)
NSHELL = 13


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("lensing")
    rng = np.random.default_rng(5)
    np.random.seed(5)
    z_edges = np.linspace(0, 1.3, NSHELL + 1)
    dens = np.empty((NSHELL, NPIX), np.float32)
    for i in range(NSHELL):
        g = hp.synfast(1e-3 * (np.arange(3 * NSIDE) + 10.) ** -1.0, NSIDE)
        dens[i] = np.exp(3 * g - np.var(3 * g) / 2) - 1
    np.save(root / "dens.npy", dens)
    shells = [glass.shells.RadialWindow(np.linspace(a, b, 20), np.ones(20), 0.5 * (a + b))
              for a, b in zip(z_edges[:-1], z_edges[1:])]
    zeff = np.array([w.zeff for w in shells])
    ngal = rng.random((3, NSHELL))
    ngal[:, 10:] = 0          # shells 10-12 hold no sources
    ngal[0, :3] = 0
    ngal[:, 6] = 0            # a lens plane without sources
    ngal[2, 8:] = 0
    ngal /= ngal.sum(1, keepdims=True)
    pars = camb.set_params(H0=70, ombh2=0.022, omch2=0.12, ns=0.96, As=2e-9)
    cosmo = ccl.Cosmology(Omega_c=0.25, Omega_b=0.045, h=0.7, sigma8=0.8, n_s=0.96)
    return dict(root=root, dens=dens, path=str(root / "dens.npy"), shells=shells, zeff=zeff, ngal=ngal,
                bundle={"pars_camb": pars, "cosmo_pyccl": cosmo})


def run(s, A_IA=1.0, bias=(1, 1, 1), weighted=True, slab=4, drop=2, ngal=None, **kw):
    sp = {"Omega_m": 0.295, "A_IA": A_IA, "eta_IA": -1.0, "bias_sc": list(bias)}
    return sl.accumulate_wl_fields(s["path"], s["shells"], s["zeff"], s["ngal"] if ngal is None else ngal,
                                   s["bundle"], sp, NSIDE, ia_pivot_z0=0.67, ia_density_weighted=weighted,
                                   ia_slab_shells=slab, ia_drop_first=drop, **kw)


def same(a, b):
    return all((a[k] is None and b[k] is None) or np.array_equal(a[k], b[k]) for k in sl.SUMS)


def test_no_ia_no_clustering_is_the_weighted_library_shear(setup):
    out = run(setup, A_IA=0.0, bias=(0, 0, 0))
    g = np.zeros((3, NPIX), complex)
    for ss, kappa, gamma in maps.iter_lensing_fields(setup["dens"], setup["shells"], setup["bundle"]["pars_camb"],
                                                     NSIDE):
        for t in range(3):
            g[t] += setup["ngal"][t, ss] * gamma
    assert np.allclose(out["g1"], -g.real, rtol=0, atol=2e-6 * np.abs(g).max())
    assert np.allclose(out["g2"], g.imag, rtol=0, atol=2e-6 * np.abs(g).max())
    assert np.allclose(out["d"], setup["ngal"].sum(1)[:, None])
    assert out["last_source_shell"] == 9 and np.allclose(out["ia_norm"], 1.0)
    assert out["ia1"] is None and out["ia2"] is None


@pytest.mark.parametrize("weighted", [True, False])
def test_killed_and_resumed_is_bit_identical(setup, monkeypatch, weighted):
    ref = run(setup, weighted=weighted)
    ckpt = str(setup["root"] / f"ckpt_{weighted}")
    assert same(run(setup, weighted=weighted, checkpoint_dir=ckpt, signature={"run": "a"}), ref)
    # everything is in the last checkpoint: no transform is needed
    with monkeypatch.context() as mp:
        mp.setattr(glass.lensing, "from_convergence", lambda *a, **k: pytest.fail("loop not skipped"))
        assert same(run(setup, weighted=weighted, checkpoint_dir=ckpt, signature={"run": "a"}), ref)
    sl.clear_checkpoints(ckpt)
    orig = glass.lensing.from_convergence
    for kill_at in (2, 5, 9):
        calls = [0]

        def bomb(*a, **k):
            calls[0] += 1
            if calls[0] == kill_at:
                raise KeyboardInterrupt
            return orig(*a, **k)
        with monkeypatch.context() as mp:
            mp.setattr(glass.lensing, "from_convergence", bomb)
            with pytest.raises(KeyboardInterrupt):
                run(setup, weighted=weighted, checkpoint_dir=ckpt, signature={"run": "a"})
        assert same(run(setup, weighted=weighted, checkpoint_dir=ckpt, signature={"run": "a"}), ref)
        sl.clear_checkpoints(ckpt)


def test_checkpoint_of_another_configuration_is_ignored(setup):
    ckpt = str(setup["root"] / "ckpt_other")
    ref = run(setup, checkpoint_dir=ckpt, signature={"run": "a"})
    for kw in (dict(A_IA=0.3), dict(bias=(1, 0.5, 1)), dict(weighted=False), dict(slab=3), dict(drop=0)):
        out = run(setup, checkpoint_dir=ckpt, signature={"run": "a"}, **kw)
        assert same(out, run(setup, **kw)) and not same(out, ref)
        run(setup, checkpoint_dir=ckpt, signature={"run": "a"})          # both slots back to the reference
        run(setup, checkpoint_dir=ckpt, signature={"run": "a"})
    assert same(run(setup, checkpoint_dir=ckpt, signature={"run": "b"}), ref)       # recomputed, same inputs
    sl.clear_checkpoints(ckpt)


def test_shells_behind_the_sources_are_skipped(setup, monkeypatch):
    ref = run(setup)
    calls = [0]
    orig = glass.lensing.from_convergence
    monkeypatch.setattr(glass.lensing, "from_convergence", lambda *a, **k: calls.__setitem__(0, calls[0] + 1) or orig(*a, **k))
    assert same(run(setup), ref)
    # slabs of 4 from row 0: IA transforms for slabs 0-3, 4-7, 8-11; shear for the 9 source shells
    assert calls[0] == 3 + 9
    ngal = setup["ngal"].copy()
    ngal[:, 8:] = 0
    assert run(setup, ngal=ngal)["last_source_shell"] == 7


def test_pure_nla(setup):
    weighted = run(setup, weighted=True)
    pure = run(setup, weighted=False)
    pure2 = run(setup, weighted=False, A_IA=2.0)
    no_ia = run(setup, weighted=True, A_IA=0.0)
    for k in ("g1", "g2", "d"):
        assert np.array_equal(pure[k], no_ia[k]) and np.array_equal(pure[k], pure2[k])
    assert not np.array_equal(weighted["g1"], no_ia["g1"])
    assert np.allclose(pure2["ia1"], 2 * pure["ia1"], rtol=1e-5, atol=1e-12)
    assert np.abs(pure["ia1"]).max() > 0
    # without source clustering the two treatments are the same shear
    w0, p0 = run(setup, weighted=True, bias=(0, 0, 0)), run(setup, weighted=False, bias=(0, 0, 0))
    for c, i in (("g1", "ia1"), ("g2", "ia2")):
        a = w0[c] / w0["d"]
        b = p0[c] / p0["d"] + p0[i] / p0["ia_norm"][:, None]
        assert np.allclose(a, b, rtol=0, atol=1e-5 * np.abs(a).max())
    # with it they differ
    a = weighted["g1"] / weighted["d"]
    b = pure["g1"] / pure["d"] + pure["ia1"] / pure["ia_norm"][:, None]
    assert not np.allclose(a, b, rtol=0, atol=1e-3 * np.abs(a).max())


def test_dropped_shells_do_not_enter_the_slab_mean(setup, tmp_path):
    """Changing the density of a shell without IA changes the lensing but not the IA field of its slab."""
    dens = setup["dens"].copy()
    dens[0] = np.roll(dens[0], 7)
    np.save(tmp_path / "dens.npy", dens)
    other = dict(setup, path=str(tmp_path / "dens.npy"))
    a, b = run(setup, weighted=False, drop=2), run(other, weighted=False, drop=2)
    assert np.array_equal(a["ia1"], b["ia1"]) and not np.array_equal(a["g1"], b["g1"])
    a, b = run(setup, weighted=False, drop=0), run(other, weighted=False, drop=0)
    assert not np.array_equal(a["ia1"], b["ia1"])


def test_input_checks(setup):
    with pytest.raises(ValueError, match="pixels"):
        sl.accumulate_wl_fields(setup["path"], setup["shells"], setup["zeff"], setup["ngal"], setup["bundle"],
                                {"Omega_m": 0.3, "A_IA": 0, "eta_IA": 0, "bias_sc": [1, 1, 1]}, 2 * NSIDE,
                                ia_pivot_z0=0.67, ia_density_weighted=True)
    with pytest.raises(ValueError, match="windows"):
        run(dict(setup, shells=setup["shells"][:-1]))
    with pytest.raises(ValueError, match="bias_sc"):
        run(setup, bias=(1, 1))

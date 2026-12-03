"""Density shells from particle files: which shells may be replaced, and where the replacements go.

* a shell without particle file is replaced at its own row, the other rows are unchanged;
* an unreadable particle file stops the run (it used to be replaced by a Gaussian shell appended at the end,
  which moved every later shell to the wrong redshift);
* missing='high_z' accepts missing shells only at the far end of the lightcone;
* the row of a step is the index of its radial window (the lookup of the previous implementation);
* at the native resolution the counts are not resampled.
"""
import os

import healpy as hp
import numpy as np
import pytest

from LSS_forward_model import maps

NSIDE = 8
STEPS = np.arange(1, 7)                                 # high to low redshift, as recover_shell_info
Z_FAR = np.linspace(1.2, 0.2, 6)
SHELLS_INFO = {"Step": STEPS, "z_far": Z_FAR, "z_near": Z_FAR - 0.2}
WINDOWS = [f"window {i}" for i in range(6)]             # low to high redshift (build_shells order)


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for s in STEPS:
        np.save(tmp_path / f"run.{s:05d}.lightcone.npy", rng.poisson(20., hp.nside2npix(NSIDE)).astype(float))

    def fake_add_shells(camb_pars, nside_maps=1024, missing_shells=None, seed=None):
        return [np.full(hp.nside2npix(nside_maps), 100. + WINDOWS.index(w)) for w in missing_shells]
    monkeypatch.setattr(maps, "add_shells", fake_add_shells)
    return tmp_path


def run(sim, **kw):
    return maps.make_density_maps(SHELLS_INFO, str(sim), str(sim / "delta.npy"), NSIDE, WINDOWS, None, **kw)


def test_native_resolution_is_not_resampled(simulation):
    delta = run(simulation)
    for row, step in enumerate(STEPS[::-1]):
        counts = np.load(simulation / f"run.{step:05d}.lightcone.npy")
        assert np.array_equal(delta[row], counts / counts.mean() - 1)
    assert np.array_equal(np.load(simulation / "delta.npy"), delta)


def test_missing_shell_is_replaced_at_its_own_row(simulation):
    full = run(simulation)
    os.remove(simulation / f"run.{STEPS[2]:05d}.lightcone.npy")      # row 3 (low-to-high order)
    delta = run(simulation)
    assert delta.shape == full.shape
    assert np.all(delta[3] == 103.)
    keep = [0, 1, 2, 4, 5]
    assert np.array_equal(delta[keep], full[keep])


def test_unreadable_particle_file_stops_the_run(simulation):
    (simulation / f"run.{STEPS[2]:05d}.lightcone.npy").write_bytes(b"not a npy file")
    with pytest.raises(Exception):
        run(simulation)
    assert not (simulation / "delta.npy").exists()


def test_missing_policy(simulation):
    os.remove(simulation / f"run.{STEPS[0]:05d}.lightcone.npy")      # highest redshift: row 5
    assert maps.missing_shell_rows(str(simulation), SHELLS_INFO, "high_z") == [5]
    assert np.all(run(simulation, missing="high_z")[5] == 105.)
    with pytest.raises(FileNotFoundError):
        run(simulation, missing="none")
    os.remove(simulation / f"run.{STEPS[3]:05d}.lightcone.npy")      # row 2, with rows 3 and 4 present
    assert maps.missing_shell_rows(str(simulation), SHELLS_INFO, "any") == [2, 5]
    with pytest.raises(FileNotFoundError, match="inside the lightcone"):
        run(simulation, missing="high_z")
    with pytest.raises(ValueError):
        maps.missing_shell_rows(str(simulation), SHELLS_INFO, "trailing")


def test_row_of_a_step_is_the_index_of_its_window():
    """Step counts down in redshift and the windows are ordered low to high redshift, so the window of the
    step in row i is WINDOWS[i]; the previous lookup was shells[::-1][where(Step == step)]."""
    steps_low_to_high = SHELLS_INFO["Step"][::-1]
    for row, step in enumerate(steps_low_to_high):
        assert WINDOWS[::-1][np.where(SHELLS_INFO["Step"] == int(step))[0][0]] == WINDOWS[row]
    shells, steps, zeff = maps.build_shells(SHELLS_INFO, samples_per_shell=5)
    assert np.array_equal(steps, steps_low_to_high) and np.all(np.diff(zeff) > 0)

"""Row-streamed shell files: the writer/reader pair and the streamed density builders.

* NpySeqWriter writes a standard .npy that numpy reads, under its final name only when complete;
* NpySeqReader returns the rows and refuses truncated files;
* write_density_shells gives the shells of maps.make_density_maps (float32), replacements at their own rows,
  and by default accepts missing shells only at the high-redshift end;
* write_baryonified_density_shells gives the shells of maps.baryonify_density_shells.
"""
import os

import healpy as hp
import numpy as np
import pyccl as ccl
import pytest

from LSS_forward_model import maps
from LSS_forward_model.shell_stream import (NpySeqReader, NpySeqWriter, write_baryonified_density_shells,
                                            write_density_shells)
from test_density_shells import NSIDE, SHELLS_INFO, STEPS, WINDOWS, simulation  # noqa: F401  (fixture)
from test_halo_lightcone_inputs import sims_parameters


def test_writer_reader_round_trip(tmp_path):
    path = tmp_path / "a.npy"
    data = np.random.default_rng(0).normal(size=(5, 48))
    with NpySeqWriter(path, 5, 48, dtype=np.float32) as w:
        for row in data:
            assert not path.exists()
            w.write_row(row)
    assert not os.path.exists(str(path) + ".partial")
    assert np.array_equal(np.load(path), data.astype(np.float32))
    with NpySeqReader(path) as r:
        assert len(r) == 5 and r.shape == (5, 48)
        for i in (3, 0, 4):
            row = r.read_row(i)
            assert row.dtype == np.float32 and row.flags.writeable
            assert np.array_equal(row, data[i].astype(np.float32))
        with pytest.raises(IndexError):
            r.read_row(5)


def test_reader_reads_numpy_files_of_other_dtypes(tmp_path):
    data = np.arange(12, dtype=np.float64).reshape(3, 4)
    np.save(tmp_path / "b.npy", data)
    with NpySeqReader(tmp_path / "b.npy") as r:
        assert np.array_equal(r.read_row(2, dtype=np.float64), data[2])
    np.save(tmp_path / "c.npy", np.zeros(4))
    with pytest.raises(ValueError, match="2-D"):
        NpySeqReader(tmp_path / "c.npy")


def test_incomplete_file_never_gets_the_final_name(tmp_path):
    path = tmp_path / "a.npy"
    w = NpySeqWriter(path, 3, 4)
    w.write_row(np.zeros(4))
    with pytest.raises(ValueError, match="incomplete"):
        w.close()
    assert not path.exists()
    with pytest.raises(RuntimeError):
        with NpySeqWriter(path, 3, 4) as w:
            w.write_row(np.zeros(4))
            raise RuntimeError("killed")
    assert not path.exists() and not os.path.exists(str(path) + ".partial")
    w = NpySeqWriter(path, 1, 4)
    with pytest.raises(ValueError):
        w.write_row(np.zeros(5))
    w.write_row(np.zeros(4))
    with pytest.raises(ValueError):
        w.write_row(np.zeros(4))
    w.close()
    # a truncated file is refused
    with open(path, "r+b") as fh:
        fh.truncate(os.path.getsize(path) - 8)
    with pytest.raises(ValueError, match="bytes"):
        NpySeqReader(path)


def test_streamed_density_equals_in_memory(simulation):
    ref = maps.make_density_maps(SHELLS_INFO, str(simulation), str(simulation / "ref.npy"), NSIDE, WINDOWS, None)
    info = write_density_shells(SHELLS_INFO, str(simulation), str(simulation / "new.npy"), NSIDE, WINDOWS, None)
    new = np.load(simulation / "new.npy")
    assert new.dtype == np.float32 and np.array_equal(new, ref.astype(np.float32))
    assert info["n_shells"] == 6 and info["rows_missing"] == [] and info["min_delta"] == pytest.approx(new.min())
    assert info["min_delta"] >= -1


def test_streamed_density_missing_shells(simulation):
    full = np.load(write_density_shells(SHELLS_INFO, str(simulation), str(simulation / "full.npy"), NSIDE,
                                        WINDOWS, None) and simulation / "full.npy")
    os.remove(simulation / f"run.{STEPS[0]:05d}.lightcone.npy")          # highest redshift: row 5
    info = write_density_shells(SHELLS_INFO, str(simulation), str(simulation / "a.npy"), NSIDE, WINDOWS, None)
    a = np.load(simulation / "a.npy")
    assert info["rows_missing"] == [5] and info["steps_missing"] == [int(STEPS[0])]
    assert np.all(a[5] == 105.) and np.array_equal(a[:5], full[:5])
    os.remove(simulation / f"run.{STEPS[3]:05d}.lightcone.npy")          # row 2, inside the lightcone
    with pytest.raises(FileNotFoundError, match="inside the lightcone"):
        write_density_shells(SHELLS_INFO, str(simulation), str(simulation / "b.npy"), NSIDE, WINDOWS, None)
    assert not (simulation / "b.npy").exists() and not (simulation / "b.npy.partial").exists()
    write_density_shells(SHELLS_INFO, str(simulation), str(simulation / "c.npy"), NSIDE, WINDOWS, None,
                         missing="any")
    c = np.load(simulation / "c.npy")
    assert np.all(c[2] == 102.) and np.all(c[5] == 105.) and np.array_equal(c[[0, 1, 3, 4]], full[[0, 1, 3, 4]])


def test_streamed_baryonified_density_equals_in_memory(simulation):
    sp = sims_parameters("wcdm")
    cosmo = ccl.Cosmology(Omega_c=sp["Omega_cdm"], Omega_b=sp["Omega_b"], h=sp["h"], sigma8=sp["sigma_8"],
                          n_s=sp["n_s"], w0=sp["w0"], wa=sp["wa"], matter_power_spectrum="linear",
                          extra_parameters={"camb": {"dark_energy_model": "ppf"}})
    halos = {"ra": np.zeros(0), "dec": np.zeros(0), "M": np.zeros(0), "z": np.zeros(0)}
    os.remove(simulation / f"run.{STEPS[0]:05d}.lightcone.npy")
    ref = maps.baryonify_density_shells(str(simulation) + "/", sp, cosmo, halos, [{}], NSIDE, SHELLS_INFO,
                                        WINDOWS, None)[0]
    info = write_baryonified_density_shells(str(simulation) + "/", sp, cosmo, halos, {}, NSIDE, SHELLS_INFO,
                                            WINDOWS, None, str(simulation / "delta_b.npy"))
    assert np.array_equal(np.load(simulation / "delta_b.npy"), ref)
    assert info["rows_missing"] == [5] and info["min_delta"] >= -1

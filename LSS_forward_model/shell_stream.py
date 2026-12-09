"""Density shells on disk, one shell in memory at a time.

`maps.make_density_maps` and `maps.baryonify_density_shells` return every shell of the lightcone in one
array. At NSIDE 4096 that is 0.8 GB per shell in float32, so a 100-shell lightcone does not fit next to the
lensing fields. The functions here write the same shells row by row to a 2-D .npy file and read them back
one row at a time:

* NpySeqWriter / NpySeqReader: sequential writer and random-access reader of a 2-D .npy, without mmap
  (works on GPFS/Lustre). The writer uses a temporary name and renames the file when every row is written.
* write_density_shells: streamed `maps.make_density_maps`.
* write_baryonified_density_shells: streamed `maps.baryonify_density_shells` for one parameter set.

Rows are ordered from low to high redshift, as the windows of `maps.build_shell_windows_and_partitions`.
"""
import os

import frogress
import healpy as hp
import numpy as np
import numpy.lib.format as npf

from . import maps


class NpySeqWriter:
    """Write a 2-D .npy row by row. The file gets its name only when all rows are written (close())."""

    def __init__(self, path, n_rows, n_cols, dtype=np.float32):
        self.dtype = np.dtype(dtype)
        self.n_rows, self.n_cols = int(n_rows), int(n_cols)
        self.final_path = os.fspath(path)
        self.tmp_path = self.final_path + '.partial'
        self.fp = open(self.tmp_path, 'wb')
        npf.write_array_header_1_0(self.fp, {
            'descr': npf.dtype_to_descr(self.dtype),
            'fortran_order': False,
            'shape': (self.n_rows, self.n_cols),
        })
        self.written = 0

    def write_row(self, row):
        arr = np.ascontiguousarray(row, dtype=self.dtype)
        if arr.shape != (self.n_cols,):
            raise ValueError(f"row shape {arr.shape} != ({self.n_cols},)")
        if self.written >= self.n_rows:
            raise ValueError(f"all {self.n_rows} rows are already written")
        self.fp.write(arr.tobytes())
        self.written += 1

    def close(self):
        """Finish the file. Raises, and leaves only the .partial file, if rows are missing."""
        self.fp.flush()
        self.fp.close()
        if self.written != self.n_rows:
            raise ValueError(f"wrote {self.written} rows, expected {self.n_rows}; {self.tmp_path} is incomplete")
        os.replace(self.tmp_path, self.final_path)

    def abort(self):
        """Close and remove the temporary file."""
        if not self.fp.closed:
            self.fp.close()
        if os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()


class NpySeqReader:
    """Read a 2-D .npy one row at a time."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self.fp = open(self.path, 'rb')
        major, minor = npf.read_magic(self.fp)
        if (major, minor) == (1, 0):
            shape, fortran, dtype = npf.read_array_header_1_0(self.fp)
        elif (major, minor) == (2, 0):
            shape, fortran, dtype = npf.read_array_header_2_0(self.fp)
        else:
            raise ValueError(f"unsupported .npy version {major}.{minor}")
        if fortran or len(shape) != 2:
            raise ValueError(f"{self.path}: expected a C-ordered 2-D array, found shape {shape}")
        self.n_rows, self.n_cols = shape
        self.shape = shape
        self.dtype = dtype
        self.row_bytes = self.n_cols * dtype.itemsize
        self.data_offset = self.fp.tell()
        expected = self.data_offset + self.n_rows * self.row_bytes
        if os.path.getsize(self.path) != expected:
            raise ValueError(f"{self.path}: {os.path.getsize(self.path)} bytes, header implies {expected}")

    def __len__(self):
        return self.n_rows

    def read_row(self, i, dtype=np.float32):
        """Row i as a new writable array of DTYPE."""
        if not 0 <= i < self.n_rows:
            raise IndexError(i)
        self.fp.seek(self.data_offset + i * self.row_bytes)
        buf = self.fp.read(self.row_bytes)
        return np.frombuffer(buf, dtype=self.dtype).astype(dtype)

    def close(self):
        self.fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _replacement_shells(rows_missing, shells, camb_pars, nside_maps, seed):
    return dict(zip(rows_missing, maps.add_shells(camb_pars, nside_maps=nside_maps,
                                                  missing_shells=[shells[i] for i in rows_missing], seed=seed)))


def write_density_shells(shells_info, path_simulation, path_output, nside_maps, shells, camb_pars,
                         seed=None, missing='high_z'):
    """Streamed `maps.make_density_maps`: same shells, written row by row (float32) to path_output.

    Shells without particle file are replaced by one correlated Gaussian realisation (`maps.add_shells`,
    SEED) at their own rows. MISSING says which shells may be replaced (`maps.missing_shell_rows`); the
    default accepts them only at the high-redshift end of the lightcone.

    Returns a dict: n_shells, rows_missing, steps_missing, min_delta (minimum over the particle shells).
    """
    steps = shells_info['Step'][::-1]
    n_total = len(steps)
    rows_missing = maps.missing_shell_rows(path_simulation, shells_info, missing)
    replacements = None
    min_delta = np.inf
    with NpySeqWriter(path_output, n_total, hp.nside2npix(nside_maps), dtype=np.float32) as writer:
        for row in frogress.bar(range(n_total)):
            if row in rows_missing:
                if replacements is None:      # generated when first needed: after the particle shells
                    print(f'{len(rows_missing)} shell(s) replaced by Gaussian fields: rows {rows_missing}',
                          flush=True)
                    replacements = _replacement_shells(rows_missing, shells, camb_pars, nside_maps, seed)
                writer.write_row(replacements.pop(row))
            else:
                d = maps.density_contrast_from_counts(maps._read_counts(path_simulation, steps[row]), nside_maps)
                min_delta = min(min_delta, float(np.min(d)))
                writer.write_row(d)
    return {'n_shells': n_total, 'rows_missing': [int(i) for i in rows_missing],
            'steps_missing': [int(steps[i]) for i in rows_missing],
            'min_delta': None if not np.isfinite(min_delta) else min_delta}


def write_baryonified_density_shells(path_simulation, sims_parameters, cosmo_pyccl, halos, bpar, nside_maps,
                                     shells_info, shells, camb_pars, path_output, seed=None, missing='high_z'):
    """Streamed `maps.baryonify_density_shells` for one baryon parameter set BPAR (BaryonForge values:
    linear M_c and eta), written row by row (float32) to path_output.

    Each shell is the one `maps.baryonify_density_shells` gives; shells without haloes are the dark-matter
    density contrast. Missing shells are treated as in write_density_shells.

    Returns a dict: n_shells, rows_missing, steps_missing, min_delta.
    """
    steps = shells_info['Step'][::-1]
    n_total = len(steps)
    rows_missing = maps.missing_shell_rows(path_simulation, shells_info, missing)
    maps.init_baryon_state(path_simulation, sims_parameters, cosmo_pyccl, halos, [bpar], nside_maps, shells_info)
    replacements = None
    min_delta = np.inf
    with NpySeqWriter(path_output, n_total, hp.nside2npix(nside_maps), dtype=np.float32) as writer:
        for row in frogress.bar(range(n_total)):
            if row in rows_missing:
                if replacements is None:
                    print(f'{len(rows_missing)} shell(s) replaced by Gaussian fields: rows {rows_missing}',
                          flush=True)
                    replacements = _replacement_shells(rows_missing, shells, camb_pars, nside_maps, seed)
                writer.write_row(replacements.pop(row))
            else:
                _, maps_ = maps._baryonify_density_shell(row)
                if maps_ is None:
                    raise FileNotFoundError(f"particle file of step {int(steps[row])} disappeared")
                min_delta = min(min_delta, float(np.min(maps_[0])))
                writer.write_row(maps_[0])
    return {'n_shells': n_total, 'rows_missing': [int(i) for i in rows_missing],
            'steps_missing': [int(steps[i]) for i in rows_missing],
            'min_delta': None if not np.isfinite(min_delta) else min_delta}

#!/usr/bin/env python3
"""Sample covariance of the xi+/xi- data vector from the covariance realizations.

    python tools/compute_covariance.py DATA_DIR --out cov_sim.dat [--npy cov_1080x1080.npy] [--full]

Reads DATA_DIR/xipm_sim00{n}_v{v}_rot{r}.npy for n = 10..199, v = 0..2, r = 0..7 (190 x 3 x 8 = 4560 files,
each a dict {'i_j': {theta_mean, xi_plus, xi_minus, ...}} as written by measure_2pcf.py) and writes the
covariance in the CosmoLike-style column format of the challenge:

    i  j  theta_i  theta_j  z1_i z2_i  z1_j z2_j  cov_ij

Only the total covariance is written: a sample covariance has no Gaussian / non-Gaussian split. The three
rotations and eight footprints of one simulation are not independent realizations, so the effective number
in a Hartlap factor is below 4560 (docs/status.md).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dc2_layout as layout                                                                  # noqa: E402

SIMS, VERSIONS, ROTATIONS = range(10, 200), range(3), range(8)


def expected_files(data_dir, sims=SIMS, versions=VERSIONS, rotations=ROTATIONS):
    return [os.path.join(data_dir, f'xipm_sim00{n}_v{v}_rot{r}.npy') for n in sims for v in versions
            for r in rotations]


def load_realizations(paths):
    """(data (N, 1080), mean theta_mean (15,), missing paths)."""
    vectors, thetas, missing = [], [], []
    for p in paths:
        if not os.path.exists(p):
            missing.append(p)
            continue
        d = np.load(p, allow_pickle=True).item()
        vectors.append(layout.build_data_vector(d))
        thetas.append(np.asarray(d[layout.pair_key(0, 0)]['theta_mean'], dtype=float))
    if not vectors:
        raise FileNotFoundError('none of the expected realization files exist')
    return np.vstack(vectors), np.vstack(thetas).mean(axis=0), missing


def index_metadata(theta_grid):
    """theta, z1, z2 of every element of the data vector."""
    block = layout.N_PAIRS * layout.N_THETA
    k = np.arange(layout.DV_LENGTH) % block
    pairs = np.array(layout.PAIRS)
    return theta_grid[k % layout.N_THETA], pairs[k // layout.N_THETA, 0], pairs[k // layout.N_THETA, 1]


def write_covariance(path, cov, theta_grid, n_real, full=False):
    theta, z1, z2 = index_metadata(theta_grid)
    n = cov.shape[0]
    if full:
        ii, jj = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing='ij'))
    else:
        ii, jj = np.triu_indices(n)
    out = np.column_stack([ii, jj, theta[ii], theta[jj], z1[ii], z2[ii], z1[jj], z2[jj], cov[ii, jj]])
    header = ('Sample covariance of the xip/xim data vector, 1/(N-1) normalization, '
              f'{n_real} realizations.\n'
              'Data vector: xip (0-539) then xim (540-1079); tomographic pairs 00,01,...,77; 15 theta bins each.\n'
              'Columns: i j theta_i theta_j z1_i z2_i z1_j z2_j cov_total')
    np.savetxt(path, out, fmt=['%d', '%d', '%.6e', '%.6e', '%d', '%d', '%d', '%d', '%.6e'], header=header)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dir')
    ap.add_argument('--out', required=True, help='covariance in column format')
    ap.add_argument('--npy', help='also save the 1080 x 1080 matrix')
    ap.add_argument('--full', action='store_true', help='write every (i, j), not only i <= j')
    a = ap.parse_args()
    data, theta, missing = load_realizations(expected_files(a.data_dir))
    if missing:
        print(f'WARNING: {len(missing)} expected files not found, e.g. {os.path.basename(missing[0])}',
              file=sys.stderr)
    cov = np.cov(data, rowvar=False, ddof=1)
    write_covariance(a.out, cov, theta, data.shape[0], a.full)
    if a.npy:
        np.save(a.npy, cov)
    print(f'{data.shape[0]} realizations -> {a.out}')

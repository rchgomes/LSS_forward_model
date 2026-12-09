#!/usr/bin/env python3
"""Validate measured DC2 cosmic-shear data vectors against theory at the truth values.

For every xipm_mock{NNN}_*.modelvector in --vectors it prints and saves (CSV):

  amp        best-fit amplitude data/theory, tomographic bins 2-8, theta > 20' (448 points). This subset is
             insensitive to IA in bin 1, to the pixel window and to baryons, so it tests the lensing itself.
  chi2_448   chi2 of that subset
  chi2_840   chi2, bins 2-8, all scales
  chi2_bin1  chi2 of the 8 pairs that include bin 1, all scales (240 points); also > 10' (160) and > 20' (128)
  chi2_all   chi2 of all 1080 points
  scatter    rms of the second differences in theta of (data - theory), in units of what the covariance
             predicts for the same combination, in three theta ranges. About 1 means the noise in the vector
             is the noise the covariance describes (it was about 0.3 when the whole sky was measured).
  xim_small  mean data/theory of xi- at 4-12' over the 15 pairs among bins 4-8 (baryon suppression)
  Aeff_bin1  n(z)-weighted IA amplitude in bin 1

chi2 values include the Hartlap factor (N - p - 2)/(N - 1) with N = --n-real realizations (4560: 190
simulations x 3 rotations x 8 footprints, which are not independent; docs/status.md).

    python validate_dv.py --truth /private/truth_table.json --cov /path/cov_1080x1080.npy --nz data/DC2.nz \\
           --theory /private/theory_vectors --vectors /private/data_vectors --out /private/results.csv

The truth table, the theory vectors and the output CSV all contain the truth of a blind challenge: keep them
outside the repository.
"""
import argparse
import csv
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dc2_layout as layout                                                                  # noqa: E402
from dc2_layout import read_modelvector, select as sel                                       # noqa: E402,F401

N_REAL = 4560
PAIRS = layout.PAIRS
THETA = layout.THETA
IA_PIVOT_Z0 = 0.67


def load_cov(path):
    """1080x1080 covariance from the .npy, or assembled from the released cov_sim.dat."""
    if path.endswith('.npy'):
        return np.load(path)
    c = np.loadtxt(path)
    i = c[:, 0].astype(int)
    j = c[:, 1].astype(int)
    C = np.zeros((i.max() + 1,) * 2)
    C[i, j] = c[:, 8]
    C[j, i] = c[:, 8]
    return C[:layout.DV_LENGTH, :layout.DV_LENGTH]


def hartlap(n_points, n_real=N_REAL):
    return (n_real - n_points - 2) / (n_real - 1)


def chi2(C, d, t, idx, n_real=N_REAL):
    r = (d - t)[idx]
    return hartlap(len(idx), n_real) * r @ np.linalg.solve(C[np.ix_(idx, idx)], r)


def amp(C, d, t, idx):
    """Best-fit amplitude of T in D on the indices IDX, and its error."""
    Ci = np.linalg.inv(C[np.ix_(idx, idx)])
    n = t[idx] @ Ci @ t[idx]
    return (t[idx] @ Ci @ d[idx]) / n, 1 / np.sqrt(n)


def scatter(C, d, t, ks, bins=range(1, 8)):
    num = den = 0.0
    w = np.array([1.0, -2.0, 1.0])
    for n, (i, j) in enumerate(PAIRS):
        if not (i in bins and j in bins):
            continue
        for off in (0, 540):
            for k in ks:
                idx = off + 15 * n + np.array([k - 1, k, k + 1])
                num += (w @ (d - t)[idx]) ** 2
                den += w @ C[np.ix_(idx, idx)] @ w
    return np.sqrt(num / den)


def validate(d, t, C, n_real=N_REAL):
    """The table entries of one data vector D against its theory vector T (no truth needed)."""
    B = range(1, 8)
    i448 = sel(B, kmin=7)
    hi = [n for n, (i, j) in enumerate(PAIRS) if i >= 3 and j >= 3]
    A, eA = amp(C, d, t, i448)
    xim = np.mean([[d[540 + 15 * n + j] / t[540 + 15 * n + j] for j in (2, 3, 4, 5)] for n in hi])
    return dict(
        amp=round(A, 3), amp_err=round(eA, 3),
        chi2_448=round(chi2(C, d, t, i448, n_real)), chi2_840=round(chi2(C, d, t, sel(B), n_real)),
        chi2_bin1_240=round(chi2(C, d, t, sel(anybin=0), n_real)),
        chi2_bin1_gt10_160=round(chi2(C, d, t, sel(anybin=0, kmin=5), n_real)),
        chi2_bin1_gt20_128=round(chi2(C, d, t, sel(anybin=0, kmin=7), n_real)),
        chi2_all_1080=round(chi2(C, d, t, np.arange(layout.DV_LENGTH), n_real)),
        scatter_4_10=round(scatter(C, d, t, [1, 2, 3, 4]), 2),
        scatter_13_40=round(scatter(C, d, t, [5, 6, 7, 8, 9]), 2),
        scatter_55_131=round(scatter(C, d, t, [10, 11, 12, 13]), 2),
        xim_ratio_4_12arcmin_bins4to8=round(float(xim), 3))


if __name__ == '__main__':
    from dc2_theory import load_truth_table, theory_name
    from mock_config import assert_private_location
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('truth', 'cov', 'nz', 'theory', 'vectors', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--no-pixwin', action='store_true', help='compare with the theory without the pixel window')
    ap.add_argument('--n-real', type=int, default=N_REAL, help='realizations in the Hartlap factor')
    a = ap.parse_args()
    assert_private_location(a.out, 'result table')
    P = load_truth_table(a.truth)
    C = load_cov(a.cov)
    nz = np.loadtxt(a.nz)
    z = nz[:, 0]
    old2new = {int(v['old']): int(k) for k, v in P.items()}
    rows = []
    for f in sorted(glob.glob(os.path.join(a.vectors, '*xipm_mock*.modelvector'))):
        old = int(re.search(r'mock(\d+)_', os.path.basename(f)).group(1))
        k = old2new[old]
        p = P[str(k)]
        d = read_modelvector(f)
        t = np.load(os.path.join(a.theory, theory_name(k, pixwin=not a.no_pixwin)))
        aeff = np.trapezoid(p['A1'] * ((1 + z) / (1 + IA_PIVOT_Z0)) ** p['eta1'] * nz[:, 1], z) / np.trapezoid(nz[:, 1], z)
        rows.append(dict(old_mock=old, final_DV=k, sim=p['sim'], baryonified=bool(p['bary']), A1=p['A1'],
                         eta1=p['eta1'], Aeff_bin1=round(aeff, 2), **validate(d, t, C, a.n_real),
                         file=os.path.basename(f)))
    if not rows:
        sys.exit(f'no *xipm_mock*.modelvector files in {a.vectors}')
    rows.sort(key=lambda r: r['old_mock'])
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hdr = ('old', 'DV', 'sim', 'bary', 'A1', 'eta1', 'Aeff1', 'amp', '+-', '448', '840', 'bin1', 'b1>10', 'b1>20',
           'all', 'sc1', 'sc2', 'sc3', 'xi-')
    print(' '.join(f'{h:>6s}' for h in hdr))
    for r in rows:
        v = list(r.values())[:-1]
        v[3] = 'yes' if v[3] else 'no'
        print(' '.join(f'{str(x):>6s}' for x in v))
    print('wrote', a.out)

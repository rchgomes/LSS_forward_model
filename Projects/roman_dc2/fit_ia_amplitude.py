#!/usr/bin/env python3
"""Two-parameter check of what an NLA analysis would recover from a data vector: fit the IA amplitude A1 and
an overall lensing amplitude with the cosmology, eta1, m and dz fixed at truth.

xi(A1) = xi_noIA + A1 g + A1^2 q holds for NLA at fixed eta1 (GI is linear and II quadratic in A1), so three
theory evaluations give the model for any A1 (to the numerical accuracy of the theory code: 6e-5 in the
median, a few 1e-3 at worst). Ranges are Delta chi2 = 1 on a grid. This is a quick
diagnostic, not a substitute for a chain.

    python fit_ia_amplitude.py --truth /private/truth_table.json --cov /path/cov_1080x1080.npy --nz data/DC2.nz \\
           --dv <final DV number> --vector /private/path/xipm_mock<index>_..._.modelvector

Input and printed output contain the truth of a blind challenge.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dc2_theory as th                                                                      # noqa: E402
import validate_dv as v                                                                      # noqa: E402


def ia_templates(p, nz, pixwin):
    """(t0, g, q, t_truth): xi(A1) = t0 + A1 g + A1^2 q for the row P of the truth table."""
    A1 = p['A1'] if p['A1'] != 0 else 0.5
    A2 = 2 * A1
    q0, qa, qb = copy.deepcopy(p), copy.deepcopy(p), copy.deepcopy(p)
    q0['A1'], qa['A1'], qb['A1'] = 0.0, A1, A2
    t0, ta, tb = (th.model(q, nz, pixwin=pixwin) for q in (q0, qa, qb))
    g, q = np.linalg.solve(np.array([[A1, A1 ** 2], [A2, A2 ** 2]]), np.array([ta - t0, tb - t0]))
    return t0, g, q, (ta if p['A1'] != 0 else t0)


def fit(d, C, t0, g, q, idx, n_real=v.N_REAL, grid=np.linspace(-3, 3, 1201)):
    """Best A1, its Delta chi2 = 1 range, lensing amplitude and its error, chi2, on the indices IDX."""
    Ci = np.linalg.inv(C[np.ix_(idx, idx)]) * v.hartlap(len(idx), n_real)
    res = []
    for A in grid:
        r0 = d[idx] - (A * g + A * A * q)[idx]
        s = (t0[idx] @ Ci @ r0) / (t0[idx] @ Ci @ t0[idx])
        r = r0 - s * t0[idx]
        res.append((r @ Ci @ r, A, s))
    res = np.array(res)
    i = res[:, 0].argmin()
    ok = res[res[:, 0] < res[i, 0] + 1, 1]
    return dict(A1=res[i, 1], A1_low=ok.min(), A1_high=ok.max(), amplitude=res[i, 2],
                amplitude_err=1 / np.sqrt(t0[idx] @ Ci @ t0[idx]), chi2=res[i, 0])


def scale_cuts():
    b1 = set(v.sel(anybin=0).tolist())
    rest = [i for i in range(1080) if i not in b1]
    return {'all 1080 points': np.arange(1080),
            "bin-1 pairs only above 10'": np.array(sorted(rest + v.sel(anybin=0, kmin=5).tolist())),
            "bin-1 pairs only above 20'": np.array(sorted(rest + v.sel(anybin=0, kmin=7).tolist())),
            'bin-1 pairs dropped': np.array(rest),
            "bins 2-8 above 20'": v.sel(range(1, 8), kmin=7)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('truth', 'cov', 'nz', 'vector'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--dv', type=int, required=True, help='final DV number of the vector')
    ap.add_argument('--n-real', type=int, default=v.N_REAL)
    a = ap.parse_args()
    p = th.load_truth_table(a.truth)[str(a.dv)]
    C = v.load_cov(a.cov)
    nz = np.loadtxt(a.nz)
    d = v.read_modelvector(a.vector)
    t0, g, q, t_truth = ia_templates(p, nz, th.pixel_window(4096))
    print(f'DV{a.dv:02d} (old mock {p["old"]}, {p["sim"]}): truth A1 = {p["A1"]}, eta1 = {p["eta1"]}')
    for name, idx in scale_cuts().items():
        r = fit(d, C, t0, g, q, idx, a.n_real)
        print(f'  {name:28s} n={len(idx):4d}: A1 = {r["A1"]:+.2f} ({r["A1_low"]:+.2f}..{r["A1_high"]:+.2f})   '
              f'lensing amplitude = {r["amplitude"]:.3f} +- {r["amplitude_err"]:.3f}   '
              f'chi2 = {r["chi2"]:.0f} (at truth: {v.chi2(C, d, t_truth, idx, a.n_real):.0f})')

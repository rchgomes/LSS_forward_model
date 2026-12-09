#!/usr/bin/env python3
"""How large is the NLA ellipticity for a given radial slab? Run before changing ia.slab_shells.

NLA takes the IA ellipticity linear in the tidal field of the density contrast. A single nside-4096 shell has
delta of several hundred in places, where the linear relation gives |e_IA| >> 1. The generator therefore
averages the density over `slab_shells` adjacent shells before the tidal transform (streamed_lensing). This
tool averages groups of shells of a density file and prints, for each slab size and start row, the spread and
the extremes of the density and of the tidal shear, and |e_IA| for an IA amplitude per shell.

    python tools/choose_ia_slab.py DENSITY.npy --nside 4096 [--ia-amplitude 0.01] [--slabs 1,3,5,10,20]
                                   [--starts 0,15,20,25,35,45]

--ia-amplitude is |F_nla| of the shells (streamed_lensing.nla_shell_amplitudes gives the values of a mock;
they are derived from the private configuration, so they are passed here as one number, not read).
The target is |e_IA|max well below 1 in every slab that carries n(z) weight.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def slab_mean(reader, start, stop):
    slab = np.zeros(reader.shape[1], dtype=np.float64)
    for row in range(start, stop):
        slab += reader.read_row(row, dtype=np.float64)
    return slab / (stop - start)


def scan_slabs(density_path, nside, ia_amplitude=1.0, slab_sizes=(1, 3, 5, 10, 20),
               probe_starts=(0, 15, 20, 25, 35, 45), lmax=None):
    """Rows (slab size, first row, last row, std delta, max delta, std |ia|, max |ia|, |e_IA|max, |e_IA|rms)."""
    import glass.lensing
    from LSS_forward_model.shell_stream import NpySeqReader
    lmax = 2 * nside if lmax is None else lmax
    out = []
    with NpySeqReader(density_path) as reader:
        n = reader.shape[0]
        for size in slab_sizes:
            for s0 in probe_starts:
                s1 = min(s0 + size, n)
                if s1 <= s0:
                    continue
                slab = slab_mean(reader, s0, s1)
                ia = np.abs(glass.lensing.from_convergence(slab - slab.mean(), lmax=lmax, shear=True)[0])
                out.append((size, s0, s1 - 1, slab.std(), slab.max(), ia.std(), ia.max(),
                            ia.max() * ia_amplitude, ia.std() * ia_amplitude))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('density')
    ap.add_argument('--nside', type=int, required=True)
    ap.add_argument('--ia-amplitude', type=float, default=1.0)
    ap.add_argument('--slabs', default='1,3,5,10,20')
    ap.add_argument('--starts', default='0,15,20,25,35,45')
    a = ap.parse_args()
    print(f"{'S':>3} {'rows':>10} {'std_d':>8} {'max_d':>10} {'std_ia':>8} {'max_ia':>10} {'|e_IA|max':>11} "
          f"{'|e_IA|rms':>11}", flush=True)
    for r in scan_slabs(a.density, a.nside, a.ia_amplitude, [int(x) for x in a.slabs.split(',')],
                        [int(x) for x in a.starts.split(',')]):
        print(f"{r[0]:>3} {f'{r[1]}-{r[2]}':>10} {r[3]:>8.3f} {r[4]:>10.1f} {r[5]:>8.3f} {r[6]:>10.2f} "
              f"{r[7]:>11.3f} {r[8]:>11.5f}", flush=True)

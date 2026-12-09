#!/usr/bin/env python3
"""List HealSparse footprint files with their sky area, or build a footprint at a higher nside.

    python tools/check_footprints.py DIR_OR_FILE [DIR_OR_FILE ...]
        for every *.hsp / *.hs / *.fits readable as a HealSparse map: nside_sparse, dtype, number of valid
        pixels, area in deg^2, f_sky.

    python tools/check_footprints.py --upgrade SRC.hsp DST.hsp NSIDE_OUT
        writes a boolean footprint at NSIDE_OUT whose pixels are the children of the valid pixels of SRC
        (valid = set, and > 0 if the map is numeric).

The DC2 footprint covers about 2330 deg^2 (config/run_settings.json); a file that reads as the full sky is
not a footprint.
"""
import glob
import os
import sys

import numpy as np

FULL_SKY_DEG2 = 4 * np.pi * (180 / np.pi) ** 2
EXPECTED_DEG2 = 2330.0


def valid_pixels(m):
    """NEST pixel indices inside the footprint (set, and > 0 if numeric)."""
    vp = m.valid_pixels
    if m.dtype != np.bool_ and vp.size:
        vals = np.asarray(m.get_values_pix(vp), dtype=float)
        vp = vp[np.isfinite(vals) & (vals > 0)]
    return vp


def describe(path):
    import healsparse as hsp
    try:
        m = hsp.HealSparseMap.read(path)
    except Exception as e:
        print(f'{path}\n    not readable as a HealSparse map ({type(e).__name__})')
        return None
    n = valid_pixels(m).size
    npix = 12 * m.nside_sparse ** 2
    area = n / npix * FULL_SKY_DEG2
    flag = ('  <-- FULL SKY' if n == npix
            else (f'  <-- about {EXPECTED_DEG2:.0f} deg^2' if abs(area / EXPECTED_DEG2 - 1) < 0.05 else ''))
    print(f'{path}\n    nside_sparse={m.nside_sparse} nside_coverage={m.nside_coverage} dtype={m.dtype} '
          f'pixels={n:,} area={area:.1f} deg^2 f_sky={100 * n / npix:.2f}%{flag}')
    return area


def upgrade(src, dst, nside_out):
    import healsparse as hsp
    m = hsp.HealSparseMap.read(src)
    ns = m.nside_sparse
    if nside_out % ns or nside_out < ns:
        sys.exit(f'NSIDE_OUT={nside_out} must be a multiple of the source nside {ns}')
    fac = (nside_out // ns) ** 2
    vp = valid_pixels(m).astype(np.int64)
    children = (vp[:, None] * fac + np.arange(fac, dtype=np.int64)[None, :]).ravel()
    out = hsp.HealSparseMap.make_empty(m.nside_coverage, nside_out, dtype=np.bool_)
    out.update_values_pix(children, np.ones(children.size, dtype=np.bool_))
    out.write(dst, clobber=True)
    print(f'wrote {dst}: nside {ns} -> {nside_out}, {vp.size:,} -> {children.size:,} pixels, '
          f'area {children.size / (12 * nside_out ** 2) * FULL_SKY_DEG2:.1f} deg^2')


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] in ('-h', '--help'):
        sys.exit(__doc__)
    if a[0] == '--upgrade':
        if len(a) != 4:
            sys.exit(__doc__)
        upgrade(a[1], a[2], int(a[3]))
    else:
        for p in a:
            files = [p] if os.path.isfile(p) else sorted(
                f for ext in ('*.hsp', '*.hs', '*.fits', '*.fits.gz')
                for f in glob.glob(os.path.join(p, '**', ext), recursive=True))
            if not files:
                print(f'{p}: no footprint-like files found')
            for f in files:
                describe(f)

#!/usr/bin/env python3
"""xi+/xi- of the Roman DC2 mocks: the 36 tomographic pairs on the survey footprint, with TreeCorr.

    python measure_2pcf.py --mocks 3,7 --run-tag TAG --site nersc/site.json

Reads the per-bin map files of make_mocks.py, OUTPUT/mock_{NNN}_bin{t}_nside{nside}_{TAG}.npy (NNN = generator
index), and writes to the two-point directory

    xipm_mock{NNN}_nside{nside}_v0_rot0_{OUT_TAG}.npy           {'i_j': {theta_mean [rad], xi_plus, xi_minus,
                                                               sigma_xi_plus, sigma_xi_minus, npairs, weight}}
    xipm_mock{NNN}_nside{nside}_v0_rot0_{OUT_TAG}_meta.npy      footprint, weights and binning used
    xipm_mock{NNN}_nside{nside}_v0_rot0_{OUT_TAG}.modelvector   1080 values, zero-padded to 2115 lines

These files are named by generator index and are private (README.md).

Three things this script guards against, each of which produced wrong released vectors:

* Footprint. The mask is built from the valid pixels of the HealSparse map. generate_healpix_map() followed
  by `!= hp.UNSEEN` marks every pixel of a boolean map as inside (healsparse 1.11.1), which correlated the
  whole sky. The area is printed and the run stops unless it is within the tolerance of the expected area.
* Empty pixels. Pixels without sources hold e1 = e2 = 0 and must get zero weight; with weight 1 they dilute
  xi_ij by (1 - f_i)(1 - f_j). Weights are the 'n_gal' count map of the file; for files without it, occupied
  pixels from 'var_' > 0, else from (e1 != 0) | (e2 != 0).
* Shear sign. g1 = e1 map, g2 = e2 map, no flip, with ra = phi and dec = pi/2 - theta of the HEALPix pixel.

TreeCorr: 15 logarithmic bins between 2.5 and 200 arcmin, bin_slop 0.1, pixels as points.
"""
import argparse
import gc
import glob
import os
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dc2_layout as layout                                                                  # noqa: E402
import mock_config as mc                                                                     # noqa: E402

FULL_SKY_DEG2 = 4.0 * np.pi * (180.0 / np.pi) ** 2
ARCMIN = (1.0 / 60.0) * (np.pi / 180.0)
BIN_SLOP = 0.1


def treecorr_kwargs():
    return dict(nbins=layout.N_THETA, min_sep=layout.THETA_MIN_ARCMIN * ARCMIN,
                max_sep=layout.THETA_MAX_ARCMIN * ARCMIN, sep_units='rad', bin_type='Log', bin_slop=BIN_SLOP)


def load_footprint_mask(hsp_path, nside, mask_min=0.0):
    """Boolean RING-ordered array of length 12 nside^2, True inside the footprint.

    Built from the map's valid pixels. The footprint may be stored at the maps' nside, at a lower nside
    (every pixel is replaced by its children) or at a higher one (a pixel is kept if more than MASK_MIN,
    or half when MASK_MIN is 0, of it is covered). Non-boolean maps keep pixels with value > MASK_MIN.
    """
    import healsparse as hsp
    m_hsp = hsp.HealSparseMap.read(hsp_path)
    ns0 = m_hsp.nside_sparse
    print(f'    footprint file: nside_sparse={ns0}  nside_coverage={m_hsp.nside_coverage}  '
          f'dtype={m_hsp.dtype}  (healsparse {hsp.__version__})')
    vp = np.asarray(m_hsp.valid_pixels, dtype=np.int64)            # NEST, at ns0
    n_stored = vp.size
    if m_hsp.dtype != np.bool_ and vp.size:
        vals = np.asarray(m_hsp.get_values_pix(vp), dtype=float)
        vp = vp[np.isfinite(vals) & (vals > mask_min)]
    npix0 = 12 * ns0 ** 2
    print(f'    valid pixels in file: {n_stored:,} of {npix0:,}  '
          f'({n_stored / npix0 * FULL_SKY_DEG2:.1f} deg^2);  kept: {vp.size:,}')

    npix = 12 * nside ** 2
    mask_nest = np.zeros(npix, dtype=bool)
    if nside == ns0:
        mask_nest[vp] = True
    elif nside > ns0:                       # upgrade: every pixel -> its children
        fac = (nside // ns0) ** 2
        print(f'    upgrading footprint from nside {ns0} to {nside} (each pixel -> {fac} children)')
        mask_nest[(vp[:, None] * fac + np.arange(fac, dtype=np.int64)[None, :]).ravel()] = True
    else:                                   # degrade: keep pixels whose covered fraction > threshold
        fac = (ns0 // nside) ** 2
        thr = mask_min if mask_min > 0 else 0.5
        frac = np.bincount(vp // fac, minlength=npix) / fac
        print(f'    degrading footprint from nside {ns0} to {nside}; keeping pixels covered by > {thr:g}')
        mask_nest = frac > thr
    mask = mask_nest[hp.ring2nest(nside, np.arange(npix))]
    print(f'    footprint pixels at nside {nside}: {mask.sum():,}  ({mask.mean() * FULL_SKY_DEG2:.1f} deg^2)')
    return mask


def check_area(mask, expected_deg2, tolerance, allow_mismatch=False):
    """Area of the mask in deg^2; raises unless it is within TOLERANCE (fractional) of EXPECTED_DEG2."""
    area = float(mask.mean() * FULL_SKY_DEG2)
    if abs(area / expected_deg2 - 1.0) > tolerance:
        msg = (f'footprint area {area:.1f} deg^2 differs from the expected {expected_deg2:.0f} deg^2 by more '
               f'than {100 * tolerance:.0f}%')
        if not allow_mismatch:
            raise ValueError(msg + '. tools/check_footprints.py lists footprint files with their areas.')
        print(f'  WARNING: {msg}; continuing because --allow-area-mismatch was given.')
    return area


def load_bin_maps(path, shear_keys=('e1', 'e2')):
    """Dict of maps of one bin, or None if the file does not exist."""
    if not os.path.exists(path):
        return None
    obj = np.load(path, allow_pickle=True).item()
    if not isinstance(obj, dict) or shear_keys[0] not in obj:
        raise ValueError(f'{path}: not a dict of maps with {shear_keys}')
    return obj


def footprint_fields(bin_maps, tomo, foot_pixels, shear_keys=('e1', 'e2')):
    """(g1, g2, w, info) on the footprint pixels of one bin; None if no pixel has weight."""
    m1, m2 = bin_maps.get(shear_keys[0]), bin_maps.get(shear_keys[1])
    if m1 is None or m2 is None:
        raise KeyError(f'bin {tomo}: maps {shear_keys} not in file (keys: {list(bin_maps.keys())})')

    g1 = np.asarray(m1[foot_pixels], dtype=float)
    g2 = np.asarray(m2[foot_pixels], dtype=float)

    # weights: never give weight to a pixel that holds no source
    if bin_maps.get('n_gal') is not None:
        w = np.asarray(bin_maps['n_gal'][foot_pixels], dtype=float)
        wkind = 'n_gal counts'
    elif bin_maps.get('var_') is not None:
        w = (np.asarray(bin_maps['var_'][foot_pixels]) > 0).astype(float)
        wkind = 'occupied pixels (var_ > 0)'
    else:
        e1n, e2n = bin_maps.get('e1'), bin_maps.get('e2')
        if e1n is None or e2n is None:
            e1n, e2n = m1, m2
        w = ((np.asarray(e1n[foot_pixels]) != 0) | (np.asarray(e2n[foot_pixels]) != 0)).astype(float)
        wkind = 'occupied pixels (e1|e2 != 0)'

    bad = (~np.isfinite(g1)) | (~np.isfinite(g2)) | (g1 == hp.UNSEEN) | (g2 == hp.UNSEEN) | (~np.isfinite(w))
    g1[bad] = 0.0
    g2[bad] = 0.0
    w[bad] = 0.0
    w = np.maximum(w, 0.0)

    f_empty = float(np.mean(w == 0))
    f_zero_shear = float(np.mean((g1 == 0) & (g2 == 0)))
    print(f'    bin {tomo}: weights = {wkind};  pixels with zero weight = {100 * f_empty:5.2f}%  '
          f'(pixels with exactly zero shear = {100 * f_zero_shear:5.2f}%),  n_bad = {int(bad.sum())}')
    if not np.any(w > 0):
        return None
    info = dict(weight_kind=wkind, f_empty=f_empty, f_zero_shear=f_zero_shear, n_bad=int(bad.sum()),
                sum_w=float(w.sum()))
    return g1, g2, w, info


def correlate(cats, kwargs=None):
    """{'i_j': dict of arrays} for every tomographic pair whose two bins are in CATS."""
    import treecorr
    kwargs = treecorr_kwargs() if kwargs is None else kwargs
    results = {}
    for ti, tj in layout.PAIRS:
        if ti not in cats or tj not in cats:
            print(f'    pair ({ti},{tj}): skipped (missing bin)')
            continue
        gg = treecorr.GGCorrelation(**kwargs)
        if ti == tj:
            gg.process(cats[ti])
        else:
            gg.process(cats[ti], cats[tj])
        results[layout.pair_key(ti, tj)] = {
            'theta_mean': np.array(gg.meanr), 'xi_plus': np.array(gg.xip), 'xi_minus': np.array(gg.xim),
            'sigma_xi_plus': np.sqrt(gg.varxip), 'sigma_xi_minus': np.sqrt(gg.varxim),
            'npairs': np.array(gg.npairs), 'weight': np.array(gg.weight),
        }
        print(f'    pair ({ti},{tj}) done', flush=True)
    return results


def measure_mock(map_paths, foot_mask, out_base, shear_keys=('e1', 'e2'), meta=None):
    """Measure one mock: MAP_PATHS[t] is the map file of bin t. Writes OUT_BASE.npy, _meta.npy and, if all
    pairs were measured, .modelvector. Returns the results dict."""
    import treecorr
    nside = hp.npix2nside(foot_mask.size)
    foot_pixels = np.where(foot_mask)[0]
    theta, phi = hp.pix2ang(nside, foot_pixels, nest=False)
    ra, dec = phi, np.pi / 2.0 - theta

    cats, bin_info = {}, {}
    for tomo, path in enumerate(map_paths):          # each full-sky file is read once
        bin_maps = load_bin_maps(path, shear_keys)
        if bin_maps is None:
            print(f'    bin {tomo}: file not found ({path})')
            continue
        if hp.get_nside(bin_maps[shear_keys[0]]) != nside:
            raise ValueError(f'{path}: maps are not at nside {nside}')
        out = footprint_fields(bin_maps, tomo, foot_pixels, shear_keys)
        del bin_maps
        gc.collect()
        if out is None:
            continue
        g1, g2, w, info = out
        cats[tomo] = treecorr.Catalog(ra=ra, dec=dec, g1=g1, g2=g2, w=w, ra_units='rad', dec_units='rad')
        bin_info[tomo] = info

    results = correlate(cats)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    np.save(out_base + '.npy', results)
    print(f'  saved {out_base}.npy')
    np.save(out_base + '_meta.npy', dict(
        meta or {}, nside=int(nside), shear_keys=tuple(shear_keys), n_foot_pixels=int(len(foot_pixels)),
        area_deg2=float(foot_mask.mean() * FULL_SKY_DEG2), bins=bin_info,
        min_sep_arcmin=layout.THETA_MIN_ARCMIN, max_sep_arcmin=layout.THETA_MAX_ARCMIN, n_bins=layout.N_THETA,
        bin_slop=BIN_SLOP))
    if len(results) == layout.N_PAIRS:
        dv = layout.build_data_vector(results)
        layout.write_modelvector(dv, out_base + '.modelvector')
        print(f'  saved {out_base}.modelvector: {np.isfinite(dv).sum()}/{dv.size} finite, '
              f'{(dv < 0).sum()} negative entries')
    else:
        print(f'  only {len(results)}/{layout.N_PAIRS} pairs measured; no .modelvector written')
    print('  zero-weight pixel fraction per bin: '
          + ' '.join(f'{100 * bin_info[t]["f_empty"]:.2f}%' for t in sorted(bin_info)))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mocks', required=True, help='generator indices, comma separated (e.g. 3,7,12)')
    ap.add_argument('--run-tag', required=True, help='run tag of the map files')
    ap.add_argument('--out-tag', help='tag of the outputs (default: the run tag)')
    ap.add_argument('--site', required=True, help='site paths (nersc/site.json)')
    ap.add_argument('--settings', default=str(HERE / 'config' / 'run_settings.json'))
    ap.add_argument('--maps-dir', help='directory of the map files (default: output_dir of the site)')
    ap.add_argument('--out-dir', help='directory of the two-point files (default: twopoint_dir of the site)')
    ap.add_argument('--footprint', help='HealSparse footprint (default: footprint of the site)')
    ap.add_argument('--shear-keys', default='e1,e2',
                    help="maps to correlate: e1,e2 = shear (1+m) + shape noise (default); g1_map,g2_map = noiseless")
    ap.add_argument('--mask-min', type=float, default=0.0, help='keep footprint pixels with value > MASK_MIN')
    ap.add_argument('--allow-area-mismatch', action='store_true')
    args = ap.parse_args(argv)

    settings, site = mc.load_settings(args.settings), mc.load_site(args.site)
    maps_dir = args.maps_dir or site['output_dir']
    out_dir = args.out_dir or site['twopoint_dir']
    mc.assert_private_location(out_dir, 'two-point directory')
    footprint = args.footprint or site['footprint']
    shear_keys = tuple(args.shear_keys.split(','))
    nside = settings['nside_maps']
    out_tag = args.out_tag or args.run_tag

    foot_mask = load_footprint_mask(footprint, nside, args.mask_min)
    area = check_area(foot_mask, settings['footprint']['expected_area_deg2'], settings['footprint']['area_tolerance'],
                      args.allow_area_mismatch)
    print(f'footprint: {foot_mask.sum():,} pixels, f_sky = {100 * foot_mask.mean():.2f}%, area = {area:.1f} deg^2')

    for index in (int(s) for s in args.mocks.split(',')):
        t0 = time.time()
        label = f'{index:03d}'
        print(f'\n{"=" * 60}\nmock {label}')
        paths = [os.path.join(maps_dir, f'mock_{label}_bin{t}_nside{nside}_{args.run_tag}.npy')
                 for t in range(layout.N_TOMO)]
        if not any(os.path.exists(p) for p in paths):
            near = sorted(glob.glob(os.path.join(maps_dir, f'mock_{label}_bin0*')))
            print(f'  no map files of mock {label} with run tag {args.run_tag} in {maps_dir}; files of bin 0: '
                  + (', '.join(os.path.basename(p) for p in near) if near else 'none'))
            continue
        out_base = os.path.join(out_dir, f'xipm_mock{label}_nside{nside}_v0_rot0_{out_tag}')
        measure_mock(paths, foot_mask, out_base, shear_keys,
                     meta=dict(mock_index=index, footprint_path=footprint, mask_min=args.mask_min))
        print(f'mock {label} complete in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()

"""Shear maps and catalogues of a synthetic source sample, without a survey catalogue.

`lensing.make_WL_sample` places the mock on the positions, weights and shapes of a real catalogue. For a
survey that has none yet, the sources are drawn here: positions with probability proportional to the
source-clustering weighted density d_t(p) of the tomographic bin (`streamed_lensing.accumulate_wl_fields`),
Gaussian shape noise, and the shear of each source from the n(z)-weighted sums of its pixel.

Source clustering enters through the positions alone: the shear of a pixel is g_t / d_t, its noise is the
mean of the shape noise of the sources that fell in it, and no noise rescaling is applied.
"""
import healpy as hp
import numpy as np

FULL_SKY_ARCMIN2 = 41253.0 * 3600.0       # rounded full-sky area used for the number of sources


def sources_per_bin(ngal_glass, neff_total_arcmin2):
    """Number of full-sky sources of each bin: the total density split in proportion to sum_i n_ti."""
    ngal_glass = np.asarray(ngal_glass)
    return [int(neff_total_arcmin2 * FULL_SKY_ARCMIN2 * (np.sum(ngal_glass[t]) / np.sum(ngal_glass)))
            for t in range(len(ngal_glass))]


def _random_rotation(e1, e2, random_state):
    """`lensing.apply_random_rotation` with an explicit numpy RandomState (same numbers as the global state
    seeded with the same seed)."""
    rot_angle = random_state.random(size=e1.shape) * 2.0 * np.pi
    c = np.cos(rot_angle)
    s = np.sin(rot_angle)
    return e1 * c + e2 * s, -e1 * s + e2 * c


def sample_WL_bin(g1_tot, g2_tot, d_tot, nside_maps, n_gal, *, sigma_e, rng, rotation_seed, m=0.0,
                  ia1_tot=None, ia2_tot=None, ia_norm=None, do_catalog=False):
    """Maps (and catalogue) of one tomographic bin.

    Parameters
    ----------
    g1_tot, g2_tot, d_tot : arrays (npix,)
        Weighted shear sums and weighted density of the bin (`accumulate_wl_fields`: 'g1', 'g2', 'd').
    nside_maps : int
        NSIDE of the maps.
    n_gal : int
        Number of sources over the full sky (`sources_per_bin`).
    sigma_e : float
        Shape-noise dispersion per component.
    rng : numpy.random.Generator
        Draws the positions, the shape noise and the sub-pixel positions of the catalogue.
    rotation_seed : int
        Seed of the numpy RandomState that draws the random rotations of the shape noise.
    m : float
        Multiplicative shear bias; the signal is multiplied by 1 + m in maps and catalogue.
    ia1_tot, ia2_tot : arrays (npix,), optional
        Pure-NLA IA sums of the bin ('ia1', 'ia2'); the shear of a source is then
        g / d + ia / ia_norm. None: g / d (the IA term, if any, is inside g).
    ia_norm : float
        sum_i n_ti of the bin; required with ia1_tot, ia2_tot.
    do_catalog : bool
        Also return the catalogue.

    Returns
    -------
    maps_sim : dict of full-sky maps
        g1_map, g2_map : pixel mean of the shear of the sources, times 1 + m (0 in empty pixels);
        e1, e2 : g1_map, g2_map plus shape noise;
        e1n, e2n : an independent noise-only realisation (same amplitudes, other rotation);
        n_gal : sources per pixel (float32). Pixels with n_gal = 0 hold no shear and need zero weight.
    cats_sim : dict or None
        ra, dec [deg], e1, e2, w of every source (positions uniform within about one pixel size).
    info : dict
        n_gal, empty_fraction.

    The order of the random draws, including a rotation that is drawn and not used, is the one of the
    Roman DC2 generator of November 2026, so that its products are reproduced for the same seeds.
    """
    npix = 12 * nside_maps ** 2
    sigma_e = float(sigma_e)
    one_plus_m = np.float64(1.0) + np.float64(m)
    if not (len(g1_tot) == len(g2_tot) == len(d_tot) == npix):
        raise ValueError("g1_tot, g2_tot and d_tot must be full-sky maps at nside_maps")
    if (ia1_tot is None) != (ia2_tot is None) or (ia1_tot is not None and ia_norm is None):
        raise ValueError("ia1_tot, ia2_tot and ia_norm go together")

    prob = d_tot.copy()
    prob[prob < 0] = 0
    prob /= prob.sum()
    pix = rng.choice(npix, size=n_gal, p=prob)
    del prob

    es1_raw = rng.standard_normal(n_gal, dtype=np.float32) * sigma_e
    es2_raw = rng.standard_normal(n_gal, dtype=np.float32) * sigma_e
    rotations = np.random.RandomState(rotation_seed)
    es1, es2 = _random_rotation(es1_raw, es2_raw, rotations)        # noise-only maps
    rotations.random(size=n_gal)                                    # second rotation of the stream: unused
    es1a, es2a = _random_rotation(es1_raw, es2_raw, rotations)      # noise of e1, e2 and of the catalogue
    del es1_raw, es2_raw

    n_map = np.bincount(pix, minlength=npix).astype(np.float64)
    occupied = n_map != 0.

    g1_vals = g1_tot[pix] / d_tot[pix]
    g2_vals = g2_tot[pix] / d_tot[pix]
    if ia1_tot is not None:
        g1_vals = g1_vals + ia1_tot[pix] / np.float32(ia_norm)
        g2_vals = g2_vals + ia2_tot[pix] / np.float32(ia_norm)

    def pixel_mean(values):
        out = np.bincount(pix, weights=values, minlength=npix)
        out[occupied] /= n_map[occupied]
        return out

    g1_map = pixel_mean(g1_vals) * one_plus_m
    g2_map = pixel_mean(g2_vals) * one_plus_m
    maps_sim = {
        'g1_map': g1_map, 'g2_map': g2_map,
        'e1': g1_map + pixel_mean(es1a), 'e2': g2_map + pixel_mean(es2a),
        'e1n': pixel_mean(es1), 'e2n': pixel_mean(es2),
        'n_gal': n_map.astype(np.float32),
    }
    info = {'n_gal': int(n_gal), 'empty_fraction': float(1.0 - np.mean(occupied))}

    cats_sim = None
    if do_catalog:
        theta, phi = hp.pix2ang(nside_maps, pix)
        pix_size = np.sqrt(hp.nside2pixarea(nside_maps))
        theta += (rng.random(n_gal) - 0.5) * pix_size
        theta = np.clip(theta, 1e-9, np.pi - 1e-9)
        phi += (rng.random(n_gal) - 0.5) * pix_size / np.sin(theta)
        phi = np.mod(phi, 2 * np.pi)
        cats_sim = {'ra': np.degrees(phi), 'dec': 90.0 - np.degrees(theta),
                    'e1': g1_vals * one_plus_m + es1a, 'e2': g2_vals * one_plus_m + es2a,
                    'w': np.ones(n_gal)}
    return maps_sim, cats_sim, info

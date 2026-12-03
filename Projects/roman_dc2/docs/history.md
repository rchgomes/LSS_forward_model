# From the original scripts to this project

The mocks of the challenge were first made with a script built on a September 2026 version of the package
(it imported the package with `from ... import *` and redefined several of its functions). Between 18
November and 2 December 2026 that script and the measurement were debugged against theory; the result was the
`Nov23` set (`status.md`). This project is that generator reorganised: the reusable parts are package
modules, the Roman specifics are here, and the behaviours that caused the bugs are removed by construction.

## What was wrong in the released vectors

**Measurement.**

1. The whole sky was correlated instead of the footprint. The mask was built with `generate_healpix_map()`
   and `!= hp.UNSEEN`, which for a boolean HealSparse map (healsparse 1.11.1) marks every pixel as inside.
   Signature: point-to-point scatter of 0.2 to 0.4 of what the covariance predicts
   (sqrt(2330 / 41253) = 0.24).
2. Empty pixels had weight 1. They hold e1 = e2 = 0 and no count map was saved, so xi_ij was diluted by
   (1 - f_i)(1 - f_j). Signature: amplitudes of 0.91 to 0.96.

**Generator.** Baryon parameters passed to BaryonForge as log10 values; baryon files cached by name and
reused whatever the parameters; any error in a shell treated as "missing" and its replacement appended at the
end of the file, which moved every later shell to the wrong redshift; a harmonic round trip at unchanged
resolution in the baryonified path, which removed all power above 2 nside and produced delta < -1. Three
released vectors had amplitudes of 0.79, 0.50 and 0.28 because of these; after regeneration they are 0.97,
1.00 and 0.98.

## Where each fix of the November generator lives now

| # | Problem | Now |
|---|---|---|
| 1 | Baryon parameters given as log10 but used as linear values | Keys `log10_M_c`, `log10_eta`; `mock_config.baryon_values_linear` converts and checks the ranges |
| 2 | Baryon parameter file and baryonified shells reused by name | Product records (`products.py`); the baryonified density is redone when its values, the base-parameter file or the halo lightcone change. `maps.load_or_save_updated_params(check=True)` refuses a file written for other values |
| 3 | Bare `except` around a shell; replacements appended at the end | `maps.missing_shell_rows` with policy `high_z`; replacements at their own rows; any other error stops the run (`maps.make_density_maps`, `shell_stream`) |
| 4 | `map2alm`/`alm2map` at unchanged resolution in the baryonified path | `maps._baryonify_density_shell` resamples only when the resolution changes |
| 5 | `0.0 * baryonified_shell` on a path where the variable did not exist | Already gone in the package (`maps.baryonify_density_shells`) |
| 6 | No count map | `n_gal` in every map file; the measurement weights by it |
| 7 | Truth in a hand-maintained spreadsheet | Truth file written by the generator; `tools/compare_truth.py` |
| 8 | Source-clustering weight could be negative | `max(0, 1 + b delta)` in `streamed_lensing` |
| 9 | Catalogue without (1 + m), maps with | Same factor in both (`synthetic_sample`) |
| 10 | IA pivot, slab and dropped shells as literals | `ia` in `config/run_settings.json`, recorded in the truth |
| 11 | Shells without IA entered the slab mean | Excluded (`streamed_lensing`) |
| 12 | Dead code producing NaNs | Not ported |
| 13 | Unseeded random numbers | Seeds per (mock, bin) (`mock_config.mock_seeds`), per simulation for replacement shells |
| 14 | A new run overwrote or silently reused old outputs | Run tag in every name, and records: a product of another configuration stops the run |
| 15 | Longitude jitter of the catalogue without 1 / sin(theta) | Fixed (`synthetic_sample`) |
| 16 | Cache written into the read-only simulation directory | Cache directory per simulation under `cache_dir`; files written under a temporary name and renamed |
| 17 | Lensing loop not resumable | Checkpoints after every slab (`streamed_lensing`), with a signature of the run |
| 18 | Shells behind the last source shell processed | Skipped |
| 19 | Finished bins redone after a resubmission; half-written outputs | Bins with a current record are skipped; atomic writes |
| 20 | Truth in the source file | Private configuration file, no default, refused inside the repository |

Two consequences of the November patches no longer hold. Patch 19 skipped a finished bin whatever the
parameters were; a bin is now skipped only if its record matches the configuration. The resume test had
sandbox paths; it is `tests/test_streamed_lensing.py` in the package.

The lookup of replacement shells, `shells[::-1][np.where(shells_info['Step'] == step)[0][0]]`, which an
earlier review called a reversal bug, is consistent (`Step` runs from high to low redshift, the windows from
low to high) and has a unit test (`tests/test_density_shells.py`).

## Changes in the package made for this project

| Commit subject | Change |
|---|---|
| make_density_maps: replace only missing particle files, at their own row | `particle_shell_exists`, `missing_shell_rows`, `density_contrast_from_counts`; no bare `except` |
| Baryonified shells: no harmonic resampling at the native resolution | patch 4 |
| load_or_save_updated_params: check=True refuses a file written for other values | reuse stays the default (a draw made once per simulation is reused); the check is opt-in |
| Streamed density shells, resumable tomographic lensing sums, synthetic source sample | `shell_stream.py`, `streamed_lensing.py`, `synthetic_sample.py`; `maps.init_baryon_state` factored out |

The package's own `lensing.make_WL_sample` already applied (1 + m) to maps and catalogue alike, and its
`draw_params_from_specs` converts log10 specs: patches 1 and 9 were specific to the Roman script.

## Differences from the November generator that change numbers

- Gaussian replacement shells were unseeded in November and cannot be reproduced. A density file built here
  for a simulation with missing far shells differs from the November one in those rows; to reproduce a
  `Nov23` mock, adopt its density file (`--adopt density`).
- `ia_density_weighted = false` did not exist.
- Map keys `e1r_map0_ref`, `e2r_map0_ref`, `var_` are not written.

With the same density file and `ia_density_weighted = true`, the lensing sums and the sampled maps and
catalogues are bit-identical to those of the November generator at nside 32 (same seeds, same order of the
random draws, including one rotation that is drawn and not used). The baryonified density path was ported
onto the package's batched baryonification and was not compared bit for bit with the November script.

## Not carried over

The original and patched scripts, their diff, and the logs of the November runs are not in the repository;
the mock author has them in the handoff of 2 December 2026, together with the scan of missing steps of the V
runs.

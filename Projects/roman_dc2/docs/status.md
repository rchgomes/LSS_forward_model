# State of the `Nov23` data vectors, known issues, open items

As of 2 December 2026. The numbers are those of the November 2026 generator and measurement, before the port
into this repository; nothing has been regenerated with the code here. Results are given as ranges and counts
over the set of mocks only: the challenge is blind, and per-mock values stay with the mock author.

## Status

20 of the 21 released data vectors were regenerated with the patched generator and re-measured with the
corrected measurement (run tag `Nov23`). One vector was generated but its measurement was never validated.

Against theory at the truth values, with the pixel window (baryonified mocks are compared with
dark-matter-only theory, so their small-scale chi2 is expected to be high):

| Quantity | Range over the 20 vectors |
|---|---|
| Amplitude, bins 2-8 above 20' | 0.959 to 1.034 (errors 0.010 to 0.027) |
| chi2, bins 2-8 above 20' (448 points) | 362 to 682 |
| chi2, bins 2-8 all scales (840 points) | 711 to 1241 |
| chi2, pairs with bin 1, all scales (240 points) | 208 to 371 for 14 vectors; 452 to 1276 for 6 |
| chi2, pairs with bin 1 above 10' (160 points) | 136 to 195 for 17 vectors; 237 to 260 for 3 |
| chi2, pairs with bin 1 above 20' (128 points) | 108 to 166 |
| chi2, all 1080 points | 977 to 2654 |
| Scatter against the covariance, 4-10' / 13-40' / 55-131' | 0.74-1.01 / 0.86-1.16 / 0.72-1.22 |
| xi- data/theory at 4-12', dark-matter-only mocks | 0.98 to 1.01, one mock at 1.04 |
| xi- data/theory at 4-12', baryonified mocks | 0.87 to 0.99 |

- The lensing amplitude is right to a few per cent in all 20. The largest single deviation is 3.7 sigma low;
  two more are 2.5 sigma low. Combined (weighted mean, bins 2 to 8 above 20 arcmin): xi+ and xi- together
  0.986 +- 0.003; xi+ alone 0.999 +- 0.008; xi- alone 0.984 +- 0.004, in the dark-matter-only and in the
  baryonified subsets. So xi- is about 1.5% low above 20 arcmin, and the cause is not identified. The pixel
  window is far too small at these scales (0.4% in C_l at l of 900). Not tested: accuracy of halofit, mass and
  force resolution of the simulations, the band limit of the lensing transforms (3 nside - 1), baryons for
  the baryonified subset.
- The noise in the vectors matches the released covariance. It was about a factor of 3 too small in most of
  the originally released vectors, which were measured over the whole sky.
- 14 vectors agree with the model on all scales. 6 do not on small scales in the pairs with bin 1; all six are
  acceptable above 20 arcmin (issue 1).
- For comparison, the originally released vectors: scatter 0.2 to 0.4 above 13 arcmin for most, amplitudes
  0.91 to 0.96 for most and as low as 0.28, chi2 for all 1080 points up to 38,776.

**Truth table.** Five rows of the organisers' spreadsheet no longer describe the vectors: for four the IA
values were lowered on purpose, because the pairs with bin 1 could not be described by NLA at the original
values, and one row had the wrong cosmology (found by comparing the spreadsheet with the truth file the
generator writes). The corrected table is private.

## Known issues

### 1. Density-weighted intrinsic alignments

The `Nov23` mocks sum shear and IA over shells with weights n_i(z)(1 + b delta), b = 1, and give each source
the weighted sum divided by the weighted density. For the IA term the weight is the density field that
sources the alignment, which adds a term of order delta x tidal field that NLA does not have (the
density-weighting term of TATT, b_TA). It grows toward low redshift and small scales, which is why it shows
in bin 1.

Evidence from the two-parameter fits of `fit_ia_amplitude.py` (cosmology, eta1, m and dz fixed at truth; a
quick check, not a chain):

- With all 1080 points |A1| comes out larger than the input in all 20 vectors, by 6% to about 170%. The
  statistical ranges are tiny compared with the shifts.
- Dropping the pairs with bin 1 reduces the shift but does not remove it.
- With bins 2 to 8 above 20 arcmin the input is recovered within 2 sigma in 16 of 20; the other four are 2.1
  to 2.8 sigma off, two high and two low.
- The lensing amplitude of the dark-matter-only mocks stays within about 2% of 1 with all points, with one
  exception at 1.11, a mock whose xi- is 5 to 13% above the theory below 7 arcmin; halofit may be inaccurate
  for its cosmology (not checked).

A delta-NLA theory with b_TA between 0 and 2 did not rescue the extreme cases that have since been replaced.
Whether b_TA of about 1 describes the current vectors has not been tested; that test would decide whether the
released truth can be stated as "TATT with A2 = 0 and b_TA = 1".

How well bin 1 is described depends on the n(z)-weighted IA amplitude in bin 1 and on the signal-to-noise of
the mock; a threshold on the IA amplitude alone is only a rough guide.

What the code offers now: `ia_density_weighted` per mock, with no default. `false` accumulates the IA term
with weights n_i(z) and the lensing with n_i(z)(1 + b delta) and combines them per source (two more
accumulators of 8 x npix float32, about 13 GB at nside 4096). Using it for the challenge means regenerating
every mock. The alternatives are to keep the mocks, state in the release that the IA is density-weighted and
recommend a cut on pairs with bin 1 below 20 arcmin (participants fitting NLA still get a biased A1), or
`bias_sc = 0`. No mock has been generated in the pure-NLA mode yet.

### 2. Pixel window

The maps are at nside 4096 and the measurement correlates pixels. Averaged over the dark-matter-only mocks
(except the one mentioned above) and over the pairs among bins 4 to 8, xi- is 13% below a theory without
window at 2.9 arcmin, 5% below at 3.9 and 5.2 arcmin and 2% below at 7 to 9 arcmin. With the Gaussian window
in the theory the same ratios are 0.98, 1.01, 0.99, 1.00, 0.99. xi+ is within 2% of the no-window theory
except in the first theta bin, where it is 4% high (not looked into). The release should tell participants to
include the window or to mask xi- below about 6 arcmin. Measuring from the catalogues would not remove it:
the shear itself is sampled on the pixel grid.

### 3. Baryons are not validated against a baryon model

The suppression of xi- at 4 to 12 arcmin relative to dark-matter-only theory ranges from none to 13% over the
baryonified mocks; the trend with M_c is in the expected direction but not monotonic (theta_ej and eta vary
too). Not done:

- a prediction of the suppression from the same baryonification model (a rough estimate with CCL's
  `BaryonsSchneider15` for one mock gave several times the observed suppression, but that is another
  parametrisation and not a test);
- a shell-level check that the baryonified density differs from the dark-matter-only one as intended (ratio
  of angular power spectra of one shell).

Design facts for the release notes: only haloes above 10^13 Msun/h below z = 1.5 are baryonified, and a shell
with fewer than two haloes is written unchanged.

### 4. Covariance

- The 4560 realizations are not independent (24 footprints per simulation). An earlier estimate of the
  effective number was about 2200; it was not re-derived. With N = 2200 the Hartlap factor lowers the chi2
  values above by a further factor of about 0.76 for 840 points, 0.88 for 448 and 0.67 for 1080
  (`validate_dv.py --n-real 2200`).
- It is computed at one cosmology, so it is too large for low-signal cosmologies and somewhat small for
  high-signal ones.
- An earlier comparison found the sample covariance about 20% larger than an analytic one (not revisited).
- The scatter test being close to 1 for the regenerated vectors is the evidence that the covariance describes
  a 2330 deg^2 footprint with this shape noise.

### 5. Inconsistencies in the challenge repository

- `dc2.dataset` has `theta_max_arcmin = 250`; the measurement and the README use 200.
- The README says 37.78 galaxies per arcmin^2 "per redshift bin"; it is the total over the 8 bins.
- The IA pivot (0.67), the baryonification limits, the pixel window and the density-weighted IA are not
  documented there.
- The first two theta values listed in `cov_sim.dat` are off by 1.7% and 2.6% from the regular grid (from an
  earlier review; not re-checked).

### 6. Simulation lightcones

A scan of the 507 V runs (by the mock author, November 2026) found particle files missing as follows:

| Runs | What is missing |
|---|---|
| 211 | the 10 to 14 highest-redshift steps: everything above a redshift between 3.71 and 4.00 |
| 131 | 90 to 100 of the steps: everything above a redshift of 0.01 (130 runs) or 0.1 (1 run) |
| 133 | all 100 steps |
| 3 | steps with numbers above 100, i.e. another step numbering |
| 29 | no `z_values.txt` |

So 211 of the V runs have a lightcone that is complete below a redshift of about 3.7, and 264 have none to
speak of. There is no scan of the U runs.

For the first group the missing shells are replaced by Gaussian fields with the CAMB spectrum. The n(z) file
ends at z = 3.05, so the weight on them should be negligible, but the lensing log of November reports the last
shell with sources as the last row of the lightcone, and the weight was never printed. The generator now
writes it to the truth file (`nz_weight_on_replacement_shells`) and stops when it exceeds
`max_nz_weight_on_replacement_shells` (1%) in any bin. The November generator had no such limit: it accepted
any set of missing shells that was contiguous from the far end, which includes a lightcone without a single
particle file. The handoff of the November work states that the V simulations used for the challenge are of
the first group (lowest missing redshift close to 4). A Gaussian mock would not stand out in the amplitude
test above 20 arcmin, since the replacement shells have the right power spectrum, so the truth files of a
regeneration are the place to confirm it.

## Open items

1. Validate the one vector that was generated but not validated.
2. Decide on the IA treatment (issue 1) and test delta-NLA with b_TA of about 1 against the current vectors.
3. Read `nz_weight_on_replacement_shells` from a truth file of a V simulation, and scan the U runs for
   missing steps (issue 6).
4. Baryon validation (issue 3).
5. Update the released truth table and the challenge repository's documentation (issue 5); replace the
   released `.modelvector` files.
6. Archive the maps and truth files off scratch, privately.
7. Check halofit against a better nonlinear model for the mock mentioned in issue 1.
8. Find the cause of the 1.5% deficit of xi- above 20 arcmin.
9. Run this version at nside 4096 on NERSC for one mock of the `Nov23` set with its density file adopted, and
   compare the maps with the November ones (expected: identical). Record the environment (`conda env export`
   of `gowerst2`; the GLASS version there is not known).
10. Check that `nz_Roman_DC2.npy` on NERSC holds the distributions of `data/DC2.nz`, and that the baryon
    base-parameter file used in November has the checksum in `config/large_inputs.json`.

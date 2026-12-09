# Pipeline, products and conventions

Getting one of the conventions below wrong produces a failure that looks plausible, so they are written out.
None of them is per-mock truth.

## 1. Configuration

| File | Owner | Content |
|---|---|---|
| mock configurations (`--mock-configs`, private) | mock author | per mock: `sim_code`, `A_IA`, `eta_IA`, `m[8]`, `dz[8]`, `ia_density_weighted`, `baryons` (`null` or `log10_M_c`, `theta_ej`, `log10_eta`) |
| `config/run_settings.json` | project | resolution, bins, source density, shape noise, `bias_sc`, IA pivot and slab, baryonification limits, missing-shell policy, seed, expected footprint area |
| `nersc/site.json` | site | simulations, n(z), baryon base parameters, cache, outputs, two-point files, footprint |

Units are in the key names. `log10_M_c` and `log10_eta` are converted to the linear values BaryonForge takes,
and the result is checked (10^10 < M_c < 10^17 Msun, 0 < eta < 1): in the original script the log10 values
were passed as they were. A configuration with a missing or unknown key is rejected; nothing has a default.

## 2. Stages of `make_mocks.py`

| Stage | Product | Depends on |
|---|---|---|
| density | `CACHE/SIM/delta_{nside}.npy`: density contrast of every shell, low to high redshift, float32, written row by row | simulation, steps, nside, missing-shell policy, seed |
| density (baryonified mocks) | `CACHE/SIM/halo_catalog.parquet`; `CACHE/SIM/delta_b_{nside}_mock{NNN}_{TAG}.npy`; `sys_baryo_mock{NNN}_{TAG}.npy` | the above, halo lightcone, baryon values, base-parameter file, mass cut |
| truth | `OUTPUT/truth_mock_{NNN}_{TAG}.json` | everything |
| lensing | checkpoints in `CACHE/SIM/wl_ckpt_mock{NNN}_{TAG}/` (removed at the end) | density, n(z), mock configuration, settings |
| sample | `OUTPUT/mock_{NNN}_bin{t}_nside{nside}_{TAG}.npy` and `..._catalog_...` | lensing sums, seeds of the bin |

`--stages density` or `--stages density,lensing` stops early. Shells are streamed: only one slab of shells and
the per-bin sums are in memory (the November run peaked at 159 GB at nside 4096 with 8 bins).

**Density.** At the native resolution the particle counts are used as they are; a change of resolution is
done in harmonic space. Rows are in the order of the radial windows (low to high redshift): row `i` is step
`shells_info['Step'][::-1][i]`. A shell without particle file is replaced by a Gaussian field with the CAMB
spectrum at its own row, and only if every higher-redshift shell is missing too. Before a density file is
built, the n(z) weight of every bin on the shells that would be replaced is compared with
`max_nz_weight_on_replacement_shells`; above it the run stops.

**Baryonification.** Haloes above 10^13 Msun/h below z = 1.5 (`baryons` in the settings); the three
configured parameters replace `M_c`, `theta_ej`, `eta` of `Data/Baryonification_default_parameters.npy`; a
shell with fewer than two haloes is left unchanged.

**Lensing** (`LSS_forward_model/streamed_lensing.py`). GLASS multi-plane convergence shell by shell; shear
from the convergence with band limit 3 nside - 1. Per bin `t`, with `n_ti` the n(z) weight of shell `i` and
`w_ti = max(0, 1 + b_t delta_i)` the source-clustering weight:

```
ia_density_weighted = true     g_t = sum_i n_ti w_ti (gamma_i + IA_i)        d_t = sum_i n_ti w_ti
ia_density_weighted = false    g_t = sum_i n_ti w_ti gamma_i                 a_t = sum_i n_ti IA_i
```

`IA_i = F_nla(z_i) x` tidal shear of the density averaged over the slab that contains shell `i`;
`F_nla = -A_IA C1 rho_crit Omega_m / D(z) ((1 + z) / (1 + z0))^eta_IA` with `z0 = 0.67`. The nearest
`drop_first` shells have no IA and do not enter the slab mean. Shells behind the last shell with sources are
not processed. Photo-z shifts enter through the weights: `n_i(z) -> n_i(z - dz_i)`.

**Sampling** (`LSS_forward_model/synthetic_sample.py`). The 37.78 sources per arcmin^2 are the total over the
8 bins, split in proportion to the integrals of the n_i(z). Positions are drawn with probability proportional
to `d_t`. The shear of a source is `g_t / d_t` of its pixel (plus `a_t / sum_i n_ti` for pure NLA), times
`1 + m_t`, in maps and catalogue alike. Shape noise is Gaussian with 0.26 per component.

Maps of a bin (dict in the `.npy`):

| Key | Content |
|---|---|
| `g1_map`, `g2_map` | pixel mean of the shear of the sources, times 1 + m; 0 in empty pixels |
| `e1`, `e2` | the same plus shape noise: what the measurement correlates |
| `e1n`, `e2n` | an independent noise-only realization |
| `n_gal` | sources per pixel; pixels with 0 hold no shear and need zero weight |

The November files also had `e1r_map0_ref`, `e2r_map0_ref` and `var_`; nothing read them and they are not
written any more. Catalogue: `ra`, `dec` [deg] (uniform within about a pixel), `e1`, `e2`, `w`.

**Sign convention.** `g1 = -Re(gamma)`, `g2 = +Im(gamma)` of `glass.lensing.from_convergence`. The
measurement uses g1 = `e1`, g2 = `e2` with no flip, at ra = phi, dec = pi/2 - theta of the HEALPix pixel
(`tests/test_measure.py` checks that this gives xi- of the input spectrum).

**Truth file.** Written by the generator from what the code uses: cosmology read from the simulation, IA, m,
dz, `bias_sc`, the IA treatment and slab, baryon values as configured and as passed to BaryonForge, seeds,
checksum of the n(z) file, replaced rows and the n(z) weight on them, git hash. It is the reference for the
truth table (`tools/compare_truth.py`).

## 3. Measurement

TreeCorr `GGCorrelation`, pixels as points, 15 logarithmic bins from 2.5 to 200 arcmin, `bin_slop = 0.1`,
weights = `n_gal`. Three guards, each for a problem of the originally released vectors:

- the footprint mask is built from the valid pixels of the HealSparse map, the area is printed, and the run
  stops unless it is within 5% of 2330 deg^2 (the old code correlated the whole sky);
- pixels without sources get zero weight (with weight 1 they diluted xi_ij by (1 - f_i)(1 - f_j));
- one stated sign convention.

## 4. Data vector

Length 1080: xi+ (540) then xi- (540). Within each, the 36 pairs in the order (0,0), (0,1) ... (0,7), (1,1)
... (7,7), 15 values of theta per pair. Geometric centres of the theta bins: 2.9, 3.9, 5.2, 7.0, 9.3, 12.5,
16.7, 22.4, 29.9, 40.1, 53.7, 71.9, 96.3, 129, 172.8 arcmin. A `.modelvector` file has 2115 lines
`index value`; lines from 1080 on are zero padding for the 3x2pt layout. "Bin 1" in the documents is the
lowest-redshift bin, index 0 in code.

## 5. Theory used for the validation (`dc2_theory.py`)

- pyccl with CAMB transfer functions and halofit (dark matter only); the November values were computed with
  pyccl 3.3.6 and CAMB 2.0.5.
- Omega_m of the truth table is total matter, including massive neutrinos.
- NLA with A(z) = A1 ((1 + z) / (1 + z0))^eta1, pivot z0 = 0.67.
- xi_ij is multiplied by (1 + m_i)(1 + m_j).
- n_i(z) -> n_i(z - dz_i): the mean redshift moves by +dz_i.
- The model is averaged over each theta bin (area weighting).
- Optional pixel window of the nside-4096 maps, Gaussian approximation W_l = exp(-l^2 Omega_pix / 24),
  applied as C_l W_l^2.
- n(z): `data/DC2.nz`, 62 rows, z from 0 to 3.05; mean redshifts 0.347, 0.601, 0.814, 0.982, 1.151, 1.301,
  1.501, 2.099. The generator on NERSC read `nz_Roman_DC2.npy` (`nersc/site.json`); that the two files hold
  the same distributions has not been checked here.

## 6. Covariance

`cov_sim.dat` of the challenge repository is a sample covariance from 4560 realizations: 190 simulations x 3
random rotations x 8 non-overlapping footprints (`tools/compute_covariance.py`). The chi2 values of
`validate_dv.py` include the Hartlap factor (N - p - 2)/(N - 1) with N = 4560 by default (`--n-real`). The
1080 x 1080 matrix is not in the repository; `config/large_inputs.json` has its checksum.

## 7. What `validate_dv.py` reports

- **amp**: best-fit amplitude data/theory for bins 2 to 8 above 20 arcmin (448 points). This subset is
  insensitive to IA in bin 1, to the pixel window and to baryons, so it tests the lensing itself.
- **chi2** for that subset, for bins 2 to 8 on all scales (840), for the eight pairs with bin 1 (240; above
  10 arcmin, 160; above 20 arcmin, 128), and for all 1080 points.
- **scatter**: rms of the second differences in theta of (data - theory), divided by what the covariance
  predicts for the same combination, at 4 to 10, 13 to 40 and 55 to 131 arcmin. About 1 means the noise in
  the vector is the noise the covariance describes; a vector measured over the whole sky gives about 0.24.
- **xi- ratio**: mean data/theory of xi- at 4 to 12 arcmin over the 15 pairs among bins 4 to 8, where baryonic
  suppression shows.
- **A_eff bin 1**: the n(z)-weighted mean of A(z) in bin 1.

Thresholds used in November, for a vector that is right: amplitude 0.96 to 1.03 (errors 0.010 to 0.027),
scatter 0.7 to 1.2, chi2 per point of the pairs with bin 1 above 20 arcmin below about 1.3.

# Roman CPIP Data Challenge 2: cosmic-shear mocks

Full-sky weak-lensing mocks of the Roman High Latitude survey from the Gower St 2 simulations, and the xi+/xi-
data vectors of the cosmic-shear Data Challenge 2 measured from them. This project is the organised version of
the generator used for the challenge in November 2026 (run tag `Nov23`); `docs/history.md` says what changed
on the way and what was checked.

```
Gower St 2 lightcone shells (PKDGRAV, nside 4096)
   |  make_mocks.py INDEX                      private mock configuration
   |    density shells (dark matter, or baryonified with BaryonForge)
   |    multi-plane lensing (GLASS) + NLA intrinsic alignments from slab-averaged density
   |    per bin: n(z)-weighted sums, sources drawn from the weighted density, shape noise
   v
full-sky maps and catalogues per tomographic bin, truth_mock_{NNN}_{TAG}.json
   |  measure_2pcf.py                          survey footprint, TreeCorr
   v
xipm_mock{NNN}_...{TAG}.npy and .modelvector (1080 values)
   |  dc2_theory.py, validate_dv.py, fit_ia_amplitude.py      private truth table, covariance
   v
chi2 table against theory at the truth values
```

## The challenge is blind

Nothing that holds or is derived from the truth goes into this repository: the mock-configuration file, truth
tables, the `truth_mock_*.json` files the generator writes, theory vectors computed at the truth, validation
tables, and measured vectors named by generator index. No truth values in code, comments, tests, commit
messages, issues or documentation, and no defaults that encode which mocks exist or which are baryonified.

What enforces it:

- the mock configurations are read from a file given by `--mock-configs` or `ROMAN_DC2_MOCK_CONFIGS`; there is
  no default, and a path inside the repository is refused (also for the cache, output, two-point, theory and
  result locations);
- the repository holds templates with fake values only (`config/*_TEMPLATE.json`);
- `tests/test_config.py::test_no_truth_in_the_repository` fails if a file with the name of a private product
  is in the tree, or if a template holds anything but the fake values;
- `.gitignore` lists the patterns. It is a safety net, not a substitute for keeping the files elsewhere.

Products are named by the **generator index** of the mock. The released data vectors use another numbering;
the mapping is private and is not known to this code. A measured vector named by generator index, set next to
the released files, would reveal it.

## Layout

| Path | What it is |
|---|---|
| `make_mocks.py` | Generator: one mock per call, in stages with recorded products. |
| `measure_2pcf.py` | xi+/xi- of the 36 bin pairs on the footprint. |
| `dc2_theory.py`, `validate_dv.py`, `fit_ia_amplitude.py` | Theory vector, chi2 table, two-parameter IA check. |
| `dc2_layout.py` | Layout of the data vector, shared by measurement, theory and validation. |
| `mock_config.py`, `products.py` | Configuration schema and checks; product records. |
| `config/run_settings.json` | What all mocks share: resolution, source density, shape noise, source-clustering bias, IA pivot and slab, baryonification limits, seed. |
| `config/mock_configs_TEMPLATE.json`, `config/truth_table_TEMPLATE.json` | Formats of the two private files, fake values. |
| `config/large_inputs.json` | Checksums of inputs that are not in the repository (covariance, footprint). |
| `data/DC2.nz` | Source redshift distributions of the 8 bins (public in the challenge repository). |
| `nersc/` | Paths, batch scripts and site notes for Perlmutter. |
| `tools/` | Legacy-configuration converter, footprint check, IA slab scan, covariance, truth-table check. |
| `docs/` | `pipeline.md` (stages, products, conventions), `status.md` (state of the `Nov23` vectors, known issues, open items), `history.md` (what was wrong in the original scripts and where each fix lives now). |
| `tests/` | `pytest Projects/roman_dc2/tests` from the repository root. |

The reusable parts are in the package, with no survey specifics: `LSS_forward_model/shell_stream.py` (density
shells streamed to disk), `streamed_lensing.py` (resumable tomographic sums), `synthetic_sample.py` (sources
without a survey catalogue).

## Running

Environment: the package with its dependencies, plus `treecorr` and `healsparse` for the measurement
(`pip install -e .[two-point,survey-masks]`).

1. **Private configuration.** Copy `config/mock_configs_TEMPLATE.json` to a private location and fill it in.
   Every key is required for every mock; in particular `ia_density_weighted` has no default (below). The file
   of the November 2026 generator is converted with

   ```bash
   python tools/convert_legacy_config.py OLD.json NEW.json --ia-density-weighted true
   ```

2. **Generate** (NERSC: `nersc/gen_mocks.slurm`, one node per mock):

   ```bash
   export ROMAN_DC2_MOCK_CONFIGS=/private/path/mock_configs.json
   python make_mocks.py INDEX --site nersc/site.json --run-tag TAG
   ```

   The job is resumable: the lensing loop writes a checkpoint after every slab, and finished bins are skipped.
   After a time limit, submit the same command again.

3. **Measure** (NERSC: `nersc/measure_mocks.slurm`):

   ```bash
   python measure_2pcf.py --mocks INDEX[,INDEX...] --run-tag TAG --site nersc/site.json
   ```

4. **Validate**, anywhere with pyccl and CAMB, with private inputs and outputs:

   ```bash
   python dc2_theory.py --truth /private/truth_table.json --nz data/DC2.nz --out /private/theory_vectors
   python validate_dv.py --truth /private/truth_table.json --cov /path/cov_1080x1080.npy --nz data/DC2.nz \
          --theory /private/theory_vectors --vectors /private/data_vectors --out /private/results.csv
   python fit_ia_amplitude.py --truth /private/truth_table.json --cov /path/cov_1080x1080.npy --nz data/DC2.nz \
          --dv <final DV number> --vector /private/data_vectors/<file>.modelvector
   python tools/compare_truth.py --truth /private/truth_table.json --truth-dir OUTPUT_DIR --run-tag TAG
   ```

   The truth table is keyed by final data-vector number and holds the mapping to generator indices
   (`config/truth_table_TEMPLATE.json`). `compare_truth.py` checks its rows against the truth files the
   generator wrote, which is how a wrong row of the hand-maintained table was found in November.

## Products and their records

Every product has a record `<product>.meta.json` with the hash of everything it depends on. A stage reuses a
product only if the hash matches the current run:

| State of the product | What happens |
|---|---|
| does not exist | it is made |
| record matches | it is reused |
| record of another configuration | the run stops; use another `--run-tag`, move the product away, or `--overwrite` |
| no record | the run stops; `--adopt density,halo_catalog` accepts files of those two kinds as they are |

Products are written under a temporary name and renamed, and the record is written after the product, so an
interrupted job leaves nothing that looks complete. Records of products that depend on the mock configuration
hold the hash only.

Maps of the November 2026 generator have no record, so they are never mixed with new ones under the same tag.
Its density files (`delta_4096.npy`) and halo lightcones (`halo_catalog.parquet`) have the names used here
and can be adopted.

## Choices that are explicit in this version

- **Density-weighted IA or pure NLA** is set per mock by `ia_density_weighted` and written to the truth file.
  `true`: the IA term is inside the source-clustering weighted sum, as in the `Nov23` mocks; with source
  clustering this adds a density-weighting term (delta x tidal field) that NLA does not have. `false`: the IA
  term is accumulated without the clustering weight (pure NLA); source clustering still acts on the
  gravitational shear. The two are the same mock for `bias_sc = 0`. See `docs/status.md`, issue 1.
- **IA slab**: the tidal field comes from the density averaged over `ia.slab_shells = 5` adjacent shells, with
  no IA in the `ia.drop_first = 3` nearest shells (`config/run_settings.json`, recorded in the truth).
  `tools/choose_ia_slab.py` shows how large the NLA ellipticity gets for other slab sizes.
- **Missing particle shells** are replaced by Gaussian fields only at the high-redshift end of the lightcone
  (`missing_shells = "high_z"`); a missing or unreadable shell anywhere else stops the run. So does a
  lightcone whose missing shells carry more than `max_nz_weight_on_replacement_shells` (1%) of the n(z) weight
  of a bin: about half of the V runs have no particle shells at all (`docs/status.md`, issue 6), and a mock
  built on one of them would otherwise be a Gaussian mock. The truth file records the replaced rows and the
  weight on them.
- **Seeds**: positions, shape noise and rotations of bin `t` of mock `i` use the seeds of the November
  generator (`mock_config.mock_seeds`). Replacement shells have a seed per simulation; in November they were
  unseeded.

Left to the mock author, and configurable or documented rather than decided here: pixel window in the theory
or a scale cut on xi- (`docs/status.md`, issue 2), and the effective number of realizations of the
covariance (`validate_dv.py --n-real`).

## What was checked

- Given the same density file, the lensing sums and the sampled maps and catalogues of this code are
  bit-identical to those of the November 2026 generator, in the density-weighted mode it used (compared at
  nside 32, including a run killed and resumed from a checkpoint). The baryonified density path was not
  compared bit for bit.
- A synthetic mock made of Gaussian shells, generated, measured and compared with `dc2_theory.py` at
  nside 128 (`tests/test_end_to_end.py`): above 62 arcmin the amplitude data/theory of xi- is
  0.995 +- 0.002 over six realizations and that of xi+ 0.957 +- 0.018 (xi+ is dominated by the largest scales
  at this resolution; the test tolerances reflect the scatter of one realization).
- Nothing here has been run at nside 4096 or on NERSC. The timings and memory in `nersc/CLAUDE.md` are those
  of the November generator.

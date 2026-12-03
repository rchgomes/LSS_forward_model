# Roman DC2 on NERSC Perlmutter: site notes

- Batch settings that work (`gen_mocks.slurm`, `measure_mocks.slurm`): `-A des -C cpu -q regular --nodes=1
  --exclusive --mem=0 --cpus-per-task=128 --ntasks=1`, `module load python`, `conda activate gowerst2`, plain
  `srun python -u`. Do not set OpenMP environment variables and do not pass `--cpu-bind`: a job believed to
  have used `srun -c 256 --cpu-bind=none` with OpenMP variables spent more than 31 h in the lensing loop that
  takes 71 min with the settings above.
- Cost of one dark-matter-only mock at nside 4096 (November 2026): density file 17 min (first mock of a
  simulation only), lensing loop 71 min (20 slabs of 5 shells, 3.1 min each, 26 s per checkpoint), sampling
  3.2 h (24 min per bin), peak memory 159 GB. There is no timing for the baryonification stage.
- The simulations under `/global/cfs/cdirs/m5099/GowerSt2/` are read-only for this account: nothing is
  written there. The cache is under `cache_dir` of `site.json`, one directory per simulation.
- `cache_dir`, `output_dir` and `twopoint_dir` are on `pscratch`, which is purged. Nothing there is archived
  unless someone did it. Maps, catalogues, `truth_mock_*.json`, two-point files and `.modelvector` files are
  private (blind challenge): archive them to a private location, never into a repository.
- The private mock-configuration file is given by `ROMAN_DC2_MOCK_CONFIGS`. It has no default and must be
  outside the repository; the code refuses a path inside it.
- The `z_values.txt` of these runs are in the package dialect (distances in Mpc), so halo lightcones built
  before the units fix of `docs/halo_lightcone_inputs.md` are not affected by it.
- The GLASS version of the `gowerst2` environment is not recorded. The lensing checkpoints store the
  attributes of `glass.lensing.MultiPlaneConvergence`: after a GLASS update run
  `pytest tests/test_streamed_lensing.py` before trusting a resumed job, and record `conda env export`.

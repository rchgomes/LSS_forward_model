# Roman DC2 project: agent instructions

- The challenge is blind. Nothing that holds or is derived from the truth goes into the repository: mock
  configurations, truth tables, `truth_mock_*.json`, theory vectors at the truth, validation tables, measured
  vectors named by generator index. No truth values in code, comments, tests, commit messages, issues or
  documentation, and no defaults that encode which mocks exist or which are baryonified. Results are stated as
  ranges and counts over the set of mocks only (`docs/status.md`).
- Products are named by generator index. The mapping to the released data-vector numbers is private: do not
  ask for it, and do not write code that needs it outside the private truth table.
- The private files are read from paths given on the command line or by `ROMAN_DC2_MOCK_CONFIGS`; never copy
  them into the working tree, and never weaken `mock_config.assert_private_location` or
  `tests/test_config.py::test_no_truth_in_the_repository`.
- A product is reused only if its record matches (`products.py`). Do not add "exists, therefore reuse".
- Scientific choices that belong to the mock author are configuration, not code: IA treatment
  (`ia_density_weighted`, no default), IA slab, pixel window or scale cut, effective number of covariance
  realizations. Do not settle them silently.
- The seeds and the order of the random draws reproduce the November 2026 generator; a change there changes
  every mock (`docs/history.md`).
- Tests: `pytest Projects/roman_dc2/tests` from the repository root (needs `treecorr` and `healsparse`).
- Site notes: `nersc/CLAUDE.md`.

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Propagate spin multiplicity to the TBLite (xTB) backend. FAMEX previously
  passed factory `mult` while `TBLitePotential` only read `multiplicity`, so
  open-shell systems were effectively treated as closed-shell.
- Attach calculators before writing charge/spin in DHS TS setup so defaults
  reach the backend the same way as growing string.
- Report the Orb default model (`orb-v3-conservative-omol`) from
  `CalculatorManager.get_effective_model_name()` when `--model-name` is omitted.
- Reject `npoints < 2` for linear and geodesic interpolation (IDPP already did).
- Reject `atoms=None` in `MockCalculator.calculate` with a clear `ValueError`.
- Map out-of-range XYZ frame reads to `ValueError` instead of ASE
  `StopIteration`, and select single frames via ASE indices so later frames
  are not parsed.
- Keep NEB/path batch evaluation disabled for the rest of a run after a batch
  API failure so sequential fallback stays sticky.
- Skip a redundant energy evaluation when restarting an RFO TS loop mid-run,
  and reuse cached forces for the final TS convergence check when available.

### Changed

- `FrequencyAnalysis.calculate_hessian` is typed to return `np.ndarray | None`
  (`None` for `direct_frequencies`). Callers that need a matrix should use the
  new `require_hessian` helper. `Explorer.calculate_frequencies(save_hessian=True)`
  raises if no Hessian was produced.
- CLI `--interp` choices are taken from `INTERPOLATION_REGISTRY` so CLI and
  Python interpolation methods stay aligned.

### Improved

- Shared backend load-exception handling, charge/multiplicity resolution, and
  availability reason logic across potentials and checkers.
- Chunked SHA-256 hashing for model-cache checksum verification (lower peak
  memory on large checkpoints).
- Mechanical cleanup across analysis, backends, CLI helpers, I/O, optimizers,
  and strategies (dead imports, duplicated helpers, logging on silent
  fallbacks).

## [0.5.0] - 2026-12-01

- Package version bumped to 0.5.0 (Development Status: Beta).
- Tighter publish gate: lint, mypy, tests, build, and twine check before PyPI upload.
- Version sync test between `pyproject.toml` and `famex.__version__`.
- Pre-commit Ruff aligned with CI (0.14.x).

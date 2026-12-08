# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.3] - 2026-12-08

### Changed

- Unified logging/exception/constant cleanup across analysis, potentials, CLI, and strategies.
- Shared `CALCULATION_ERRORS`, reaction-SMILES policy helpers, and TS frequency finalize helper.
- Growing-string / IRC reuse band and batch energies; CLI frequency validation runs once.
- TorchSim memory cache keys are stable (not `id(model)`); disk cache sanitize on clear/info.

### Fixed

- Autoselect Hessian path now runs `validate_hessian`.
- Circular imports for `famex.io.path_manager` and `famex.io.reaction_policy`.
- `info["mult"]` spin fallback restored for TorchSim/charge-spin extraction.

## [0.6.2] - 2026-12-07

### Changed

- Calculator cache keys omit `verbose` (logging only); charge/spin remain keyed.
- Timing for Hessian work uses `time.perf_counter()`.
- Constraint parsing cache keys on `id(atoms)` so identical formulas with
  different geometries do not collide.
- CLI no longer re-validates structure compatibility before Explorer/strategy
  validation.
- Hot paths vectorized: inertia tensor, min pairwise distance (`pdist`),
  geodesic distance refinement, hydrogen distance pairing, and batch Hessian
  row assembly.
- `clear_all_caches()` clears only via `UnifiedCache.clear_all()`.
- TS guess refinement reuses frequency analysis for validation when frequencies
  were already computed; IRC reuses a validated `FrequencyAnalysis` instead of
  re-diagonalizing.

### Fixed

- `FrequencyAnalysis._ensure_calculated` no longer overwrites a Hessian set via
  `set_hessian()`.
- Hessian frequency comparison applies the same T/R projection as
  `FrequencyAnalysis`.
- Model cache reads sanitize/validate metadata filenames before open/unlink.
- SO3LR `calculate(properties=None)` fills energy/forces results.
- Orb no longer leaves process-global `torch._dynamo.config.disable` mutated;
  disable is scoped around analytical Hessian evaluation.
- TBLite stdout/stderr suppression is serialized with a lock.
- `Explorer.from_file` warns when dropping frames beyond the first.
- Local optimization honors the run `verbose` argument for optimizer kwargs.
- IRC endpoint polish respects `local_optimizer_name` (batched LBFGS only for
  LBFGS).
- DHS stops the bracket when constrained minimization fails to converge.
- `validate_ts_structure` attaches calculators with `needs_hessian=True`.

## [0.6.1] - 2026-12-07

### Added

- Optional TorchSim packed multi-structure evaluation (`famex.potentials.torchsim_batch`)
  with GPU capacity gating, OOM/serial fallback, and batched independent LBFGS.
  MACE, Orb, PET, and UMA adopt the shared mixin; AIMNet2 adds a native stacked
  TorchScript `calculate_batch`.
- Symmetry-reduced finite-difference Hessians via libmolsymm `DisplacementSet`
  (`famex.analysis.symmetry_fd`), wired into `HessianCalculator` and
  `FrequencyAnalysis` when molecular symmetry projection is active.
- Strategy/path batching: NEB bands, GSM perpendicular relaxation and endpoint
  LBFGS, DHS bracket energies, IRC dual-direction lockstep forces / endpoint
  polish, minima-interpolate path LBFGS, and `PathManager.path_energies` issue
  one packed eval per iteration when the calculator supports it.
- `SymmetryCalculatorWrapper.calculate_batch` projects batched forces (and
  Hessians when present).

### Changed

- UMA analytical Hessians support only FairChem's Hessian task (`method='auto'`);
  legacy local autograd method names are rejected.
- FIRE NEB step capping uses the largest per-atom displacement (not the whole
  band Euclidean norm).
- Translation/rotation basis construction filters QR-dependent columns so linear
  molecules keep five vibrational modes after projection.

### Fixed

- TorchSim `atoms_to_state` charge/spin plumbing works on both older releases
  (info fields only) and newer ones that require `system_extras_map`.

## [0.6.0] - 2026-12-07

### Added

- Official support and CI coverage for Python 3.13 and 3.14 (3.11–3.14).
- PEP 508 environment marker on the `orb` extra so `famex[orb]` resolves only
  on Python 3.12+.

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
- Use the true Richardson δ-ratio when assembling finite-difference Hessians,
  restore `delta2` after alternate-δ runs, and centralize post-assembly
  symmetrize/project via `finalize_assembled_hessian`.
- Set IRC `converged` from per-branch local minimization instead of always
  reporting success.
- Stop DHS when the bracket distance is already within tolerance.
- Honor CLI `--dhs-small-step` default (`DEFAULT_DHS_SMALL_STEP`, 0.05) instead
  of accidentally using `DEFAULT_FMAX`.
- Reject reactant/product endpoints that match in atom count but differ in
  per-index element symbols (`require_compatible_structures`).
- Raise typed `DownloadError` for failed model downloads instead of an
  unreachable `AssertionError`.
- Allow e3nn/FairChem checkpoint unpickling under PyTorch >=2.6
  (`weights_only`) during quiet backend loads.
- Copy Explorer `optimizer_kwargs` / `ts_kwargs` so callers are not mutated,
  and reject incomplete `target`/`strategy` pairs with `ValueError`.
- Honor explicit `cleanup_frequencies=False` on TS local runs (do not fall back
  to the Explorer default).
- Use default harmonic restraint `k=5.0` for angles (bonds/positions stay 10.0).
- Drop the silent thermochemistry fallback that retried with `energy=0.0`.

### Changed

- `FrequencyAnalysis.calculate_hessian` is typed to return `np.ndarray | None`
  (`None` for `direct_frequencies`). Callers that need a matrix should use the
  new `require_hessian` helper. `Explorer.calculate_frequencies(save_hessian=True)`
  raises if no Hessian was produced.
- CLI `--interp` choices are taken from `INTERPOLATION_REGISTRY` so CLI and
  Python interpolation methods stay aligned.
- Wire Explorer `initial_hessian` into TS, minima, and frequency-cleanup
  Hessian optimizers.
- CI test jobs install `famex[dev,rdkit]` so RDKit-backed SMILES paths run
  under pytest.

### Improved

- Shared backend load-exception handling via `load_backend_calculator`, plus
  charge/multiplicity resolution and availability reason logic across
  potentials and checkers.
- Chunked SHA-256 hashing for model-cache checksum verification (lower peak
  memory on large checkpoints).
- Energy-based finite-difference Hessians reuse equilibrium energy on the
  diagonal stencil (fewer evaluations).
- Mechanical cleanup across analysis, backends, CLI helpers, I/O, optimizers,
  and strategies (dead imports, duplicated helpers, logging on silent
  fallbacks).

## [0.5.0] - 2026-12-01

- Package version bumped to 0.5.0 (Development Status: Beta).
- Tighter publish gate: lint, mypy, tests, build, and twine check before PyPI upload.
- Version sync test between `pyproject.toml` and `famex.__version__`.
- Pre-commit Ruff aligned with CI (0.14.x).

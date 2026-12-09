# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- Hardened path security (`famex/utils/path_security.py`): reject `$` shell-expansion markers anywhere inside path components while allowing mid-filename `~`, block `%2f`/`%5c`/`%00` encoded traversal markers and trailing-newline `is_safe_relative_path` bypasses, sanitize characters under `allow_path_sep=True`, and raise `PathSecurityError` on invalid output path types.
- Hardened model cache and CLI verification (`famex/backends/cache.py`, `famex/cli/cache_commands.py`): strictly reject traversal/symlink/mismatched metadata filenames, delegate `famex cache verify` to `ModelCache.verify_entries()` with non-zero exit on corruption, use atomic temp-file swaps for model/metadata writes, unlink tracked cache files instead of `shutil.rmtree(cache_dir)`, and enforce HTTPS-only URLs, optional SHA-256 verification, and streamed byte caps on downloads.
- Added output/input path validation across `save_results_json` (with atomic writes), early CLI `--output` checks (including `--dry-run`), `write_vibrational_modes` `filename_prefix` sanitization, `PETPotential` checkpoint paths, `AIMNet2` local model paths (rejecting escaping symlinks and unpinned non-registry downloads), and optimizer `trajectory`/`logfile` paths.
- Hardened HTTP/PubChem downloads (`famex/io/http.py`, `famex/io/pubchem.py`) with URL scheme validation, `allow_redirects=False` by default, streamed response size caps, and strict `cid:` / ASCII-digit / dot-segment query validation.
- Added deterministic node budgets and match-before-skip ordering to MCS backtracking (`famex/embed/mapping.py`) to prevent exponential DoS.

### Changed

- `Explorer.from_file` and `Explorer.load_structure` consistently select the last frame (`geom[-1]`), matching `load_atoms_from_path`, with updated warning/docstring messages and empty-list guards.
- Multi-structure strategies (`path:neb`, `path:cineb`, `ts:cineb`, `ts:interpolate`, `ts:growing_string`, `minima:interpolate`, and `NEBOptimizer`) now strictly reject unknown keyword arguments (`TypeError`), splitting NEB filter keys (`rmsd_threshold`, `energy_threshold`) from optimizer keys.
- Scoped `--ts-kw` strictly to `famex ts` and aligned `--mode-frames` minimum (`>= 3`) with `write_vibrational_modes`.
- Removed unused `parent` field/parameter from `TimingEntry` and `PerformanceProfiler.profile_section`; fixed re-entrant same-name sections.
- Removed eager `famex.analysis.hessian` import from `famex/core/protocols.py` and cached lazy exports in `famex/__init__.py` and `famex/core/__init__.py`.
- Performance improvements: precomputed per-molecule distance bounds and `_UFFModel` across conformer trials with `O(N^2)` MDS double-centering and depth-4 topological BFS (`famex/embed`); cached fixed NEB endpoints per band optimization; skipped fixed endpoints in IDPP relaxation; precomputed projected gradients and `subset_by_index=[0, 0]` in restricted P-RFO steps; eliminated 0%-hit RMSD cache and checked energies before Kabsch SVD in `PathManager.filter_redundant_structures`; avoided redundant Hessian recomputation on 0-step frequency cleanup attempt 1; deferred clean-copy creation in `core/file_io.py` to `OSError` retries only; and enabled lazy nuclear gradient evaluation in `PySCFPotential`.

### Fixed

- **Analysis & Thermochemistry**:
  - Fixed sign inversion (`-H` instead of `+H`) in symmetry-reduced finite-difference Hessians (`famex/analysis/symmetry_fd.py`) by negating ASE forces to energy gradients.
  - Fixed `EnergyBasedHessianCalculator` halving off-diagonal Hessian elements prior to symmetrization.
  - Unwrapped `SymmetryCalculatorWrapper` during displaced FD and noise-estimation force evaluations so symmetry-breaking displacements are never projected or crashed.
  - Fixed `ThermodynamicProperties.calculate_complete_thermodynamics` calling `calc.get_potential_energy()` without `self.atoms` (preventing fresh-calculator crashes and stale displaced-geometry energies).
  - Corrected six rotational symmetry numbers (`S4=2`, `S6=3`, `S8=4`, `T=12`, `O=24`, `I=60`) and fixed `_linear_rotational_temperature` outlier selection for near-linear molecules.
  - Fixed `FrequencyAnalysis` direct-frequency `_ensure_calculated` crash, stale cache invalidation on `calculate_hessian`, `threshold` propagation in `is_transition_state`/`is_minima`, unsorted `indices` handling in ASE `VibrationsData`, and adaptive FD delta search failure handling / Richardson order scaling.
- **Optimizers**:
  - Fixed dead trust-radius adaptation inside `run_ts_optimization_loop` (syncing `optimizer.trust_radius`), `NaN` step rejection, constrained-position readback, and duplicate Hessian/frame emission on rejected steps.
  - Fixed `ProfilerCalculatorWrapper` unconditionally advertising `get_hessian`, and fixed `SymmetryCalculatorWrapper` / `ProfilerCalculatorWrapper` ASE contracts (`allow_calculation=False`, `system_changes=None`, `reset()`, `results` sync, property-based Hessian projection) and `VerboseOptimizerWrapper` resource forwarding.
  - Fixed `HessianOptimizerBase` BFGS skipping the first update after every full Hessian, `initial_hessian` being overwritten on step 1, step-0 convergence check and off-by-one step budget, `make_atoms_hessp` vector normalization & position restoration, `lowest_eigenpair` crashes on diatomics (`n <= 9`), and null-mode filtering in `select_transition_mode`.
- **Potentials & Backends**:
  - Fixed AIMNet2 `calculate_batch` `float32` coordinate precision loss (`spatial_offset = 1e3`) and cross-molecule long-range Coulomb leakage by masking neighbor lists per `mol_idx`, plus `.eval()`/`no_grad()`/graph-retention cleanup.
  - Fixed TorchSim batched LBFGS convergence norm ($L_\infty \to L_2$ per-atom `fmax`), constraint bypass, `_prepare_batch_atoms` propagation, and `step == 0` reporting.
  - Preserved `FAMEXError`/`DependencyError` in `load_backend_calculator` and `_get_calculator_generic`, fixed `CalculatorRegistry.register()` case normalization, fixed `DependencyManager` cache poisoning and FairChem alias `require()`, fixed `get_available_ml_backends()` excluding `pyscf`, and fixed charge/spin/stale-`results` handling across `TBLite`, `Orb`, `UMA`, `MACE`, `SO3LR`, `PET`, `Mock`, and `BasePotential`.
- **Core, Constraints, Strategies, IO, Embed & CLI**:
  - Replaced one-sided ASE `Hookean` in `HarmonicBondConstraint` with a symmetric two-sided `HarmonicBondASEConstraint`, combined multiple `FixInternalsConstraint` entries into one coupled `FixInternals`, deduplicated pre-made ASE constraints in `parse_constraints`, and hardened `parse_constraint_string`.
  - Refreshed `MolecularSymmetry` in `Explorer.load_structure()` and per-structure `calculate_frequencies(atoms=...)`, and fixed `charge_spin` `None` handling and `atoms.info` sync.
  - Fixed `ml_warnings.suppress_ml_warnings()` repeated-call no-op and nested-pop restoration bug with thread-safe locking.
  - Fixed `irc.py` unbounded per-step constraint accumulation, `growing_string.py` `None` handling / right-frontier index / unreachable deactivation check, `inject_initial_hessian` and `cleanup_frequency_*` crashing non-Hessian/Sella optimizers, `ts_cineb`/`ts_interpolate` `record_history` forwarding, `finalize_ts_frequency_result` 3-key stub overwrite, `minima_interpolate` batched LBFGS gating, `ts.py` cleanup/validation ordering, `ts_dhs.py` step stability, and ASE `.set_positions()` constraint enforcement.
  - Fixed `read_xyz_with_metadata` losing `Geometry.charge`/`mult` on round-trip, `align_endpoints` charge/spin reconciliation order and `dock_fragments` origin re-centering, `solve_mapping` H-shift bond conservation and optimal H assignment, `IDPP` coincident-atom `NaN` crash, `Geodesic` large-molecule divergence, `rdkit_embed` overlapping disconnected fragments and `add_h=False` bracket-H multiplicity, and CLI nested NumPy/`None` JSON serialization and multi-image frequency summaries.
  - Isolated cache unit tests to `tmp_path` so running `pytest` no longer clears the user's real `~/.famex` model cache.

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

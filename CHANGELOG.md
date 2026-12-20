# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.1] - 2026-12-20

### Fixed

- Re-release `0.9.0` as `0.9.1` for PyPI publishing after the `0.9.0` distribution filenames were previously deleted on PyPI.

## [0.9.0] - 2026-12-19

### Security

- Reject symlinked immediate parent directories in `validate_output_path()` across both relative and absolute output paths.
- Stream HTTPS model downloads in $O(1)$ memory via chunk-by-chunk byte-limit and deadline enforcement (`get_with_retries(..., stream=True)`, `get_https_with_redirects(..., stream=True)`), eliminating multi-hundred-MB full-response buffering in `download_and_cache_model()`.
- Isolate `HF_TOKEN` strictly to the `uma` Kaggle GPU CI job, broaden Hugging Face token redaction (`hf_[A-Za-z0-9_-]+`), and enforce `.ci_bundle_stamp.json` / `FAMEX_KAGGLE_RUN_STAMP` verification against stale Kaggle dataset and kernel runs.

### Added

- Added PEP 561 `famex/py.typed` marker for downstream static type checking and optional pip extras `famex[mace]` (`mace-torch`) and `famex[tblite]` (`tblite`).
- Added opt-in `--remap-atoms / --no-remap-atoms` (`remap: bool = False`) on `famex minima`, `famex ts`, `famex path`, `Explorer.from_reaction`, `load_reaction_endpoints`, and `align_endpoints` so pre-indexed 3D single-complex reaction endpoints preserve their input atom order by default.
- Added `respect_constraints` and `include_soft_constraints` support to `FrequencyAnalysis`, including torque- and curvature-verified residual rigid-rotation projection under partial `FixAtoms`, zero-mode handling when all atoms are fixed, external lab-frame `Hookean` tether awareness, and periodic boundary condition (`pbc`) rotational-projection guards.
- Expanded CI coverage with the `orb` GPU suite on Kaggle GPU CI, distribution `build` + `twine check` gating, and a Python 3.12 CPU `torch` + `tblite` job in PR CI.

### Changed

- `BasePotential` now subclasses ASE `Calculator` directly with `reset()`, `check_state()`, `calculation_required()`, and geometry / electronic-state Hessian caching; `CalculatorManager` reuses shared calculators across charge/spin states without pinning `calc.charge` or `calc.mult`.
- Upgraded `setuptools>=77.0.3` (PEP 639 license metadata) and `sella>=2.6.0` (Python 3.13/3.14 compatibility) in `pyproject.toml`, and aligned canonical documentation links to Read the Docs (`https://famex.readthedocs.io/`).
- Consolidated shared constants, validators, and internal helpers across `physics_constants`, `optimizers/constants`, `interpolation/band_fire`, `backends/constants`, `core/charge_spin`, `constraints`, `utils/hessian_ops`, `io/http`, `core/file_io`, and `strategies/helpers`.
- **Performance improvements**:
  - Replaced $O((3N)^3)$ dense generalized eigensolves inside RS-P-RFO's trust-radius loop with an $O(3N)$ 1D secular arrowhead solver and log-space safeguarded bracketing.
  - Restricted finite-difference Hessian displacements in `HessianOptimizerBase` and `RFOTransitionState` to active free atoms under `FixAtoms`.
  - Batched central-FD `make_atoms_hessp` `+δ`/`-δ` force evaluations on batch-capable calculators and reused valid band evaluations across non-reparametrizing Growing String macro-steps.
  - Eliminated post-`maxiter` discarded full Hessian evaluations in SciPy trust-region runs, repeated `validate_hessian` eigendecompositions after the first warning, and redundant `atoms.copy()` calls on paired energy/force queries.
- Reorganized and tightened the test suite: hoisted live-MLIP, PySCF DFT, and BH28 checkpoint suites into `tests/integration/`, un-skipped pure-mock UMA unit tests on CPU CI, enabled live TorchScript AIMNet2 analytical Hessian verification on fresh runners, and replaced tautological Hessian symmetry checks with numerical finite-difference agreement checks.

### Fixed

- **Analysis & Thermochemistry**:
  - Fixed linear-molecule T/R basis construction under small transverse noise (`_LINEARITY_MOMENT_THRESHOLD_AMU_ANG2`) and enabled reaction-path point-group symmetry detection for `Cs`, `Ci`, `Cinfv`, and `Dinfh` pathways.
  - Restored automatic rotational symmetry-number detection for thermochemistry when `Explorer(..., symmetry=False)` is set, accepted `spin=0` (FairChem materials/catalysis convention) without raising `ValueError`, and aligned Grimme/Truhlar/RRHO ZPE and vibrational enthalpy reporting.
- **Optimizers & Constraints**:
  - Fixed `sella-analytical` omitting `HarmonicBondASEConstraint`, `HarmonicAngleASEConstraint`, and `Hookean` second derivatives from its analytical Hessian callback, and preserved manager tokens across `HarmonicBondASEConstraint.copy()` / `HarmonicAngleASEConstraint.copy()`.
  - Fixed central-FD `make_atoms_hessp` odd-anharmonic cancellation, `compute_step_quality` small-denominator stability, `select_transition_mode` recovery on low mode overlap, matrix-free ARPACK fallback when only shifted $+1000\text{ eV/\AA}^2$ frozen modes converge, and SciPy trust-region `ValueError` when `max_trust_radius <= initial_trust_radius`.
  - Fixed `ProfilerCalculatorWrapper.get_hessian()` over-counting cached Hessian reads.
- **Strategies & Interpolation**:
  - Fixed multi-structure strategies (`NEB`, `CI-NEB`, `ts:interpolate`, `minima:interpolate`, `path:interpolate`, `DHS`, `GrowingString`) anchoring reference-derived constraints on endpoint 0 across all images and keeping `FixAtoms` / `FixCartesian` coordinates strictly invariant during `geodesic` and `idpp` interpolation.
  - Fixed holonomic tangent and force projection on curved `FixInternals` manifolds (including joint `FixAtoms` + `FixInternals` alternating projection) across `NEBOptimizer`, `GrowingString`, and `ts_dhs` sphere minimization, and restored `DEFAULT_GSM_DISTANCE_THRESHOLD = 0.05`.
  - Fixed `LocalIRCStrategy` uphill kick step-halving, valley step-size recovery, downhill endpoint polish verification, and `validate_ts=False` constraint handling; prevented `run_frequency_cleanup` from injecting stale unperturbed `initial_hessian` matrices after mode kicks or overwriting converged stationary points with unconverged attempts.
- **Potentials, Core, I/O & Benchmarks**:
  - Fixed `BasePotential.calculate()` resetting wrapped ASE calculators (and `SO3LRPotential` / `UMAPotential` auxiliary sub-calculators) before updating `_results_charge_mult` when `(charge, spin)` changes at fixed geometry.
  - Fixed `MACEPotential` repeated checkpoint loading under PyTorch `>=2.6` (`weights_only` environment restoration), `NativeAIMNet2Calculator` PyTorch `>=2.16` `torch.jit` removal diagnostics (`DependencyError` guiding legacy `.jpt` users to `aimnet2-2025` / `famex[aimnet]` or `torch<2.16`), `UMAPotential` Hessian asymmetry warning threshold (`1e-4`) and predictor sharing, lazy TorchSim batch probing, `calculate_batch_via_torchsim` serial fallback when `system_extras_map` is absent, and double-counted ASE constraints on `calculate_batch` paths.
  - Fixed `Explorer` configuration setters (`default_charge`, `default_spin`, `backend`, `model_name`, `model_path`, `device`, `task_name`, `dftd3_functional`) taking effect after initial default calculator attachment, prevented SMILES/PubChem `spin_inferred=True` metadata from overriding UMA non-`omol` `default_spin=0`, and prioritized explicit `Geometry` / `atoms.info` charge and spin over stale XYZ comments.
  - Fixed multi-threaded `suppress_ml_warnings()` restoration, `_FilteredStderr` `io.TextIOBase` delegation (`writable`, `encoding`, `fileno`) and bounded buffering, re-entrant `suppress_tblite_output()` locking, `cuda:<index>` device propagation, ASE `>=3.26` `FixInternals` remapping, Gaussian `-1` freeze flags and `saddle>=2` rejection, SMILES stereocenter reflection planes, UFF sulfoxide/carbanion typing, and benchmark `backend:model` filtering, Euclidean force norms, and total timing sums.

## [0.8.0] - 2026-12-11

### Security

- Deduplicated MCS chemistry graph mapping into `famex/io/reaction_mapping.py` (removing duplicate `famex/embed/mapping.py`), added deterministic node budgets and wall-clock timeout guards to exact bond/atom isomorphism backtracking, and added early symlink/path-traversal validation on CLI `--model-path` and `save_results_json` output paths.

### Changed

- Declared `scipy>=1.11.0` as an explicit core dependency in `pyproject.toml`, enabled test coverage tracking for `orb_potential.py`, `so3lr_potential.py`, and `tblite_potential.py`, and removed blanket `mypy` `override` suppressions across `famex/`.
- Multi-fragment reaction assembly (`concatenate_fragments`, `load_complex`, `load_reaction_endpoints`, `Explorer.from_reaction`, and CLI structure loaders) now sums formal charges (`sum(q_i)`) and unpaired electrons (`1 + sum(s_i - 1)`) automatically unless explicitly overridden; endpoint docking (`dock_fragments`) transforms each covalent molecule strictly as a rigid body to pre-reactive van der Waals approach distances instead of collapsing covalent bonds onto zero separation.
- Converted `famex.utils`, `famex.backends`, and `famex.analysis` `__init__.py` modules (plus CLI `Explorer` loading) to PEP 562 lazy imports, extracted `famex.interpolation.band_fire` out of `strategies` to eliminate layer inversion, and ceased forcing `DISPLAY=""` when `DISPLAY` is unset on `import famex`.
- Aligned `famex path --strategy irc` multi-frame trajectory loading with `Explorer.from_file` and `Explorer.load_structure` (`geom[-1]` with a warning and empty-list guards).
- Updated `PETPotential` to prefer `upet.ase.UPETCalculator` (with `upet.calculator` fallback) and tightened `BACKEND_ORB` availability probing to check `orb_models.forcefield.inference.calculator` (`orb-models>=0.7.0`).
- Expanded and updated API docstrings, user guides, tutorials, and FAQ documentation across all backends, strategies, and CLI flags.

### Fixed

- **Analysis & Thermochemistry**:
  - Fixed `EnergyBasedHessianCalculator` diagonal `H[i, i]` formula to use single `±δ` displacements `(E(+δ) - 2 E0 + E(-δ)) / δ²` instead of `±2δ` divided by `δ²` (eliminating a 4× diagonal error).
  - Fixed partial-Hessian `FrequencyAnalysis(..., indices=...)` to skip rigid-body Eckart T/R projection (`nfree=0`) so all `3 * len(indices)` localized subspace modes are preserved without corruption.
  - Fixed `StatisticalThermodynamics.calculate_Gibbs_energy()` passing `self.symmetry_number` instead of hardcoded `1`.
- **Optimizers & Constraints**:
  - Added full linear-holonomic (`FixAtoms`, `FixCartesian`) frozen-DOF projection and pure-Python soft harmonic restraint (`HarmonicBondASEConstraint`, `HarmonicAngleASEConstraint`, `Hookean`) analytical Hessian contributions to `HessianOptimizerBase`, `RFOTransitionState`, and SciPy second-order optimizers; ordered soft spring restraints before holonomic projection constraints so fixed anchor atoms maintain zero residual force.
  - Fixed `ConstraintManager` idempotency tracking across `constraints_spec` mutations (`_spec_token()`) and identity deduplication in `parse_constraints`.
- **Potentials & Backends**:
  - Fixed `UMAPotential` analytical Hessian when `dftd3_functional` is enabled by adding the finite-difference DFT-D3(BJ) dispersion second derivative onto FairChem's bare neural-network Hessian, and aligned `CalculatorManager` non-`omol` default spin (`0`) and `check_electron_spin_parity(atoms, ...)` invocation.
  - Added electronic-state (`(charge, mult)`) cache invalidation and ASE-compatible `check_state()` / `calculation_required()` across `BasePotential` subclasses, fixed `PySCFPotential` UKS `(2, nao, nao)` Hessian spin summation and thread-safe temporary `chkfile` cleanup, and guarded `TorchSimBatchMixin` against heterogeneous periodic cells (`pbc`/sheared cell vectors) and charge/spin changes.
- **Strategies, Logging & CLI**:
  - Fixed DE-GSM (`growing_string.py`) `not self.fully_grown` interior tangent selection, simultaneous frozen-polyline `reparam_cart`, holonomic perpendicular-force projection, separated `distance_threshold` (`0.05` default on both Python and CLI) vs `step_size` (`0.1` default), full `1 .. nimages - 2` local-peak-prioritized TS candidate ranking, post-`strings_met` full-string relaxation, and endpoint LBFGS `stationary_point_target="minima"`.
  - Fixed `LocalIRCStrategy` mass-weighted initial displacement, recorded initial displaced frame, valley-overshoot damping and endpoint handoff, holonomic force projection in DHS (`ts_dhs.py`), initial-Hessian reuse and deterministic RNG in `frequency_cleanup.py`, explicit endpoint charge/spin conflict detection in `BaseStrategy.validate_inputs`, `Explorer._needs_hessian` honoring `force_finite_diff_hessian=True`, and `PerformanceProfiler.has_recorded_activity()`.
  - Fixed `setup_famex_logging()` rebinding its default `StreamHandler` when `sys.stdout` is replaced or closed across repeated Click `CliRunner` invocations.

## [0.7.0] - 2026-12-09

### Security

- Hardened path security (`famex/utils/path_security.py`): reject `$` shell-expansion markers anywhere inside path components while allowing mid-filename `~`, block `%2f`/`%5c`/`%00` encoded traversal markers and trailing-newline `is_safe_relative_path` bypasses, fix `sanitize_filename(..., allow_path_sep=True)` per-segment path sanitization with traversal rejection, and raise `PathSecurityError` on invalid output path types.
- Hardened model cache and CLI verification (`famex/backends/cache.py`, `famex/cli/cache_commands.py`): strictly reject traversal/symlink/mismatched metadata filenames, require valid checksums on `ModelCache.get_cached_model()` reads, delegate `famex cache verify` to `ModelCache.verify_entries()` with non-zero exit on corruption, use atomic temp-file swaps for model/metadata writes, unlink tracked cache files instead of `shutil.rmtree(cache_dir)`, forward `max_bytes` to `get_with_retries`, and enforce HTTPS-only URLs, optional SHA-256 verification, and streamed byte caps on downloads.
- Added output/input path validation across `save_results_json` (with atomic writes), early CLI `--output` checks (including `--dry-run`), `write_vibrational_modes` `filename_prefix` sanitization, `PETPotential` checkpoint paths, `AIMNet2` local model paths (rejecting escaping symlinks and unpinned non-registry downloads), and optimizer `trajectory`/`logfile` paths.
- Hardened HTTP/PubChem downloads (`famex/io/http.py`, `famex/io/pubchem.py`) with URL scheme validation, `allow_redirects=False` by default, streamed response size caps inside retry handling, and strict `cid:` / ASCII-digit / dot-segment query validation.
- Added deterministic node budgets and match-before-skip ordering to MCS backtracking (`famex/embed/mapping.py`) to prevent exponential DoS.

### Changed

- `Explorer.from_file` and `Explorer.load_structure` consistently select the last frame (`geom[-1]`), matching `load_atoms_from_path`, with updated warning/docstring messages and empty-list guards.
- Multi-structure strategies (`path:neb`, `path:cineb`, `ts:cineb`, `ts:interpolate`, `ts:growing_string`, `minima:interpolate`, and `NEBOptimizer`) now strictly reject unknown keyword arguments (`TypeError`), splitting NEB filter keys (`rmsd_threshold`, `energy_threshold`) from optimizer keys.
- Scoped `--ts-kw` strictly to `famex ts` and aligned `--mode-frames` minimum (`>= 3`) with `write_vibrational_modes`.
- Standardized force convergence norms to per-atom Euclidean `max_atomic_force` across `NEBOptimizer`, `LocalIRCStrategy`, `ts_dhs`, `HessianOptimizerBase`, and TorchSim batched LBFGS.
- Exported `OrbPotential`/`get_orb_calculator`, `TBLitePotential`/`get_tblite_calculator`, and `PySCFPotential`/`get_pyscf_calculator` lazily from top-level `famex` and `DownloadError` from `famex.core`.
- Removed unused 11.6 MB binary `famex/potentials/assets/aimnet2/aimnet2_wb97m_0.jpt` and dead internal shims/fallbacks (`cli_helpers` orphaned wrappers, `check_missing_charge_spin`, `require_backend`, `get_available_backends_with_logging`, `MolecularSymmetry.apply_user_geometry`, `_restricted_prfo_step`, `StructureSimilarity`, `DEFAULT_CLI_HARMONIC_FORCE_CONSTANT`, and dead `kwargs_policy` entries).
- Narrowed `MANIFEST.in` to ship only package source, `famex/embed/uff_params.json`, and top-level metadata (`README.md`, `LICENSE`, `CHANGELOG.md`) without benchmark dataset bloat; hardened `.github/workflows/publish.yml` and fixed `.github/workflows/quick-test.yml`.
- Removed unused `parent` field/parameter from `TimingEntry` and `PerformanceProfiler.profile_section`; fixed re-entrant same-name sections and cached/primed `psutil.Process` for accurate `cpu_percent`.
- Removed eager `famex.analysis.hessian` import from `famex/core/protocols.py` and cached lazy exports in `famex/__init__.py` and `famex/core/__init__.py`.
- Performance improvements: precomputed per-molecule distance bounds and `_UFFModel` across conformer trials with `O(N^2)` MDS double-centering and depth-4 topological BFS (`famex/embed`); cached fixed NEB endpoints per band optimization; skipped fixed endpoints in IDPP relaxation; precomputed projected gradients and `subset_by_index=[0, 0]` in restricted P-RFO steps; eliminated 0%-hit RMSD cache and checked energies before Kabsch SVD in `PathManager.filter_redundant_structures`; avoided redundant Hessian recomputation on 0-step frequency cleanup attempt 1 and GSM `refine_ts=False`; deferred clean-copy creation in `core/file_io.py` to serialization-error retries only; and enabled lazy nuclear gradient evaluation in `PySCFPotential`.

### Fixed

- **Analysis & Thermochemistry**:
  - Fixed sign inversion (`-H` instead of `+H`) in symmetry-reduced finite-difference Hessians (`famex/analysis/symmetry_fd.py`) by negating ASE forces to energy gradients.
  - Fixed `EnergyBasedHessianCalculator` halving off-diagonal Hessian elements prior to symmetrization and corrected expected evaluation count ($2n^2 + 1$).
  - Unwrapped `SymmetryCalculatorWrapper` during displaced FD, noise-estimation, and `make_atoms_hessp` force evaluations so symmetry-breaking displacements are never projected or crashed.
  - Fixed `finalize_assembled_hessian`, `project_assembled_hessian`, `_calculate_direct_hessian`, and `validate_hessian` for subset and permuted atom `indices` under active `MolecularSymmetry`, and avoided mutating path structures in `MolecularSymmetry.__init__` when path symmetry is rejected.
  - Standardized unconstrained PES derivatives across all FD Hessian and noise-estimation paths under `FixAtoms` / ASE constraints.
  - Switched `frequencies_from_hessian(..., project_tr=True)` to mass-weighted Eckart T/R projection, fixed `FrequencyAnalysis.is_minima()` gap in `[-threshold, small_negative_cutoff]`, guarded non-positive frequencies in `quasiharmonic.py`, and fixed `_search_optimal_delta` bracketing in `noise_estimation.py`.
  - Fixed `ThermodynamicProperties.calculate_complete_thermodynamics` calling `calc.get_potential_energy()` without `self.atoms` (preventing fresh-calculator crashes and stale displaced-geometry energies).
  - Corrected six rotational symmetry numbers (`S4=2`, `S6=3`, `S8=4`, `T=12`, `O=24`, `I=60`) and fixed `_linear_rotational_temperature` outlier selection for near-linear molecules.
  - Fixed `FrequencyAnalysis` direct-frequency `_ensure_calculated` crash, stale cache invalidation on `calculate_hessian`, `threshold` propagation in `is_transition_state`/`is_minima`, unsorted `indices` handling in ASE `VibrationsData`, and `__init__` input validation.
- **Optimizers & Constraints**:
  - Fixed 2×–20× constraint accumulation across multi-structure strategies by making `ConstraintManager.apply_constraints()` idempotent for Explorer-managed constraints while preserving user constraints.
  - Fixed PBC/MIC mismatch in `HarmonicBondConstraint` reference distance, replaced one-sided ASE `Hookean` with symmetric two-sided `HarmonicBondASEConstraint`, combined multiple `FixInternalsConstraint` entries into one coupled `FixInternals`, validated `fixinternals_*` target values, deduplicated pre-made ASE constraints, and hardened `parse_constraint_string`.
  - Fixed `NEBOptimizer.compute_forces` double-applying additive harmonic/Hookean restraints and added post-step convergence evaluation in `run_interior_fire_relaxation`.
  - Fixed dead trust-radius adaptation inside `run_ts_optimization_loop` (syncing `optimizer.trust_radius`), `NaN` step rejection, constrained-position readback, and duplicate Hessian/frame emission on rejected steps.
  - Fixed `ProfilerCalculatorWrapper` / `SymmetryCalculatorWrapper` ASE contracts (eliminating double projection and `atoms=None` `__init__` crash), enabled profiler wrapping in `RFOTransitionState`, `HessianOptimizerBase`, and multi-structure strategies, and wrapped strategy optimizer runs in context managers so log/trajectory handles close cleanly.
  - Fixed `HessianOptimizerBase` BFGS skipping the first update after every full Hessian, `initial_hessian` being overwritten on step 1, step-0 convergence check and off-by-one step budget, `make_atoms_hessp` vector normalization & position restoration, `lowest_eigenpair` crashes on diatomics (`n <= 9`), and null-mode filtering in `select_transition_mode`.
- **Potentials & Backends**:
  - Fixed `UMAPotential` crashing `FAIRChemCalculator.check_state()` when `atoms.info` contains NumPy arrays (such as `bonds` from `extxyz`), restored `atoms.info["mult"]` fallback, preserved `DependencyError("uma")` in `get_hessian`, and evicted mutated instances from `CalculatorCache` on `_reload_for_hessian`.
  - Unified `BasePotential._record_results()` across all potentials so stale `self.results` entries are cleared on geometry changes and `properties`/`system_changes` are never forwarded as `None`.
  - Fixed `AIMNet2Potential` `default_charge`/`default_spin`/`model_path` handling, single-vs-batch charge/spin precedence, `float32` `spatial_offset` precision loss, cross-molecule Coulomb masking per `mol_idx`, and 0-d energy coercion.
  - Fixed `MACEPotential` silently dropping `charge`/`mult`/`default_charge`/`default_spin` and added `deps.require(BACKEND_MACE)`.
  - Fixed TorchSim batched LBFGS convergence norm ($L_\infty \to L_2$ per-atom `fmax`), constraint and `SymmetryCalculatorWrapper` guards, 0-d `step` tensor handling, `_prepare_batch_atoms` propagation, and `step == 0` reporting.
  - Preserved `FAMEXError`/`DependencyError` in `load_backend_calculator` and `_get_calculator_generic`, fixed `CalculatorRegistry.register()` case normalization, added `is_registered()` and `model_path` warnings, fixed `DependencyManager` cache poisoning and FairChem alias `require()`, fixed `get_available_ml_backends()` excluding `pyscf`, and fixed `TBLite`/`Orb`/`SO3LR`/`PET`/`PySCF`/`Mock` property & cache handling.
- **Core, Strategies, IO, Embed, Example Utils & CLI**:
  - Fixed `CalculatorManager` independent `overwrite_charge`/`overwrite_spin` validation, unconditional `method` normalization and `local_optimizer_name`/`require_ts` forwarding in `Explorer`, and `MolecularSymmetry` refresh in `Explorer.load_structure()` / `calculate_frequencies(atoms=...)`.
  - Fixed GSM exiting before relaxing final barrier nodes (`reparam_every_full`), silent `"sella"` → `"rfo"` override, `frequency_cleanup` dropped from multi-structure TS strategies, `free_energy_correction` population under `require_ts=True`, `frequency_cleanup` retry-from-best & `best_converged` tracking, `irc.py` constraint accumulation, `inject_initial_hessian` and `cleanup_frequency_*` non-Hessian/Sella handling, `ts_cineb`/`ts_interpolate` `record_history` forwarding, `finalize_ts_frequency_result`, `minima_interpolate` batched LBFGS gating, `ts.py` cleanup/validation ordering, and `ts_dhs.py` step stability.
  - Fixed PubChem PUG REST deprecated SMILES keys (`SMILES` / `ConnectivitySMILES`), XYZ round-trip stale `charge`/`mult`/`energy` sync & `bool` frame guard, `_component_gap_radii` covalent-vs-vdW clamping, 3+ endpoint `align_endpoints` charge/spin reconciliation, `PathManager.find_ts_guess` `NaN` handling, `read_gaussian_input` multi-line title & atomic-number parsing, `Geometry.reorder_atoms` / `permute_atoms` metadata preservation, `embed/mapping.py` `H2`/parentless hydrogen handling, `IDPP` 2D & coincident-atom stability, `Geodesic` large-molecule divergence, `rdkit_embed` disconnected fragment packing & bracket-H multiplicity, CLI duplicate frequency warnings & `--history` trajectory JSON serialization, `FilteredStderr` newline preservation & closed-stream safety, `optional_int` bool/float validation, and `example_utils` NumPy array serialization / timing / backend selection.
  - Isolated unit/security tests from `~/.famex` globally in `tests/conftest.py` and prevented `test_aimnet2_hessian.py` from downloading models at pytest collection time.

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

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.2] - 2026-12-30

### Security

- **Path & checkpoint hardening**: blocked `..` traversal in absolute paths (`validate_safe_path()`), rejected `"."`/`".."`/`"/"`, trailing `"/."`, and intermediate symlinks across both relative and absolute output and `--model-path` targets (`_reject_symlinked_parents()`, restricting depth-1 symlink exemptions strictly to macOS `/tmp`, `/var`, `/etc`, and stripping surrounding whitespace before validation), routed `validate_optimizer_path()` through `validate_output_path()`, blocked traversal/symlinked local checkpoints in `PETPotential` and `is_pet_checkpoint_spec()`, truncated `atomic_temp_path()` prefixes by UTF-8 byte length, enforced filename-token validation on generated output/history names, prevented primary/history collisions, and added upfront `validate_run_output_paths()` CLI preflight checks covering primary, companion `.json` (`results_json_path()`), history (`forward`/`reverse`/`trajectory`/`path`), and `--write-modes` outputs.
- **HTTP download hardening (`famex.io.http`)**: rejected embedded URL credentials, guarded out-of-range ports, enforced HTTPS-only host allowlisting (`pubchem.ncbi.nlm.nih.gov` / `*.ncbi.nlm.nih.gov`) across initial URLs and redirects (removing proxy-breaking urllib3 private-API socket hooking), shared one session and overall deadline across redirects, added RFC 9110 HTTP-date `Retry-After` parsing, closed streaming sessions on early exit, and always raised `DownloadError` on exhausted retryable HTTP statuses (plus HTTPS/host validation in `examples/maiti30_benchmark/fetch_maiti30_dataset.py`).

### Added

- **Public exceptions & device validation**: exported `ConfigurationError`, `DownloadError`, `StrategyError`, `StrategyNotFoundError`, and `TSValidationError` from top-level `famex`, plus eager CUDA device validation across PyTorch and JAX/SO3LR backends (`get_optimal_device()` / `resolve_backend_device()`).
- **DG-free MLIP 2D→3D SMILES embedding** (`--embedder mlip` default, `embed_with_mlip()`, `MLIPEmbedConfig`, `famex.embed.restraints`, `famex.embed.stereo`, `famex.embed.mlip_embed`): embeds SMILES directly on the active MLIP potential energy surface via staged graph-restraint homotopy with tetrahedral, cis/trans, and ring stereochemistry enforcement (zero UFF/MDS/distance-bounds) and dry-run-safe CLI deferral; optional RDKit ETKDGv3 remains available via `--embedder rdkit`.
- **MLIP global conformer search (`minima:global`)** (`famex minima --strategy global`, `generate_conformers()`, `ConformerConfig`, `ConformerEnsemble`, `famex.embed.conformers`, `famex.strategies.global_minima`): multi-stage funnel and basin-hopping conformer generation using active-subset batched MLIP FIRE relaxation, symmetry-aware heavy-atom RMSD deduplication, CREST-style tight energy/RMSD discrimination (`energy_tol=0.005` eV default, `0.0` for pure RMSD), 3D-only multiple-bond perception, topology/stereochemistry validation, `record_history` support, and Boltzmann ranking.
- **Shared batched MLIP optimization core** (`famex.optimizers.batched_opt`: `BatchedMLIPEvaluator`, `run_batched_fire()`, `relax_batch_unrestrained()`) and **native AIMNet2 multi-structure batching** (`AIMNet2Potential.calculate_batch()`: size-grouped dense `(B, N, 3)` evaluation with adaptive CUDA OOM chunk halving).
- **CLI, strategy & analysis capabilities**: opt-out `--allow-unconverged` CLI flag (CLI exits `1` on non-convergence after writing outputs); `validate_conditioning` (`FrequencyAnalysis`) and `check_conditioning` (`validate_hessian()`) flags plus read-only `FrequencyAnalysis.hessian` property; Grimme qRRHO `vibrational_heat_capacity()` ($\partial U_{\text{vib}}/\partial T$) and opt-in `use_free_volume=False` free-volume scaling; explicit `linear=` override on `Explorer.calculate_frequencies()`; `--path-fmax` and independent `ts_refinement_steps`/`ts_refinement_fmax` on `ts:cineb`/`ts:dhs`/`ts:interpolate`; `last_converged` convergence tracking across `IDPPInterpolation`, `GeodesicInterpolation`, `PathManager`, and `PathInterpolateStrategy`; and shared public APIs (`Explorer.get_effective_optimizer()`, `Explorer.apply_constraints()`, `search_optimal_delta()`, `RICHARDSON_ORDERS`, `LINEARITY_MOMENT_THRESHOLD_AMU_ANG2`, `atomic_write_json()`, `to_json_safe()`, `optional_finite_float()`, `LocalOptimizationConfig` in `famex.strategies.local`, `ThermochemistryOptions`, `prepare_vibrational_modes()` / `PreparedVibrationalModes`, `coerce_single_atoms()`, `normalize_bonds()`, `backend_model_supports_open_shell_spin()`).

### Changed

- **Molecular-only scope (no PBC or stress)**: enforced `require_non_periodic()` across `Explorer`, `Geometry`, `BasePotential`, `FrequencyAnalysis`, `ThermodynamicProperties`, `torchsim_batch`, `constraints`, `xyz_io`, and `reaction.perceive_bonds()`, removing all periodic boundary condition and stress-tensor paths (`get_stress()`, `mic`, periodic neighbor lists, `celldisp`).
- **Strict non-inferring charge & spin semantics**: SMILES embedding (`mlip`/`rdkit`), PubChem SDF loading (including `M  RAD`), ASE `initial_charges`, `MockCalculator`, and multi-fragment assembly no longer infer spin multiplicity or non-formal charges; systems default strictly to neutral singlets (`charge=0`, `spin=1`) and raise `ValueError` on parity mismatches, explicit `spin=0` on molecular backends, or ambiguous multi-fragment open-shell spins without explicit `spin=` / `--default-spin` (non-`omol` UMA tasks retain FairChem `spin=0`).
- **Dependencies, backends & caching**: promoted `pysmiles>=1.1.0` to a core dependency for SMILES graph parsing, standardized `AIMNet2Potential` exclusively on `aimnet[ase]` (`famex[aimnet]`), raised `libmolsymm>=3.3.0` and `fairchem-core>=2.27.0`, added `python_version>='3.12'` to `famex[orb]`, added `"jax"` to `so3lr` requirements, added `pytest-timeout` to `famex[dev]`, added PyPI `keywords`/`Changelog` metadata, replaced dual weak/strong `CalculatorCache` with a thread-safe LRU cache (`max_size=3`, `FAMEX_CALCULATOR_CACHE_SIZE` with invalid-value warning, SHA-256 keys, single-flight `get_or_create()`), added `RLock` synchronization and generation guards to `BackendAvailabilityChecker` and `CalculatorRegistry`, froze `ALL_BACKENDS` as a tuple, and centralized backend model canonicalization and `supports_charge_spin` routing in `famex.backends.model_names`.
- **Removed hand-rolled `pysmiles` UFF/MDS embedder, reaction-SMILES (`R>>P`) / rigid docking pipelines, and dead exports**: removed `famex.dock`, `minima:dock`, `--dock-mode`, `dock_fragments`, `is_reaction_smiles`/`split_reaction_smiles`/`forbid_multi_arg_reaction_smiles`, `smiles_pair_to_atoms`, `famex/embed/{typing,bounds,cleanup,dgeom}.py`, `uff_params.json`, `ML_BACKENDS`, `ORB_CANONICAL_NAMES`, `DEFAULT_PYSCF_XC`, `DEFAULT_PYSCF_BASIS`, `GPU_CAPACITY_SAFETY`, and `is_pet_checkpoint_spec(..., must_exist=...)` (retaining `mlip` + `rdkit` SMILES embedders, `minima:global`, PubChem with slim host-allowlisted HTTP, and 3D endpoint atom-index alignment via `align_endpoints()`).
- **Pre-v1.0.0 strict audit fixes & performance**: fixed non-`omol` UMA spin warning suppression and duplicate GPU cache entries across `CalculatorManager` / `UMAPotential` / `normalize_backend_cache_kwargs()`, eliminated redundant UMA per-step validation/comment parsing, unified `BasePotential` `free_energy` aliasing and added `"free_energy"` to `TBLitePotential.implemented_properties` (fixing cache-hit profiler overcounting), fixed `BasePotential._load_context()` defeating `-vv` and `_release_for_reload()` CPU `gc.collect()`/stale state, fixed `OrbPotential.get_hessian()` monkey-patch leak and redundant `charge_mult` re-resolution across Orb/PET/SO3LR Hessians, fixed `TorchSimBatchMixin` empty-property short-circuit and `try_optimize_independent_lbfgs()` partial-mutation / negative-`max_steps` bugs, fixed `DependencyManager` cache invalidation and `ImportError` chaining, fixed `ConstraintManager` mixed-list cloning and copied-`Atoms` managed-count checks, fixed `Explorer.calculate_frequencies(atoms)` evicted-calculator detachment, `Explorer.explain_run()` multi-structure electronic-state checks, and `Explorer.from_reaction()` `default_charge`/`default_spin` override semantics, fixed `sync_atoms_charge_spin()` default-stamping of user values, fixed linear-molecule `FixInternals` NaN crashes, `FixBondLengths` geometric tangent metric and remapping, and two-atom `Hookean` remapping, fixed `BatchedMLIPEvaluator.for_images` profiler preservation under `Symmetry(Profiler(base))` and `relax_batch_unrestrained()` initial constraint sync, fixed `HessianOptimizerBase` matrix-free dense Hessian cache bypass, double SciPy callback force evaluation, and redundant per-step TS force evaluation, fixed `SymmetryCalculatorWrapper._get_or_project` stale cache after reset, fixed `cleanup_frequency_optimizer` cross-contamination and symmetry-calc rollback, fixed `ts:interpolate` bogus `initial_steps_taken`, `run_ts_refinement` forwarding endpoint `initial_hessian`, `IRC` `sella-analytical` + `force_finite_diff_hessian` and cached endpoint reuse, `GSM` per-atom perpendicular step scaling, `DHS` NaN guard, `GlobalMinimaStrategy` multi-structure warning and `tight_*`/`coarse_*` ordering, and `IDPPInterpolation` double $O(N^2)$ distance calculation; fixed `HessianCalculator.calculate_richardson_pair()` serial calculator cloning and forward-FD batch ref reuse, unified `cKDTree` finite-position checking, fixed `isotope_mass_amu("D"/"T")`, stale `BAR_PA` docstrings, `Geometry.__init__`/`get_forces()`/`opt=(saddle=0)`, `PathManager` profiler batching and `strict=True` NaN rejection, `results_json_path()` whitespace stripping, `PerformanceProfiler(device=None)` eager `torch` import, CLI `--cleanup-frequencies` on `minima:global` and `--temperature` warning with `--ts-kw validate_ts=true`, and 8 broken `examples/` benchmark scripts.
- **Minima strategies, optimizer defaults & strict API contracts**: extended `CLI_TARGET_STRATEGIES["minima"]` to `("local", "interpolate", "global")` with default `--embedder mlip` and optional `--embedder rdkit`; tightened `"trust-krylov-minima"` trust radii to `(0.1, 0.3)` Å; switched Growing String frontier meeting checks to size-independent max per-atom displacement and consolidated on `--npoints` / `npoints`; defaulted DHS `constrain_fmax=None` (resolving to caller `fmax`); renamed `FrequencyAnalysis.is_minima()` to `is_minimum()`; unified Hessian symmetry validation across `validate_hessian()`, `FrequencyAnalysis`, and `UMAPotential` on `HESSIAN_ASYMMETRY_WARN_THRESHOLD` (`1e-5` eV/Å²); enforced canonical local optimizer names (removing non-canonical spellings) and canonical `so3lr-small` model name; removed misleading vibrational-only `"internal_energy"`, `"entropy"`, and `"heat_capacity"` keys from `FrequencyAnalysis.get_thermodynamic_properties()` (consolidated onto `ThermochemistryOptions`, recording excluded `n_imaginary_frequencies` and removing the non-additive ZPE row from the CLI Grimme `G − E` breakdown); constrained `--task-name` to `UMA_TASKS`, `--rmsd-tol` default to `None`, and `--local-optimizer` to canonical names; and enforced strict integer validation on `default_charge`/`default_spin` and `famex.embed.parse` isotope/class integers.
- **Startup & runtime performance**: eliminated eager `numpy`, `scipy`, `ase`, `matplotlib`, and `famex.embed` imports on `famex.cli` startup (`~2.0 s → ~0.12 s`); converted `famex.dock` and `famex.interpolation` to lazy-export packages; deferred `extract_mlip_embed_kwargs` to `--embedder mlip` and skipped eager `torch`/CUDA probing in `PerformanceProfiler(device="cpu")`; reduced RS-P-RFO $\alpha$-bisection from up to 25 $O(N^2)$ matvecs to $O(N)$ eigenbasis norms + one final projection with closed-form 2×2 solves; co-recorded energy/forces in `BasePotential` and AIMNet2/Orb/PET analytical Hessian paths; reused TorchSim L-BFGS final-state energies/forces in `relax_batch_unrestrained()`; deduplicated overlapping 5-point Richardson FD stencils into a single batch evaluation (25% fewer MLIP evaluations) and cached forward-FD reference forces in `search_optimal_delta()`; vectorized `super_fibonacci_rotations()`, `calculate_batch_hessian()`, `_IS_METAL_Z` lookups, and `fixed_atom_indices()`; eliminated the redundant initial `energy_grad` pass in `embed.cleanup.relax_coordinates()`; cached `ConstraintManager._spec_token()` and short-circuited already-managed constraints; precomputed pair clearance radii in `rigid_dock.py` and avoided redundant charge/spin resolution across `BasePotential` subclasses; eliminated unbounded energy/force history buffers in `GrowingString`; switched `embed.bounds._smooth()` to C-compiled `floyd_warshall`; and eliminated redundant allocations, QR passes, deep copies, duplicate mode preparation (`PreparedVibrationalModes`), and double JSON traversals across hot paths.
- **CLI, logging, consolidation & CI**: installed ML warning filters at CLI startup (without monkey-patching `warnings.showwarning`), consolidated CLI strategy metadata into `_STRATEGY_SPECS`, narrowed top-level CLI error handling (re-raising internal bugs at `-vv`), routed warnings/errors to `stderr` in `setup_famex_logging()`, derived non-colliding `--output` history stems from `Path(output).stem`, unified batch evaluation onto `BatchedMLIPEvaluator`, profiler wrapping onto `wrap_calc_with_profiler()`, and interior band FIRE onto `run_batched_fire()`, consolidated shared lifecycle/OOM/batch/FIRE/validator/lazy-export/constraint/Hessian/strategy/backend helpers (`run_with_oom_release()`, `unpack_batch_energy_forces()`, `fire_step_batch()`, `torchsim_force_stress_kwargs()`, `torch_cuda_memory_stats()`, `validate_unique_index_list()`, `validate_fields()`, `require_finite_positions()`, `resolve_optional_param()`, `lazy_module_getattr()`, `clone_constraint()`, `fixed_atom_indices()`, `free_atom_indices()`, `remap_constraints()`, `mode_atom_indices()`, `rigid_tr_dof()`, `analyze_symmetry_for_fd()`, `resolve_symmetry()`, `create_ase_optimizer()`, `strip_calculator_wrapper()`, `resolve_frequency_options()`, `resolve_require_ts()`, `resolve_verbose()`, `sum_step_counts()`, `CALCULATOR_OPTION_KEYS`, `unpack_cols()`), flattened high-complexity/deeply-nested paths across `embed`, `dock`, `io`, `constraints`, `analysis`, `optimizers`, `potentials`, and `strategies`, merged `neb_optimizer.py`→`neb.py`, `reaction_smiles.py`→`reaction.py`, `statistical_thermo.py`+`quasiharmonic.py`→`thermodynamics.py`, and `rfo_optimizer.py`/`scipy_optimizers.py`/`ts_driver.py`→`hessian_optimizer_base.py`, enabled `filterwarnings = ["error"]`, `xfail_strict = true`, `--strict-markers`, and core-dependency/version-floor enforcement in pytest, added CPU Torch/AIMNet2/TBLite CI gating with a merged 85% coverage job, hardened CI/publish/docs workflows (`timeout-minutes`, `concurrency`, `if-no-files-found: error`, version/`CHANGELOG.md` verification, `mypy`, clean-venv wheel install smoke tests), switched `quick-test.yml` to non-editable `pip install .`, included `.github/scripts/` in Ruff checks, and hardened Kaggle GPU CI (atomic `0o600` credentials, redacted errors, process-group isolation with internal deadlines and `SIGTERM`/`SIGINT` cancellation, marker-file dataset polling, ephemeral slugs with `--cleanup-after-run`, PyPI CUDA `torch>=2.13,<2.14`, and JUnit collected/passed count verification).

### Removed

- Legacy AIMNet2 TorchScript runtime, on-disk `ModelCache` / `UnifiedCache`, and the `famex cache` CLI command group (in-memory `CalculatorCache` remains).
- Legacy compatibility shims, private hacks, and unused extras: empty `famex[smiles]` extra, `mace_compat.py`, pre-0.7.0 `orb-models`, pre-2.3 `sdp_kernel`, pre-v2 fairchem subaliases, private `torch._logging._internal` hacks, legacy `torch_sim`/UMA/PET/AIMNet2/Orb/CLI/IO fallbacks, `tqdm` shim, dead RDKit `MolGraph` fallback for core `pysmiles`, unused `docs` extra, `types-tqdm`, and legacy optional-dependency entries for required `sella`.
- Pre-v1.0.0 strict beta removals & aliases: `--max-images` / `max_images` Growing String alias (use `--npoints` / `npoints`), `OPTIMIZER_ALIASES` non-canonical optimizer spellings, `so3lr.So3lrCalculator` CLI model-name alias (use `so3lr-small`), `FrequencyAnalysis.is_minima()` (renamed to `is_minimum()`) and `FrequencyAnalysis.set_hessian()`, `PathManager.calculate_rmsd()` (use `famex.utils.kabsch.kabsch_rmsd()`), `symmetrize=False` on `BasePotential.get_hessian()` / `UMAPotential.get_hessian()`, `TBLitePotential` legacy `method=`/`guess=`/`verbosity=` kwargs and `get_charges()`/`get_dipole_moment()` wrappers, `DEFAULT_HESSIAN_SYMMETRY_TOLERANCE` (unified into `HESSIAN_ASYMMETRY_WARN_THRESHOLD`), `famex.utils.normal_mode_atoms` module, `preflight_vibrational_modes()` (replaced by `prepare_vibrational_modes()`), and legacy `famex.io.reaction.__getattr__` / `famex.io.__init__` re-export shims.
- Consolidated-away wrapper classes & superseded helpers: the 4 thermochemistry/symmetry handler classes (`QuasiHarmonicHandler`, `StatisticalThermodynamics`, `SolvationHandler`, `SymmetryHandler`), the 6 `Verbose*` (`_LazyASEVerboseOptimizer`, `VerboseLBFGS`/`VerboseBFGS`/`VerboseFIRE`/`VerboseSella`/`VerboseSellaAnalytical`) and 5 `_NamedSciPyHessianOptimizer` (`RFOTransitionState`/`TrustKrylov`/`TrustNCG`/`TrustExact`/`NewtonCG`) optimizer subclasses (use `create_ase_optimizer()` / `HessianOptimizerBase`), `BatchBandEvaluator`, `FIREBandStepper`, `evaluate_batch_forces()`, `estimate_richardson_noise()`, `with_auto_confinement()`, `needs_recenter()`, and `push_ml_warnings_context()`/`pop_ml_warnings_context()`.
- Redundant factories, aliases, inert parameters, and single-caller shims: the 8 `get_*_calculator()` wrappers (use `create_calculator()` or `<Backend>Potential`), `get_available_ml_backends()`, `filter_available_backends()`, `get_backend_error_message()`, `get_calculator_cache()`, `get_cached_calculator()`, `cache_calculator()`, `CalculatorCache.put`/`get`, `evict_cached_calculator(..., release_cuda=...)`, `clear_availability_cache(..., clear_load_errors=...)`, `try_import_torch_sim()`, `torch_sim_available()`, `install_package_spec()`, `upet.calculator` legacy fallback, `types-psutil` and `scipy-stubs` dev stubs, `FIRE_BAND_DEFAULTS`, `CONSTRAINT_FREEZE_PROBE_STEP` re-export, `project_gradient`/`project_hessian` re-exports on `ts_step`, `embed_smiles_pair()`, `parse_smiles_graph()`, `MLIPEmbedConfig(init_mode="dg")`, `TopologyCheckResult`, `project_mass_weighted_hessian()`, `vibrational_thermal_factor()`, `calculate_rrho_energy()`/`calculate_rrho_entropy()`, `estimate_optimal_delta()` / `search_optimal_delta_with_raw()`, `resolve_point_group_and_symmetry_number()`, `BAR_PA`, `physics_constants.LINEARITY_MOMENT_THRESHOLD_AMU_ANG2` re-export, `famex.dock.fibonacci_sphere` re-export, `quaternion_to_rotation_matrix()`, `FAMEXConstraintManager` and constraint descriptor classes, `famex.example_utils`, `ensure_atoms_charge_spin()`, `format_xyz_comment()`, `history_output_name()`, `Geometry.coords`/`coords3d`, `famex.cli.cli.__getattr__("Explorer")` shim, duplicate `atom_maps` key, `get_https_with_redirects()`, `print_device_info()`, `sanitize_filename()`, `ATMOS`, `MOMENT_OF_INERTIA_FLOOR_KG_M2`, `copy_atoms_with_calc()`, `clone_constraint_preserving_tags()`, `StrategyUtils`, `run_ts_optimization_loop()`, `lowest_eigenpair()`, `load_one` on `load_complex()`, inert `alpha` on `HessianOptimizerBase`, `include_clash`/`include_confinement`/`confinement_radii` on `DockingBiasPotential`, `threshold=` on `recenter_if_needed()`, and superseded strategy hooks (`prepare_frequency_kwargs`, `validation_hook`, `prepare_cleanup_optimizer_kwargs`, `LocalOptimizationConfig.prepare_optimizer_kwargs`, `load_reaction_endpoints` lazy wrapper in `famex.cli.cli`).

### Fixed

- **Core, Constraints & Utilities**:
  - Fixed `ConstraintManager` partial-signature short-circuiting, caller-owned constraint mutation, multi-structure token merging, and `BaseException` failure rollback (restoring `MANAGED_CONSTRAINT_ATTR` stamps on failed `set_spec_for_atoms`, `Explorer.constraints.setter`, and `load_structure()` resets); fixed `clone_constraint(..., preserve_managed_tags=False)` tag leakage and zero-mass dummy-atom `FixBondLengths` projection; added canonical harmonic constraint deduplication and conflicting-`k` rejection for `harmonic_position`/`harmonic_bond`/`harmonic_angle`; ordered additive restraints before holonomic constraints; normalized negative `FixAtoms` indices; rejected duplicate constraint options; and hardened `linear_frozen_mask()`, `apply_holonomic_force_constraints()`, and two-atom `Hookean` tether detection.
  - Fixed charge/spin override stamping, negative spin parity validation, plain-`Atoms` `_write_field()` syncing, `validate_atoms_info_charge_spin()` FAMEX-default precedence, `CalculatorManager` separate debug/warning latches and pre-creation `atoms.info` mutation, `reconcile_electronic_states()` validation/alias conflicts, and `sync_atoms_charge_spin()` `Geometry` mutation.
  - Fixed `Explorer` verbose validation, profiler preservation across setters, `is_managed_calculator()` and `_ensure_calculator_for_hessian()` unwrapping through `ProfilerCalculatorWrapper` and CUDA cache release ordering after dropping calculator references, `calculate_frequencies(method="batch")` avoiding unnecessary Hessian calculator evictions, `calculate_frequencies(atoms=...)` validation and path-workflow symmetry rebuild, `list_strategies()` target normalization/validation, `explain_run()` checks across `minima:global`, multi-structure charge/spin conflicts, and nonlinear holonomic constraints, `load_structure()` stale `initial_hessian` resets, and whitespace-padded backend/task/model/checkpoint normalization.
  - Fixed symlink-safe `write_output_target(..., append=True)` failure rollback across both XYZ and non-XYZ writes (removing redundant rollback in `file_io.py`), gzipped XYZ writing in `write_atoms_safely()`, `to_json_safe()` colliding stringified keys and 0-D/complex NumPy arrays, `PerformanceProfiler` lock synchronization and GPU fallback, `kabsch_transform()` / `align_rigid_with_roll()` / `principal_moments_and_axes()` / empty `center_of_mass()` edge cases, `suppress_ml_warnings()` non-LIFO restoration and full 12-spec filter checks, `setup_famex_logging()` stream safety, and strict numeric validation (`optional_int`/`optional_finite_float` rejecting 0-D arrays and non-integer `Decimal`).
- **Backends, Potentials & TorchSim**:
  - Fixed `BasePotential` `get_potential_energy(force_consistent=True)` / `get_property("free_energy")` on real ASE backends without `"free_energy"`, `charges`/`dipole` recursion, `free_energy` caching, eager `charge`/unknown-kwarg validation, backend-scoped `verbose` forwarding (`PySCF`/`TBLite` only), failure-state and cross-geometry cache poisoning, separate `_backend_charge_mult` vs `_results_charge_mult` tracking, analytical→FD fallback (`AttributeError`/`KeyError`/`TypeError`), CUDA OOM traceback release outside `except` blocks, `allow_cache=False` mutation, `FAMEXError` propagation, and accurate `TypeError`/`KeyError` load-error classification.
  - Fixed `UMAPotential` non-`omol` batch/serial spin consistency, `_atoms_for_fairchem()` validation, `fairchem-core>=2.27` `InferenceSettings`, precision-fallback `_torchsim_model` reset and symmetric dtype matching, ML-only Hessian cache poisoning on D3 failure, post-load cache eviction, and symmetrization/reload rollback; fixed `PETPotential` blank version handling, `model_path` charge/spin capability detection, VRAM duplication, and checkpoint validation; fixed `OrbPotential` double loads, `orbmol-v2` `pre_uncompile`, and non-`orb-v2` D3/direct checks; fixed `AIMNet2Potential` pre-load validation, non-mutating batch evaluation, chunk-1 OOM serial fallback, `_sync_calc_state()` results clearing, and `callable(get_hessian)`; fixed `PySCFPotential` direct energy/forces delegation, bytes SCF cache key, and Hessian caching reuse; fixed `SO3LRPotential` reload cleanup; fixed `MockCalculator` default backend, `atoms.info`/parity charge-spin resolution, and `todict()` explicit-state fidelity; and fixed `TBLitePotential` validation ordering, `None`-kwarg warnings, and `_TBLITE_SUPPRESS_DEPTH` cleanup on open failure.
  - Fixed `torchsim_batch` probe error handling, `ConfigurationError`/`FAMEXError` propagation, dtype-aware memory cache keys, `device is None` capacity gating, `torch.isfinite` LBFGS convergence guard, empty-batch early returns, `int64` `system_idx`, non-mutating serial fallback with `try/finally` cleanup and charge/spin forwarding, `max_steps <= 0` guards, `get_torchsim_model()` unwrapping/device context, and CUDA OOM recovery outside `except` blocks.
  - Fixed `BackendAvailabilityChecker` stale caches, custom registry overrides, and clean display package names (splitting versioned pip specifiers); fixed `DependencyManager` `"tblite.ase"` probe, synthetic `sys.modules` `__spec__`, and Python 3.13+ PEP 420 namespace lookups; and fixed `CalculatorRegistry.register()` cache preservation and `CalculatorCache` generation races and `bool`/`int`/`abspath` key collisions.
- **Analysis & Thermochemistry**:
  - Fixed `endpoints_share_point_group_axis()` rotated-endpoint false positives (`cKDTree`), `MolecularSymmetry` multi-image path symmetry checks, `C1v`/`C1h`/`S2` canonicalization, `"C1"` short-circuiting, and auto-deactivation on persistent `_symmetrize()` failure, plus `SymmetryHandler` point-group validation.
  - Fixed `HessianCalculator` `allow_batch=False` and `richardson=True` under `adaptive_delta`, subset-`indices` close-atom warning, fixed-delta Richardson `last_estimated_noise`, C1 batch Hessian dispatch & central-FD Richardson batching, parallel worker `ProfilerCalculatorWrapper` preservation and future cancellation on `BaseException`, batch Hessian transpose, and `search_optimal_delta()` / `validate_adaptive_delta_params()` `max_delta / 2` cap, log-space stop tolerance, and narrow-range validation.
  - Fixed `FrequencyAnalysis` `require_hessian(method="auto")` on `direct_frequencies` calculators, `get_thermodynamic_properties()["zero_point_energy"]` alignment with Grimme `zpe=0.0`, rescuing strongest imaginary modes first in `select_vibrational_indices()`, near-linear DOF conservation (`nfree == 5`), `direct_frequencies` normalization, `get_normal_modes()` finiteness checks, partial-`nfree` TR projection and null-basis reuse, and upfront parameter validation.
  - Fixed `validate_hessian()` non-finite handling and orthonormalized `null_basis`, upfront `indices`/shape validation and SVD rank filtering in `hessian_ops`, `ThermodynamicProperties` silently dropping `NaN`/`-Inf` frequencies and large-energy J/mol round-trip cancellation, `calculate_rotational_energy()` rotational-temperature validation, monoatomic/mutual-exclusion/`include_rotation=False` linear classification, targeted 2-axis rotational entropy error diagnostics, zero-mass rotational temperature guards, and quasi-harmonic edge cases (`+inf`, `freq_cutoff == 0.0`).
- **Optimizers, Strategies, Embedding & Interpolation**:
  - Fixed `batched_opt` FIRE step-0 `dt` halving, double `dt` shrinkage (`fdec²`) on retries, displacement-cap velocity scaling, `npos` off-by-one, `per_atom_3d` shape validation, transient NaN retries, reverted-step counting, `raw_energy=None` isolation, `BatchedMLIPEvaluator` heterogeneous `for_images` / `evaluate_strict` profiler preservation and transient-failure persistence, and `relax_batch_unrestrained()` convergence demotion and holonomic constraint retraction.
  - Fixed `embed` upstream `pysmiles` leading-atom `[C@H]`/`[C@@H]` enantiomer inversion, `@TH1`/`@TH2` normalization and non-tetrahedral stereo rejection, symmetry-aware RMSD dedup in `embed_with_mlip(n_conf > 1)`, `dry_run` warnings/parity, and `mlip_embed` chiral reflections, Haar-uniform random rotations, CN4 metal check, `preserve_stereo=False` guard weights, multi-fragment `mlip_energy` omission, aliased monoatomic trial arrays, and `check_topology_preserved()` dummy-atom/non-finite handling.
  - Fixed `conformers` / `GlobalMinimaStrategy` `MolGraph` recovery from `smiles`, E/Z double-bond and tight-stage topology/stereo validation, pre-dedup seeding, `energy_tol` consistency and basin-hopping `best_converged` propagation, `preserve_topology`/`preserve_stereo` guard weights, profiler attachment, `needs_hessian=False`, rotatable-bond atom-order independence, automorphism truncation warnings, and `cleanup_frequencies` / real `steps_taken` / `converged` reporting.
  - Fixed CI-NEB/NEB `band_fmax` default, spring `k` validation, ignored-threshold warnings, `PathManager.find_ts_guess` fallback, tangent projection under `FixAtoms`/`FixCartesian`, and symmetric-path batch evaluation in `PathManager`; fixed Growing String NaN-force non-convergence, `right_size == 0` indexing, un-latched `strings_met`, endpoint `steps`/constraint/`optimizer_kwargs` handling, and relaxed perpendicular thresholds; fixed `build_optimizer_kwargs("default", target="ts")`, `ts:interpolate` `initial_steps_taken` and profiler threading; and fixed upfront forbidden-backend/optimizer validation in `resolve_and_validate_ts_setup()`.
  - Fixed `HessianOptimizerBase.run()` initial convergence check when `nsteps > 0`, SciPy rejected-step `atoms` restoration, `SymmetryCalculatorWrapper.calculate` `None` return, `VerboseSella` / `VerboseSellaAnalytical` soft-constraint compatibility under `sella>=2.6`, `SymmetryCalculatorWrapper` electronic-state cache invalidation and batch sync, `ProfilerCalculatorWrapper` failed-probe counting and nested-wrapper replacement, `VerboseOptimizerWrapper` `verbose <= 0` logfile suppression and non-mutating `converged()`, `HessianOptimizerBase` canonical `method` normalization, `rfo` + `ts_search=False` rejection, unconstrained non-rotationally-invariant PES TR-projection guard, in-place frozen-DOF cache invalidation, trial-Hessian rollback, stale `_raw_hessian` resets, and `steps=0` handling; and fixed DHS stall detection, rollback, and holonomic projection sweeps.
  - Fixed `frequency_cleanup` TS ranking (`1 true + 1 shallow` over `0 true + 1 shallow`) and `relevant_imaginary_count(..., "ts")` true-imaginary reporting, all-frozen early exit, holonomic force constraints, amplitude cap, default `"sella"` under `FixInternals`/`FixBondLengths`, omitted `"converged"`, and post-perturbation symmetry unwrapping; fixed `LocalIRCStrategy` uphill polished endpoints, polish step-budget enforcement, `FixAtoms` sub-Hessian `indices`, zero-mass-weighted forces, symmetry unwrapping, `imag_threshold` forwarding, and stale `initial_hessian` resets; and fixed IDPP/Geodesic/Linear interpolation mid-relaxation overlap separation, `frozen_mask` validation, and non-convergence warnings.
- **I/O & CLI**:
  - Fixed extxyz `strict=True` comment metadata rejection, `FixAtoms`/`FixCartesian` round-tripping (dropping duplicate `move_mask` arrays), blank-line-separated XYZ frame corruption, invalid-element `KeyError` handling, scalar `energy=` multi-frame overwrites, ASE force constraints in cached XYZ writes, negative-start slice comment assignment, stale `_mult_explicit` on `spin=0` overrides, quoted comment tokenization, strict metadata validation, and `_forces` round-trip preservation.
  - Fixed `bond_changes()` permutation validation, all-H Kabsch alignment in `reaction_mapping`, Gaussian `index=slice(None)`, `opt=(saddle=0)`, and trailing-block fallback, PubChem multi-record SDF splitting preserving blank V2000 title lines, V2000 4-digit atom counts, `fetch_pubchem()` `embed_kwargs` forwarding, `Geometry.from_smiles()` `**kwargs` forwarding, `Geometry(ase_atoms=...)` charge/spin validation, `Geometry.with_positions()` explicit state preservation, and `Geometry.reorder_atoms()` key cleanup and `FixInternals(..., mic=True)` preservation.
  - Fixed CLI ignored-flag warnings (`--force-finite-diff-hessian` on path strategies, `--cleanup-frequencies` on `minima:global`, `--embed-kw` on non-SMILES inputs, `--temperature` with `--ts-kw validate_ts=true`), `ts_kwargs` preflight JSON validation, duplicate logging configuration, `minima` strategy option defaults (`None`), `_SKIP_JSON_KEYS` (`conformers`), imaginary-mode display threshold (`IMAGINARY_MODE_THRESHOLD_CM`), single-pass `--write-modes` preparation via `prepare_vibrational_modes()` / `PreparedVibrationalModes`, `write_vibrational_modes()` `-0.0` formatting / `NaN` guards / skipping frozen-only modes without creating empty directories, `input_stem()` `abspath` handling for `..`-containing files and `OSError` propagation, unused `--mode-*`/`--temperature`/strategy-option warnings, `famex path --strategy irc` redundant alignment, `load_path_structures(last_only=True)` (`OSError` propagation instead of masking as `BadParameter`), `ts --step-size` help default, 0-D/1D-object/2D frequency arrays, `_print_thermochemistry_summary()` missing-ZPE guard, `_filter_strategy_run_kwargs()` DHS alias clobbering, tuple/`np.bool_(False)` convergence checks, `_translate_load_errors()` `RuntimeError` handling, `ENOTDIR`/`EINVAL` path handling, and `PathManager.interpolate()` validation, end-frame constraint checking, and metadata templating.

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

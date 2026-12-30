# API Reference

Generated from the `famex` docstrings. Names in the table are importable from `famex` unless noted otherwise. The sections below document the same objects.

## Quick Reference

Day-to-day calls go through {py:class}`~famex.core.explorer.Explorer`.

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Name
  - Category
  - Description
* - {py:class}`~famex.core.explorer.Explorer`
  - Core
  - Main entry point: run minima/TS/path optimizations
* - {py:class}`~famex.io.geometry.Geometry`
  - I/O
  - Structure container returned by `read_geometry`
* - {py:func}`~famex.io.geometry.read_geometry`, {py:func}`~famex.io.geometry.write_geometry`, {py:func}`~famex.io.geometry.read_gaussian_input`
  - I/O
  - Read and write structure files (including Gaussian inputs)
* - {py:func}`~famex.embed.api.smiles_to_atoms`, {py:func}`~famex.embed.api.smiles_pair_to_atoms`, {py:func}`~famex.io.pubchem.fetch_pubchem`
  - I/O
  - Build 3D structures from SMILES (including mapped pairs) or PubChem
* - {py:func}`~famex.embed.mlip_embed.embed_with_mlip`, {py:class}`~famex.embed.mlip_embed.MLIPEmbedConfig`
  - Embedding
  - DG-free MLIP homotopy 2D→3D SMILES embedding
* - {py:func}`~famex.embed.conformers.generate_conformers`, {py:class}`~famex.embed.conformers.ConformerConfig`, {py:class}`~famex.embed.conformers.ConformerEnsemble`
  - Conformers
  - Global conformer search with batched MLIP relaxation and Boltzmann ranking
* - {py:func}`~famex.dock.rigid_dock.dock_complex_mlip`, {py:func}`~famex.dock.rigid_dock.dock_reaction_mlip`, {py:class}`~famex.dock.rigid_dock.RigidDockConfig`, {py:class}`~famex.dock.rigid_dock.DockResult`
  - Docking
  - Differentiable SE(3) MLIP rigid docking for standalone complexes and reactions
* - {py:class}`~famex.io.path_manager.PathManager`
  - I/O
  - Reaction paths: interpolation, TS guesses, duplicate removal
* - {py:func}`~famex.io.reaction.load_complex`, {py:func}`~famex.io.reaction_align.align_endpoints`
  - I/O
  - Assemble multi-fragment sides and map reactant/product atom indices
* - {py:class}`~famex.analysis.frequency.FrequencyAnalysis`
  - Analysis
  - Vibrational frequencies and thermodynamic properties (`calculate_hessian` / `require_hessian`)
* - {py:class}`~famex.analysis.hessian.HessianCalculator`
  - Analysis
  - Numerical Hessian construction
* - {py:class}`~famex.analysis.thermodynamics.ThermodynamicProperties`
  - Analysis
  - Thermochemistry from vibrational frequencies
* - {py:func}`~famex.backends.registry.create_calculator`, {py:data}`~famex.backends.registry.calculator_registry`
  - Backends
  - Build/look up an ASE calculator for a given backend
* - {py:func}`~famex.backends.availability.get_available_backends`, {py:func}`~famex.backends.availability.is_backend_available`
  - Backends
  - Check which backends are installed
* - {py:class}`~famex.core.exceptions.FAMEXError`, {py:class}`~famex.core.exceptions.BackendError`, {py:class}`~famex.core.exceptions.ConfigurationError`, {py:class}`~famex.core.exceptions.DependencyError`, {py:class}`~famex.core.exceptions.DownloadError`, {py:class}`~famex.core.exceptions.StrategyError`, {py:class}`~famex.core.exceptions.StrategyNotFoundError`, {py:class}`~famex.core.exceptions.TSValidationError`
  - Errors
  - Exception types (`BackendError`/`DependencyError` subclass `ImportError`; `ConfigurationError` subclasses `ValueError`; `DownloadError`/`StrategyError`/`StrategyNotFoundError`/`TSValidationError` subclass `RuntimeError`)
* - {py:class}`~famex.potentials.base_potential.BasePotential`, {py:class}`~famex.potentials.mock_potential.MockCalculator`
  - Potentials
  - Shared calculator API (`get_property`, forces coercion, FD Hessian fallback) and built-in harmonic mock
* - {py:class}`~famex.utils.profiler.PerformanceProfiler`, {py:data}`~famex.backends.dependencies.deps`, {py:func}`~famex.utils.hessian_ops.symmetrize_hessian`
  - Utils
  - Profiling, lazy dependency probing, and Hessian utilities (`symmetrize_hessian` imported from `famex.utils.hessian_ops`)
```

## Top-Level Package

```{eval-rst}
.. automodule:: famex
   :no-members:
```

## Core

### Explorer

```{eval-rst}
.. automodule:: famex.core.explorer
   :members:
```

### Strategy Base Classes & Config

```{eval-rst}
.. automodule:: famex.core.base_strategy
   :members:

.. automodule:: famex.strategies.local
   :members: LocalOptimizationConfig

.. automodule:: famex.optimizers.batched_opt
   :members: BatchedMLIPEvaluator, run_batched_fire, relax_batch_unrestrained

.. automodule:: famex.optimizers.ase_wrappers
   :members: VerboseBFGS, VerboseFIRE, VerboseLBFGS, VerboseOptimizerWrapper, VerboseSella, VerboseSellaAnalytical, ProfilerCalculatorWrapper, SymmetryCalculatorWrapper, make_analytical_hessian_function

.. automodule:: famex.optimizers.hessian_optimizer_base
   :members: HessianOptimizerBase, NewtonCG, RFOTransitionState, TrustExact, TrustKrylov, TrustNCG

.. automodule:: famex.optimizers.constants
   :members: is_sella_optimizer, is_sella_analytical_optimizer
```

### Exceptions

```{eval-rst}
.. automodule:: famex.core.exceptions
   :members:
   :exclude-members: CALCULATION_ERRORS
   :show-inheritance:
```

`FAMEXError`, `BackendError`, `ConfigurationError`, `DependencyError`,
`DownloadError`, `StrategyError`, `StrategyNotFoundError`, and
`TSValidationError` are also re-exported from both `famex.core` and the
top-level `famex` package.
`BackendError` and `DependencyError` subclass `ImportError`;
`ConfigurationError` subclasses `ValueError`; `TSValidationError` subclasses
`StrategyError` and `RuntimeError`. `DownloadError` covers failed HTTP
downloads (PubChem lookups and HTTPS fetches).

`Explorer` accepts `constraints` as a string, list of strings, or ASE
constraint list; unsupported types (such as `dict`) raise `TypeError`.

## Structures and I/O

### Geometry

```{eval-rst}
.. automodule:: famex.io.geometry
   :members:
```

### XYZ Files

```{eval-rst}
.. automodule:: famex.io.xyz_io
   :members:
```

### SMILES Embedding, Conformers & Docking

```{eval-rst}
.. automodule:: famex.embed.api
   :members: DEFAULT_EMBEDDER, EMBEDDERS, normalize_embedder, smiles_to_atoms, smiles_pair_to_atoms, embed_smiles

.. automodule:: famex.embed.mlip_embed
   :members: MLIPEmbedConfig, embed_with_mlip

.. automodule:: famex.embed.restraints
   :members: GraphRestraintModel

.. automodule:: famex.embed.conformers
   :members: ConformerConfig, ConformerEnsemble, generate_conformers

.. automodule:: famex.dock.potentials
   :members: DockingBiasPotential

.. automodule:: famex.dock.rigid_dock
   :members: RigidDockConfig, DockResult, dock_complex_mlip, dock_reaction_mlip, dock_reaction_endpoints_mlip

.. automodule:: famex.dock.se3
   :members: RigidBodySystem, so3_exp, so3_left_jacobian, super_fibonacci_rotations, validate_fragments
```

### PubChem

```{eval-rst}
.. automodule:: famex.io.pubchem
   :members: fetch_pubchem, parse_pubchem_query
```

### Reaction Paths

```{eval-rst}
.. automodule:: famex.io.path_manager
   :members:
```

### Bimolecular Assembly and Mapping

```{eval-rst}
.. automodule:: famex.io.reaction
   :members: load_atoms_from_path, load_structure_or_smiles, load_complex, load_reaction_endpoints, concatenate_fragments, split_reaction_smiles

.. automodule:: famex.io.reaction_align
   :members: align_endpoints
```

### Run Outputs

```{eval-rst}
.. automodule:: famex.io.run_output
   :members:
```

### Safe File & JSON I/O

```{eval-rst}
.. automodule:: famex.core.file_io
   :members:
```

### Vibrational Mode Animations

```{eval-rst}
.. automodule:: famex.io.modes
   :members:
```

## Backends

### Calculator Registry

```{eval-rst}
.. automodule:: famex.backends.registry
   :members: CalculatorRegistry, create_calculator, calculator_registry
```

### Backend Availability & Dependencies

```{eval-rst}
.. automodule:: famex.backends.availability
   :members: is_backend_available, get_available_backends, get_available_ml_backends, filter_available_backends, get_availability_reason, clear_availability_cache

.. automodule:: famex.backends.dependencies
   :members: DependencyManager, deps
```

### Calculator Cache & Model Names

```{eval-rst}
.. automodule:: famex.backends.cache
   :members: DEFAULT_CALCULATOR_CACHE_SIZE, CalculatorCache, get_or_create_cached_calculator, evict_cached_calculator, clear_all_caches

.. automodule:: famex.backends.constants
   :members: DEFAULT_MODELS

.. automodule:: famex.backends.model_names
   :members: UMA_DFTD3_FUNCTIONALS, canonicalize_model_name, normalize_uma_dftd3_functional, parse_mace_model_name, parse_pet_model_name, parse_pyscf_model_name
```

## Analysis

### Frequency Analysis

```{eval-rst}
.. automodule:: famex.analysis.frequency
   :members:
```

### Hessian

```{eval-rst}
.. automodule:: famex.analysis.hessian
   :members: HessianCalculator, EnergyBasedHessianCalculator

.. automodule:: famex.analysis.noise_estimation
   :members: RICHARDSON_ORDERS, AdaptiveDeltaResult, estimate_force_noise, estimate_optimal_delta, estimate_richardson_noise, search_optimal_delta

.. automodule:: famex.analysis.utils
   :members: validate_hessian, validate_adaptive_delta_params, evaluate_batch_forces

.. automodule:: famex.analysis.physics_constants
   :members: DEFAULT_FD_HESSIAN_DELTA, HESSIAN_ASYMMETRY_WARN_THRESHOLD, isotope_mass_amu
```

```{eval-rst}
.. automodule:: famex.utils.hessian_ops
   :members: symmetrize_hessian
```

### Symmetry

```{eval-rst}
.. automodule:: famex.analysis.symmetry
   :members: MolecularSymmetry, MolecularSymmetryPolicy, SymmetryHandler
```

### Thermochemistry

```{eval-rst}
.. automodule:: famex.analysis.thermodynamics
   :members:

.. automodule:: famex.analysis.quasiharmonic
   :members:

.. automodule:: famex.analysis.statistical_thermo
   :members:
```

## Constraints and Interpolation

### Constraints

```{eval-rst}
.. automodule:: famex.constraints.constraints
   :members:
```

### Interpolation

```{eval-rst}
.. automodule:: famex.interpolation.strategies
   :members:
   :exclude-members: idpp_energy_and_forces
```

## Potentials

Top-level `famex` lazily exports the backend potential classes (`UMAPotential`,
`AIMNet2Potential`, `MACEPotential`, `OrbPotential`, `PETPotential`,
`SO3LRPotential`, `TBLitePotential`, `PySCFPotential`, and `MockCalculator`),
and `famex.backends.registry.create_calculator()` constructs calculators by backend
name. `famex.potentials` exports `BasePotential` and `MockCalculator` directly;
concrete backend potential classes live in their respective
`famex.potentials.<backend>_potential` submodules (or are imported lazily from
top-level `famex`).

```{eval-rst}
.. automodule:: famex.potentials.base_potential
   :members: BasePotential

.. automodule:: famex.potentials.mock_potential
   :members: MockCalculator
```

## Utilities, Profiling & Logging

```{eval-rst}
.. automodule:: famex.utils.validation
   :members:

.. automodule:: famex.utils.profiler
   :members: PerformanceProfiler

.. automodule:: famex.utils.logging
   :members: setup_famex_logging, get_famex_logger, print_model_info

.. automodule:: famex.utils.ml_warnings
   :members: install_runtime_ml_filters, suppress_ml_warnings, quiet_backend_loading
```

`setup_famex_logging` installs two default StreamHandlers when the `famex`
logger has no handlers yet (routing `INFO`/`DEBUG` records to `stdout` and
`WARNING`/`ERROR`/`CRITICAL` records to `stderr`). Pre-existing handlers are
preserved unless `force=True`. Called from `Explorer.__init__`. ML runtime
warning filters are installed at CLI startup or explicitly via
`install_runtime_ml_filters()`.

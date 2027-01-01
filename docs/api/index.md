# API Reference

Public Python API generated from `famex` docstrings. Names in the quick-reference table are importable directly from top-level `famex` unless noted otherwise.

## Quick Reference

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Name
  - Category
  - Description
* - {py:class}`~famex.core.explorer.Explorer`
  - Core
  - Main entry point for minima, TS, and reaction-path workflows
* - {py:class}`~famex.core.exceptions.FAMEXError` (+ 7 subclasses)
  - Errors
  - `BackendError`, `ConfigurationError`, `DependencyError`, `DownloadError`, `StrategyError`, `StrategyNotFoundError`, `TSValidationError`
* - {py:class}`~famex.io.geometry.Geometry`, {py:func}`~famex.io.geometry.read_geometry`, {py:func}`~famex.io.geometry.write_geometry`, {py:func}`~famex.io.geometry.read_gaussian_input`
  - Structures
  - Structure container and file I/O (XYZ, extxyz, Gaussian, ASE formats)
* - {py:func}`~famex.embed.api.smiles_to_atoms`, {py:func}`~famex.embed.api.smiles_pair_to_atoms`, {py:func}`~famex.embed.api.embed_smiles`, {py:func}`~famex.io.pubchem.fetch_pubchem`
  - Embedding
  - Build 3D structures and reaction pairs from SMILES or PubChem
* - {py:func}`~famex.embed.mlip_embed.embed_with_mlip`, {py:class}`~famex.embed.mlip_embed.MLIPEmbedConfig`
  - Embedding
  - DG-free MLIP homotopy 2D→3D SMILES embedding
* - {py:func}`~famex.embed.conformers.generate_conformers`, {py:class}`~famex.embed.conformers.ConformerConfig`, {py:class}`~famex.embed.conformers.ConformerEnsemble`
  - Conformers
  - Global conformer search with batched MLIP relaxation and Boltzmann ranking
* - {py:func}`~famex.dock.rigid_dock.dock_complex_mlip`, {py:func}`~famex.dock.rigid_dock.dock_reaction_mlip`, {py:class}`~famex.dock.rigid_dock.RigidDockConfig`, {py:class}`~famex.dock.rigid_dock.DockResult`
  - Docking
  - Differentiable SE(3) MLIP rigid docking for complexes and reactions
* - {py:class}`~famex.io.path_manager.PathManager`, {py:func}`~famex.io.reaction.load_complex`, {py:func}`~famex.io.reaction_align.align_endpoints`
  - Paths
  - Path interpolation, multi-fragment assembly, and endpoint mapping
* - {py:class}`~famex.analysis.frequency.FrequencyAnalysis`, {py:class}`~famex.analysis.hessian.HessianCalculator`, {py:class}`~famex.analysis.thermodynamics.ThermodynamicProperties`
  - Analysis
  - Vibrational frequencies, numerical Hessians, and thermochemistry
* - {py:func}`~famex.backends.registry.create_calculator`, {py:data}`~famex.backends.registry.calculator_registry`, {py:func}`~famex.backends.availability.get_available_backends`, {py:func}`~famex.backends.availability.is_backend_available`
  - Backends
  - Calculator construction, registry, and backend availability checks
* - {py:class}`~famex.potentials.base_potential.BasePotential`, {py:class}`~famex.potentials.mock_potential.MockCalculator`, {py:class}`~famex.utils.profiler.PerformanceProfiler`
  - Potentials
  - Shared ASE calculator base class, mock backend, and profiling
```

```{toctree}
:maxdepth: 2

core
structures
analysis
backends
```

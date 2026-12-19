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
* - {py:func}`~famex.io.geometry.read_geometry`, {py:func}`~famex.io.geometry.write_geometry`
  - I/O
  - Read and write structure files
* - {py:func}`~famex.embed.api.smiles_to_atoms`, {py:func}`~famex.embed.api.smiles_pair_to_atoms`, {py:func}`~famex.io.pubchem.fetch_pubchem`
  - I/O
  - Build 3D structures from SMILES (including mapped pairs) or PubChem
* - {py:class}`~famex.io.path_manager.PathManager`
  - I/O
  - Reaction paths: interpolation, TS guesses, duplicate removal
* - {py:func}`~famex.io.reaction.load_complex`, {py:func}`~famex.io.reaction.align_endpoints`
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
* - {py:class}`~famex.core.exceptions.FAMEXError`, {py:class}`~famex.core.exceptions.BackendError`, {py:class}`~famex.core.exceptions.DependencyError`
  - Errors
  - Exception types; `BackendError`/`DependencyError` also subclass `ImportError`
* - {py:class}`~famex.potentials.base_potential.BasePotential`
  - Potentials
  - Shared calculator API (`get_property`, forces coercion, FD Hessian fallback)
* - {py:func}`~famex.utils.hessian_ops.symmetrize_hessian`
  - Utils
  - Symmetrize a Hessian matrix (imported from `famex.utils.hessian_ops`)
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

### Strategy Base Classes

```{eval-rst}
.. automodule:: famex.core.base_strategy
   :members:
```

### Exceptions

```{eval-rst}
.. automodule:: famex.core.exceptions
   :members:
   :show-inheritance:
```

`FAMEXError`, `BackendError`, `DependencyError`, and `DownloadError` are also
re-exported from `famex.core` (along with `StrategyError` and
`StrategyNotFoundError`) and `famex.utils.validation`, and the first three from
the top-level `famex` package. `BackendError` and `DependencyError` subclass
`ImportError`. `DownloadError` covers failed HTTP downloads (model checkpoints
and PubChem lookups).

`Explorer` accepts `constraints` as a string or ASE constraint list; dict form
raises `NotImplementedError`.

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

### SMILES Embedding

```{eval-rst}
.. automodule:: famex.embed.api
   :members: smiles_to_atoms, smiles_pair_to_atoms, embed_smiles, embed_smiles_pair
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
   :members: load_complex, load_reaction_endpoints, concatenate_fragments, align_endpoints, split_reaction_smiles
```

### Run Outputs

```{eval-rst}
.. automodule:: famex.io.run_output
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

### Backend Availability

```{eval-rst}
.. automodule:: famex.backends.availability
   :members: is_backend_available, get_available_backends, get_availability_reason, get_backend_error_message
```

## Analysis

### Frequency Analysis

```{eval-rst}
.. automodule:: famex.analysis.frequency
   :members:
   :exclude-members: ThermodynamicProperties, HessianCalculator
```

### Hessian

```{eval-rst}
.. automodule:: famex.analysis.hessian
   :members: HessianCalculator

.. automodule:: famex.analysis.physics_constants
   :members: DEFAULT_FD_HESSIAN_DELTA
```

```{eval-rst}
.. automodule:: famex.utils.hessian_ops
   :members: symmetrize_hessian
```

### Thermochemistry

```{eval-rst}
.. automodule:: famex.analysis.thermodynamics
   :members:
```

## Constraints and Interpolation

### Constraints

```{eval-rst}
.. automodule:: famex.constraints.constraints
   :members:
   :exclude-members: HarmonicAngleASEConstraint, HarmonicBondASEConstraint
```

### Interpolation

```{eval-rst}
.. automodule:: famex.interpolation.strategies
   :members:
   :exclude-members: idpp_energy_and_forces
```

## Potentials

Top-level `famex` and `famex.potentials` lazily export the backend potential
classes (`UMAPotential`, `AIMNet2Potential`, `MACEPotential`, `OrbPotential`,
`PETPotential`, `SO3LRPotential`, `TBLitePotential`, `PySCFPotential`, and
`MockCalculator`) together with their convenience factory functions
(`get_uma_calculator`, `get_aimnet2_calculator`, `get_mace_calculator`,
`get_orb_calculator`, `get_pet_calculator`, `get_so3lr_calculator`,
`get_tblite_calculator`, and `get_pyscf_calculator`).

```{eval-rst}
.. automodule:: famex.potentials.base_potential
   :members: BasePotential

.. automodule:: famex.potentials
   :members: get_uma_calculator, get_aimnet2_calculator, get_mace_calculator, get_orb_calculator, get_pet_calculator, get_so3lr_calculator, get_tblite_calculator, get_pyscf_calculator
   :noindex:
```

## Logging

```{eval-rst}
.. automodule:: famex.utils.logging
   :members: setup_famex_logging, get_famex_logger, get_famex_log_level, print_model_info
```

`setup_famex_logging` only installs a default StreamHandler when the `famex`
logger has no handlers yet. Pre-existing handlers are preserved unless
`force=True`. Called from `Explorer.__init__`.

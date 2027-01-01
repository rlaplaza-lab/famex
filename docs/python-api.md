# Python API Guide

Day-to-day workflows go through `famex.Explorer`. See the [API Reference](api/index.md) for complete signatures.

## `Explorer` Overview

```python
import famex

explorer = famex.Explorer(
    atoms,                    # ASE Atoms / Geometry or Sequence[Atoms]
    backend="uma",            # Backend keyword
    target="minima",          # minima | ts | path
    strategy="local",         # See Getting Started -> Core Concepts
    device=None,              # cpu | cuda | cuda:<index> (auto if None)
    local_optimizer="default",
    default_charge=0,
    default_spin=1,
    dock_mode="geometric",    # geometric | mlip
)
```

Convenience constructors & common methods:

```python
# Load from file (last frame on multi-frame files), SMILES, reaction SMILES, or PubChem
exp = famex.Explorer.from_file("molecule.xyz", backend="aimnet2", target="minima")
exp = famex.Explorer.from_smiles("CCO", backend="aimnet2", embedder="mlip")
exp = famex.Explorer.from_reaction(
    "C=CC=C.C=C>>C1CCC=CC1", backend="aimnet2", target="ts", strategy="growing_string",
    embedder="mlip", dock_mode="mlip",
)
exp = famex.Explorer.from_pubchem("aspirin", backend="aimnet2")

# Inspect config, apply constraints, and run
info = exp.explain_run()
opt_name = exp.get_effective_optimizer()
exp.apply_constraints(atoms)
result = exp.run(fmax=0.05, steps=1000, calculate_frequencies=False, record_history=False)

# Standalone frequencies and saving outputs
freq = exp.calculate_frequencies(result["optimized_atoms"], delta=0.01, method="auto")
exp.save_structure(result["optimized_atoms"], "optimized.xyz")
if "trajectory" in result:
    exp.save_trajectory(result["trajectory"], "path.xyz")
exp.save_vibrational_modes(freq, "modes_dir", atoms=result["optimized_atoms"], which="imaginary")
```

## Optimizers

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Optimizer
  - Order
  - Scope & notes
* - `default`
  - Auto
  - `lbfgs` for minima and IRC polishing; `rfo` for TS (ignored by `path:neb`/`cineb`/`interpolate`)
* - `lbfgs`
  - First
  - Minima/IRC only (rejected for TS); default for minima
* - `bfgs`
  - First
  - Minima/IRC only (rejected for TS)
* - `fire`
  - First
  - Minima/IRC only (rejected for TS); fast initial relaxation
* - `sella`
  - Second
  - Minima or TS; finite-difference Hessian; supports `FixInternals`
* - `sella-analytical`
  - Second
  - Minima or TS; analytical Hessian; supports `FixInternals`
* - `trust-krylov`
  - Second
  - Minima or TS; matrix-free trust-region Krylov
* - `trust-ncg`
  - Second
  - Minima or TS; trust-region nonlinear CG
* - `trust-exact`
  - Second
  - Minima or TS; exact trust-region subproblem
* - `newton-cg`
  - Second
  - Minima/IRC only (rejected for TS)
* - `rfo`
  - Second
  - TS only (rejected for minima/IRC); restricted-step partitioned RFO (default TS optimizer)
```

## Run Result Keys

Every `explorer.run()` dict contains `optimized_atoms` and `strategy`, plus strategy-dependent keys:

```{list-table}
:class: fit-table
:header-rows: 1

* - Key
  - Present when
* - `optimized_atoms`
  - Single `Atoms` (minima/TS) or `list[Atoms]` (path, `minima:interpolate`)
* - `trajectory`
  - End-to-end path (`neb`, `cineb`, `irc`, `interpolate`, `growing_string`) or ranked conformers/poses (`minima:global`, `minima:dock`)
* - `conformers`, `energies`, `boltzmann_weights`
  - `minima:global` ensemble, energies (eV), weights, and pruning counts (`n_generated`, `n_rejected_topology`, `n_rejected_stereo`, `n_pruned_duplicates`)
* - `poses`, `interaction_energies`, `docked_endpoints`
  - `minima:dock` ranked poses, optional interaction energies, and aligned reaction endpoints
* - `optimization_trajectory`
  - Step/iteration history when `record_history=True`
* - `search_path`
  - Two-ended TS search band/string when `record_history=True`
* - `forward_path`, `backward_path`
  - IRC branches (`path:irc`)
* - `converged`, `steps_taken`
  - After optimization (for `ts:cineb`/`growing_string`, reflects local TS refinement)
* - `frequency_analysis`, `free_energy_correction`, `is_minimum` / `is_ts`
  - When `calculate_frequencies=True`, `cleanup_frequencies=True`, or `require_ts=True`
* - `frequency_cleanup`
  - Cleanup attempt summary when `cleanup_frequencies=True`
* - `ts_validation`
  - Soft validation dict when `validate_ts=True` (default on `path:irc`)
* - `performance`
  - Timing and memory summary when `Explorer(..., profile=True)`
```

## Exceptions

Top-level `famex` exports the full exception hierarchy:

- `FAMEXError` (base)
- `BackendError`, `DependencyError` (subclass `ImportError`)
- `ConfigurationError` (subclasses `ValueError` — invalid device, optimizer, or parameters)
- `DownloadError`, `StrategyError`, `StrategyNotFoundError`, `TSValidationError` (subclass `RuntimeError`; `TSValidationError` subclasses `StrategyError` and is raised by `require_ts=True`)

## Calculator Caching & Batched Evaluation

- **LRU calculator cache**: Calculators are cached in memory via a thread-safe LRU cache (default size `3`, override with `FAMEX_CALCULATOR_CACHE_SIZE`, set `0` to disable; `so3lr` is excluded due to JAX `vmap` shape state). Model downloads are managed by each backend's native library.
- **Native AIMNet2 batching**: `AIMNet2Potential.calculate_batch()` evaluates size-grouped dense `(B, N, 3)` batches with automatic CUDA OOM chunk halving (no extra packages required).
- **TorchSim batching**: Installing optional `torch-sim-atomistic` enables packed multi-structure forward passes and batched independent L-BFGS (reusing final-state energies/forces directly without an extra forward pass) for UMA (without `--dftd3-functional`), single-model MACE, Orb, and PET (with `metatomic-torchsim`).
- **Accelerated workflows**: Batch-capable backends accelerate NEB/CI-NEB, GSM, DHS, IRC, `minima:interpolate`, `minima:global`, `minima:dock`, `--embedder mlip`, `PathManager.path_energies`, and single-pass deduplicated 5-point Richardson FD Hessians (25% fewer MLIP evaluations), with GPU memory gating and automatic serial fallback on OOM.

# User Guide

Reference for CLI, Python API, and backends.

## Core Concepts

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Target
  - Strategy
  - Description
* - `minima`
  - `local`
  - Direct local optimization
* - `minima`
  - `interpolate`
  - Minima from interpolated path
* - `minima`
  - `global`
  - Global conformer search with batched MLIP relaxation, symmetry-aware RMSD deduplication, and Boltzmann ranking
* - `minima`
  - `dock`
  - Differentiable SE(3) MLIP rigid docking for two or more fragments (standalone complexes or reaction endpoints)
* - `ts`
  - `local`
  - Local transition-state (TS) search
* - `ts`
  - `interpolate`
  - TS guess from Image-Dependent Pair Potential (IDPP) interpolation + local refinement
* - `ts`
  - `cineb`
  - IDPP path, energy-weighted Climbing-Image Nudged Elastic Band (CI-NEB; looser band `fmax`), then local TS refinement
* - `ts`
  - `dhs`
  - Dewar–Healy–Stewart (DHS) two-image bracket + local TS refinement
* - `ts`
  - `growing_string`
  - Double-ended growing string method (DE-GSM)
* - `path`
  - `neb`
  - Nudged Elastic Band (NEB) path optimization
* - `path`
  - `cineb`
  - CI-NEB path optimization
* - `path`
  - `irc`
  - Intrinsic Reaction Coordinate (IRC) path from transition state
* - `path`
  - `interpolate`
  - Generate path only (no optimization)
```

## Installation

```bash
pip install famex
# Or from source:
git clone https://github.com/rlaplaza-lab/famex.git && cd famex && pip install -e .

# UMA backend (CLI and Explorer default):
pip install famex[uma]
# equivalent to: pip install "fairchem-core>=2.27.0"

# Development / testing:
pip install -e ".[dev,uma]"
```

Install commands are in the [README](https://github.com/rlaplaza-lab/famex#readme). Checkpoints are in [Default models](#default-models).

Python 3.11–3.14. UMA and MACE need separate environments ([Dependency Conflicts](#dependency-conflicts)).

CLI and `Explorer` default to `uma`, checkpoint `uma-s-1p2`, task `omol`. `--backend aimnet2` uses the official `aimnet[ase]` package (`pip install famex[aimnet]`) and loads `aimnet2` by default (plus `aimnet2-2025`, `aimnet2-nse`, and `aimnet2-rxn`; see [AIMNet2 checkpoints](#aimnet2-checkpoints)).

## CLI Reference

Structure inputs for `minima`, `ts`, and `path` can be a geometry file, a SMILES string, `pubchem:NAME`, `cid:`, or a bare numeric CID. A bare non-numeric name on those commands is treated as SMILES. Use `--embedder pysmiles` (default, included with `famex`), `--embedder rdkit` (`pip install famex[rdkit]`), or `--embedder mlip` (DG-free MLIP homotopy on the chosen backend) when coordinates are built from SMILES.

Bimolecular (and other multi-fragment) reactions can be given as:

- Dot-separated SMILES on one side, for example `C=C.C=C`
- Several geometry files as reactant fragments, with repeatable `--product` fragments
- A reaction SMILES with one `>>`, for example `C=C.C=C>>C1CCC1`
- On `path` without `--product`, join several files for one endpoint with `::` (`r1.xyz::r2.xyz`)

FAMEX assembles each side into one complex and aligns endpoints. For SMILES-embedded or `::`-joined geometries, FAMEX finds an atom correspondence (OpenSMILES `[C:1]` maps when present, otherwise a search that maximizes conserved bonds and hydrogen-count agreement), reorders the product to match, and transforms each intact covalent molecule strictly as one rigid body (never distorting covalent bond lengths): unimolecular (`1 -> 1`) rearrangements are globally Kabsch-aligned, while multi-molecule endpoints are oriented along reactive/backside vectors and backed off to pre-reactive van der Waals approach distances so substitution or bimolecular endpoints never collapse onto zero separation. Prepared 3D single-complex geometry files with matching element sequences preserve their input atom indexing by default; pass `--remap-atoms` (`remap=True`) to opt in to graph-based atom reordering. Explicit maps are optional for typical bimolecular reactions such as Diels–Alder. When `--default-charge` (or `default_charge` in `Explorer.from_reaction`, or `charge` with `overwrite_charge=True` in `load_complex`) is omitted, multi-fragment formal charges (`sum(q_i)`) are summed automatically across fragments; passing an explicit value overrides them. FAMEX never infers spin multiplicity (nor molecular charge from ASE `initial_charges`): systems default to neutral singlets (`charge=0`, `spin=1`) and raise `ValueError` if electron-count/spin parity is incompatible or if open-shell fragments are combined without an explicit `--default-spin` / `spin`.

### Global Options

`minima`, `ts`, and `path` share these options. `--freq`, `--temperature`, `--cleanup-frequencies`, and the vibrational-mode animation flags apply to `minima` and `ts` only; `--ts-kw` applies to `ts` only (see [Transition State Optimization](#transition-state-optimization)).

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `--backend`
  - `uma`
  - Backend: `uma`, `aimnet2`, `mace`, `orb`, `so3lr`, `tblite`, `pet`, `pyscf`, `mock`
* - `--model-name`
  - backend default
  - Override model (see [Default models](#default-models) when omitted)
* - `--model-path`
  - `None`
  - Path to local model file (supported by `aimnet2` and `pet`; ignored with a warning for other backends; accepts safe relative or absolute paths, rejecting traversal components and symlinks)
* - `--device`
  - `None`
  - `cpu`, `cuda`, or `cuda:<index>`. Omitted: CUDA when PyTorch (or JAX for `so3lr`) sees a GPU, otherwise CPU. Explicit CUDA requests are validated eagerly against the selected backend (`ConfigurationError` if unavailable or out of range); `tblite` and `pyscf` stay on CPU and reject CUDA
* - `--task-name`
  - `omol` (UMA)
  - UMA task head: `omol`, `omat`, `omc`, `oc20`, `oc25`, `odac`, `oc22` (ignored for other backends)
* - `--dftd3-functional`
  - `None`
  - Optional FairChem DFT-D3(BJ) wrap for UMA: `r2scan` or `pbe` (analytical UMA Hessians automatically add the finite-difference D3 dispersion Hessian)
* - `--default-charge`
  - `0`
  - Default molecular charge when structure metadata is absent; multi-fragment charges are summed automatically unless `--default-charge` is explicitly passed on the CLI
* - `--default-spin`
  - `1`
  - Default spin multiplicity (`>= 0`; `0` automatically for non-`omol` UMA tasks when unspecified). Spin is never inferred from SMILES, PubChem, or fragment coupling; open-shell systems require an explicit `--default-spin` (or structure spin metadata) or FAMEX raises `ValueError` on electron/spin parity mismatch.
* - `--local-optimizer`
  - `default`
  - Local optimizer: `default`, `lbfgs`, `bfgs`, `fire`, `sella`, `sella-analytical`, `trust-krylov`, `trust-ncg`, `trust-exact`, `newton-cg`, `rfo`. `default` selects `lbfgs` for minima and path, and `rfo` for TS. `lbfgs`, `bfgs`, `fire`, and `newton-cg` are minima/IRC-only (rejected for TS); `rfo` is TS-only (rejected for minima/IRC); ignored for `path` `neb`, `cineb`, and `interpolate`.
* - `--optimizer-kw`
  - `None`
  - Optimizer kwargs as key=value, repeatable
* - `--constraints`
  - `None`
  - Semicolon-separated constraints spec string; e.g., `'fix 0,1; harmonic_bond 2,3 k=5.0; fixinternals_bond 4,5 value=1.25'`. Supported types: `fix`, `harmonic_position`, `harmonic_bond` (symmetric two-sided harmonic restraint), `harmonic_angle` (supports linear `180°` angles), `fixinternals_bond` (Å), `fixinternals_angle` (degrees, `0 < value < 180`), and `fixinternals_dihedral` (degrees, `-360 <= value <= 360`). Multiple `fixinternals_*` specs are combined into one coupled `FixInternals`; `Explorer` constraints are applied idempotently. Note: `fixinternals_*` requires `lbfgs`, `bfgs`, `fire`, `sella`, or `sella-analytical` (for TS, pass `--local-optimizer sella` or `--local-optimizer sella-analytical`, or use `harmonic_*` restraints; Hessian optimizers reject `FixInternals`)
* - `--verbose`, `-v`
  - `0` (quiet)
  - `0` quiet / `1` normal / `2+` debug. Same scale as `Explorer(verbose=…)`; CLI default is `0`, Python default is `1`. Warnings and errors are routed to `stderr`; `-vv` disables ML warning suppression and re-raises unexpected internal exceptions with full tracebacks.
* - `--temperature`
  - `298.15`
  - `minima` and `ts` only. Temperature in Kelvin for thermodynamic calculations
* - `--dry-run`
  - `False`
  - Validate inputs and show strategy selection without running
* - `--allow-unconverged`
  - `False`
  - Exit with status `0` even if optimization does not reach `--fmax` (by default the CLI saves outputs and exits with status `1` on non-convergence)
* - `--no-symmetry`
  - off (symmetry on)
  - Disable point-group detection and force/Hessian symmetrization (libmolsymm)
* - `--point-group`
  - `None`
  - Enforce this point group (e.g. `C2v`). Projects input geometry onto the group within `--symmetry-tolerance`, or errors if incompatible
* - `--symmetry-tolerance`
  - `1e-3` (PES) / `0.05` (thermo)
  - libmolsymm geometry tolerance in Å; defaults to `DEFAULT_SYMMETRY_TOLERANCE` (`1e-3` Å) for PES force/Hessian symmetrization and `DEFAULT_THERMO_SYMMETRY_TOLERANCE` (`0.05` Å) for thermochemistry symmetry detection (passing an explicit value overrides both)
* - `--freq`, `--frequencies`
  - `False`
  - `minima` and `ts` only. Perform frequency analysis after optimization (includes thermodynamic properties)
* - `--write-modes`
  - `False`
  - `minima` and `ts` only. Write each vibrational mode as a multi-frame XYZ animation. Implies `--freq`
* - `--modes`
  - `all`
  - `all` or `imaginary`. Which modes `--write-modes` animates. `imaginary` keeps frequencies below -50 cm⁻¹. Ignored when `--mode-index` is set
* - `--mode-index`
  - `None`
  - Vibrational mode index to write (`>= 0`). Repeatable. Overrides `--modes`
* - `--mode-frames`
  - `20`
  - Frames in each mode animation (minimum 3)
* - `--mode-amplitude`
  - `0.3`
  - Largest atomic displacement in each animation, in angstroms (must be `> 0`)
* - `--cleanup-frequencies`
  - `False`
  - `minima` and `ts` only. After optimization, Hessian cleanup until there are 0 (minimum) or 1 (TS) relevant imaginary frequencies
* - `--force-finite-diff-hessian`
  - `False`
  - Force finite-difference Hessians for TS optimizers and frequency calculations. When disabled (default), backends with analytical Hessian support (`uma`, `mace`, `aimnet2`, `orb` conservative models, `pet`, `so3lr`, `pyscf`) use the analytical Hessian automatically. `tblite` and non-conservative Orb models fall back to finite differences.
```

### Minima Optimization

Optimize molecular structures to find energy minima.

#### Options

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `INPUT...`
  - required
  - One or more reactant fragments: geometry file, SMILES (including `.` disconnected molecules), `pubchem:NAME`, `cid:2244`, or a bare numeric CID. A reaction SMILES with `>>` also supplies the product. (positional)
* - `--strategy`
  - `local`
  - Optimization strategy: `local`, `interpolate`, `global`, `dock`
* - `--product`
  - none
  - Product geometry, SMILES, or fragment; repeatable. Required for `interpolate`, optional for `dock`, unless `INPUT` is a reaction SMILES
* - `--embedder`
  - `pysmiles`
  - SMILES 3D method: `pysmiles`, `rdkit`, or `mlip` (DG-free MLIP homotopy)
* - `--dock-mode`
  - `geometric`
  - Multi-fragment reaction endpoint docking mode: `geometric` (fast Kabsch/hard-sphere) or `mlip` (differentiable SE(3) MLIP rigid docking)
* - `--remap-atoms/--no-remap-atoms`
  - `--no-remap-atoms`
  - Opt in to graph-based atom reordering across pre-indexed 3D reaction endpoints (SMILES and multi-fragment endpoints remap automatically)
* - `--output`
  - auto
  - Output optimized XYZ path. Replaces only the default file
* - `--history`
  - `False`
  - Also write the optimizer step history
* - `--fmax`
  - `0.05`
  - Convergence threshold
* - `--steps`
  - `1000`
  - Max optimization steps
* - `--npoints`
  - `11`
  - Number of interpolation points (interpolate strategy only). Must be at least 2
* - `--interp`
  - `geodesic`
  - Interpolation method: `linear`, `geodesic`, `idpp` (same names as `INTERPOLATION_REGISTRY`)
* - `--n-conf`
  - `10`
  - Max conformers to return (`global` strategy only)
* - `--energy-window`
  - `0.25`
  - Conformer energy window above global minimum in eV (`global` strategy only)
* - `--rmsd-tol`
  - `0.25` (`global`); `0.35` (`dock`)
  - Heavy-atom RMSD deduplication threshold in Å (`global` and `dock` strategies)
* - `--search-mode`
  - `funnel`
  - Global conformer search mode: `funnel` or `basin_hopping` (`global` strategy only)
* - `--seed-method`
  - `mlip`
  - Initial SMILES seeding method for global conformer search: `pysmiles`, `rdkit`, or `mlip` (`global` strategy only)
* - `--n-poses`
  - auto
  - Initial rigid poses to screen (`dock` strategy only)
* - `--n-refine`
  - `8`
  - Top rigid poses to optimize in SE(3) (`dock` strategy only)
* - `--reactive-pair`
  - `None`
  - Cross-fragment reactive atom pair `'i,j'` (distinct 0-based integers, repeatable; `dock` strategy only)
* - `--polish/--no-polish`
  - `--polish`
  - Run short unbiased rigid polish after biased SE(3) docking (`dock` strategy only)
* - `--relax-docked`
  - `False`
  - Follow rigid docking with unconstrained local minima relaxation (`dock` strategy only)
```

#### Examples

```bash
# Basic local optimization
famex minima --strategy local molecule.xyz

# With specific backend and convergence
famex minima --strategy local molecule.xyz --backend aimnet2 --fmax 0.01

# Two-ended minima search via interpolation
famex minima --strategy interpolate reactant.xyz --product product.xyz --npoints 21

# Bimolecular association from SMILES
famex minima --strategy interpolate "C.O" --product "CO"

# DG-free MLIP embedding directly from SMILES
famex minima --strategy local "CCO" --embedder mlip --backend aimnet2

# Global conformer search
famex minima --strategy global "CCCC" --backend aimnet2 --n-conf 10 --search-mode funnel

# Standalone rigid fragment docking (non-covalent complex)
famex minima --strategy dock "O.O" --backend aimnet2 --n-refine 8

# Reaction-guided rigid docking with optional post-dock relaxation
famex minima --strategy dock "C=CC=C.C=C>>C1CCC=CC1" --backend aimnet2 --relax-docked

# With constraints
famex minima --strategy local molecule.xyz --constraints "fix 0,1,2"

# Dry run to check strategy selection
famex minima --strategy local molecule.xyz --dry-run

# Animate every vibrational mode (also runs the frequency analysis)
famex minima --strategy local molecule.xyz --write-modes
```

#### Output Files

The default file follows the target. `local` omits the strategy name.

- Local optimization: `{input}.minima.xyz` (one structure)
- Interpolate optimization: `{input}.minima.interpolate.xyz` (one optimized minimum per image)
- Global conformer search: `{input}.minima.global.xyz` (lowest-energy conformer; the full ranked conformer ensemble is returned on `result["conformers"]` and `result["trajectory"]` in Python)
- Rigid docking: `{input}.minima.dock.xyz` (lowest-energy docked complex; the full pose ensemble is returned on `result["poses"]` and `result["trajectory"]` in Python)

`--history` also writes optimizer steps: `{input}.minima_trajectory.xyz` or `{input}.minima.interpolate_trajectory.xyz`. Frames from an interpolated minima search are tagged with `image` and `step` in the XYZ comment.

`--write-modes` writes one multi-frame XYZ per mode under `{output_stem}_modes/` (e.g. `water.minima_modes/mode_000_1234.5cm-1.xyz`). Frame 0 is the optimized geometry; peak displacement is `--mode-amplitude`. Interpolated minima use an `image{i}_` prefix and skip images without frequency analysis.

When `--freq`, `--cleanup-frequencies`, or `--write-modes` runs frequency analysis, a companion `{output_stem}.json` file is written alongside the XYZ output with frequencies, thermochemistry, and validation metadata.

### Transition State Optimization

Find and optimize transition state structures.

#### Options

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `INPUT...`
  - required
  - One or more reactant fragments: geometry file, SMILES (including `.` molecules), `pubchem:NAME`, `cid:`, or a bare CID. A reaction SMILES with `>>` also supplies the product. (positional)
* - `--strategy`
  - `local`
  - Optimization strategy: `local`, `interpolate`, `cineb`, `growing_string`, `dhs`
* - `--product`
  - none
  - Product geometry, SMILES, or fragment; repeatable. Required for interpolate/cineb/growing_string/dhs unless `INPUT` is a reaction SMILES
* - `--embedder`
  - `pysmiles`
  - SMILES 3D method: `pysmiles`, `rdkit`, or `mlip` (DG-free MLIP homotopy)
* - `--dock-mode`
  - `geometric`
  - Multi-fragment reaction endpoint docking mode: `geometric` (fast Kabsch/hard-sphere) or `mlip` (differentiable SE(3) MLIP rigid docking)
* - `--remap-atoms/--no-remap-atoms`
  - `--no-remap-atoms`
  - Opt in to graph-based atom reordering across pre-indexed 3D reaction endpoints (SMILES and multi-fragment endpoints remap automatically)
* - `--output`
  - auto
  - Output TS XYZ path. Replaces only the default file
* - `--history`
  - `False`
  - Also write the search path and the local TS optimizer history
* - `--fmax`
  - `0.05`
  - Convergence threshold for local TS refinement (for `growing_string`, controls string convergence and endpoint relaxation while local TS refinement uses `min(fmax, 0.01)`)
* - `--steps`
  - strategy default
  - Max optimization steps. `1000` for local, interpolate, and cineb; `200` for growing_string and dhs
* - `--npoints`
  - strategy default
  - Images: `11` for interpolate and cineb; `15` for growing_string. Minimum `3` for all multi-structure `ts` strategies (`interpolate`, `cineb`, `growing_string`)
* - `--interp`
  - `idpp`
  - Interpolation method (interpolate/cineb; default IDPP; same names as `INTERPOLATION_REGISTRY`)
* - `--spring-constant`
  - `5.0`
  - Upper spring constant for energy-weighted CI-NEB (`cineb`)
* - `--path-fmax`
  - `None`
  - CI-NEB band force threshold in eV/Å before local TS refinement (`cineb` strategy only; in Python, `ts_refinement_steps` and `ts_refinement_fmax` can also be set independently)
* - `--distance-threshold`
  - strategy default
  - growing_string: 0.05; dhs `dist_tol`: 0.5
* - `--step-size`
  - strategy default
  - growing_string: 0.1; dhs `large_step`: 0.2
* - `--dhs-small-step`
  - `0.05`
  - DHS small step when images are close
* - `--dhs-switch-thresh`
  - `1.5`
  - DHS distance below which small_step is used
* - `--ts-kw`
  - `None`
  - TS optimizer kwargs as `key=value`, repeatable (`famex ts` only)
* - `--require-ts/--allow-ts`
  - `--allow-ts`
  - For all `famex ts` strategies: fail (raise `TSValidationError` in Python) unless local TS optimization converged and the result is vibrationally a first-order saddle (exactly one imaginary mode). For growing string, whether the two sides formally met does not affect this check.
```

#### Examples

```bash
# Basic local TS optimization
famex ts --strategy local ts_guess.xyz

# With frequency analysis
famex ts --strategy local ts_guess.xyz --freq

# Animate the imaginary mode
famex ts --strategy local ts_guess.xyz --write-modes --modes imaginary

# With custom optimizer
famex ts --strategy local ts_guess.xyz --local-optimizer rfo --fmax 0.02

# TS from IDPP interpolation
famex ts --strategy interpolate reactant.xyz --product product.xyz

# With custom settings
famex ts --strategy interpolate reactant.xyz --product product.xyz --npoints 15 --interp idpp

# Bimolecular: two ethene files to cyclobutane, or reaction SMILES (optionally with MLIP embedding & docking)
famex ts --strategy interpolate ethene.xyz ethene.xyz --product cyclobutane.xyz
famex ts --strategy interpolate "C=C.C=C>>C1CCC1"
famex ts --strategy growing_string "C=CC=C.C=C>>C1CCC=CC1" --embedder mlip --dock-mode mlip --backend aimnet2 --require-ts

# CI-NEB TS guess (IDPP + energy-weighted springs, looser band fmax)
famex ts --strategy cineb reactant.xyz --product product.xyz

# Dewar–Healy–Stewart bracket
famex ts --strategy dhs reactant.xyz --product product.xyz

# Growing string method
famex ts --strategy growing_string reactant.xyz --product product.xyz --npoints 20 --step-size 0.1

# Strict validation (raises unless vibrationally a first-order saddle)
famex ts --strategy local ts_guess.xyz --require-ts
famex ts --strategy growing_string reactant.xyz --product product.xyz --require-ts

# Interpolated TS with frequency analysis
famex ts --strategy interpolate reactant.xyz --product product.xyz --freq
```

#### Output Files

The default file is always the single optimized saddle.

- Local TS: `{input}.ts.xyz`
- Interpolated TS: `{input}.ts.interpolate.xyz`
- CI-NEB TS: `{input}.ts.cineb.xyz`
- DHS TS: `{input}.ts.dhs.xyz`
- Growing string TS: `{input}.ts.growing_string.xyz`

`--history` also writes:

- Local optimizer steps: `{input}.ts_trajectory.xyz`, or `{input}.ts.{strategy}_trajectory.xyz` for the refinement inside another TS method
- The search geometry that is not the default file: `{input}.ts.{strategy}_path.xyz` (interpolation guess, CI-NEB band, DHS bracket images, or the growing-string path from reactant to product)

`--write-modes` writes the same mode animations as `minima`, in a directory beside the TS geometry file (`{output_stem}_modes/`).

When `--freq`, `--cleanup-frequencies`, `--write-modes`, or `--require-ts` runs frequency analysis, a companion `{output_stem}.json` file is written alongside the TS XYZ output.

### Reaction Path Optimization

Generate and optimize reaction pathways.

#### Options

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `STRUCTURES...`
  - required
  - One or more endpoints, or reactant fragments when `--product` is set. Each may be a geometry file, SMILES, `pubchem:NAME`, `cid:`, or a bare CID. Join several files for one endpoint with `::`. A reaction SMILES with `>>` builds both sides. A single multi-frame XYZ is the path guess when `--product` is omitted. (positional)
* - `--product`
  - none
  - Product fragment(s); repeatable. When set, positional arguments are reactant fragments
* - `--strategy`
  - `neb`
  - Path optimization strategy: `interpolate`, `neb`, `cineb`, `irc`
* - `--embedder`
  - `pysmiles`
  - SMILES 3D method: `pysmiles`, `rdkit`, or `mlip` (DG-free MLIP homotopy)
* - `--dock-mode`
  - `geometric`
  - Multi-fragment reaction endpoint docking mode: `geometric` (fast Kabsch/hard-sphere) or `mlip` (differentiable SE(3) MLIP rigid docking)
* - `--remap-atoms/--no-remap-atoms`
  - `--no-remap-atoms`
  - Opt in to graph-based atom reordering across pre-indexed 3D reaction endpoints (SMILES and multi-fragment endpoints remap automatically)
* - `--output`
  - auto
  - Output trajectory XYZ path. Replaces only the default file
* - `--history`
  - `False`
  - Also write the NEB or CI-NEB iteration history, or IRC forward and reverse branches
* - `--fmax`
  - `0.05`
  - Convergence threshold
* - `--steps`
  - strategy default
  - Max optimization steps. `1000` for neb and cineb; `100` for irc. interpolate does not optimize
* - `--npoints`
  - `11`
  - Number of images in path. Must be at least `2` for `interpolate` and at least `3` for `neb` / `cineb`
* - `--interp`
  - `geodesic`
  - Initial interpolation method (same names as `INTERPOLATION_REGISTRY`)
* - `--spring-constant`
  - `5.0`
  - Spring constant for NEB/CI-NEB (same default as the Python strategies; in Python, `spring_constant_lower` can also be passed to `path:neb`, `path:cineb`, or `ts:cineb` to set the lower energy-weighted spring bound)
* - `--step-size`
  - `0.1`
  - IRC step size in amu^(1/2) Å (IRC only)
* - `--direction`
  - `both`
  - Direction: `forward`, `backward`, `both` (IRC strategy only)
```

#### Examples

```bash
# Raw interpolation (two structures)
famex path --strategy interpolate reactant.xyz product.xyz

# Bimolecular reactant fragments plus product
famex path --strategy neb r1.xyz r2.xyz --product product.xyz

# NEB path optimization (two structures)
famex path --strategy neb reactant.xyz product.xyz

# NEB with multiple intermediate structures
famex path --strategy neb reactant.xyz intermediate.xyz product.xyz --npoints 11

# CI-NEB path optimization
famex path --strategy cineb reactant.xyz product.xyz

# IRC from transition state (single structure)
famex path --strategy irc ts.xyz --direction both
```

#### Output Files

The default file is the path from one end to the other. NEB, CI-NEB, and interpolation run from reactant to product. IRC with `--direction both` is the reversed backward branch, then the transition state, then the forward branch. A one-sided IRC writes that side plus the transition state under the same default name.

- Interpolation: `{input}.path.interpolate.xyz`
- NEB: `{input}.path.neb.xyz`
- CI-NEB: `{input}.path.cineb.xyz`
- IRC: `{input}.path.irc.xyz`

`--history` also writes `{input}.path.neb_trajectory.xyz` or `{input}.path.cineb_trajectory.xyz` (one frame per image per iteration, with `iteration` and `image` in the XYZ comment), and `{input}.path.irc_forward.xyz` / `{input}.path.irc_reverse.xyz` for the IRC branches that were followed.

### Calculator Caching

Calculator instances are cached in memory in a thread-safe LRU cache (default size `3`, configurable via `FAMEX_CALCULATOR_CACHE_SIZE`; set to `0` to disable in-memory calculator caching; `so3lr` is excluded due to JAX `vmap` shape state). Model checkpoint downloads are managed by each backend's native library (`fairchem`, `aimnet`, `mace-torch`, `orb-models`, `upet`, `so3lr`).

### Structure Inputs (File, SMILES, PubChem)

`famex minima`, `famex ts`, and `famex path` accept a geometry file, a SMILES string, `pubchem:NAME`, `cid:2244`, or a bare numeric CID anywhere a structure is expected (including `--product` and path endpoints). A bare non-numeric name is SMILES, not a PubChem lookup. Endpoints of one calculation must have the same number of atoms and matching element symbols at each index (after any atom-mapping reorder).

When the input is SMILES (or PubChem has no 3D conformer), coordinates are built internally. `--embedder` selects the method:

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Embedder
  - Install
  - What it does
* - `pysmiles` (default)
  - included with `famex`
  - Universal Force Field (UFF) distance geometry, then a short UFF-like cleanup (`energy=None`)
* - `rdkit`
  - `pip install famex[rdkit]`
  - RDKit ETKDGv3 distance-geometry embedder (returns unminimized, unranked starting conformers with `energy=None`)
* - `mlip`
  - any MLIP backend (`aimnet2`, `uma`, …)
  - DG-free MLIP homotopy embedding directly on the chosen backend PES (graph restraints + MLIP forces, no UFF/MDS/distance-bounds); preserves `@`/`@@` and `/`/`\` stereochemistry and lets the MLIP determine unconstrained coordination geometries (e.g. square-planar vs tetrahedral metal complexes). Returns MLIP-relaxed, energy-ranked conformers with `geom.energy`. On `--dry-run`, embedding is deferred so no GPU/backend model is loaded.
```

For `pysmiles` and `rdkit`, the result is a starting geometry to pass into optimization (for example `famex minima`). `--embedder mlip` relaxes directly on the active MLIP PES during embedding (and can still be polished tightly with `famex minima --strategy local`).

```bash
famex minima --strategy local "CCO" --backend aimnet2 --embedder pysmiles
famex minima --strategy local "CCO" --embedder rdkit --backend aimnet2
famex minima --strategy local "CCO" --embedder mlip --backend aimnet2
famex minima --strategy local pubchem:aspirin --backend aimnet2
famex minima --strategy local cid:2244 --backend aimnet2
```

```python
from famex import Explorer, smiles_to_atoms
from famex.io.geometry import Geometry

geom = smiles_to_atoms("CCO")
rdkit_geom = smiles_to_atoms("CCO", embedder="rdkit")
explorer = Explorer.from_smiles(
    "CCO", backend="uma", target="minima", strategy="local", embedder="pysmiles"
)
mlip_explorer = Explorer.from_smiles(
    "CCO", backend="aimnet2", target="minima", strategy="local", embedder="mlip"
)
pubchem_geom = Geometry.from_pubchem("aspirin")
explorer = Explorer.from_pubchem("aspirin", backend="uma", target="minima", strategy="local")
```

Limits of the pysmiles embedder:

- Four-coordinate centers are embedded as tetrahedral. Square-planar versus tetrahedral, and octahedral chirality, are not in ordinary SMILES.
- Write metal charges and ligand bonds explicitly. Dative `A->B` is not OpenSMILES; use a normal bond, with charge separation when you need it (`[C-]#[O+]`).
- No periodic crystals. Dot-disconnected fragments (salts) are embedded separately and placed at a van der Waals contact.
- 1–4 distances use generic cis/gauche/trans windows, not element-specific torsion terms. `@` / `@@` and `/` `\` stereo are enforced when the SMILES contains them.

RDKit ETKDGv3 follows RDKit's own valence and UFF atom types. It can reject metal SMILES that the pysmiles path embeds, including `[Ni](C#[O])4`. Dot-disconnected fragments (salts) are separated at van der Waals contact. The PubChem conformer is a computed model, not a crystal structure.

## Python API

### Explorer Class

```python
from famex import Explorer

explorer = Explorer(
    atoms,  # Atoms or Sequence[Atoms]
    backend="uma",  # Backend name
    target="minima",  # Target: minima|ts|path
    strategy="local",  # Strategy: local|global|dock|neb|cineb|interpolate|growing_string|dhs|irc
    device=None,  # Device: cpu|cuda|cuda:<index> (auto-detected if None)
    local_optimizer="default",  # Optimizer (auto-selects based on target)
    default_charge=0,
    default_spin=1,
    dock_mode="geometric",  # Multi-fragment reaction docking: geometric|mlip
)
```

**Targets/Strategies:** see [Core Concepts](#core-concepts)

**Optimizers:** `default` selects `lbfgs` for minima and `path:irc`, and `rfo` for TS (`path` `neb`/`cineb` use Band FIRE and ignore `local_optimizer`; `path:interpolate` does not optimize). First-order: `lbfgs`, `bfgs`, `fire`. Second-order: `sella`, `sella-analytical`, `trust-krylov`, `trust-ncg`, `trust-exact`, `newton-cg`, `rfo`. `lbfgs`, `bfgs`, `fire`, and `newton-cg` are minima/IRC-only (rejected for TS with `ConfigurationError`); `rfo` is TS-only (rejected for minima/IRC with `ConfigurationError`).

**Exceptions & Inspection:** Top-level `famex` exports `FAMEXError`, `BackendError`, `ConfigurationError` (invalid device/optimizer/config), `DependencyError`, and `TSValidationError` (raised by `require_ts=True`). Inspect resolved configuration with `explorer.get_effective_optimizer()` and `explorer.explain_run()`, or attach configured constraints directly with `explorer.apply_constraints(atoms)`.

### Key Methods

```python
# Run optimization
result = explorer.run(fmax=0.05, steps=1000, calculate_frequencies=False)

# Keep optimizer steps and search paths on the result. Write them with
# famex.io.run_output.write_run_outputs(..., history=True).
result = explorer.run(record_history=True)

# Load from file (multi-frame files select the last frame with a warning), SMILES, or reaction SMILES
explorer = Explorer.from_file("molecule.xyz", backend="uma", target="minima")
explorer = Explorer.from_smiles("CCO", backend="uma", target="minima", strategy="local")
rxn_explorer = Explorer.from_reaction(
    "C=CC=C.C=C>>C1CCC=CC1",
    backend="uma",
    target="ts",
    strategy="interpolate",
    embedder="mlip",
    dock_mode="mlip",
)

# Calculate frequencies on the optimized structure (omitting atoms uses self.atoms_list[0])
freq_result = explorer.calculate_frequencies(result["optimized_atoms"], delta=0.01, method="auto")
# TS check: freq_result["is_ts"] or freq_result["ts_analysis"]["n_imaginary_frequencies"] == 1

# Save results
explorer.save_structure(result["optimized_atoms"], "output.xyz")
if "trajectory" in result:
    explorer.save_trajectory(result["trajectory"], "path.xyz")

# One multi-frame XYZ per mode. which="imaginary" keeps frequencies below -50 cm⁻¹.
# famex.io.write_vibrational_modes writes the same files without an Explorer.
explorer.save_vibrational_modes(freq_result, "water.minima_modes", atoms=result["optimized_atoms"])
```

### Run Result Keys

Strategy results always include `optimized_atoms` and `strategy`. Common optional keys:

```{list-table}
:class: fit-table
:header-rows: 1

* - Key
  - When present
* - `optimized_atoms`
  - Single `Atoms` (minima/TS) or `list[Atoms]` (path, and minima interpolation)
* - `trajectory`
  - End-to-end path for `neb`, `cineb`, `irc`, `interpolate`, and growing string; ranked conformer/pose list for `minima:global` and `minima:dock`
* - `conformers`, `energies`, `boltzmann_weights`
  - Ranked conformer ensemble, energies (eV), and Boltzmann weights for `minima:global` (with rejection/pruning counts `n_generated`, `n_rejected_topology`, `n_rejected_stereo`, `n_pruned_duplicates`)
* - `poses`, `interaction_energies`, `docked_endpoints`
  - Ranked rigid-docked poses, interaction energies (when enabled), and aligned reaction endpoint pairs for `minima:dock`
* - `optimization_trajectory`
  - Optimizer steps, or NEB/CI-NEB iteration frames, when `record_history=True`
* - `search_path`
  - TS search band or string when `record_history=True`. Growing string also keeps the string on `trajectory`
* - `forward_path`, `backward_path`
  - IRC branches
* - `converged`, `steps_taken`
  - After optimization. Path NEB/CI-NEB: the band reached `fmax` (images are still returned). `ts` CI-NEB and growing string: the local refinement
* - `frequency_analysis`
  - When `calculate_frequencies=True` (`--freq`), `cleanup_frequencies=True` (`--cleanup-frequencies`), or when `--require-ts` needs frequencies
* - `frequency_cleanup`
  - Cleanup summary when `cleanup_frequencies=True` (`--cleanup-frequencies`)
* - `free_energy_correction`, `is_minimum` / `is_ts`
  - Attached alongside `frequency_analysis` when frequencies are computed
* - `ts_validation`
  - When `validate_ts=True` (soft check; does not raise; enabled by default for `path:irc`). CLI `--require-ts` / `run(require_ts=True)` raises `TSValidationError` if local TS convergence or the single-imaginary-mode check fails
* - `performance`
  - Profiling timing and resource summary when `Explorer(..., profile=True)`
```

### Frequencies and Thermochemistry

`--freq` and `calculate_frequencies=True` attach `frequency_analysis`. For full-system Hessians, translational and rotational modes are projected out in mass-weighted Eckart coordinates before diagonalization; for partial-Hessian subspace analyses (`indices=[...]`), rigid-body projection is skipped (`nfree=0`) so all `3 * len(indices)` localized modes are preserved. Frequencies are in cm⁻¹, with imaginary modes negative; `FrequencyAnalysis.is_minimum()` partitions negative modes into significant imaginary (`< -threshold`), moderate negative (`[-threshold, small_negative_cutoff]`), and small negative (`(small_negative_cutoff, 0)`). `zero_point_energy` is the harmonic value in eV. Imaginary and zero modes are omitted from the vibrational sums (with a warning and `n_imaginary_frequencies` count recorded in the thermodynamic dictionary). Pass `linear=True`/`False` to `Explorer.calculate_frequencies()` when you need to override automatic linear-rotor detection.

`FrequencyAnalysis.calculate_hessian(method=...)` returns a Cartesian Hessian, or `None` when `method="direct_frequencies"` (frequencies only). Use `require_hessian` when a matrix is required, and pass `validate_conditioning=False` (or `validate_hessian(..., check_conditioning=False)`) to skip $O((3N)^3)$ conditioning eigendecompositions during repeated optimizer refreshes. Standalone `validate_hessian()`, `FrequencyAnalysis`, and `UMAPotential` share `HESSIAN_ASYMMETRY_WARN_THRESHOLD` (`1e-5` eV/Å²). `Explorer.calculate_frequencies(save_hessian=True)` logs an info message and omits `"hessian"` from the result if no Hessian was produced.

```python
from famex.analysis import ThermodynamicProperties

thermo = ThermodynamicProperties(
    freq["frequencies"],
    optimized,
    temperature=298.15,
    pressure=101325.0,
    method="rrho",
    solvent="none",
)
props = thermo.calculate_complete_thermodynamics(energy=energy)
```

`pressure` is in pascal (default 1 atm). `method` is `rrho`, `grimme`, or `truhlar`. `freq_scale_factor` (default 1) is applied before the zero-point energy, vibrational entropy, and heat capacity. `gibbs_free_energy` is the enthalpy minus temperature times entropy, in eV. `free_energy_correction` is that value minus the electronic energy.

With `--freq`, the CLI prints a thermochemistry summary: ZPE, thermal corrections to U/H/G (so you can choose which correction to apply), and a G−E component breakdown (`ZPE` + `U_trans` + `H_rot` + `H_vib` + `PV` − `T·S` in gas phase, or `ZPE` + `H_trans` + `H_rot` + `H_vib` − `T·S` without `PV` in solution phase; for Grimme qRRHO, harmonic ZPE is folded into `H_vib`). The header labels the vibrational treatment as `RRHO`, `Grimme qRRHO (cutoff=…)`, or `Truhlar qRRHO (cutoff=…)`. For Grimme, the log notes that harmonic ZPE is folded into vibrational enthalpy; for Truhlar, that entropy uses the raised-cutoff treatment.

```{list-table}
:class: fit-table
:header-rows: 1

* - `method`
  - Vibrational treatment
* - `rrho`
  - Harmonic oscillator. `zpe` is the scaled zero-point energy; `enthalpy_vib` is the thermal part
* - `truhlar`
  - Same energy as `rrho`. Modes at or below `freq_cutoff` (default 100 cm⁻¹) use that cutoff for entropy, after scaling
* - `grimme`
  - Low modes are damped toward a free rotor (cutoff 100 cm⁻¹) for entropy, energy, and vibrational heat capacity (`Cv = dU_vib/dT`). `zpe` here is 0; that energy is already in `enthalpy_vib`. The frequency report keeps the harmonic zero-point energy
```

Gas phase uses the ideal-gas concentration at `pressure`. Solution defaults to 1.0 mol/L (`pv_term=0`). A set `concentration` overrides both. Solvents: `none`, `H2O`, `toluene`, `DMF`, `AcOH`, `chloroform`. Shakhnovich–Whitesides free-volume translational entropy scaling is opt-in via `use_free_volume=True` (default `False`, matching GoodVibes `--freespace`). The rotational symmetry number $\sigma$ is detected from the geometry with `libmolsymm` using `DEFAULT_THERMO_SYMMETRY_TOLERANCE` (`0.05` Å, exported from `famex.analysis.physics_constants`) unless `symmetry_number` or `point_group` is set explicitly. This looser thermochemistry default absorbs typical `1e-3`–`5e-3` Å optimization noise so high-symmetry molecules do not silently collapse to $C_1$; if you need to distinguish genuinely asymmetric conformers whose structural asymmetry is smaller than `0.05` Å, tighten `symmetry_tolerance` / `--symmetry-tolerance` (e.g. `0.01` Å) or pass `symmetry_number` / `point_group` directly. A linear molecule uses one rotational temperature (and quasi-linear geometries smoothly transition via an exact 1D axial quantum rotor sum). See `examples/thermochemistry.py`.

### Point-group force and Hessian symmetrization

By default, FAMEX uses [libmolsymm](https://github.com/rlaplaza-lab/libmolsymm/) (3.3+) to detect the molecular point group and project forces and Hessians onto that group. Coordinates are left unchanged in auto mode.

- Disable with `--no-symmetry` / `Explorer(..., symmetry=False)`.
- Enforce a group with `--point-group C2v` / `point_group="C2v"`: the input must fit within `--symmetry-tolerance` (default `DEFAULT_SYMMETRY_TOLERANCE = 1e-3` Å for PES symmetrization; thermochemistry separately defaults to `DEFAULT_THERMO_SYMMETRY_TOLERANCE = 0.05` Å unless `--symmetry-tolerance` is explicitly passed); FAMEX then projects the geometry onto that group, or raises a clear error if it does not fit.
- When point-group symmetry is active, finite-difference Hessians automatically use `libmolsymm` `DisplacementSet` to reduce the number of displaced force evaluations.
- Multi-endpoint path strategies (NEB, CI-NEB, GSM, DHS, interpolate) only keep projection active when the endpoints share the same point group and principal axis; otherwise path forces/Hessians are left alone (single-structure `IRC` keeps symmetry active).

### Batched multi-structure evaluation (AIMNet2 & TorchSim)

`AIMNet2Potential` provides native size-grouped dense `(B, N, 3)` multi-structure batching (`calculate_batch()`) with automatic CUDA OOM chunk halving, requiring no extra dependencies beyond `famex[aimnet]`. When optional [`torch-sim-atomistic`](https://github.com/TorchSim/torch-sim) (`pip install torch-sim-atomistic`) is installed, UMA (without `--dftd3-functional`), MACE (single-model checkpoints), Orb, and PET (with `metatomic-torchsim`) also use packed multi-structure evaluation and batched independent LBFGS (for unconstrained, non-symmetry-projected runs). All batch-capable backends accelerate NEB, CI-NEB, GSM, DHS, IRC, minima interpolation, `PathManager.path_energies`, `--embedder mlip`, `minima:global`, and `minima:dock` / `--dock-mode mlip`, with GPU memory gating and automatic serial fallback on OOM.

### Default Models

When `--model-name` / `model_name` is omitted, each backend keyword loads this checkpoint (or method / DFT level):

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Backend keyword
  - Default `--model-name`
  - Checkpoint / method loaded
* - `uma`
  - `uma-s-1p2`
  - fairchem UMA-S 1.2 (task head default `omol`)
* - `aimnet2`
  - `aimnet2`
  - `aimnet2` via `aimnet[ase]` (aliases: `aimnet2_wb97m`; also `aimnet2_b973c`, `aimnet2-2025`, `aimnet2-nse`, `aimnet2-rxn`)
* - `mace`
  - `mace-omol-0`
  - MACE omol pretrained (molecules / TMs)
* - `pet`
  - `pet-mad-s`
  - PET-MAD small
* - `orb`
  - `orb-v3-conservative-omol`
  - Orb-v3 conservative molecular
* - `so3lr`
  - `so3lr-small`
  - Built-in pretrained SO3LR model (`--model-path` not supported)
* - `tblite`
  - `GFN2-xTB`
  - xTB method (also e.g. `GFN1-xTB`)
* - `pyscf`
  - `b3lyp-d3bj/def2-svp`
  - DFT as `xc/basis`
* - `mock`
  - `mock-model`
  - Built-in harmonic mock (testing)
```

OrbMol-v2 is selected with `--model-name orbmol-v2`. That checkpoint ships in `orb-models>=0.7.0`, which requires Python 3.12+.

#### AIMNet2 Checkpoints

AIMNet2 uses the official `aimnet[ase]` package: `pip install famex[aimnet]`. Local checkpoints can also be passed via `--model-path`.

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - `--model-name`
  - Level / scope
  - Use when
* - `aimnet2` (default)
  - ωB97M-D3 closed-shell (`aimnet2_wb97m` alias)
  - General closed-shell organic/main-group molecules
* - `aimnet2-2025`
  - B97-3c; supersedes `aimnet2_b973c`
  - Non-covalent / B97-3c screening (not a barrier-height upgrade over ωB97M)
* - `aimnet2-nse`
  - ωB97M-D3 open-shell (NSE)
  - Radicals / `mult > 1`; also usable for closed-shell with `mult=1`
* - `aimnet2-rxn`
  - ωB97M-D3 reactive HCNO
  - Closed-shell, net-neutral H/C/N/O TS / path / IRC work only
```

Charge and multiplicity come from FAMEX / `Explorer` (`--default-charge` / `--default-spin`, or resolved atom metadata). FAMEX writes those values onto `atoms.info` and updates the `aimnet[ase]` calculator before each evaluation. Use `aimnet2-nse` for open-shell work (`mult > 1`); closed-shell families ignore spin channels. `aimnet2-rxn` is limited to net-neutral H/C/N/O — FAMEX rejects other charges or elements up front.

In Python, UMA and related backends read `atoms.info["charge"]` and `atoms.info["spin"]` when set, overriding `default_charge` / `default_spin`; on the CLI, explicitly passing `--default-charge` / `--default-spin` overrides structure or SMILES metadata. For non-`omol` UMA tasks, prefer `--default-spin 0`.

#### UMA Task Heads and Fine-Tunes

UMA routes through a Mixture-of-Linear-Experts head selected by `--task-name` / `task_name` (default `omol`). Requires `fairchem-core>=2.27.0`.

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Task
  - Typical use
  - Notes
* - `omol`
  - Molecules, organics, homogeneous catalysis
  - Needs charge/spin; FAMEX default
* - `omat`
  - Inorganic clusters / finite non-periodic motifs
  - Prefer spin `0`; no dispersion in base labels; non-periodic (`pbc=False`) only
* - `omc`
  - Organic molecular clusters / complexes
  - Prefer spin `0`; non-periodic (`pbc=False`) only
* - `oc20`
  - Finite cluster catalysis models
  - Prefer spin `0`; non-periodic (`pbc=False`) only
* - `oc25`
  - Finite (electro)catalysis clusters (UMA-1.2+)
  - Prefer spin `0`; non-periodic (`pbc=False`) only
* - `oc22`
  - Finite oxide catalysis clusters (UMA-1.2+)
  - Prefer spin `0`; validated by the checkpoint; non-periodic (`pbc=False`) only
* - `odac`
  - Finite MOF / host-guest cluster models
  - Prefer spin `0`; non-periodic (`pbc=False`) only
```

Optional newer checkpoints (defaults stay `uma-s-1p2` + `omol`):

```bash
# Patch release of UMA-S 1.2 (multi-task)
famex minima --strategy local mol.xyz --model-name uma-s-1p2p1 --task-name omol

# Fine-tune: ωB97M-D4rev molecules (dispersion included — do not add D3)
famex minima --strategy local mol.xyz \
  --model-name uma-s-1p2p1-ft-d4rev --task-name omol

# Fine-tune: r²SCAN finite inorganic/molecular clusters + recommended D3(BJ)
famex minima --strategy local cluster.xyz \
  --model-name uma-s-1p2p1-ft-r2scan --task-name omat \
  --dftd3-functional r2scan --default-spin 0
```

Python equivalents: `Explorer(..., task_name="omat", dftd3_functional="r2scan", default_spin=0)` or `create_calculator("uma", task_name=..., dftd3_functional=...)`.

## Backend Guide

Machine-learning potentials are the main backends. `tblite` and `pyscf` are optional and CPU-only. Checkpoints: [Default models](#default-models).

Install commands below track `famex.backends.constants.format_install_command`
/ `INSTALL_COMMANDS` (source of truth for runtime error messages).

```{list-table}
:class: fit-table
:header-rows: 1

* - Backend
  - Installation
  - Default checkpoint
  - Use when
  - Notes
* - `aimnet2`
  - `pip install famex[aimnet]`
  - `aimnet2`
  - Molecules (closed-shell, open-shell NSE, reactive HCNO)
  - No `e3nn` conflict; analytical Hessian; see [AIMNet2 checkpoints](#aimnet2-checkpoints)
* - `uma`
  - `pip install "fairchem-core>=2.27.0"` or `pip install famex[uma]`
  - `uma-s-1p2`
  - Molecules and finite clusters (CLI default; task `omol`; non-periodic only)
  - Conflicts with MACE; analytical Hessian; see [UMA task heads](#uma-task-heads-and-fine-tunes)
* - `mace`
  - `pip install mace-torch` or `pip install famex[mace]`
  - `mace-omol-0`
  - Molecules
  - Conflicts with UMA; analytical Hessian
* - `orb`
  - `pip install "orb-models>=0.7.0"` or `pip install famex[orb]`
  - `orb-v3-conservative-omol`
  - Molecules (`orbmol-v2`) and finite clusters (non-periodic only)
  - Python 3.12+; analytical Hessian for conservative models; finite-difference otherwise
* - `so3lr`
  - `git clone https://github.com/general-molecular-simulations/so3lr.git && cd so3lr && pip install .`
  - `so3lr-small`
  - Organic and biomolecular systems
  - Analytical Hessian via JAX. Built-in pretrained model (`--model-path` not supported)
* - `pet`
  - `pip install upet` or `pip install famex[pet]`
  - `pet-mad-s`
  - PET-MAD potential
  - Analytical Hessian
* - `tblite`
  - `pip install tblite` or `pip install famex[tblite]`
  - `GFN2-xTB`
  - Semi-empirical xTB
  - CPU only. `--model-name` selects the xTB method; finite-difference Hessian
* - `pyscf`
  - `pip install famex[pyscf]`
  - `b3lyp-d3bj/def2-svp`
  - Small-system DFT
  - CPU only. `--model-name` as `xc/basis`; analytical Hessian
* - `mock`
  - Built-in
  - `mock-model`
  - Testing
  - Development only
```

### Dependency Conflicts

UMA and MACE conflict due to incompatible `e3nn` versions. Use separate environments:

```bash
# UMA environment
conda create -n famex-uma python=3.12
conda activate famex-uma && pip install famex[uma]

# MACE environment
conda create -n famex-mace python=3.12
conda activate famex-mace && pip install famex[mace]
```

### Interpolation Methods

```{list-table}
:class: fit-table
:header-rows: 1

* - Method
  - Description
  - Use when
* - `geodesic`
  - Distance-preserving with bond refinement
  - Default path guesses
* - `idpp`
  - Image-Dependent Pair Potential
  - Large geometry changes
* - `linear`
  - Straight-line interpolation in Cartesian coordinates
  - Quick initial guesses
```

## Examples

Workflow scripts and benchmarks: [`examples/README.md`](https://github.com/rlaplaza-lab/famex/tree/main/examples).

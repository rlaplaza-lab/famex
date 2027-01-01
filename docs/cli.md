# CLI Reference

FAMEX provides three subcommands: `famex minima`, `famex ts`, and `famex path`. Run `famex <command> --help` for live option summaries.

## Global Options

Shared across `minima`, `ts`, and `path`. Frequency and mode-animation flags apply to `minima` and `ts` only.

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
  - Model checkpoint or method (see [Backend Guide](backends.md))
* - `--model-path`
  - `None`
  - Local checkpoint path (`aimnet2` and `pet` only; rejects path traversal and symlinks)
* - `--device`
  - auto
  - `cpu`, `cuda`, or `cuda:<index>`. Auto-detects GPU when omitted; `tblite`/`pyscf` are CPU-only and reject CUDA
* - `--task-name`
  - `omol` (UMA)
  - UMA task head: `omol`, `omat`, `omc`, `oc20`, `oc25`, `odac`, `oc22` (ignored for other backends)
* - `--dftd3-functional`
  - `None`
  - Optional FairChem DFT-D3(BJ) wrap for UMA: `r2scan` or `pbe` (analytical Hessians include the FD D3 Hessian)
* - `--default-charge`
  - `0`
  - Fallback molecular charge; when passed explicitly on the CLI, overrides structure/SMILES metadata
* - `--default-spin`
  - `1`
  - Fallback spin multiplicity (`>= 0`; auto `0` for non-`omol` UMA tasks). Open-shell systems require explicit spin
* - `--embedder`
  - `pysmiles`
  - SMILES 3D method: `pysmiles`, `rdkit`, or `mlip` (see [Structure Inputs](getting-started.md#smiles-embedding))
* - `--seed`
  - `None`
  - Non-negative random seed for SMILES embedding, `minima:global`, and `minima:dock`
* - `--embed-kw`
  - `None`
  - `MLIPEmbedConfig` kwargs as `key=value`, repeatable (used by `--embedder mlip` and `minima:global`)
* - `--dock-mode`
  - `geometric`
  - Multi-fragment reaction endpoint docking: `geometric` (fast Kabsch/vdW) or `mlip` (SE(3) MLIP rigid docking)
* - `--remap-atoms/--no-remap-atoms`
  - `--no-remap-atoms`
  - Opt in to graph-based atom reordering across pre-indexed 3D single-complex endpoints
* - `--local-optimizer`
  - `default`
  - Canonical optimizer name (see [Optimizers](python-api.md#optimizers)); ignored by `path:neb`/`cineb`/`interpolate` and `minima:global` (or `minima:dock` without `--relax-docked`)
* - `--optimizer-kw`
  - `None`
  - Local optimizer kwargs as `key=value`, repeatable
* - `--constraints`
  - `None`
  - Semicolon-separated constraint spec string (see [Constraints](#constraints))
* - `--output`
  - auto
  - Output primary XYZ path (replaces only the default primary file)
* - `--history`
  - `False`
  - Also write optimizer step history, search paths, or IRC branches
* - `--fmax`
  - `0.05`
  - Force convergence threshold in eV/Å
* - `--steps`
  - strategy default
  - Maximum optimization steps (omit to use each strategy's default)
* - `--no-symmetry`
  - symmetry on
  - Disable `libmolsymm` point-group detection and force/Hessian symmetrization
* - `--point-group`
  - `None`
  - Enforce a point group (e.g. `C2v`), projecting coordinates within `--symmetry-tolerance`
* - `--symmetry-tolerance`
  - `1e-3` / `0.05`
  - `libmolsymm` tolerance in Å (`1e-3` PES default, `0.05` thermochemistry default; explicit value overrides both)
* - `--force-finite-diff-hessian`
  - `False`
  - Force finite-difference Hessians for TS optimizers, IRC, and frequencies (ignored by `path:interpolate`/`neb`/`cineb`)
* - `--freq`, `--frequencies`
  - `False`
  - `minima` and `ts` only. Run frequency analysis and thermochemistry after optimization
* - `--temperature`
  - `298.15`
  - `minima` and `ts` only. Thermochemistry temperature in Kelvin (`> 0`)
* - `--cleanup-frequencies`
  - `False`
  - `minima` and `ts` only (ignored by `minima:global` and `minima:dock` without `--relax-docked`). Iteratively refine until 0 (minima) or 1 (TS) imaginary modes remain
* - `--write-modes`
  - `False`
  - `minima` and `ts` only. Write multi-frame XYZ mode animations (implies `--freq`)
* - `--modes`
  - `all`
  - `all` or `imaginary` (`< -50` cm⁻¹); overridden by `--mode-index`
* - `--mode-index`
  - `None`
  - Specific 0-based mode index to animate (repeatable; overrides `--modes`)
* - `--mode-frames`
  - `20`
  - Frames per mode animation (minimum `3`)
* - `--mode-amplitude`
  - `0.3`
  - Maximum atomic displacement in Å (`> 0`)
* - `--dry-run`
  - `False`
  - Validate inputs, constraints, and strategy selection without running
* - `--allow-unconverged`
  - `False`
  - Exit `0` even when optimization does not converge within `--steps` (default exits `1` after saving outputs)
* - `-v`, `--verbose`
  - `0` (quiet)
  - `0` quiet, `-v` normal, `-vv` debug (disables ML warning filters and re-raises internal tracebacks)
```

## Constraints

Pass semicolon-separated specs to `--constraints`, e.g. `"fix 0,1; harmonic_bond 2,3 k=5.0; fixinternals_bond 4,5 value=1.25"`:

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Spec
  - Units / parameters
  - Compatible optimizers
* - `fix 0,1,2`
  - 0-based atom indices
  - All optimizers
* - `harmonic_position 0,1 k=5.0`
  - `k` in eV/Å²
  - All optimizers
* - `harmonic_bond i,j k=5.0 [r0=1.2]`
  - `r0` in Å, `k` in eV/Å²
  - All optimizers
* - `harmonic_angle i,j,k k=5.0 [theta0=120]`
  - `theta0` in degrees (supports 180°)
  - All optimizers
* - `fixinternals_bond i,j [value=1.25]`
  - `value` in Å (defaults to current)
  - `lbfgs`, `bfgs`, `fire`, `sella`, `sella-analytical`
* - `fixinternals_angle i,j,k [value=109.5]`
  - `0 < value < 180` degrees
  - `lbfgs`, `bfgs`, `fire`, `sella`, `sella-analytical`
* - `fixinternals_dihedral i,j,k,l [value=60]`
  - `-360 <= value <= 360` degrees
  - `lbfgs`, `bfgs`, `fire`, `sella`, `sella-analytical`
```

Multiple `fixinternals_*` specs are merged into a single coupled ASE `FixInternals`. For TS searches with `fixinternals_*`, pass `--local-optimizer sella` or `sella-analytical` (Hessian trust-region/RFO optimizers reject `FixInternals`; use `harmonic_*` restraints with `rfo` / `trust-*`).

## `famex minima`

Command-specific options (in addition to [Global Options](#global-options)):

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `INPUT...`
  - required
  - Structure file(s), SMILES, `pubchem:NAME`, `cid:`, or reaction SMILES `R>>P`
* - `--strategy`
  - `local`
  - `local`, `interpolate`, `global`, `dock`
* - `--product`
  - none
  - Product structure(s)/SMILES (repeatable; required for `interpolate`, optional for `dock`)
* - `--steps`
  - strategy default
  - `1000` (`local`, `interpolate`), `150` (`global`), `80` (`dock`)
* - `--npoints`
  - `11`
  - Interpolation images (`>= 2`; `interpolate` only)
* - `--interp`
  - `geodesic`
  - `linear`, `idpp`, `geodesic` (`interpolate` only)
* - `--n-conf`
  - `10`
  - Maximum conformers returned (`global` only)
* - `--energy-window`
  - `0.25`
  - Conformer window above global minimum in eV (`global` only)
* - `--rmsd-tol`
  - `0.25` / `0.35`
  - Heavy-atom RMSD deduplication threshold in Å (`0.25` for `global`, `0.35` for `dock`)
* - `--search-mode`
  - `funnel`
  - `funnel` or `basin_hopping` (`global` only)
* - `--seed-method`
  - `mlip`
  - Initial SMILES seeder for `global`: `pysmiles`, `rdkit`, `mlip`
* - `--n-poses`
  - auto
  - Initial rigid poses to screen (`dock` only)
* - `--n-refine`
  - `8`
  - Top rigid poses refined in SE(3) (`dock` only)
* - `--reactive-pair`
  - `None`
  - Cross-fragment reactive atom pair `'i,j'` (repeatable; `dock` only)
* - `--polish/--no-polish`
  - `--polish`
  - Short unbiased rigid polish after biased SE(3) docking (`dock` only)
* - `--relax-docked`
  - `False`
  - Follow rigid docking with unconstrained local minima relaxation (`dock` only)
```

**Outputs:** `{stem}.minima.xyz` (`local`) or `{stem}.minima.{strategy}.xyz` (`interpolate`, `global`, `dock`). `--history` writes `{stem}.minima[_strategy]_trajectory.xyz`. Frequency runs write a companion `{output_stem}.json`, and `--write-modes` writes animations under `{output_stem}_modes/`.

## `famex ts`

Command-specific options (in addition to [Global Options](#global-options)):

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `INPUT...`
  - required
  - Structure file(s), SMILES, `pubchem:NAME`, `cid:`, or reaction SMILES `R>>P`
* - `--strategy`
  - `local`
  - `local`, `interpolate`, `cineb`, `growing_string`, `dhs`
* - `--product`
  - none
  - Product structure(s)/SMILES (repeatable; required for non-`local` strategies unless `INPUT` has `>>`)
* - `--steps`
  - strategy default
  - `1000` (`local`, `interpolate`, `cineb`), `200` (`growing_string`, `dhs`)
* - `--npoints`
  - strategy default
  - `11` (`interpolate`, `cineb`), `15` (`growing_string`); minimum `3`
* - `--interp`
  - `idpp`
  - `linear`, `idpp`, `geodesic` (`interpolate`, `cineb`)
* - `--spring-constant`
  - `5.0`
  - Upper spring constant for energy-weighted CI-NEB (`cineb`)
* - `--path-fmax`
  - `None`
  - CI-NEB band threshold in eV/Å prior to local TS refinement (`cineb`)
* - `--distance-threshold`
  - strategy default
  - `0.05` Å (`growing_string` frontier meeting) or `0.5` Å (`dhs` `dist_tol`)
* - `--step-size`
  - strategy default
  - `0.1` Å (`growing_string`) or `0.2` Å (`dhs` `large_step`)
* - `--dhs-small-step`
  - `0.05`
  - DHS small step size when images are close (`dhs`)
* - `--dhs-switch-thresh`
  - `1.5`
  - DHS distance below which `small_step` is used (`dhs`)
* - `--ts-kw`
  - `None`
  - TS optimizer kwargs as `key=value`, repeatable
* - `--require-ts/--allow-ts`
  - `--allow-ts`
  - Fail unless local TS refinement converged and frequencies confirm exactly one imaginary mode
```

**Outputs:** `{stem}.ts.xyz` (`local`) or `{stem}.ts.{strategy}.xyz` (single optimized TS). `--history` writes `{stem}.ts[.{strategy}]_trajectory.xyz` plus `{stem}.ts.{strategy}_path.xyz` for two-ended search paths. Companion `.json` and `_modes/` match `minima`.

## `famex path`

Command-specific options (in addition to [Global Options](#global-options)):

```{list-table}
:class: options-table
:header-rows: 1

* - Option
  - Default
  - Description
* - `INPUT...`
  - required
  - Endpoints, multi-frame XYZ, `::`-joined fragments, or reactant fragments when `--product` is set
* - `--strategy`
  - `neb`
  - `interpolate`, `neb`, `cineb`, `irc`
* - `--product`
  - none
  - Product fragment(s) (repeatable; ignored by `irc`)
* - `--steps`
  - strategy default
  - `1000` (`neb`, `cineb`), `100` (`irc`); `interpolate` does not optimize
* - `--npoints`
  - `11`
  - Path images (`>= 2` for `interpolate`, `>= 3` for `neb`/`cineb`)
* - `--interp`
  - `geodesic`
  - Initial interpolation: `linear`, `idpp`, `geodesic`
* - `--spring-constant`
  - `5.0`
  - Spring constant for NEB/CI-NEB (`spring_constant_lower` also available in Python)
* - `--step-size`
  - `0.1`
  - IRC step size in amu^(1/2)·Å (`irc` only)
* - `--direction`
  - `both`
  - `forward`, `backward`, or `both` (`irc` only)
```

**Outputs:** `{stem}.path.{strategy}.xyz` (full end-to-end trajectory; for `irc --direction both`, reversed backward branch → TS → forward branch). `--history` writes `{stem}.path.{neb|cineb}_trajectory.xyz` or `{stem}.path.irc_{forward|reverse}.xyz`.

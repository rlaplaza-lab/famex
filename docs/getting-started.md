# Getting Started

## Installation

Python 3.11–3.14 is supported (`famex[orb]` requires Python 3.12+).

```bash
pip install famex
# Or from source:
git clone https://github.com/rlaplaza-lab/famex.git && cd famex && pip install -e .

# Install an ML backend (UMA is the CLI / Explorer default):
pip install famex[uma]       # fairchem-core>=2.27.0
# Or AIMNet2 (no e3nn conflict):
pip install famex[aimnet]    # aimnet[ase]
```

See the [Backend Guide](backends.md) for all supported backends, checkpoints, and environment conflicts (UMA and MACE require separate environments due to `e3nn`).

## Core Concepts

Every run pairs a **target** (what you want) with a **strategy** (how to find it):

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
  - Minima optimized from an interpolated path
* - `minima`
  - `global`
  - Global conformer search with batched MLIP relaxation, symmetry-aware RMSD deduplication, and Boltzmann ranking
* - `ts`
  - `local`
  - Local transition-state (TS) optimization
* - `ts`
  - `interpolate`
  - TS guess from IDPP interpolation + local refinement
* - `ts`
  - `cineb`
  - Energy-weighted CI-NEB band (looser band `fmax`), then local TS refinement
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
  - Climbing-Image NEB (CI-NEB) path optimization
* - `path`
  - `irc`
  - Intrinsic Reaction Coordinate (IRC) from a transition state
* - `path`
  - `interpolate`
  - Generate an interpolated path without optimization
```

## Structure Inputs

`famex minima`, `famex ts`, and `famex path` accept any non-periodic molecular format supported by ASE (XYZ, extxyz, PDB, Gaussian `.gjf`/`.com`, etc.; periodic `pbc=True` cells are rejected), a SMILES string, `pubchem:NAME`, `cid:2244`, or a bare numeric CID. A bare non-numeric token that is not an existing file is parsed as SMILES.

### SMILES Embedding

When coordinates are built from SMILES (or a PubChem entry without a 3D conformer), `--embedder` selects the embedder:

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Embedder
  - Install
  - Behavior
* - `mlip` (default)
  - any MLIP backend
  - DG-free MLIP homotopy directly on the active backend PES; preserves `@`/`@@` and `/`/`\` stereo and lets the MLIP settle coordination geometry (e.g. square-planar vs tetrahedral metals). Deferred on `--dry-run`
* - `rdkit`
  - `pip install famex[rdkit]`
  - RDKit ETKDGv3 distance geometry (`energy=None`); fast CPU starting guess for organic/polycyclic minimization and conformer seeding
```

**Embedder notes:**
- `rdkit` uses RDKit valence typing and may reject organometallic SMILES that `mlip` accepts (e.g. `[Ni](C#[O])4`).
- PubChem conformers are computed 3D models, not crystal structures.

### Multi-Fragment & Reaction Endpoints

Multi-fragment and two-ended 3D reaction inputs can be supplied as:

- Dot-separated SMILES on one side (e.g. `C=C.C=C`)
- Reactant and product 3D files paired via repeatable `--product`
- On `path` without `--product`, `::`-joined files for one endpoint (`r1.xyz::r2.xyz`)

FAMEX reconciles charge/spin across endpoints and preserves input atom ordering for 3D structure files with matching elements by default; pass `--remap-atoms` (`remap=True`) to opt in to graph-based atom-index remapping (using OpenSMILES `[C:1]` maps when present, otherwise maximizing conserved bonds and hydrogen counts).

### Charge and Spin Semantics

FAMEX never infers spin multiplicity (nor molecular charge from ASE `initial_charges`):

- Systems default to neutral singlets (`charge=0`, `spin=1`; non-`omol` UMA tasks default to `spin=0`).
- Multi-fragment formal charges (`sum(q_i)`) are summed automatically unless `--default-charge` (or explicit `charge` override) is provided.
- Open-shell molecules or combined open-shell fragments require an explicit `--default-spin` / `spin` (or structure metadata); electron-count/spin parity mismatches raise `ValueError`.

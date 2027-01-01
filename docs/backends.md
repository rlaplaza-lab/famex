# Backend Guide

Machine-learning potentials are the primary backends (`uma` is the CLI and `Explorer` default). `tblite` and `pyscf` are optional CPU-only quantum-chemistry backends.

## Supported Backends

Install commands track `famex.backends.constants.INSTALL_COMMANDS`. When `--model-name` / `model_name` is omitted, each backend loads the default checkpoint shown below:

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Backend
  - Default model
  - Installation
  - Hessian
  - Notes
* - `uma`
  - `uma-s-1p2`
  - `pip install famex[uma]` (`fairchem-core>=2.27.0`)
  - Analytical (+ FD D3 if `--dftd3-functional`)
  - Default backend (task `omol`); conflicts with MACE on `e3nn`
* - `aimnet2`
  - `aimnet2`
  - `pip install famex[aimnet]` (`aimnet[ase]`)
  - Analytical
  - Native multi-structure batching; no `e3nn` conflict; supports `--model-path`
* - `mace`
  - `mace-omol-0`
  - `pip install famex[mace]` (`mace-torch`)
  - Analytical
  - Molecules & transition metals; conflicts with UMA on `e3nn`
* - `orb`
  - `orb-v3-conservative-omol`
  - `pip install famex[orb]` (`orb-models>=0.7.0`)
  - Analytical (conservative) / FD (direct)
  - Requires Python 3.12+; also supports `orbmol-v2`
* - `pet`
  - `pet-mad-s`
  - `pip install famex[pet]` (`upet`)
  - Analytical
  - PET-MAD potential; supports `--model-path`
* - `so3lr`
  - `so3lr-small`
  - `git clone https://github.com/general-molecular-simulations/so3lr.git && cd so3lr && pip install .`
  - Analytical (JAX)
  - Not on PyPI; built-in pretrained model (`--model-path` unsupported)
* - `tblite`
  - `GFN2-xTB`
  - `pip install famex[tblite]` (`tblite`)
  - Finite differences
  - CPU-only (rejects CUDA); `--model-name` selects xTB method (e.g. `GFN1-xTB`)
* - `pyscf`
  - `b3lyp-d3bj/def2-svp`
  - `pip install famex[pyscf]`
  - Analytical
  - CPU-only (rejects CUDA); `--model-name` is `xc/basis`
* - `mock`
  - `mock-model`
  - Built-in
  - Finite differences
  - Harmonic mock for tests/development
```

## AIMNet2 Checkpoints

Install with `pip install famex[aimnet]`. Local checkpoints are also supported via `--model-path`.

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
  - B97-3c (supersedes `aimnet2_b973c`)
  - Non-covalent / B97-3c screening
* - `aimnet2-nse`
  - ωB97M-D3 open-shell (NSE)
  - Radicals (`mult > 1`) and closed-shell (`mult=1`)
* - `aimnet2-rxn`
  - ωB97M-D3 reactive HCNO
  - Closed-shell, net-neutral H/C/N/O TS/path/IRC only (other charges/elements rejected up front)
```

Use `aimnet2-nse` for open-shell systems (`mult > 1`); closed-shell models ignore spin channels.

## UMA Task Heads and Fine-Tunes

UMA routes through a Mixture-of-Linear-Experts head selected by `--task-name` / `task_name` (default `omol`; requires `fairchem-core>=2.27.0`). All tasks operate on non-periodic (`pbc=False`) finite structures in FAMEX:

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Task
  - Typical use
  - Spin / notes
* - `omol`
  - Molecules, organics, homogeneous catalysis
  - Uses charge & spin (FAMEX default)
* - `omat`
  - Inorganic clusters / finite motifs
  - Auto `spin=0` when unspecified; no base dispersion
* - `omc`
  - Organic molecular clusters / complexes
  - Auto `spin=0` when unspecified
* - `oc20`, `oc25`, `oc22`
  - Finite (electro)catalysis / oxide clusters (`oc25`/`oc22` on UMA-1.2+)
  - Auto `spin=0` when unspecified
* - `odac`
  - Finite MOF / host-guest cluster models
  - Auto `spin=0` when unspecified
```

Optional UMA-1.2.1 checkpoints:

```bash
# Patch release (multi-task)
famex minima --strategy local mol.xyz --model-name uma-s-1p2p1 --task-name omol

# ωB97M-D4rev molecular fine-tune (dispersion built in — do NOT add --dftd3-functional)
famex minima --strategy local mol.xyz --model-name uma-s-1p2p1-ft-d4rev --task-name omol

# r²SCAN fine-tune + recommended D3(BJ) wrap
famex minima --strategy local cluster.xyz \
  --model-name uma-s-1p2p1-ft-r2scan --task-name omat \
  --dftd3-functional r2scan --default-spin 0
```

Python equivalent: `Explorer(..., model_name="uma-s-1p2p1-ft-r2scan", task_name="omat", dftd3_functional="r2scan", default_spin=0)`.

## Dependency Conflicts

UMA (`fairchem-core`) and MACE (`mace-torch`) require incompatible `e3nn` versions. Install them in separate environments:

```bash
conda create -n famex-uma python=3.12 && conda activate famex-uma && pip install famex[uma]
conda create -n famex-mace python=3.12 && conda activate famex-mace && pip install famex[mace]
```

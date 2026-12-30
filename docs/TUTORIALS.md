# Tutorials

**Defaults:** CLI and `Explorer` use UMA (`uma-s-1p2`, task `omol`). Examples below often pass `--backend aimnet2` (`pip install famex[aimnet]`). Checkpoints and UMA tasks: [User Guide](USER_GUIDE.md#default-models). Target and strategy names: [Core Concepts](USER_GUIDE.md#core-concepts).

## Basic Optimization

### Local Optimization

**Command line:**

```bash
famex minima --strategy local molecule.xyz --fmax 0.05
# or with AIMNet2 (pip install famex[aimnet]):
famex minima --strategy local molecule.xyz --backend aimnet2 --fmax 0.05
```

**Python API:**

```python
import famex

explorer = famex.Explorer.from_file("molecule.xyz", target="minima", strategy="local")
result = explorer.run(fmax=0.05, steps=1000)
explorer.save_structure(result["optimized_atoms"], "optimized.xyz")
```

### From SMILES

`pysmiles` is installed with `famex` as the default distance-geometry embedder; `--embedder rdkit` uses optional RDKit ETKDGv3; `--embedder mlip` skips distance geometry entirely and embeds directly on the active MLIP potential energy surface via staged graph-restraint homotopy. Pass SMILES directly to `minima`, `ts`, or `path`.

```bash
pip install famex[rdkit]    # optional ETKDGv3
famex minima --strategy local "CCO" --backend aimnet2 --fmax 0.05
famex minima --strategy local "CCO" --embedder rdkit --backend aimnet2 --fmax 0.05
famex minima --strategy local "CCO" --embedder mlip --backend aimnet2 --fmax 0.05
```

```python
import famex

geom = famex.smiles_to_atoms("CCO")
rdkit_geom = famex.smiles_to_atoms("CCO", embedder="rdkit")
explorer = famex.Explorer.from_smiles(
    "CCO", backend="aimnet2", target="minima", strategy="local", embedder="mlip"
)
result = explorer.run(fmax=0.05, steps=1000)
```

Distance-geometry embedders (`pysmiles`, `rdkit`) only build a starting guess — always minimize afterward. `--embedder mlip` relaxes on the MLIP PES during embedding and can still be tightly polished with `minima:local`. Limitations and embedder details: [User Guide](USER_GUIDE.md#structure-inputs-file-smiles-pubchem).

### From PubChem

`pubchem:NAME`, `cid:`, and a bare numeric CID work as `minima`, `ts`, and `path` inputs. When PubChem has a computed 3D conformer, those coordinates are used; otherwise the deposited SMILES is embedded. A bare non-numeric name on those commands is SMILES.

```bash
famex minima --strategy local pubchem:aspirin --backend aimnet2 --fmax 0.05
famex minima --strategy local cid:2244 --backend aimnet2 --fmax 0.05
```

```python
import famex

geom = famex.Geometry.from_pubchem("aspirin")
explorer = famex.Explorer.from_pubchem(
    "aspirin", backend="aimnet2", target="minima", strategy="local"
)
```

### Optimizers

```{list-table}
:class: fit-table nowrap-col2
:header-rows: 1

* - Optimizer
  - Type
  - Use when
* - `default`
  - Auto-select
  - `lbfgs` for minima and IRC endpoint polishing, `rfo` for TS (ignored by `path` NEB/CI-NEB/interpolate)
* - `lbfgs`
  - First-order
  - Large systems, default for minima (minima/IRC-only; rejected for TS)
* - `bfgs`
  - First-order
  - General purpose for minima/IRC (rejected for TS)
* - `fire`
  - First-order
  - Fast initial relaxation (minima/IRC-only; rejected for TS)
* - `sella`
  - Second-order
  - Transition states (or minima), finite-difference Hessian
* - `sella-analytical`
  - Second-order
  - Transition states (or minima) when the backend has an analytical Hessian
* - `trust-krylov`
  - Second-order
  - When Hessians are cheap
* - `trust-ncg`
  - Second-order
  - Trust-region with nonlinear conjugate gradient
* - `trust-exact`
  - Second-order
  - Trust-region with exact Hessian
* - `newton-cg`
  - Second-order
  - Newton–CG method (minima/IRC-only; rejected for TS)
* - `rfo`
  - Second-order
  - Restricted-step partitioned RFO for TS (TS-only; rejected for minima/IRC). The trust radius sets the step length
```

### Convergence

```bash
# Quick testing
famex minima --strategy local molecule.xyz --fmax 0.1 --steps 100

# Standard (default)
famex minima --strategy local molecule.xyz --fmax 0.05 --steps 1000

# High precision
famex minima --strategy local molecule.xyz --fmax 0.01 --steps 2000
```

### Two-Ended Optimization

```bash
famex minima --strategy interpolate reactant.xyz --product product.xyz --npoints 11
```

### Global Conformer Search (`minima:global`)

Search low-energy conformers with batched MLIP relaxation, symmetry-aware heavy-atom RMSD deduplication, topology/stereo filtering, and Boltzmann weighting:

```bash
famex minima --strategy global "CCCC" --backend aimnet2 --n-conf 10 --search-mode funnel
famex minima --strategy global "OCCN" --backend aimnet2 --search-mode basin_hopping --energy-window 0.25
```

```python
import famex

explorer = famex.Explorer.from_smiles(
    "CCCC", backend="aimnet2", target="minima", strategy="global"
)
result = explorer.run(n_conf=10, energy_window=0.25, rmsd_tol=0.25)
lowest = result["optimized_atoms"]
ensemble = result["conformers"]
weights = result["boltzmann_weights"]
```

### Rigid Fragment Docking (`minima:dock`)

Optimize the relative translation and orientation (SE(3)) of two or more rigid covalent fragments directly on the MLIP PES — either for standalone non-covalent complexes or guided by a reaction product:

```bash
# Non-covalent complex (e.g. water dimer)
famex minima --strategy dock "O.O" --backend aimnet2 --n-refine 8

# Reaction-guided pre-reactive complex + optional full relaxation
famex minima --strategy dock "C=CC=C.C=C>>C1CCC=CC1" --backend aimnet2 --relax-docked
```

```python
import famex

explorer = famex.Explorer.from_reaction(
    "C=CC=C.C=C>>C1CCC=CC1",
    backend="aimnet2",
    target="minima",
    strategy="dock",
    embedder="mlip",
)
result = explorer.run(n_refine=8, relax_docked=True)
docked = result["optimized_atoms"]
```

## Transition State Search

### Local TS Optimization

```bash
famex ts --strategy local ts_guess.xyz --freq
```

```python
explorer = famex.Explorer.from_file("ts_guess.xyz", target="ts", strategy="local")
result = explorer.run(fmax=0.01, calculate_frequencies=True)
```

### TS from Interpolation

```bash
famex ts --strategy interpolate reactant.xyz --product product.xyz --npoints 15 --freq
```

```python
from ase.io import read

reactant = read("reactant.xyz")
product = read("product.xyz")
explorer = famex.Explorer([reactant, product], target="ts", strategy="interpolate")
result = explorer.run(npoints=15)
```

### Growing String (DE-GSM)

Omitting `--npoints` and `--steps` uses 15 images and 200 steps, the same defaults as `Explorer.run` for `growing_string` (`--distance-threshold` defaults to `0.05` Å for frontier meeting distance and `--step-size` defaults to `0.1` Å for perpendicular relaxation). `--max-images` overrides `--npoints` when you set it.

```bash
famex ts --strategy growing_string reactant.xyz --product product.xyz --npoints 20 --step-size 0.1
famex ts --strategy growing_string reactant.xyz --product product.xyz --require-ts --freq

# End-to-end bimolecular TS directly from reaction SMILES with MLIP embedding and SE(3) docking:
famex ts --strategy growing_string "C=CC=C.C=C>>C1CCC=CC1" --embedder mlip --dock-mode mlip --backend aimnet2 --require-ts --freq
```

See also `examples/growing_string.py`.

### Validation

A valid TS is vibrationally characterized as a first-order saddle: exactly one
significant imaginary frequency. Path-search details (e.g. whether growing-string
sides formally met) do not define validity:

```bash
famex ts --strategy local ts_guess.xyz --freq
famex ts --strategy local ts_guess.xyz --write-modes --modes imaginary
```

```python
freq_result = explorer.calculate_frequencies(result["optimized_atoms"])
if freq_result["is_ts"]:
    print("Valid transition state")
# or explicitly:
n_imag = freq_result["ts_analysis"]["n_imaginary_frequencies"]
explorer.save_vibrational_modes(
    freq_result, "ts_modes", atoms=result["optimized_atoms"], which="imaginary"
)
```

Gas-phase free energies: [Frequencies and thermochemistry](USER_GUIDE.md#frequencies-and-thermochemistry). See `examples/thermochemistry.py`.

## Reaction Paths

### Nudged Elastic Band (NEB) / Climbing-Image NEB (CI-NEB)

The NEB and CI-NEB spring constant defaults to `5.0`, and both default to 1000 steps, on the CLI and in Python. `result["converged"]` is whether the band reached `fmax`.

```bash
famex path --strategy neb reactant.xyz product.xyz --npoints 11
famex path --strategy cineb reactant.xyz product.xyz --spring-constant 5.0
```

```python
explorer = famex.Explorer([reactant, product], target="path", strategy="neb")
result = explorer.run(npoints=11, fmax=0.05)
path = result.get("trajectory", result["optimized_atoms"])
explorer.save_trajectory(path, "neb_path.xyz")
```

### Intrinsic Reaction Coordinate (IRC) from a Transition State

IRC defaults to 100 steps and a step size of 0.1 amu^(1/2) Å. It computes frequencies first (imaginary cutoff 50 cm^-1), warns if the start is not a first-order saddle, and still runs.

```bash
famex path --strategy irc ts.xyz --direction both
# --direction: forward | backward | both (default: both)
```

See `examples/irc.py`.

### Interpolation Only (No Optimization)

```bash
famex path --strategy interpolate reactant.xyz product.xyz --npoints 15 --interp idpp
# --interp: linear | geodesic | idpp (default: geodesic)
```

## Quick Reference

### Common Commands

```bash
# Minima
famex minima --strategy local molecule.xyz --fmax 0.05

# Transition state
famex ts --strategy interpolate reactant.xyz --product product.xyz --npoints 15 --freq

# NEB path
famex path --strategy neb reactant.xyz product.xyz --npoints 11

# IRC from TS
famex path --strategy irc ts.xyz --direction both
```

Python equivalents are in the sections above. More scripts: [`examples/README.md`](https://github.com/rlaplaza-lab/famex/tree/main/examples).

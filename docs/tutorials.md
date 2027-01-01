# Tutorials

Task-oriented recipes for CLI and Python. CLI and `Explorer` default to UMA (`uma-s-1p2`, task `omol`); examples below frequently pass `--backend aimnet2` (`pip install famex[aimnet]`). See [Getting Started](getting-started.md) for concepts/inputs and [CLI Reference](cli.md) for all flags.

## Minima & Conformers

### Local Optimization

```bash
famex minima --strategy local molecule.xyz --fmax 0.05
famex minima --strategy local molecule.xyz --backend aimnet2 --fmax 0.01 --steps 2000
```

```python
import famex

explorer = famex.Explorer.from_file("molecule.xyz", backend="aimnet2", target="minima", strategy="local")
result = explorer.run(fmax=0.05, steps=1000)
explorer.save_structure(result["optimized_atoms"], "optimized.xyz")
```

**Convergence guidelines:** `--fmax 0.1 --steps 100` for quick screening, `--fmax 0.05 --steps 1000` (default), `--fmax 0.01 --steps 2000` for tight minima or before frequency analysis. See [Optimizers](python-api.md#optimizers) for optimizer selection.

### From SMILES or PubChem

```bash
famex minima --strategy local "CCO" --backend aimnet2
famex minima --strategy local "CCO" --embedder rdkit --backend aimnet2
famex minima --strategy local "CCO" --embedder mlip --backend aimnet2
famex minima --strategy local pubchem:aspirin --backend aimnet2
famex minima --strategy local cid:2244 --backend aimnet2
```

```python
import famex

explorer = famex.Explorer.from_smiles("CCO", backend="aimnet2", embedder="mlip")
result = explorer.run(fmax=0.05, steps=1000)

pubchem_exp = famex.Explorer.from_pubchem("aspirin", backend="aimnet2")
```

### Two-Ended Minima Search (`minima:interpolate`)

```bash
famex minima --strategy interpolate reactant.xyz --product product.xyz --npoints 11
```

### Global Conformer Search (`minima:global`)

```bash
famex minima --strategy global "CCCC" --backend aimnet2 --n-conf 10 --search-mode funnel
famex minima --strategy global "OCCN" --backend aimnet2 --search-mode basin_hopping --energy-window 0.25
```

```python
import famex

explorer = famex.Explorer.from_smiles("CCCC", backend="aimnet2", target="minima", strategy="global")
result = explorer.run(n_conf=10, energy_window=0.25, rmsd_tol=0.25)
lowest = result["optimized_atoms"]
ensemble = result["conformers"]
weights = result["boltzmann_weights"]
```

### Rigid Fragment Docking (`minima:dock`)

Optimize relative SE(3) poses of two or more rigid covalent fragments for non-covalent complexes or reaction endpoints:

```bash
# Non-covalent complex (water dimer)
famex minima --strategy dock "O.O" --backend aimnet2 --n-refine 8

# Reaction-guided pre-reactive complex + post-dock unconstrained relaxation
famex minima --strategy dock "C=CC=C.C=C>>C1CCC=CC1" --backend aimnet2 --relax-docked
```

```python
import famex

explorer = famex.Explorer.from_reaction(
    "C=CC=C.C=C>>C1CCC=CC1", backend="aimnet2", target="minima", strategy="dock", embedder="mlip"
)
result = explorer.run(n_refine=8, relax_docked=True)
```

## Transition States

### Local TS Optimization

```bash
famex ts --strategy local ts_guess.xyz --freq
famex ts --strategy local ts_guess.xyz --local-optimizer rfo --fmax 0.02 --require-ts
```

```python
explorer = famex.Explorer.from_file("ts_guess.xyz", target="ts", strategy="local")
result = explorer.run(fmax=0.01, calculate_frequencies=True, require_ts=True)
```

### Two-Ended TS Search (`interpolate`, `cineb`, `dhs`, `growing_string`)

```bash
# IDPP interpolation + local TS refinement
famex ts --strategy interpolate reactant.xyz --product product.xyz --npoints 15 --freq

# Energy-weighted CI-NEB + local TS refinement
famex ts --strategy cineb reactant.xyz --product product.xyz --freq

# Dewar–Healy–Stewart bracket + local TS refinement
famex ts --strategy dhs reactant.xyz --product product.xyz

# Growing string (defaults: 15 images, 200 steps, 0.05 Å threshold, 0.1 Å step)
famex ts --strategy growing_string reactant.xyz --product product.xyz --npoints 20 --require-ts --freq

# End-to-end bimolecular TS directly from reaction SMILES
famex ts --strategy growing_string "C=CC=C.C=C>>C1CCC=CC1" \
  --embedder mlip --dock-mode mlip --backend aimnet2 --require-ts --freq
```

```python
from ase.io import read
import famex

reactant, product = read("reactant.xyz"), read("product.xyz")
explorer = famex.Explorer([reactant, product], target="ts", strategy="interpolate")
result = explorer.run(npoints=15, calculate_frequencies=True)
```

### Validating & Animating a Transition State

A valid TS is a first-order saddle with exactly one significant imaginary frequency (`< -50` cm⁻¹):

```bash
famex ts --strategy local ts_guess.xyz --write-modes --modes imaginary
```

```python
freq = explorer.calculate_frequencies(result["optimized_atoms"])
if freq["is_ts"]:
    explorer.save_vibrational_modes(
        freq, "ts_modes", atoms=result["optimized_atoms"], which="imaginary"
    )
```

For thermochemistry and Gibbs free energies, see [Analysis & Thermochemistry](analysis.md) and `examples/thermochemistry.py`.

## Reaction Paths

### NEB & CI-NEB

```bash
famex path --strategy neb reactant.xyz product.xyz --npoints 11
famex path --strategy cineb reactant.xyz product.xyz --spring-constant 5.0
famex path --strategy neb r1.xyz r2.xyz --product product.xyz
```

```python
explorer = famex.Explorer([reactant, product], target="path", strategy="neb")
result = explorer.run(npoints=11, fmax=0.05)
explorer.save_trajectory(result["trajectory"], "neb_path.xyz")
```

### Intrinsic Reaction Coordinate (IRC)

IRC computes frequencies first (warning if the input is not a first-order saddle, then proceeding with 100 steps at `0.1` amu^(1/2)·Å):

```bash
famex path --strategy irc ts.xyz --direction both --history
```

### Interpolation Only

```bash
famex path --strategy interpolate reactant.xyz product.xyz --npoints 15 --interp idpp
```

More runnable scripts and benchmarks: [`examples/README.md`](https://github.com/rlaplaza-lab/famex/tree/main/examples).

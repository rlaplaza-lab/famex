# FAMEX: Fast Mechanistic Explorer

**FAMEX** is a command-line and Python API for molecular geometry optimization with machine learning potentials. It supports minima optimization, transition state searches, and reaction path calculations.

[![Documentation Status](https://img.shields.io/readthedocs/famex)](https://famex.readthedocs.io/)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/famex.svg)](https://pypi.org/project/famex/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Quick Start

### Installation

```bash
pip install famex
# Or from source:
git clone https://github.com/rlaplaza-lab/famex.git && cd famex && pip install -e .
```

Install a machine learning backend separately. When `--model-name` is omitted, each backend keyword loads the checkpoint below:

| Backend | Installation | Default checkpoint | Notes |
|---------|--------------|--------------------|-------|
| `aimnet2` | `pip install torch`; `famex[aimnet]` for `aimnet2-2025` / `nse` / `rxn` | `aimnet2` → `aimnet2_wb97m_0` | torch only for default; no `e3nn` conflict; analytical Hessian |
| `uma` | `pip install "fairchem-core>=2.25.0"` or `pip install famex[uma]` | `uma-s-1p2` | Default CLI/`Explorer` backend (task `omol`); analytical Hessian (plus D3 dispersion Hessian when `--dftd3-functional` is set); see [UMA tasks](https://famex.readthedocs.io/en/latest/USER_GUIDE.html#uma-task-heads-and-fine-tunes) |
| `mace` | `pip install mace-torch` or `pip install famex[mace]` | `mace-omol-0` | Conflicts with UMA; analytical Hessian |
| `orb` | `pip install "orb-models>=0.7.0"` or `pip install famex[orb]` | `orb-v3-conservative-omol` | Also `orbmol-v2`; Python 3.12+; analytical Hessian for conservative models; finite-difference otherwise |
| `so3lr` | `git clone https://github.com/general-molecular-simulations/so3lr.git && cd so3lr && pip install .` | `so3lr.So3lrCalculator` | Not on PyPI. Analytical Hessian via JAX. `--model-name` and `--model-path` are not passed through |
| `pet` | `pip install upet` or `pip install famex[pet]` | `pet-mad-s` | PET-MAD potential; analytical Hessian |

Optional classical quantum chemistry, CPU only: `tblite` (`pip install tblite` or `pip install famex[tblite]`, default method `GFN2-xTB`, finite-difference Hessians) and `pyscf` (`pip install famex[pyscf]`, default `b3lyp-d3bj/def2-svp`, analytical Hessian). Both reject `--device cuda`.

SMILES and PubChem are optional structure inputs (not separate CLI modes). Install an embedder and pass SMILES or `pubchem:NAME` / `cid:` / a numeric CID to `minima`, `ts`, or `path`:

```bash
pip install famex[smiles]   # UFF distance geometry (default --embedder)
pip install famex[rdkit]    # RDKit ETKDGv3
famex minima --strategy local "CCO" --backend aimnet2
famex minima --strategy local "CCO" --embedder rdkit --backend aimnet2
famex minima --strategy local pubchem:aspirin --backend aimnet2
```

Python 3.11–3.14. UMA and MACE conflict on `e3nn`; use separate environments.

### Your First Optimization

**Command Line:**
```bash
# Create a test structure
echo "3
Water
O 0.0 0.0 0.0
H 0.0 0.0 1.0
H 0.0 1.0 0.0" > water.xyz

# Optimize it (default backend is uma; use aimnet2 for torch-only install)
famex minima --strategy local water.xyz
# famex minima --strategy local water.xyz --backend aimnet2
```

**Python API:**
```python
import famex

# Load and optimize
explorer = famex.Explorer.from_file("water.xyz", backend="aimnet2", target="minima", strategy="local")
result = explorer.run(fmax=0.05, steps=1000)

# Save results
explorer.save_structure(result["optimized_atoms"], "water_optimized.xyz")
print(f"Final energy: {result['optimized_atoms'].get_potential_energy():.6f} eV")
```

## Key Features

- Multiple machine learning backends (UMA, AIMNet2, MACE, SO3LR, Orb, PET); optional xTB/DFT via TBLite/PySCF
- CUDA for the machine-learning backends (`tblite` and `pyscf` are CPU-only)
- Target/strategy commands (`minima`, `ts`, `path`)
- Transition-state strategies: local, interpolate, CI-NEB, DHS, growing string
- Path strategies: NEB, CI-NEB, IRC, interpolate
- Frequency analysis, thermodynamics, and vibrational-mode XYZ animations
- Command-line and Python API
- Geometry files via the Atomic Simulation Environment (ASE): XYZ, CIF, PDB, and others
- SMILES / PubChem as structure and reaction inputs (`pip install famex[smiles]` or `famex[rdkit]`; use `pubchem:NAME`, `cid:`, numeric CIDs, or reaction SMILES `A.B>>C` with automatic fragment charge/spin summation and rigid-molecule pre-reactive docking)

## Examples

Runnable demos and benchmarks: **[examples/README.md](examples/README.md)**.

```bash
# Transition state search
famex ts --strategy interpolate reactant.xyz --product product.xyz

# NEB reaction path
famex path --strategy neb reactant.xyz product.xyz --npoints 11

# IRC from transition state
famex path --strategy irc ts.xyz --direction both
```

## Community and Support

- **GitHub Repository**: [https://github.com/rlaplaza-lab/famex](https://github.com/rlaplaza-lab/famex)
- **Issues**: [Report bugs and request features](https://github.com/rlaplaza-lab/famex/issues)
- **License**: MIT License

## Citation

```bibtex
@software{famex2026,
  title={FAMEX: Fast Mechanistic Explorer},
  author={FAMEX Development Team},
  year={2026},
  url={https://github.com/rlaplaza-lab/famex}
}
```

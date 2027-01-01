# FAQ and Troubleshooting

## Setup & Backends

### Which backend should I choose?
CLI and `Explorer` default to UMA (`uma-s-1p2`, task `omol`). `aimnet2` (`pip install famex[aimnet]`) is fast for organic molecules with native batching and no `e3nn` conflict. See [Backend Guide](backends.md).

### Why do UMA and MACE fail in the same environment?
They require incompatible `e3nn` versions. Use separate environments ([Dependency Conflicts](backends.md#dependency-conflicts)).

### What Python version is required?
Python 3.11–3.14 (`famex[orb]` requires Python 3.12+).

### Missing backend / optional dependency errors?
Install the backend extra (see [Backend Guide](backends.md)). `deps.require(...)` raises `DependencyError`, which subclasses `ImportError`.

### Embedding FAMEX in another app — does it modify logging or warnings?
No. Importing `famex` does not patch `warnings` or `logging` globally (ML warning filters are installed only by the CLI or explicit `install_runtime_ml_filters()`). `Explorer` preserves existing `famex` logger handlers unless `force=True`.

## Usage

### What is the difference between target and strategy?
**Target** (`minima`, `ts`, `path`) is what you want; **strategy** (`local`, `global`, `dock`, `neb`, `growing_string`, etc.) is how to find it. See [Core Concepts](getting-started.md#core-concepts).

### What file formats and structure inputs are supported?
Any non-periodic ASE format (XYZ, extxyz, PDB, Gaussian `.gjf`/`.com`, etc.), SMILES, `pubchem:NAME`, `cid:`, or a bare numeric CID. Periodic (`pbc=True`) structures are rejected. See [Structure Inputs](getting-started.md#structure-inputs).

### Do SMILES embedders replace minimization?
Distance-geometry embedders (`pysmiles`, `rdkit`) only generate starting geometries — always minimize afterward. `--embedder mlip` relaxes on the active MLIP PES during embedding, though running `minima:local` afterward is still recommended for tight convergence or frequencies.

### How do I specify charge and spin?
Use `--default-charge`/`--default-spin` (CLI), `Explorer(default_charge=..., default_spin=...)`, or structure metadata (`atoms.info`). FAMEX never infers spin and raises `ValueError` on electron/spin parity mismatches; non-`omol` UMA tasks default to `spin=0`. See [Charge and Spin Semantics](getting-started.md#charge-and-spin-semantics).

### How do I use constraints?
Pass semicolon-separated specs via `--constraints` (e.g. `"fix 0,1; harmonic_bond 2,3 k=5.0"`). See the full spec table and optimizer compatibility in [Constraints](cli.md#constraints).

### How is free energy computed?
Defaults to gas-phase RRHO at 298.15 K and 1 atm, with optional Truhlar/Grimme qRRHO and solvent standards. See [Thermochemistry](analysis.md#thermochemistry).

## Troubleshooting

### Optimization or NEB did not converge?
Outputs are still written, and the CLI exits `1` unless `--allow-unconverged` is passed. Try increasing `--steps`, loosening `--fmax`, switching `--local-optimizer` (e.g. `bfgs` or `sella`), or checking input geometry quality.

### Unrealistic energies or huge forces?
Check element support for your chosen backend/checkpoint (e.g. `aimnet2-rxn` is neutral HCNO only), overlapping atoms in the input, and charge/spin settings.

### CUDA out of memory?
Use `--device cpu`, reduce system size, or use `--local-optimizer lbfgs`.

### Transition state validation fails?
- **Multiple imaginary modes**: refine the guess (`--cleanup-frequencies`, `ts:cineb`, or `ts:growing_string`) or switch to `rfo`/`sella`.
- **Zero imaginary modes**: the structure is likely a minimum; inspect with `--write-modes --modes imaginary` and enforce checks with `--require-ts`.

## Performance & Support

### How do I speed up calculations?
Use `--device cuda`, install optional `torch-sim-atomistic` for packed batching on UMA/MACE/Orb/PET, keep point-group symmetry enabled for symmetry-reduced FD Hessians, or benchmark backends with [`examples/timing_benchmark.py`](https://github.com/rlaplaza-lab/famex/blob/main/examples/timing_benchmark.py).

### Where do I report bugs or find examples?
Runnable scripts and benchmarks live in [`examples/README.md`](https://github.com/rlaplaza-lab/famex/tree/main/examples). Report bugs on [GitHub Issues](https://github.com/rlaplaza-lab/famex/issues) with `famex --version`, Python version, OS, backend/model, full error message, and a minimal reproducer.

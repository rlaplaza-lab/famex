# FAQ and Troubleshooting

## Installation and Setup

### Which backend should I choose?

CLI and `Explorer` default to UMA. `--backend aimnet2` uses the official `aimnet[ase]` package (`pip install famex[aimnet]`). Checkpoints: [Default models](USER_GUIDE.md#default-models) and [AIMNet2 checkpoints](USER_GUIDE.md#aimnet2-checkpoints).

### Can I install multiple backends?

UMA and MACE conflict on `e3nn`. Use separate environments ([Dependency Conflicts](USER_GUIDE.md#dependency-conflicts)).

### What Python version do I need?

Python 3.11–3.14 required (tested in CI). The **Orb** backend (`pip install famex[orb]`) requires Python 3.12+.

### Backend not available after installation?

Install backend dependencies. UMA: `pip install famex[uma]` or `pip install "fairchem-core>=2.27.0"`. Other backends: see [README](https://github.com/rlaplaza-lab/famex#readme) and [User Guide](USER_GUIDE.md#backend-guide). Runtime install hints come from `famex.backends.constants.format_install_command`.

### Missing optional dependency errors?

`deps.require(...)` raises `DependencyError`, which subclasses `ImportError`, so either exception type works in `except` clauses.

### Embedding FAMEX in another app — logging?

Importing `famex` does not globally patch Python's `warnings` or `logging` configuration (ML noise filters are only installed by the CLI or when explicitly calling `install_runtime_ml_filters()`). `Explorer` calls `setup_famex_logging`, which keeps existing `famex` logger handlers unless you pass `force=True`. Host apps can attach handlers before constructing `Explorer`.

## Using FAMEX

### What's the difference between target and strategy?

See [Core Concepts](USER_GUIDE.md#core-concepts). Target (`minima`, `ts`, `path`) is what you want; strategy (`local`, `interpolate`, `neb`, etc.) is how to get there.

### How is the free energy computed?

See [Frequencies and thermochemistry](USER_GUIDE.md#frequencies-and-thermochemistry). The default is RRHO at 298.15 K and 1 atm.

### NEB finished but the path is not converged?

The band did not reach `--fmax` within `--steps`. The images are still written, and the CLI exits with status `1` unless `--allow-unconverged` is passed. Raise `--steps` or loosen `--fmax`.

### How do I choose convergence criteria?

See [Convergence](TUTORIALS.md#convergence). `--fmax 0.1 --steps 100` for a short run, `--fmax 0.05 --steps 1000` (default), `--fmax 0.01 --steps 2000` for a tighter threshold.

### What file formats are supported?

Non-periodic molecular formats supported by the Atomic Simulation Environment (ASE) I/O layer (XYZ, extxyz, PDB, Gaussian `.gjf`/`.com`, and others; periodic structures with `pbc=True` are rejected). `famex minima`, `famex ts`, and `famex path` also accept a SMILES string when the argument is not an existing file, or `pubchem:NAME`, `cid:`, and a bare numeric CID to download a conformer. A bare name on those commands is SMILES. `--embedder pysmiles` (default, included with `famex`) is UFF distance geometry, `--embedder rdkit` (`pip install famex[rdkit]`) is ETKDGv3, and `--embedder mlip` embeds directly on the active MLIP potential energy surface via DG-free graph-restraint homotopy.

### Can SMILES embedding replace a force-field or ML minimization?

For distance-geometry embedders (`pysmiles` and `rdkit`), no — they only produce a starting geometry, so run `famex minima` (or the Python API) to relax. `--embedder mlip` relaxes directly on the chosen MLIP PES during embedding, though running `famex minima --strategy local` afterward is still recommended when you need a tight gradient convergence threshold or vibrational frequencies. Details: [Structure inputs](USER_GUIDE.md#structure-inputs-file-smiles-pubchem).

### How do I specify charge and spin?

CLI: `--default-charge` and `--default-spin`. Python: `Explorer(..., default_charge=0, default_spin=1)`, `Explorer.from_reaction(..., default_charge=None, default_spin=None)`, `smiles_to_atoms(..., spin=...)`, or structure metadata (`atoms.info["charge"]` / `atoms.info["spin"]`, XYZ comments, Gaussian input). By default, FAMEX assumes neutral singlets (`charge=0`, `spin=1`) and raises `ValueError` if electron-count/spin parity is incompatible. Spin is never inferred from SMILES, PubChem, or fragment coupling (multi-fragment inputs sum explicit formal charges automatically, and combining fragments with explicit open-shell or partial spin states without an explicit `spin` / `--default-spin` raises `ValueError`). Non-`omol` UMA tasks (`omat`, `oc20`, …) automatically default to spin `0` when spin is unspecified.

### How do I choose a UMA task or fine-tune?

Defaults stay `uma-s-1p2` + `--task-name omol`. Pass `--task-name` to evaluate finite non-periodic molecules/clusters with alternative UMA heads, or `--model-name uma-s-1p2p1-ft-d4rev` / `uma-s-1p2p1-ft-r2scan` for the 1.2.1 fine-tunes. Use `--dftd3-functional r2scan` with the r²SCAN fine-tune; do **not** add D3 to `ft-d4rev`. See [UMA task heads and fine-tunes](USER_GUIDE.md#uma-task-heads-and-fine-tunes).

### How do I use constraints?

`--constraints` accepts semicolon-separated specs, for example:

```bash
famex minima --strategy local molecule.xyz --constraints "fix 0,1,2"
famex minima --strategy local molecule.xyz --constraints "fix 0,1; harmonic_bond 2,3 k=5.0"
```

Supported types: `fix`, `harmonic_position`, `harmonic_bond` (symmetric two-sided harmonic restraint), `harmonic_angle` (supports linear `180°` angles), `fixinternals_bond` (`value=` in Å), `fixinternals_angle` (`value=` in degrees, `0 < value < 180`), `fixinternals_dihedral` (`value=` in degrees, `-360 <= value <= 360`). Multiple `fixinternals_*` specs are combined into one coupled `FixInternals`. Note: `fixinternals_*` requires `lbfgs`, `bfgs`, `fire`, `sella`, or `sella-analytical` (for TS searches, pass `--local-optimizer sella` or `--local-optimizer sella-analytical`, or use `harmonic_*` restraints; Hessian optimizers like `rfo` and `trust-*` reject `FixInternals`). See [Global Options](USER_GUIDE.md#global-options).

## Troubleshooting

### Optimization doesn't converge?

Try:
- Increase steps: `--steps 2000`
- Loosen convergence: `--fmax 0.1`
- Change optimizer: `--local-optimizer bfgs`
- Check input structure quality

### Forces too large or unrealistic energies?

Check:
- Backend compatibility with your elements
- Input structure quality (atoms too close?)
- Charge/spin settings
- System size limits

### CUDA out of memory?

Use CPU (`--device cpu`), reduce system size, or use LBFGS optimizer (`--local-optimizer lbfgs`).

### Transition state validation issues?

- Multiple imaginary frequencies: poor TS guess. Try interpolation, growing string, or `rfo` / `sella`
- No imaginary frequencies: the structure may be a minimum. Check the TS guess
- Use `--freq` or `calculate_frequencies()`; check `ts_analysis["n_imaginary_frequencies"]`
- Animate that mode with `--write-modes --modes imaginary`, or `save_vibrational_modes(..., which="imaginary")`
- Use `--require-ts` (CLI) to fail with a non-zero exit code, or `require_ts=True` (Python) to raise `TSValidationError`, if local TS optimization does not converge or the result is not a first-order saddle

### UMA and MACE both installed but one fails?

They require incompatible `e3nn` versions. Use separate conda environments (see [Dependency Conflicts](USER_GUIDE.md#dependency-conflicts)).

## Performance

### How do I speed up calculations?

Use a GPU (`--device cuda`) when available, install optional `torch-sim-atomistic` for packed multi-structure batching on UMA/MACE/Orb/PET, keep point-group symmetry enabled for symmetry-reduced finite-difference Hessians, or relax `--fmax` / `--steps` while prototyping.

### Which backend is fastest?

Depends on system size, hardware, and task. AIMNet2 is typically fast for small organic molecules; UMA is the default machine learning potential. Profile your workload with [`examples/timing_benchmark.py`](https://github.com/rlaplaza-lab/famex/blob/main/examples/timing_benchmark.py).

## Getting Help

### Where can I get help?

[User Guide](USER_GUIDE.md), [Tutorials](TUTORIALS.md), [examples](https://github.com/rlaplaza-lab/famex/tree/main/examples), or [GitHub Issues](https://github.com/rlaplaza-lab/famex/issues).

### How do I report a bug?

Include `famex --version`, Python version, OS, backend and model name, full error message, and a minimal reproducing example.

### Where can I find examples?

See [`examples/README.md`](https://github.com/rlaplaza-lab/famex/tree/main/examples). Quick start: `python examples/optimize_minimum.py` from the repository root (or `python optimize_minimum.py` from `examples/`).

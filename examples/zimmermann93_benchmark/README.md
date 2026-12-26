# Zimmermann-93 Two-Ended TS Benchmark

Two-ended growing-string and interpolation (`--strategy interpolate`) transition-state search on a subset of the Zimmermann-93 dataset.

## Usage

From this directory:

```bash
python zimmermann93_benchmark.py
python zimmermann93_benchmark.py --quick
python zimmermann93_benchmark.py --quicker
python zimmermann93_benchmark.py --backends uma,mace
python zimmermann93_benchmark.py --strategy interpolate --interp idpp --steps 500
python zimmermann93_benchmark.py --merge-only
```

From the repo root, the parallel runners write under `benchmark_runs/`:

```bash
python examples/zimmermann93_benchmark/run_zimmermann93_parallel.py
python examples/zimmermann93_benchmark/run_zimmermann93_interpolate_parallel.py
```

The single-process script still defaults to `benchmark_results/zimmermann93_benchmark_results.json` in the working directory.

### Command Line Options

- `--backends`: Comma-separated list of backends to test
- `--strategy`: Two-ended TS strategy (`growing_string` or `interpolate`; default `growing_string`)
- `--interp`: Interpolation method when `--strategy interpolate` (`idpp`, `geodesic`, `linear`; default `idpp`)
- `--fmax`, `--steps`, `--npoints`: Convergence threshold, max steps, and image count (default: `0.01`, `300`, `11`)
- `--model-name`: Optional checkpoint override (e.g. `uma-s-1p2`)
- `--quick` / `--quicker` / `--reactions`: Subset or explicit reaction list
- `--device`: Device to use for calculations (`cpu`, `cuda`, or `cuda:<index>`)
- `--output-dir`, `--shard-dir`, `--canonical-results`: Output and resume-shard paths
- `--shards-only`, `--merge-only`, `--skip-existing` / `--no-skip-existing`: Shard resume and merge controls

## Dataset

- Reactant structures (`*_reactant.xyz`)
- Product structures (`*_product.xyz`)
- Reference transition states (`*_ts.xyz`)

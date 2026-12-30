# Maiti-30 Benchmark

Two-ended growing-string transition-state search on the 30 closed-shell
metal-catalyzed reactions of Maiti, Buttar, and Duarte
(*J. Chem. Theory Comput.*, 2026; DOI: 10.1021/acs.jctc.6c00992).

Geometries and ORCA inputs are deposited at
[ioChem-BD 10.19061/iochem-bd-6-566](http://dx.doi.org/10.19061/iochem-bd-6-566)
(BSC browse node). Reactant and product are the IRC-endpoint minima
(`minim_F` / RCT and `minim_B` / PROD); the reference saddle is the
PBE0/def2-SVP optimized TS.

## Layout

```
maiti30_dataset/
  reaction_001_reactant.xyz
  reaction_001_product.xyz
  reaction_001_ts.xyz
  ...
  charges.json
```

`charges.json` stores total charge and spin multiplicity from each ORCA
`*xyzfile` line. The benchmark stamps these onto `atoms.info` before every
Explorer call.

## Run

From this directory, results go to `benchmark_results/maiti30_benchmark_results.json`:

```bash
conda run -n famex-uma python maiti30_benchmark.py --backends uma --device cuda
conda run -n famex-uma python maiti30_benchmark.py --backends uma --quick --force-finite-diff-hessian
```

Useful flags include `--quick`, `--quicker`, `--reactions`, `--model-name`, `--shard-dir`, `--canonical-results`, `--shards-only`, `--merge-only`, `--skip-existing` / `--no-skip-existing`, and `--force-finite-diff-hessian`.

To re-fetch the dataset geometries from ioChem-BD:

```bash
python fetch_maiti30_dataset.py
```

From the repo root, the parallel runner writes `benchmark_runs/{subdir}/maiti30_benchmark_results.json` (`uma`, `mace`, `pet_omol_s`, `orbmol_v2`), shards under `benchmark_runs/maiti30_shards/`, and logs under `benchmark_runs/logs/maiti30_parallel/`:

```bash
python examples/maiti30_benchmark/run_maiti30_parallel.py
```

AIMNet2 is not included: its ωB97M checkpoint has no transition metals.

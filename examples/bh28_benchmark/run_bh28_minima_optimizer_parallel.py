#!/usr/bin/env python3
"""Run BH28 minima-optimizer suite across conda envs (one backend at a time).

Designed to share a GPU with other long-running famex benchmarks: backends are
submitted sequentially, shards are resume-safe, and frequency analysis is off.

Usage:
  python examples/bh28_benchmark/run_bh28_minima_optimizer_parallel.py
  python examples/bh28_benchmark/run_bh28_minima_optimizer_parallel.py --backends aimnet2,uma
  python examples/bh28_benchmark/run_bh28_minima_optimizer_parallel.py --merge-only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SCRIPT = Path(__file__).resolve().parent / "bh28_minima_optimizer_benchmark.py"
BENCHMARK_ROOT = REPO_ROOT / "benchmark_runs"
LOG_ROOT = BENCHMARK_ROOT / "logs" / "bh28_minima_optimizer_parallel"

# backend -> (conda env, optional model-name, results subdirectory)
BACKEND_SPEC: dict[str, tuple[str, str | None, str]] = {
    "aimnet2": ("famex-aimnet2", None, "aimnet2"),
    "uma": ("famex-uma", None, "uma"),
    "mace": ("famex-mace", None, "mace"),
}


def run_backend(backend: str, device: str, optimizers: str | None) -> int:
    env, model, outdir = BACKEND_SPEC[backend]
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{backend}.log"
    cmd = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        env,
        "python",
        str(BENCH_SCRIPT),
        "--backends",
        backend,
        "--device",
        device,
        "--no-freq",
        "--skip-existing",
        "--output-dir",
        str(BENCHMARK_ROOT),
    ]
    if model:
        cmd.extend(["--model-name", model])
    if optimizers:
        cmd.extend(["--optimizers", optimizers])
    print(f"=== {backend}: {' '.join(cmd)}", flush=True)
    print(f"    log → {log_path}", flush=True)
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT)
    print(f"=== {backend} exit {proc.returncode}", flush=True)
    return int(proc.returncode)


def merge_backend(backend: str) -> int:
    env, model, _outdir = BACKEND_SPEC[backend]
    cmd = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        env,
        "python",
        str(BENCH_SCRIPT),
        "--backends",
        backend,
        "--merge-only",
        "--output-dir",
        str(BENCHMARK_ROOT),
    ]
    if model:
        cmd.extend(["--model-name", model])
    return int(subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        type=str,
        default="aimnet2,uma,mace",
        help="Comma-separated backends (default: aimnet2,uma,mace)",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--optimizers", type=str, default=None)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=5.0,
        help="Pause between backends so peer jobs can reclaim the GPU",
    )
    args = parser.parse_args()
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    unknown = [b for b in backends if b not in BACKEND_SPEC]
    if unknown:
        print(f"Unknown backends: {unknown}", file=sys.stderr)
        return 2

    if args.merge_only:
        codes = [merge_backend(b) for b in backends]
        return 0 if all(c == 0 for c in codes) else 1

    failures = 0
    for i, backend in enumerate(backends):
        rc = run_backend(backend, args.device, args.optimizers)
        if rc != 0:
            failures += 1
        if i + 1 < len(backends) and args.pause_seconds > 0:
            time.sleep(args.pause_seconds)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

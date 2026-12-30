#!/usr/bin/env python3
r"""Minima-optimizer suite on all unique BH28 reactant geometries.

Extends the single-structure minima optimizer benchmark to the full BH28
reactant set so manuscript tables/figures can report mean steps and mean
wall time with standard deviations (same backends/optimizers as Fig. 7a,b).

Unique XYZ files are optimized once per backend×optimizer (shared C2H4 is
not repeated). Frequency analysis is off by default for throughput.

Examples
--------
  conda run -n famex-aimnet2 python \
    examples/bh28_benchmark/bh28_minima_optimizer_benchmark.py \
    --backends aimnet2 --device cuda --no-freq

  conda run -n famex-uma python \
    examples/bh28_benchmark/bh28_minima_optimizer_benchmark.py \
    --backends uma --device cuda --no-freq --skip-existing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

from famex import Explorer
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA, STANDARD_TEMPERATURE_K
from famex.backends.availability import (
    filter_available_backends,
    get_available_ml_backends,
    is_backend_available,
)
from famex.core.file_io import atomic_write_json
from famex.optimizers.constants import max_atomic_force
from famex.utils.device import (
    normalize_device,
    resolve_backend_device,
)
from famex.utils.logging import get_famex_logger, setup_famex_logging

logger = get_famex_logger(__name__)
_PHASE_TIMING_KEYS = (
    "initialization",
    "structure_loading",
    "single_energy_first",
    "single_energy_second",
    "single_forces",
    "optimization",
    "frequency_analysis",
)


def split_backend_spec(spec: str, fallback_model: str | None = None) -> tuple[str, str | None]:
    backend, _, model = spec.strip().partition(":")
    return backend.strip(), model.strip() or fallback_model


def _select_backends(requested: list[str] | None, verbose: int = 1) -> tuple[list[str], str | None]:
    available = get_available_ml_backends()
    if not available:
        return [], "No ML backends are installed (e.g. 'pip install famex[uma]')."
    if not requested:
        return available, None
    filtered = [
        s.strip()
        for s in requested
        if s.strip() and filter_available_backends([s.partition(":")[0].strip()], verbose >= 1)
    ]
    return (
        (filtered, None)
        if filtered
        else ([], f"Requested backend(s) {requested} unavailable. Installed: {available}.")
    )


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(__file__).resolve().parent / "bh28_dataset"
DEFAULT_OUTDIR = REPO_ROOT / "benchmark_runs"
SHARD_ROOT = DEFAULT_OUTDIR / "minima_optimizer_bh28_shards"

# Same bimolecular partitioning as bh28_benchmark.py
BIMOLECULAR_REACTANTS: dict[str, list[str]] = {
    "CADBH_1": ["CADBH_1_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_2": ["CADBH_2_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_3": ["CADBH_3_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_4": ["CADBH_4_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_5": ["CADBH_5_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_6": ["CADBH_6_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_7": ["CADBH_7_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_8": ["CADBH_8_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_9": ["CADBH_9_min.xyz", "CADBH_c2h4.xyz"],
    "BHPERI_6": ["BHPERI_6_min.xyz", "CADBH_c2h4.xyz"],
}

VALID_OPTIMIZERS = ("lbfgs", "bfgs", "fire", "trust-krylov")


def _load_reference_reactions() -> list[str]:
    ref = DATASET_DIR / "reference_barrier_heights.json"
    data = json.loads(ref.read_text())
    return sorted(data.keys())


def discover_unique_reactant_files() -> list[tuple[str, Path]]:
    """Return sorted (structure_id, path) for unique BH28 reactant XYZ files."""
    files: dict[str, Path] = {}
    for reaction in _load_reference_reactions():
        names = BIMOLECULAR_REACTANTS.get(reaction, [f"{reaction}_min.xyz"])
        for name in names:
            path = DATASET_DIR / name
            if not path.exists():
                raise FileNotFoundError(path)
            structure_id = path.stem
            files[structure_id] = path
    return sorted(files.items(), key=lambda item: item[0])


def _make_loader(path: Path) -> Callable[[], Atoms]:
    def _load() -> Atoms:
        atoms = read(str(path))
        return atoms[0] if isinstance(atoms, list) else atoms

    return _load


def _shard_path(shard_dir: Path, structure_id: str, optimizer: str) -> Path:
    safe_opt = optimizer.replace("/", "_")
    return shard_dir / f"{structure_id}__{safe_opt}.json"


def _backend_outdir(output_root: Path, backend: str, model_name: str | None) -> Path:
    if model_name:
        safe_model = model_name.replace("/", "_").replace("-", "_")
        if safe_model.startswith(f"{backend}_"):
            return output_root / safe_model
        return output_root / f"{backend}_{safe_model}"
    return output_root / backend


def _merge_shards(shard_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(shard_dir.glob("*.json")):
        try:
            rows.append(json.loads(path.read_text()))
        except (json.JSONDecodeError, OSError):
            continue
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="BH28 Minima Optimizer Benchmark: Minima optimizers on all unique BH28 reactant geometries",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--backends",
        type=str,
        help="Single backend to test (e.g. uma, aimnet2, mace); required when multiple ML backends are installed",
    )
    parser.add_argument(
        "--device",
        type=normalize_device,
        default=None,
        help="Device to use for calculations: cpu, cuda, or cuda:<index> (default: auto-detect)",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        choices=[0, 1, 2],
        default=1,
        help="Verbosity level: 0=quiet, 1=normal (default), 2=verbose",
    )
    parser.add_argument(
        "--optimizers",
        type=str,
        help="Comma-separated minima optimizers (default: lbfgs,bfgs,fire,trust-krylov)",
    )
    parser.add_argument(
        "--structures",
        type=str,
        help="Comma-separated structure ids (XYZ stems); default: all unique BH28 reactants",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional backend checkpoint override (e.g. pet-omol-s)",
    )
    parser.add_argument(
        "--no-freq",
        dest="freq",
        action="store_false",
        default=False,
        help="Skip frequency analysis (default for this suite)",
    )
    parser.add_argument(
        "--freq",
        dest="freq",
        action="store_true",
        help="Enable frequency analysis after each minimization",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip structure×optimizer shards that already exist",
    )
    parser.add_argument(
        "--shard-dir",
        type=str,
        default=None,
        help="Directory for per-structure shards (default: benchmark_runs/minima_optimizer_bh28_shards/<backend>)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for merged JSON (default: benchmark_runs/<backend>/)",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Only merge existing shards into the canonical JSON",
    )
    args = parser.parse_args()
    start_time = time.time()

    print("BH28 Minima Optimizer Benchmark")
    print("=" * 60)
    setup_famex_logging(verbosity=args.verbose)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    available_backends, error_message = _select_backends(requested, verbose=args.verbose)
    if not available_backends:
        print(f"ERROR: {error_message or 'No available backends found'}", file=sys.stderr)
        return 1
    if len(available_backends) != 1:
        print(
            "ERROR: Run one backend per process (use the parallel wrapper for multi-backend)",
            file=sys.stderr,
        )
        return 1
    backend, model_name = split_backend_spec(available_backends[0], args.model_name)
    device = resolve_backend_device(backend, args.device)

    if args.optimizers:
        minima_optimizers = [
            o.strip().lower()
            for o in args.optimizers.split(",")
            if o.strip().lower() in VALID_OPTIMIZERS
        ]
    else:
        minima_optimizers = list(VALID_OPTIMIZERS)
    if not minima_optimizers:
        print("ERROR: No valid minima optimizers specified", file=sys.stderr)
        return 1

    all_structures = discover_unique_reactant_files()
    if args.structures:
        wanted = {s.strip() for s in args.structures.split(",") if s.strip()}
        structures = [(sid, path) for sid, path in all_structures if sid in wanted]
        missing = wanted - {sid for sid, _ in structures}
        if missing:
            print(f"ERROR: Unknown structure ids: {', '.join(sorted(missing))}", file=sys.stderr)
            return 1
    else:
        structures = all_structures

    output_root = Path(args.output_dir) if args.output_dir else DEFAULT_OUTDIR
    outdir = _backend_outdir(output_root, backend, model_name)
    outdir.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(args.shard_dir) if args.shard_dir else SHARD_ROOT / outdir.name
    shard_dir.mkdir(parents=True, exist_ok=True)
    canon = outdir / "minima_optimizer_bh28_results.json"

    if args.merge_only:
        rows = _merge_shards(shard_dir)
        atomic_write_json(canon, rows)
        print(f"Merged {len(rows)} shards → {canon}")
        return 0

    print(f"Benchmarking Backends ({len(available_backends)}): {', '.join(available_backends)}")
    print(
        f"Configuration: Device={device}, Structures={len(structures)}, "
        f"Optimizers={','.join(minima_optimizers)}, Frequencies={args.freq}, "
        f"Shard dir={shard_dir}, Canonical={canon}"
    )

    total = len(structures) * len(minima_optimizers)
    done = 0
    skipped = 0
    for structure_id, path in structures:
        loader = _make_loader(path)
        for optimizer in minima_optimizers:
            done += 1
            shard = _shard_path(shard_dir, structure_id, optimizer)
            if args.skip_existing and shard.exists():
                skipped += 1
                print(
                    f"[{done}/{total}] skip {backend}/{optimizer}/{structure_id}",
                    flush=True,
                )
                continue
            print(
                f"[{done}/{total}] {backend}/{optimizer}/{structure_id}...",
                flush=True,
            )
            try:
                result = benchmark_minima_row(
                    backend=backend,
                    optimizer=optimizer,
                    device=device,
                    model_name=model_name,
                    verbose=args.verbose,
                    calculate_frequencies=args.freq,
                    create_structure_func=loader,
                    structure_id=structure_id,
                )
            except KeyboardInterrupt:
                print("\nInterrupted by user", flush=True)
                rows = _merge_shards(shard_dir)
                atomic_write_json(canon, rows)
                return 130
            except Exception as exc:
                result = {
                    "backend": backend,
                    "optimizer": optimizer,
                    "device": device,
                    "model_name": model_name,
                    "structure_id": structure_id,
                    "structure_file": str(path),
                    "test_ts": False,
                    "available": False,
                    "error": str(exc),
                    "timings": {},
                    "optimization_results": {},
                    "frequency_results": {},
                }
            atomic_write_json(shard, result)
            status = "ok" if result.get("available") and not result.get("error") else "fail"
            print(f"  → {status}", flush=True)

    rows = _merge_shards(shard_dir)
    atomic_write_json(canon, rows)
    print(f"Wrote {len(rows)} rows ({skipped} skipped) → {canon}")
    print(f"\nBH28 Minima Optimizer Benchmark completed in {time.time() - start_time:.2f}s.")
    return 0


def benchmark_minima_row(
    *,
    backend: str,
    optimizer: str,
    device: str | None,
    model_name: str | None,
    verbose: int,
    calculate_frequencies: bool,
    create_structure_func: Callable[[], Atoms],
    structure_id: str,
) -> dict[str, Any]:
    """One backend×optimizer×structure minimization."""
    base_backend, resolved_model = split_backend_spec(backend, model_name)
    resolved_device = resolve_backend_device(base_backend, device)
    if verbose:
        logger.info("Using device: %s", resolved_device)

    results: dict[str, Any] = {
        "backend": backend,
        "optimizer": optimizer,
        "device": resolved_device,
        "model_name": resolved_model,
        "structure_id": structure_id,
        "test_ts": False,
        "available": False,
        "error": None,
        "timings": {},
        "optimization_results": {},
        "frequency_results": {},
    }
    try:
        if not is_backend_available(base_backend):
            results["error"] = f"Backend '{base_backend}' is not available (dependencies missing)"
            return results
        if optimizer.lower() not in VALID_OPTIMIZERS:
            results["error"] = (
                f"Optimizer {optimizer} not suitable for minima optimization. "
                f"Suitable: {', '.join(VALID_OPTIMIZERS)}"
            )
            return results
        results["available"] = True
        structure = create_structure_func()

        t0 = time.perf_counter()
        explorer = Explorer(
            atoms=structure,
            backend=base_backend,
            model_name=resolved_model,
            device=resolved_device,
            default_charge=0,
            default_spin=1,
            local_optimizer=optimizer,
            target="minima",
            strategy="local",
            # Disable point-group projection for timing comparability across optimizers.
            symmetry=False,
            profile=True,
            verbose=verbose,
        )
        results["timings"]["initialization"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        explorer._create_and_attach_calculator(
            explorer.atoms_list[0],
            needs_hessian=explorer._needs_hessian(
                calculate_frequencies=bool(calculate_frequencies)
            ),
        )
        results["timings"]["structure_loading"] = time.perf_counter() - t1

        atoms = explorer.atoms_list[0]
        ts0 = time.perf_counter()
        atoms.get_potential_energy()
        results["timings"]["single_energy_first"] = time.perf_counter() - ts0
        if atoms.calc is not None and hasattr(atoms.calc, "reset"):
            atoms.calc.reset()
        ts1 = time.perf_counter()
        atoms.get_potential_energy()
        results["timings"]["single_energy_second"] = results["timings"]["single_energy"] = (
            time.perf_counter() - ts1
        )
        ts2 = time.perf_counter()
        forces = atoms.get_forces()
        results["timings"]["single_forces"] = time.perf_counter() - ts2
        results["single_point_max_force"] = max_atomic_force(forces)

        t2 = time.perf_counter()
        run_results = explorer.run(fmax=0.01, steps=1000)
        opt_time = time.perf_counter() - t2
        steps_taken = run_results.get("steps_taken", 0)
        optimized_atoms = run_results.get("optimized_atoms", explorer.atoms_list[0])
        results["timings"]["optimization"] = opt_time
        results["timings"]["avg_time_per_step"] = (
            opt_time / steps_taken
            if isinstance(steps_taken, int | float) and steps_taken > 0
            else None
        )
        results["optimization_results"] = {
            "converged": bool(run_results.get("converged", False)),
            "final_energy": float(optimized_atoms.get_potential_energy()),
            "max_force": max_atomic_force(np.asarray(optimized_atoms.get_forces())),
            "steps_taken": steps_taken,
        }
        if isinstance(run_results, dict) and "performance" in run_results:
            results["performance"] = run_results["performance"]

        t3 = time.perf_counter()
        freq_results: dict[str, Any] = {}
        if calculate_frequencies:
            try:
                freq_results = explorer.calculate_frequencies(
                    atoms=optimized_atoms if isinstance(optimized_atoms, Atoms) else None,
                    delta=DEFAULT_FD_HESSIAN_DELTA,
                    method="auto",
                    temperature=STANDARD_TEMPERATURE_K,
                    save_hessian=False,
                )
            except Exception as exc:
                if verbose >= 1:
                    logger.warning("Frequency analysis failed: %s", exc)
        results["timings"]["frequency_analysis"] = (
            time.perf_counter() - t3 if calculate_frequencies else 0.0
        )
        raw_freqs = freq_results.get("frequencies", []) if freq_results else []
        freqs_list = (
            raw_freqs.tolist() if isinstance(raw_freqs, np.ndarray) else list(raw_freqs or [])
        )
        min_analysis = freq_results.get("minima_analysis", {}) if freq_results else {}
        is_min = (
            bool(freq_results.get("is_minimum", False))
            if (calculate_frequencies and freq_results)
            else False
        )
        results["frequency_results"] = {
            "n_frequencies": len(freqs_list),
            "frequencies": freqs_list[:10],
            "zero_point_energy": freq_results.get("zero_point_energy", 0.0)
            if freq_results
            else 0.0,
            "method_used": freq_results.get("method_used", "unknown")
            if freq_results
            else "not_calculated",
            "is_minimum": is_min,
            "is_valid_result": is_min,
            "n_significant_imaginary_frequencies": (
                min_analysis.get("n_significant_imaginary_frequencies", 0)
                if isinstance(min_analysis, dict)
                else 0
            ),
            "minima_analysis": min_analysis,
            "result_type": "minima",
        }
        results["timings"]["total"] = sum(
            results["timings"][k]
            for k in _PHASE_TIMING_KEYS
            if results["timings"].get(k) is not None
        )
    except Exception as exc:
        logger.exception(
            "benchmark_minima_row failed for %s/%s/%s", backend, optimizer, structure_id
        )
        results["error"] = str(exc)
    return results


if __name__ == "__main__":
    sys.exit(main())

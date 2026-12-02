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

import json
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.io import read

from famex.example_utils import (
    FAMEXExampleInterface,
    benchmark_optimization,
    create_standard_epilog,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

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
    if backend == "pet" and model_name == "pet-omol-s":
        return output_root / "pet_omol_s"
    if backend == "orb" and model_name == "orbmol-v2":
        return output_root / "orbmol_v2"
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
    interface = FAMEXExampleInterface(
        name="BH28 Minima Optimizer Benchmark",
        description="Minima optimizers on all unique BH28 reactant geometries",
        epilog=create_standard_epilog("bh28_minima_optimizer_benchmark.py"),
    )
    parser = interface.create_parser()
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

    interface.print_header()
    interface.setup_logging(args.verbose)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    _, available_backends = interface.select_backend(
        requested_backends=requested,
        verbose=args.verbose,
    )
    if not available_backends:
        interface.print_error("No available backends found")
        return 1
    if len(available_backends) != 1:
        interface.print_error(
            "Run one backend per process (use the parallel wrapper for multi-backend)"
        )
        return 1
    backend = available_backends[0]
    model_name = args.model_name
    device = interface.get_device_info(args.device)

    if args.optimizers:
        minima_optimizers = [
            o.strip().lower()
            for o in args.optimizers.split(",")
            if o.strip().lower() in VALID_OPTIMIZERS
        ]
    else:
        minima_optimizers = list(VALID_OPTIMIZERS)
    if not minima_optimizers:
        interface.print_error("No valid minima optimizers specified")
        return 1

    all_structures = discover_unique_reactant_files()
    if args.structures:
        wanted = {s.strip() for s in args.structures.split(",") if s.strip()}
        structures = [(sid, path) for sid, path in all_structures if sid in wanted]
        missing = wanted - {sid for sid, _ in structures}
        if missing:
            interface.print_error(f"Unknown structure ids: {', '.join(sorted(missing))}")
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
        canon.write_text(json.dumps(rows, indent=2))
        print(f"Merged {len(rows)} shards → {canon}")
        return 0

    interface.print_backend_summary(available_backends, "Benchmarking Backends")
    interface.print_configuration(
        {
            "Device": device,
            "Structures": len(structures),
            "Optimizers": ",".join(minima_optimizers),
            "Frequencies": args.freq,
            "Shard dir": str(shard_dir),
            "Canonical": str(canon),
        }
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
                canon.write_text(json.dumps(rows, indent=2))
                return 130
            except Exception as exc:  # noqa: BLE001 - keep suite running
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
            shard.write_text(json.dumps(result, indent=2))
            status = "ok" if result.get("available") and not result.get("error") else "fail"
            print(f"  → {status}", flush=True)

    rows = _merge_shards(shard_dir)
    canon.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} rows ({skipped} skipped) → {canon}")
    interface.print_success()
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
    result = benchmark_optimization(
        backend=backend,
        optimizer=optimizer,
        device=device,
        model_name=model_name,
        verbose=verbose,
        test_ts=False,
        create_structure_func=create_structure_func,
        suitable_optimizers=list(VALID_OPTIMIZERS),
        calculate_frequencies=calculate_frequencies,
        structure_label=f"{structure_id}_{optimizer}",
        # famex-uma's site-packages molsymm lacks symmetrize; keep suite robust.
        symmetry=False,
    )
    result["structure_id"] = structure_id
    return result


if __name__ == "__main__":
    sys.exit(main())

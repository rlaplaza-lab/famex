#!/usr/bin/env python3
"""FAMEX Timing Benchmark - ML Backend Performance Analysis."""

import argparse
import sys
import time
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


def _split_backend_spec(spec: str, fallback_model: str | None = None) -> tuple[str, str | None]:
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


def create_benchmark_molecule() -> Atoms:
    """Create a molecule for benchmarking using example files."""
    return read(Path(__file__).resolve().parent / "example_files" / "A_C_A_B_A_C_reactant.xyz")


def benchmark_backend(
    backend: str,
    device: str | None = None,
    model_name: str | None = None,
    verbose: int = 1,
) -> dict[str, Any]:
    """Benchmark a single backend for optimization and frequency analysis."""
    base_backend, resolved_model = _split_backend_spec(backend, model_name)
    resolved_device = resolve_backend_device(base_backend, device)
    if verbose:
        logger.info("Using device: %s", resolved_device)

    results: dict[str, Any] = {
        "backend": backend,
        "optimizer": "lbfgs",
        "device": resolved_device,
        "model_name": resolved_model,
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
        results["available"] = True
        structure = create_benchmark_molecule()

        t0 = time.perf_counter()
        explorer = Explorer(
            atoms=structure,
            backend=base_backend,
            model_name=resolved_model,
            device=resolved_device,
            default_charge=0,
            default_spin=1,
            local_optimizer="lbfgs",
            target="minima",
            strategy="local",
            profile=True,
            verbose=int(verbose),
        )
        results["timings"]["initialization"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        explorer._create_and_attach_calculator(explorer.atoms_list[0], needs_hessian=True)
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
        results["timings"]["frequency_analysis"] = time.perf_counter() - t3
        raw_freqs = freq_results.get("frequencies", []) if freq_results else []
        freqs_list = (
            raw_freqs.tolist() if isinstance(raw_freqs, np.ndarray) else list(raw_freqs or [])
        )
        min_analysis = freq_results.get("minima_analysis", {}) if freq_results else {}
        results["frequency_results"] = {
            "n_frequencies": len(freqs_list),
            "frequencies": freqs_list[:10],
            "zero_point_energy": freq_results.get("zero_point_energy", 0.0)
            if freq_results
            else 0.0,
            "method_used": freq_results.get("method_used", "unknown")
            if freq_results
            else "not_calculated",
            "is_minimum": bool(freq_results.get("is_minimum", False)),
            "is_valid_result": bool(freq_results.get("is_minimum", False)),
            "minima_analysis": min_analysis,
            "result_type": "minima",
        }
        results["timings"]["total"] = sum(
            results["timings"][k]
            for k in _PHASE_TIMING_KEYS
            if results["timings"].get(k) is not None
        )
    except Exception as exc:
        logger.exception("benchmark_backend failed for backend=%s", backend)
        results["error"] = str(exc)
    return results


def print_summary(results_list: list[dict[str, Any]]) -> None:
    """Print a summary table of all benchmark results."""
    print(f"\n{'=' * 120}")
    print("BENCHMARK SUMMARY")
    print(f"{'=' * 120}")
    print(
        f"\n{'Backend':<12} {'Status':<8} {'Total Time':<12} {'Opt Steps':<10} "
        f"{'Time/Step':<12} {'Final Energy':<15} {'Max Force':<12}"
    )
    print("=" * 120)

    for results in results_list:
        if results.get("available") and not results.get("error"):
            timings = results["timings"]
            opt_results = results.get("optimization_results", {})
            steps_taken = opt_results.get("steps_taken", 0)
            time_per_step = timings.get("avg_time_per_step") or 0.0

            backend = results.get("backend", "unknown")
            total_time = timings.get("total", 0.0)
            final_energy = opt_results.get("final_energy", 0.0)
            max_force = opt_results.get("max_force", 0.0)

            status = "✅" if opt_results.get("converged") else "❌"
            print(
                f"{backend:<12} {status:<8} {total_time:<12.3f} {steps_taken:<10} "
                f"{time_per_step:<12.6f} {final_energy:<15.6f} {max_force:<12.6f}"
            )

        else:
            backend = results.get("backend", "unknown")
            status = "❌"
            print(
                f"{backend:<12} {status:<8} {'N/A':<12} {'N/A':<10} "
                f"{'N/A':<12} {'N/A':<15} {'N/A':<12}"
            )


def print_performance_summary(results_list: list[dict[str, Any]]) -> None:
    """Print comprehensive performance profiler data."""
    # Check for performance data
    has_performance_data = any(
        results.get("available") and "performance" in results for results in results_list
    )

    if not has_performance_data:
        print(f"\n{'=' * 120}")
        print("PERFORMANCE PROFILER SUMMARY")
        print(f"{'=' * 120}")
        print("No performance profiler data available.")
        return

    # Section 1: Calculator Calls & Memory
    print(f"\n{'=' * 120}")
    print("CALCULATOR CALLS & MEMORY USAGE")
    print(f"{'=' * 120}")

    # Header (no optimizer column for timing benchmark)
    print(
        f"{'Backend':<12} {'Energy Calls':<12} {'Force Calls':<12} "
        f"{'Hessian Calls':<13} {'Peak Mem (MB)':<14} {'GPU Peak (MB)':<14}"
    )
    print("=" * 120)

    # Results
    for results in results_list:
        if results.get("available") and "performance" in results:
            perf = results["performance"]
            calls = perf.get("calculator_calls", {})
            memory = perf.get("memory", {})

            backend = results.get("backend", "unknown")
            energy_calls = calls.get("energy", 0)
            force_calls = calls.get("forces", 0)
            hessian_calls = calls.get("hessian", 0)
            peak_mem = memory.get("peak_mb", 0.0)
            gpu_peak = memory.get("gpu_peak_mb", 0.0)

            print(
                f"{backend:<12} {energy_calls:<12} {force_calls:<12} "
                f"{hessian_calls:<13} {peak_mem:<14.1f} {gpu_peak:<14.1f}"
            )

    # Section 2: Detailed Timing Breakdown

    # Collect all unique timing sections from all results
    all_sections = set()
    for results in results_list:
        if results.get("available") and "performance" in results:
            perf = results["performance"]
            timings = perf.get("timings", {})
            all_sections.update(timings.keys())

    if not all_sections:
        return

    # Header for detailed timing
    print(f"\n{'=' * 120}")
    print("DETAILED TIMING BREAKDOWN")
    print(f"{'=' * 120}")

    # Show timing statistics for each section
    for section in sorted(all_sections):
        section_stats = []
        for results in results_list:
            if results.get("available") and "performance" in results:
                perf = results["performance"]
                timings = perf.get("timings", {})
                if section in timings:
                    section_stats.append(timings[section])

        if section_stats:
            # Calculate aggregate statistics across all results
            total_time = sum(stat.get("total_time", 0.0) for stat in section_stats)
            total_count = sum(stat.get("count", 0) for stat in section_stats)
            avg_time = (
                sum(stat.get("avg_time", 0.0) * stat.get("count", 0) for stat in section_stats)
                / total_count
                if total_count > 0
                else 0.0
            )
            min_time = min(stat.get("min_time", 0.0) for stat in section_stats)
            max_time = max(stat.get("max_time", 0.0) for stat in section_stats)

            print(f"\n{section.upper().replace('_', ' ')}:")
            print(f"  Total Time: {total_time:.3f}s")
            print(f"  Average Time: {avg_time:.3f}s")
            print(f"  Min Time: {min_time:.3f}s")
            print(f"  Max Time: {max_time:.3f}s")
            print(f"  Total Calls: {total_count}")


def main() -> int:
    """Run the timing benchmark."""
    start_time = time.time()
    parser = argparse.ArgumentParser(
        description="Performance Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python timing_benchmark.py\n"
            "  python timing_benchmark.py --backends uma,aimnet2\n"
        ),
    )
    parser.add_argument(
        "--backends",
        type=str,
        help="Comma-separated list of backends to test (default: all available ML backends)",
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
        "--output",
        type=str,
        help="Output file for results (default: timing_benchmark_results.json)",
    )
    args = parser.parse_args()

    setup_famex_logging(verbosity=args.verbose)
    logger.info("=" * 80)
    logger.info("FAMEX Timing Benchmark")
    logger.info("=" * 80)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    available_backends, err = _select_backends(requested, verbose=args.verbose)
    if not available_backends:
        logger.error("\n%s", err or "No available backends found")
        return 1

    device = args.device
    logger.info("Using device: %s", device or "auto-detect")
    output_file = args.output or "timing_benchmark_results.json"

    results_list = []
    for backend in available_backends:
        try:
            results_list.append(
                benchmark_backend(backend=backend, device=device, verbose=args.verbose)
            )
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error("\nUnexpected error with %s: %s", backend, e)
            results_list.append(
                {
                    "backend": backend,
                    "available": False,
                    "error": str(e),
                    "timings": {},
                    "optimization_results": {},
                    "frequency_results": {},
                },
            )

    print_summary(results_list)
    print_performance_summary(results_list)
    atomic_write_json(output_file, results_list)
    logger.info("\nCompleted successfully!")
    logger.info("Total time: %.1f seconds", time.time() - start_time)
    return 0


if __name__ == "__main__":
    sys.exit(main())

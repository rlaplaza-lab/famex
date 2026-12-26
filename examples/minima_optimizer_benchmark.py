#!/usr/bin/env python3
"""FAMEX Minima Optimizer Benchmark - Minima Optimization Comparison."""

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from famex import Explorer
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA, STANDARD_TEMPERATURE_K
from famex.backends.availability import (
    filter_available_backends,
    get_available_ml_backends,
    is_backend_available,
)
from famex.core.file_io import atomic_write_json, write_atoms_safely
from famex.optimizers.constants import max_atomic_force
from famex.utils.device import (
    normalize_device,
    resolve_backend_device,
)
from famex.utils.logging import get_famex_logger, setup_famex_logging

logger = get_famex_logger(__name__)
_VALID_OPTIMIZERS = ("lbfgs", "bfgs", "fire", "trust-krylov")
_PHASE_TIMING_KEYS = (
    "initialization",
    "structure_loading",
    "single_energy_first",
    "single_energy_second",
    "single_forces",
    "optimization",
    "frequency_analysis",
)


def _slug(value: Any, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_-") or fallback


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


def create_minima_structure() -> Atoms:
    """Create a structure for minima optimization using example files."""
    from ase.io import read

    return read(Path(__file__).resolve().parent / "example_files" / "A_C_A_B_A_C_reactant.xyz")


def benchmark_minima_optimizer(
    backend: str,
    optimizer: str,
    device: str | None = None,
    model_name: str | None = None,
    verbose: int = 1,
    calculate_frequencies: bool = True,
    save_optimized_structure: bool = False,
    structure_label: str | None = None,
) -> dict[str, Any]:
    """Benchmark minima optimizer (LBFGS, BFGS, FIRE, Trust-Krylov)."""
    base_backend, resolved_model = _split_backend_spec(backend, model_name)
    resolved_device = resolve_backend_device(base_backend, device)
    if verbose:
        logger.info("Using device: %s", resolved_device)

    results: dict[str, Any] = {
        "backend": backend,
        "optimizer": optimizer,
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
        if optimizer.lower() not in _VALID_OPTIMIZERS:
            results["error"] = (
                f"Optimizer {optimizer} not suitable for minima optimization. "
                f"Suitable: {', '.join(_VALID_OPTIMIZERS)}"
            )
            return results
        results["available"] = True
        structure = create_minima_structure()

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
        if save_optimized_structure and isinstance(optimized_atoms, Atoms):
            safe_label = _slug(structure_label or optimizer, "optimizer")
            safe_backend = _slug(base_backend, "backend")
            xyz_path = Path.cwd() / f"{safe_backend}_{safe_label}_min.xyz"
            write_atoms_safely(optimized_atoms, str(xyz_path))
            results["optimization_results"]["structure_file"] = str(xyz_path)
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
        logger.exception("benchmark_minima_optimizer failed for %s/%s", backend, optimizer)
        results["error"] = str(exc)
    return results


def print_frequency_analysis_summary(results_list: list[dict[str, Any]]) -> None:
    """Print a detailed frequency analysis summary for minima optimization."""
    print(f"\n{'=' * 120}")
    print("MINIMA VALIDATION SUMMARY")
    print(f"{'=' * 120}")
    print(
        f"\n{'Backend':<12} {'Optimizer':<15} {'Imag. Freq':<12} {'Status':<15} {'Lowest 3 Freq (cm⁻¹)':<25}"
    )
    print("=" * 120)

    available_results = [
        r
        for r in results_list
        if r.get("available") and not r.get("error") and "frequency_results" in r
    ]
    failed_optimizers = []

    for results in available_results:
        freq_results = results["frequency_results"]
        minima_analysis = freq_results.get("minima_analysis") or {}
        n_imag = freq_results.get(
            "n_significant_imaginary_frequencies",
            minima_analysis.get(
                "n_significant_imaginary_frequencies",
                freq_results.get("n_imaginary_frequencies", 0),
            ),
        )
        is_valid = freq_results.get("is_valid_result", False)
        method_used = freq_results.get("method_used", "unknown")

        backend = results.get("backend", "unknown")
        optimizer = results.get("optimizer", "unknown")

        all_freqs = freq_results.get("frequencies", [])

        if all_freqs:
            filtered_freqs = [float(f) for f in all_freqs if abs(float(f)) > 10.0]
            if not filtered_freqs:
                filtered_freqs = [float(f) for f in all_freqs]
            frequencies = sorted(filtered_freqs)
        else:
            frequencies = []

        if len(frequencies) >= 3:
            freq_str = f"[{frequencies[0]:.1f}, {frequencies[1]:.1f}, {frequencies[2]:.1f}]"
        elif len(frequencies) > 0:
            freq_str = f"[{', '.join(f'{f:.1f}' for f in frequencies)}]"
        elif method_used == "not_calculated":
            freq_str = "Skipped"
        else:
            freq_str = "N/A"

        if is_valid and n_imag == 0:
            status = "✅ Valid Min"
        elif n_imag > 0:
            status = f"❌ {n_imag} imag"
            failed_optimizers.append((backend, optimizer, f"{n_imag} imaginary frequencies"))
        else:
            status = "❌ Invalid"

        print(f"{backend:<12} {optimizer:<15} {n_imag:<12} {status:<15} {freq_str:<25}")

    if available_results:
        valid_count = sum(
            1 for r in available_results if r["frequency_results"].get("is_valid_result", False)
        )
        total_count = len(available_results)
        success_rate = (valid_count / total_count * 100) if total_count > 0 else 0

        print(f"\n{'=' * 120}")
        print(
            f"SUMMARY: {valid_count}/{total_count} optimizations found valid minima ({success_rate:.1f}% success rate)"
        )

        if failed_optimizers:
            print(f"\n⚠️  WARNING: {len(failed_optimizers)} optimizer(s) showed imaginary modes:")
            for backend, optimizer, reason in failed_optimizers:
                print(f"   - {backend}/{optimizer}: {reason}")


def print_optimizer_summary(results_list: list[dict[str, Any]]) -> None:
    """Print a summary table focused on minima optimizer comparison."""
    print(f"\n{'=' * 120}")
    print("MINIMA OPTIMIZER COMPARISON")
    print(f"{'=' * 120}")
    print(
        f"\n{'Backend':<12} {'Optimizer':<15} {'Status':<8} {'Total Time':<12} {'Opt Steps':<10} "
        f"{'Time/Step':<12} {'Final Energy':<15} {'Max Force':<12} {'Valid':<8}"
    )
    print("=" * 120)

    for results in results_list:
        if results.get("available") and not results.get("error"):
            timings = results["timings"]
            opt_results = results.get("optimization_results", {})
            freq_results = results.get("frequency_results", {})
            steps_taken = opt_results.get("steps_taken", 0)
            time_per_step = timings.get("avg_time_per_step") or 0.0
            backend = results.get("backend", "unknown")
            optimizer = results.get("optimizer", "unknown")
            converged = opt_results.get("converged", False)
            final_energy = opt_results.get("final_energy", None)
            max_force = opt_results.get("max_force", None)
            is_valid = freq_results.get("is_valid_result", False)

            # Handle None values for formatting
            steps_str = str(steps_taken) if steps_taken is not None else "N/A"
            energy_str = f"{final_energy:.6f}" if final_energy is not None else "N/A"
            force_str = f"{max_force:.6f}" if max_force is not None else "N/A"
            valid_str = "✅" if is_valid else "❌"
            status = "✅" if converged else "❌"

            print(
                f"{backend:<12} {optimizer:<15} {status:<8} {timings.get('total', 0):<12.3f} {steps_str:<10} "
                f"{time_per_step:<12.6f} {energy_str:<15} {force_str:<12} {valid_str:<8}"
            )

        else:
            backend = results.get("backend", "unknown")
            optimizer = results.get("optimizer", "unknown")
            status = "❌"
            print(
                f"{backend:<12} {optimizer:<15} {status:<8} {'N/A':<12} {'N/A':<10} "
                f"{'N/A':<12} {'N/A':<15} {'N/A':<12} {'N/A':<8}"
            )

    # Optimizer performance analysis
    available_results = [r for r in results_list if r.get("available") and not r.get("error")]
    if available_results:
        # Group by optimizer
        optimizer_groups = {}
        for result in available_results:
            opt_name = result.get("optimizer", "unknown")
            if opt_name not in optimizer_groups:
                optimizer_groups[opt_name] = []
            optimizer_groups[opt_name].append(result)

        print(f"\n{'=' * 120}")
        print("OPTIMIZER PERFORMANCE ANALYSIS")
        print(f"{'=' * 120}")

        for opt_name, opt_results in optimizer_groups.items():
            # Calculate statistics - filter out None values
            steps_list = [
                r["optimization_results"].get("steps_taken", 0)
                for r in opt_results
                if r["optimization_results"].get("steps_taken") is not None
            ]
            time_per_step_list = [
                r["timings"].get("avg_time_per_step", 0)
                for r in opt_results
                if r["timings"].get("avg_time_per_step") is not None
            ]
            total_time_list = [
                r["timings"].get("optimization", 0)
                for r in opt_results
                if r["timings"].get("optimization") is not None
            ]
            converged_list = [
                r["optimization_results"].get("converged", False) for r in opt_results
            ]

            print(f"\n{opt_name.upper()} OPTIMIZER:")
            print(f"  Total Tests: {len(opt_results)}")
            print(
                f"  Success Rate: {sum(converged_list)}/{len(converged_list)} ({sum(converged_list) / len(converged_list) * 100:.1f}%)"
            )

            if steps_list:
                avg_steps = sum(steps_list) / len(steps_list)
                min_steps = min(steps_list)
                max_steps = max(steps_list)
                print(f"  Average Steps: {avg_steps:.1f} (min: {min_steps}, max: {max_steps})")

            if time_per_step_list:
                avg_time_per_step = sum(time_per_step_list) / len(time_per_step_list)
                min_time_per_step = min(time_per_step_list)
                max_time_per_step = max(time_per_step_list)
                print(
                    f"  Average Time/Step: {avg_time_per_step:.6f}s (min: {min_time_per_step:.6f}s, max: {max_time_per_step:.6f}s)"
                )

            if total_time_list:
                avg_total_time = sum(total_time_list) / len(total_time_list)
                min_total_time = min(total_time_list)
                max_total_time = max(total_time_list)
                print(
                    f"  Average Total Time: {avg_total_time:.3f}s (min: {min_total_time:.3f}s, max: {max_total_time:.3f}s)"
                )


def main() -> int:
    """Run the minima optimizer comparison benchmark."""
    start_time = time.time()
    parser = argparse.ArgumentParser(
        description="Minima Optimization Comparison",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python minima_optimizer_benchmark.py\n"
            "  python minima_optimizer_benchmark.py --backends uma,aimnet2\n"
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
        help="Output file for results (default: minima_optimizer_benchmark_results.json)",
    )
    parser.add_argument(
        "--optimizers",
        type=str,
        help="Comma-separated list of optimizers to benchmark (default: lbfgs,bfgs,fire,trust-krylov)",
    )
    parser.add_argument(
        "--skip-slow-optimizers",
        action="store_true",
        help="Skip known slow optimizers (e.g., bfgs) to speed up testing",
    )
    parser.add_argument(
        "--freq",
        action="store_true",
        default=True,
        help="Perform frequency analysis to validate minima (default: True). Use --no-freq to disable.",
    )
    parser.add_argument(
        "--no-freq",
        dest="freq",
        action="store_false",
        help="Skip frequency analysis (faster but no minima validation)",
    )
    parser.add_argument(
        "--save-xyz",
        action="store_true",
        help="Save optimized structures as XYZ files in the current directory",
    )

    args = parser.parse_args()
    setup_famex_logging(verbosity=args.verbose)
    logger.info("=" * 80)
    logger.info("FAMEX Minima Optimizer Benchmark")
    logger.info("=" * 80)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    available_backends, err = _select_backends(requested, verbose=args.verbose)
    if not available_backends:
        logger.error("\n%s", err or "No available backends found")
        return 1

    if args.optimizers:
        requested_optimizers = [o.strip().lower() for o in args.optimizers.split(",")]
        minima_optimizers = [opt for opt in requested_optimizers if opt in _VALID_OPTIMIZERS]
        invalid_opts = [opt for opt in requested_optimizers if opt not in _VALID_OPTIMIZERS]
        if invalid_opts:
            logger.warning(
                "\nInvalid optimizers ignored: %s. Valid options: %s",
                ", ".join(invalid_opts),
                ", ".join(_VALID_OPTIMIZERS),
            )
    else:
        minima_optimizers = list(_VALID_OPTIMIZERS)

    slow_optimizers = {"bfgs"}
    if args.skip_slow_optimizers:
        minima_optimizers = [opt for opt in minima_optimizers if opt not in slow_optimizers]
        if minima_optimizers:
            logger.warning("\nSkipping slow optimizers: %s", ", ".join(slow_optimizers))

    if not minima_optimizers:
        logger.error("\nNo valid minima optimizers specified!")
        return 1

    device = args.device
    logger.info("Using device: %s", device or "auto-detect")
    output_file = args.output or "minima_optimizer_benchmark_results.json"

    results_list = []
    total_tests = len(available_backends) * len(minima_optimizers)
    current_test = 0
    interrupted = False
    for backend in available_backends:
        if interrupted:
            break
        for optimizer in minima_optimizers:
            current_test += 1
            print(f"\n[{current_test}/{total_tests}] Testing {backend}/{optimizer}...", flush=True)
            try:
                results = benchmark_minima_optimizer(
                    backend=backend,
                    optimizer=optimizer,
                    device=device,
                    verbose=args.verbose,
                    calculate_frequencies=args.freq,
                    save_optimized_structure=args.save_xyz,
                    structure_label=optimizer,
                )
                results_list.append(results)
                print(
                    f"  {'✓ Completed' if results.get('available', False) else '✗ Failed'} {backend}/{optimizer}",
                    flush=True,
                )
            except KeyboardInterrupt:
                print("\nInterrupted by user", flush=True)
                interrupted = True
                break
            except Exception as e:
                print(f"  ✗ Error {backend}/{optimizer}: {e}", flush=True)
                results_list.append(
                    {
                        "backend": backend,
                        "optimizer": optimizer,
                        "device": device,
                        "test_ts": False,
                        "available": False,
                        "error": str(e),
                        "timings": {},
                        "optimization_results": {},
                        "frequency_results": {},
                    },
                )

    print_frequency_analysis_summary(results_list)
    print_optimizer_summary(results_list)
    atomic_write_json(output_file, results_list)
    logger.info("\nCompleted successfully!")
    logger.info("Total time: %.1f seconds", time.time() - start_time)
    return 0


if __name__ == "__main__":
    sys.exit(main())

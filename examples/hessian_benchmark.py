#!/usr/bin/env python3
"""Compare finite-difference Hessian schemes, backend analytical methods, and adaptive step sizes."""

import argparse
import sys
import time
from typing import Any

import numpy as np
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import EnergyBasedHessianCalculator, HessianCalculator
from famex.analysis.noise_estimation import estimate_force_noise, estimate_optimal_delta
from famex.backends.availability import (
    filter_available_backends,
    get_available_ml_backends,
    is_backend_available,
)
from famex.backends.registry import create_calculator
from famex.core.file_io import atomic_write_json
from famex.utils.device import (
    normalize_device,
    resolve_backend_device,
)
from famex.utils.hessian_ops import frequencies_from_hessian
from famex.utils.logging import get_famex_logger, setup_famex_logging

logger = get_famex_logger(__name__)


def _create_water_molecule() -> Atoms:
    return Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.24, 0.93, 0.0]])


def _create_methane_molecule() -> Atoms:
    return Atoms(
        "CHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.09, 0.0, 0.0],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89],
            [-0.36, -0.51, -0.89],
        ],
    )


def _select_backends(
    requested: list[str] | None, *, preferred: list[str] | None = None, verbose: int = 1
) -> tuple[list[str], str | None]:
    available = get_available_ml_backends()
    if not available:
        return [], "No ML backends are installed (e.g. 'pip install famex[uma]')."
    if not requested:
        return [next((b for b in (preferred or ()) if b in available), available[0])], None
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


def _get_calculator_for_backend(
    backend: str, device: str | None = None, *, needs_hessian: bool = True
) -> Any:
    base, _, model = backend.strip().partition(":")
    base = base.strip()
    if not is_backend_available(base):
        raise RuntimeError(f"Backend '{base}' is not available")
    return create_calculator(
        backend=base,
        model_name=model.strip() or None,
        device=resolve_backend_device(base, device),
        default_charge=0,
        default_spin=1,
        needs_hessian=needs_hessian,
    )


class HarmonicCalculator:
    """Mock calculator for harmonic potential: E = 0.5 * k * Σr²."""

    def __init__(self, k: float = 1.0) -> None:
        """Initialize with force constant k."""
        self.k = k

    def get_forces(self, atoms) -> np.ndarray:
        """Compute harmonic forces: F = -k * r."""
        return -self.k * atoms.positions

    def get_potential_energy(self, atoms) -> float:
        """Compute harmonic potential energy: E = 0.5 * k * Σr²."""
        return 0.5 * self.k * np.sum(atoms.positions**2)

    def get_hessian(self, atoms) -> np.ndarray:
        """Compute analytical harmonic Hessian: H = k * I."""
        n_atoms = len(atoms)
        return self.k * np.eye(3 * n_atoms)


def compute_finite_difference_hessian(
    atoms: Atoms,
    delta: float = 0.01,
) -> np.ndarray:
    """Compute Hessian using finite differences."""
    hessian_calc = HessianCalculator(
        atoms=atoms,
        calculator=atoms.calc,
        delta=delta,
        method="central",
        verbose=0,
    )
    return hessian_calc.calculate_numerical_hessian()


def compute_metrics(
    analytical: np.ndarray,
    reference: np.ndarray,
    verbose: bool = False,
) -> dict[str, float]:
    """Compute comparison metrics between analytical and reference Hessians."""
    diff = analytical - reference
    abs_diff = np.abs(diff)
    rel_diff = abs_diff / (np.abs(reference) + 1e-10)

    metrics = {
        "max_absolute_error": np.max(abs_diff),
        "mean_absolute_error": np.mean(abs_diff),
        "rms_error": np.sqrt(np.mean(diff**2)),
        "max_relative_error": np.max(rel_diff),
        "mean_relative_error": np.mean(rel_diff),
        "elements_within_1e-2": np.sum(abs_diff <= 0.01),
        "elements_within_1e-3": np.sum(abs_diff <= 0.001),
        "total_elements": diff.size,
        "symmetry_error": np.max(np.abs(analytical - analytical.T)),
    }

    if verbose:
        print(f"  Max absolute error: {metrics['max_absolute_error']:.6f} eV/Å²")
        print(f"  Mean absolute error: {metrics['mean_absolute_error']:.6f} eV/Å²")
        print(f"  RMS error: {metrics['rms_error']:.6f} eV/Å²")
        print(f"  Max relative error: {metrics['max_relative_error']:.6e}")
        print(f"  Symmetry error: {metrics['symmetry_error']:.6e} eV/Å²")

    return metrics


def _free_tr_dof(n_atoms: int, positions: np.ndarray | None = None) -> int:
    if n_atoms <= 1:
        return max(0, 3 * n_atoms)
    if n_atoms == 2:
        return 5
    if positions is not None and len(positions) == n_atoms:
        centered = np.asarray(positions, dtype=float) - np.mean(positions, axis=0)
        singular_vals = np.linalg.svd(centered, compute_uv=False)
        if len(singular_vals) >= 2 and float(singular_vals[1]) < 1e-3:
            return 5
    return 6


def analyze_frequencies(
    hessian: np.ndarray,
    atoms: Atoms,
) -> dict[str, float]:
    """Analyze frequencies from Hessian."""
    frequencies, _modes = frequencies_from_hessian(hessian, atoms, project_tr=False)

    # Drop the nfree translational/rotational modes closest to 0.0 cm^-1 so imaginary TS
    # modes and linear molecules are preserved rather than sliced off by index.
    nfree = min(_free_tr_dof(len(atoms), positions=atoms.get_positions()), len(frequencies))
    keep_idx = np.sort(np.argsort(np.abs(frequencies))[nfree:])
    vib_freqs = frequencies[keep_idx]

    if vib_freqs.size == 0:
        return {
            "n_negative_frequencies": 0,
            "n_small_negative": 0,
            "min_frequency": 0.0,
            "max_frequency": 0.0,
            "mean_abs_frequency": 0.0,
        }

    stats = {
        "n_negative_frequencies": np.sum(vib_freqs < 0),
        "n_small_negative": np.sum((vib_freqs < 0) & (vib_freqs > -50)),
        "min_frequency": np.min(vib_freqs),
        "max_frequency": np.max(vib_freqs),
        "mean_abs_frequency": np.mean(np.abs(vib_freqs)),
    }

    return stats


def compare_backend_methods(
    atoms: Atoms,
    verbose: bool = True,
) -> dict[str, dict]:
    """Compare all Hessian computation methods for a backend."""
    if not hasattr(atoms.calc, "get_hessian"):
        raise ValueError("Calculator does not support analytical Hessian")

    if verbose:
        print(f"Comparing Hessian methods for {len(atoms)} atoms")
        print("=" * 80)

    # Ensure omol task invariants are set to avoid backend defaults/warnings
    if "charge" not in atoms.info:
        atoms.info["charge"] = 0
    if "spin" not in atoms.info:
        atoms.info["spin"] = 1

    # Test finite difference convergence first
    if verbose:
        print("\nStep 1: Testing finite difference convergence...")
    step_sizes = [0.05, 0.01, 0.005, 0.001]
    if len(atoms) > 20:
        step_sizes = [0.05, 0.01]  # keep short for big molecules
    fd_results = {}
    for delta in step_sizes:
        if verbose:
            print(f"\n  Computing FD Hessian with delta={delta} Å...")
        start = time.perf_counter()
        fd_hessian = compute_finite_difference_hessian(atoms, delta=delta)
        fd_time = time.perf_counter() - start
        fd_results[delta] = {"hessian": fd_hessian, "time": fd_time}
        if verbose:
            print(f"    Time: {fd_time:.3f} s")

    # Test Richardson extrapolation
    if 0.01 in step_sizes and 0.005 in step_sizes:
        if verbose:
            print("\n  Computing Richardson extrapolation (delta=0.01, delta2=0.005)...")
        start = time.perf_counter()
        H_richardson = HessianCalculator(
            atoms, atoms.calc, delta=0.01, method="central", richardson=True, verbose=0
        ).calculate_numerical_hessian()
        richardson_time = time.perf_counter() - start
        fd_results["richardson"] = {"hessian": H_richardson, "time": richardson_time}
        if verbose:
            print(f"    Time: {richardson_time:.3f} s")

    # Use smallest step as reference
    reference_delta = step_sizes[-1]
    reference_hessian = fd_results[reference_delta]["hessian"]

    if verbose:
        print(f"\n  Using FD(delta={reference_delta}) as reference")

    results: dict[str, dict[str, Any]] = {}
    method_name = "analytical"
    if verbose:
        print(f"\n{method_name}:")
        print("-" * 80)

    start = time.perf_counter()
    try:
        analytical_hessian = atoms.calc.get_hessian(atoms)
        analytical_time = time.perf_counter() - start
    except Exception as e:
        if verbose:
            print(f"  ERROR: {e}")
        results[method_name] = {"error": str(e)}
        return results

    metrics = compute_metrics(analytical_hessian, reference_hessian, verbose=verbose)
    richardson_metrics = (
        compute_metrics(analytical_hessian, fd_results["richardson"]["hessian"], verbose=False)
        if "richardson" in fd_results
        else None
    )
    freq_stats = analyze_frequencies(analytical_hessian, atoms)
    speedup = (
        fd_results[reference_delta]["time"] / analytical_time if analytical_time > 0.0 else 0.0
    )
    results[method_name] = {
        "metrics": metrics,
        "richardson_metrics": richardson_metrics,
        "freq_stats": freq_stats,
        "time": analytical_time,
        "speedup_vs_fd": speedup,
    }
    if verbose:
        print(f"\n  Timing: {analytical_time:.3f} s (speedup vs FD: {speedup:.2f}x)")

    return results


# ============================================================================
# Benchmark functions
# ============================================================================


def benchmark_fd_schemes(atoms: Atoms, delta: float = 0.05) -> dict[str, dict[str, Any]]:
    """Benchmark finite difference Hessian schemes."""
    calc = HarmonicCalculator(k=1.0)
    hessian_analytical = calc.get_hessian(atoms)

    results = {}

    # Test all FD schemes
    schemes = [
        ("3-point central", "central", False, False),
        ("5-point central", "5point", False, False),
        ("7-point central", "7point", False, False),
        ("3-point + Richardson", "central", True, False),
        ("5-point + Richardson", "5point", True, False),
        ("7-point + Richardson", "7point", True, False),
        ("Adaptive 5-point + Richardson", "5point", True, True),
    ]

    for scheme_name, method, richardson, adaptive in schemes:
        start_time = time.perf_counter()
        try:
            hc = HessianCalculator(
                atoms,
                calc,
                delta=delta,
                method=method,
                richardson=richardson,
                adaptive_delta=adaptive,
                max_iterations=3,
                verbose=0,
            )
            hessian = hc.calculate_numerical_hessian()
            elapsed = time.perf_counter() - start_time
            error = np.max(np.abs(hessian - hessian_analytical))
            results[scheme_name] = {
                "max_error": float(error),
                "time": elapsed,
                "success": True,
            }
        except Exception as e:
            results[scheme_name] = {
                "max_error": float("inf"),
                "time": time.perf_counter() - start_time,
                "success": False,
                "error": str(e),
            }

    # Energy-based FD
    start_time = time.perf_counter()
    try:
        ebc = EnergyBasedHessianCalculator(atoms, calc, delta=delta, verbose=0)
        hessian_energy = ebc.calculate_energy_hessian()
        elapsed = time.perf_counter() - start_time
        error = np.max(np.abs(hessian_energy - hessian_analytical))
        results["Energy-based FD"] = {
            "max_error": float(error),
            "time": elapsed,
            "success": True,
        }
    except Exception as e:
        results["Energy-based FD"] = {
            "max_error": float("inf"),
            "time": time.perf_counter() - start_time,
            "success": False,
            "error": str(e),
        }

    return results


def benchmark_adaptive_features(atoms: Atoms, calc, verbose: bool = False) -> dict[str, Any]:
    """Benchmark adaptive Hessian features."""
    results = {}

    # Autoselect Hessian method
    if verbose:
        print("\nTesting autoselect method...")
    start_time = time.perf_counter()
    try:
        freq_analysis = FrequencyAnalysis(atoms, calc, verbose=0)
        hessian = freq_analysis.require_hessian(method="autoselect")
        elapsed = time.perf_counter() - start_time
        symmetry_error = np.max(np.abs(hessian - hessian.T))
        results["autoselect"] = {
            "success": True,
            "time": elapsed,
            "symmetry_error": float(symmetry_error),
        }
    except Exception as e:
        results["autoselect"] = {"success": False, "error": str(e)}

    # Adaptive delta
    if verbose:
        print("\nTesting adaptive delta selection...")
    try:
        hc_fixed = HessianCalculator(atoms, calc, delta=0.01, adaptive_delta=False, verbose=0)
        hessian_fixed = hc_fixed.calculate_numerical_hessian()
        asymmetry_fixed = np.max(np.abs(hessian_fixed - hessian_fixed.T))

        hc_adaptive = HessianCalculator(
            atoms, calc, delta=0.01, adaptive_delta=True, max_iterations=3, verbose=0
        )
        hessian_adaptive = hc_adaptive.calculate_numerical_hessian()
        asymmetry_adaptive = np.max(np.abs(hessian_adaptive - hessian_adaptive.T))

        results["adaptive_delta"] = {
            "success": True,
            "fixed_asymmetry": float(asymmetry_fixed),
            "adaptive_asymmetry": float(asymmetry_adaptive),
            "improvement": float(asymmetry_fixed / asymmetry_adaptive)
            if asymmetry_adaptive > 0
            else 0.0,
        }
    except Exception as e:
        results["adaptive_delta"] = {"success": False, "error": str(e)}

    # Noise estimation
    if verbose:
        print("\nTesting noise estimation...")
    try:
        force_noise = estimate_force_noise(atoms, calc, n_samples=5)
        optimal_delta, expected_noise = estimate_optimal_delta(
            atoms, calc, delta_range=(0.001, 0.05), max_iterations=3, verbose=0
        )
        results["noise_estimation"] = {
            "success": True,
            "force_noise": float(force_noise),
            "optimal_delta": float(optimal_delta),
            "expected_noise": float(expected_noise),
        }
    except Exception as e:
        results["noise_estimation"] = {"success": False, "error": str(e)}

    return results


# ============================================================================
# Summary printing functions
# ============================================================================


def print_fd_scheme_summary(results_list: list[dict[str, Any]]) -> None:
    """Print summary table for FD scheme comparison."""
    print(f"\n{'=' * 120}")
    print("FINITE DIFFERENCE SCHEME COMPARISON")
    print(f"{'=' * 120}")

    # Collect all FD results
    fd_results = {}
    for result in results_list:
        if "fd_schemes" in result:
            for scheme, data in result["fd_schemes"].items():
                if scheme not in fd_results:
                    fd_results[scheme] = []
                fd_results[scheme].append(data)

    if not fd_results:
        print("No FD scheme results available.")
        return

    print(f"\n{'Method':<35} {'Max Error':<15} {'Time (s)':<15} {'Status':<10}")
    print("=" * 120)

    for scheme_name in sorted(fd_results.keys()):
        all_data = fd_results[scheme_name]
        successful = [d for d in all_data if d.get("success", False)]
        if successful:
            avg_error = np.mean([d["max_error"] for d in successful])
            avg_time = np.mean([d["time"] for d in successful])
            status = "✅"
        else:
            avg_error = float("inf")
            avg_time = 0.0
            status = "❌"

        error_str = f"{avg_error:.2e}" if avg_error != float("inf") else "N/A"
        time_str = f"{avg_time:.6f}" if avg_time > 0 else "N/A"
        print(f"{scheme_name:<35} {error_str:<15} {time_str:<15} {status:<10}")


def print_backend_method_summary(results_list: list[dict[str, Any]]) -> None:
    """Print summary table for backend method comparison."""
    print(f"\n{'=' * 120}")
    print("BACKEND METHOD COMPARISON")
    print(f"{'=' * 120}")

    # Collect all backend results
    backend_results = {}
    for result in results_list:
        if "backend_methods" in result:
            backend = result.get("backend", "unknown")
            molecule = result.get("molecule", "unknown")
            key = f"{backend}/{molecule}"
            if key not in backend_results:
                backend_results[key] = {}
            backend_results[key].update(result["backend_methods"])

    if not backend_results:
        print("No backend method results available.")
        return

    print(
        f"\n{'Backend/Molecule':<25} {'Method':<30} {'RMS Error':<15} {'Time (s)':<15} {'Status':<10}"
    )
    print("=" * 120)

    for key, methods in backend_results.items():
        for method_name, method_data in sorted(methods.items()):
            if "error" in method_data:
                status = "❌"
                rms_error = "N/A"
                time_val = "N/A"
            else:
                status = "✅"
                rms_error = f"{method_data['metrics']['rms_error']:.6f}"
                time_val = f"{method_data['time']:.3f}"

            print(f"{key:<25} {method_name:<30} {rms_error:<15} {time_val:<15} {status:<10}")


def print_recommendations(results_list: list[dict[str, Any]]) -> None:
    """Print recommendations based on benchmark results."""
    print(f"\n{'=' * 120}")
    print("RECOMMENDATIONS")
    print(f"{'=' * 120}")

    # FD scheme recommendations
    fd_results = {}
    for result in results_list:
        if "fd_schemes" in result:
            for scheme, data in result["fd_schemes"].items():
                if data.get("success", False):
                    if scheme not in fd_results:
                        fd_results[scheme] = []
                    fd_results[scheme].append(data["max_error"])

    if fd_results:
        best_fd = min(fd_results.keys(), key=lambda k: np.mean(fd_results[k]))
        print(f"\n★ Best FD Scheme: {best_fd}")
        print(f"  Average error: {np.mean(fd_results[best_fd]):.2e} eV/Å²")

    # Backend method recommendations
    backend_methods = {}
    for result in results_list:
        if "backend_methods" in result:
            backend = result.get("backend", "unknown")
            for method_name, method_data in result["backend_methods"].items():
                if "error" not in method_data:
                    key = f"{backend}/{method_name}"
                    if key not in backend_methods:
                        backend_methods[key] = []
                    backend_methods[key].append(method_data["metrics"]["rms_error"])

    if backend_methods:
        best_backend_method = min(backend_methods.keys(), key=lambda k: np.mean(backend_methods[k]))
        avg_rms = np.mean(backend_methods[best_backend_method])
        print(f"\n★ Best Backend Method: {best_backend_method}")
        print(f"  Average RMS error: {avg_rms:.6f} eV/Å²")


# ============================================================================
# Main benchmark function
# ============================================================================


def benchmark_hessian(
    backend: str | None = None,
    molecule: str = "water",
    mode: str = "both",
    device: str | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run Hessian benchmark for a specific backend and molecule."""
    result = {
        "backend": backend,
        "molecule": molecule,
        "mode": mode,
        "available": False,
        "error": None,
        "fd_schemes": {},
        "backend_methods": {},
        "adaptive_features": {},
    }

    try:
        # Create test molecule
        if molecule == "water":
            atoms = _create_water_molecule()
        elif molecule == "methane":
            atoms = _create_methane_molecule()
        else:
            raise ValueError(f"Unknown molecule: {molecule}")

        # FD scheme comparison (if mode is 'fd' or 'both')
        if mode in ["fd", "both"]:
            if verbose:
                print(f"\nBenchmarking FD schemes for {molecule}...")
            result["fd_schemes"] = benchmark_fd_schemes(atoms, delta=0.05)
            result["available"] = True

        # Backend method comparison (if mode is 'backend' or 'both' and backend is available)
        if mode in ["backend", "both"] and backend:
            calc = _get_calculator_for_backend(backend, device=device, needs_hessian=True)
            calc.ensure_loaded()
            atoms.calc = calc

            if verbose:
                print(f"\nBenchmarking backend methods for {backend}/{molecule}...")
            result["backend_methods"] = compare_backend_methods(atoms, verbose=verbose)

            # Adaptive features
            if verbose:
                print(f"\nBenchmarking adaptive features for {backend}/{molecule}...")
            result["adaptive_features"] = benchmark_adaptive_features(atoms, calc, verbose=verbose)

            result["available"] = True

    except Exception as e:
        result["error"] = str(e)
        if verbose:
            import traceback

            traceback.print_exc()

    return result


# ============================================================================
# Main entry point
# ============================================================================


def main() -> int:
    """Run the Hessian benchmark."""
    start_time = time.time()

    parser = argparse.ArgumentParser(
        description="Hessian Method Comparison and Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python hessian_benchmark.py\n"
            "  python hessian_benchmark.py --backends uma,aimnet2\n"
            "  python hessian_benchmark.py --quick\n"
        ),
    )
    parser.add_argument(
        "--backends",
        type=str,
        help="Comma-separated list of backends to test (default: uma if available, else first available ML backend)",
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
        help="Output file for results (default: hessian_benchmark_results.json)",
    )
    parser.add_argument(
        "--mode",
        choices=["fd", "backend", "both"],
        default="both",
        help="Comparison mode: fd (finite difference schemes only), backend (backend methods only), both (default)",
    )
    parser.add_argument(
        "--molecules",
        type=str,
        help="Comma-separated list of molecules to test (default: water,methane)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test with water molecule only",
    )

    args = parser.parse_args()
    setup_famex_logging(verbosity=args.verbose)
    logger.info("=" * 80)
    logger.info("FAMEX Hessian Benchmark")
    logger.info("=" * 80)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    selected_backends, err = _select_backends(requested, preferred=["uma"], verbose=args.verbose)
    if requested and not selected_backends:
        logger.error("\n%s", err or "Requested backend(s) unavailable")
        return 1

    device = args.device
    logger.info("Using device: %s", device or "auto-detect")

    if args.quick:
        molecules = ["water"]
    elif args.molecules:
        molecules = [m.strip() for m in args.molecules.split(",")]
    else:
        molecules = ["water", "methane"]

    logger.info("\nConfiguration:")
    for key, value in {
        "Backends": ", ".join(selected_backends) if selected_backends else "none (FD only)",
        "Device": device or "auto-detect",
        "Mode": args.mode,
        "Molecules": ", ".join(molecules),
        "Verbose": args.verbose,
    }.items():
        logger.info("  %s: %s", key, value)

    results_list = []
    n_fd_runs = len(molecules) if args.mode in ["fd", "both"] else 0
    n_backend_runs = (
        len(molecules) * len(selected_backends) if args.mode in ["backend", "both"] else 0
    )
    total_tests = n_fd_runs + n_backend_runs
    current_test = 0

    try:
        if args.mode in ["fd", "both"]:
            for molecule in molecules:
                current_test += 1
                if args.verbose >= 1:
                    print(f"\n[{current_test}/{total_tests}] Testing FD schemes for {molecule}...")
                results_list.append(
                    benchmark_hessian(
                        backend=None,
                        molecule=molecule,
                        mode="fd",
                        device=device,
                        verbose=args.verbose >= 2,
                    )
                )

        if args.mode in ["backend", "both"] and selected_backends:
            for active_backend in selected_backends:
                for molecule in molecules:
                    current_test += 1
                    if args.verbose >= 1:
                        print(
                            f"\n[{current_test}/{total_tests}] Testing {active_backend}/{molecule}..."
                        )
                    results_list.append(
                        benchmark_hessian(
                            backend=active_backend,
                            molecule=molecule,
                            mode="backend",
                            device=device,
                            verbose=args.verbose >= 2,
                        )
                    )

        if args.mode in ["fd", "both"]:
            print_fd_scheme_summary(results_list)
        if args.mode in ["backend", "both"]:
            print_backend_method_summary(results_list)
        print_recommendations(results_list)

        atomic_write_json(args.output or "hessian_benchmark_results.json", results_list)
        logger.info("\nCompleted successfully!")
        logger.info("Total time: %.1f seconds", time.time() - start_time)
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 1
    except Exception as e:
        logger.error("\nError: %s", e)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

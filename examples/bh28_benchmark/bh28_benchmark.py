#!/usr/bin/env python3
"""BH28 barrier-height benchmark (CCSDT(Q)/CBS references).

Usage:
    python bh28_benchmark.py [--quick|--quicker]
    python bh28_benchmark.py --backends uma,mace
    python bh28_benchmark.py --analyze

Transition states use ``--ts-optimizer`` (default ``SELLA``; also accepts ``rfo``).

Reference: A. Karton, J. Phys. Chem. A 2019, 123, 6720-6729
"""

import argparse
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from famex import Explorer
from famex.backends.availability import filter_available_backends, get_available_ml_backends
from famex.core.file_io import atomic_write_json
from famex.utils.device import normalize_device
from famex.utils.kabsch import kabsch_rmsd
from famex.utils.logging import setup_famex_logging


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


# Suppress verbose logging from dependencies early
logging.getLogger("jax").setLevel(logging.WARNING)
logging.getLogger("numexpr").setLevel(logging.WARNING)
logging.getLogger("ase").setLevel(logging.WARNING)

# Try to suppress JAX startup messages
os.environ["JAX_LOG_LEVEL"] = "ERROR"


@contextmanager
def suppress_verbose_output():
    """Context manager to capture and suppress verbose ASE/SELLA output."""
    # Capture stdout/stderr
    old_stdout, old_stderr = sys.stdout, sys.stderr
    stdout_buffer, stderr_buffer = StringIO(), StringIO()

    # Temporarily disable verbose logging
    old_level = logging.getLogger().getEffectiveLevel()
    logging.getLogger().setLevel(logging.ERROR)

    try:
        sys.stdout, sys.stderr = stdout_buffer, stderr_buffer
        yield
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        logging.getLogger().setLevel(old_level)


class BH28Benchmark:
    """Comprehensive benchmark suite for FAMEX on the BH28 database."""

    def __init__(
        self,
        dataset_dir: str = "bh28_dataset",
        output_dir: str = "benchmark_results",
        minima_optimizer: str = "LBFGS",
        ts_optimizer: str = "SELLA",
        device: str | None = None,
    ) -> None:
        """Initialize comprehensive benchmark."""
        # If dataset_dir is relative, try to resolve it relative to script location
        dataset_path = Path(dataset_dir)
        if not dataset_path.is_absolute():
            # Try relative to script directory first
            script_dir = Path(__file__).parent
            script_relative_path = script_dir / dataset_dir
            if script_relative_path.exists():
                dataset_path = script_relative_path
            # Otherwise use as-is (current working directory)

        self.dataset_dir = dataset_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.minima_optimizer = minima_optimizer
        self.ts_optimizer = ts_optimizer
        self.device = device

        if not self.dataset_dir.exists():
            msg = f"BH28 dataset directory not found: {self.dataset_dir}. Tried: {dataset_dir}"
            raise FileNotFoundError(msg)

        # Karton, J. Phys. Chem. A 2019, 123, 6720, Table S1.
        # Relativistic all-electron CCSDT(Q)/CBS barriers, stored in eV.
        ref_file = self.dataset_dir / "reference_barrier_heights.json"
        with open(ref_file) as f:
            self.reference_barriers = json.load(f)

        # Define bimolecular reactions (require multiple reactants)
        self.bimolecular_reactions = {
            # CADBH reactions - all involve small molecule + C2H4
            "CADBH_1": ["CADBH_1_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_2": ["CADBH_2_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_3": ["CADBH_3_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_4": ["CADBH_4_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_5": ["CADBH_5_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_6": ["CADBH_6_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_7": ["CADBH_7_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_8": ["CADBH_8_min.xyz", "CADBH_c2h4.xyz"],
            "CADBH_9": ["CADBH_9_min.xyz", "CADBH_c2h4.xyz"],
            # BHPERI_6 - Diels-Alder reaction
            "BHPERI_6": ["BHPERI_6_min.xyz", "CADBH_c2h4.xyz"],
        }

        # Quick subset for testing (representative reactions)
        self.quick_reactions = [
            "BHDIV_3",
            "PXBH_3",
            "CADBH_2",
            "CRBH_1",
            "PXBH_2",
            "BHPERI_2",
        ]

        # Quicker subset for very fast testing (single reaction)
        self.quicker_reactions = ["BHDIV_3"]

        # Results storage
        self.results = {}

    def load_structure(self, filename: str) -> Atoms:
        """Load molecular structure from XYZ file."""
        filepath = self.dataset_dir / filename
        if not filepath.exists():
            msg = f"Structure file not found: {filepath}"
            raise FileNotFoundError(msg)

        atoms = read(str(filepath))
        return atoms[0] if isinstance(atoms, list) else atoms

    def get_reactants(self, reaction_name: str) -> list[Atoms]:
        """Get all reactant structures for a reaction."""
        if reaction_name in self.bimolecular_reactions:
            # Bimolecular reaction - load multiple reactants
            reactant_files = self.bimolecular_reactions[reaction_name]
            return [self.load_structure(filename) for filename in reactant_files]
        # Unimolecular reaction - load single minimum structure
        min_file = f"{reaction_name}_min.xyz"
        return [self.load_structure(min_file)]

    def get_transition_state(self, reaction_name: str) -> Atoms:
        """Get transition state structure for a reaction."""
        ts_file = f"{reaction_name}_ts.xyz"
        return self.load_structure(ts_file)

    def optimize_structures(
        self,
        reactions: list[str],
        backends: list[str],
        backend_models: dict[str, str] | None = None,
    ) -> dict:
        """Optimize all structures (minima and TS) for given reactions and backends."""
        results = {}

        for raw_backend in backends:
            backend, inline_model = split_backend_spec(raw_backend)
            model_name = inline_model or (backend_models.get(backend) if backend_models else None)
            result_key = f"{backend}:{model_name}" if model_name else backend

            backend_results = {}

            try:
                for reaction in reactions:
                    reaction_data = {
                        "timings": {},
                        "optimization_results": {},
                        "frequency_results": {},
                    }

                    try:
                        # Load reactants (not timed - file I/O, not backend-dependent)
                        reactants = self.get_reactants(reaction)

                        # Store reaction metadata
                        reaction_data["reaction_metadata"] = {
                            "reaction_name": reaction,
                            "n_reactants": len(reactants),
                            "reactant_formulas": [r.get_chemical_formula() for r in reactants],
                            "reactant_n_atoms": [len(r) for r in reactants],
                            "total_reactant_atoms": sum(len(r) for r in reactants),
                        }

                        # 1. Optimize reactant minima
                        minima_start = time.perf_counter()
                        optimized_reactants = []
                        reactant_energies = []
                        minima_steps_total = 0
                        all_minima_converged = True
                        reactant_timings = []  # Per-reactant timings

                        for i, reactant in enumerate(reactants):
                            reactant_start = time.perf_counter()

                            # Calculator initialization timing
                            calc_init_start = time.perf_counter()
                            with suppress_verbose_output():
                                optimizer = Explorer(
                                    atoms=reactant,
                                    backend=backend,
                                    model_name=model_name,
                                    device=self.device,
                                    local_optimizer=self.minima_optimizer.lower(),
                                    target="minima",
                                    strategy="local",
                                    verbose=0,  # Suppress output for consistency with suppress_verbose_output
                                )
                            calc_init_time = time.perf_counter() - calc_init_start

                            # Optimization timing
                            opt_start = time.perf_counter()
                            with suppress_verbose_output():
                                result = optimizer.run(
                                    steps=500,
                                    fmax=0.01,
                                )
                            opt_time = time.perf_counter() - opt_start

                            optimized = result.get("optimized_atoms", reactant)
                            steps_taken = result.get("steps_taken", None)
                            reactant_converged = bool(result.get("converged", False))
                            all_minima_converged = all_minima_converged and reactant_converged

                            if steps_taken:
                                minima_steps_total += steps_taken

                            # Energy calculation timing
                            energy_start = time.perf_counter()
                            try:
                                energy_val = float(optimized.get_potential_energy())
                            except Exception:
                                # Attach calculator if missing and retry
                                optimizer._create_and_attach_calculator(optimized)
                                energy_val = float(optimized.get_potential_energy())
                            energy_time = time.perf_counter() - energy_start

                            optimized_reactants.append(optimized)
                            reactant_energies.append(energy_val)
                            reactant_total_time = time.perf_counter() - reactant_start

                            # Store per-reactant timing details
                            reactant_timings.append(
                                {
                                    "reactant_index": i,
                                    "formula": reactant.get_chemical_formula(),
                                    "n_atoms": len(reactant),
                                    "calculator_init": calc_init_time,
                                    "optimization": opt_time,
                                    "energy_calculation": energy_time,
                                    "steps": steps_taken,
                                    "total": reactant_total_time,
                                }
                            )

                        total_reactant_energy = sum(reactant_energies)
                        minima_time = time.perf_counter() - minima_start

                        # Calculate RMSDs for optimized reactants vs reference structures (not timed - geometry only)
                        reactant_rmsds = []
                        for ref_reactant, opt_reactant in zip(
                            reactants, optimized_reactants, strict=False
                        ):
                            try:
                                rmsd = kabsch_rmsd(
                                    ref_reactant.get_positions(), opt_reactant.get_positions()
                                )
                                reactant_rmsds.append(float(rmsd))
                            except Exception:
                                reactant_rmsds.append(None)

                        reaction_data["timings"]["minima_optimization"] = minima_time
                        reaction_data["timings"]["reactant_timings"] = reactant_timings
                        reaction_data["optimization_results"].update(
                            {
                                "minima_converged": all_minima_converged,
                                "minima_steps": minima_steps_total,
                                "total_reactant_energy": total_reactant_energy,
                                "reactant_energies": reactant_energies,
                                "reactant_rmsds": reactant_rmsds,
                            },
                        )

                        # 2. Optimize transition state
                        try:
                            # Load TS structure (not timed - file I/O, not backend-dependent)
                            ts_atoms = self.get_transition_state(reaction)

                            # Add TS metadata
                            if "reaction_metadata" in reaction_data:
                                reaction_data["reaction_metadata"].update(
                                    {
                                        "ts_formula": ts_atoms.get_chemical_formula(),
                                        "ts_n_atoms": len(ts_atoms),
                                    }
                                )

                            ts_start = time.perf_counter()

                            # TS calculator initialization timing
                            ts_calc_init_start = time.perf_counter()
                            with suppress_verbose_output():
                                ts_optimizer = Explorer(
                                    atoms=ts_atoms,
                                    backend=backend,
                                    model_name=model_name,
                                    device=self.device,
                                    local_optimizer=self.ts_optimizer.lower(),
                                    target="ts",
                                    strategy="local",
                                    verbose=0,  # Suppress output for consistency with suppress_verbose_output
                                )
                            ts_calc_init_time = time.perf_counter() - ts_calc_init_start

                            # TS optimization timing
                            ts_opt_start = time.perf_counter()
                            with suppress_verbose_output():
                                ts_result = ts_optimizer.run(
                                    steps=500,
                                    fmax=0.01,
                                )
                            ts_opt_time = time.perf_counter() - ts_opt_start

                            ts_time = time.perf_counter() - ts_start

                            ts_atoms_opt = ts_result.get("optimized_atoms", ts_atoms)
                            ts_steps = ts_result.get("steps_taken", None)
                            ts_conv = bool(ts_result.get("converged", False))

                            # TS energy calculation timing (backend-dependent)
                            ts_energy_start = time.perf_counter()
                            try:
                                ts_energy_val = float(ts_atoms_opt.get_potential_energy())
                            except Exception:
                                ts_optimizer._create_and_attach_calculator(ts_atoms_opt)
                                ts_energy_val = float(ts_atoms_opt.get_potential_energy())
                            ts_energy_time = time.perf_counter() - ts_energy_start

                            # Calculate RMSD for optimized TS vs reference TS (not timed - geometry only)
                            try:
                                ts_rmsd = kabsch_rmsd(
                                    ts_atoms.get_positions(), ts_atoms_opt.get_positions()
                                )
                                ts_rmsd = float(ts_rmsd)
                            except Exception:
                                ts_rmsd = None

                            reaction_data["timings"]["ts_optimization"] = ts_time
                            reaction_data["timings"]["ts_calculator_init"] = ts_calc_init_time
                            reaction_data["timings"]["ts_optimization_only"] = ts_opt_time
                            reaction_data["timings"]["ts_energy_calculation"] = ts_energy_time
                            reaction_data["timings"]["ts_details"] = {
                                "formula": ts_atoms.get_chemical_formula(),
                                "n_atoms": len(ts_atoms),
                                "calculator_init": ts_calc_init_time,
                                "optimization": ts_opt_time,
                                "energy_calculation": ts_energy_time,
                                "steps": ts_steps,
                                "total": ts_time,
                            }
                            reaction_data["optimization_results"].update(
                                {
                                    "ts_converged": ts_conv,
                                    "ts_steps": ts_steps,
                                    "ts_energy": ts_energy_val,
                                    "optimized_ts": ts_atoms_opt,
                                    "ts_rmsd": ts_rmsd,
                                },
                            )

                            # Frequency analysis to verify TS character
                            if ts_atoms_opt is not None and ts_conv:
                                freq_start = time.perf_counter()
                                try:
                                    # Hessian calculation timing
                                    hessian_start = time.perf_counter()
                                    with suppress_verbose_output():
                                        freq_results = ts_optimizer.calculate_frequencies(
                                            atoms=ts_atoms_opt,
                                            delta=0.01,
                                            method="auto",
                                            temperature=298.15,
                                            save_hessian=False,
                                        )
                                    hessian_time = time.perf_counter() - hessian_start
                                    freq_time = time.perf_counter() - freq_start
                                    reaction_data["timings"]["frequency_analysis"] = freq_time
                                    reaction_data["timings"]["hessian_calculation"] = hessian_time
                                    reaction_data["frequency_results"] = {
                                        "n_frequencies": len(freq_results["frequencies"]),
                                        "frequencies": freq_results["frequencies"][
                                            :10
                                        ],  # First 10 frequencies
                                        "zero_point_energy": freq_results["zero_point_energy"],
                                        "is_transition_state": freq_results["is_ts"],
                                        "method_used": freq_results["method_used"],
                                        "ts_analysis": freq_results.get("ts_analysis", {}),
                                    }
                                except Exception as e:
                                    reaction_data["timings"]["frequency_analysis"] = None
                                    reaction_data["frequency_results"] = {"error": str(e)}
                            else:
                                reaction_data["timings"]["frequency_analysis"] = None
                                reaction_data["frequency_results"] = {
                                    "skipped": "TS optimization failed",
                                }

                        except Exception as e:
                            reaction_data["optimization_results"].update(
                                {
                                    "ts_success": False,
                                    "ts_error": str(e),
                                },
                            )
                            reaction_data["timings"]["ts_optimization"] = None
                            reaction_data["timings"]["frequency_analysis"] = None
                            reaction_data["frequency_results"] = {
                                "skipped": "TS optimization failed",
                            }

                        # 3. Calculate barrier height from optimized structures (not timed - arithmetic only)
                        opt_results = reaction_data["optimization_results"]
                        if opt_results.get("ts_converged") and opt_results.get("minima_converged"):
                            barrier_height = (
                                opt_results["ts_energy"] - opt_results["total_reactant_energy"]
                            )
                            ref_barrier = self.reference_barriers[reaction]
                            error = barrier_height - ref_barrier
                            relative_error = (
                                (error / ref_barrier) * 100 if ref_barrier != 0 else float("inf")
                            )

                            reaction_data["optimization_results"].update(
                                {
                                    "barrier_height": barrier_height,
                                    "reference_barrier": ref_barrier,
                                    "absolute_error": error,
                                    "relative_error": relative_error,
                                    "barrier_success": True,
                                },
                            )

                        # Calculate total time (sum top-level phases only; avoid double-counting
                        # child timers like ts_calculator_init or hessian_calculation)
                        top_level_timing_keys = (
                            "minima_optimization",
                            "ts_optimization",
                            "ts_energy_calculation",
                            "frequency_analysis",
                        )
                        total_time = sum(
                            reaction_data["timings"][key]
                            for key in top_level_timing_keys
                            if isinstance(reaction_data["timings"].get(key), int | float)
                        )
                        reaction_data["timings"]["total"] = total_time
                        reaction_data["success"] = True

                    except Exception as e:
                        error_msg = str(e)
                        if backend == "so3lr" and "vmap got inconsistent sizes" in error_msg:
                            reaction_data = {
                                "success": False,
                                "error": "SO3LR molecular size incompatibility",
                                "skipped": True,
                                "timings": {},
                                "optimization_results": {},
                                "frequency_results": {},
                            }
                        else:
                            reaction_data = {
                                "success": False,
                                "error": error_msg,
                                "timings": {},
                                "optimization_results": {},
                                "frequency_results": {},
                            }

                    backend_results[reaction] = reaction_data

            except Exception as e:
                backend_results = {"backend_error": str(e)}

            results[result_key] = backend_results

        self.results = results
        return results

    def analyze_performance(self, backends: list[str]) -> dict:
        """Analyze performance metrics across backends with detailed statistics."""
        analysis = {}

        for backend in backends:
            backend_data = self.results.get(backend, {})

            # Collect successful calculations
            successful_barriers = []
            failed_count = 0
            skipped_count = 0
            minima_converged_count = 0
            ts_converged_count = 0
            ts_verified_count = 0

            for data in backend_data.values():
                if isinstance(data, dict) and not data.get("skipped"):
                    if not data.get("success", True):
                        failed_count += 1
                    else:
                        opt_results = data.get("optimization_results", {})

                        if opt_results.get("minima_converged"):
                            minima_converged_count += 1

                        if opt_results.get("ts_converged"):
                            ts_converged_count += 1
                            freq_results = data.get("frequency_results", {})
                            if freq_results.get("is_transition_state"):
                                ts_verified_count += 1

                        if opt_results.get("barrier_success"):
                            successful_barriers.append(opt_results)
                elif isinstance(data, dict) and data.get("skipped"):
                    skipped_count += 1

            # Calculate statistics
            total_reactions = len(
                [r for r in backend_data.values() if isinstance(r, dict) and not r.get("skipped")],
            )

            if successful_barriers:
                errors = [data["absolute_error"] for data in successful_barriers]
                rel_errors = [
                    data["relative_error"]
                    for data in successful_barriers
                    if abs(data["relative_error"]) != float("inf")
                ]

                barrier_stats = {
                    "total_reactions": total_reactions,
                    "minima_converged": minima_converged_count,
                    "ts_converged": ts_converged_count,
                    "ts_verified": ts_verified_count,
                    "barrier_successful": len(successful_barriers),
                    "failed": failed_count,
                    "skipped": skipped_count,
                    "minima_rate": (
                        (minima_converged_count / total_reactions * 100)
                        if total_reactions > 0
                        else 0
                    ),
                    "ts_rate": (
                        (ts_converged_count / total_reactions * 100) if total_reactions > 0 else 0
                    ),
                    "verification_rate": (
                        (ts_verified_count / ts_converged_count * 100)
                        if ts_converged_count > 0
                        else 0
                    ),
                    "mae": np.mean(np.abs(errors)),
                    "rmse": np.sqrt(np.mean(np.array(errors) ** 2)),
                    "max_error": np.max(np.abs(errors)),
                    "mean_rel_error": np.mean(np.abs(rel_errors)) if rel_errors else 0,
                    "std_error": np.std(errors),
                }

            else:
                barrier_stats = {
                    "total_reactions": total_reactions,
                    "minima_converged": 0,
                    "ts_converged": 0,
                    "ts_verified": 0,
                    "barrier_successful": 0,
                    "failed": failed_count,
                    "skipped": skipped_count,
                }

            analysis[backend] = {"barrier_statistics": barrier_stats}

        return analysis

    def _convert_to_serializable(self, obj):
        """Convert ASE Atoms objects inside nested containers before JSON serialization."""
        if isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        if hasattr(obj, "get_chemical_formula"):
            return {
                "formula": obj.get_chemical_formula(),
                "positions": obj.positions.tolist(),
                "symbols": obj.get_chemical_symbols(),
            }
        return obj

    def save_results(self, filename: str = "bh28_benchmark_results.json") -> None:
        """Save all results to JSON file atomically."""
        atomic_write_json(self.output_dir / filename, self._convert_to_serializable(self.results))

    def print_analysis(self, analysis: dict) -> None:
        """Print barrier-height error statistics per backend."""
        from ase.units import kcal, mol

        if not analysis:
            print("No benchmark analysis available.")
            return
        ev_to_kcal = mol / kcal
        print(f"\n{'Backend':<24} {'N':<5} {'MAE (kcal/mol)':<16} {'RMSE':<10} {'Max Err':<10}")
        print("-" * 70)
        for key, stats in analysis.items():
            barrier_stats = stats.get("barrier_statistics", {}) if isinstance(stats, dict) else {}
            n_ok = int(barrier_stats.get("barrier_successful", 0) or 0)
            if not n_ok:
                print(f"{key:<24} {'0':<5} {'N/A':<16} {'N/A':<10} {'N/A':<10}")
                continue
            print(
                f"{key:<24} {n_ok:<5} "
                f"{float(barrier_stats.get('mae', 0.0)) * ev_to_kcal:<16.3f} "
                f"{float(barrier_stats.get('rmse', 0.0)) * ev_to_kcal:<10.3f} "
                f"{float(barrier_stats.get('max_error', 0.0)) * ev_to_kcal:<10.3f}"
            )

    def run_benchmark(
        self,
        backends: list[str],
        reactions: list[str],
        backend_models: dict[str, str] | None = None,
    ):
        """Run the complete benchmark suite."""
        self.optimize_structures(reactions, backends, backend_models=backend_models)
        analysis = self.analyze_performance(list(self.results.keys()))
        self.print_analysis(analysis)
        self.save_results()
        return self.results


def main() -> int:
    """Run the benchmark."""
    parser = argparse.ArgumentParser(
        description="BH28 Benchmark: Chemical Accuracy Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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

    # Add benchmark-specific arguments
    parser.add_argument(
        "--reactions",
        nargs="+",
        help="Specific reactions to test (default: all 28 reactions)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick benchmark with representative subset of reactions",
    )
    parser.add_argument(
        "--quicker",
        action="store_true",
        help="Run quicker benchmark with single reaction for very fast testing",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze existing results without running new calculations",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Output directory for results (default: benchmark_results)",
    )
    parser.add_argument(
        "--minima-optimizer",
        default="LBFGS",
        choices=["LBFGS", "BFGS", "FIRE"],
        help="Minima optimizer to use (default: LBFGS)",
    )
    parser.add_argument(
        "--ts-optimizer",
        default="SELLA",
        choices=["SELLA", "rfo"],
        help="Transition state optimizer to use (default: SELLA)",
    )

    args = parser.parse_args()
    start_time = time.time()
    setup_famex_logging(verbosity=args.verbose)

    # Initialize benchmark
    benchmark = BH28Benchmark(
        output_dir=args.output_dir,
        minima_optimizer=args.minima_optimizer,
        ts_optimizer=args.ts_optimizer,
        device=args.device,
    )

    print("BH28 Benchmark: Chemical Accuracy Evaluation")
    print("=" * 60)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    if args.analyze:
        results_file = Path(args.output_dir) / "bh28_benchmark_results.json"
        if not results_file.exists():
            print(f"ERROR: No existing results found at {results_file}", file=sys.stderr)
            return 1
        with open(results_file) as f:
            benchmark.results = json.load(f)
        target_keys = (
            [k for k in requested if k in benchmark.results]
            if requested
            else list(benchmark.results.keys())
        ) or list(benchmark.results.keys())
        analysis = benchmark.analyze_performance(target_keys)
        benchmark.print_analysis(analysis)
        print(f"\nBH28 Benchmark completed successfully in {time.time() - start_time:.2f}s.")
        return 0

    # Determine backends to test
    backends, error_message = _select_backends(requested, verbose=args.verbose)
    if not backends:
        print(f"ERROR: {error_message or 'No ML backends available!'}", file=sys.stderr)
        return 1

    print(f"Benchmarking Backends ({len(backends)}): {', '.join(backends)}")

    # Determine reactions to test
    if args.quicker:
        reactions = benchmark.quicker_reactions
    elif args.quick:
        reactions = benchmark.quick_reactions
    elif args.reactions:
        reactions = args.reactions
    else:
        reactions = list(benchmark.reference_barriers.keys())

    # Validate reactions
    invalid_reactions = [r for r in reactions if r not in benchmark.reference_barriers]
    if invalid_reactions:
        print(f"ERROR: Invalid reactions: {invalid_reactions}", file=sys.stderr)
        return 1

    print(
        f"Configuration: Reactions={len(reactions)}, Output={args.output_dir}, Verbose={args.verbose}"
    )

    benchmark.run_benchmark(backends, reactions)

    print(f"\nBH28 Benchmark completed successfully in {time.time() - start_time:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

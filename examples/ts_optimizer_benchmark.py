#!/usr/bin/env python3
"""FAMEX TS Optimizer Benchmark - unified local and two-ended TS comparison.

Trust-radius tuning (RFO and SciPy TS optimizers):
  trust_radius       Initial step bound in Å (RFO default 0.02; trust-krylov 0.05; others 0.1)
  max_trust_radius   Upper cap in Å (RFO default 0.06; trust-krylov 0.15; others 0.3)
  min_trust_radius   Lower cap in Å (default 0.001)
  alpha              RFO metric scaling (default 1.0)
Pass via Explorer ts_kwargs or --ts-kw trust_radius=0.05 --ts-kw max_trust_radius=0.15.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read

from famex import Explorer
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA, STANDARD_TEMPERATURE_K
from famex.backends.availability import (
    filter_available_backends,
    get_available_ml_backends,
    is_backend_available,
)
from famex.backends.registry import create_calculator
from famex.core.charge_spin import extract_charge_spin_from_atoms
from famex.core.file_io import atomic_write_json, write_atoms_safely
from famex.optimizers.constants import TRUST_REGION_TS_OPTIMIZERS, max_atomic_force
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


def _slug(value: Any, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_-") or fallback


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


def _prepare_ts_initial_hessian(
    *,
    structure: Atoms,
    backend: str,
    model_name: str | None,
    device: str,
    force_finite_diff_hessian: bool,
    verbose: int,
) -> Any | None:
    try:
        charge, multiplicity = extract_charge_spin_from_atoms(structure)
        temp_calc = create_calculator(
            backend=backend,
            model_name=model_name,
            model_path=None,
            device=device,
            default_charge=charge,
            default_spin=multiplicity,
            needs_hessian=not force_finite_diff_hessian,
        )
        structure.calc = temp_calc
        try:
            freq_analysis = FrequencyAnalysis(atoms=structure, calculator=temp_calc, verbose=0)
            return freq_analysis.require_hessian(
                method="finite_differences" if force_finite_diff_hessian else "auto"
            )
        finally:
            structure.calc = None
    except Exception as exc:
        if verbose >= 1:
            logger.warning("Failed to compute initial Hessian: %s. Continuing without it.", exc)
        return None


BH28_DATASET_DIR = Path(__file__).parent / "bh28_benchmark" / "bh28_dataset"
Z93_DATASET_DIR = Path(__file__).parent / "zimmermann93_benchmark" / "zimmermann93_dataset"

BH28_TS_SUBSET = [
    "BHDIV_3",
    "PXBH_3",
    "CADBH_2",
    "CRBH_1",
    "PXBH_2",
    "BHPERI_2",
]

LOCAL_OPTIMIZERS_DEFAULT = [
    "sella",
    "sella-analytical",
    "rfo",
    "trust-krylov",
    "trust-ncg",
    "trust-exact",
]

TWO_ENDED_STRATEGIES = ["interpolate", "cineb", "growing_string"]

TRUST_RADIUS_PRESETS: list[tuple[float, float]] = [
    (0.02, 0.06),
    (0.05, 0.15),
    (0.1, 0.3),
]

TRUST_SWEEP_OPTIMIZERS = ["rfo", "trust-exact", "trust-krylov"]

PARAM_SWEEP_HESSIAN_FREQS: list[int | None] = [None, 1, 5]
PARAM_SWEEP_DENSE_OPTIMIZERS = frozenset({"rfo", "trust-exact"})
PARAM_SWEEP_OPTIMIZERS = ["rfo", "trust-exact", "trust-krylov", "trust-ncg"]
PARAM_SWEEP_BASELINE_OPTIMIZERS = ["sella", "sella-analytical"]

TRUST_SWEEP_STRUCTURES = [
    ("A_C_A_B_A_C_ts", Path(__file__).parent / "example_files" / "A_C_A_B_A_C_ts.xyz"),
    ("BHDIV_3", BH28_DATASET_DIR / "BHDIV_3_ts.xyz"),
    ("PXBH_3", BH28_DATASET_DIR / "PXBH_3_ts.xyz"),
]

HESSIAN_BASED_OPTIMIZERS = TRUST_REGION_TS_OPTIMIZERS

FMAX_TWO_ENDED = 0.05
MAX_STEPS_TWO_ENDED = 300
NPOINTS_TWO_ENDED = 11


def _bh28_reactions(full: bool, subset: bool) -> list[str]:
    if full:
        ref_file = BH28_DATASET_DIR / "reference_barrier_heights.json"
        with open(ref_file) as f:
            return sorted(json.load(f).keys())
    if subset:
        return list(BH28_TS_SUBSET)
    return []


def create_ts_structure(reaction: str | None = None) -> Atoms:
    """Create a transition state structure for TS optimization."""
    script_dir = Path(__file__).parent
    if reaction is not None:
        return read(script_dir / "bh28_benchmark" / "bh28_dataset" / f"{reaction}_ts.xyz")
    return read(script_dir / "example_files" / "A_C_A_B_A_C_ts.xyz")


def _build_ts_kwargs(
    optimizer: str,
    *,
    hessian_update_freq: int | None = None,
    trust_radius: float | None = None,
    max_trust_radius: float | None = None,
    force_finite_diff_hessian: bool = False,
    explicit_hessian_update_freq: bool = False,
) -> dict[str, Any] | None:
    """Build ts_kwargs for Hessian-based TS optimizers."""
    normalized = optimizer.lower()
    ts_kwargs: dict[str, Any] = {}

    if normalized in HESSIAN_BASED_OPTIMIZERS and (
        explicit_hessian_update_freq or hessian_update_freq is not None
    ):
        ts_kwargs["hessian_update_freq"] = hessian_update_freq

    if trust_radius is not None:
        ts_kwargs["trust_radius"] = trust_radius
    if max_trust_radius is not None:
        ts_kwargs["max_trust_radius"] = max_trust_radius

    if normalized in {
        "trust-krylov",
        "trustkrylov",
        "trust_krylov",
        "trust-ncg",
        "trustncg",
        "trust_ncg",
        "trust-exact",
        "trustexact",
        "trust_exact",
    }:
        ts_kwargs.setdefault("ts_search", True)
        ts_kwargs.setdefault("use_bfgs_update", False)

    if force_finite_diff_hessian:
        ts_kwargs["hessian_method"] = "finite_differences"

    return ts_kwargs or None


def benchmark_ts_optimizer(
    backend: str,
    optimizer: str,
    device: str | None = None,
    model_name: str | None = None,
    verbose: int | bool = 1,
    calculate_frequencies: bool = True,
    hessian_update_freq: int | None = None,
    trust_radius: float | None = None,
    max_trust_radius: float | None = None,
    force_finite_diff_hessian: bool = False,
    save_optimized_structure: bool = False,
    structure_label: str | None = None,
    create_structure_func: Callable[[], Atoms] | None = None,
    explicit_hessian_update_freq: bool = False,
) -> dict[str, Any]:
    """Benchmark TS optimizer (Sella, RFO, SciPy trust-region)."""
    ts_kwargs = _build_ts_kwargs(
        optimizer,
        hessian_update_freq=hessian_update_freq,
        trust_radius=trust_radius,
        max_trust_radius=max_trust_radius,
        force_finite_diff_hessian=force_finite_diff_hessian,
        explicit_hessian_update_freq=explicit_hessian_update_freq,
    )

    base_backend, resolved_model = split_backend_spec(backend, model_name)
    resolved_device = resolve_backend_device(base_backend, device)
    if verbose:
        logger.info("Using device: %s", resolved_device)

    results: dict[str, Any] = {
        "backend": backend,
        "optimizer": optimizer,
        "device": resolved_device,
        "model_name": resolved_model,
        "test_ts": True,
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
        if optimizer.lower() not in {o.lower() for o in LOCAL_OPTIMIZERS_DEFAULT}:
            results["error"] = (
                f"Optimizer {optimizer} not suitable for TS optimization. "
                f"Suitable: {', '.join(LOCAL_OPTIMIZERS_DEFAULT)}"
            )
            return results
        results["available"] = True
        structure = (create_structure_func or create_ts_structure)()
        initial_hessian = _prepare_ts_initial_hessian(
            structure=structure,
            backend=base_backend,
            model_name=resolved_model,
            device=resolved_device,
            force_finite_diff_hessian=force_finite_diff_hessian,
            verbose=int(verbose),
        )

        t0 = time.perf_counter()
        explorer = Explorer(
            atoms=structure,
            backend=base_backend,
            model_name=resolved_model,
            device=resolved_device,
            default_charge=0,
            default_spin=1,
            local_optimizer=optimizer,
            target="ts",
            strategy="local",
            profile=True,
            verbose=int(verbose),
            ts_kwargs=ts_kwargs,
            force_finite_diff_hessian=force_finite_diff_hessian,
            initial_hessian=initial_hessian,
        )
        results["timings"]["initialization"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        explorer._create_and_attach_calculator(
            explorer.atoms_list[0], needs_hessian=not force_finite_diff_hessian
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
        run_results = explorer.run(fmax=0.005, steps=100)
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
            xyz_path = Path.cwd() / f"{safe_backend}_{safe_label}_ts.xyz"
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
                    method="finite_differences" if force_finite_diff_hessian else "auto",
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
        raw_all = freq_results.get("all_frequencies", []) if freq_results else []
        all_list = raw_all.tolist() if isinstance(raw_all, np.ndarray) else list(raw_all or [])
        has_freq = bool(calculate_frequencies and freq_results)
        is_ts = bool(freq_results.get("is_ts", False)) if has_freq else False
        ts_analysis = freq_results.get("ts_analysis", {}) if has_freq else {}
        n_imag = (
            ts_analysis.get("n_imaginary_frequencies", 0) if isinstance(ts_analysis, dict) else 0
        )
        results["frequency_results"] = {
            "n_frequencies": len(freqs_list),
            "frequencies": freqs_list[:10],
            "all_frequencies": all_list[:20],
            "zero_point_energy": freq_results.get("zero_point_energy", 0.0)
            if freq_results
            else 0.0,
            "method_used": freq_results.get("method_used", "unknown")
            if freq_results
            else "not_calculated",
            "is_transition_state": is_ts,
            "is_valid_result": is_ts and (n_imag == 1),
            "n_imaginary_frequencies": n_imag,
            "result_type": "TS",
            "ts_analysis": ts_analysis,
        }
        results["timings"]["total"] = sum(
            results["timings"][k]
            for k in _PHASE_TIMING_KEYS
            if results["timings"].get(k) is not None
        )
    except Exception as exc:
        logger.exception("benchmark_ts_optimizer failed for %s/%s", backend, optimizer)
        results["error"] = str(exc)
    return results


def _optimizer_kwargs_for_two_ended(
    optimizer: str,
    trust_radius: float | None = None,
    max_trust_radius: float | None = None,
) -> dict[str, Any]:
    if optimizer == "rfo":
        return {
            "hessian_update_freq": 1,
            "trust_radius": trust_radius if trust_radius is not None else 0.02,
            "max_trust_radius": max_trust_radius if max_trust_radius is not None else 0.06,
        }
    if optimizer in {"trust-krylov", "trustkrylov", "trust_krylov"}:
        return {
            "ts_search": True,
            "hessian_update_freq": 1,
            "trust_radius": trust_radius if trust_radius is not None else 0.05,
            "max_trust_radius": max_trust_radius if max_trust_radius is not None else 0.15,
            "use_bfgs_update": False,
        }
    return {
        "ts_search": True,
        "hessian_update_freq": 1,
        "trust_radius": trust_radius if trust_radius is not None else 0.1,
        "max_trust_radius": max_trust_radius if max_trust_radius is not None else 0.3,
        "use_bfgs_update": False,
    }


def _run_two_ended(
    reactant: Atoms,
    product: Atoms,
    strategy: str,
    optimizer: str,
    backend: str,
    device: str | None,
    model_name: str | None,
    fmax: float,
    steps: int,
    npoints: int,
) -> dict[str, Any]:
    base_backend, resolved_model = split_backend_spec(backend, model_name)
    explorer = Explorer(
        atoms=[reactant.copy(), product.copy()],
        backend=base_backend,
        model_name=resolved_model,
        device=device,
        target="ts",
        strategy=strategy,
        local_optimizer=optimizer,
        verbose=0,
        ts_kwargs=(
            _optimizer_kwargs_for_two_ended(optimizer)
            if optimizer not in {"sella", "sella-analytical"}
            else None
        ),
    )

    start = time.perf_counter()
    if strategy == "interpolate":
        result = explorer.run(
            fmax=fmax,
            steps=steps,
            npoints=npoints,
            calculate_frequencies=True,
        )
    elif strategy == "cineb":
        result = explorer.run(
            fmax=fmax,
            steps=steps,
            npoints=npoints,
            spring_constant=5.0,
            calculate_frequencies=True,
        )
    else:
        result = explorer.run(
            fmax=fmax,
            steps=steps,
            npoints=npoints,
            step_size=0.1,
            distance_threshold=0.5,
            optimize_endpoints=True,
            refine_ts=True,
            calculate_frequencies=True,
        )
    elapsed = time.perf_counter() - start

    opt_atoms = result.get("optimized_atoms")
    if isinstance(opt_atoms, list):
        opt_atoms = opt_atoms[0]
    if not isinstance(opt_atoms, Atoms):
        raise TypeError(f"Unexpected optimized_atoms type: {type(opt_atoms)}")

    freq = result.get("frequency_analysis", {})
    ts_analysis = freq.get("ts_analysis", {}) if isinstance(freq, dict) else {}
    return {
        "strategy": strategy,
        "optimizer": optimizer,
        "backend": backend,
        "converged": bool(result.get("converged", False)),
        "steps": int(result.get("steps_taken", 0)),
        "final_force": max_atomic_force(opt_atoms.get_forces()),
        "time_s": elapsed,
        "strings_met": bool(result.get("strings_met", True)),
        "is_valid_ts": bool(freq.get("is_ts", result.get("is_ts", False))),
        "n_imaginary": int(ts_analysis.get("n_imaginary_frequencies", -1)),
    }


def _should_show_backend(results: dict[str, Any]) -> bool:
    backend = results.get("backend", "").lower()
    if backend == "mock":
        return False
    return bool(results.get("available", False)) and not results.get("error")


def print_bh28_summary(results_list: list[dict[str, Any]]) -> None:
    """Print per-optimizer success rates on the BH28 dataset."""
    by_optimizer: dict[str, list[dict[str, Any]]] = {}
    for result in results_list:
        if not _should_show_backend(result):
            continue
        opt = result.get("optimizer", "unknown")
        by_optimizer.setdefault(opt, []).append(result)

    print(f"\n{'=' * 120}")
    print("BH28 DATASET — per-optimizer summary (converged + valid TS)")
    print(f"{'=' * 120}")
    print(
        f"{'Optimizer':<28} {'Valid TS':<12} {'Converged':<12} "
        f"{'Avg Steps':<12} {'Avg Time (s)':<14}"
    )
    print("=" * 120)

    for optimizer, rows in sorted(by_optimizer.items()):
        valid = sum(
            1
            for r in rows
            if r.get("optimization_results", {}).get("converged")
            and r.get("frequency_results", {}).get("is_valid_result")
        )
        converged = sum(1 for r in rows if r.get("optimization_results", {}).get("converged"))
        total = len(rows)
        steps = [
            r.get("optimization_results", {}).get("steps_taken", 0)
            for r in rows
            if r.get("optimization_results", {}).get("converged")
        ]
        times = [r.get("timings", {}).get("total", 0.0) for r in rows]
        avg_steps = sum(steps) / len(steps) if steps else 0.0
        avg_time = sum(times) / len(times) if times else 0.0
        print(
            f"{optimizer:<28} {valid}/{total:<10} {converged}/{total:<10} "
            f"{avg_steps:<12.1f} {avg_time:<14.1f}"
        )


def print_trust_sweep_summary(results: list[dict[str, Any]]) -> None:
    """Print trust-radius sweep summary."""
    if not results:
        return

    print(f"\n{'=' * 110}")
    print("TRUST-RADIUS SWEEP — local TS (converged + valid TS)")
    print(f"{'=' * 110}")
    print(
        f"{'Structure':<18} {'Optimizer':<15} {'TrustR':<8} {'MaxTR':<8} "
        f"{'Conv':<6} {'ValidTS':<10} {'Time(s)':<8}"
    )
    print("-" * 110)
    for row in results:
        if "error" in row:
            continue
        print(
            f"{row.get('structure', '?'):<18} "
            f"{row.get('optimizer', '?'):<15} "
            f"{row.get('trust_radius', 0):<8.2f} "
            f"{row.get('max_trust_radius', 0):<8.2f} "
            f"{'Y' if row.get('converged') else 'N':<6} "
            f"{'Y' if row.get('is_valid_ts') else 'N':<10} "
            f"{row.get('time_s', 0):<8.1f}"
        )


def print_two_ended_summary(results: list[dict[str, Any]]) -> None:
    """Print two-ended TS strategy comparison summary."""
    if not results:
        return

    print(f"\n{'=' * 110}")
    print("TWO-ENDED TS (interpolate vs cineb vs growing_string)")
    print(f"{'=' * 110}")
    print(
        f"{'Reaction':<14} {'Strategy':<16} {'Conv':<6} {'Steps':<7} {'Force':<10} "
        f"{'ValidTS':<10} {'Imag':<6} {'Time(s)':<8}"
    )
    print("-" * 110)
    for r in results:
        if "error" in r:
            continue
        print(
            f"{r.get('reaction', '?'):<14} "
            f"{r.get('strategy', '?'):<16} "
            f"{'Y' if r.get('converged') else 'N':<6} "
            f"{r.get('steps', 0):<7} "
            f"{r.get('final_force', 0):<10.4f} "
            f"{'Y' if r.get('is_valid_ts') else 'N':<10} "
            f"{r.get('n_imaginary', -1):<6} "
            f"{r.get('time_s', 0):<8.1f}"
        )

    print("\nStrategy success rates (converged + valid TS):")
    for strategy in TWO_ENDED_STRATEGIES:
        subset = [r for r in results if r.get("strategy") == strategy and "error" not in r]
        ok = sum(1 for r in subset if r.get("converged") and r.get("is_valid_ts"))
        total = len(subset)
        print(f"  {strategy:<16}: {ok}/{total} ({100 * ok / total if total else 0:.0f}%)")


def print_frequency_analysis_summary(results_list: list[dict[str, Any]]) -> None:
    """Print a detailed frequency analysis summary for TS optimization."""
    print(f"\n{'=' * 120}")
    print("TRANSITION STATE VALIDATION SUMMARY")
    print(f"{'=' * 120}")
    print(
        f"\n{'Backend':<12} {'Optimizer':<15} {'Imag. Freq':<12} {'Status':<15} {'Lowest 3 Freq (cm⁻¹)':<25}"
    )
    print("=" * 120)

    failed_optimizers = []
    for results in results_list:
        if _should_show_backend(results) and "frequency_results" in results:
            freq_results = results["frequency_results"]
            n_imag = freq_results.get("n_imaginary_frequencies", 0)
            is_valid = freq_results.get("is_valid_result", False)
            method_used = freq_results.get("method_used", "unknown")

            backend = results.get("backend", "unknown")
            optimizer = results.get("optimizer", "unknown")

            all_freqs = freq_results.get("all_frequencies", [])
            if not all_freqs:
                all_freqs = freq_results.get("frequencies", [])
            if not all_freqs and freq_results.get("ts_analysis", {}):
                ts_analysis = freq_results.get("ts_analysis", {})
                all_freqs = ts_analysis.get("all_frequencies", [])

            if all_freqs:
                filtered_freqs = [float(f) for f in all_freqs if abs(float(f)) > 10.0]
                if not filtered_freqs:
                    filtered_freqs = [float(f) for f in all_freqs]
                frequencies = sorted(filtered_freqs, key=lambda x: (x >= 0, x))
            else:
                frequencies = []

            if len(frequencies) >= 3:
                freq_str = f"[{frequencies[0]:.1f}, {frequencies[1]:.1f}, {frequencies[2]:.1f}]"
            elif len(frequencies) > 0:
                freq_str = f"[{', '.join(f'{f:.1f}' for f in frequencies)}]"
            elif method_used == "not_calculated":
                freq_str = "Failed"
            else:
                freq_str = "N/A"

            if is_valid:
                status = "✅ Valid TS"
            elif n_imag == 0:
                status = "❌ Minimum (0 imag)"
                failed_optimizers.append((backend, optimizer, "found minimum, not TS"))
            elif n_imag > 1:
                status = f"❌ Not TS ({n_imag} imag)"
                failed_optimizers.append(
                    (backend, optimizer, f"found {n_imag} imaginary frequencies, not TS")
                )
            else:
                status = "❌ Invalid"

            print(f"{backend:<12} {optimizer:<15} {n_imag:<12} {status:<15} {freq_str:<25}")

    available_results = [
        r for r in results_list if _should_show_backend(r) and "frequency_results" in r
    ]
    if available_results:
        valid_count = sum(
            1 for r in available_results if r["frequency_results"].get("is_valid_result", False)
        )
        total_count = len(available_results)
        success_rate = (valid_count / total_count * 100) if total_count > 0 else 0

        print(f"\n{'=' * 120}")
        print(
            f"SUMMARY: {valid_count}/{total_count} optimizations found valid TS ({success_rate:.1f}% success rate)"
        )

        ts_with_wrong_freq = sum(
            1
            for r in available_results
            if r["frequency_results"].get("n_imaginary_frequencies", 0) != 1
        )
        if ts_with_wrong_freq > 0:
            print(
                f"\n⚠️  WARNING: {ts_with_wrong_freq} optimizer(s) failed to find transition states:"
            )
            for backend, optimizer, reason in failed_optimizers:
                print(f"   - {backend}/{optimizer}: {reason}")


def print_optimizer_summary(results_list: list[dict[str, Any]]) -> None:
    """Print a summary table focused on TS optimizer comparison."""
    print(f"\n{'=' * 120}")
    print("TS OPTIMIZER COMPARISON")
    print(f"{'=' * 120}")
    print(
        f"\n{'Backend':<12} {'Optimizer':<15} {'Status':<10} {'Total Time':<12} {'Opt Steps':<10} "
        f"{'Time/Step':<12} {'Final Energy':<15} {'Max Force':<12} {'TS Valid':<10}"
    )
    print("=" * 120)

    for results in results_list:
        if not _should_show_backend(results):
            continue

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

        steps_str = str(steps_taken) if steps_taken is not None else "N/A"
        energy_str = f"{final_energy:.6f}" if final_energy is not None else "N/A"
        force_str = f"{max_force:.6f}" if max_force is not None else "N/A"

        n_imag = freq_results.get("n_imaginary_frequencies", 0)
        if converged and is_valid:
            status = "✅ TS"
        elif converged and not is_valid:
            status = "⚠️ No TS"
        else:
            status = "❌"

        valid_str = "✅" if is_valid else "❌"
        if not is_valid and n_imag != 1:
            valid_str = f"❌ ({n_imag} imag)"

        print(
            f"{backend:<12} {optimizer:<15} {status:<10} {timings.get('total', 0):<12.3f} {steps_str:<10} "
            f"{time_per_step:<12.6f} {energy_str:<15} {force_str:<12} {valid_str:<10}"
        )


def _run_trust_radius_sweep(
    backend: str,
    device: str,
    model_name: str | None,
    verbose: int,
    calculate_frequencies: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    print("\nRunning trust-radius sweep ...")
    for name, path in TRUST_SWEEP_STRUCTURES:
        if not path.exists():
            print(f"  Skipping {name}: {path} not found")
            continue
        for trust_radius, max_trust_radius in TRUST_RADIUS_PRESETS:
            for opt in TRUST_SWEEP_OPTIMIZERS:
                try:
                    row = benchmark_ts_optimizer(
                        backend=backend,
                        optimizer=opt,
                        device=device,
                        model_name=model_name,
                        verbose=verbose,
                        calculate_frequencies=calculate_frequencies,
                        trust_radius=trust_radius,
                        max_trust_radius=max_trust_radius,
                        hessian_update_freq=1,
                        structure_label=f"{name}_{opt}_r{trust_radius:.2f}",
                        create_structure_func=lambda p=path: read(str(p)),
                    )
                    opt_results = row.get("optimization_results", {})
                    freq_results = row.get("frequency_results", {})
                    results.append(
                        {
                            "structure": name,
                            "optimizer": opt,
                            "trust_radius": trust_radius,
                            "max_trust_radius": max_trust_radius,
                            "converged": bool(opt_results.get("converged", False)),
                            "is_valid_ts": bool(freq_results.get("is_valid_result", False)),
                            "steps": int(opt_results.get("steps_taken", 0)),
                            "time_s": row.get("timings", {}).get("total", 0.0),
                        }
                    )
                    print(
                        f"  {name}/{opt} r={trust_radius:.2f}: "
                        f"conv={opt_results.get('converged')}, "
                        f"valid_ts={freq_results.get('is_valid_result')}, "
                        f"time={row.get('timings', {}).get('total', 0):.1f}s"
                    )
                except Exception as exc:
                    results.append(
                        {
                            "structure": name,
                            "optimizer": opt,
                            "trust_radius": trust_radius,
                            "max_trust_radius": max_trust_radius,
                            "error": str(exc),
                        },
                    )
                    print(f"  {name}/{opt} r={trust_radius:.2f}: ERROR {exc}")
    return results


def _run_two_ended_benchmarks(
    backend: str,
    device: str,
    model_name: str | None,
    quick: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    reactions = sorted(
        p.stem.replace("_reactant", "") for p in Z93_DATASET_DIR.glob("reaction_*_reactant.*")
    )
    if quick:
        reactions = reactions[:3]

    print(f"\nRunning two-ended TS on {len(reactions)} Zimmermann-93 reactions ...")
    two_ended_optimizer = "rfo"
    for reaction in reactions:
        reactant = read(str(Z93_DATASET_DIR / f"{reaction}_reactant.xyz"))
        product = read(str(Z93_DATASET_DIR / f"{reaction}_product.xyz"))
        if isinstance(reactant, list):
            reactant = reactant[0]
        if isinstance(product, list):
            product = product[0]

        for strategy in TWO_ENDED_STRATEGIES:
            try:
                row = _run_two_ended(
                    reactant,
                    product,
                    strategy,
                    two_ended_optimizer,
                    backend,
                    device,
                    model_name,
                    FMAX_TWO_ENDED,
                    MAX_STEPS_TWO_ENDED,
                    NPOINTS_TWO_ENDED,
                )
                row["reaction"] = reaction
                results.append(row)
                print(
                    f"  {reaction}/{strategy}: conv={row['converged']}, "
                    f"valid_ts={row['is_valid_ts']}, time={row['time_s']:.1f}s"
                )
            except Exception as exc:
                results.append(
                    {"reaction": reaction, "strategy": strategy, "error": str(exc)},
                )
                print(f"  {reaction}/{strategy}: ERROR {exc}")
    return results


def _collect_structures(
    full_bh28: bool,
    bh28_subset: bool,
    skip_example: bool,
) -> list[tuple[str | None, str]]:
    structures: list[tuple[str | None, str]] = []
    if full_bh28:
        structures.extend((reaction, reaction) for reaction in _bh28_reactions(True, False))
    elif bh28_subset:
        structures.extend((reaction, reaction) for reaction in _bh28_reactions(False, True))
    if not skip_example or (not full_bh28 and not bh28_subset):
        structures.append((None, "A_C_A_B_A_C_ts"))
    return structures


def _hessian_freqs_for_optimizer(
    optimizer: str,
    hessian_sweep: bool,
    default_freq: int,
) -> list[int | None]:
    if optimizer in HESSIAN_BASED_OPTIMIZERS and hessian_sweep:
        return [None, 1, 5]
    if optimizer in HESSIAN_BASED_OPTIMIZERS:
        return [default_freq]
    return [None]


def _hessian_freqs_for_param_sweep(optimizer: str) -> list[int | None]:
    if optimizer in PARAM_SWEEP_DENSE_OPTIMIZERS:
        return list(PARAM_SWEEP_HESSIAN_FREQS)
    if optimizer in HESSIAN_BASED_OPTIMIZERS:
        return [1]
    return [None]


def _param_sweep_config_key(
    optimizer: str,
    hessian_update_freq: int | None,
    trust_radius: float | None,
    max_trust_radius: float | None,
) -> tuple[str, int | None, float | None, float | None]:
    return (optimizer, hessian_update_freq, trust_radius, max_trust_radius)


def _aggregate_param_sweep_rows(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, int | None, float | None, float | None], dict[str, Any]]:
    aggregated: dict[tuple[str, int | None, float | None, float | None], dict[str, Any]] = {}
    for row in rows:
        if row.get("error") or not _should_show_backend(row):
            continue
        key = _param_sweep_config_key(
            row.get("optimizer", "unknown"),
            row.get("hessian_update_freq"),
            row.get("trust_radius"),
            row.get("max_trust_radius"),
        )
        bucket = aggregated.setdefault(
            key,
            {
                "optimizer": key[0],
                "hessian_update_freq": key[1],
                "trust_radius": key[2],
                "max_trust_radius": key[3],
                "total": 0,
                "valid": 0,
                "converged": 0,
                "steps": [],
                "times": [],
            },
        )
        bucket["total"] += 1
        opt_results = row.get("optimization_results", {})
        freq_results = row.get("frequency_results", {})
        converged = bool(opt_results.get("converged", False))
        valid = converged and bool(freq_results.get("is_valid_result", False))
        if valid:
            bucket["valid"] += 1
        if converged:
            bucket["converged"] += 1
            bucket["steps"].append(int(opt_results.get("steps_taken", 0)))
        bucket["times"].append(float(row.get("timings", {}).get("total", 0.0)))
    return aggregated


def print_param_sweep_summary(rows: list[dict[str, Any]]) -> None:
    """Print combined hessian/trust-radius sweep summary."""
    if not rows:
        return

    aggregated = _aggregate_param_sweep_rows(rows)
    if not aggregated:
        print("\nNo param-sweep results to summarize.")
        return

    print(f"\n{'=' * 130}")
    print("PARAM SWEEP — per-config summary (converged + valid TS)")
    print(f"{'=' * 130}")
    print(
        f"{'Optimizer':<16} {'HessFreq':<10} {'TrustR':<8} {'MaxTR':<8} "
        f"{'Valid':<10} {'Conv':<10} {'AvgSteps':<10} {'AvgTime(s)':<12}"
    )
    print("-" * 130)

    def sort_key(item: tuple[tuple[str, int | None, float | None, float | None], dict[str, Any]]):
        key, stats = item
        avg_steps = sum(stats["steps"]) / len(stats["steps"]) if stats["steps"] else float("inf")
        avg_time = sum(stats["times"]) / len(stats["times"]) if stats["times"] else float("inf")
        return (-stats["valid"], -stats["converged"], avg_steps, avg_time, key[0], key[1] or -1)

    for _key, stats in sorted(aggregated.items(), key=sort_key):
        hess_label = (
            "single" if stats["hessian_update_freq"] is None else str(stats["hessian_update_freq"])
        )
        trust_r = stats["trust_radius"]
        max_tr = stats["max_trust_radius"]
        trust_str = f"{trust_r:.2f}" if trust_r is not None else "default"
        max_tr_str = f"{max_tr:.2f}" if max_tr is not None else "default"
        avg_steps = sum(stats["steps"]) / len(stats["steps"]) if stats["steps"] else 0.0
        avg_time = sum(stats["times"]) / len(stats["times"]) if stats["times"] else 0.0
        print(
            f"{stats['optimizer']:<16} {hess_label:<10} "
            f"{trust_str:<8} "
            f"{max_tr_str:<8} "
            f"{stats['valid']}/{stats['total']:<8} "
            f"{stats['converged']}/{stats['total']:<8} "
            f"{avg_steps:<10.1f} {avg_time:<12.1f}"
        )


def recommend_param_defaults(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick best config per optimizer: valid TS rate, then avg steps, then avg time."""
    aggregated = _aggregate_param_sweep_rows(rows)
    if not aggregated:
        return []

    by_optimizer: dict[
        str, list[tuple[tuple[str, int | None, float | None, float | None], dict[str, Any]]]
    ] = {}
    for key, stats in aggregated.items():
        by_optimizer.setdefault(stats["optimizer"], []).append((key, stats))

    recommendations: list[dict[str, Any]] = []
    print(f"\n{'=' * 130}")
    print("PARAM SWEEP — recommended defaults per optimizer")
    print(f"{'=' * 130}")
    print(
        f"{'Optimizer':<16} {'HessFreq':<10} {'TrustR':<8} {'MaxTR':<8} "
        f"{'Valid':<10} {'AvgSteps':<10} {'AvgTime(s)':<12}"
    )
    print("-" * 130)

    for optimizer in sorted(by_optimizer):
        candidates = by_optimizer[optimizer]

        def rank(item: tuple[tuple[str, int | None, float | None, float | None], dict[str, Any]]):
            _, stats = item
            valid_rate = stats["valid"] / stats["total"] if stats["total"] else 0.0
            avg_steps = (
                sum(stats["steps"]) / len(stats["steps"]) if stats["steps"] else float("inf")
            )
            avg_time = sum(stats["times"]) / len(stats["times"]) if stats["times"] else float("inf")
            return (-valid_rate, -stats["valid"], avg_steps, avg_time)

        _, best = min(candidates, key=rank)
        hess_label = (
            "single" if best["hessian_update_freq"] is None else str(best["hessian_update_freq"])
        )
        avg_steps = sum(best["steps"]) / len(best["steps"]) if best["steps"] else 0.0
        avg_time = sum(best["times"]) / len(best["times"]) if best["times"] else 0.0
        best_tr_str = (
            f"{best['trust_radius']:.2f}" if best["trust_radius"] is not None else "default"
        )
        best_max_tr_str = (
            f"{best['max_trust_radius']:.2f}" if best["max_trust_radius"] is not None else "default"
        )
        print(
            f"{optimizer:<16} {hess_label:<10} "
            f"{best_tr_str:<8} "
            f"{best_max_tr_str:<8} "
            f"{best['valid']}/{best['total']:<8} "
            f"{avg_steps:<10.1f} {avg_time:<12.1f}"
        )
        recommendations.append(
            {
                "optimizer": optimizer,
                "hessian_update_freq": best["hessian_update_freq"],
                "trust_radius": best["trust_radius"],
                "max_trust_radius": best["max_trust_radius"],
                "valid": best["valid"],
                "total": best["total"],
                "avg_steps": avg_steps,
                "avg_time": avg_time,
            }
        )

    return recommendations


def _run_param_sweep(
    backend: str,
    device: str,
    model_name: str | None,
    verbose: int,
    calculate_frequencies: bool,
    structures: list[tuple[str | None, str]],
    force_finite_diff_hessian: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    sweep_optimizers = list(PARAM_SWEEP_OPTIMIZERS) + list(PARAM_SWEEP_BASELINE_OPTIMIZERS)

    print(
        f"\nRunning param sweep on {len(structures)} structure(s), "
        f"{len(PARAM_SWEEP_OPTIMIZERS)} Hessian-based optimizers "
        f"+ {len(PARAM_SWEEP_BASELINE_OPTIMIZERS)} baselines ..."
    )

    for reaction, structure_label_name in structures:
        for optimizer in sweep_optimizers:
            hessian_freqs = _hessian_freqs_for_param_sweep(optimizer)
            trust_presets: list[tuple[float | None, float | None]] = (
                list(TRUST_RADIUS_PRESETS)
                if optimizer in PARAM_SWEEP_OPTIMIZERS
                else [(None, None)]
            )

            for hessian_freq in hessian_freqs:
                for trust_radius, max_trust_radius in trust_presets:
                    hess_label = "single" if hessian_freq is None else str(hessian_freq)
                    trust_label = (
                        f"r{trust_radius:.2f}"
                        if trust_radius is not None and max_trust_radius is not None
                        else "default"
                    )
                    label = f"{structure_label_name}_{optimizer}_{hess_label}_{trust_label}"

                    try:
                        row = benchmark_ts_optimizer(
                            backend=backend,
                            optimizer=optimizer,
                            device=device,
                            model_name=model_name,
                            verbose=verbose,
                            calculate_frequencies=calculate_frequencies,
                            hessian_update_freq=hessian_freq,
                            trust_radius=trust_radius,
                            max_trust_radius=max_trust_radius,
                            force_finite_diff_hessian=force_finite_diff_hessian,
                            structure_label=label,
                            create_structure_func=lambda r=reaction: create_ts_structure(r),
                            explicit_hessian_update_freq=optimizer in HESSIAN_BASED_OPTIMIZERS,
                        )
                        row["optimizer"] = optimizer
                        row["hessian_update_freq"] = hessian_freq
                        row["trust_radius"] = trust_radius
                        row["max_trust_radius"] = max_trust_radius
                        if reaction is not None:
                            row["reaction"] = reaction
                        results.append(row)

                        opt_results = row.get("optimization_results", {})
                        freq_results = row.get("frequency_results", {})
                        print(
                            f"  {structure_label_name}/{optimizer} h={hess_label} {trust_label}: "
                            f"conv={opt_results.get('converged')}, "
                            f"valid_ts={freq_results.get('is_valid_result')}, "
                            f"time={row.get('timings', {}).get('total', 0):.1f}s"
                        )
                    except KeyboardInterrupt:
                        raise
                    except Exception as exc:
                        results.append(
                            {
                                "backend": backend,
                                "optimizer": optimizer,
                                "hessian_update_freq": hessian_freq,
                                "trust_radius": trust_radius,
                                "max_trust_radius": max_trust_radius,
                                "reaction": reaction,
                                "device": device,
                                "test_ts": True,
                                "available": False,
                                "error": str(exc),
                                "timings": {},
                                "optimization_results": {},
                                "frequency_results": {},
                            },
                        )
                        print(
                            f"  {structure_label_name}/{optimizer} h={hess_label} {trust_label}: "
                            f"ERROR {exc}"
                        )

    return results


def main() -> int:
    """Run the unified TS optimizer comparison benchmark."""
    start_time = time.time()
    parser = argparse.ArgumentParser(
        description="Unified transition state optimizer comparison (local + two-ended)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python ts_optimizer_benchmark.py\n"
            "  python ts_optimizer_benchmark.py --backends uma,aimnet2\n"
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
        help="Output file for results (default: ts_optimizer_benchmark_results.json)",
    )

    parser.add_argument(
        "--optimizers",
        type=str,
        help="Comma-separated list of optimizers to benchmark",
    )
    parser.add_argument(
        "--freq",
        action="store_true",
        default=True,
        help="Perform frequency analysis to validate TS (default: True). Use --no-freq to disable.",
    )
    parser.add_argument(
        "--no-freq",
        dest="freq",
        action="store_false",
        help="Skip frequency analysis (faster but no TS validation)",
    )
    parser.add_argument(
        "--hessian-update-freq",
        type=int,
        default=1,
        help="Hessian update frequency for Hessian-based optimizers (default: 1)",
    )
    parser.add_argument(
        "--hessian-sweep",
        action="store_true",
        help="Sweep hessian update frequencies [single, 1, 5] on local TS runs",
    )
    parser.add_argument(
        "--trust-sweep",
        action="store_true",
        help="Run trust-radius preset sweep on selected structures and optimizers",
    )
    parser.add_argument(
        "--param-sweep",
        action="store_true",
        help=(
            "Run combined hessian_update_freq x trust-radius grid on BH28 structures "
            "(use with --full-bh28 or --bh28-subset)"
        ),
    )
    parser.add_argument(
        "--force-finite-diff-hessian",
        action="store_true",
        help="Force use of finite difference Hessians instead of analytical",
    )
    parser.add_argument(
        "--save-xyz",
        action="store_true",
        help="Save optimized structures as XYZ files in the current directory",
    )
    parser.add_argument(
        "--full-bh28",
        action="store_true",
        help="Benchmark all 28 BH28 TS structures",
    )
    parser.add_argument(
        "--bh28-subset",
        action="store_true",
        help="Benchmark the 6-reaction BH28 TS subset",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Backend model name (default: uma-s-1p2 for UMA)",
    )
    parser.add_argument(
        "--skip-example",
        action="store_true",
        help="With --full-bh28 or --bh28-subset, skip the single-structure example benchmark",
    )
    parser.add_argument(
        "--two-ended",
        action="store_true",
        help="Also run two-ended Zimmermann-93 TS benchmarks after local section",
    )
    parser.add_argument(
        "--two-ended-only",
        action="store_true",
        help="Skip local TS benchmarks and run two-ended section only",
    )
    parser.add_argument(
        "--quick-two-ended",
        action="store_true",
        help="Use only 3 Zimmermann-93 reactions for two-ended benchmarks",
    )

    args = parser.parse_args()

    setup_famex_logging(verbosity=args.verbose)
    logger.info("=" * 80)
    logger.info("FAMEX TS Optimizer Benchmark")
    logger.info("=" * 80)

    requested = [b.strip() for b in args.backends.split(",")] if args.backends else None
    available_backends, err = _select_backends(requested, verbose=args.verbose)
    if not available_backends:
        logger.error(
            "\n%s",
            err
            or (
                "No available backends found. Please install at least one backend extra, e.g.:\n"
                "  - UMA: pip install famex[uma]\n"
                "  - AIMNet2: pip install famex[aimnet]\n"
                "  - MACE: pip install famex[mace]\n"
                "  - PET: pip install famex[pet]\n"
                "  - Orb: pip install famex[orb]"
            ),
        )
        return 1

    valid_optimizers = list(LOCAL_OPTIMIZERS_DEFAULT)
    if args.optimizers:
        requested_optimizers = [o.strip().lower() for o in args.optimizers.split(",")]
        ts_optimizers = [opt for opt in requested_optimizers if opt in valid_optimizers]
        invalid_opts = [opt for opt in requested_optimizers if opt not in valid_optimizers]
        if invalid_opts:
            logger.warning(
                "\nInvalid optimizers ignored: %s. Valid options: %s",
                ", ".join(invalid_opts),
                ", ".join(valid_optimizers),
            )
    else:
        ts_optimizers = list(LOCAL_OPTIMIZERS_DEFAULT)

    if not ts_optimizers:
        logger.error("\nNo valid TS optimizers specified!")
        return 1

    device = args.device
    logger.info("Using device: %s", device or "auto-detect")
    output_file = args.output or "ts_optimizer_benchmark_results.json"

    structure_label = "single example"
    if args.full_bh28:
        structure_label = "full BH28 (28 reactions)"
    elif args.bh28_subset:
        structure_label = "BH28 subset (6 reactions)"

    logger.info("\nConfiguration:")
    for key, value in {
        "Device": device or "auto-detect",
        "Model": args.model_name or "backend default",
        "Output": output_file,
        "Verbose": args.verbose,
        "Test Types": "Transition State Optimization",
        "Structures": structure_label,
        "Hessian sweep": args.hessian_sweep,
        "Trust sweep": args.trust_sweep,
        "Param sweep": args.param_sweep,
        "Two-ended": args.two_ended or args.two_ended_only,
    }.items():
        logger.info("  %s: %s", key, value)

    all_results: dict[str, Any] = {
        "backend": available_backends[0] if len(available_backends) == 1 else available_backends,
        "model_name": args.model_name,
        "device": device,
        "local": [],
        "trust_sweep": [],
        "param_sweep": [],
        "two_ended": [],
    }

    results_list: list[dict[str, Any]] = []
    run_local = not args.two_ended_only and not args.trust_sweep and not args.param_sweep

    if args.param_sweep and not args.full_bh28 and not args.bh28_subset:
        logger.error("\n--param-sweep requires --full-bh28 or --bh28-subset")
        return 1

    if args.trust_sweep and not args.two_ended_only:
        for backend in available_backends:
            all_results["trust_sweep"].extend(
                _run_trust_radius_sweep(
                    backend,
                    device,
                    args.model_name,
                    args.verbose,
                    args.freq,
                )
            )
        print_trust_sweep_summary(all_results["trust_sweep"])

    if args.param_sweep and not args.two_ended_only:
        structures = _collect_structures(args.full_bh28, args.bh28_subset, skip_example=True)
        param_sweep_results: list[dict[str, Any]] = []
        for backend in available_backends:
            param_sweep_results.extend(
                _run_param_sweep(
                    backend,
                    device,
                    args.model_name,
                    args.verbose,
                    args.freq,
                    structures,
                    args.force_finite_diff_hessian,
                )
            )
        all_results["param_sweep"] = param_sweep_results
        print_param_sweep_summary(param_sweep_results)
        all_results["recommended_defaults"] = recommend_param_defaults(param_sweep_results)

    if run_local:
        structures = _collect_structures(args.full_bh28, args.bh28_subset, args.skip_example)
        interrupted = False

        for backend in available_backends:
            if interrupted:
                break
            for optimizer in ts_optimizers:
                if interrupted:
                    break
                hessian_freqs = _hessian_freqs_for_optimizer(
                    optimizer,
                    args.hessian_sweep,
                    args.hessian_update_freq,
                )

                for hessian_freq in hessian_freqs:
                    if interrupted:
                        break
                    for reaction, structure_label_name in structures:
                        optimizer_name = optimizer
                        if optimizer in HESSIAN_BASED_OPTIMIZERS and args.hessian_sweep:
                            if hessian_freq is None:
                                optimizer_name = f"{optimizer}_single_hessian"
                            else:
                                optimizer_name = f"{optimizer}_hessian_freq_{hessian_freq}"

                        label = structure_label_name
                        if reaction is not None:
                            label = f"{reaction}_{optimizer_name}"

                        try:
                            results = benchmark_ts_optimizer(
                                backend=backend,
                                optimizer=optimizer,
                                device=device,
                                model_name=args.model_name,
                                verbose=args.verbose,
                                calculate_frequencies=args.freq,
                                hessian_update_freq=hessian_freq,
                                explicit_hessian_update_freq=(
                                    args.hessian_sweep and optimizer in HESSIAN_BASED_OPTIMIZERS
                                ),
                                force_finite_diff_hessian=args.force_finite_diff_hessian,
                                save_optimized_structure=args.save_xyz,
                                structure_label=label,
                                create_structure_func=lambda r=reaction: create_ts_structure(r),
                            )
                            results["optimizer"] = optimizer_name
                            results["hessian_update_freq"] = hessian_freq
                            if reaction is not None:
                                results["reaction"] = reaction
                            results_list.append(results)
                        except KeyboardInterrupt:
                            interrupted = True
                            break
                        except Exception as e:
                            results_list.append(
                                {
                                    "backend": backend,
                                    "optimizer": optimizer_name,
                                    "hessian_update_freq": hessian_freq,
                                    "reaction": reaction,
                                    "device": device,
                                    "test_ts": True,
                                    "available": False,
                                    "error": str(e),
                                    "timings": {},
                                    "optimization_results": {},
                                    "frequency_results": {},
                                },
                            )

        all_results["local"] = results_list

        if args.full_bh28 or args.bh28_subset:
            print_bh28_summary(results_list)
        print_frequency_analysis_summary(results_list)
        print_optimizer_summary(results_list)

    if args.two_ended or args.two_ended_only:
        for backend in available_backends:
            all_results["two_ended"].extend(
                _run_two_ended_benchmarks(
                    backend,
                    device,
                    args.model_name,
                    args.quick_two_ended,
                )
            )
        print_two_ended_summary(all_results["two_ended"])

    atomic_write_json(output_file, all_results)
    logger.info("\nCompleted successfully!")
    logger.info("Total time: %.1f seconds", time.time() - start_time)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Utilities for comparing different Hessian computation methods.

This module provides functions to run multiple Hessian methods and compare
their results, useful for validation and method selection.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from ase import Atoms

from famex.analysis.hessian import DEFAULT_FD_HESSIAN_DELTA, CalculatorProtocol
from famex.analysis.physics_constants import HESSIAN_ASYMMETRY_WARN_THRESHOLD
from famex.analysis.utils import has_calculator_property, validate_indices
from famex.utils.hessian_ops import compute_hessian_metrics, frequencies_from_hessian
from famex.utils.logging import MARK_OK, SEPARATOR_LINE, get_famex_logger

logger = get_famex_logger(__name__)
_compute_quality_metrics = compute_hessian_metrics


def compare_hessian_methods(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    methods: list[str] | None = None,
    delta: float = DEFAULT_FD_HESSIAN_DELTA,
    indices: list[int] | None = None,
    verbose: int = 1,
) -> dict[str, Any]:
    """Compare multiple Hessian computation methods.

    Runs all specified methods and returns comparison results including
    Hessians, timings, and quality metrics.

    Parameters
    ----------
    atoms : Atoms
        Structure to compute Hessian for
    calculator : CalculatorProtocol
        Calculator to use
    methods : list[str], optional
        Methods to compare. If None, tests all available methods.
        Options: 'analytical', 'force_fd', 'energy_fd', 'adaptive'
    delta : float, default 0.01
        Displacement for finite differences (Å)
    indices : list[int], optional
        Indices of atoms to include
    verbose : int, default 1
        Verbosity level

    Returns
    -------
    dict[str, Any]
        Comparison results containing:
        - methods: List of tested method names
        - hessians: Dict mapping method name to Hessian matrix
        - timings: Dict mapping method name to computation time (seconds)
        - metrics: Dict mapping method name to quality metrics
        - recommendations: List of recommended methods

    Examples
    --------
    >>> from ase import Atoms
    >>> atoms = Atoms('H2O', positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
    >>> calc = SomeCalculator()
    >>> results = compare_hessian_methods(atoms, calc, methods=['analytical', 'force_fd'])
    >>> print(f"Methods tested: {results['methods']}")
    >>> print(f"Analytical time: {results['timings']['analytical']:.3f} s")
    """
    # Determine methods to test
    if methods is None:
        methods = []
        # Check for analytical Hessian
        if has_calculator_property(calculator, "hessian"):
            methods.append("analytical")
        # Add FD methods
        methods.extend(["force_fd", "adaptive"])

    hessians = {}
    timings = {}
    metrics = {}
    validated_indices = validate_indices(atoms, indices)
    full_system = len(validated_indices) == len(atoms)
    positions = atoms.get_positions()[validated_indices] if full_system else None
    masses = atoms.get_masses()[validated_indices] if full_system else None

    for method in methods:
        if verbose >= 1:
            logger.info("Testing method: %s", method)

        try:
            start_time = time.perf_counter()
            hessian = _compute_hessian_method(atoms, calculator, method, delta, validated_indices)
            elapsed_time = time.perf_counter() - start_time

            hessians[method] = hessian
            timings[method] = elapsed_time

            # Compute quality metrics (project out rigid modes only for full-system Hessians)
            metric = _compute_quality_metrics(
                hessian,
                positions=positions,
                masses=masses,
            )
            metrics[method] = metric

            if verbose >= 1:
                logger.info("  %s Completed in %.3f s", MARK_OK, elapsed_time)
                logger.info("  RMS value: %.6e eV/Å²", metric["rms_value"])
                logger.info("  Max asymmetry: %.6e eV/Å²", metric["max_asymmetry"])

        except (
            RuntimeError,
            ValueError,
            OSError,
            np.linalg.LinAlgError,
            FloatingPointError,
        ) as e:
            logger.warning("  Failed: %s", e, exc_info=True)
            continue

    # Generate recommendations
    recommendations = _generate_recommendations(hessians, timings, metrics, verbose=verbose)

    return {
        "methods": list(hessians.keys()),
        "hessians": hessians,
        "timings": timings,
        "metrics": metrics,
        "recommendations": recommendations,
        "atoms": atoms,  # Store for frequency comparison
        "indices": validated_indices,
    }


def _compute_hessian_method(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    method: str,
    delta: float,
    indices: list[int] | None,
) -> np.ndarray:
    """Compute Hessian using specified method."""
    from famex.analysis.frequency import FrequencyAnalysis
    from famex.analysis.hessian import HessianCalculator

    if method == "analytical":
        # Try analytical method
        freq_analysis = FrequencyAnalysis(
            atoms, calculator, delta=delta, indices=indices, verbose=0
        )
        return freq_analysis.require_hessian(method="direct")

    elif method == "force_fd":
        # Standard force-based FD
        hessian_calc = HessianCalculator(
            atoms, calculator, delta=delta, method="5point", indices=indices, verbose=0
        )
        return hessian_calc.calculate_numerical_hessian()

    elif method == "energy_fd":
        # Energy-based FD
        from famex.analysis.hessian_energy import EnergyBasedHessianCalculator

        energy_calc = EnergyBasedHessianCalculator(
            atoms, calculator, delta=delta, indices=indices, verbose=0
        )
        return energy_calc.calculate_energy_hessian()

    elif method == "adaptive":
        # Adaptive FD
        hessian_calc = HessianCalculator(
            atoms,
            calculator,
            delta=delta,
            method="5point",
            richardson=True,
            indices=indices,
            verbose=0,
            adaptive_delta=True,
            max_iterations=3,  # Reduce for comparison
        )
        return hessian_calc.calculate_numerical_hessian()

    else:
        msg = f"Unknown method: {method}"
        raise ValueError(msg)


def _generate_recommendations(
    hessians: dict[str, np.ndarray],
    timings: dict[str, float],
    metrics: dict[str, dict[str, float]],
    *,
    verbose: int = 1,
) -> list[str]:
    """Generate recommendations based on comparison results.

    Parameters
    ----------
    hessians : dict[str, np.ndarray]
        Computed Hessians by method
    timings : dict[str, float]
        Computation times by method
    metrics : dict[str, dict[str, float]]
        Quality metrics by method

    Returns
    -------
    list[str]
        List of recommended methods in order of preference
    """
    if len(hessians) == 0:
        return []

    # Score each method (higher is better)
    scores: dict[str, float] = {}

    for method, metric in metrics.items():
        score = 0.0

        # Penalize NaN/Inf
        if metric["has_nan"] or metric["has_inf"]:
            score = -1000
            scores[method] = score
            continue

        # Reward low asymmetry
        if metric["max_asymmetry"] < 1e-6:
            score += 10
        elif metric["max_asymmetry"] < HESSIAN_ASYMMETRY_WARN_THRESHOLD:
            score += 5

        # Reward reasonable condition number
        if metric["condition_number"] < 1e10:
            score += 5

        scores[method] = score

    valid_timings = [
        timings[method] for method, score in scores.items() if score >= 0 and method in timings
    ]
    if valid_timings:
        min_time = min(valid_timings)
        for method, score in scores.items():
            if score >= 0 and method in timings and timings[method] < min_time * 2:
                scores[method] = score + 5

    # Sort by score
    sorted_methods = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # Filter out methods with negative scores
    valid_methods = [method for method, score in sorted_methods if score >= 0]

    if len(valid_methods) > 0 and verbose >= 1:
        logger.info("\nMethod recommendations (best to worst):")
        for i, method in enumerate(valid_methods, 1):
            logger.info("  %s. %s (score: %.1f)", i, method, scores[method])

    return valid_methods


class HessianComparisonReport:
    """Formatted report of Hessian method comparison results."""

    def __init__(self, comparison_results: dict[str, Any]) -> None:
        """Initialize comparison report.

        Parameters
        ----------
        comparison_results : dict[str, Any]
            Results from compare_hessian_methods()
        """
        self.methods = comparison_results["methods"]
        self.hessians = comparison_results["hessians"]
        self.timings = comparison_results["timings"]
        self.metrics = comparison_results["metrics"]
        self.recommendations = comparison_results["recommendations"]
        self.atoms = comparison_results.get("atoms")
        default_indices = list(range(len(self.atoms))) if self.atoms is not None else []
        indices = comparison_results.get("indices")
        self.indices = list(indices) if indices is not None else default_indices

    def print_summary(self) -> None:
        """Print formatted summary of comparison."""
        logger.info("\n%s", SEPARATOR_LINE)
        logger.info("HESSIAN METHOD COMPARISON SUMMARY")
        logger.info("%s", SEPARATOR_LINE)

        for method in self.methods:
            logger.info("\n%s:", method.upper())
            logger.info("  Time: %.4f s", self.timings[method])
            logger.info("  RMS value: %.6e eV/Å²", self.metrics[method]["rms_value"])
            logger.info("  Max asymmetry: %.6e eV/Å²", self.metrics[method]["max_asymmetry"])
            logger.info("  Condition number: %.2e", self.metrics[method]["condition_number"])
            if self.metrics[method]["has_nan"]:
                logger.warning("  Contains NaN values")
            if self.metrics[method]["has_inf"]:
                logger.warning("  Contains Inf values")

        if len(self.recommendations) > 0:
            logger.info("\n%s", SEPARATOR_LINE)
            logger.info("RECOMMENDATIONS:")
            logger.info("%s", SEPARATOR_LINE)
            for i, method in enumerate(self.recommendations, 1):
                logger.info("  %s. %s", i, method)

        logger.info("\n%s", SEPARATOR_LINE)

    def compare_frequencies(self, atoms: Atoms | None = None) -> None:
        """Compare vibrational frequencies from different Hessians.

        Parameters
        ----------
        atoms : Atoms, optional
            Atoms object to use for frequency calculation.
            If None, uses atoms from comparison_results.
        """
        if atoms is None:
            atoms = self.atoms

        if not isinstance(atoms, Atoms):
            logger.warning("Cannot compare frequencies: atoms not available")
            return

        from famex.analysis.frequency import select_vibrational_indices
        from famex.analysis.molecular_properties import determine_degrees_of_freedom

        frequencies_dict = {}
        indices = self.indices if self.indices else list(range(len(atoms)))
        full_system = len(indices) == len(atoms)
        nfree = determine_degrees_of_freedom(atoms, indices) if full_system else 0

        for method, hessian in self.hessians.items():
            try:
                frequencies, _ = frequencies_from_hessian(
                    hessian, atoms, indices, project_tr=full_system
                )
                keep_idx = select_vibrational_indices(frequencies, nfree)
                frequencies_dict[method] = np.sort(frequencies[keep_idx])
            except (
                RuntimeError,
                ValueError,
                OSError,
                TypeError,
                np.linalg.LinAlgError,
                FloatingPointError,
            ) as e:
                logger.warning("Failed to compute frequencies for %s: %s", method, e, exc_info=True)
                continue

        if len(frequencies_dict) < 2:
            logger.warning("Need at least 2 methods to compare frequencies")
            return

        logger.info("\n%s", SEPARATOR_LINE)
        logger.info("FREQUENCY COMPARISON")
        logger.info("%s", SEPARATOR_LINE)

        # Use first method as reference
        ref_method = self.methods[0]
        if ref_method not in frequencies_dict:
            ref_method = list(frequencies_dict.keys())[0]

        ref_freqs = frequencies_dict[ref_method]

        for method in self.methods:
            if method not in frequencies_dict or method == ref_method:
                continue

            freqs = frequencies_dict[method]
            diff = freqs - ref_freqs
            rms_diff = np.sqrt(np.mean(diff**2))

            logger.info("\n%s vs %s:", method, ref_method)
            logger.info("  RMS difference: %.2f cm⁻¹", rms_diff)
            logger.info("  Max difference: %.2f cm⁻¹", np.max(np.abs(diff)))


__all__ = [
    "compare_hessian_methods",
    "HessianComparisonReport",
]

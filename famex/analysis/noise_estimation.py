"""Noise estimation utilities for Hessian calculations.

This module provides functions to measure and analyze numerical noise in
force and energy calculations. This information is used by adaptive Hessian
calculation strategies to select optimal methods and parameters.
"""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.hessian import CalculatorProtocol
from famex.analysis.physics_constants import (
    ADAPTIVE_FD_DELTA_RANGE,
    DEFAULT_ADAPTIVE_FD_MAX_ITER,
    DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
    DEFAULT_NOISE_PERTURBATION,
    DEFAULT_NOISE_SAMPLES,
    DEFAULT_TARGET_FORCE_NOISE,
)
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.analysis.utils import validate_adaptive_delta_params, validate_indices
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_positive_int

logger = get_famex_logger(__name__)

_RICHARDSON_ORDERS: dict[str, int] = {
    "forward": 1,
    "central": 2,
    "5point": 4,
    "7point": 6,
}


def estimate_richardson_noise(
    hessian1: NDArray[np.float64],
    hessian2: NDArray[np.float64],
    order: int = 2,
) -> float:
    """Estimate noise level by comparing Hessians at different deltas.

    Uses Richardson extrapolation error as a proxy for noise. For a p-th order
    scheme with step halving (δ vs δ/2), the extrapolation factor is 2^p. Any
    deviation from expected scaling indicates noise or truncation error.

    Parameters
    ----------
    hessian1 : np.ndarray
        Hessian computed at larger delta
    hessian2 : np.ndarray
        Hessian computed at smaller delta (typically delta/2)
    order : int, default 2
        Accuracy order p of the finite-difference scheme (1 for forward,
        2 for central, 4 for 5-point, 6 for 7-point).

    Returns
    -------
    float
        Estimated RMS noise level in eV/Å²

    Examples
    --------
    >>> # Compute Hessians at different deltas
    >>> H_01 = compute_hessian(atoms, calc, delta=0.01)
    >>> H_005 = compute_hessian(atoms, calc, delta=0.005)
    >>> noise = estimate_richardson_noise(H_01, H_005)
    >>> print(f"Estimated noise: {noise:.2e} eV/Å²")
    """
    order = require_positive_int("order", order)

    h1 = np.asarray(hessian1, dtype=np.float64)
    h2 = np.asarray(hessian2, dtype=np.float64)
    if h1.shape != h2.shape:
        raise ValueError(f"hessian1 shape {h1.shape} does not match hessian2 shape {h2.shape}")
    if h1.size == 0:
        raise ValueError("Hessian arrays must be non-empty")

    factor = float(2 ** int(order))
    truncation_error = (h1 - h2) / (factor - 1.0)
    noise_estimate = np.sqrt(np.mean(truncation_error * truncation_error))

    return float(noise_estimate)


def estimate_force_noise(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    n_samples: int = DEFAULT_NOISE_SAMPLES,
    perturbation_size: float = DEFAULT_NOISE_PERTURBATION,
    indices: list[int] | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate noise level in force calculations from small perturbations.

    This helps detect if the calculator has inherent noise that will
    contaminate finite difference Hessians. The method makes multiple
    tiny random perturbations and measures force consistency.

    Parameters
    ----------
    atoms : Atoms
        Structure to test
    calculator : CalculatorProtocol
        Calculator compatible with ASE
    n_samples : int, default 5
        Number of random perturbations to test
    perturbation_size : float, default 1e-5
        Size of random perturbations in Å
    indices : list[int], optional
        Indices of atoms to include in noise estimation
        If None, all atoms are included
    rng : numpy.random.Generator, optional
        Random generator for reproducible perturbations

    Returns
    -------
    float
        Estimated RMS noise in forces (eV/Å)

    Examples
    --------
    >>> noise = estimate_force_noise(atoms, calc, n_samples=10)
    >>> if noise > 1e-4:
    ...     print("High force noise detected, may affect FD Hessians")
    """
    if len(atoms) == 0:
        raise ValueError("Atoms object must contain at least one atom")
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, (int, np.integer))
        or int(n_samples) <= 0
    ):
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    if (
        isinstance(perturbation_size, bool)
        or not np.isfinite(perturbation_size)
        or perturbation_size <= 0
    ):
        raise ValueError(
            f"perturbation_size must be positive and finite, got {perturbation_size!r}"
        )

    indices = validate_indices(atoms, indices)
    generator = rng if rng is not None else np.random.default_rng()
    raw_calculator = unwrap_symmetry_calculator(calculator)

    # Get reference forces (unconstrained PES)
    atoms_ref = atoms.copy()
    atoms_ref.set_constraint()
    atoms_ref.calc = raw_calculator
    forces_ref = np.asarray(atoms_ref.get_forces(), dtype=np.float64)[indices].flatten()
    if not np.all(np.isfinite(forces_ref)):
        raise RuntimeError("Calculator returned non-finite reference forces.")

    n_samp = int(n_samples)
    selected_idx = np.asarray(indices, dtype=np.intp)
    perturbations: list[NDArray[np.float64]] = []
    for _ in range(n_samp):
        perturb = np.zeros_like(atoms.positions, dtype=np.float64)
        perturb[selected_idx] = generator.normal(
            0.0, float(perturbation_size), size=(len(selected_idx), 3)
        )
        perturbations.append(perturb)

    sum_sq = 0.0
    total_elements = 0

    use_batch = getattr(raw_calculator, "supports_batch_evaluation", False) is True and callable(
        getattr(raw_calculator, "calculate_batch", None)
    )
    batch_succeeded = False
    if use_batch:
        displaced: list[Atoms] = []
        for perturb in perturbations:
            atoms_plus = atoms.copy()
            atoms_plus.set_constraint()
            atoms_plus.positions = atoms.positions + perturb
            displaced.append(atoms_plus)

            atoms_minus = atoms.copy()
            atoms_minus.set_constraint()
            atoms_minus.positions = atoms.positions - perturb
            displaced.append(atoms_minus)

        try:
            batch_fn = raw_calculator.calculate_batch
            batch_results: list[dict[str, object]] = []
            for start in range(0, len(displaced), DEFAULT_HESSIAN_BATCH_CHUNK_SIZE):
                batch_results.extend(
                    batch_fn(
                        displaced[start : start + DEFAULT_HESSIAN_BATCH_CHUNK_SIZE],
                        properties=["forces"],
                    )
                )
            if len(batch_results) == 2 * n_samp:
                batch_succeeded = True
                for i in range(n_samp):
                    raw_plus = batch_results[2 * i].get("forces")
                    raw_minus = batch_results[2 * i + 1].get("forces")
                    if raw_plus is None or raw_minus is None:
                        continue
                    forces_plus = np.asarray(raw_plus, dtype=np.float64)[selected_idx].flatten()
                    forces_minus = np.asarray(raw_minus, dtype=np.float64)[selected_idx].flatten()
                    if not (np.all(np.isfinite(forces_plus)) and np.all(np.isfinite(forces_minus))):
                        logger.debug("Non-finite forces for perturbation sample %s, skipping", i)
                        continue
                    residual = 0.5 * (forces_plus + forces_minus) - forces_ref
                    sum_sq += float(np.dot(residual, residual))
                    total_elements += residual.size
        except (RuntimeError, ValueError, OSError):
            logger.debug("Batch force noise evaluation failed; falling back to serial sampling")
            sum_sq = 0.0
            total_elements = 0
            batch_succeeded = False

    if not batch_succeeded:
        for i, perturb in enumerate(perturbations):
            try:
                atoms_plus = atoms.copy()
                atoms_plus.set_constraint()
                atoms_plus.positions = atoms.positions + perturb
                atoms_plus.calc = raw_calculator
                forces_plus = np.asarray(atoms_plus.get_forces(), dtype=np.float64)[
                    selected_idx
                ].flatten()

                atoms_minus = atoms.copy()
                atoms_minus.set_constraint()
                atoms_minus.positions = atoms.positions - perturb
                atoms_minus.calc = raw_calculator
                forces_minus = np.asarray(atoms_minus.get_forces(), dtype=np.float64)[
                    selected_idx
                ].flatten()

                if not (np.all(np.isfinite(forces_plus)) and np.all(np.isfinite(forces_minus))):
                    logger.debug("Non-finite forces for perturbation sample %s, skipping", i)
                    continue

                # Symmetric ±δ cancels H·δ; residual has variance (1/4 + 1/4 + 1) * σ_F² = 1.5 * σ_F².
                residual = 0.5 * (forces_plus + forces_minus) - forces_ref
                sum_sq += float(np.dot(residual, residual))
                total_elements += residual.size
            except (RuntimeError, ValueError, OSError):
                logger.debug("Force calculation failed for perturbation sample %s, skipping", i)
                continue

    if total_elements == 0:
        msg = "All force noise samples failed. Cannot estimate noise."
        raise RuntimeError(msg)

    rms_residual = math.sqrt(sum_sq / total_elements)
    return float(rms_residual / math.sqrt(1.5))


def _search_optimal_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta_range: tuple[float, float] = ADAPTIVE_FD_DELTA_RANGE,
    method: str = "central",
    target_noise: float = DEFAULT_TARGET_FORCE_NOISE,
    max_iterations: int = DEFAULT_ADAPTIVE_FD_MAX_ITER,
    indices: list[int] | None = None,
    n_workers: int | None = None,
    verbose: int = 0,
) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
    """Search for optimal delta and return ``(delta, noise, H(delta), H(delta/2))``.

    Uses golden-section bracketing in log-delta space so both truncation-dominated
    (large delta) and force-noise-dominated (small delta) regimes converge toward
    the minimum-noise step size across the full ``delta_range``.
    """
    min_delta, max_delta = validate_adaptive_delta_params(delta_range, target_noise, max_iterations)

    if method not in _RICHARDSON_ORDERS:
        supported = ", ".join(f"'{m}'" for m in _RICHARDSON_ORDERS)
        msg = f"Unknown method '{method}', use one of {supported}"
        raise ValueError(msg)

    indices = validate_indices(atoms, indices)
    order = _RICHARDSON_ORDERS[method]

    best_delta: float | None = None
    best_noise = float("inf")
    best_hessian_current: NDArray[np.float64] | None = None
    best_hessian_half: NDArray[np.float64] | None = None

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    log_low = math.log(min_delta)
    log_high = math.log(max_delta)

    x1 = log_high - phi * (log_high - log_low)
    x2 = log_low + phi * (log_high - log_low)
    noise1: float | None = None
    noise2: float | None = None
    eval1_done = False
    eval2_done = False
    hessian_cache: dict[float, NDArray[np.float64]] = {}

    log_progress = logger.info if verbose >= 1 else logger.debug

    def _eval_cached(step_delta: float) -> NDArray[np.float64]:
        key = round(float(step_delta), 12)
        cached = hessian_cache.get(key)
        if cached is not None:
            return cached
        computed = _compute_hessian_at_delta(
            atoms, calculator, step_delta, method, indices, n_workers=n_workers
        )
        hessian_cache[key] = computed
        return computed

    for iteration in range(int(max_iterations)):
        if not eval1_done:
            slot = 1
            current_delta = math.exp(x1)
        elif not eval2_done:
            slot = 2
            current_delta = math.exp(x2)
        else:
            break

        half_delta = current_delta / 2.0
        log_progress(
            "Iteration %s: trying delta=%.4f, half=%.4f",
            iteration + 1,
            current_delta,
            half_delta,
        )

        noise_estimate: float | None = None
        try:
            hessian_current = _eval_cached(current_delta)
            hessian_half = _eval_cached(half_delta)

            noise_estimate = estimate_richardson_noise(hessian_current, hessian_half, order=order)
            if not np.isfinite(noise_estimate):
                raise ValueError(f"Non-finite Richardson noise estimate: {noise_estimate}")

            log_progress("Noise estimate: %.2e eV/Å²", noise_estimate)

            if noise_estimate < best_noise:
                best_noise = noise_estimate
                best_delta = current_delta
                best_hessian_current = hessian_current
                best_hessian_half = hessian_half

            if noise_estimate <= target_noise:
                break

        except (
            RuntimeError,
            ValueError,
            OSError,
            np.linalg.LinAlgError,
            FloatingPointError,
        ) as e:
            logger.warning("Failed to compute at delta=%.4f: %s", current_delta, e, exc_info=True)
            noise_estimate = None

        if slot == 1:
            noise1 = noise_estimate
            eval1_done = True
        else:
            noise2 = noise_estimate
            eval2_done = True

        if eval1_done and eval2_done:
            if noise1 is None and noise2 is None:
                log_high = x1
                x1 = log_high - phi * (log_high - log_low)
                x2 = log_low + phi * (log_high - log_low)
                noise1 = None
                noise2 = None
                eval1_done = False
                eval2_done = False
            elif noise2 is None or (noise1 is not None and noise1 <= noise2):
                log_high = x2
                x2 = x1
                noise2 = noise1
                eval2_done = True
                x1 = log_high - phi * (log_high - log_low)
                noise1 = None
                eval1_done = False
            else:
                log_low = x1
                x1 = x2
                noise1 = noise2
                eval1_done = True
                x2 = log_low + phi * (log_high - log_low)
                noise2 = None
                eval2_done = False

            if math.exp(log_high) - math.exp(log_low) < min_delta * 0.1:
                break

    if best_delta is None or best_hessian_current is None or best_hessian_half is None:
        raise RuntimeError(
            "All adaptive delta iterations failed; could not estimate optimal delta."
        )

    log_progress("Final delta: %.4f, noise: %.2e eV/Å²", best_delta, best_noise)

    return best_delta, best_noise, best_hessian_current, best_hessian_half


def estimate_optimal_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta_range: tuple[float, float] = ADAPTIVE_FD_DELTA_RANGE,
    method: str = "central",
    target_noise: float = DEFAULT_TARGET_FORCE_NOISE,
    max_iterations: int = DEFAULT_ADAPTIVE_FD_MAX_ITER,
    indices: list[int] | None = None,
    verbose: int = 0,
    n_workers: int | None = None,
) -> tuple[float, float]:
    """Estimate optimal delta for finite difference Hessian calculation.

    Uses golden-section search in log-delta space with order-matched Richardson
    extrapolation error to find a delta that achieves ``target_noise`` or
    minimizes estimated noise.

    Parameters
    ----------
    atoms : Atoms
        Structure to test
    calculator : CalculatorProtocol
        Calculator compatible with ASE
    delta_range : tuple[float, float], default (0.001, 0.05)
        (min_delta, max_delta) search range with ``0 < min_delta < max_delta``
    method : str, default "central"
        FD method to use ('forward', 'central', '5point', or '7point')
    target_noise : float, default 1e-5
        Target noise level in eV/Å²
    max_iterations : int, default 5
        Maximum search iterations (>= 1)
    indices : list[int], optional
        Indices of atoms to include
        If None, all atoms are included
    verbose : int, default 0
        Verbosity level (0 logs progress at DEBUG, >= 1 logs at INFO)
    n_workers : int, optional
        Number of parallel worker threads forwarded to ``HessianCalculator``

    Returns
    -------
    tuple[float, float]
        (optimal_delta, estimated_noise)

    Raises
    ------
    ValueError
        If ``delta_range``, ``method``, ``max_iterations``, or ``target_noise`` is invalid
    RuntimeError
        If all adaptive iterations fail

    Examples
    --------
    >>> opt_delta, noise = estimate_optimal_delta(atoms, calc, delta_range=(0.001, 0.05))
    >>> hessian_calc = HessianCalculator(atoms, calc, delta=opt_delta)
    >>> hessian = hessian_calc.calculate_numerical_hessian()
    """
    best_delta, best_noise, _h_cur, _h_half = _search_optimal_delta(
        atoms=atoms,
        calculator=calculator,
        delta_range=delta_range,
        method=method,
        target_noise=target_noise,
        max_iterations=max_iterations,
        indices=indices,
        n_workers=n_workers,
        verbose=verbose,
    )
    return best_delta, best_noise


def _compute_hessian_at_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta: float,
    method: str,
    indices: list[int],
    n_workers: int | None = None,
) -> NDArray[np.float64]:
    """Compute Hessian at a specific delta.

    Parameters
    ----------
    atoms : Atoms
        Structure
    calculator : CalculatorProtocol
        Calculator
    delta : float
        Step size
    method : str
        Finite difference method name
    indices : list[int]
        Atom indices to include
    n_workers : int, optional
        Number of parallel worker threads

    Returns
    -------
    np.ndarray
        Hessian matrix
    """
    from famex.analysis.hessian import HessianCalculator

    hessian_calc = HessianCalculator(
        atoms=atoms,
        calculator=calculator,
        delta=delta,
        method=method,
        indices=indices,
        verbose=0,
        n_workers=n_workers,
    )
    return hessian_calc.calculate_numerical_hessian()


__all__ = [
    "estimate_richardson_noise",
    "estimate_force_noise",
    "estimate_optimal_delta",
]

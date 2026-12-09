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
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.analysis.utils import validate_adaptive_delta_params, validate_indices
from famex.utils.logging import get_famex_logger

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
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or int(order) < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")

    factor = float(2 ** int(order))
    extrapolated = (factor * hessian2 - hessian1) / (factor - 1.0)

    # Estimate truncation error from Richardson
    truncation_error = np.abs(hessian2 - extrapolated)

    # RMS of truncation error across matrix
    noise_estimate = np.sqrt(np.mean(truncation_error**2))

    return float(noise_estimate)


def estimate_force_noise(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    n_samples: int = 5,
    perturbation_size: float = 1e-5,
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
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, (int, np.integer))
        or int(n_samples) <= 0
    ):
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    if not np.isfinite(perturbation_size) or perturbation_size <= 0:
        raise ValueError(f"perturbation_size must be positive and finite, got {perturbation_size}")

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

    noise_samples = []

    for i in range(int(n_samples)):
        perturb = generator.normal(0, perturbation_size, atoms.positions.shape)

        try:
            atoms_plus = atoms.copy()
            atoms_plus.set_constraint()
            atoms_plus.positions = atoms.positions + perturb
            atoms_plus.calc = raw_calculator
            forces_plus = np.asarray(atoms_plus.get_forces(), dtype=np.float64)[indices].flatten()

            atoms_minus = atoms.copy()
            atoms_minus.set_constraint()
            atoms_minus.positions = atoms.positions - perturb
            atoms_minus.calc = raw_calculator
            forces_minus = np.asarray(atoms_minus.get_forces(), dtype=np.float64)[indices].flatten()

            if not (np.all(np.isfinite(forces_plus)) and np.all(np.isfinite(forces_minus))):
                logger.debug("Non-finite forces for perturbation sample %s, skipping", i)
                continue

            # Symmetric ±δ cancels H·δ; residual is noise / higher-order terms.
            noise = np.abs(0.5 * (forces_plus + forces_minus) - forces_ref)
            noise_samples.append(noise)
        except (RuntimeError, ValueError, OSError):
            logger.debug("Force calculation failed for perturbation sample %s, skipping", i)
            continue

    if len(noise_samples) == 0:
        msg = "All force noise samples failed. Cannot estimate noise."
        raise RuntimeError(msg)

    noise_array = np.array(noise_samples)
    rms_noise = np.sqrt(np.mean(noise_array**2))

    return float(rms_noise)


def _search_optimal_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta_range: tuple[float, float] = (0.001, 0.05),
    method: str = "central",
    target_noise: float = 1e-5,
    max_iterations: int = 5,
    indices: list[int] | None = None,
    n_workers: int | None = None,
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
        logger.info(
            "Iteration %s: trying delta=%.4f, half=%.4f",
            iteration + 1,
            current_delta,
            half_delta,
        )

        noise_estimate: float | None = None
        try:
            hessian_current = _compute_hessian_at_delta(
                atoms, calculator, current_delta, method, indices, n_workers=n_workers
            )
            hessian_half = _compute_hessian_at_delta(
                atoms, calculator, half_delta, method, indices, n_workers=n_workers
            )

            noise_estimate = estimate_richardson_noise(hessian_current, hessian_half, order=order)
            if not np.isfinite(noise_estimate):
                raise ValueError(f"Non-finite Richardson noise estimate: {noise_estimate}")

            logger.info("Noise estimate: %.2e eV/Å²", noise_estimate)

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

    logger.info("Final delta: %.4f, noise: %.2e eV/Å²", best_delta, best_noise)

    return best_delta, best_noise, best_hessian_current, best_hessian_half


def estimate_optimal_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta_range: tuple[float, float] = (0.001, 0.05),
    method: str = "central",
    target_noise: float = 1e-5,
    max_iterations: int = 5,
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
        Verbosity level (retained for API compatibility)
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
    _ = verbose
    best_delta, best_noise, _h_cur, _h_half = _search_optimal_delta(
        atoms=atoms,
        calculator=calculator,
        delta_range=delta_range,
        method=method,
        target_noise=target_noise,
        max_iterations=max_iterations,
        indices=indices,
        n_workers=n_workers,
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

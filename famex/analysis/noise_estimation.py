"""Noise estimation and adaptive step-size selection for finite-difference Hessians."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.hessian import (
    _RICHARDSON_DELTA_RTOL,
    RICHARDSON_ORDERS,
    HessianCalculator,
)
from famex.analysis.physics_constants import (
    ADAPTIVE_FD_DELTA_RANGE,
    DEFAULT_ADAPTIVE_FD_MAX_ITER,
    DEFAULT_NOISE_PERTURBATION,
    DEFAULT_NOISE_SAMPLES,
    DEFAULT_TARGET_FORCE_NOISE,
)
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.analysis.utils import (
    CalculatorProtocol,
    evaluate_batch_forces,
    unconstrained_atoms_copy,
    validate_adaptive_delta_params,
    validate_indices,
)
from famex.core.exceptions import CALCULATION_ERRORS
from famex.potentials.torchsim_batch import check_calculator_batch_support
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    is_finite_number,
    require_non_empty_molecular_atoms,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)
_DELTA_SEARCH_STOP_FRACTION = 0.1  # Stop golden-section search when interval < 0.1 * min_delta
# Symmetric ±δ cancels H·δ; residual 0.5*(F+ + F-) - F0 has variance (1/4 + 1/4 + 1) * σ_F².
_SYMMETRIC_PERTURBATION_VARIANCE_FACTOR = 1.5


class AdaptiveDeltaResult(NamedTuple):
    """Structured result from :func:`search_optimal_delta` (tuple-unpackable)."""

    delta: float
    half_delta: float
    noise: float
    hessian: NDArray[np.float64]
    hessian_half: NDArray[np.float64]
    asymmetry: float | None
    asymmetry_half: float | None


def estimate_richardson_noise(
    hessian1: NDArray[np.float64],
    hessian2: NDArray[np.float64],
    order: int = 2,
    *,
    ratio: float = 2.0,
) -> float:
    """Estimate RMS Hessian truncation/noise error from two step sizes ``r = delta1 / delta2``."""
    order = require_positive_int("order", order)
    if not is_finite_number(ratio) or float(ratio) <= 1.0 + _RICHARDSON_DELTA_RTOL:
        raise ValueError(f"ratio must be finite and > 1.0, got {ratio!r}")

    h1 = np.asarray(hessian1, dtype=np.float64)
    h2 = np.asarray(hessian2, dtype=np.float64)
    if h1.shape != h2.shape:
        raise ValueError(f"hessian1 shape {h1.shape} does not match hessian2 shape {h2.shape}")
    if h1.size == 0:
        raise ValueError("Hessian arrays must be non-empty")

    factor = float(ratio) ** int(order)
    truncation_error = (h1 - h2) / (factor - 1.0)
    return float(np.sqrt(np.mean(truncation_error * truncation_error)))


def estimate_force_noise(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    n_samples: int = DEFAULT_NOISE_SAMPLES,
    perturbation_size: float = DEFAULT_NOISE_PERTURBATION,
    indices: list[int] | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate RMS force noise (eV/Å) from symmetric ± random perturbations."""
    require_non_empty_molecular_atoms(atoms, context="estimate_force_noise")
    n_samp = require_positive_int("n_samples", n_samples)
    pert_size = require_positive_float("perturbation_size", perturbation_size)

    indices = validate_indices(atoms, indices)
    generator = rng if rng is not None else np.random.default_rng()
    raw_calculator = unwrap_symmetry_calculator(calculator)

    atoms_ref = atoms.copy()
    atoms_ref.set_constraint()
    selected_idx = np.asarray(indices, dtype=np.intp)
    perturbations: list[NDArray[np.float64]] = []
    for _ in range(n_samp):
        perturb = np.zeros_like(atoms.positions, dtype=np.float64)
        perturb[selected_idx] = generator.normal(0.0, pert_size, size=(len(selected_idx), 3))
        perturbations.append(perturb)

    def _accumulate(
        raw_plus: object,
        raw_minus: object,
        forces_ref: NDArray[np.float64],
        sample_idx: int,
    ) -> tuple[float, int]:
        forces_plus = np.asarray(raw_plus, dtype=np.float64)[selected_idx].flatten()
        forces_minus = np.asarray(raw_minus, dtype=np.float64)[selected_idx].flatten()
        if not (np.all(np.isfinite(forces_plus)) and np.all(np.isfinite(forces_minus))):
            logger.debug("Non-finite forces for perturbation sample %s, skipping", sample_idx)
            return 0.0, 0
        # Symmetric ±δ cancels H·δ; residual has variance (1/4 + 1/4 + 1) * σ_F² = 1.5 * σ_F².
        residual = 0.5 * (forces_plus + forces_minus) - forces_ref
        return float(np.dot(residual, residual)), int(residual.size)

    def _perturbed(perturb: NDArray[np.float64], sign: float, calc: Any | None = None) -> Atoms:
        return unconstrained_atoms_copy(
            atoms, positions=atoms.positions + sign * perturb, calc=calc
        )

    sum_sq = 0.0
    total_elements = 0
    succeeded_samples = 0
    batch_succeeded = False

    def _record_sample(
        raw_plus: object,
        raw_minus: object,
        forces_ref: NDArray[np.float64],
        sample_idx: int,
    ) -> None:
        nonlocal sum_sq, total_elements, succeeded_samples
        sq, elems = _accumulate(raw_plus, raw_minus, forces_ref, sample_idx)
        if elems > 0:
            sum_sq += sq
            total_elements += elems
            succeeded_samples += 1

    if check_calculator_batch_support(raw_calculator):
        displaced = [_perturbed(p, s) for p in perturbations for s in (1.0, -1.0)]
        try:
            batch_forces = evaluate_batch_forces([atoms_ref, *displaced], raw_calculator)
            forces_ref_batch = np.asarray(batch_forces[0], dtype=np.float64)[selected_idx].flatten()
            for i in range(n_samp):
                _record_sample(
                    batch_forces[1 + 2 * i], batch_forces[2 + 2 * i], forces_ref_batch, i
                )
            batch_succeeded = total_elements > 0
        except CALCULATION_ERRORS:
            logger.debug("Batch force noise evaluation failed; falling back to serial sampling")
            sum_sq = 0.0
            total_elements = 0
            succeeded_samples = 0

    if not batch_succeeded:
        atoms_ref.calc = raw_calculator
        forces_ref = np.asarray(atoms_ref.get_forces(), dtype=np.float64)[selected_idx].flatten()
        if not np.all(np.isfinite(forces_ref)):
            raise RuntimeError("Calculator returned non-finite reference forces.")
        for i, perturb in enumerate(perturbations):
            try:
                atoms_plus = _perturbed(perturb, 1.0, calc=raw_calculator)
                atoms_minus = _perturbed(perturb, -1.0, calc=raw_calculator)
                _record_sample(atoms_plus.get_forces(), atoms_minus.get_forces(), forces_ref, i)
            except CALCULATION_ERRORS:
                logger.debug("Force calculation failed for perturbation sample %s, skipping", i)

    if total_elements == 0:
        raise RuntimeError("All force noise samples failed. Cannot estimate noise.")
    if succeeded_samples < n_samp:
        logger.warning(
            "Force noise estimation succeeded for only %d/%d samples.",
            succeeded_samples,
            n_samp,
        )

    return float(
        math.sqrt(sum_sq / total_elements) / math.sqrt(_SYMMETRIC_PERTURBATION_VARIANCE_FACTOR)
    )


def search_optimal_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta_range: tuple[float, float] = ADAPTIVE_FD_DELTA_RANGE,
    method: str = "central",
    target_noise: float = DEFAULT_TARGET_FORCE_NOISE,
    max_iterations: int = DEFAULT_ADAPTIVE_FD_MAX_ITER,
    indices: list[int] | None = None,
    n_workers: int | None = None,
    verbose: int = 0,
    allow_batch: bool = True,
) -> AdaptiveDeltaResult:
    """Golden-section search in log-delta space for the minimum-noise FD step size."""
    require_non_empty_molecular_atoms(atoms, context="search_optimal_delta")
    min_delta, max_delta = validate_adaptive_delta_params(delta_range, target_noise, max_iterations)
    if n_workers is not None:
        n_workers = require_positive_int("n_workers", n_workers)
    if method not in RICHARDSON_ORDERS:
        supported = ", ".join(f"'{m}'" for m in RICHARDSON_ORDERS)
        raise ValueError(f"Unknown method '{method}', use one of {supported}")

    indices = validate_indices(atoms, indices)
    order = RICHARDSON_ORDERS[method]

    best: AdaptiveDeltaResult | None = None
    search_low = 2.0 * min_delta if max_delta > 2.0 * min_delta else min_delta
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    log_low, log_high = math.log(search_low), math.log(max_delta)

    x1 = log_high - phi * (log_high - log_low)
    x2 = log_low + phi * (log_high - log_low)
    noise1: float | None = None
    noise2: float | None = None
    eval1_done = False
    eval2_done = False
    hessian_cache: dict[str, tuple[NDArray[np.float64], float | None]] = {}
    log_progress = logger.info if verbose >= 1 else logger.debug

    def _eval_cached(step_delta: float) -> tuple[NDArray[np.float64], float | None]:
        key = f"{float(step_delta):.12g}"
        cached = hessian_cache.get(key)
        if cached is not None:
            return cached
        computed = _compute_hessian_at_delta(
            atoms,
            calculator,
            step_delta,
            method,
            indices,
            n_workers=n_workers,
            allow_batch=allow_batch,
        )
        hessian_cache[key] = computed
        return computed

    for iteration in range(int(max_iterations)):
        if not eval1_done:
            slot, current_delta = 1, math.exp(x1)
        else:
            slot, current_delta = 2, math.exp(x2)

        half_delta = max(current_delta / 2.0, min_delta)
        ratio = current_delta / half_delta
        log_progress(
            "Iteration %s: trying delta=%.4f, half=%.4f (ratio=%.3f)",
            iteration + 1,
            current_delta,
            half_delta,
            ratio,
        )

        noise_estimate: float | None = None
        try:
            hessian_current, asym_current = _eval_cached(current_delta)
            hessian_half, asym_half = _eval_cached(half_delta)
            noise_estimate = estimate_richardson_noise(
                hessian_current, hessian_half, order=order, ratio=ratio
            )
            if not np.isfinite(noise_estimate):
                raise ValueError(f"Non-finite Richardson noise estimate: {noise_estimate}")
            log_progress("Noise estimate: %.2e eV/Å²", noise_estimate)

            if best is None or noise_estimate < best.noise:
                best = AdaptiveDeltaResult(
                    delta=current_delta,
                    half_delta=half_delta,
                    noise=noise_estimate,
                    hessian=hessian_current,
                    hessian_half=hessian_half,
                    asymmetry=asym_current,
                    asymmetry_half=asym_half,
                )
            if noise_estimate <= target_noise:
                break
        except CALCULATION_ERRORS as exc:
            logger.warning("Failed to compute at delta=%.4f: %s", current_delta, exc, exc_info=True)
            noise_estimate = None

        if slot == 1:
            noise1, eval1_done = noise_estimate, True
        else:
            noise2, eval2_done = noise_estimate, True

        if eval1_done and eval2_done:
            if noise1 is None and noise2 is None:
                log_high = x1
                x1 = log_high - phi * (log_high - log_low)
                x2 = log_low + phi * (log_high - log_low)
                noise1 = noise2 = None
                eval1_done = eval2_done = False
            elif noise2 is None or (noise1 is not None and noise1 <= noise2):
                log_high, x2, noise2, eval2_done = x2, x1, noise1, True
                x1, noise1, eval1_done = log_high - phi * (log_high - log_low), None, False
            else:
                log_low, x1, noise1, eval1_done = x1, x2, noise2, True
                x2, noise2, eval2_done = log_low + phi * (log_high - log_low), None, False

            if math.exp(log_high) - math.exp(log_low) < min_delta * _DELTA_SEARCH_STOP_FRACTION:
                break

    if best is None:
        raise RuntimeError(
            "All adaptive delta iterations failed; could not estimate optimal delta."
        )
    log_progress(
        "Final delta: %.4f (coarse %.4f), noise: %.2e eV/Å²",
        best.half_delta,
        best.delta,
        best.noise,
    )
    return best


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
    """Estimate optimal delta for finite difference Hessian calculation."""
    res = search_optimal_delta(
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
    return res.half_delta, res.noise


def _compute_hessian_at_delta(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta: float,
    method: str,
    indices: list[int],
    n_workers: int | None = None,
    *,
    allow_batch: bool = True,
) -> tuple[NDArray[np.float64], float | None]:
    hessian_calc = HessianCalculator(
        atoms=atoms,
        calculator=calculator,
        delta=delta,
        method=method,
        indices=indices,
        verbose=0,
        n_workers=n_workers,
    )
    return (
        hessian_calc.calculate_numerical_hessian(allow_batch=allow_batch),
        hessian_calc.last_raw_asymmetry,
    )


__all__ = [
    "AdaptiveDeltaResult",
    "estimate_force_noise",
    "estimate_optimal_delta",
    "estimate_richardson_noise",
    "search_optimal_delta",
]

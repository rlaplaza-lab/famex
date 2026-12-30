"""Noise estimation and adaptive step-size selection for finite-difference Hessians."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.hessian import (
    RICHARDSON_ORDERS,
    HessianCalculator,
    richardson_error,
    rms_error,
)
from famex.analysis.physics_constants import (
    ADAPTIVE_FD_DELTA_RANGE,
    DEFAULT_ADAPTIVE_FD_MAX_ITER,
    DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
    DEFAULT_NOISE_PERTURBATION,
    DEFAULT_NOISE_SAMPLES,
    DEFAULT_TARGET_FORCE_NOISE,
)
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.analysis.utils import (
    CalculatorProtocol,
    unconstrained_atoms_copy,
    validate_adaptive_delta_params,
    validate_indices,
)
from famex.core.exceptions import CALCULATION_ERRORS
from famex.optimizers.batched_opt import BatchedMLIPEvaluator
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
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
    raw_hessian: NDArray[np.float64]
    raw_hessian_half: NDArray[np.float64]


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
    selected_idx = np.asarray(indices, dtype=np.intp)

    atoms_batch: list[Atoms] = [unconstrained_atoms_copy(atoms)]
    for _ in range(n_samp):
        perturb = np.zeros_like(atoms.positions, dtype=np.float64)
        perturb[selected_idx] = generator.normal(0.0, pert_size, size=(len(selected_idx), 3))
        atoms_batch.append(unconstrained_atoms_copy(atoms, positions=atoms.positions + perturb))
        atoms_batch.append(unconstrained_atoms_copy(atoms, positions=atoms.positions - perturb))

    evaluator = BatchedMLIPEvaluator(raw_calculator, chunk_size=DEFAULT_HESSIAN_BATCH_CHUNK_SIZE)
    _, forces_all, valid = evaluator.evaluate(atoms_batch, properties=("forces",))
    if not valid[0]:
        raise RuntimeError("Calculator returned non-finite reference forces.")
    forces_ref = forces_all[0][selected_idx].ravel()

    sum_sq = 0.0
    total_elements = 0
    succeeded_samples = 0
    for i in range(n_samp):
        idx_p, idx_m = 1 + 2 * i, 2 + 2 * i
        if not (valid[idx_p] and valid[idx_m]):
            logger.debug("Force calculation failed or non-finite for sample %s, skipping", i)
            continue
        # Symmetric ±δ cancels H·δ; residual has variance (1/4 + 1/4 + 1) * σ_F² = 1.5 * σ_F².
        residual = (
            0.5
            * (forces_all[idx_p][selected_idx].ravel() + forces_all[idx_m][selected_idx].ravel())
            - forces_ref
        )
        sum_sq += float(np.dot(residual, residual))
        total_elements += int(residual.size)
        succeeded_samples += 1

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
    """Golden-section search in log-delta space for the minimum-noise FD step size.

    ``delta_range = (min_delta, max_delta)`` bounds all evaluated displacements:
    the fine step is searched in ``[min_delta, max_delta / 2]`` so the paired
    Richardson coarse step ``coarse_delta = 2 * fine_delta`` stays within
    ``[2 * min_delta, max_delta]``.
    """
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
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    log_low, log_high = math.log(min_delta), math.log(max_delta / 2.0)

    x1 = log_high - phi * (log_high - log_low)
    x2 = log_low + phi * (log_high - log_low)
    noise1: float | None = None
    noise2: float | None = None
    eval1_done = False
    eval2_done = False
    log_progress = logger.info if verbose >= 1 else logger.debug

    for iteration in range(int(max_iterations)):
        slot, fine_delta = (1, math.exp(x1)) if not eval1_done else (2, math.exp(x2))
        coarse_delta = 2.0 * fine_delta
        log_progress(
            "Iteration %s: trying fine=%.4f, coarse=%.4f (ratio=2.000)",
            iteration + 1,
            fine_delta,
            coarse_delta,
        )

        noise_estimate: float | None = None
        try:
            raw_coarse = _compute_hessian_at_delta(
                atoms,
                calculator,
                coarse_delta,
                method,
                indices,
                n_workers=n_workers,
                allow_batch=allow_batch,
            )
            raw_fine = _compute_hessian_at_delta(
                atoms,
                calculator,
                fine_delta,
                method,
                indices,
                n_workers=n_workers,
                allow_batch=allow_batch,
            )
            noise_estimate = rms_error(richardson_error(raw_coarse, raw_fine, 2.0, order))
            if not np.isfinite(noise_estimate):
                raise ValueError(f"Non-finite Richardson noise estimate: {noise_estimate}")
            log_progress("Noise estimate: %.2e eV/Å²", noise_estimate)

            if best is None or noise_estimate < best.noise:
                best = AdaptiveDeltaResult(
                    delta=coarse_delta,
                    half_delta=fine_delta,
                    noise=noise_estimate,
                    raw_hessian=raw_coarse,
                    raw_hessian_half=raw_fine,
                )
            if noise_estimate <= target_noise:
                break
        except CALCULATION_ERRORS as exc:
            logger.warning("Failed to compute at delta=%.4f: %s", fine_delta, exc, exc_info=True)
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
        atoms,
        calculator,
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
) -> NDArray[np.float64]:
    hessian_calc = HessianCalculator(
        atoms=atoms,
        calculator=calculator,
        delta=delta,
        method=method,
        indices=indices,
        verbose=0,
        n_workers=n_workers,
        _skip_delta_check=True,
        _finalize=False,
    )
    return hessian_calc.calculate_numerical_hessian(allow_batch=allow_batch)


__all__ = [
    "AdaptiveDeltaResult",
    "estimate_force_noise",
    "estimate_optimal_delta",
    "search_optimal_delta",
]

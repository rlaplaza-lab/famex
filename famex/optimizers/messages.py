"""User-facing optimizer log message strings and helpers."""

from __future__ import annotations

import logging

import numpy as np

from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

MSG_OPTIMIZATION_CONVERGED = "Optimization converged!"
MSG_TS_OPTIMIZATION_CONVERGED = "Transition-state optimization converged!"
MSG_STEP_SIZE_ZERO = "Step size is zero, stopping optimization"
MSG_OPTIMIZATION_STOPPED = "Optimization stopped after %s steps without converging"
MSG_STARTING_NAMED_OPTIMIZATION = "Starting %s optimization"
MSG_CONVERGENCE_CRITERION_FMAX = "Convergence criterion: fmax = %s eV/Å"
MSG_MAXIMUM_STEPS = "Maximum steps: %s"
MSG_INITIALIZED_OPTIMIZER_VERBOSITY = "Initialized %s optimizer with verbosity control"
MSG_INITIALIZED_RFO = "Initialized RFO transition state optimizer"
MSG_STARTING_RFO = "Starting RFO transition state optimization"
MSG_INITIALIZED_SCIPY_HESSIAN = "Initialized %s optimizer with Hessian support"


def log_converged(message: str) -> None:
    logger.info("%s", message)


def log_optimization_converged() -> None:
    logger.info(MSG_OPTIMIZATION_CONVERGED)


def log_optimization_stopped(steps: int) -> None:
    logger.warning(MSG_OPTIMIZATION_STOPPED, steps)


def log_step_size_zero() -> None:
    logger.warning(MSG_STEP_SIZE_ZERO)


def log_rejected_poor_ts_step(quality: float) -> None:
    logger.warning("Rejected poor TS step (Q=%.4f)", quality)


def max_atomic_force(forces: np.ndarray) -> float:
    """Return ASE-consistent max per-atom Euclidean force norm (eV/Å)."""
    arr = np.asarray(forces, dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 2 and arr.shape[1] == 3:
        return float(np.max(np.linalg.norm(arr, axis=1)))
    if arr.ndim == 1 and arr.size % 3 == 0:
        return float(np.max(np.linalg.norm(arr.reshape(-1, 3), axis=1)))
    return float(np.max(np.abs(arr)))


def log_final_max_force(fmax: float) -> None:
    logger.warning("Final max force: %.6f eV/Å", fmax)


def is_max_iteration_message(message: str) -> bool:
    return "Maximum number of iterations" in message or "max iterations" in message.lower()


def log_scipy_trust_region_not_converged(
    *,
    method: str,
    actual_steps: int,
    steps: int,
    scipy_message: str,
    forces: np.ndarray,
) -> None:
    if not logger.isEnabledFor(logging.WARNING):
        return

    scipy_stopped_due_to_maxiter = is_max_iteration_message(scipy_message)

    if scipy_stopped_due_to_maxiter:
        logger.warning(
            "Optimization stopped after %s trust-region steps (reached max outer iterations: %s)",
            actual_steps,
            steps,
        )
    else:
        logger.warning(
            "Optimization stopped after %s trust-region steps without converging",
            actual_steps,
        )
        logger.warning("  SciPy reason: %s", scipy_message)
        if "trust-krylov" in method:
            logger.warning(
                "  Note: Each trust-region step uses inner Krylov iterations to solve the subproblem. "
                "Failure may indicate inner Krylov solver struggling with the subproblem "
                "(each step may perform up to ~1000 inner Krylov iterations)."
            )
    log_final_max_force(max_atomic_force(forces))

"""Hessian validation utilities for frequency analysis.

This module provides functions to validate Hessian matrices and warn
about potential issues such as asymmetry, NaN/Inf values, or poor conditioning.
"""

from __future__ import annotations

import numpy as np

from famex.utils.hessian_ops import (
    MAX_CONDITION_NUMBER,
    condition_number_and_vibrational_eigenvalues,
)
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

HIGH_NOISE_THRESHOLD = 0.01  # eV/Å²
HIGH_FORCE_NOISE_THRESHOLD = 1e-3  # eV/Å

__all__ = ["validate_hessian"]


def validate_hessian(
    hessian: np.ndarray,
    tolerance_symmetry: float = 1e-6,
    max_condition_number: float = MAX_CONDITION_NUMBER,
    warn_on_issues: bool = True,
    estimated_noise: float | None = None,
    force_noise_estimate: float | None = None,
    positions: np.ndarray | None = None,
    masses: np.ndarray | None = None,
) -> dict[str, bool | float | tuple[int, ...]]:
    """Validate Hessian matrix and warn about potential issues.

    Parameters
    ----------
    hessian : np.ndarray
        Hessian matrix to validate
    tolerance_symmetry : float
        Tolerance for symmetry check (default: 1e-6)
    max_condition_number : float
        Maximum acceptable condition number before warning (default: 1e18)
        Note: ML potentials often have higher condition numbers (1e16-1e18)
        that are still numerically stable for frequency calculations.
        Only condition numbers > 1e18 are considered truly problematic.
    warn_on_issues : bool
        If True, log warnings when issues are detected (default: True)
    estimated_noise : float, optional
        Estimated noise level from Richardson extrapolation (eV/Å²)
    force_noise_estimate : float, optional
        Estimated noise in force calculations (eV/Å)
    positions : np.ndarray, optional
        Atomic positions (N, 3). With matching ``masses`` and a 3N x 3N Hessian,
        the condition number uses the vibrational block after T/R projection.
    masses : np.ndarray, optional
        Atomic masses (N,). Required together with ``positions``.

    Returns
    -------
    dict[str, bool | float]
        Validation results containing:
        - is_valid: Overall validity (bool)
        - is_symmetric: Whether matrix is symmetric (bool)
        - has_nan: Whether matrix contains NaN values (bool)
        - has_inf: Whether matrix contains Inf values (bool)
        - condition_number: Condition number of the matrix (float)
        - max_asymmetry: Maximum asymmetry (float)
        - shape: Shape of the matrix (tuple)
        - estimated_noise: Estimated noise level from Richardson (float, optional)
        - force_noise_estimate: Estimated force noise (float, optional)

    """
    hessian_arr = np.asarray(hessian)
    results: dict[str, bool | float | tuple[int, ...]] = {
        "is_valid": True,
        "is_symmetric": True,
        "has_nan": False,
        "has_inf": False,
        "condition_number": 0.0,
        "max_asymmetry": 0.0,
        "shape": hessian_arr.shape,
    }
    if estimated_noise is not None:
        results["estimated_noise"] = estimated_noise
    if force_noise_estimate is not None:
        results["force_noise_estimate"] = force_noise_estimate

    if hessian_arr.ndim != 2 or hessian_arr.shape[0] != hessian_arr.shape[1]:
        if warn_on_issues:
            logger.warning(
                "Hessian must be a 2D square matrix: got shape %s. Expected (3N, 3N).",
                hessian_arr.shape,
            )
        results["is_valid"] = False
        results["is_symmetric"] = False
        return results

    if hessian_arr.size == 0:
        if warn_on_issues:
            logger.warning("Hessian is empty: shape %s.", hessian_arr.shape)
        results["is_valid"] = False
        return results

    has_nan = bool(np.any(np.isnan(hessian_arr)))
    has_inf = bool(np.any(np.isinf(hessian_arr)))
    results["has_nan"] = has_nan
    results["has_inf"] = has_inf

    if has_nan and warn_on_issues:
        logger.warning("Hessian contains NaN values. This indicates a calculation error.")
    if has_inf and warn_on_issues:
        logger.warning("Hessian contains infinite values. This indicates a calculation error.")

    if has_nan or has_inf:
        results["is_valid"] = False
    else:
        asymmetry = np.abs(hessian_arr - hessian_arr.T)
        max_asymmetry = float(np.max(asymmetry))
        results["max_asymmetry"] = max_asymmetry
        is_symmetric = max_asymmetry < tolerance_symmetry
        results["is_symmetric"] = is_symmetric
        if not is_symmetric and warn_on_issues:
            logger.warning(
                "Hessian is not symmetric. Maximum asymmetry: %.2e. Tolerance: %.2e. This may indicate numerical errors or non-stationary geometry.",
                max_asymmetry,
                tolerance_symmetry,
            )

        condition_number, vibrational, n_null = condition_number_and_vibrational_eigenvalues(
            hessian_arr, positions=positions, masses=masses
        )
        n_nonzero = int(np.count_nonzero(vibrational)) if len(vibrational) else 0

        if hessian_arr.shape[0] > n_null and n_nonzero == 0:
            if warn_on_issues:
                logger.warning(
                    "Hessian has no non-zero vibrational eigenvalues (all zero). "
                    "This indicates a flat or degenerate PES."
                )
            results["condition_number"] = condition_number
            results["is_valid"] = False
        elif n_nonzero > 0:
            results["condition_number"] = condition_number
            if condition_number > max_condition_number and warn_on_issues:
                logger.warning(
                    "Hessian is ill-conditioned. Condition number: %.2e. Maximum acceptable: %.2e. This may lead to numerical instability in frequency calculations.",
                    condition_number,
                    max_condition_number,
                )

    if estimated_noise is not None and estimated_noise > HIGH_NOISE_THRESHOLD and warn_on_issues:
        logger.warning(
            "Hessian has high estimated noise: %.2e eV/Å². Threshold: %.2e. This may indicate numerical errors or PES instability.",
            estimated_noise,
            HIGH_NOISE_THRESHOLD,
        )

    if (
        force_noise_estimate is not None
        and force_noise_estimate > HIGH_FORCE_NOISE_THRESHOLD
        and warn_on_issues
    ):
        logger.warning(
            "High force noise detected: %.2e eV/Å. Threshold: %.2e. This may contaminate finite difference Hessians.",
            force_noise_estimate,
            HIGH_FORCE_NOISE_THRESHOLD,
        )

    if not results["is_symmetric"] or has_nan or has_inf:
        results["is_valid"] = False

    return results

"""Shared transition-state step builders for local TS optimizers.

Provides trans/rot projection, mode-following, RS-P-RFO (dense Hessian), and
matrix-free image-Hessian trust-region steps aligned with each optimizer's design.
Default trust radii are configured per optimizer mode in
``famex.optimizers.constants``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from scipy.linalg import eigh as scipy_eigh
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from famex.analysis.hessian import DEFAULT_FD_HESSIAN_DELTA
from famex.utils.hessian_ops import (
    build_translation_rotation_basis,
    project_gradient,
    project_hessian,
    symmetrize_hessian,
)

HessianVectorProduct = Callable[[np.ndarray], np.ndarray]

# Eigenvalues below this (eV/Å²) are treated as trans/rot null modes, not TS modes.
NULL_MODE_THRESHOLD = 1e-3
_DENSE_EIGENPAIR_DIM_LIMIT = 9

__all__ = [
    "HessianVectorProduct",
    "NULL_MODE_THRESHOLD",
    "TSStepResult",
    "adjust_trust_radius",
    "build_image_operators",
    "build_translation_rotation_basis",
    "compute_matrix_free_ts_step",
    "compute_restricted_prfo_step",
    "compute_step_quality",
    "lowest_eigenpair",
    "make_atoms_hessp",
    "prepare_ts_hessian",
    "project_gradient",
    "project_hessian",
    "select_transition_mode",
    "solve_trust_region_subproblem",
]


@dataclass
class TSStepResult:
    """Result of a single TS optimization step."""

    step: np.ndarray
    predicted_energy_change: float
    transition_mode: np.ndarray
    alpha: float = 1.0


def select_transition_mode(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    previous_mode: np.ndarray | None,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> tuple[int, np.ndarray, float]:
    """Select the transition mode with optional mode-following, excluding null modes."""
    vibrational = np.abs(eigenvalues) > null_threshold
    if not np.any(vibrational):
        msg = (
            "Cannot determine transition mode: no vibrational eigenvalues "
            f"above null threshold ({null_threshold} eV/Å²)"
        )
        raise RuntimeError(msg)

    candidates = np.flatnonzero(vibrational)
    if previous_mode is None:
        tv_index = int(candidates[int(np.argmin(eigenvalues[candidates]))])
    else:
        overlaps = np.abs(eigenvectors[:, candidates].T @ previous_mode)
        tv_index = int(candidates[int(np.argmax(overlaps))])

    mode = eigenvectors[:, tv_index].copy()
    norm = np.linalg.norm(mode)
    if norm < 1e-12:
        msg = "Cannot determine transition mode: zero eigenvector"
        raise RuntimeError(msg)
    mode /= norm
    return tv_index, mode, float(eigenvalues[tv_index])


def _solve_restricted_rfo_2x2(
    gradient_proj: float, omega: float, alpha: float, maximize: bool
) -> float:
    """Step component from the 2×2 RFO problem with metric scale ``alpha``."""
    rfo = np.array([[0.0, gradient_proj], [gradient_proj, omega]])
    metric = np.array([[1.0, 0.0], [0.0, alpha]])
    eigvals, eigvecs = scipy_eigh(rfo, metric)
    idx = int(np.argmax(eigvals) if maximize else np.argmin(eigvals))
    lam = float(eigvals[idx])
    v = eigvecs[:, idx]
    if abs(v[0]) > 1e-12:
        return float(v[1] / v[0])
    denom = omega - alpha * lam
    if abs(denom) <= 1e-12:
        return 0.0
    return float(-gradient_proj / denom)


def _restricted_subspace_lambda(
    omega_ot: np.ndarray,
    g_ot: np.ndarray,
    alpha: float,
) -> float:
    """Lowest eigenvalue of the scaled augmented Hessian.

    ``alpha`` scales the geometry block. The minimization step is
    ``-g / (ω − α λ)``.
    """
    n_ot = len(omega_ot)
    if n_ot == 0:
        return 0.0

    aug = np.zeros((n_ot + 1, n_ot + 1), dtype=float)
    aug[:n_ot, :n_ot] = np.diag(omega_ot)
    aug[:n_ot, n_ot] = g_ot
    aug[n_ot, :n_ot] = g_ot
    metric = np.eye(n_ot + 1, dtype=float) * alpha
    metric[n_ot, n_ot] = 1.0
    eigvals = scipy_eigh(aug, metric, eigvals_only=True, subset_by_index=[0, 0])
    return float(eigvals[0])


def _restricted_prfo_step_from_eigen(
    gradient_eigen: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tv_index: int,
    alpha: float,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> np.ndarray:
    """Compute RS-P-RFO step from precomputed eigenbasis gradient, skipping null modes."""
    n = len(eigenvalues)
    y_eigen = np.zeros(n, dtype=float)
    y_eigen[tv_index] = _solve_restricted_rfo_2x2(
        float(gradient_eigen[tv_index]),
        float(eigenvalues[tv_index]),
        alpha,
        maximize=True,
    )
    ot_mask = np.abs(eigenvalues) > null_threshold
    ot_mask[tv_index] = False
    if np.any(ot_mask):
        omega_ot = eigenvalues[ot_mask]
        g_ot = gradient_eigen[ot_mask]
        lambda_ot = _restricted_subspace_lambda(omega_ot, g_ot, alpha)
        denom = omega_ot - alpha * lambda_ot
        valid = np.abs(denom) > 1e-12
        y_ot = np.zeros_like(omega_ot, dtype=float)
        y_ot[valid] = -g_ot[valid] / denom[valid]
        y_eigen[ot_mask] = y_ot
    return np.asarray(eigenvectors @ y_eigen, dtype=float)


def _restricted_prfo_step(
    gradient: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tv_index: int,
    alpha: float,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> np.ndarray:
    """RS-P-RFO step. Smaller ``alpha`` lengthens the step."""
    gradient_eigen = eigenvectors.T @ gradient
    return _restricted_prfo_step_from_eigen(
        gradient_eigen,
        eigenvalues,
        eigenvectors,
        tv_index,
        alpha,
        null_threshold=null_threshold,
    )


def _alpha_for_trust_radius(
    gradient: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tv_index: int,
    trust_radius: float,
    alpha: float,
    max_iter: int,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> tuple[float, np.ndarray]:
    """Find ``alpha`` and corresponding RS-P-RFO step within ``trust_radius``."""
    gradient_eigen = eigenvectors.T @ gradient

    # Early exit when the unrestricted P-RFO step (alpha = 1) already lies in the trust sphere.
    unit_step = _restricted_prfo_step_from_eigen(
        gradient_eigen,
        eigenvalues,
        eigenvectors,
        tv_index,
        1.0,
        null_threshold=null_threshold,
    )
    if float(np.linalg.norm(unit_step)) <= trust_radius:
        return 1.0, unit_step

    alpha_min = 1.0
    alpha_max = 1e4
    alpha = float(np.clip(max(alpha, 1.5), alpha_min, alpha_max))
    tolerance = 0.05 * trust_radius
    best_alpha = 1.0
    best_step = unit_step

    for _ in range(max_iter):
        step = _restricted_prfo_step_from_eigen(
            gradient_eigen,
            eigenvalues,
            eigenvectors,
            tv_index,
            alpha,
            null_threshold=null_threshold,
        )
        best_alpha = alpha
        best_step = step
        step_norm = float(np.linalg.norm(step))
        if abs(step_norm - trust_radius) < tolerance:
            break
        if step_norm > trust_radius:
            alpha_min = alpha
            alpha = (alpha + alpha_max) / 2.0 if alpha_max < 1e4 else alpha * 1.5
        else:
            alpha_max = alpha
            alpha = (alpha_min + alpha) / 2.0
        alpha = float(np.clip(alpha, alpha_min, alpha_max))
        if alpha_min >= alpha_max - 1e-10:
            break
    return best_alpha, best_step


def compute_restricted_prfo_step(
    gradient: np.ndarray,
    hessian: np.ndarray,
    trust_radius: float,
    previous_mode: np.ndarray | None = None,
    alpha: float = 1.0,
    max_alpha_iter: int = 20,
) -> TSStepResult:
    """RS-P-RFO step whose length stays within ``trust_radius``.

    Uses the unrestricted P-RFO step (``alpha = 1``) when already inside the
    trust sphere; otherwise scales ``alpha > 1`` to bring the step onto the
    trust sphere, capping if the search still overshoots.
    """
    sym_hessian = symmetrize_hessian(hessian)
    eigenvalues, eigenvectors = np.linalg.eigh(sym_hessian)
    tv_index, transition_mode, _omega_tv = select_transition_mode(
        eigenvalues,
        eigenvectors,
        previous_mode,
    )
    alpha_opt, step = _alpha_for_trust_radius(
        gradient=gradient,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        tv_index=tv_index,
        trust_radius=trust_radius,
        alpha=alpha,
        max_iter=max_alpha_iter,
    )
    step_norm = float(np.linalg.norm(step))
    if step_norm > 1e-12 and step_norm > trust_radius:
        step = step / step_norm * trust_radius
    predicted = _predict_energy_change(step, gradient, sym_hessian)
    return TSStepResult(
        step=step,
        predicted_energy_change=predicted,
        transition_mode=transition_mode,
        alpha=alpha_opt,
    )


def _predict_energy_change(
    step: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray | Callable[[np.ndarray], np.ndarray],
) -> float:
    """Quadratic model energy change: g^T s + 0.5 s^T H s."""
    h_step = hessian(step) if callable(hessian) else hessian @ step
    return float(np.dot(step, gradient) + 0.5 * np.dot(step, h_step))


def compute_step_quality(actual_energy_change: float, predicted_energy_change: float) -> float:
    """TS step quality factor Q in [-inf, 1]."""
    if abs(predicted_energy_change) < 1e-12:
        if abs(actual_energy_change) < 1e-12:
            return 1.0
        return -abs(actual_energy_change)
    ratio = actual_energy_change / predicted_energy_change
    return float(1.0 - abs(ratio - 1.0))


def adjust_trust_radius(
    trust_radius: float,
    step_quality: float,
    step_size: float,
    min_trust_radius: float,
    max_trust_radius: float,
) -> float:
    """Update trust radius from step quality (geomeTRIC-style)."""
    if step_quality >= 0.75:
        return float(min(trust_radius * np.sqrt(2.0), max_trust_radius))
    if step_quality >= 0.50:
        return trust_radius
    new_trust = 0.5 * min(trust_radius, step_size)
    return max(new_trust, min_trust_radius)


def _assemble_dense_hessian(hessp: HessianVectorProduct, n: int) -> np.ndarray:
    """Assemble dense ``n x n`` symmetric Hessian from ``hessp`` calls."""
    cols = np.empty((n, n), dtype=float)
    basis_vec = np.zeros(n, dtype=float)
    for i in range(n):
        basis_vec[i] = 1.0
        cols[:, i] = hessp(basis_vec)
        basis_vec[i] = 0.0
    return symmetrize_hessian(cols)


def lowest_eigenpair(
    hessp: HessianVectorProduct,
    n: int,
    previous_mode: np.ndarray | None = None,
    n_iter: int = 30,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> tuple[float, np.ndarray]:
    """Lowest vibrational Hessian eigenpair, or the previous mode by overlap.

    Uses dense diagonalization for small systems (``n <= 9``, including
    diatomics) where ARPACK cannot separate rigid-body null modes reliably,
    and Lanczos (``eigsh``) with ``ArpackNoConvergence`` recovery on larger
    systems.
    """
    if n <= 0:
        raise ValueError(f"System dimension n must be positive, got {n}")

    previous: np.ndarray | None = None
    if previous_mode is not None and np.linalg.norm(previous_mode) > 1e-12:
        previous = previous_mode / np.linalg.norm(previous_mode)

    if n <= _DENSE_EIGENPAIR_DIM_LIMIT:
        dense_h = _assemble_dense_hessian(hessp, n)
        eigenvalues, eigenvectors = np.linalg.eigh(dense_h)
    else:
        op = LinearOperator((n, n), matvec=hessp, dtype=float)
        if previous is not None:
            v0 = previous
        else:
            v0 = np.random.default_rng(0).standard_normal(n)
            v0 /= np.linalg.norm(v0)

        # Six rigid-body modes plus the softest vibrations. eigsh needs k < n.
        n_pairs = min(7, n - 1)
        try:
            eigenvalues, eigenvectors = eigsh(
                op, k=n_pairs, which="SA", tol=1e-4, maxiter=n_iter, v0=v0
            )
        except ArpackNoConvergence as exc:
            partial_vals = np.asarray(exc.eigenvalues, dtype=float)
            partial_vecs = np.asarray(exc.eigenvectors, dtype=float)
            if partial_vals.size > 0 and np.any(np.abs(partial_vals) > null_threshold):
                eigenvalues, eigenvectors = partial_vals, partial_vecs
            else:
                dense_h = _assemble_dense_hessian(hessp, n)
                eigenvalues, eigenvectors = np.linalg.eigh(dense_h)
        order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

    _idx, mode, eigenvalue = select_transition_mode(
        eigenvalues,
        eigenvectors,
        previous,
        null_threshold=null_threshold,
    )
    return eigenvalue, mode


def build_image_operators(
    hessp: HessianVectorProduct,
    gradient: np.ndarray,
    lambda_min: float,
    mode: np.ndarray,
) -> tuple[np.ndarray, HessianVectorProduct]:
    """Build image gradient and image Hessian-vector product for TS search."""
    mode = mode / max(np.linalg.norm(mode), 1e-12)
    g_dot = float(np.dot(gradient, mode))
    image_gradient = gradient - 2.0 * g_dot * mode

    def image_hessp(vec: np.ndarray) -> np.ndarray:
        hv = hessp(vec)
        v_dot = float(np.dot(vec, mode))
        return hv - 2.0 * lambda_min * v_dot * mode

    return image_gradient, image_hessp


def _get_trlib_subproblem_class(subproblem: str) -> Any:
    """Return SciPy trlib quadratic subproblem class for matrix-free TR solves."""
    from scipy.optimize._trlib import get_trlib_quadratic_subproblem

    # Krylov subproblem uses relaxed inner tolerances (SciPy trust-krylov convention).
    if subproblem == "krylov":
        return get_trlib_quadratic_subproblem(tol_rel_i=-2.0, tol_rel_b=-3.0)
    return get_trlib_quadratic_subproblem(tol_rel_i=1e-8, tol_rel_b=1e-6)


def solve_trust_region_subproblem(
    gradient: np.ndarray,
    hessp: HessianVectorProduct,
    trust_radius: float,
    subproblem: str = "krylov",
) -> np.ndarray:
    """Solve a matrix-free trust-region subproblem for a quadratic model."""
    n = len(gradient)
    x0 = np.zeros(n)

    def fun(_x: np.ndarray) -> float:
        return 0.0

    def jac(_x: np.ndarray) -> np.ndarray:
        return gradient

    def hessp_fn(_x: np.ndarray, p: np.ndarray) -> np.ndarray:
        return hessp(p)

    Subproblem = _get_trlib_subproblem_class(subproblem)
    sub = Subproblem(x0, fun, jac, None, hessp_fn)
    step, _on_boundary = sub.solve(trust_radius)
    return np.asarray(step)


def compute_matrix_free_ts_step(
    gradient: np.ndarray,
    hessp: HessianVectorProduct,
    trust_radius: float,
    previous_mode: np.ndarray | None = None,
    subproblem: str = "krylov",
) -> TSStepResult:
    """Matrix-free TS step via lowest eigenpair + image-Hessian trust-region solve."""
    n = len(gradient)
    lambda_min, mode = lowest_eigenpair(hessp, n, previous_mode=previous_mode)
    mode_norm = np.linalg.norm(mode)
    if mode_norm > 1e-12:
        mode = mode / mode_norm

    image_gradient, image_hessp = build_image_operators(hessp, gradient, lambda_min, mode)
    step = solve_trust_region_subproblem(
        image_gradient,
        hessp=image_hessp,
        trust_radius=trust_radius,
        subproblem=subproblem,
    )

    # Predicted change uses the real (projected) quadratic model, not the image model.
    predicted = _predict_energy_change(step, gradient, hessp)

    return TSStepResult(
        step=step,
        predicted_energy_change=predicted,
        transition_mode=mode,
    )


def prepare_ts_hessian(
    hessian: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    """Project a dense Hessian onto the vibrational subspace."""
    return project_hessian(symmetrize_hessian(hessian), basis)


def make_atoms_hessp(
    atoms: Atoms,
    x: np.ndarray,
    x_to_positions: Callable[[np.ndarray], np.ndarray],
    delta: float = DEFAULT_FD_HESSIAN_DELTA,
    basis: np.ndarray | None = None,
) -> HessianVectorProduct:
    """Finite-difference Hessian-vector product from forces."""
    cached_x: np.ndarray | None = None
    cached_forces0: np.ndarray | None = None

    def _project(vec: np.ndarray) -> np.ndarray:
        return project_gradient(vec, basis) if basis is not None else vec

    def _ensure_base_forces() -> np.ndarray:
        nonlocal cached_x, cached_forces0
        if cached_x is None or cached_forces0 is None or not np.array_equal(cached_x, x):
            atoms.set_positions(x_to_positions(x))
            cached_forces0 = atoms.get_forces().ravel()
            cached_x = x.copy()
        if cached_forces0 is None:
            raise RuntimeError("Failed to compute reference forces for Hessian-vector product")
        return cached_forces0

    def hessp(vec: np.ndarray) -> np.ndarray:
        projected = _project(np.asarray(vec, dtype=float))
        v_norm = float(np.linalg.norm(projected))
        if v_norm < 1e-12:
            return np.zeros_like(projected)
        forces0 = _ensure_base_forces()
        unit_vec = projected / v_norm
        step = delta * unit_vec
        try:
            atoms.set_positions(x_to_positions(x + step))
            forces1 = atoms.get_forces().ravel()
        finally:
            atoms.set_positions(x_to_positions(x))
        result = -(forces1 - forces0) * (v_norm / delta)
        return _project(result)

    return hessp

"""Shared transition-state step builders for local TS optimizers.

Provides trans/rot projection, mode-following, RS-P-RFO (dense Hessian), and
matrix-free image-Hessian trust-region steps aligned with each optimizer's design.
Default trust radii are configured per optimizer mode in
``famex.optimizers.constants``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from scipy.linalg import eigh as scipy_eigh
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from famex.analysis.hessian import DEFAULT_FD_HESSIAN_DELTA
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.potentials.torchsim_batch import (
    check_calculator_batch_support,
    evaluate_atoms_batch_properties,
)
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
        prev_norm = float(np.linalg.norm(previous_mode))
        prev_unit = previous_mode / prev_norm if prev_norm > 1e-12 else previous_mode
        overlaps = np.abs(eigenvectors[:, candidates].T @ prev_unit)
        best_pos = int(np.argmax(overlaps))
        max_overlap = float(overlaps[best_pos])
        tv_index = int(candidates[best_pos])
        if (
            float(eigenvalues[tv_index]) > 0.0
            and max_overlap < 0.5
            and bool(np.any(eigenvalues[candidates] < -null_threshold))
        ):
            tv_index = int(candidates[int(np.argmin(eigenvalues[candidates]))])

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
    """Lowest generalized eigenvalue of the scaled augmented Hessian in ``O(N)`` time.

    ``alpha`` scales the geometry block. Transforming ``v = sqrt(alpha) * u`` turns
    ``aug @ u = lambda * diag(alpha, ..., alpha, 1) @ u`` into the standard symmetric
    arrowhead secular equation ``lambda - sum_i (g_i^2 / alpha) / (lambda - omega_i / alpha) = 0``.
    """
    n_ot = len(omega_ot)
    if n_ot == 0:
        return 0.0

    a = np.asarray(omega_ot, dtype=np.float64) / float(alpha)
    b = np.asarray(g_ot, dtype=np.float64) / math.sqrt(float(alpha))
    b_norm = float(np.linalg.norm(b))
    a_min_all = min(0.0, float(np.min(a)))
    if b_norm <= 1e-15:
        return a_min_all

    coupled = np.abs(b) > 1e-15 * max(1.0, b_norm)
    if not bool(np.any(coupled)):
        return a_min_all

    a_c = a[coupled]
    b2_c = b[coupled] ** 2
    decoupled_min = float(np.min(a[~coupled])) if not bool(np.all(coupled)) else float("inf")

    upper = min(0.0, float(np.min(a_c)))
    b_c_norm = math.sqrt(float(np.sum(b2_c)))
    scale = max(1.0, abs(upper), b_c_norm)
    lo = upper - b_c_norm - 1e-3 * scale
    # Double bracket width until F(lo) <= 0 (normally holds immediately).
    for _ in range(16):
        diff_lo = lo - a_c
        f_lo = float(lo - np.sum(b2_c / diff_lo))
        if f_lo <= 0.0:
            break
        step_out = max(scale, abs(upper - lo) * 2.0)
        lo -= step_out

    hi = upper
    if upper == 0.0 and float(np.min(a_c)) > 0.0:
        f_zero = float(-np.sum(b2_c / (-a_c)))
        if f_zero <= 0.0:
            return min(0.0, decoupled_min)
        lam = -min(0.5 * b_c_norm, float(np.sum(b2_c / a_c)))
    else:
        min_mask = np.abs(a_c - upper) <= 1e-14 * scale
        b_min = math.sqrt(float(np.sum(b2_c[min_mask])))
        lam = upper - max(b_min, 1e-12 * scale)
    lam = float(np.clip(lam, lo + 0.05 * (hi - lo), hi - 1e-15 * scale))

    tol = 1e-14 * scale
    for _ in range(64):
        diff = lam - a_c
        if bool(np.any(diff >= 0.0)):
            lam = 0.5 * (lo + hi)
            diff = lam - a_c
            if bool(np.any(diff >= 0.0)):
                break
        inv_diff = 1.0 / diff
        f_val = float(lam - np.sum(b2_c * inv_diff))
        if abs(f_val) <= tol or (hi - lo) <= tol:
            break
        if f_val < 0.0:
            lo = lam
        else:
            hi = lam
        df_val = float(1.0 + np.sum(b2_c * (inv_diff * inv_diff)))
        cand = lam - f_val / df_val
        if lo < cand < hi:
            lam = cand
        else:
            lam = 0.5 * (lo + hi)

    return float(min(lam, decoupled_min))


def _restricted_prfo_step_from_eigen(
    gradient_eigen: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    tv_index: int,
    alpha: float,
    null_threshold: float = NULL_MODE_THRESHOLD,
    target_radius: float | None = None,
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
        # Hard case: secondary negative curvature orthogonal to gradient (denom ≈ 0).
        if not np.all(valid):
            degenerate = np.flatnonzero(~valid)
            hard_idx = int(degenerate[int(np.argmin(omega_ot[degenerate]))])
            if float(omega_ot[hard_idx]) < -null_threshold and target_radius is not None:
                partial_sq = float(y_eigen[tv_index] ** 2 + np.dot(y_ot, y_ot))
                rem_sq = target_radius * target_radius - partial_sq
                if rem_sq > 0.0:
                    y_ot[hard_idx] = float(np.sqrt(rem_sq))
        y_eigen[ot_mask] = y_ot
    return np.asarray(eigenvectors @ y_eigen, dtype=float)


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
        target_radius=trust_radius,
    )
    if float(np.linalg.norm(unit_step)) <= trust_radius:
        return 1.0, unit_step

    alpha_ceiling = 1e12
    alpha_min = 1.0
    alpha_max: float | None = None
    current_alpha = float(np.clip(max(alpha, 1.5), alpha_min, alpha_ceiling))
    tolerance = 0.05 * trust_radius
    best_alpha = 1.0
    best_step = unit_step
    best_feasible: tuple[float, np.ndarray, float] | None = None

    for _ in range(max_iter):
        step = _restricted_prfo_step_from_eigen(
            gradient_eigen,
            eigenvalues,
            eigenvectors,
            tv_index,
            current_alpha,
            null_threshold=null_threshold,
            target_radius=trust_radius,
        )
        step_norm = float(np.linalg.norm(step))
        best_alpha = current_alpha
        best_step = step
        if step_norm <= trust_radius + tolerance:
            err = abs(step_norm - trust_radius)
            if best_feasible is None or err < best_feasible[2]:
                best_feasible = (current_alpha, step, err)
        if abs(step_norm - trust_radius) < tolerance:
            return current_alpha, step
        if step_norm > trust_radius:
            alpha_min = current_alpha
            if alpha_max is None:
                if current_alpha >= alpha_ceiling:
                    break
                current_alpha = min(current_alpha * 8.0, alpha_ceiling)
                continue
        else:
            alpha_max = current_alpha
        current_alpha = (
            math.sqrt(alpha_min * alpha_max)
            if alpha_max / max(alpha_min, 1.0) > 4.0
            else 0.5 * (alpha_min + alpha_max)
        )
        if alpha_max is not None and alpha_min >= alpha_max - 1e-10 * max(1.0, alpha_max):
            break
    if best_feasible is not None:
        return best_feasible[0], best_feasible[1]
    return best_alpha, best_step


def compute_restricted_prfo_step(
    gradient: np.ndarray,
    hessian: np.ndarray,
    trust_radius: float,
    previous_mode: np.ndarray | None = None,
    alpha: float = 1.0,
    max_alpha_iter: int = 25,
    eigendecomp: tuple[np.ndarray, np.ndarray] | None = None,
) -> TSStepResult:
    """RS-P-RFO step whose length stays within ``trust_radius``."""
    sym_hessian = symmetrize_hessian(hessian)
    if eigendecomp is not None:
        eigenvalues, eigenvectors = eigendecomp
    else:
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
    err = abs(actual_energy_change - predicted_energy_change)
    if abs(predicted_energy_change) < 1e-6:
        if err < 1e-4:
            return 1.0
        denom = max(abs(predicted_energy_change), 1e-5)
        return float(1.0 - err / denom)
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


_NULL_SUBSPACE_SHIFT = 1000.0


def _lowest_eigenpair_with_optional_dense(
    hessp: HessianVectorProduct,
    n: int,
    previous_mode: np.ndarray | None = None,
    n_iter: int = 30,
    null_threshold: float = NULL_MODE_THRESHOLD,
    null_basis: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray | None]:
    if n <= 0:
        raise ValueError(f"System dimension n must be positive, got {n}")

    previous: np.ndarray | None = None
    if previous_mode is not None and np.linalg.norm(previous_mode) > 1e-12:
        previous = previous_mode / np.linalg.norm(previous_mode)

    dense_h: np.ndarray | None = None
    if n <= _DENSE_EIGENPAIR_DIM_LIMIT:
        dense_h = _assemble_dense_hessian(hessp, n)
        eigenvalues, eigenvectors = np.linalg.eigh(dense_h)
    else:
        has_null_basis = null_basis is not None and null_basis.size > 0
        if has_null_basis:
            assert null_basis is not None

            def _shifted_matvec(vec: np.ndarray) -> np.ndarray:
                proj = null_basis @ (null_basis.T @ vec)
                return np.asarray(hessp(vec) + _NULL_SUBSPACE_SHIFT * proj, dtype=float)

            matvec_fn: HessianVectorProduct = _shifted_matvec
            n_pairs = min(4, n - 1)
        else:
            matvec_fn = hessp
            n_pairs = min(7, n - 1)

        op = LinearOperator((n, n), matvec=matvec_fn, dtype=float)
        v0: np.ndarray | None
        if previous is not None:
            v0 = previous.copy()
            if has_null_basis:
                assert null_basis is not None
                v0 = project_gradient(v0, null_basis)
                v0_norm = float(np.linalg.norm(v0))
                v0 = v0 / v0_norm if v0_norm > 1e-12 else None
        else:
            v0 = None
        if v0 is None:
            v0 = np.random.default_rng(0).standard_normal(n)
            if has_null_basis:
                assert null_basis is not None
                v0 = project_gradient(v0, null_basis)
            v0_norm = float(np.linalg.norm(v0))
            if v0_norm > 1e-12:
                v0 /= v0_norm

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
                has_null_basis = False
        if has_null_basis:
            assert null_basis is not None
            # Strip any shifted null-space modes near +_NULL_SUBSPACE_SHIFT if all free modes were >= +1000
            overlaps = np.linalg.norm(null_basis.T @ eigenvectors, axis=0)
            free_cols = overlaps < 0.5
            if np.any(free_cols):
                eigenvalues = eigenvalues[free_cols]
                eigenvectors = eigenvectors[:, free_cols]
            else:
                dense_h = _assemble_dense_hessian(hessp, n)
                eigenvalues, eigenvectors = np.linalg.eigh(dense_h)
        if not np.any(np.abs(eigenvalues) > null_threshold):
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
    return eigenvalue, mode, dense_h


def lowest_eigenpair(
    hessp: HessianVectorProduct,
    n: int,
    previous_mode: np.ndarray | None = None,
    n_iter: int = 30,
    null_threshold: float = NULL_MODE_THRESHOLD,
    null_basis: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Lowest vibrational Hessian eigenpair, or the previous mode by overlap."""
    eigenvalue, mode, _dense_h = _lowest_eigenpair_with_optional_dense(
        hessp,
        n,
        previous_mode=previous_mode,
        n_iter=n_iter,
        null_threshold=null_threshold,
        null_basis=null_basis,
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
        return np.asarray(hv - 2.0 * lambda_min * v_dot * mode, dtype=np.float64)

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
    null_basis: np.ndarray | None = None,
    cached_eigenpair: tuple[float, np.ndarray, np.ndarray | None] | None = None,
) -> TSStepResult:
    """Matrix-free TS step via lowest eigenpair + image-Hessian trust-region solve."""
    n = len(gradient)
    if cached_eigenpair is not None:
        lambda_min, mode, dense_h = cached_eigenpair
    else:
        lambda_min, mode, dense_h = _lowest_eigenpair_with_optional_dense(
            hessp, n, previous_mode=previous_mode, null_basis=null_basis
        )
    mode_norm = np.linalg.norm(mode)
    if mode_norm > 1e-12:
        mode = mode / mode_norm

    effective_hessp: HessianVectorProduct = (
        (lambda vec: dense_h @ vec) if dense_h is not None else hessp
    )

    # Shift null/frozen modes positively in the image trust-region subproblem so Krylov/CG
    # never drifts along rigid-body or frozen directions.
    if null_basis is not None and null_basis.size > 0:
        nb = null_basis

        def _tr_shifted_hessp(vec: np.ndarray) -> np.ndarray:
            return np.asarray(
                effective_hessp(vec) + _NULL_SUBSPACE_SHIFT * (nb @ (nb.T @ vec)),
                dtype=float,
            )

        tr_base_hessp: HessianVectorProduct = _tr_shifted_hessp
    else:
        tr_base_hessp = effective_hessp

    image_gradient, image_hessp = build_image_operators(tr_base_hessp, gradient, lambda_min, mode)
    step = solve_trust_region_subproblem(
        image_gradient,
        hessp=image_hessp,
        trust_radius=trust_radius,
        subproblem=subproblem,
    )
    if null_basis is not None and null_basis.size > 0:
        step = project_gradient(step, null_basis)

    # Predicted change uses the real (projected) quadratic model, not the image model.
    predicted = _predict_energy_change(step, gradient, effective_hessp)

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
    """Central finite-difference Hessian-vector product from forces."""

    def _project(vec: np.ndarray) -> np.ndarray:
        return project_gradient(vec, basis) if basis is not None else vec

    def _eval_unwrapped_forces(positions: np.ndarray) -> np.ndarray:
        orig_calc = atoms.calc
        raw_calc = unwrap_symmetry_calculator(orig_calc)
        swapped = orig_calc is not None and raw_calc is not orig_calc
        if swapped:
            atoms.calc = raw_calc
        try:
            atoms.set_positions(positions)
            return np.asarray(atoms.get_forces(), dtype=float).ravel()
        finally:
            if swapped:
                atoms.calc = orig_calc

    def hessp(vec: np.ndarray) -> np.ndarray:
        projected = _project(np.asarray(vec, dtype=float))
        v_norm = float(np.linalg.norm(projected))
        if v_norm < 1e-12:
            return np.zeros_like(projected)
        unit_vec = projected / v_norm
        step = delta * unit_vec
        pos_plus = x_to_positions(x + step)
        pos_minus = x_to_positions(x - step)
        raw_calc = unwrap_symmetry_calculator(atoms.calc)
        batched = None
        if check_calculator_batch_support(raw_calc):
            atoms_plus, atoms_minus = atoms.copy(), atoms.copy()
            atoms_plus.set_positions(pos_plus)
            atoms_minus.set_positions(pos_minus)
            batched = evaluate_atoms_batch_properties(
                [atoms_plus, atoms_minus],
                raw_calc,
                properties=("forces",),
                supports_batch=True,
            )
        if batched is not None and len(batched) == 2:
            forces_plus = np.asarray(batched[0]["forces"], dtype=float).ravel()
            forces_minus = np.asarray(batched[1]["forces"], dtype=float).ravel()
        else:
            try:
                forces_plus = _eval_unwrapped_forces(pos_plus)
                forces_minus = _eval_unwrapped_forces(pos_minus)
            finally:
                atoms.set_positions(x_to_positions(x))
        return _project(-(forces_plus - forces_minus) * (v_norm / (2.0 * delta)))

    return hessp

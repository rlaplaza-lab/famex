"""Shared transition-state step builders for local TS optimizers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np
from ase import Atoms
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.optimizers.constants import ZERO_NORM_TOL
from famex.potentials.torchsim_batch import (
    check_calculator_batch_support,
    evaluate_atoms_batch_properties,
)
from famex.utils.hessian_ops import project_gradient, symmetrize_hessian
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

HessianVectorProduct = Callable[[np.ndarray], np.ndarray]

NULL_MODE_THRESHOLD = 1e-3
_DENSE_EIGENPAIR_DIM_LIMIT = 9
# Shift null-space modes well above any physical/restraint Hessian eigenvalue (eV/Å²).
_NULL_SUBSPACE_SHIFT = 1e6
_SECULAR_MIN_T = 1e-300
_SECULAR_REL_TOL = 1e-14
_SECULAR_MAX_ITER = 64
_SVD_RANK_TOL = 1e-10
_FREE_EIGENVECTOR_NULL_TOL = 0.5
_MODE_OVERLAP_MIN = 0.5
_ALPHA_SEARCH_CEILING = 1e12
_ALPHA_INIT_MIN = 1.5
_ALPHA_STEP_REL_TOL = 0.05
_ALPHA_BRACKET_GROWTH = 8.0
_ALPHA_GEOM_BISECT_RATIO = 4.0
_ALPHA_BISECT_REL_TOL = 1e-10
_STEP_QUALITY_ENERGY_FLOOR = 1e-4
_TRUST_RADIUS_EXPAND_QUALITY = 0.75
_TRUST_RADIUS_KEEP_QUALITY = 0.50
_ARPACK_PAIRS_WITH_NULL = 4
_ARPACK_PAIRS_NO_NULL = 7
_ARPACK_MIN_MAXITER = 200
_ARPACK_DIM_MAXITER_FACTOR = 10
_ARPACK_RETRY_MIN_NCV = 40
_ARPACK_TOL = 1e-4
_TRLIB_KRYLOV_TOL_I = -2.0
_TRLIB_KRYLOV_TOL_B = -3.0
_TRLIB_NCG_TOL_I = 1e-8
_TRLIB_NCG_TOL_B = 1e-6

__all__ = [
    "NULL_MODE_THRESHOLD",
    "HessianVectorProduct",
    "TSStepResult",
    "adjust_trust_radius",
    "build_image_operators",
    "compute_matrix_free_ts_step",
    "compute_restricted_prfo_step",
    "compute_step_quality",
    "lowest_eigenpair",
    "make_atoms_hessp",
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
        raise RuntimeError(
            "Cannot determine transition mode: no vibrational eigenvalues "
            f"above null threshold ({null_threshold} eV/Å²)"
        )

    candidates = np.flatnonzero(vibrational)
    prev_unit: np.ndarray | None = None
    prev_norm = float(np.linalg.norm(previous_mode)) if previous_mode is not None else 0.0
    if previous_mode is None or not math.isfinite(prev_norm) or prev_norm <= ZERO_NORM_TOL:
        tv_index = int(candidates[int(np.argmin(eigenvalues[candidates]))])
    else:
        prev_unit = previous_mode / prev_norm
        overlaps = np.abs(eigenvectors[:, candidates].T @ prev_unit)
        best_pos = int(np.argmax(overlaps))
        tv_index = int(candidates[best_pos])
        if (
            float(eigenvalues[tv_index]) > 0.0
            and float(overlaps[best_pos]) < _MODE_OVERLAP_MIN
            and bool(np.any(eigenvalues[candidates] < -null_threshold))
        ):
            tv_index = int(candidates[int(np.argmin(eigenvalues[candidates]))])

    mode = eigenvectors[:, tv_index].copy()
    norm = float(np.linalg.norm(mode))
    if norm < ZERO_NORM_TOL:
        raise RuntimeError("Cannot determine transition mode: zero eigenvector")
    mode /= norm
    if prev_unit is not None and float(np.dot(mode, prev_unit)) < 0.0:
        mode = -mode
    return tv_index, mode, float(eigenvalues[tv_index])


def _solve_restricted_rfo_2x2(gradient_proj: float, omega: float, alpha: float) -> float:
    """Maximized-mode step from the 2×2 RFO problem with metric scale ``alpha``."""
    if abs(gradient_proj) <= ZERO_NORM_TOL:
        return 0.0
    disc = math.hypot(omega, 2.0 * math.sqrt(float(alpha)) * gradient_proj)
    if omega >= 0.0:
        return float((omega + disc) / (2.0 * alpha * gradient_proj))
    return float(-gradient_proj / (0.5 * (omega - disc)))


def _coupled_mode_mask(grad: np.ndarray) -> np.ndarray:
    """Return boolean mask of modes with non-negligible gradient coupling."""
    g_norm = float(np.linalg.norm(grad))
    if g_norm <= ZERO_NORM_TOL:
        return np.zeros(grad.shape, dtype=bool)
    return np.asarray(np.abs(grad) > ZERO_NORM_TOL * max(1.0, g_norm), dtype=bool)


def _secular_root_bound(u: float, ag2: float) -> float:
    """Cancellation-free positive root of ``t * (t - u) = ag2`` for ``u <= 0, ag2 >= 0``."""
    if ag2 <= 0.0:
        return 0.0
    denom = -u + math.sqrt(u * u + 4.0 * ag2)
    return (2.0 * ag2) / denom if denom > 0.0 else math.sqrt(ag2)


def _restricted_subspace_shift(
    omega_ot: np.ndarray,
    g_ot: np.ndarray,
    alpha: float,
    *,
    coupled: np.ndarray | None = None,
) -> tuple[float, float]:
    """Solve RS-P-RFO minimized-subspace secular equation in shifted variable ``t = u - αλ >= 0``.

    Returns ``(u, t_star)`` so ``α·λ = u - t_star`` and ``ω_i - α·λ = (ω_i - u) + t_star``
    without subtracting ``α·λ`` from ``ω_i`` (avoiding cancellation at large ``α``).
    """
    if len(omega_ot) == 0:
        return 0.0, 0.0

    omega = np.asarray(omega_ot, dtype=np.float64)
    grad = np.asarray(g_ot, dtype=np.float64)
    alpha_f = float(alpha)
    u_all = min(0.0, float(np.min(omega)))
    coupled_mask = _coupled_mode_mask(grad) if coupled is None else coupled
    if not bool(np.any(coupled_mask)):
        return u_all, 0.0

    omega_c = omega[coupled_mask]
    ag2_c = alpha_f * (grad[coupled_mask] ** 2)
    decoupled_min = (
        float(np.min(omega[~coupled_mask])) if not bool(np.all(coupled_mask)) else float("inf")
    )

    u = min(0.0, float(np.min(omega_c)))
    delta_c = omega_c - u  # strictly >= 0
    # Analytic upper bound from t * (t - u) <= alpha * ||g_c||^2 and lower bound from delta_c == 0.
    t_hi = _secular_root_bound(u, float(np.sum(ag2_c)))
    t_lo = _secular_root_bound(u, float(np.sum(ag2_c[delta_c == 0.0])))
    if u == 0.0 and float(np.min(omega_c)) > 0.0:
        t = min(t_hi, float(np.sum(ag2_c / omega_c)))
    elif t_lo > 0.0:
        t = math.sqrt(t_lo * t_hi)
    else:
        t = 0.5 * t_hi
    t = max(t, _SECULAR_MIN_T)

    for _ in range(_SECULAR_MAX_ITER):
        denom_c = delta_c + t
        inv_d = 1.0 / denom_c
        # phi(t) = t - u - sum(ag2_c / (delta_c + t)); strictly increasing & concave on t > 0.
        phi = t - u - float(np.sum(ag2_c * inv_d))
        scale = max(abs(u), t, _SECULAR_MIN_T)
        if abs(phi) <= _SECULAR_REL_TOL * scale or (t_hi - t_lo) <= _SECULAR_REL_TOL * max(
            t, _SECULAR_MIN_T
        ):
            break
        if phi < 0.0:
            t_lo = t
        else:
            t_hi = t
        dphi = 1.0 + float(np.sum(ag2_c * (inv_d * inv_d)))
        cand = t - phi / dphi
        if t_lo < cand < t_hi:
            t = cand
        elif t_lo > 0.0:
            t = math.sqrt(t_lo * t_hi)
        else:
            t = 0.5 * (t_lo + t_hi)

    if decoupled_min < u - t:
        return decoupled_min, 0.0
    return u, t


def _restricted_prfo_eigen_step(
    gradient_eigen: np.ndarray,
    eigenvalues: np.ndarray,
    tv_index: int,
    alpha: float,
    null_threshold: float = NULL_MODE_THRESHOLD,
    target_radius: float | None = None,
) -> np.ndarray:
    """Compute RS-P-RFO step in the eigenbasis (O(N)), skipping null modes."""
    y_eigen = np.zeros(len(eigenvalues), dtype=float)
    g_tv = float(gradient_eigen[tv_index])
    omega_tv = float(eigenvalues[tv_index])
    y_eigen[tv_index] = _solve_restricted_rfo_2x2(g_tv, omega_tv, alpha)
    ot_mask = np.abs(eigenvalues) > null_threshold
    ot_mask[tv_index] = False
    if np.any(ot_mask):
        omega_ot, g_ot = eigenvalues[ot_mask], gradient_eigen[ot_mask]
        coupled_ot = _coupled_mode_mask(g_ot)
        u, t_star = _restricted_subspace_shift(omega_ot, g_ot, alpha, coupled=coupled_ot)
        denom = (omega_ot - u) + t_star
        valid = denom > 0.0
        solve_mask = valid & coupled_ot
        y_ot = np.zeros_like(omega_ot, dtype=float)
        y_ot[solve_mask] = -g_ot[solve_mask] / denom[solve_mask]
        if not np.all(valid):
            degenerate = np.flatnonzero(~valid)
            hard_idx = int(degenerate[int(np.argmin(omega_ot[degenerate]))])
            if float(omega_ot[hard_idx]) < -null_threshold and target_radius is not None:
                rem_sq = target_radius * target_radius - float(
                    y_eigen[tv_index] ** 2 + np.dot(y_ot, y_ot)
                )
                if rem_sq > 0.0:
                    y_ot[hard_idx] = (-1.0 if float(g_ot[hard_idx]) > 0.0 else 1.0) * math.sqrt(
                        rem_sq
                    )
        y_eigen[ot_mask] = y_ot
    if abs(g_tv) <= ZERO_NORM_TOL and omega_tv > null_threshold and target_radius is not None:
        rem_sq = target_radius * target_radius - float(np.dot(y_eigen, y_eigen))
        if rem_sq > 0.0:
            y_eigen[tv_index] = math.sqrt(rem_sq)
    return y_eigen


def _alpha_and_eigen_for_trust_radius(
    gradient_eigen: np.ndarray,
    eigenvalues: np.ndarray,
    tv_index: int,
    trust_radius: float,
    alpha: float,
    max_iter: int,
    null_threshold: float = NULL_MODE_THRESHOLD,
) -> tuple[float, np.ndarray]:
    """Find ``alpha`` and corresponding RS-P-RFO eigenbasis step within ``trust_radius``."""
    unit_y = _restricted_prfo_eigen_step(
        gradient_eigen, eigenvalues, tv_index, 1.0, null_threshold, trust_radius
    )
    if float(np.linalg.norm(unit_y)) <= trust_radius * (1.0 + ZERO_NORM_TOL):
        return 1.0, unit_y

    alpha_ceiling, alpha_min = _ALPHA_SEARCH_CEILING, 1.0
    alpha_max: float | None = None
    current_alpha = float(np.clip(max(alpha, _ALPHA_INIT_MIN), alpha_min, alpha_ceiling))
    tolerance = _ALPHA_STEP_REL_TOL * trust_radius
    best_alpha, best_y = 1.0, unit_y
    best_feasible: tuple[float, np.ndarray, float] | None = None

    for _ in range(max_iter):
        y_cand = _restricted_prfo_eigen_step(
            gradient_eigen,
            eigenvalues,
            tv_index,
            current_alpha,
            null_threshold,
            target_radius=None,
        )
        step_norm = float(np.linalg.norm(y_cand))
        best_alpha, best_y = current_alpha, y_cand
        if step_norm <= trust_radius + tolerance:
            err = abs(step_norm - trust_radius)
            if best_feasible is None or err < best_feasible[2]:
                best_feasible = (current_alpha, y_cand, err)
        if step_norm <= trust_radius and (trust_radius - step_norm) < tolerance:
            best_alpha, best_y = current_alpha, y_cand
            best_feasible = (current_alpha, y_cand, trust_radius - step_norm)
            break
        if step_norm > trust_radius:
            alpha_min = current_alpha
            if alpha_max is None:
                if current_alpha >= alpha_ceiling:
                    break
                current_alpha = min(current_alpha * _ALPHA_BRACKET_GROWTH, alpha_ceiling)
                continue
        else:
            alpha_max = current_alpha
        current_alpha = (
            math.sqrt(alpha_min * alpha_max)
            if alpha_max / max(alpha_min, 1.0) > _ALPHA_GEOM_BISECT_RATIO
            else 0.5 * (alpha_min + alpha_max)
        )
        if alpha_min >= alpha_max - _ALPHA_BISECT_REL_TOL * max(1.0, alpha_max):
            break

    res_alpha, res_y = (
        (best_feasible[0], best_feasible[1]) if best_feasible is not None else (best_alpha, best_y)
    )
    if float(np.linalg.norm(res_y)) < trust_radius * (1.0 - ZERO_NORM_TOL):
        res_y = _restricted_prfo_eigen_step(
            gradient_eigen,
            eigenvalues,
            tv_index,
            res_alpha,
            null_threshold,
            target_radius=trust_radius,
        )
    return res_alpha, res_y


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
    if eigendecomp is not None:
        eigenvalues, eigenvectors = eigendecomp
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(symmetrize_hessian(hessian))

    tv_index, transition_mode, _ = select_transition_mode(eigenvalues, eigenvectors, previous_mode)
    gradient_eigen = eigenvectors.T @ gradient
    alpha_opt, y_eigen = _alpha_and_eigen_for_trust_radius(
        gradient_eigen, eigenvalues, tv_index, trust_radius, alpha, max_alpha_iter
    )
    step_norm = float(np.linalg.norm(y_eigen))
    if step_norm > ZERO_NORM_TOL and step_norm > trust_radius:
        y_eigen = y_eigen * (trust_radius / step_norm)
    step = np.asarray(eigenvectors @ y_eigen, dtype=float)
    predicted_de = float(
        np.dot(y_eigen, gradient_eigen) + 0.5 * np.dot(y_eigen * y_eigen, eigenvalues)
    )
    return TSStepResult(
        step=step,
        predicted_energy_change=predicted_de,
        transition_mode=transition_mode,
        alpha=alpha_opt,
    )


def _predict_energy_change(
    step: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray | Callable[[np.ndarray], np.ndarray],
) -> float:
    h_step = hessian(step) if callable(hessian) else hessian @ step
    return float(np.dot(step, gradient) + 0.5 * np.dot(step, h_step))


def compute_step_quality(actual_energy_change: float, predicted_energy_change: float) -> float:
    """TS step quality factor Q in [-inf, 1]."""
    err = abs(actual_energy_change - predicted_energy_change)
    return float(1.0 - err / max(abs(predicted_energy_change), _STEP_QUALITY_ENERGY_FLOOR))


def adjust_trust_radius(
    trust_radius: float,
    step_quality: float,
    step_size: float,
    min_trust_radius: float,
    max_trust_radius: float,
) -> float:
    """Update trust radius from step quality (geomeTRIC-style)."""
    if step_quality >= _TRUST_RADIUS_EXPAND_QUALITY:
        return float(min(trust_radius * math.sqrt(2.0), max_trust_radius))
    if step_quality >= _TRUST_RADIUS_KEEP_QUALITY:
        return trust_radius
    return max(0.5 * min(trust_radius, step_size), min_trust_radius)


def _assemble_dense_hessian(hessp: HessianVectorProduct, n: int) -> np.ndarray:
    cols = np.empty((n, n), dtype=float)
    basis_vec = np.zeros(n, dtype=float)
    for i in range(n):
        basis_vec[i] = 1.0
        cols[:, i] = hessp(basis_vec)
        basis_vec[i] = 0.0
    return symmetrize_hessian(cols)


def _make_null_shifted_hessp(
    hessp: HessianVectorProduct, null_basis: np.ndarray
) -> HessianVectorProduct:
    """Wrap ``hessp`` to project out ``null_basis`` and shift it positively."""

    def _shifted(vec: np.ndarray) -> np.ndarray:
        proj_in = null_basis @ (null_basis.T @ vec)
        hv = hessp(vec - proj_in)
        hv_free = hv - null_basis @ (null_basis.T @ hv)
        return np.asarray(hv_free + _NULL_SUBSPACE_SHIFT * proj_in, dtype=float)

    return _shifted


def _project_unit_vector(vec: np.ndarray, null_basis: np.ndarray | None) -> np.ndarray | None:
    out = project_gradient(vec, null_basis) if null_basis is not None else vec.copy()
    norm = float(np.linalg.norm(out))
    return (out / norm) if norm > ZERO_NORM_TOL else None


def _filter_free_eigenpairs(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    null_basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    free_cols = np.linalg.norm(null_basis.T @ eigenvectors, axis=0) < _FREE_EIGENVECTOR_NULL_TOL
    if np.any(free_cols):
        return eigenvalues[free_cols], eigenvectors[:, free_cols]
    return None


@overload
def lowest_eigenpair(
    hessp: HessianVectorProduct,
    n: int,
    previous_mode: np.ndarray | None = None,
    null_threshold: float = NULL_MODE_THRESHOLD,
    null_basis: np.ndarray | None = None,
    *,
    return_dense: Literal[False] = False,
) -> tuple[float, np.ndarray]: ...


@overload
def lowest_eigenpair(
    hessp: HessianVectorProduct,
    n: int,
    previous_mode: np.ndarray | None = None,
    null_threshold: float = NULL_MODE_THRESHOLD,
    null_basis: np.ndarray | None = None,
    *,
    return_dense: Literal[True],
) -> tuple[float, np.ndarray, np.ndarray | None]: ...


def lowest_eigenpair(
    hessp: HessianVectorProduct,
    n: int,
    previous_mode: np.ndarray | None = None,
    null_threshold: float = NULL_MODE_THRESHOLD,
    null_basis: np.ndarray | None = None,
    *,
    return_dense: bool = False,
) -> tuple[float, np.ndarray] | tuple[float, np.ndarray, np.ndarray | None]:
    """Lowest vibrational Hessian eigenpair, or the previous mode by overlap."""
    if n <= 0:
        raise ValueError(f"System dimension n must be positive, got {n}")

    prev_norm = float(np.linalg.norm(previous_mode)) if previous_mode is not None else 0.0
    previous = (
        np.asarray(previous_mode, dtype=float) / prev_norm
        if (previous_mode is not None and math.isfinite(prev_norm) and prev_norm > ZERO_NORM_TOL)
        else None
    )
    active_null = null_basis if (null_basis is not None and null_basis.size > 0) else None

    def _dense_fallback() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if active_null is not None:
            q_full, r_full = np.linalg.qr(active_null, mode="complete")
            diag_r = np.abs(np.diag(r_full[: min(r_full.shape)]))
            rank = int(np.sum(diag_r > _SVD_RANK_TOL))
            q_free = q_full[:, rank:]
            h_q = np.column_stack(
                [np.asarray(hessp(q_free[:, j]), dtype=float) for j in range(q_free.shape[1])]
            )
            h_sub = symmetrize_hessian(q_free.T @ h_q)
            vals, vecs_sub = np.linalg.eigh(h_sub)
            projected = symmetrize_hessian(q_free @ h_sub @ q_free.T)
            return projected, vals, q_free @ vecs_sub
        assembled = _assemble_dense_hessian(hessp, n)
        vals, vecs = np.linalg.eigh(assembled)
        return assembled, vals, vecs

    dense_h: np.ndarray | None = None
    n_free = n - (active_null.shape[1] if active_null is not None else 0)
    if n_free <= 0:
        zero_mode = np.zeros(n, dtype=float)
        return (0.0, zero_mode, None) if return_dense else (0.0, zero_mode)
    if n <= _DENSE_EIGENPAIR_DIM_LIMIT or n_free <= _DENSE_EIGENPAIR_DIM_LIMIT:
        dense_h, eigenvalues, eigenvectors = _dense_fallback()
    else:
        matvec_fn = (
            _make_null_shifted_hessp(hessp, active_null) if active_null is not None else hessp
        )
        target_pairs = _ARPACK_PAIRS_WITH_NULL if active_null is not None else _ARPACK_PAIRS_NO_NULL
        n_pairs = min(target_pairs, max(n_free - 1, 1))
        op = LinearOperator((n, n), matvec=matvec_fn, dtype=float)

        v0 = _project_unit_vector(previous, active_null) if previous is not None else None
        if v0 is None:
            v0 = _project_unit_vector(np.random.default_rng(0).standard_normal(n), active_null)

        need_dense = v0 is None
        eigenvalues = np.empty(0, dtype=float)
        eigenvectors = np.empty((0, 0), dtype=float)
        if not need_dense:
            arpack_maxiter = max(_ARPACK_MIN_MAXITER, _ARPACK_DIM_MAXITER_FACTOR * n)
            converged = False
            for attempt_maxiter, attempt_ncv in (
                (arpack_maxiter, None),
                (2 * arpack_maxiter, min(n, max(4 * n_pairs + 1, _ARPACK_RETRY_MIN_NCV))),
            ):
                eigsh_kwargs: dict[str, Any] = {
                    "k": n_pairs,
                    "which": "SA",
                    "tol": _ARPACK_TOL,
                    "maxiter": attempt_maxiter,
                    "v0": v0,
                }
                if attempt_ncv is not None:
                    eigsh_kwargs["ncv"] = attempt_ncv
                try:
                    eigenvalues, eigenvectors = eigsh(op, **eigsh_kwargs)
                    converged = True
                    break
                except ArpackNoConvergence:
                    continue
            if not converged:
                need_dense = True
                logger.warning(
                    "ARPACK eigsh did not converge after retry (maxiter=%d, n=%d); "
                    "falling back to dense Hessian assembly.",
                    2 * arpack_maxiter,
                    n,
                )

        if not need_dense and active_null is not None:
            filtered = _filter_free_eigenpairs(eigenvalues, eigenvectors, active_null)
            if filtered is not None:
                eigenvalues, eigenvectors = filtered
            else:
                need_dense = True
        if need_dense or not np.any(np.abs(eigenvalues) > null_threshold):
            dense_h, eigenvalues, eigenvectors = _dense_fallback()

        order = np.argsort(eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]

    _idx, mode, eigenvalue = select_transition_mode(
        eigenvalues, eigenvectors, previous, null_threshold=null_threshold
    )
    return (eigenvalue, mode, dense_h) if return_dense else (eigenvalue, mode)


def build_image_operators(
    hessp: HessianVectorProduct,
    gradient: np.ndarray,
    lambda_min: float,
    mode: np.ndarray,
) -> tuple[np.ndarray, HessianVectorProduct]:
    """Build image gradient and symmetric subspace-decoupled image Hessian-vector product."""
    mode_norm = float(np.linalg.norm(mode))
    if mode_norm <= ZERO_NORM_TOL:
        return np.asarray(gradient, dtype=np.float64).copy(), hessp
    unit_mode = mode / mode_norm
    image_gradient = gradient - 2.0 * float(np.dot(gradient, unit_mode)) * unit_mode

    def image_hessp(vec: np.ndarray) -> np.ndarray:
        v_dot_u = float(np.dot(vec, unit_mode))
        v_perp = vec - v_dot_u * unit_mode
        hv = hessp(v_perp)
        hv_perp = hv - float(np.dot(hv, unit_mode)) * unit_mode
        return np.asarray(hv_perp - lambda_min * v_dot_u * unit_mode, dtype=np.float64)

    return image_gradient, image_hessp


def _get_trlib_subproblem_class(subproblem: str) -> Any:
    from scipy.optimize._trlib import get_trlib_quadratic_subproblem

    if subproblem == "krylov":
        return get_trlib_quadratic_subproblem(
            tol_rel_i=_TRLIB_KRYLOV_TOL_I, tol_rel_b=_TRLIB_KRYLOV_TOL_B
        )
    if subproblem == "ncg":
        return get_trlib_quadratic_subproblem(
            tol_rel_i=_TRLIB_NCG_TOL_I, tol_rel_b=_TRLIB_NCG_TOL_B
        )
    raise ValueError(f"Unknown trust-region subproblem {subproblem!r}; expected 'krylov' or 'ncg'")


def solve_trust_region_subproblem(
    gradient: np.ndarray,
    hessp: HessianVectorProduct,
    trust_radius: float,
    subproblem: str = "krylov",
) -> np.ndarray:
    """Solve a matrix-free trust-region subproblem for a quadratic model."""
    if float(np.linalg.norm(gradient)) <= ZERO_NORM_TOL:
        return np.zeros(len(gradient), dtype=float)
    sub = _get_trlib_subproblem_class(subproblem)(
        np.zeros(len(gradient)),
        lambda _x: 0.0,
        lambda _x: gradient,
        None,
        lambda _x, p: hessp(p),
    )
    step, _ = sub.solve(trust_radius)
    return np.asarray(step)


def compute_matrix_free_ts_step(
    gradient: np.ndarray,
    hessp: HessianVectorProduct | None,
    trust_radius: float,
    previous_mode: np.ndarray | None = None,
    subproblem: str = "krylov",
    null_basis: np.ndarray | None = None,
    cached_eigenpair: tuple[float, np.ndarray, np.ndarray | None] | None = None,
) -> TSStepResult:
    """Matrix-free TS step via lowest eigenpair + image-Hessian trust-region solve."""
    active_null = null_basis if (null_basis is not None and null_basis.size > 0) else None
    if cached_eigenpair is not None:
        lambda_min, mode, dense_h = cached_eigenpair
    else:
        if hessp is None:
            raise ValueError("hessp is required when cached_eigenpair is not provided")
        lambda_min, mode, dense_h = lowest_eigenpair(
            hessp,
            len(gradient),
            previous_mode=previous_mode,
            null_basis=active_null,
            return_dense=True,
        )
    mode_norm = float(np.linalg.norm(mode))
    if mode_norm > ZERO_NORM_TOL:
        mode = mode / mode_norm

    effective_hessp: HessianVectorProduct
    if dense_h is not None:

        def _dense_mv(vec: np.ndarray) -> np.ndarray:
            return np.asarray(dense_h @ vec, dtype=float)

        effective_hessp = _dense_mv
    elif hessp is not None:
        effective_hessp = hessp
    else:
        raise ValueError("hessp is required when cached_eigenpair has no dense Hessian")
    eff_gradient = project_gradient(gradient, active_null) if active_null is not None else gradient
    grad_along_mode = float(np.dot(eff_gradient, mode)) if mode_norm > ZERO_NORM_TOL else 0.0
    tr_base_hessp = (
        _make_null_shifted_hessp(effective_hessp, active_null)
        if active_null is not None
        else effective_hessp
    )
    image_gradient, image_hessp = build_image_operators(
        tr_base_hessp, eff_gradient, lambda_min, mode
    )
    step = solve_trust_region_subproblem(
        image_gradient, hessp=image_hessp, trust_radius=trust_radius, subproblem=subproblem
    )
    # Hard case in a convex region with gradient orthogonal to the softest mode:
    # Krylov/NCG subspace stays strictly perpendicular to ``mode``, so pad the
    # remaining trust radius along ``mode`` (mirroring RS-P-RFO hard-case escape).
    if (
        lambda_min > NULL_MODE_THRESHOLD
        and mode_norm > ZERO_NORM_TOL
        and abs(grad_along_mode) <= ZERO_NORM_TOL
    ):
        rem_sq = max(0.0, trust_radius * trust_radius - float(np.dot(step, step)))
        if rem_sq > 0.0:
            step = step + np.sqrt(rem_sq) * mode
    if active_null is not None:
        step = project_gradient(step, active_null)

    return TSStepResult(
        step=step,
        predicted_energy_change=_predict_energy_change(step, eff_gradient, effective_hessp),
        transition_mode=mode,
    )


def make_atoms_hessp(
    atoms: Atoms,
    x: np.ndarray,
    x_to_positions: Callable[[np.ndarray], np.ndarray],
    delta: float = DEFAULT_FD_HESSIAN_DELTA,
    basis: np.ndarray | None = None,
) -> HessianVectorProduct:
    """Central finite-difference Hessian-vector product from forces."""
    orig_calc = atoms.calc
    raw_calc = unwrap_symmetry_calculator(orig_calc)
    can_batch = check_calculator_batch_support(raw_calc)
    atoms_plus: Atoms | None = atoms.copy() if can_batch else None
    atoms_minus: Atoms | None = atoms.copy() if can_batch else None

    from famex.constraints import linear_frozen_mask

    frozen_flat = (
        linear_frozen_mask(atoms).ravel()
        if basis is None and getattr(atoms, "constraints", None)
        else None
    )
    if frozen_flat is not None and not np.any(frozen_flat):
        frozen_flat = None

    def _project(vec: np.ndarray) -> np.ndarray:
        if basis is not None:
            return project_gradient(vec, basis)
        if frozen_flat is not None and frozen_flat.size == vec.size:
            out = vec.copy()
            out[frozen_flat] = 0.0
            return out
        return vec

    def _eval_unwrapped_forces(positions: np.ndarray) -> np.ndarray:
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
        nonlocal can_batch
        projected = _project(np.asarray(vec, dtype=float))
        v_norm = float(np.linalg.norm(projected))
        if v_norm < ZERO_NORM_TOL:
            return np.zeros_like(projected)
        step = delta * (projected / v_norm)
        pos_plus, pos_minus = x_to_positions(x + step), x_to_positions(x - step)
        batched = None
        if can_batch and atoms_plus is not None and atoms_minus is not None:
            atoms_plus.set_positions(pos_plus)
            atoms_minus.set_positions(pos_minus)
            batched = evaluate_atoms_batch_properties(
                [atoms_plus, atoms_minus], raw_calc, properties=("forces",), supports_batch=True
            )
            if batched is None:
                can_batch = False
        if batched is not None:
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

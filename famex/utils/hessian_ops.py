"""Hessian helpers shared across optimizers and analysis."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

MAX_CONDITION_NUMBER = 1e18
_TR_BASIS_RANK_TOL = 1e-12
_LINEARITY_MOMENT_THRESHOLD_AMU_ANG2 = 1e-4


def optional_int(value: Any) -> int | None:
    """Coerce ``value`` to ``int``, or return ``None`` if that fails."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or not float(value).is_integer():
            return None
        return int(value)
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def bond_key(i: int, j: int) -> tuple[int, int]:
    """Return a canonical unordered bond key ``(min, max)``."""
    return (i, j) if i < j else (j, i)


def symmetrize_hessian(hessian: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return (H + Hᵀ) / 2 for a 2D square Hessian matrix."""
    arr = np.asarray(hessian, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {arr.shape}")
    return np.asarray(0.5 * (arr + arr.T), dtype=np.float64)


def coerce_square_hessian_shape(hessian: np.ndarray, n_atoms: int) -> np.ndarray:
    """Reshape ``hessian`` to ``(3N, 3N)`` when the tensor layout is compatible."""
    arr = np.asarray(hessian)
    expected_dim = 3 * n_atoms
    expected_shape = (expected_dim, expected_dim)
    if arr.shape == expected_shape:
        return arr

    # Squeeze leading singleton batch dimensions (e.g. (1, 3N, 3N) or (1, N, 3, N, 3))
    squeezed = arr
    while squeezed.ndim > 2 and squeezed.shape[0] == 1:
        squeezed = squeezed[0]

    if squeezed.shape == expected_shape:
        return squeezed
    if squeezed.shape in (
        (n_atoms, 3, n_atoms, 3),
        (expected_dim, n_atoms, 3),
        (n_atoms, 3, expected_dim),
    ):
        return squeezed.reshape(expected_shape)
    if squeezed.ndim == 1 and squeezed.size == expected_dim * expected_dim:
        return squeezed.reshape(expected_shape)

    msg = f"Hessian has unexpected shape {arr.shape}, expected {expected_shape} or ({n_atoms}, 3, {n_atoms}, 3)"
    raise ValueError(msg)


def autograd_hessian_rows_from_forces(forces: Any, positions: Any) -> list[Any]:
    """Build Hessian rows from force components via ``torch.autograd.grad``."""
    import torch

    flat_forces = forces.reshape(-1)
    total = int(flat_forces.numel())
    zero_row = torch.zeros_like(positions).reshape(-1).detach()
    rows: list[Any] = []
    for idx in range(total):
        component = flat_forces[idx]
        if not getattr(component, "requires_grad", False):
            rows.append(zero_row.clone())
            continue
        grad: Any = torch.autograd.grad(
            component,
            positions,
            retain_graph=(idx < total - 1),
            allow_unused=True,
        )[0]
        if grad is None:
            rows.append(zero_row.clone())
        else:
            rows.append((-grad).reshape(-1).detach())
    return rows


def build_translation_rotation_basis(
    positions: np.ndarray,
    masses: np.ndarray,
    *,
    include_rotations: bool = True,
) -> np.ndarray:
    """Build an orthonormal Cartesian translation/rotation basis."""
    positions_arr = np.asarray(positions, dtype=np.float64)
    masses_arr = np.asarray(masses, dtype=np.float64)
    n_atoms = positions_arr.shape[0]
    n_coords = 3 * n_atoms
    if n_atoms == 0:
        return np.zeros((0, 0), dtype=np.float64)

    pos_masses = np.where(masses_arr > 0.0, masses_arr, 0.0)
    total_mass = float(np.sum(pos_masses))
    if total_mass > 0.0:
        eff_masses = pos_masses
    else:
        eff_masses = np.ones(n_atoms, dtype=np.float64)
        total_mass = float(n_atoms)
    com = np.sum(positions_arr * eff_masses[:, None], axis=0) / total_mass
    rel = positions_arr - com

    modes: list[np.ndarray] = []

    for axis in range(3):
        mode = np.zeros(n_coords, dtype=np.float64)
        mode[axis::3] = 1.0
        norm = float(np.linalg.norm(mode))
        if norm > _TR_BASIS_RANK_TOL:
            modes.append(mode / norm)

    if include_rotations and n_atoms >= 2:
        r_sq = np.sum(rel * rel, axis=1)
        inertia = np.sum(eff_masses * r_sq) * np.eye(3, dtype=np.float64) - (
            (rel * eff_masses[:, None]).T @ rel
        )
        moments, axes = np.linalg.eigh(inertia)
        max_moment = float(moments[-1])
        if max_moment > _TR_BASIS_RANK_TOL:
            moment_tol = max(_LINEARITY_MOMENT_THRESHOLD_AMU_ANG2, 1e-6 * max_moment)
            for idx in range(3):
                if float(moments[idx]) < moment_tol:
                    continue
                axis_vec = axes[:, idx]
                rot = np.cross(axis_vec, rel).reshape(-1)
                norm = float(np.linalg.norm(rot))
                if norm > _TR_BASIS_RANK_TOL:
                    modes.append(rot / norm)

    if not modes:
        return np.zeros((n_coords, 0), dtype=np.float64)

    basis = np.column_stack(modes)
    q, r = np.linalg.qr(basis)
    return np.asarray(q[:, np.abs(np.diag(r)) > 1e-8], dtype=np.float64)


def build_residual_tr_basis(
    positions: np.ndarray,
    masses: np.ndarray,
    frozen_dofs: np.ndarray,
) -> np.ndarray:
    """Return orthonormal Cartesian rigid-rotation basis leaving ``frozen_dofs`` immobile."""
    b_tr = build_translation_rotation_basis(positions, masses, include_rotations=True)
    if b_tr.size == 0 or frozen_dofs.size == 0:
        return np.zeros((3 * len(positions), 0), dtype=np.float64)
    _u, s, vt = np.linalg.svd(b_tr[frozen_dofs, :], full_matrices=True)
    rank = int(np.sum(s >= 1e-10))
    if rank >= vt.shape[0]:
        return np.zeros((b_tr.shape[0], 0), dtype=np.float64)
    q_rot, r_rot = np.linalg.qr(b_tr @ vt[rank:, :].T)
    return np.asarray(q_rot[:, np.abs(np.diag(r_rot)) > 1e-10], dtype=np.float64)


def project_gradient(gradient: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project gradient onto subspace orthogonal to translation/rotation."""
    if basis.size == 0:
        return gradient
    return cast(np.ndarray, gradient - basis @ (basis.T @ gradient))


def project_hessian(hessian: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project Hessian onto subspace orthogonal to ``basis`` in O(k * N^2) time."""
    if basis.size == 0:
        return hessian
    tmp = hessian - basis @ (basis.T @ hessian)
    return cast(np.ndarray, tmp - (tmp @ basis) @ basis.T)


def compute_hessian_metrics(
    hessian: np.ndarray,
    positions: np.ndarray | None = None,
    masses: np.ndarray | None = None,
) -> dict[str, float | int | bool]:
    """Return RMS, asymmetry, condition number, vibrational counts, and NaN/Inf flags."""
    arr = np.asarray(hessian)
    if arr.size == 0:
        return {
            "rms_value": 0.0,
            "max_asymmetry": 0.0,
            "condition_number": 0.0,
            "n_nonzero_vibrational": 0,
            "n_null": 0,
            "has_nan": False,
            "has_inf": False,
        }
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {arr.shape}")

    has_nan = bool(np.any(np.isnan(arr)))
    has_inf = bool(np.any(np.isinf(arr)))
    if has_nan or has_inf:
        return {
            "rms_value": float("nan"),
            "max_asymmetry": float("nan"),
            "condition_number": float("inf"),
            "n_nonzero_vibrational": 0,
            "n_null": 0,
            "has_nan": has_nan,
            "has_inf": has_inf,
        }

    condition_number, vibrational, n_null = condition_number_and_vibrational_eigenvalues(
        arr, positions=positions, masses=masses
    )
    n_nonzero = int(np.count_nonzero(vibrational)) if len(vibrational) else 0
    arr_f64 = np.asarray(arr, dtype=np.float64)
    return {
        "rms_value": float(np.sqrt(np.mean(arr_f64**2))),
        "max_asymmetry": float(np.max(np.abs(arr_f64 - arr_f64.T))),
        "condition_number": condition_number,
        "n_nonzero_vibrational": n_nonzero,
        "n_null": n_null,
        "has_nan": False,
        "has_inf": False,
    }


def condition_number_and_vibrational_eigenvalues(
    hessian: np.ndarray,
    positions: np.ndarray | None = None,
    masses: np.ndarray | None = None,
) -> tuple[float, np.ndarray, int]:
    """Return condition number, vibrational eigenvalues, and null-mode count.

    When ``positions`` and ``masses`` are provided for a matching 3N×3N Hessian,
    translations/rotations are projected out before the vibrational block is
    used for the condition number.
    """
    matrix = symmetrize_hessian(hessian)
    n_null = 0
    if positions is not None and masses is not None:
        positions_arr = np.asarray(positions, dtype=np.float64)
        masses_arr = np.asarray(masses, dtype=np.float64)
        n_atoms = positions_arr.shape[0]
        if (
            positions_arr.ndim == 2
            and positions_arr.shape[1] == 3
            and masses_arr.shape == (n_atoms,)
            and matrix.shape == (3 * n_atoms, 3 * n_atoms)
        ):
            basis = build_translation_rotation_basis(positions_arr, masses_arr)
            n_null = int(basis.shape[1]) if basis.size else 0
            matrix = project_hessian(matrix, basis)

    if matrix.shape[0] <= n_null:
        return 0.0, np.asarray([], dtype=np.float64), n_null

    eigenvalues = np.linalg.eigvalsh(matrix)
    eigenvalues = eigenvalues[np.isfinite(eigenvalues)]
    if n_null > 0 and len(eigenvalues) > n_null:
        vibrational = eigenvalues[np.argsort(np.abs(eigenvalues))[n_null:]]
    else:
        vibrational = eigenvalues

    if np.any(vibrational == 0):
        return float("inf"), vibrational, n_null

    eigenvalues_abs = np.abs(vibrational)
    if len(eigenvalues_abs) == 0:
        return float("inf"), vibrational, n_null
    condition_number = float(np.max(eigenvalues_abs) / np.min(eigenvalues_abs))
    return condition_number, vibrational, n_null


def frequencies_from_hessian(
    hessian: np.ndarray,
    atoms: Atoms,
    indices: list[int] | None = None,
    *,
    project_tr: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project (optional) and diagonalize a Hessian into frequencies and modes."""
    # Deferred to avoid analysis ↔ utils import cycles at module load.
    from famex.analysis.normal_modes import diagonalize_mass_weighted_hessian

    if indices is None:
        indices = list(range(len(atoms)))

    working = np.asarray(hessian, dtype=np.float64)
    if project_tr and len(set(indices)) == len(atoms):
        positions = atoms.get_positions()[indices]
        masses = atoms.get_masses()[indices]
        include_rotations = not bool(np.any(atoms.pbc))
        basis = build_translation_rotation_basis(
            positions,
            masses,
            include_rotations=include_rotations,
        )
        if basis.size > 0:
            if np.all(masses > 0.0):
                sqrt_m = np.repeat(np.sqrt(masses), 3)
                inv_sqrt_m = 1.0 / sqrt_m
                q, r = np.linalg.qr(sqrt_m[:, None] * basis)
                mw_basis = q[:, np.abs(np.diag(r)) > _TR_BASIS_RANK_TOL]
                mw_hessian = (working * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
                mw_projected = project_hessian(mw_hessian, mw_basis)
                working = symmetrize_hessian((mw_projected * sqrt_m[:, None]) * sqrt_m[None, :])
            else:
                working = project_hessian(working, basis)

    return diagonalize_mass_weighted_hessian(working, atoms, indices)

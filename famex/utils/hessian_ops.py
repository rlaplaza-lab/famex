"""Hessian and normal-mode linear algebra helpers shared across optimizers and analysis."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from ase import Atoms, units
from numpy.typing import NDArray

from famex.utils.validation import ZERO_NORM_TOL, validate_unique_index_list

# Condition-number warning cap; SVD/QR rank tolerances (QR uses 100x headroom for Gram-Schmidt drift).
MAX_CONDITION_NUMBER = 1e18
_TR_QR_RANK_TOL = 1e-10
RELATIVE_INERTIA_TOL = 1e-6
LINEARITY_MOMENT_THRESHOLD_AMU_ANG2 = 1e-4
# Residual rigid-body TR symmetry verification tolerances (eV/Å and eV/Å²).
# Factor 2.0 (Å⁻¹) bounds geometric stiffness ||F|| / R for molecular radius R >= 0.5 Å.
_RESIDUAL_TR_TORQUE_REL_TOL = 1e-3
_RESIDUAL_TR_CURVATURE_TOL = 0.25
_RESIDUAL_TR_FORCE_REF_FLOOR = 1.0
_RESIDUAL_TR_CURVATURE_FORCE_FACTOR = 2.0
# Eigenvalues of mass-weighted Hessian are in eV / (amu * Å^2); convert to cm^-1.
_ANGSTROM_PER_METER = 1e10
_ASE_EIG_TO_CM1 = float(
    ((units._hplanck / (2.0 * np.pi)) * _ANGSTROM_PER_METER / np.sqrt((1.0 / units.J) * units._amu))
    / units.invcm
)

__all__ = [
    "LINEARITY_MOMENT_THRESHOLD_AMU_ANG2",
    "MAX_CONDITION_NUMBER",
    "autograd_hessian_rows_from_forces",
    "build_residual_tr_basis",
    "build_translation_rotation_basis",
    "center_of_mass",
    "coerce_square_hessian_shape",
    "condition_number_and_vibrational_eigenvalues",
    "determine_degrees_of_freedom",
    "frequencies_from_hessian",
    "is_linear_molecule",
    "is_residual_tr_symmetry_preserved",
    "max_hessian_asymmetry",
    "mode_atom_indices",
    "principal_moments_and_axes",
    "project_gradient",
    "project_hessian",
    "rigid_tr_dof",
    "symmetrize_hessian",
]


def _require_square_2d(hessian: NDArray[Any]) -> NDArray[np.float64]:
    arr = np.asarray(hessian, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {arr.shape}")
    return arr


def symmetrize_hessian(hessian: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return (H + Hᵀ) / 2 for a 2D square Hessian matrix."""
    arr = _require_square_2d(hessian)
    return np.asarray(0.5 * (arr + arr.T), dtype=np.float64)


def coerce_square_hessian_shape(hessian: np.ndarray, n_atoms: int) -> np.ndarray:
    """Reshape ``hessian`` to ``(3N, 3N)`` when the tensor layout is compatible."""
    arr = np.asarray(hessian)
    expected_dim = 3 * n_atoms
    expected_shape = (expected_dim, expected_dim)
    if arr.shape == expected_shape:
        return arr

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
    zero_row: Any | None = None
    rows: list[Any] = []
    for idx in range(total):
        component = flat_forces[idx]
        grad: Any = (
            torch.autograd.grad(
                component,
                positions,
                retain_graph=(idx < total - 1),
                allow_unused=True,
            )[0]
            if getattr(component, "requires_grad", False)
            else None
        )
        if grad is None:
            if zero_row is None:
                zero_row = torch.zeros_like(positions).reshape(-1).detach()
            rows.append(zero_row.clone())
        else:
            rows.append((-grad).reshape(-1).detach())
    return rows


def _as_2d_basis(basis: np.ndarray) -> NDArray[np.float64]:
    arr = np.asarray(basis, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def linearity_moment_tol(max_moment: float) -> float:
    return max(LINEARITY_MOMENT_THRESHOLD_AMU_ANG2, RELATIVE_INERTIA_TOL * max_moment)


def _mass_weight(hessian: np.ndarray, inv_sqrt_m: np.ndarray) -> NDArray[np.float64]:
    return np.asarray((hessian * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :], dtype=np.float64)


def center_of_mass(positions: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(center_of_mass, effective_masses)`` with geometric fallback for non-positive masses."""
    if len(positions) == 0:
        return np.zeros(3, dtype=np.float64), np.zeros(0, dtype=np.float64)
    pos_masses = np.where(np.isfinite(masses) & (masses > 0.0), masses, 0.0)
    total_mass = float(np.sum(pos_masses))
    if total_mass > 0.0:
        eff_masses = pos_masses
    else:
        eff_masses = np.ones(len(positions), dtype=np.float64)
        total_mass = float(len(positions))
    return np.asarray(
        np.sum(positions * eff_masses[:, None], axis=0) / total_mass, dtype=np.float64
    ), eff_masses


def principal_moments_and_axes(
    positions: np.ndarray,
    masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(rel_positions, sorted_moments, principal_axes)`` about center of mass."""
    if len(positions) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(3, dtype=np.float64), np.eye(3)
    com, eff_masses = center_of_mass(positions, masses)
    rel = positions - com
    r_sq = np.sum(rel * rel, axis=1)
    inertia = np.sum(eff_masses * r_sq) * np.eye(3, dtype=np.float64) - (
        (rel * eff_masses[:, None]).T @ rel
    )
    moments, axes = np.linalg.eigh(inertia)
    return rel, moments, axes


def rigid_tr_dof(linear: bool) -> int:
    """Return rigid translation + rotation degrees of freedom (5 linear, 6 nonlinear)."""
    return 5 if linear else 6


def is_linear_molecule(atoms: Atoms, indices: list[int]) -> bool:
    """Return True if the selected atoms form a linear geometry (diatomic or collinear)."""
    if len(atoms) == 0:
        raise ValueError("Atoms object must contain at least one atom")
    if len(indices) <= 1:
        return False
    if len(indices) == 2:
        return True
    idx_arr = np.asarray(indices, dtype=np.intp)
    _, moments, _ = principal_moments_and_axes(
        atoms.positions[idx_arr], atoms.get_masses()[idx_arr]
    )
    return bool(moments[0] < linearity_moment_tol(float(moments[-1])))


def determine_degrees_of_freedom(atoms: Atoms, indices: list[int]) -> int:
    """Return number of rigid translation + rotation degrees of freedom to remove."""
    if len(atoms) == 0:
        raise ValueError("Atoms object must contain at least one atom")
    if len(indices) == 0:
        return 0
    if len(indices) == 1:
        return 3
    return rigid_tr_dof(is_linear_molecule(atoms, indices))


def mode_atom_indices(
    n_atoms: int,
    normal_modes: np.ndarray,
    frequency_result: dict[str, Any],
) -> list[int] | None:
    """Map normal-mode rows to atom indices, including partial Hessian analyses."""
    modes_arr = np.asarray(normal_modes)
    if modes_arr.ndim != 2 or n_atoms < 0:
        return None

    indices = frequency_result.get("indices")
    if indices is not None:
        try:
            resolved = validate_unique_index_list(indices, n_atoms, allow_empty=True)
        except ValueError:
            return None
        return resolved if modes_arr.shape[0] == 3 * len(resolved) else None

    if modes_arr.shape[0] == 3 * n_atoms:
        return list(range(n_atoms))
    return None


def build_translation_rotation_basis(
    positions: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    """Build an orthonormal Cartesian translation/rotation basis."""
    positions_arr = np.asarray(positions, dtype=np.float64)
    masses_arr = np.asarray(masses, dtype=np.float64)
    n_atoms = positions_arr.shape[0]
    n_coords = 3 * n_atoms
    if n_atoms == 0:
        return np.zeros((0, 0), dtype=np.float64)

    inv_sqrt_n = 1.0 / np.sqrt(n_atoms)
    modes: list[np.ndarray] = []
    for axis in range(3):
        mode = np.zeros(n_coords, dtype=np.float64)
        mode[axis::3] = inv_sqrt_n
        modes.append(mode)

    if n_atoms >= 2:
        rel, moments, axes = principal_moments_and_axes(positions_arr, masses_arr)
        max_moment = float(moments[-1])
        if max_moment > ZERO_NORM_TOL:
            moment_tol = linearity_moment_tol(max_moment)
            for idx in range(3):
                if float(moments[idx]) < moment_tol:
                    continue
                rot = np.cross(axes[:, idx], rel).reshape(-1)
                norm = float(np.linalg.norm(rot))
                if norm > ZERO_NORM_TOL:
                    modes.append(rot / norm)

    q, r = np.linalg.qr(np.column_stack(modes))
    return np.asarray(q[:, np.abs(np.diag(r)) > _TR_QR_RANK_TOL], dtype=np.float64)


def build_residual_tr_basis(
    positions: np.ndarray,
    masses: np.ndarray,
    frozen_dofs: np.ndarray,
) -> np.ndarray:
    """Return orthonormal Cartesian rigid translation/rotation basis leaving ``frozen_dofs`` immobile."""
    b_tr = build_translation_rotation_basis(positions, masses)
    if b_tr.size == 0:
        return np.zeros((3 * len(positions), 0), dtype=np.float64)
    if frozen_dofs.size == 0:
        return b_tr
    _u, s, vt = np.linalg.svd(b_tr[frozen_dofs, :], full_matrices=True)
    rank = int(np.sum(s >= _TR_QR_RANK_TOL))
    if rank >= vt.shape[0]:
        return np.zeros((b_tr.shape[0], 0), dtype=np.float64)
    q_rot, r_rot = np.linalg.qr(b_tr @ vt[rank:, :].T)
    return np.asarray(q_rot[:, np.abs(np.diag(r_rot)) > _TR_QR_RANK_TOL], dtype=np.float64)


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


def condition_number_and_vibrational_eigenvalues(
    hessian: np.ndarray,
    positions: np.ndarray | None = None,
    masses: np.ndarray | None = None,
    *,
    null_basis: np.ndarray | None = None,
) -> tuple[float, np.ndarray, int]:
    """Return condition number, vibrational eigenvalues, and null-mode count."""
    matrix = symmetrize_hessian(hessian)
    n_null = 0
    if null_basis is not None and null_basis.size > 0:
        basis_2d = _as_2d_basis(null_basis)
        if basis_2d.shape[0] == matrix.shape[0]:
            n_null = int(basis_2d.shape[1])
            matrix = project_hessian(matrix, basis_2d)
    elif positions is not None and masses is not None:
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
    if len(eigenvalues) <= n_null:
        return float("inf"), np.asarray([], dtype=np.float64), n_null
    vibrational = (
        eigenvalues[np.argsort(np.abs(eigenvalues))[n_null:]] if n_null > 0 else eigenvalues
    )
    if np.any(vibrational == 0):
        return float("inf"), vibrational, n_null

    eigenvalues_abs = np.abs(vibrational)
    return float(np.max(eigenvalues_abs) / np.min(eigenvalues_abs)), vibrational, n_null


def _validate_positive_masses(masses: np.ndarray) -> NDArray[np.float64]:
    arr = np.asarray(masses, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("All selected atoms must have strictly positive finite masses")
    return arr


def _project_mw_hessian_with_weights(
    hessian: NDArray[np.float64],
    sqrt_m: NDArray[np.float64],
    inv_sqrt_m: NDArray[np.float64],
    basis: np.ndarray,
) -> NDArray[np.float64]:
    basis_2d = _as_2d_basis(basis)
    u, s, _ = np.linalg.svd(sqrt_m[:, None] * basis_2d, full_matrices=False)
    tol = ZERO_NORM_TOL * max(float(s[0]), 1.0) if s.size else ZERO_NORM_TOL
    mw_basis = u[:, s > tol]
    mw_hessian = _mass_weight(hessian, inv_sqrt_m)
    return symmetrize_hessian(project_hessian(mw_hessian, mw_basis))


def max_hessian_asymmetry(hessian: np.ndarray) -> float | None:
    """Return ``max(abs(H - H.T))`` for a finite non-empty square Hessian, else ``None``."""
    arr = np.asarray(hessian, dtype=np.float64)
    if (
        arr.size == 0
        or arr.ndim != 2
        or arr.shape[0] != arr.shape[1]
        or not np.all(np.isfinite(arr))
    ):
        return None
    return float(np.max(np.abs(arr - arr.T)))


def is_residual_tr_symmetry_preserved(
    q_tr: np.ndarray,
    *,
    forces: np.ndarray | None = None,
    hessian: np.ndarray | None = None,
    torque_rel_tol: float = _RESIDUAL_TR_TORQUE_REL_TOL,
    curvature_tol: float = _RESIDUAL_TR_CURVATURE_TOL,
    force_scale: float | None = None,
) -> bool:
    """Return True if residual rigid-body modes in ``q_tr`` experience negligible torque/curvature."""
    if q_tr.size == 0 or not np.all(np.isfinite(q_tr)):
        return False
    f_norm = 0.0
    if forces is not None:
        f_flat = np.asarray(forces, dtype=np.float64).reshape(-1)
        if f_flat.shape[0] != q_tr.shape[0] or not np.all(np.isfinite(f_flat)):
            return False
        f_norm = float(np.linalg.norm(f_flat))
        if not np.isfinite(f_norm):
            return False
        torque_norm = float(np.linalg.norm(q_tr.T @ f_flat))
        ref_scale = (
            max(f_norm, _RESIDUAL_TR_FORCE_REF_FLOOR)
            if force_scale is None
            else max(f_norm, force_scale)
        )
        if not np.isfinite(torque_norm) or torque_norm > torque_rel_tol * ref_scale:
            return False
    if hessian is not None:
        h_arr = np.asarray(hessian, dtype=np.float64)
        if h_arr.shape != (q_tr.shape[0], q_tr.shape[0]) or not np.all(np.isfinite(h_arr)):
            return False
        col_norm = float(np.max(np.linalg.norm(h_arr @ q_tr, axis=0)))
        if not np.isfinite(col_norm) or col_norm > max(
            curvature_tol, _RESIDUAL_TR_CURVATURE_FORCE_FACTOR * f_norm
        ):
            return False
    return True


def frequencies_from_hessian(
    hessian: np.ndarray,
    atoms: Atoms,
    indices: list[int] | None = None,
    *,
    project_tr: bool = True,
    extra_basis: np.ndarray | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project (optional) and diagonalize a Hessian into frequencies (cm⁻¹) and normal modes."""
    if indices is None:
        indices = list(range(len(atoms)))

    working = np.asarray(hessian, dtype=np.float64)
    masses = atoms.get_masses()[indices] if indices else np.zeros(0, dtype=np.float64)
    expected_dim = 3 * len(masses)
    if working.shape != (expected_dim, expected_dim):
        raise ValueError(
            f"Hessian shape {working.shape} does not match expected ({expected_dim}, {expected_dim})"
        )
    if expected_dim == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    valid_masses = _validate_positive_masses(masses)
    sqrt_m = np.repeat(np.sqrt(valid_masses), 3)
    inv_sqrt_m = 1.0 / sqrt_m

    basis_parts: list[np.ndarray] = []
    if project_tr and len(indices) == len(atoms) and len(set(indices)) == len(atoms):
        pos = atoms.positions if indices == list(range(len(atoms))) else atoms.positions[indices]
        tr_basis = build_translation_rotation_basis(pos, valid_masses)
        if tr_basis.size > 0:
            basis_parts.append(tr_basis)
    if extra_basis is not None and extra_basis.size > 0:
        basis_parts.append(_as_2d_basis(extra_basis))
    if basis_parts:
        basis = basis_parts[0] if len(basis_parts) == 1 else np.hstack(basis_parts)
        mw = _project_mw_hessian_with_weights(working, sqrt_m, inv_sqrt_m, basis)
    else:
        mw = symmetrize_hessian(_mass_weight(working, inv_sqrt_m))

    eigvals, eigvecs = np.linalg.eigh(mw)
    frequencies = np.asarray(
        np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * _ASE_EIG_TO_CM1,
        dtype=np.float64,
    )
    modes = np.asarray(eigvecs * inv_sqrt_m[:, None], dtype=np.float64)
    return frequencies, modes

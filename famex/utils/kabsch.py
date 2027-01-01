"""Kabsch rigid alignment and SO(3) rotation utilities.

Convention note:
- Kabsch alignment helpers (``proper_rotation_about_origin``, ``kabsch_transform``,
  ``align_rigid_with_roll``, ``kabsch_rmsd``) use the **row-vector** convention
  (``mov @ R + t ≈ ref``).
- ``rodrigues_rotation_matrix`` uses the standard SO(3) **column-vector** convention
  (``R @ v``), so row-vector callers apply ``@ R.T``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np

from famex.utils.validation import ZERO_NORM_TOL

_T = TypeVar("_T")

# Numerical floor for 2-point bond-axis degeneracy (Å).
AXIS_NORM_TOL = 1e-8


def proper_rotation_about_origin(ref_vecs: np.ndarray, mov_vecs: np.ndarray) -> np.ndarray:
    """Return proper SO(3) rotation ``R`` minimizing ``||mov_vecs @ R - ref_vecs||``."""
    ref_arr = np.asarray(ref_vecs, dtype=float)
    mov_arr = np.asarray(mov_vecs, dtype=float)
    if len(ref_arr) != len(mov_arr):
        raise ValueError("Kabsch rotation requires matching point counts")
    if len(ref_arr) == 0:
        return np.eye(3)
    cov = mov_arr.T @ ref_arr
    if not np.all(np.isfinite(cov)):
        raise ValueError("Kabsch rotation received non-finite coordinates")
    v, _s, wt = np.linalg.svd(cov)
    d = -1.0 if float(np.linalg.det(v @ wt)) < 0.0 else 1.0
    return np.asarray(v @ np.diag([1.0, 1.0, d]) @ wt, dtype=float)


def kabsch_transform(ref: np.ndarray, mov: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(R, t, rmsd)`` for the rigid map ``mov @ R + t ≈ ref``."""
    ref_arr = np.asarray(ref, dtype=float)
    mov_arr = np.asarray(mov, dtype=float)
    if len(ref_arr) != len(mov_arr):
        raise ValueError("Kabsch requires matching point counts")
    if len(ref_arr) == 0:
        return np.eye(3), np.zeros(3), 0.0
    if not (np.all(np.isfinite(ref_arr)) and np.all(np.isfinite(mov_arr))):
        raise ValueError("Kabsch received non-finite coordinates")
    ref_c = ref_arr.mean(axis=0)
    mov_c = mov_arr.mean(axis=0)
    if len(ref_arr) == 1:
        return np.eye(3), ref_c - mov_c, 0.0
    rotation = proper_rotation_about_origin(ref_arr - ref_c, mov_arr - mov_c)
    translation = ref_c - mov_c @ rotation
    aligned = mov_arr @ rotation + translation
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref_arr) ** 2, axis=1))))
    return rotation, translation, rmsd


def rodrigues_rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return 3×3 right-handed column-vector rotation matrix ``R`` (``R @ v``; use ``v @ R.T`` for rows)."""
    axis_arr = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis_arr))
    if norm < ZERO_NORM_TOL:
        return np.eye(3, dtype=float)
    kx, ky, kz = axis_arr / norm
    k_mat = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=float,
    )
    return np.asarray(
        np.eye(3, dtype=float) + np.sin(angle) * k_mat + (1.0 - np.cos(angle)) * (k_mat @ k_mat),
        dtype=float,
    )


def align_rigid_with_roll(
    ref_core: np.ndarray,
    mov_core: np.ndarray,
    mov_points: np.ndarray,
    *,
    ref_aux: np.ndarray | None = None,
    mov_aux: np.ndarray | None = None,
) -> np.ndarray:
    """Align ``mov_points`` onto ``ref_core`` handling 1-, 2-, and >=3-point cores.

    For 1-point cores, translates ``mov_core[0]`` onto ``ref_core[0]`` and (if
    ``ref_aux``/``mov_aux`` are provided) rotates about the anchor.
    For 2-point cores, aligns the bond vector via Kabsch and resolves roll about
    the axis using ``ref_aux``/``mov_aux`` (if provided).
    For >=3-point cores, uses standard ``kabsch_transform``.
    """
    ref_c = np.asarray(ref_core, dtype=float)
    mov_c = np.asarray(mov_core, dtype=float)
    pts = np.asarray(mov_points, dtype=float)
    if len(ref_c) != len(mov_c):
        raise ValueError("Kabsch alignment requires matching core point counts")
    n = len(ref_c)
    if n == 0:
        return pts.copy()
    if n >= 3:
        rot, trans, _ = kabsch_transform(ref_c, mov_c)
        return np.asarray(pts @ rot + trans, dtype=float)
    if ref_aux is not None and mov_aux is not None and len(ref_aux) != len(mov_aux):
        raise ValueError("Kabsch alignment requires matching auxiliary point counts")
    if n == 1:
        r0, m0 = ref_c[0], mov_c[0]
        if ref_aux is not None and mov_aux is not None and len(ref_aux) > 0:
            rot = proper_rotation_about_origin(
                np.asarray(ref_aux, dtype=float) - r0,
                np.asarray(mov_aux, dtype=float) - m0,
            )
            return np.asarray((pts - m0) @ rot + r0, dtype=float)
        return np.asarray(pts + (r0 - m0), dtype=float)

    # n == 2: align bond axis, then resolve roll around the bond axis.
    rot, trans, _ = kabsch_transform(ref_c, mov_c)
    aligned = pts @ rot + trans
    axis = ref_c[1] - ref_c[0]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < AXIS_NORM_TOL or ref_aux is None or mov_aux is None or len(ref_aux) == 0:
        return np.asarray(aligned, dtype=float)

    u = axis / axis_norm
    origin = ref_c[0]
    r_aux = np.asarray(ref_aux, dtype=float) - origin
    m_aux = (np.asarray(mov_aux, dtype=float) @ rot + trans) - origin
    r_perp = r_aux - np.outer(r_aux @ u, u)
    m_perp = m_aux - np.outer(m_aux @ u, u)
    cos_sum = float(np.sum(m_perp * r_perp))
    sin_sum = float(np.sum(np.cross(m_perp, r_perp) @ u))
    if abs(cos_sum) < ZERO_NORM_TOL and abs(sin_sum) < ZERO_NORM_TOL:
        return np.asarray(aligned, dtype=float)
    roll = rodrigues_rotation_matrix(u, float(np.arctan2(sin_sum, cos_sum))).T
    return np.asarray((aligned - origin) @ roll + origin, dtype=float)


def kabsch_rmsd(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    """RMSD after optimally rotating/translating ``pos_b`` onto ``pos_a``."""
    if len(pos_a) != len(pos_b):
        return float("inf")
    if len(pos_a) == 0:
        return 0.0
    _rotation, _translation, rmsd = kabsch_transform(pos_a, pos_b)
    return rmsd


def fibonacci_sphere(n_points: int) -> np.ndarray:
    """Return ``(n_points, 3)`` deterministic quasi-uniform unit vectors on S^2."""
    if n_points <= 0:
        return np.empty((0, 3), dtype=np.float64)
    if n_points == 1:
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_points, dtype=np.float64)
    y = 1.0 - (idx / (n_points - 1)) * 2.0
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    return np.stack([np.cos(theta) * radius, y, np.sin(theta) * radius], axis=1)


def greedy_rmsd_dedup(
    items: Sequence[_T],
    distance_fn: Callable[[_T, _T], float],
    rmsd_tol: float,
    *,
    energy_fn: Callable[[_T], float] | None = None,
    energy_tol: float = 0.0,
    energy_window: float = 0.0,
    max_keep: int | None = None,
) -> tuple[list[_T], int, int]:
    """Greedy deduplication over pre-ranked ``items`` with optional energy window/tolerance.

    Returns ``(kept, n_pruned_duplicates, n_pruned_energy_window)``.
    """
    if not items:
        return [], 0, 0
    e_min = float(energy_fn(items[0])) if energy_fn is not None else 0.0
    kept: list[_T] = []
    kept_energies: list[float] = []
    n_dups = 0
    n_window = 0
    for item in items:
        if max_keep is not None and len(kept) >= max_keep:
            break
        energy = float(energy_fn(item)) if energy_fn is not None else 0.0
        if energy_fn is not None and energy_window > 0.0 and (energy - e_min) > energy_window:
            n_window += 1
            continue
        is_dup = rmsd_tol > 0.0 and any(
            (energy_fn is None or energy_tol <= 0.0 or abs(energy - ke) <= energy_tol)
            and distance_fn(item, ref) < rmsd_tol
            for ref, ke in zip(kept, kept_energies, strict=True)
        )
        if is_dup:
            n_dups += 1
        else:
            kept.append(item)
            kept_energies.append(energy)
    return kept, n_dups, n_window


__all__ = [
    "AXIS_NORM_TOL",
    "align_rigid_with_roll",
    "fibonacci_sphere",
    "greedy_rmsd_dedup",
    "kabsch_rmsd",
    "kabsch_transform",
    "proper_rotation_about_origin",
    "rodrigues_rotation_matrix",
]

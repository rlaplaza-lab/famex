"""Kabsch rigid alignment (row-vector convention: ``mov @ R + t ≈ ref``)."""

from __future__ import annotations

import numpy as np


def proper_rotation_about_origin(ref_vecs: np.ndarray, mov_vecs: np.ndarray) -> np.ndarray:
    """Return proper SO(3) rotation ``R`` minimizing ``||mov_vecs @ R - ref_vecs||``."""
    ref_arr = np.asarray(ref_vecs, dtype=float)
    mov_arr = np.asarray(mov_vecs, dtype=float)
    if len(ref_arr) != len(mov_arr):
        raise ValueError("Kabsch rotation requires matching point counts")
    if len(ref_arr) == 0:
        return np.eye(3)
    cov = mov_arr.T @ ref_arr
    try:
        v, _s, wt = np.linalg.svd(cov)
        d = float(np.sign(np.linalg.det(v @ wt)))
        if d == 0.0:
            d = 1.0
        rotation = v @ np.diag([1.0, 1.0, d]) @ wt
    except np.linalg.LinAlgError:
        rotation = np.eye(3)
    return np.asarray(rotation, dtype=float)


def kabsch_transform(ref: np.ndarray, mov: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(R, t, rmsd)`` for the rigid map ``mov @ R + t ≈ ref``."""
    ref_arr = np.asarray(ref, dtype=float)
    mov_arr = np.asarray(mov, dtype=float)
    if len(ref_arr) != len(mov_arr):
        raise ValueError("Kabsch requires matching point counts")
    if len(ref_arr) == 0:
        return np.eye(3), np.zeros(3), 0.0
    ref_c = ref_arr.mean(axis=0)
    mov_c = mov_arr.mean(axis=0)
    if len(ref_arr) == 1:
        return np.eye(3), ref_c - mov_c, 0.0
    rotation = proper_rotation_about_origin(ref_arr - ref_c, mov_arr - mov_c)
    translation = ref_c - mov_c @ rotation
    aligned = mov_arr @ rotation + translation
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref_arr) ** 2, axis=1))))
    return rotation, translation, rmsd


def kabsch_rmsd(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    """RMSD after optimally rotating/translating ``pos_b`` onto ``pos_a``."""
    if len(pos_a) != len(pos_b):
        return float("inf")
    if len(pos_a) == 0:
        return 0.0
    _rotation, _translation, rmsd = kabsch_transform(pos_a, pos_b)
    return rmsd

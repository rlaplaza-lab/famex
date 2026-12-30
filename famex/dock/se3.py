"""Exact SE(3) rigid-body kinematics, SO(3) left-Jacobian pullback, and quasi-uniform sampling.

Parameterizes ``M`` rigid molecular fragments with fragment 0 fixed (eliminating
global 6 DOF) and each mobile fragment ``f = 1..M-1`` represented by scaled
translation/rotation coordinates ``(t_f, R_g,f * omega_f) in R^6``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from famex.utils.kabsch import rodrigues_rotation_matrix
from famex.utils.validation import require_int_at_least, validate_unique_index_list

_SMALL_ANGLE_TOL = 1e-4
_RECENTER_ANGLE_RAD = 0.5 * math.pi
_MIN_GYRATION_RADIUS_ANG = 1.0
_SUPER_FIB_PHI = math.sqrt(2.0)
_SUPER_FIB_PSI = 1.533751168755204288118041


def _skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Return 3x3 proper column-vector rotation matrix ``exp([omega]_x)``."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < _SMALL_ANGLE_TOL:
        t2 = theta * theta
        k = _skew(w)
        c1 = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        c2 = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
        return np.asarray(np.eye(3, dtype=np.float64) + c1 * k + c2 * (k @ k), dtype=np.float64)
    return rodrigues_rotation_matrix(w, theta)


def so3_left_jacobian(omega: np.ndarray) -> np.ndarray:
    """Return the exact 3x3 left Jacobian ``J_l(omega)`` of SO(3).

    Satisfies ``exp([omega + d_omega]_x) = exp([J_l(omega) d_omega]_x) exp([omega]_x) + O(|d|^2)``.
    """
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    k = _skew(w)
    k2 = k @ k
    if theta < _SMALL_ANGLE_TOL:
        t2 = theta * theta
        c1 = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
        c2 = (1.0 / 6.0) - t2 / 120.0 + (t2 * t2) / 5040.0
    else:
        t2 = theta * theta
        c1 = (1.0 - math.cos(theta)) / t2
        c2 = (theta - math.sin(theta)) / (t2 * theta)
    return np.asarray(np.eye(3, dtype=np.float64) + c1 * k + c2 * k2, dtype=np.float64)


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``(x, y, z, w)`` to a 3x3 proper rotation matrix."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def super_fibonacci_rotations(n_points: int) -> np.ndarray:
    """Return ``(n_points, 3, 3)`` deterministic low-discrepancy SO(3) rotation matrices.

    Follows Alexa (CVPR 2022) Super-Fibonacci spirals on SO(3).
    """
    if n_points <= 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    if n_points == 1:
        return np.eye(3, dtype=np.float64)[None, :, :]
    mats = np.empty((n_points, 3, 3), dtype=np.float64)
    for i in range(n_points):
        s = i + 0.5
        t = s / n_points
        d = 2.0 * math.pi * s
        r = math.sqrt(t)
        big_r = math.sqrt(max(0.0, 1.0 - t))
        alpha = d / _SUPER_FIB_PHI
        beta = d / _SUPER_FIB_PSI
        q = np.array(
            [
                r * math.sin(alpha),
                r * math.cos(alpha),
                big_r * math.sin(beta),
                big_r * math.cos(beta),
            ],
            dtype=np.float64,
        )
        mats[i] = quaternion_to_rotation_matrix(q)
    return mats


def validate_fragments(
    fragments: Sequence[Sequence[int] | np.ndarray],
    n_atoms: int,
    *,
    min_fragments: int = 0,
) -> tuple[np.ndarray, ...]:
    """Validate fragment atom-index groups are non-empty, in-range, disjoint, and partition atoms."""
    n_atoms_int = require_int_at_least("n_atoms", n_atoms, 0)
    if len(fragments) < min_fragments:
        raise ValueError(
            f"Rigid docking requires at least {min_fragments} fragments, got {len(fragments)}"
        )
    validated: list[np.ndarray] = []
    seen_atoms: set[int] = set()
    for f_idx, raw_frag in enumerate(fragments):
        frag_list = validate_unique_index_list(raw_frag, n_atoms_int, name=f"Fragment {f_idx}")
        if seen_atoms.intersection(frag_list):
            raise ValueError("Fragments must be disjoint without duplicate atom indices")
        seen_atoms.update(frag_list)
        validated.append(np.asarray(frag_list, dtype=np.intp))
    if (validated or min_fragments > 0) and len(seen_atoms) != n_atoms_int:
        unassigned = sorted(set(range(n_atoms_int)) - seen_atoms)
        raise ValueError(
            f"Fragments must partition all {n_atoms_int} atoms; unassigned atom indices: {unassigned}"
        )
    return tuple(validated)


class RigidBodySystem:
    """Differentiable SE(3)^{M-1} map for ``M`` intact covalent fragments.

    Fragment ``0`` is held fixed; each mobile fragment ``f = 1..M-1`` occupies
    6 entries in the flat coordinate vector ``q``:
    ``[t_x, t_y, t_z, Rg * omega_x, Rg * omega_y, Rg * omega_z]``.
    """

    def __init__(
        self,
        positions: np.ndarray,
        fragments: Sequence[Sequence[int] | np.ndarray],
    ) -> None:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")

        self.n_atoms = int(pos.shape[0])
        self.fragments: tuple[np.ndarray, ...] = validate_fragments(
            fragments, self.n_atoms, min_fragments=2
        )
        self.n_fragments = len(self.fragments)
        self.n_mobile = self.n_fragments - 1
        self.dof = 6 * self.n_mobile

        self._base_positions = pos.copy()
        self._centroids: list[np.ndarray] = []
        self._rel_ref: list[np.ndarray] = []
        self._gyration: np.ndarray = np.ones(self.n_mobile, dtype=np.float64)

        for idx, frag_idx in enumerate(self.fragments):
            frag_pos = pos[frag_idx]
            centroid = frag_pos.mean(axis=0)
            rel = frag_pos - centroid
            self._centroids.append(centroid.copy())
            self._rel_ref.append(rel.copy())
            if idx >= 1:
                rg = float(np.sqrt(np.mean(np.sum(rel * rel, axis=1)))) if len(rel) else 0.0
                self._gyration[idx - 1] = max(rg, _MIN_GYRATION_RADIUS_ANG)

    def zero_coords(self) -> np.ndarray:
        """Return the identity rigid coordinate vector ``q = 0``."""
        return np.zeros(self.dof, dtype=np.float64)

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Map scaled SE(3) coordinates ``q`` (len ``6*(M-1)``) to ``(N, 3)`` Cartesian coords."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(self.n_mobile, 6)
        out = self._base_positions.copy()
        for mob_i in range(self.n_mobile):
            frag_idx = self.fragments[mob_i + 1]
            trans = q_arr[mob_i, :3]
            omega = q_arr[mob_i, 3:6] / self._gyration[mob_i]
            rot = so3_exp(omega)
            # Row-vector convention: R @ r_col == r_row @ R.T
            out[frag_idx] = self._rel_ref[mob_i + 1] @ rot.T + (self._centroids[mob_i + 1] + trans)
        return out

    def pullback_grad(self, q: np.ndarray, cart_grad: np.ndarray) -> np.ndarray:
        """Pull back Cartesian gradient ``(N, 3)`` into exact scaled ``6*(M-1)`` rigid gradient."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(self.n_mobile, 6)
        g_cart = np.asarray(cart_grad, dtype=np.float64).reshape(self.n_atoms, 3)
        grad_q = np.zeros((self.n_mobile, 6), dtype=np.float64)

        for mob_i in range(self.n_mobile):
            frag_idx = self.fragments[mob_i + 1]
            g_frag = g_cart[frag_idx]
            rg = float(self._gyration[mob_i])
            omega = q_arr[mob_i, 3:6] / rg
            rot = so3_exp(omega)
            rel_rot = self._rel_ref[mob_i + 1] @ rot.T

            # Net translational gradient: sum_i g_i
            grad_q[mob_i, :3] = np.sum(g_frag, axis=0)
            # Spatial rotational gradient (-net torque): sum_i (r_i x g_i)
            g_spatial = np.sum(np.cross(rel_rot, g_frag), axis=0)
            # Pullback to scaled omega_tilde = Rg * omega: (1/Rg) * J_l(omega)^T @ g_spatial
            j_l = so3_left_jacobian(omega)
            grad_q[mob_i, 3:6] = (j_l.T @ g_spatial) / rg

        return grad_q.reshape(-1)

    def snapshot(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Capture current reference frames for rollback after a failed optimization step."""
        return ([c.copy() for c in self._centroids], [r.copy() for r in self._rel_ref])

    def restore(self, state: tuple[list[np.ndarray], list[np.ndarray]]) -> None:
        """Restore reference frames captured by :meth:`snapshot`."""
        self._centroids = [c.copy() for c in state[0]]
        self._rel_ref = [r.copy() for r in state[1]]

    def needs_recenter(
        self,
        q: np.ndarray,
        *,
        threshold: float = _RECENTER_ANGLE_RAD,
    ) -> bool:
        """Return True if any mobile fragment rotation angle exceeds ``threshold``."""
        q_view = np.asarray(q, dtype=np.float64).reshape(self.n_mobile, 6)
        angles = np.linalg.norm(q_view[:, 3:6] / self._gyration[:, None], axis=1)
        return bool(np.any(angles > threshold))

    def recenter_if_needed(
        self,
        q: np.ndarray,
        velocity: np.ndarray | None = None,
        *,
        threshold: float = _RECENTER_ANGLE_RAD,
    ) -> bool:
        """Absorb large rotations into reference frames in-place to avoid SO(3) singularities.

        Leaves ``forward(q)`` unchanged to machine precision and transports an
        optional FIRE velocity vector smoothly into the re-centered tangent chart.
        """
        q_view = q.reshape(self.n_mobile, 6)
        v_view = velocity.reshape(self.n_mobile, 6) if velocity is not None else None
        recentered = False
        for mob_i in range(self.n_mobile):
            rg = float(self._gyration[mob_i])
            omega = q_view[mob_i, 3:6] / rg
            angle = float(np.linalg.norm(omega))
            if angle <= threshold:
                continue
            rot = so3_exp(omega)
            if v_view is not None:
                j_l = so3_left_jacobian(omega)
                v_view[mob_i, 3:6] = j_l @ v_view[mob_i, 3:6]
            self._rel_ref[mob_i + 1] = self._rel_ref[mob_i + 1] @ rot.T
            self._centroids[mob_i + 1] = self._centroids[mob_i + 1] + q_view[mob_i, :3]
            q_view[mob_i, :3] = 0.0
            q_view[mob_i, 3:6] = 0.0
            recentered = True
        return recentered


__all__ = [
    "RigidBodySystem",
    "quaternion_to_rotation_matrix",
    "so3_exp",
    "so3_left_jacobian",
    "super_fibonacci_rotations",
    "validate_fragments",
]

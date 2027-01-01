"""Short vectorized UFF-like relaxation: bonds, angles, planar pi torsions, impropers, and LJ wall.

This is a coordinate cleanup, not a replacement for a UMA or PET minimization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from famex.embed.bounds import expand_ez_lookup, is_planar_pi_bond, torsion_quartets
from famex.embed.parse import ChiralCenter, MolGraph
from famex.embed.typing import (
    CN_ANGLE_TARGETS,
    DOUBLE_ORDER_THRESHOLD,
    PYRAMIDAL_ELEMENTS,
    AtomParams,
    angle_force_constant,
    bond_force_constant,
    resolve_ideal_bonds,
)
from famex.utils.kabsch import AXIS_NORM_TOL
from famex.utils.logging import get_famex_logger
from famex.utils.validation import bond_key

logger = get_famex_logger(__name__)

_LJ_DIST_FLOOR = 1e-6
_LJ_WALL_FRAC = 0.7
_LJ_WALL_K = 200.0
_LJ_14_SCALE = 0.5
_TORSION_NORM_SQ_FLOOR = 1e-14
_PLANAR_V2_DOUBLE = 40.0
_PLANAR_V2_AROMATIC = 24.0
_EZ_V1_BARRIER = 20.0
_IMPROPER_K_OOP = 25.0
_IMPROPER_THETA_RANGE = (115.0, 125.0)
_CHIRAL_K = 60.0
_CHIRAL_VMIN_EXPLICIT = 0.15
_CHIRAL_VMIN_IMPLICIT_H = 0.08
_LBFGS_MAXITER = 300
_LBFGS_MAXFUN = 600
_LBFGS_FTOL = 1e-8
_LBFGS_GTOL = 1e-4
_ENERGY_IMPROVE_TOL = 1e-6


_EZ_SIGN: dict[str, float] = {"cis": -1.0, "trans": 1.0}


def unpack_cols(rows: Sequence[Sequence[Any]], dtypes: Sequence[Any]) -> tuple[np.ndarray, ...]:
    if not rows:
        return tuple(np.empty(0, dtype=dt) for dt in dtypes)
    arr = np.asarray(rows, dtype=float).T
    return tuple(np.asarray(col, dtype=dt) for col, dt in zip(arr, dtypes, strict=True))


def accumulate_pair_flat_bottom(
    pos: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    r_lo: np.ndarray | None,
    r_hi: np.ndarray | None,
    k: float | np.ndarray,
    grad: np.ndarray,
) -> float:
    """Accumulate pairwise harmonic/flat-bottom/one-sided wall energy and gradient in-place.

    Pass ``r_lo == r_hi`` for a harmonic spring, ``r_lo < r_hi`` for a flat-bottom
    well, ``r_hi=None`` for a lower repulsive wall, or ``r_lo=None`` for an upper wall.
    ``k`` may be a positive scalar or a per-pair force-constant array.
    """
    if idx_i.size == 0 or (not isinstance(k, np.ndarray) and k <= 0.0):
        return 0.0
    vec = pos[idx_j] - pos[idx_i]
    dist = np.sqrt(np.einsum("ij,ij->i", vec, vec))
    diff = np.zeros_like(dist)
    if r_lo is not None:
        diff += np.minimum(0.0, dist - r_lo)
    if r_hi is not None:
        diff += np.maximum(0.0, dist - r_hi)
    active = diff != 0.0
    if not np.any(active):
        return 0.0

    vec_a, dist_a, diff_a = vec[active], dist[active], diff[active]
    tiny = dist_a < AXIS_NORM_TOL
    dist_use = np.where(tiny, AXIS_NORM_TOL, dist_a)
    hat = np.zeros_like(vec_a)
    hat[~tiny] = vec_a[~tiny] / dist_use[~tiny, None]
    hat[tiny, 0] = 1.0
    k_a: float | np.ndarray = k[active] if isinstance(k, np.ndarray) else k
    pair_grad = (k_a * diff_a)[:, None] * hat
    np.add.at(grad, idx_j[active], pair_grad)
    np.add.at(grad, idx_i[active], -pair_grad)
    return 0.5 * float(np.sum(k_a * diff_a * diff_a))


def signed_tetrahedral_volume(
    coords: np.ndarray,
    idx_a: int | np.ndarray,
    idx_b: int | np.ndarray,
    idx_c: int | np.ndarray,
    idx_d: int | np.ndarray,
) -> float | np.ndarray:
    """Return ``0.25 * (r_a - r_d) · ((r_b - r_d) × (r_c - r_d))`` for scalar or array indices."""
    v1 = coords[idx_a] - coords[idx_d]
    v2 = coords[idx_b] - coords[idx_d]
    v3 = coords[idx_c] - coords[idx_d]
    cross = np.cross(v2, v3)
    if v1.ndim == 1:
        return 0.25 * float(np.dot(v1, cross))
    return np.asarray(0.25 * np.einsum("ij,ij->i", v1, cross), dtype=float)


def build_chiral_arrays(
    chiral: Sequence[ChiralCenter],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ``ChiralCenter`` specs into vectorized neighbor-index and ``v_min`` arrays."""
    a, b, c, d = (np.asarray([s.neighbors[k] for s in chiral], dtype=np.intp) for k in range(4))
    vmin = np.asarray(
        [
            _CHIRAL_VMIN_IMPLICIT_H if s.center in s.neighbors else _CHIRAL_VMIN_EXPLICIT
            for s in chiral
        ],
        dtype=float,
    )
    return a, b, c, d, vmin


def topo_distance_matrix(
    n: int, bonds: Sequence[tuple[int, int] | tuple[int, int, float]]
) -> np.ndarray:
    if n == 0 or not bonds:
        mat = np.full((n, n), -1, dtype=int)
        np.fill_diagonal(mat, 0)
        return mat
    rows = [int(b[0]) for b in bonds] + [int(b[1]) for b in bonds]
    cols = [int(b[1]) for b in bonds] + [int(b[0]) for b in bonds]
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    dists = shortest_path(adj, directed=False, unweighted=True)
    return np.asarray(np.where(np.isfinite(dists), dists, -1), dtype=int)


def _nonbonded_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_x: np.ndarray,
    pair_d: np.ndarray,
    pair_w: np.ndarray,
    *,
    repulsive_only: np.ndarray | None = None,
) -> float:
    """Lennard-Jones energy and forces, with a smooth wall inside ``0.7 * x``."""
    if pair_i.size == 0:
        return 0.0
    vec = coords[pair_j] - coords[pair_i]
    dist = np.sqrt(np.einsum("ij,ij->i", vec, vec))
    tiny = dist < _LJ_DIST_FLOOR
    dist_use = np.maximum(dist, _LJ_DIST_FLOOR)
    r_floor = _LJ_WALL_FRAC * pair_x
    rv = np.maximum(dist_use, r_floor)
    sr6 = (pair_x / rv) ** 6
    sr12 = sr6 * sr6
    energy_at = pair_d * (sr12 - 2.0 * sr6)
    deriv_at = 12.0 * pair_d * (sr6 - sr12) / rv
    inside = dist_use < r_floor
    delta = dist_use - r_floor
    energy = np.where(
        inside, energy_at + deriv_at * delta + 0.5 * _LJ_WALL_K * delta * delta, energy_at
    )
    deriv = np.where(inside, deriv_at + _LJ_WALL_K * delta, deriv_at)
    if repulsive_only is not None and np.any(repulsive_only):
        outside_wca = repulsive_only & (dist_use >= pair_x)
        inside_wca = repulsive_only & ~outside_wca
        energy = np.where(outside_wca, 0.0, np.where(inside_wca, energy + pair_d, energy))
        deriv = np.where(outside_wca, 0.0, deriv)
    energy *= pair_w
    deriv *= pair_w
    hat = np.zeros_like(vec)
    safe = ~tiny
    hat[safe] = vec[safe] / dist_use[safe, None]
    hat[tiny, 0] = 1.0
    force = deriv[:, None] * hat
    np.add.at(grad, pair_j, force)
    np.add.at(grad, pair_i, -force)
    return float(np.sum(energy))


def torsion_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    tor_i: np.ndarray,
    tor_j: np.ndarray,
    tor_k: np.ndarray,
    tor_l: np.ndarray,
    tor_v2: np.ndarray,
    tor_v1: np.ndarray,
    tor_v1_sign: np.ndarray,
    *,
    v1_scale: float = 1.0,
) -> float:
    """Vectorized 2-fold planar pi barrier + 1-fold E/Z restraint with Blondel-Karplus gradients."""
    if tor_i.size == 0:
        return 0.0
    b0 = coords[tor_j] - coords[tor_i]
    b1 = coords[tor_k] - coords[tor_j]
    b2 = coords[tor_l] - coords[tor_k]
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    n1_sq = np.einsum("ij,ij->i", n1, n1)
    n2_sq = np.einsum("ij,ij->i", n2, n2)
    b1_sq = np.einsum("ij,ij->i", b1, b1)
    valid = (
        (n1_sq > _TORSION_NORM_SQ_FLOOR)
        & (n2_sq > _TORSION_NORM_SQ_FLOOR)
        & (b1_sq > _TORSION_NORM_SQ_FLOOR)
    )
    if not np.any(valid):
        return 0.0

    idx_i, idx_j, idx_k, idx_l = tor_i[valid], tor_j[valid], tor_k[valid], tor_l[valid]
    b0_v, b1_v, b2_v = b0[valid], b1[valid], b2[valid]
    n1_v, n2_v = n1[valid], n2[valid]
    n1_sq_v, n2_sq_v, b1_sq_v = n1_sq[valid], n2_sq[valid], b1_sq[valid]
    b1_norm_v = np.sqrt(b1_sq_v)
    v2_v = tor_v2[valid]
    v1_v = tor_v1[valid] if v1_scale == 1.0 else v1_scale * tor_v1[valid]
    s1_v = tor_v1_sign[valid]

    n1_hat = n1_v / np.sqrt(n1_sq_v)[:, None]
    n2_hat = n2_v / np.sqrt(n2_sq_v)[:, None]
    m1 = np.cross(n1_hat, b1_v / b1_norm_v[:, None])
    cos_phi = np.clip(np.einsum("ij,ij->i", n1_hat, n2_hat), -1.0, 1.0)
    sin_phi = np.clip(np.einsum("ij,ij->i", m1, n2_hat), -1.0, 1.0)
    cos_2phi = cos_phi * cos_phi - sin_phi * sin_phi
    sin_2phi = 2.0 * sin_phi * cos_phi

    energy_terms = 0.5 * v2_v * (1.0 - cos_2phi) + 0.5 * v1_v * (1.0 + s1_v * cos_phi)
    d_e_d_phi = v2_v * sin_2phi - 0.5 * v1_v * s1_v * sin_phi

    dphi_dri = (b1_norm_v / n1_sq_v)[:, None] * n1_v
    dphi_drl = -(b1_norm_v / n2_sq_v)[:, None] * n2_v
    c01 = np.einsum("ij,ij->i", b0_v, b1_v) / b1_sq_v
    c21 = np.einsum("ij,ij->i", b2_v, b1_v) / b1_sq_v
    dphi_drj = (-1.0 - c01)[:, None] * dphi_dri + c21[:, None] * dphi_drl
    dphi_drk = -(dphi_dri + dphi_drj + dphi_drl)

    scale = d_e_d_phi[:, None]
    np.add.at(grad, idx_i, scale * dphi_dri)
    np.add.at(grad, idx_j, scale * dphi_drj)
    np.add.at(grad, idx_k, scale * dphi_drk)
    np.add.at(grad, idx_l, scale * dphi_drl)
    return float(np.sum(energy_terms))


def _improper_planar_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    imp_c: np.ndarray,
    imp_a: np.ndarray,
    imp_b: np.ndarray,
    imp_d: np.ndarray,
) -> float:
    """Singularity-free polynomial out-of-plane restraint ``0.5 * k_oop * ((u . (v x w)))^2``."""
    if imp_c.size == 0:
        return 0.0
    u = coords[imp_a] - coords[imp_c]
    v = coords[imp_b] - coords[imp_c]
    w = coords[imp_d] - coords[imp_c]
    vw, wu, uv = np.cross(v, w), np.cross(w, u), np.cross(u, v)
    vol = np.einsum("ij,ij->i", u, vw)
    scale = (_IMPROPER_K_OOP * vol)[:, None]
    ga, gb, gd = scale * vw, scale * wu, scale * uv
    np.add.at(grad, imp_a, ga)
    np.add.at(grad, imp_b, gb)
    np.add.at(grad, imp_d, gd)
    np.add.at(grad, imp_c, -(ga + gb + gd))
    return 0.5 * _IMPROPER_K_OOP * float(np.sum(vol * vol))


def chiral_volume_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    chi_a: np.ndarray,
    chi_b: np.ndarray,
    chi_c: np.ndarray,
    chi_d: np.ndarray,
    chi_vmin: np.ndarray,
    k_chiral: float = _CHIRAL_K,
) -> float:
    """One-sided signed tetrahedral volume penalty ``0.5 * k * max(0, v_min - vol)^2``."""
    if chi_a.size == 0:
        return 0.0
    vol = np.asarray(signed_tetrahedral_volume(coords, chi_a, chi_b, chi_c, chi_d), dtype=float)
    diff = vol - chi_vmin
    violated = diff < 0.0
    if not np.any(violated):
        return 0.0

    idx_a, idx_b, idx_c, idx_d = chi_a[violated], chi_b[violated], chi_c[violated], chi_d[violated]
    v1_v = coords[idx_a] - coords[idx_d]
    v2_v = coords[idx_b] - coords[idx_d]
    v3_v = coords[idx_c] - coords[idx_d]
    diff_v = diff[violated]
    scale = (0.25 * k_chiral * diff_v)[:, None]
    ga = scale * np.cross(v2_v, v3_v)
    gb = scale * np.cross(v3_v, v1_v)
    gc = scale * np.cross(v1_v, v2_v)
    np.add.at(grad, idx_a, ga)
    np.add.at(grad, idx_b, gb)
    np.add.at(grad, idx_c, gc)
    np.add.at(grad, idx_d, -(ga + gb + gc))
    return 0.5 * k_chiral * float(np.sum(diff_v * diff_v))


def _build_torsion_rows(
    graph: MolGraph,
    params: Sequence[AtomParams],
) -> list[tuple[int, int, int, int, float, float, float]]:
    neigh = graph.neighbor_lists
    stereo = expand_ez_lookup(graph.ez, neigh)
    rows: list[tuple[int, int, int, int, float, float, float]] = []
    for j, k, order in graph.bonds:
        quartets = torsion_quartets(neigh, j, k)
        if not quartets:
            continue
        base_v2 = (
            (_PLANAR_V2_DOUBLE if order >= DOUBLE_ORDER_THRESHOLD else _PLANAR_V2_AROMATIC)
            / len(quartets)
            if is_planar_pi_bond(
                order, params[j].theta, params[k].theta, cn_j=params[j].cn, cn_k=params[k].cn
            )
            else 0.0
        )
        for a, b in quartets:
            sign = _EZ_SIGN.get(stereo.get((a, j, k, b), ""), 0.0)
            v1 = _EZ_V1_BARRIER if sign != 0.0 else 0.0
            if base_v2 > 0.0 or v1 > 0.0:
                rows.append((a, j, k, b, base_v2, v1, sign))
    return rows


class UFFModel:
    """Cached vectorized bond, angle, torsion, improper, and nonbonded terms for one graph."""

    def __init__(
        self,
        graph: MolGraph,
        params: Sequence[AtomParams],
        *,
        ideal_bonds: Mapping[tuple[int, int], float] | None = None,
    ) -> None:
        self.n_atoms = graph.n_atoms

        ideal = resolve_ideal_bonds(graph, params, ideal_bonds)
        bond_rows = [
            (i, j, (r0 := ideal[bond_key(i, j)]), bond_force_constant(params[i], params[j], r0))
            for i, j, _o in graph.bonds
        ]
        self.bond_i, self.bond_j, self.bond_r0, self.bond_k = unpack_cols(
            bond_rows, (np.intp, np.intp, float, float)
        )

        ang_rows = [
            (
                i,
                j,
                k,
                math.radians(params[j].theta),
                angle_force_constant(
                    params[i].zstar,
                    params[k].zstar,
                    ideal[bond_key(i, j)],
                    ideal[bond_key(j, k)],
                    params[j].theta,
                ),
                params[j].cn,
            )
            for i, j, k in graph.angle_indices()
        ]
        self.ang_i, self.ang_j, self.ang_k, self.ang_theta0, self.ang_kang, self.ang_cn = (
            unpack_cols(ang_rows, (np.intp, np.intp, np.intp, float, float, int))
        )

        (
            self.tor_i,
            self.tor_j,
            self.tor_k,
            self.tor_l,
            self.tor_v2,
            self.tor_v1,
            self.tor_v1_sign,
        ) = unpack_cols(
            _build_torsion_rows(graph, params),
            (np.intp, np.intp, np.intp, np.intp, float, float, float),
        )

        imp_rows = [
            (center, nbs[0], nbs[1], nbs[2])
            for center, nbs in enumerate(graph.neighbor_lists)
            if len(nbs) == 3
            and params[center].cn == 3
            and _IMPROPER_THETA_RANGE[0] <= params[center].theta <= _IMPROPER_THETA_RANGE[1]
            and graph.elements[center] not in PYRAMIDAL_ELEMENTS
        ]
        self.imp_c, self.imp_a, self.imp_b, self.imp_d = unpack_cols(
            imp_rows, (np.intp, np.intp, np.intp, np.intp)
        )

        self.chi_a, self.chi_b, self.chi_c, self.chi_d, self.chi_vmin = build_chiral_arrays(
            graph.chiral
        )

        n = graph.n_atoms
        topo = topo_distance_matrix(n, graph.bonds)
        i_idx, j_idx = np.triu_indices(n, k=1)
        separation = topo[i_idx, j_idx]
        # 1-4 pairs sit at topological distance 3 (three edges apart) and get 0.5 scaling.
        keep = (separation < 0) | (separation >= 3)
        i_keep, j_keep, sep_keep = i_idx[keep], j_idx[keep], separation[keep]
        xs = np.asarray([p.x for p in params], dtype=float)
        ds = np.asarray([p.d for p in params], dtype=float)
        x_ij = np.sqrt(np.maximum(xs[i_keep] * xs[j_keep], AXIS_NORM_TOL))
        depth = np.sqrt(np.maximum(ds[i_keep] * ds[j_keep], 0.0))
        valid = depth > 0.0
        self.pair_i = np.asarray(i_keep[valid], dtype=np.intp)
        self.pair_j = np.asarray(j_keep[valid], dtype=np.intp)
        self.pair_x = np.asarray(x_ij[valid], dtype=float)
        self.pair_d = np.asarray(depth[valid], dtype=float)
        self.pair_w = np.asarray(np.where(sep_keep[valid] == 3, _LJ_14_SCALE, 1.0), dtype=float)
        self.pair_repulsive_only = np.asarray(sep_keep[valid] < 0, dtype=bool)

    def energy_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        coords = np.asarray(x, dtype=float).reshape(self.n_atoms, 3)
        grad = np.zeros_like(coords)
        energy = accumulate_pair_flat_bottom(
            coords, self.bond_i, self.bond_j, self.bond_r0, self.bond_r0, self.bond_k, grad
        )

        if self.ang_i.size > 0:
            v1 = coords[self.ang_i] - coords[self.ang_j]
            v2 = coords[self.ang_k] - coords[self.ang_j]
            n1 = np.sqrt(np.einsum("ij,ij->i", v1, v1))
            n2 = np.sqrt(np.einsum("ij,ij->i", v2, v2))
            valid = (n1 >= AXIS_NORM_TOL) & (n2 >= AXIS_NORM_TOL)
            if np.any(valid):
                ai, aj, ak = self.ang_i[valid], self.ang_j[valid], self.ang_k[valid]
                n1_v, n2_v = n1[valid], n2[valid]
                u1, u2 = v1[valid] / n1_v[:, None], v2[valid] / n2_v[:, None]
                cos_t = np.clip(np.einsum("ij,ij->i", u1, u2), -1.0, 1.0)
                theta = np.arccos(cos_t)
                cn_v, kang_v = self.ang_cn[valid], self.ang_kang[valid]
                delta = theta - self.ang_theta0[valid]
                ang_energy = 0.5 * kang_v * delta * delta
                d_theta = kang_v * delta

                if np.any(cn_v >= 5):
                    for mask, opts_tuple in (
                        (cn_v >= 6, CN_ANGLE_TARGETS[6]),
                        (cn_v == 5, CN_ANGLE_TARGETS[5]),
                    ):
                        if not np.any(mask):
                            continue
                        opts = np.asarray(opts_tuple, dtype=float)
                        k_m = kang_v[mask]
                        tau = np.maximum(0.05 * k_m * (math.pi / 12.0) ** 2, 1e-3)
                        diffs = theta[mask][:, None] - opts[None, :]
                        e_wells = 0.5 * k_m[:, None] * diffs * diffs
                        e_min = np.min(e_wells, axis=1)
                        exp_terms = np.exp(-(e_wells - e_min[:, None]) / tau[:, None])
                        denom = np.sum(exp_terms, axis=1)
                        ang_energy[mask] = e_min - tau * np.log(denom)
                        d_theta[mask] = k_m * np.sum((exp_terms / denom[:, None]) * diffs, axis=1)

                energy += float(np.sum(ang_energy))
                sin_use = np.maximum(np.sin(theta), AXIS_NORM_TOL)
                g1 = (d_theta / (n1_v * sin_use))[:, None] * (cos_t[:, None] * u1 - u2)
                g2 = (d_theta / (n2_v * sin_use))[:, None] * (cos_t[:, None] * u2 - u1)
                np.add.at(grad, ai, g1)
                np.add.at(grad, ak, g2)
                np.add.at(grad, aj, -(g1 + g2))

        energy += torsion_energy(
            coords,
            grad,
            self.tor_i,
            self.tor_j,
            self.tor_k,
            self.tor_l,
            self.tor_v2,
            self.tor_v1,
            self.tor_v1_sign,
        )
        energy += _improper_planar_energy(
            coords, grad, self.imp_c, self.imp_a, self.imp_b, self.imp_d
        )
        energy += chiral_volume_energy(
            coords, grad, self.chi_a, self.chi_b, self.chi_c, self.chi_d, self.chi_vmin
        )
        energy += _nonbonded_energy(
            coords,
            grad,
            self.pair_i,
            self.pair_j,
            self.pair_x,
            self.pair_d,
            self.pair_w,
            repulsive_only=self.pair_repulsive_only,
        )
        return float(energy), np.ascontiguousarray(grad.reshape(-1))


def relax_coordinates(
    coords: np.ndarray,
    graph: MolGraph,
    params: Sequence[AtomParams],
    *,
    model: UFFModel | None = None,
) -> np.ndarray:
    """Minimize the UFF-like energy. Returns the input if the step is not finite or higher."""
    if graph.n_atoms <= 1:
        return np.array(coords, dtype=float, copy=True)
    active_model = model if model is not None else UFFModel(graph, params)
    x0 = np.asarray(coords, dtype=float).reshape(-1)
    e0_holder: list[float] = []

    def _obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        energy, grad = active_model.energy_grad(x_flat)
        if not e0_holder:
            e0_holder.append(energy)
        return energy, grad

    result = minimize(
        _obj,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": _LBFGS_MAXITER,
            "maxfun": _LBFGS_MAXFUN,
            "ftol": _LBFGS_FTOL,
            "gtol": _LBFGS_GTOL,
        },
    )
    e0 = e0_holder[0] if e0_holder else float("inf")
    candidate = np.asarray(result.x, dtype=float).reshape(graph.n_atoms, 3)
    if (
        not np.isfinite(candidate).all()
        or not math.isfinite(float(result.fun))
        or float(result.fun) > e0 + _ENERGY_IMPROVE_TOL
    ):
        logger.debug(
            "UFF cleanup rejected step (success=%s, e0=%.6g, e_final=%.6g)",
            result.success,
            e0,
            float(result.fun) if math.isfinite(float(result.fun)) else float("nan"),
        )
        return np.array(coords, dtype=float, copy=True)
    if not result.success:
        logger.debug(
            "UFF cleanup did not fully converge (%s): e0=%.6g -> e_final=%.6g",
            result.message,
            e0,
            float(result.fun),
        )
    return candidate

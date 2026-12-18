"""Short vectorized UFF-like relaxation: bonds, angles, planar pi torsions, impropers, and LJ wall.

This is a coordinate cleanup, not a replacement for a UMA or PET minimization.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize

from famex.embed.bounds import expand_ez_lookup
from famex.embed.parse import MolGraph
from famex.embed.typing import (
    AtomParams,
    angle_force_constant,
    bond_force_constant,
    bond_length,
)


def _topo_distance(neigh: Sequence[Sequence[int]], start: int, *, max_depth: int = 4) -> list[int]:
    dist = [-1] * len(neigh)
    dist[start] = 0
    queue = [start]
    cursor = 0
    while cursor < len(queue):
        node = queue[cursor]
        cursor += 1
        d = dist[node]
        if d >= max_depth:
            continue
        next_d = d + 1
        for nb in neigh[node]:
            if dist[nb] < 0:
                dist[nb] = next_d
                queue.append(nb)
    return dist


def _nonbonded_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_x: np.ndarray,
    pair_d: np.ndarray,
    pair_w: np.ndarray,
) -> float:
    """Lennard-Jones energy and forces, with a smooth wall inside ``0.7 * x``."""
    if pair_i.size == 0:
        return 0.0
    vec = coords[pair_j] - coords[pair_i]
    dist = np.sqrt(np.einsum("ij,ij->i", vec, vec))
    tiny = dist < 1e-6
    dist_use = np.maximum(dist, 1e-6)
    r_floor = 0.7 * pair_x
    rv = np.maximum(dist_use, r_floor)
    sr6 = (pair_x / rv) ** 6
    sr12 = sr6 * sr6
    energy_at = pair_d * (sr12 - 2.0 * sr6)
    deriv_at = 12.0 * pair_d * (sr6 - sr12) / rv
    inside = dist_use < r_floor
    delta = dist_use - r_floor
    k_wall = 200.0
    energy = np.where(
        inside,
        energy_at + deriv_at * delta + 0.5 * k_wall * delta * delta,
        energy_at,
    )
    deriv = np.where(inside, deriv_at + k_wall * delta, deriv_at)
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


def _torsion_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    tor_i: np.ndarray,
    tor_j: np.ndarray,
    tor_k: np.ndarray,
    tor_l: np.ndarray,
    tor_v2: np.ndarray,
    tor_v1: np.ndarray,
    tor_v1_sign: np.ndarray,
) -> float:
    """Vectorized 2-fold planar pi barrier + 1-fold E/Z restraint with Blondel-Karplus gradients.

    ``E(phi) = 0.5 * V2 * (1 - cos(2*phi)) + 0.5 * V1 * (1 + sign * cos(phi))``
    where ``sign = -1`` selects ``cis`` (``phi = 0``) and ``sign = +1`` selects ``trans`` (``phi = pi``).
    """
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
    valid = (n1_sq > 1e-14) & (n2_sq > 1e-14) & (b1_sq > 1e-14)
    if not np.any(valid):
        return 0.0

    idx_i = tor_i[valid]
    idx_j = tor_j[valid]
    idx_k = tor_k[valid]
    idx_l = tor_l[valid]
    b0_v = b0[valid]
    b1_v = b1[valid]
    b2_v = b2[valid]
    n1_v = n1[valid]
    n2_v = n2[valid]
    n1_sq_v = n1_sq[valid]
    n2_sq_v = n2_sq[valid]
    b1_sq_v = b1_sq[valid]
    b1_norm_v = np.sqrt(b1_sq_v)
    v2_v = tor_v2[valid]
    v1_v = tor_v1[valid]
    s1_v = tor_v1_sign[valid]

    n1_hat = n1_v / np.sqrt(n1_sq_v)[:, None]
    n2_hat = n2_v / np.sqrt(n2_sq_v)[:, None]
    b1_hat = b1_v / b1_norm_v[:, None]
    m1 = np.cross(n1_hat, b1_hat)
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
    k_oop: float = 25.0,
) -> float:
    """Singularity-free polynomial out-of-plane restraint ``0.5 * k_oop * ((u . (v x w)))^2``."""
    if imp_c.size == 0:
        return 0.0
    u = coords[imp_a] - coords[imp_c]
    v = coords[imp_b] - coords[imp_c]
    w = coords[imp_d] - coords[imp_c]
    vw = np.cross(v, w)
    wu = np.cross(w, u)
    uv = np.cross(u, v)
    vol = np.einsum("ij,ij->i", u, vw)
    energy = 0.5 * k_oop * float(np.sum(vol * vol))
    scale = (k_oop * vol)[:, None]
    ga = scale * vw
    gb = scale * wu
    gd = scale * uv
    gc = -(ga + gb + gd)
    np.add.at(grad, imp_a, ga)
    np.add.at(grad, imp_b, gb)
    np.add.at(grad, imp_d, gd)
    np.add.at(grad, imp_c, gc)
    return energy


def _chiral_volume_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    chi_a: np.ndarray,
    chi_b: np.ndarray,
    chi_c: np.ndarray,
    chi_d: np.ndarray,
    chi_vmin: np.ndarray,
    k_chiral: float = 60.0,
) -> float:
    """One-sided signed tetrahedral volume penalty ``0.5 * k * max(0, v_min - vol)^2``."""
    if chi_a.size == 0:
        return 0.0
    v1 = coords[chi_a] - coords[chi_d]
    v2 = coords[chi_b] - coords[chi_d]
    v3 = coords[chi_c] - coords[chi_d]
    v2_x_v3 = np.cross(v2, v3)
    vol = 0.25 * np.einsum("ij,ij->i", v1, v2_x_v3)
    diff = vol - chi_vmin
    violated = diff < 0.0
    if not np.any(violated):
        return 0.0

    idx_a = chi_a[violated]
    idx_b = chi_b[violated]
    idx_c = chi_c[violated]
    idx_d = chi_d[violated]
    v1_v = v1[violated]
    v2_v = v2[violated]
    v3_v = v3[violated]
    diff_v = diff[violated]

    energy = 0.5 * k_chiral * float(np.sum(diff_v * diff_v))
    scale = (0.25 * k_chiral * diff_v)[:, None]
    ga = scale * v2_x_v3[violated]
    gb = scale * np.cross(v3_v, v1_v)
    gc = scale * np.cross(v1_v, v2_v)
    gd = -(ga + gb + gc)
    np.add.at(grad, idx_a, ga)
    np.add.at(grad, idx_b, gb)
    np.add.at(grad, idx_c, gc)
    np.add.at(grad, idx_d, gd)
    return energy


class _UFFModel:
    """Cached vectorized bond, angle, torsion, improper, and nonbonded terms for one graph."""

    def __init__(self, graph: MolGraph, params: Sequence[AtomParams]) -> None:
        self.n_atoms = graph.n_atoms

        bond_i: list[int] = []
        bond_j: list[int] = []
        bond_r0: list[float] = []
        bond_k: list[float] = []
        ideal: dict[tuple[int, int], float] = {}
        for i, j, order in graph.bonds:
            length = bond_length(params[i], params[j], order)
            bond_i.append(i)
            bond_j.append(j)
            bond_r0.append(length)
            bond_k.append(bond_force_constant(params[i], params[j], length))
            ideal[(i, j)] = length
            ideal[(j, i)] = length
        self.bond_i = np.asarray(bond_i, dtype=np.intp)
        self.bond_j = np.asarray(bond_j, dtype=np.intp)
        self.bond_r0 = np.asarray(bond_r0, dtype=float)
        self.bond_k = np.asarray(bond_k, dtype=float)

        ang_i: list[int] = []
        ang_j: list[int] = []
        ang_k: list[int] = []
        ang_theta0: list[float] = []
        ang_kang: list[float] = []
        ang_cn: list[int] = []
        for i, j, k in graph.angle_indices():
            r_ij = ideal.get((i, j))
            r_jk = ideal.get((j, k))
            if r_ij is None or r_jk is None:
                continue
            ang_i.append(i)
            ang_j.append(j)
            ang_k.append(k)
            ang_theta0.append(math.radians(params[j].theta))
            ang_kang.append(
                angle_force_constant(
                    params[i].zstar,
                    params[k].zstar,
                    r_ij,
                    r_jk,
                    params[j].theta,
                )
            )
            ang_cn.append(params[j].cn)
        self.ang_i = np.asarray(ang_i, dtype=np.intp)
        self.ang_j = np.asarray(ang_j, dtype=np.intp)
        self.ang_k = np.asarray(ang_k, dtype=np.intp)
        self.ang_theta0 = np.asarray(ang_theta0, dtype=float)
        self.ang_kang = np.asarray(ang_kang, dtype=float)
        self.ang_cn = np.asarray(ang_cn, dtype=int)

        neigh = graph.neighbor_lists
        stereo = expand_ez_lookup(graph.ez, neigh)
        tor_i: list[int] = []
        tor_j: list[int] = []
        tor_k: list[int] = []
        tor_l: list[int] = []
        tor_v2: list[float] = []
        tor_v1: list[float] = []
        tor_v1_sign: list[float] = []

        for j, k, order in graph.bonds:
            is_planar_pi = (
                order >= 1.4
                and 105.0 <= params[j].theta <= 135.0
                and 105.0 <= params[k].theta <= 135.0
            )
            quartets = [(a, b) for a in neigh[j] if a != k for b in neigh[k] if b not in {j, a}]
            if not quartets:
                continue
            base_v2 = (40.0 if order >= 1.75 else 24.0) / len(quartets) if is_planar_pi else 0.0
            for a, b in quartets:
                label = stereo.get((a, j, k, b))
                v1 = 20.0 if label in {"cis", "trans"} else 0.0
                if base_v2 <= 0.0 and v1 <= 0.0:
                    continue
                tor_i.append(a)
                tor_j.append(j)
                tor_k.append(k)
                tor_l.append(b)
                tor_v2.append(base_v2)
                tor_v1.append(v1)
                tor_v1_sign.append(-1.0 if label == "cis" else (1.0 if label == "trans" else 0.0))

        self.tor_i = np.asarray(tor_i, dtype=np.intp)
        self.tor_j = np.asarray(tor_j, dtype=np.intp)
        self.tor_k = np.asarray(tor_k, dtype=np.intp)
        self.tor_l = np.asarray(tor_l, dtype=np.intp)
        self.tor_v2 = np.asarray(tor_v2, dtype=float)
        self.tor_v1 = np.asarray(tor_v1, dtype=float)
        self.tor_v1_sign = np.asarray(tor_v1_sign, dtype=float)

        imp_c: list[int] = []
        imp_a: list[int] = []
        imp_b: list[int] = []
        imp_d: list[int] = []
        pyramidal_elements = {"P", "As", "Sb", "Bi", "S", "Se", "Te"}
        for center, nbs in enumerate(neigh):
            if (
                len(nbs) == 3
                and params[center].cn == 3
                and 115.0 <= params[center].theta <= 125.0
                and graph.elements[center] not in pyramidal_elements
            ):
                imp_c.append(center)
                imp_a.append(nbs[0])
                imp_b.append(nbs[1])
                imp_d.append(nbs[2])
        self.imp_c = np.asarray(imp_c, dtype=np.intp)
        self.imp_a = np.asarray(imp_a, dtype=np.intp)
        self.imp_b = np.asarray(imp_b, dtype=np.intp)
        self.imp_d = np.asarray(imp_d, dtype=np.intp)

        chi_a: list[int] = []
        chi_b: list[int] = []
        chi_c: list[int] = []
        chi_d: list[int] = []
        chi_vmin: list[float] = []
        for spec in graph.chiral:
            chi_a.append(spec.neighbors[0])
            chi_b.append(spec.neighbors[1])
            chi_c.append(spec.neighbors[2])
            chi_d.append(spec.neighbors[3])
            chi_vmin.append(0.08 if spec.center in spec.neighbors else 0.15)
        self.chi_a = np.asarray(chi_a, dtype=np.intp)
        self.chi_b = np.asarray(chi_b, dtype=np.intp)
        self.chi_c = np.asarray(chi_c, dtype=np.intp)
        self.chi_d = np.asarray(chi_d, dtype=np.intp)
        self.chi_vmin = np.asarray(chi_vmin, dtype=float)

        n = graph.n_atoms
        topo = np.asarray([_topo_distance(neigh, i) for i in range(n)], dtype=int)
        i_idx, j_idx = np.triu_indices(n, k=1)
        separation = topo[i_idx, j_idx]
        keep = (separation < 0) | (separation >= 4)
        i_keep = i_idx[keep]
        j_keep = j_idx[keep]
        separation_keep = separation[keep]
        xs = np.asarray([p.x for p in params], dtype=float)
        ds = np.asarray([p.d for p in params], dtype=float)
        x_ij = np.sqrt(np.maximum(xs[i_keep] * xs[j_keep], 1e-8))
        depth = np.sqrt(np.maximum(ds[i_keep] * ds[j_keep], 0.0))
        valid = (x_ij > 0.0) & (depth > 0.0)
        pair_i = i_keep[valid]
        pair_j = j_keep[valid]
        pair_x = x_ij[valid]
        pair_d = depth[valid]
        sep_valid = separation_keep[valid]
        pair_w = np.where(sep_valid == 4, 0.5, 1.0)
        self.pair_i = np.asarray(pair_i, dtype=np.intp)
        self.pair_j = np.asarray(pair_j, dtype=np.intp)
        self.pair_x = np.asarray(pair_x, dtype=float)
        self.pair_d = np.asarray(pair_d, dtype=float)
        self.pair_w = np.asarray(pair_w, dtype=float)

    def energy_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        coords = np.asarray(x, dtype=float).reshape(self.n_atoms, 3)
        grad = np.zeros_like(coords)
        energy = 0.0

        if self.bond_i.size > 0:
            vec = coords[self.bond_j] - coords[self.bond_i]
            dist = np.sqrt(np.einsum("ij,ij->i", vec, vec))
            tiny = dist < 1e-8
            dist_use = np.where(tiny, 1e-8, dist)
            hat = np.zeros_like(vec)
            safe = ~tiny
            hat[safe] = vec[safe] / dist_use[safe, None]
            hat[tiny, 0] = 1.0
            diff = dist_use - self.bond_r0
            energy += 0.5 * float(np.sum(self.bond_k * diff * diff))
            b_force = (self.bond_k * diff)[:, None] * hat
            np.add.at(grad, self.bond_j, b_force)
            np.add.at(grad, self.bond_i, -b_force)

        if self.ang_i.size > 0:
            v1 = coords[self.ang_i] - coords[self.ang_j]
            v2 = coords[self.ang_k] - coords[self.ang_j]
            n1 = np.sqrt(np.einsum("ij,ij->i", v1, v1))
            n2 = np.sqrt(np.einsum("ij,ij->i", v2, v2))
            valid = (n1 >= 1e-8) & (n2 >= 1e-8)
            if np.any(valid):
                ai = self.ang_i[valid]
                aj = self.ang_j[valid]
                ak = self.ang_k[valid]
                n1_v = n1[valid]
                n2_v = n2[valid]
                u1 = v1[valid] / n1_v[:, None]
                u2 = v2[valid] / n2_v[:, None]
                cos_t = np.clip(np.einsum("ij,ij->i", u1, u2), -1.0, 1.0)
                theta = np.arccos(cos_t)
                target = self.ang_theta0[valid].copy()
                cn_v = self.ang_cn[valid]
                if np.any(cn_v >= 5):
                    half_pi = 0.5 * math.pi
                    two_third_pi = 2.0 * math.pi / 3.0
                    mask6 = cn_v >= 6
                    if np.any(mask6):
                        t6 = theta[mask6]
                        target[mask6] = np.where(
                            np.abs(t6 - half_pi) <= np.abs(t6 - math.pi), half_pi, math.pi
                        )
                    mask5 = cn_v == 5
                    if np.any(mask5):
                        t5 = theta[mask5]
                        opts5 = np.array([half_pi, two_third_pi, math.pi])
                        best5 = np.argmin(np.abs(t5[:, None] - opts5[None, :]), axis=1)
                        target[mask5] = opts5[best5]

                kang_v = self.ang_kang[valid]
                delta = theta - target
                energy += 0.5 * float(np.sum(kang_v * delta * delta))
                sin_use = np.maximum(np.sin(theta), 1e-8)
                d_theta = kang_v * delta
                g1 = (d_theta / (n1_v * sin_use))[:, None] * (cos_t[:, None] * u1 - u2)
                g2 = (d_theta / (n2_v * sin_use))[:, None] * (cos_t[:, None] * u2 - u1)
                np.add.at(grad, ai, g1)
                np.add.at(grad, ak, g2)
                np.add.at(grad, aj, -(g1 + g2))

        energy += _torsion_energy(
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
            coords,
            grad,
            self.imp_c,
            self.imp_a,
            self.imp_b,
            self.imp_d,
        )
        energy += _chiral_volume_energy(
            coords,
            grad,
            self.chi_a,
            self.chi_b,
            self.chi_c,
            self.chi_d,
            self.chi_vmin,
        )
        energy += _nonbonded_energy(
            coords, grad, self.pair_i, self.pair_j, self.pair_x, self.pair_d, self.pair_w
        )

        flat = np.ascontiguousarray(grad.reshape(-1))
        return float(energy), flat


def relax_coordinates(
    coords: np.ndarray,
    graph: MolGraph,
    params: Sequence[AtomParams],
    *,
    model: _UFFModel | None = None,
) -> np.ndarray:
    """Minimize the UFF-like energy. Returns the input if the step is not finite or higher."""
    if graph.n_atoms <= 1:
        return np.array(coords, dtype=float, copy=True)
    active_model = model if model is not None else _UFFModel(graph, params)
    x0 = np.asarray(coords, dtype=float).reshape(-1)
    e0, _grad0 = active_model.energy_grad(x0)
    result = minimize(
        active_model.energy_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 80, "maxfun": 200, "ftol": 1e-8, "gtol": 1e-4},
    )
    candidate = np.asarray(result.x, dtype=float).reshape(graph.n_atoms, 3)
    if (
        not np.isfinite(candidate).all()
        or not math.isfinite(float(result.fun))
        or float(result.fun) > e0 + 1e-6
    ):
        return x0.reshape(graph.n_atoms, 3)
    return candidate

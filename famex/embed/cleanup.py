"""Short UFF-like relaxation: harmonic bonds and angles plus a Lennard-Jones wall.

This is a coordinate cleanup, not a replacement for a UMA or PET minimization.
Torsions are not parameterized per element; cis/trans restraints are applied
geometrically after this step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from famex.embed.parse import MolGraph
from famex.embed.typing import (
    AtomParams,
    angle_force_constant,
    bond_force_constant,
    bond_length,
    preferred_angle,
)


@dataclass(frozen=True)
class _BondTerm:
    i: int
    j: int
    r0: float
    k: float


@dataclass(frozen=True)
class _AngleTerm:
    i: int
    j: int
    k: int
    theta0: float
    k_ang: float
    cn: int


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


def _length3(vec: np.ndarray) -> float:
    return math.hypot(float(vec[0]), float(vec[1]), float(vec[2]))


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


class _UFFModel:
    """Cached bond, angle, and nonbonded terms for one graph."""

    def __init__(self, graph: MolGraph, params: Sequence[AtomParams]) -> None:
        self.n_atoms = graph.n_atoms
        self.bonds: list[_BondTerm] = []
        for i, j, order in graph.bonds:
            length = bond_length(params[i], params[j], order)
            self.bonds.append(
                _BondTerm(
                    i=i,
                    j=j,
                    r0=length,
                    k=bond_force_constant(params[i], params[j], length),
                )
            )

        self.angles: list[_AngleTerm] = []
        ideal = {(term.i, term.j): term.r0 for term in self.bonds}
        ideal.update({(term.j, term.i): term.r0 for term in self.bonds})
        for i, j, k in graph.angle_indices():
            r_ij = ideal.get((i, j))
            r_jk = ideal.get((j, k))
            if r_ij is None or r_jk is None:
                continue
            self.angles.append(
                _AngleTerm(
                    i=i,
                    j=j,
                    k=k,
                    theta0=math.radians(params[j].theta),
                    k_ang=angle_force_constant(
                        params[i].zstar,
                        params[k].zstar,
                        r_ij,
                        r_jk,
                        params[j].theta,
                    ),
                    cn=params[j].cn,
                )
            )

        neigh = graph.neighbor_lists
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

        for bond in self.bonds:
            vec = coords[bond.j] - coords[bond.i]
            dist = _length3(vec)
            if dist < 1e-8:
                hat = np.array([1.0, 0.0, 0.0])
                dist = 1e-8
            else:
                hat = vec / dist
            diff = dist - bond.r0
            energy += 0.5 * bond.k * diff * diff
            d_e = bond.k * diff
            grad[bond.j] += d_e * hat
            grad[bond.i] -= d_e * hat

        for angle in self.angles:
            v1 = coords[angle.i] - coords[angle.j]
            v2 = coords[angle.k] - coords[angle.j]
            n1 = _length3(v1)
            n2 = _length3(v2)
            if n1 < 1e-8 or n2 < 1e-8:
                continue
            u1 = v1 / n1
            u2 = v2 / n2
            cos_t = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
            theta = math.acos(cos_t)
            target = preferred_angle(theta, angle.theta0, angle.cn)
            delta = theta - target
            energy += 0.5 * angle.k_ang * delta * delta
            sin_t = math.sin(theta)
            sin_use = math.copysign(max(abs(sin_t), 1e-8), sin_t if sin_t != 0.0 else 1.0)
            d_theta = angle.k_ang * delta
            g1 = d_theta * (cos_t * u1 - u2) / (n1 * sin_use)
            g2 = d_theta * (cos_t * u2 - u1) / (n2 * sin_use)
            grad[angle.i] += g1
            grad[angle.k] += g2
            grad[angle.j] -= g1 + g2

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

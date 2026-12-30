"""Distance bounds from bonds, valence angles, generic 1-4 windows, and van der Waals floors."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.sparse.csgraph import floyd_warshall

from famex.embed.parse import EZBond, MolGraph
from famex.embed.typing import AtomParams, resolve_ideal_bonds
from famex.utils.validation import bond_key

_PLANAR_PI_MIN_ORDER = 1.4
_AROMATIC_ORDER_HI = 1.6
_AROMATIC_MIN_THETA_DEG = 85.0
_DOUBLE_MIN_THETA_DEG = 105.0
_PLANAR_PI_MAX_THETA_DEG = 135.0
_HYPERVALENT_ANGLE_WINDOW = (80.0, 180.0)
_LINEAR_THETA_THRESHOLD_DEG = 170.0
_LINEAR_ANGLE_HALF_DEG = 8.0
_LINEAR_ANGLE_MIN_DEG = 150.0
_ANGLE_HALF_DEG = 12.0
_ANGLE_MIN_DEG = 40.0
_BOND_WINDOW_LO = 0.98
_BOND_WINDOW_HI = 1.02
_TORSION_WINDOW_LO = 0.97
_TORSION_WINDOW_HI = 1.03
_TORSION_MIN_SPAN = 1e-3
_VDW_LOWER_SCALE = 0.8
_DISCONNECTED_CAP_MIN = 10.0


def _pair_distance(r_12: float, r_23: float, angle_deg: float) -> float:
    theta = math.radians(angle_deg)
    return math.sqrt(max(r_12 * r_12 + r_23 * r_23 - 2.0 * r_12 * r_23 * math.cos(theta), 1e-8))


def is_planar_pi_bond(order: float, theta_j: float, theta_k: float) -> bool:
    """Return True if a bond between atoms ``j`` and ``k`` is a planar sp2/aromatic pi bond."""
    min_theta = (
        _AROMATIC_MIN_THETA_DEG
        if _PLANAR_PI_MIN_ORDER <= order <= _AROMATIC_ORDER_HI
        else _DOUBLE_MIN_THETA_DEG
    )
    return (
        order >= _PLANAR_PI_MIN_ORDER
        and min_theta <= theta_j <= _PLANAR_PI_MAX_THETA_DEG
        and min_theta <= theta_k <= _PLANAR_PI_MAX_THETA_DEG
    )


def torsion_quartets(
    neigh: Sequence[Sequence[int]],
    j: int,
    k: int,
    *,
    allowed: Mapping[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Return ``(a, b)`` substituent pairs across bond ``(j, k)``."""
    return [
        (a, b)
        for a in neigh[j]
        if a != k and (allowed is None or a in allowed)
        for b in neigh[k]
        if b not in {j, a} and (allowed is None or b in allowed)
    ]


def torsion_distance(
    r_ab: float,
    r_bc: float,
    r_cd: float,
    ang_abc: float,
    ang_bcd: float,
    phi: float,
) -> float:
    """Distance between the outer atoms of a four-atom chain."""
    a_ang = math.radians(ang_abc)
    b_ang = math.radians(ang_bcd)
    sin_b = math.sin(b_ang)
    dx = r_cd * sin_b * math.cos(phi) - r_ab * math.sin(a_ang)
    dy = r_cd * sin_b * math.sin(phi)
    dz = r_bc - r_cd * math.cos(b_ang) - r_ab * math.cos(a_ang)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _angle_window(theta: float, cn: int) -> tuple[float, float]:
    if cn >= 5:
        return _HYPERVALENT_ANGLE_WINDOW
    if theta >= _LINEAR_THETA_THRESHOLD_DEG:
        return max(_LINEAR_ANGLE_MIN_DEG, theta - _LINEAR_ANGLE_HALF_DEG), 180.0
    return max(_ANGLE_MIN_DEG, theta - _ANGLE_HALF_DEG), min(180.0, theta + _ANGLE_HALF_DEG)


def _torsion_window(
    r_ab: float,
    r_bc: float,
    r_cd: float,
    ang_b: float,
    ang_c: float,
    stereo: str | None,
    *,
    cn_b: int = 0,
    cn_c: int = 0,
) -> tuple[float, float]:
    phis = (
        (0.0, 25.0) if stereo == "cis" else ((155.0, 180.0) if stereo == "trans" else (0.0, 180.0))
    )
    ang_b_opts = _HYPERVALENT_ANGLE_WINDOW if cn_b >= 5 else (ang_b,)
    ang_c_opts = _HYPERVALENT_ANGLE_WINDOW if cn_c >= 5 else (ang_c,)
    dists = [
        torsion_distance(r_ab, r_bc, r_cd, ab, ac, math.radians(phi))
        for ab in ang_b_opts
        for ac in ang_c_opts
        for phi in phis
    ]
    lo = min(dists) * _TORSION_WINDOW_LO
    return lo, max(max(dists) * _TORSION_WINDOW_HI, lo + _TORSION_MIN_SPAN)


def expand_ez_lookup(
    ez: Sequence[EZBond],
    neigh: Sequence[Sequence[int]],
) -> dict[tuple[int, int, int, int], str]:
    """Expand annotated E/Z labels to all four substituent pairs around sp2 double bonds."""
    lookup: dict[tuple[int, int, int, int], str] = {}

    def _record(a: int, j: int, k: int, b: int, kind: str) -> None:
        existing = lookup.get((a, j, k, b))
        if existing is not None and existing != kind:
            raise ValueError(
                f"Contradictory E/Z stereochemistry ({existing!r} vs {kind!r}) on "
                f"quartet {(a, j, k, b)}"
            )
        lookup[(a, j, k, b)] = kind
        lookup[(b, k, j, a)] = kind

    for spec in ez:
        _record(spec.ligand_a, spec.anchor_a, spec.anchor_b, spec.ligand_b, spec.kind)

    for spec in ez:
        ja, kb = spec.anchor_a, spec.anchor_b
        others_a = [nb for nb in neigh[ja] if nb not in {kb, spec.ligand_a}]
        others_b = [nb for nb in neigh[kb] if nb not in {ja, spec.ligand_b}]
        if len(others_a) > 1 or len(others_b) > 1:
            continue
        opp = "trans" if spec.kind == "cis" else "cis"
        if others_a:
            _record(others_a[0], ja, kb, spec.ligand_b, opp)
        if others_b:
            _record(spec.ligand_a, ja, kb, others_b[0], opp)
        if others_a and others_b:
            _record(others_a[0], ja, kb, others_b[0], spec.kind)
    return lookup


def _smooth(lower: np.ndarray, upper: np.ndarray, *, disconnected_cap: float | None = None) -> None:
    """Triangle-inequality smoothing via Floyd-Warshall + single reverse lower-bound pass."""
    n = int(lower.shape[0])
    if n <= 1:
        np.fill_diagonal(lower, 0.0)
        np.fill_diagonal(upper, 0.0)
        return
    upper[:] = floyd_warshall(upper, directed=False)
    np.fill_diagonal(upper, 0.0)
    if disconnected_cap is not None:
        disconnected = ~np.isfinite(upper)
        if np.any(disconnected):
            upper[disconnected] = disconnected_cap

    for k in range(n):
        column = lower[:, k].copy()
        np.maximum(lower, column[:, None] - upper[k, :][None, :], out=lower)
        np.maximum(lower, column[None, :] - upper[:, k][:, None], out=lower)
    np.fill_diagonal(lower, 0.0)


def _merge_bound_interval(
    old_lo: float, old_hi: float, new_lo: float, new_hi: float
) -> tuple[float, float]:
    """Intersect two distance intervals, falling back to their union if disjoint."""
    inter_lo, inter_hi = max(old_lo, new_lo), min(old_hi, new_hi)
    return (
        (min(old_lo, new_lo), max(old_hi, new_hi)) if inter_hi < inter_lo else (inter_lo, inter_hi)
    )


def distance_bounds(
    graph: MolGraph,
    params: Sequence[AtomParams],
    indices: Sequence[int] | None = None,
    *,
    ideal_bonds: Mapping[tuple[int, int], float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper distance bounds for ``indices`` (default: every atom)."""
    if indices is None:
        indices = list(range(graph.n_atoms))
    g2l = {global_i: local_i for local_i, global_i in enumerate(indices)}
    m = len(indices)
    lower = np.zeros((m, m), dtype=float)
    upper = np.full((m, m), np.inf, dtype=float)
    np.fill_diagonal(upper, 0.0)
    kind = np.zeros((m, m), dtype=np.int8)

    ideal = resolve_ideal_bonds(graph, params, ideal_bonds)
    bond_windows: dict[tuple[int, int], tuple[float, float]] = {}
    for i, j, _order in graph.bonds:
        if i not in g2l or j not in g2l:
            continue
        key = bond_key(i, j)
        length = ideal[key]
        lo, hi = length * _BOND_WINDOW_LO, length * _BOND_WINDOW_HI
        a, b = g2l[i], g2l[j]
        lower[a, b] = lower[b, a] = lo
        upper[a, b] = upper[b, a] = hi
        kind[a, b] = kind[b, a] = 1
        bond_windows[bond_key(a, b)] = (lo, hi)

    neigh = graph.neighbor_lists
    for center in indices:
        nbs = [nb for nb in neigh[center] if nb in g2l]
        ang_lo, ang_hi = _angle_window(params[center].theta, params[center].cn)
        for left, atom_i in enumerate(nbs):
            r_ic = ideal[bond_key(atom_i, center)]
            for atom_k in nbs[left + 1 :]:
                a, b = g2l[atom_i], g2l[atom_k]
                if kind[a, b] == 1:
                    continue
                d_lo = _pair_distance(r_ic, ideal[bond_key(center, atom_k)], ang_lo)
                d_hi = _pair_distance(r_ic, ideal[bond_key(center, atom_k)], ang_hi)
                new_lo, new_hi = min(d_lo, d_hi), max(d_lo, d_hi)
                if kind[a, b] == 2:
                    new_lo, new_hi = _merge_bound_interval(
                        float(lower[a, b]), float(upper[a, b]), new_lo, new_hi
                    )
                lower[a, b] = lower[b, a] = new_lo
                upper[a, b] = upper[b, a] = new_hi
                kind[a, b] = kind[b, a] = 2

    stereo = expand_ez_lookup(graph.ez, neigh)
    for j, k, order in graph.bonds:
        if j not in g2l or k not in g2l:
            continue
        r_jk = ideal[bond_key(j, k)]
        is_planar_pi = is_planar_pi_bond(order, params[j].theta, params[k].theta)
        for atom_a, atom_b in torsion_quartets(neigh, j, k, allowed=g2l):
            a, b = g2l[atom_a], g2l[atom_b]
            if kind[a, b] in {1, 2}:
                continue
            new_lo, new_hi = _torsion_window(
                ideal[bond_key(atom_a, j)],
                r_jk,
                ideal[bond_key(k, atom_b)],
                params[j].theta,
                params[k].theta,
                stereo.get((atom_a, j, k, atom_b)),
                cn_b=0 if is_planar_pi else params[j].cn,
                cn_c=0 if is_planar_pi else params[k].cn,
            )
            if kind[a, b] == 3:
                new_lo, new_hi = _merge_bound_interval(
                    float(lower[a, b]), float(upper[a, b]), new_lo, new_hi
                )
            lower[a, b] = lower[b, a] = new_lo
            upper[a, b] = upper[b, a] = new_hi
            kind[a, b] = kind[b, a] = 3

    xs = np.asarray([params[global_i].x for global_i in indices], dtype=float)
    vdw_lower = _VDW_LOWER_SCALE * np.sqrt(np.maximum(np.outer(xs, xs), 1e-8))
    np.fill_diagonal(vdw_lower, 0.0)
    unconstrained = kind == 0
    lower[unconstrained] = vdw_lower[unconstrained]

    _smooth(lower, upper, disconnected_cap=max(_DISCONNECTED_CAP_MIN, 2.0 * m))
    for (a, b), (lo, hi) in bond_windows.items():
        lower[a, b] = lower[b, a] = lo
        upper[a, b] = upper[b, a] = hi

    np.minimum(lower, upper, out=lower)
    np.maximum(lower, 0.0, out=lower)
    np.maximum(upper, 0.0, out=upper)
    np.fill_diagonal(lower, 0.0)
    np.fill_diagonal(upper, 0.0)
    return lower, upper

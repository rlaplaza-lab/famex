"""Classical metric distance geometry, plus cis/trans and tetrahedral stereo fixes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import eigh as scipy_eigh
from scipy.spatial import cKDTree

from famex.embed.bounds import distance_bounds
from famex.embed.cleanup import (
    UFFModel,
    accumulate_pair_flat_bottom,
    relax_coordinates,
    signed_tetrahedral_volume,
)
from famex.embed.parse import ChiralCenter, MolGraph
from famex.embed.typing import AtomParams, preferred_angle, resolve_ideal_bonds
from famex.io.reaction import fragment_vdw_gap
from famex.utils.kabsch import AXIS_NORM_TOL, rodrigues_rotation_matrix
from famex.utils.validation import bond_key

_MIN_CHIRAL_VOLUME = 0.02
_WIDE_BOUND_THRESHOLD = 0.05
_POLISH_STEPS = 12
_POLISH_STEP_SCALE = 0.25
_POLISH_MAX_DISP = 0.5
_CLASH_MIN_DIST = 0.70
_CLASH_PASSES = 3
_EZ_ROTATE_THRESHOLD = 0.65
_CHIRAL_FIX_PASSES = 2
_SCORE_MIN_BOND_ANG = 0.4
_SCORE_SHORT_BOND_PENALTY = 50.0
_SCORE_CLASH_CUTOFF_ANG = 0.75
_SCORE_CLASH_WEIGHT = 100.0
_SCORE_CHIRAL_WEIGHT = 8.0
_SCORE_EZ_WEIGHT = 3.0


@dataclass(frozen=True)
class _ComponentCache:
    indices: list[int]
    bounds: tuple[np.ndarray, np.ndarray] | None
    targets: list[tuple[int, int, float]]


@dataclass(frozen=True)
class EmbedContext:
    """Precomputed bounds and UFF model shared across conformer trials."""

    components: tuple[_ComponentCache, ...]
    uff_model: UFFModel | None
    ideal_bonds: Mapping[tuple[int, int], float]


def prepare_embed_context(graph: MolGraph, params: Sequence[AtomParams]) -> EmbedContext:
    """Precompute ideal bond lengths, per-component distance bounds, and UFF model."""
    ideal_bonds = resolve_ideal_bonds(graph, params)
    cached: list[_ComponentCache] = []
    for component in graph.connected_components():
        if len(component) == 1:
            cached.append(_ComponentCache(indices=component, bounds=None, targets=[]))
            continue
        bounds = distance_bounds(graph, params, component, ideal_bonds=ideal_bonds)
        g2l = {global_i: local_i for local_i, global_i in enumerate(component)}
        targets = [
            (g2l[i], g2l[j], ideal_bonds[bond_key(i, j)])
            for i, j, _order in graph.bonds
            if i in g2l and j in g2l
        ]
        cached.append(_ComponentCache(indices=component, bounds=bounds, targets=targets))
    uff_model = UFFModel(graph, params, ideal_bonds=ideal_bonds) if graph.n_atoms > 1 else None
    return EmbedContext(components=tuple(cached), uff_model=uff_model, ideal_bonds=ideal_bonds)


def _sample_distances(
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    *,
    deterministic: bool,
) -> np.ndarray:
    n = int(lower.shape[0])
    dist = np.zeros((n, n), dtype=float)
    if n < 2:
        return dist
    iu, ju = np.triu_indices(n, k=1)
    lo = np.minimum(lower[iu, ju], upper[iu, ju])
    hi = np.maximum(lower[iu, ju], upper[iu, ju])
    mid = 0.5 * (lo + hi)
    if deterministic:
        vals = mid
    else:
        vals = mid.copy()
        wide = (hi - lo) >= _WIDE_BOUND_THRESHOLD
        if np.any(wide):
            vals[wide] = rng.triangular(lo[wide], mid[wide], hi[wide])
    dist[iu, ju] = vals
    dist[ju, iu] = vals
    return dist


def _classical_mds(dist: np.ndarray) -> np.ndarray:
    n = int(dist.shape[0])
    if n == 1:
        return np.zeros((1, 3), dtype=float)
    if n == 2:
        return np.array([[0.0, 0.0, 0.0], [float(dist[0, 1]), 0.0, 0.0]], dtype=float)
    d2 = dist * dist
    b_mat = -0.5 * (
        d2 - d2.mean(axis=1, keepdims=True) - d2.mean(axis=0, keepdims=True) + float(d2.mean())
    )
    evals, evecs = scipy_eigh(b_mat, subset_by_index=[max(0, n - 3), n - 1])
    order = np.argsort(evals)[::-1][:3]
    coords = evecs[:, order] * np.sqrt(np.clip(evals[order], 0.0, None))
    return np.asarray(coords, dtype=float)


def _polish(coords: np.ndarray, targets: list[tuple[int, int, float]]) -> np.ndarray:
    """Pull bonded pairs toward their ideal lengths after the MDS projection."""
    coords = np.array(coords, dtype=float, copy=True)
    if not targets:
        return coords
    idx_i = np.asarray([t[0] for t in targets], dtype=np.intp)
    idx_j = np.asarray([t[1] for t in targets], dtype=np.intp)
    r0 = np.asarray([t[2] for t in targets], dtype=float)
    for _ in range(_POLISH_STEPS):
        grad = np.zeros_like(coords)
        if accumulate_pair_flat_bottom(coords, idx_i, idx_j, r0, r0, 1.0, grad) == 0.0:
            break
        disp = -_POLISH_STEP_SCALE * grad
        atom_norms = np.linalg.norm(disp, axis=1, keepdims=True)
        coords += disp * np.minimum(1.0, _POLISH_MAX_DISP / np.maximum(atom_norms, 1e-12))
    return coords


def separate_clashes(coords: np.ndarray, min_dist: float = _CLASH_MIN_DIST) -> None:
    if len(coords) < 2 or not np.all(np.isfinite(coords)):
        return
    for _ in range(_CLASH_PASSES):
        pairs = cKDTree(coords).query_pairs(r=min_dist, output_type="ndarray")
        if pairs.size == 0:
            return
        for i, j in pairs:
            vec = coords[j] - coords[i]
            dist = float(np.linalg.norm(vec))
            if dist >= min_dist:
                continue
            direction = np.array([1.0, 0.0, 0.0]) if dist < AXIS_NORM_TOL else vec / dist
            shift = 0.5 * (min_dist - dist) * direction
            coords[i] -= shift
            coords[j] += shift


def _embed_component(
    indices: Sequence[int],
    rng: np.random.Generator,
    *,
    deterministic: bool,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    targets: list[tuple[int, int, float]],
) -> np.ndarray:
    if len(indices) == 1 or bounds is None:
        return np.zeros((len(indices), 3), dtype=float)
    coords = _classical_mds(_sample_distances(*bounds, rng, deterministic=deterministic))
    if not np.isfinite(coords).all():
        raise ValueError("non-finite MDS coordinates")
    coords = _polish(coords, targets)
    separate_clashes(coords)
    return coords


def pack_fragments_along_x(
    n_atoms: int,
    atomic_numbers: Sequence[int],
    pieces: Sequence[tuple[Sequence[int], np.ndarray]],
) -> np.ndarray:
    """Pack disconnected molecular fragments along the x-axis with van der Waals gaps."""
    coords = np.zeros((n_atoms, 3), dtype=float)
    cursor = 0.0
    for comp_i, (indices, local) in enumerate(pieces):
        placed = np.array(local, dtype=float, copy=True)
        if len(indices):
            placed -= placed.mean(axis=0)
            rad = float(np.linalg.norm(placed, axis=1).max())
        else:
            rad = 0.0
        placed[:, 0] += cursor + rad
        if len(indices):
            coords[np.asarray(indices, dtype=np.intp)] = placed
        gap = (
            fragment_vdw_gap(
                [int(atomic_numbers[i]) for i in indices],
                [int(atomic_numbers[i]) for i in pieces[comp_i + 1][0]],
            )
            if comp_i + 1 < len(pieces)
            else 0.0
        )
        cursor += 2.0 * rad + gap
    if n_atoms > 0:
        coords -= coords.mean(axis=0)
    return coords


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _dihedral(coords: np.ndarray, i: int, j: int, k: int, atom_l: int) -> float:
    b0 = coords[j] - coords[i]
    b1 = coords[k] - coords[j]
    b2 = coords[atom_l] - coords[k]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    n1_norm = float(np.linalg.norm(n1))
    n2_norm = float(np.linalg.norm(n2))
    b1_norm = float(np.linalg.norm(b1))
    if n1_norm < AXIS_NORM_TOL or n2_norm < AXIS_NORM_TOL or b1_norm < AXIS_NORM_TOL:
        return 0.0
    n1, n2 = n1 / n1_norm, n2 / n2_norm
    return math.atan2(float(np.dot(np.cross(n1, b1 / b1_norm), n2)), float(np.dot(n1, n2)))


def rotate_atoms(
    coords: np.ndarray, indices: Sequence[int], origin: np.ndarray, axis: np.ndarray, angle: float
) -> None:
    if not indices or float(np.linalg.norm(axis)) < AXIS_NORM_TOL or abs(angle) < AXIS_NORM_TOL:
        return
    idx = np.asarray(indices, dtype=np.intp)
    coords[idx] = (coords[idx] - origin) @ rodrigues_rotation_matrix(axis, angle).T + origin


def split_bond_side(
    neigh: Sequence[Sequence[int]], origin: int, blocked: int
) -> tuple[list[int], bool]:
    """Return ``(nodes_on_origin_side, is_bridge)`` without traversing ``(origin, blocked)``."""
    seen = {origin, blocked}
    stack = [origin]
    out: list[int] = [origin]
    is_bridge = True
    while stack:
        node = stack.pop()
        for nb in neigh[node]:
            if nb == blocked:
                if node != origin:
                    is_bridge = False
                continue
            if nb not in seen:
                seen.add(nb)
                out.append(nb)
                stack.append(nb)
    return out, is_bridge


def enforce_ez(coords: np.ndarray, graph: MolGraph) -> bool:
    """Rotate acyclic double bonds trapped in the opposite E/Z basin; return True if rotated."""
    if not graph.ez:
        return False
    neigh = graph.neighbor_lists
    rotated = False
    for spec in graph.ez:
        side_nodes, is_bridge = split_bond_side(neigh, spec.anchor_b, spec.anchor_a)
        if not is_bridge:
            continue
        phi = _dihedral(coords, spec.ligand_a, spec.anchor_a, spec.anchor_b, spec.ligand_b)
        delta = _wrap((0.0 if spec.kind == "cis" else math.pi) - phi)
        if abs(delta) < _EZ_ROTATE_THRESHOLD:
            continue
        rotate_atoms(
            coords,
            side_nodes,
            coords[spec.anchor_a],
            coords[spec.anchor_b] - coords[spec.anchor_a],
            -delta,
        )
        rotated = True
    return rotated


def _spec_volume(coords: np.ndarray, neighbors: tuple[int, ...]) -> float:
    return float(
        signed_tetrahedral_volume(coords, neighbors[0], neighbors[1], neighbors[2], neighbors[3])
    )


def _count_violations(coords: np.ndarray, specs: Sequence[ChiralCenter]) -> int:
    return sum(1 for spec in specs if _spec_volume(coords, spec.neighbors) <= _MIN_CHIRAL_VOLUME)


def count_chiral_violations(coords: np.ndarray, graph: MolGraph) -> int:
    return _count_violations(coords, graph.chiral)


def _try_flip_x(
    coords: np.ndarray,
    indices: Any,
    specs: Sequence[ChiralCenter],
    max_allowed: int,
) -> bool:
    saved = coords[indices, 0].copy()
    coords[indices, 0] = -saved if isinstance(indices, slice) else 2.0 * float(saved.mean()) - saved
    if _count_violations(coords, specs) <= max_allowed:
        return True
    coords[indices, 0] = saved
    return False


def _reflect_across_origin_normal(
    coords: np.ndarray, indices: Sequence[int], origin: np.ndarray, normal: np.ndarray
) -> bool:
    norm = float(np.linalg.norm(normal))
    if norm < AXIS_NORM_TOL:
        return False
    unit_normal = normal / norm
    idx = np.asarray(indices, dtype=np.intp)
    rel = coords[idx] - origin
    coords[idx] -= 2.0 * np.outer(rel @ unit_normal, unit_normal)
    return True


def _reflect_one_center(
    coords: np.ndarray,
    center: int,
    neighbors: tuple[int, int, int, int],
    neigh: Sequence[Sequence[int]],
    centers: set[int],
    graph: MolGraph,
) -> bool:
    before_violations = count_chiral_violations(coords, graph)
    neighbor_set = set(neighbors)
    ranked: list[tuple[bool, bool, int, int, list[int]]] = sorted(
        (
            any(atom in centers for atom in branch),
            any(atom in (neighbor_set - {neighbor}) for atom in branch),
            len(branch),
            neighbor,
            branch,
        )
        for neighbor in neighbors
        if neighbor != center
        for branch, _ in [split_bond_side(neigh, neighbor, center)]
    )

    center_pos = coords[center].copy()

    def _try_reflect(subset: Sequence[int], normal: np.ndarray) -> bool:
        saved = coords[subset].copy()
        if (
            _reflect_across_origin_normal(coords, subset, center_pos, normal)
            and _spec_volume(coords, neighbors) > _MIN_CHIRAL_VOLUME
            and count_chiral_violations(coords, graph) < before_violations
        ):
            return True
        coords[subset] = saved
        return False

    def _try_swap_rotate(subset: Sequence[int], unit_a: np.ndarray, unit_b: np.ndarray) -> bool:
        """Proper 180° rotation (det=+1) swapping two branches while preserving inner chiralities."""
        axis = unit_a + unit_b
        if float(np.linalg.norm(axis)) < AXIS_NORM_TOL:
            e = np.zeros(3, dtype=np.float64)
            e[int(np.argmin(np.abs(unit_a)))] = 1.0
            axis = np.cross(unit_a, e)
        saved = coords[subset].copy()
        rotate_atoms(coords, subset, center_pos, axis, math.pi)
        if (
            _spec_volume(coords, neighbors) > _MIN_CHIRAL_VOLUME
            and count_chiral_violations(coords, graph) < before_violations
        ):
            return True
        coords[subset] = saved
        return False

    free_branches = [item for item in ranked if not item[1]]
    for idx_a in range(len(free_branches)):
        nb_a, branch_a = free_branches[idx_a][3], free_branches[idx_a][4]
        vec_a = coords[nb_a] - center_pos
        norm_a = float(np.linalg.norm(vec_a))
        if norm_a < AXIS_NORM_TOL:
            continue
        set_a, unit_a = set(branch_a), vec_a / norm_a
        for idx_b in range(idx_a + 1, len(free_branches)):
            nb_b, branch_b = free_branches[idx_b][3], free_branches[idx_b][4]
            if not set_a.isdisjoint(branch_b):
                continue
            vec_b = coords[nb_b] - center_pos
            norm_b = float(np.linalg.norm(vec_b))
            if norm_b >= AXIS_NORM_TOL and _try_swap_rotate(
                branch_a + branch_b, unit_a, vec_b / norm_b
            ):
                return True

    for _contains, _ring, _size, neighbor, branch in ranked:
        other_coords = [coords[atom] for atom in neighbors if atom not in {neighbor, center}]
        ref_point = (
            np.mean(np.asarray(other_coords, dtype=float), axis=0) if other_coords else center_pos
        )
        normal = coords[neighbor] - ref_point
        if float(np.linalg.norm(normal)) < AXIS_NORM_TOL:
            normal = coords[neighbor] - center_pos
        if _try_reflect(branch, normal):
            return True
    return False


def fix_chirality(coords: np.ndarray, graph: MolGraph) -> bool:
    """Return True when a substituent reflection needs a recovery minimization."""
    if not graph.chiral or count_chiral_violations(coords, graph) == 0:
        return False
    if _try_flip_x(coords, slice(None), graph.chiral, 0):
        return False
    components = graph.connected_components()
    if len(components) > 1:
        for comp in components:
            comp_set = set(comp)
            comp_chiral = [s for s in graph.chiral if s.center in comp_set]
            if (bad := _count_violations(coords, comp_chiral)) > 0:
                _try_flip_x(coords, np.asarray(comp, dtype=np.intp), comp_chiral, bad - 1)
        if count_chiral_violations(coords, graph) == 0:
            return False
    centers = {spec.center for spec in graph.chiral}
    neigh = graph.neighbor_lists
    reflected = False
    for spec in graph.chiral:
        if _spec_volume(coords, spec.neighbors) <= _MIN_CHIRAL_VOLUME and _reflect_one_center(
            coords, spec.center, spec.neighbors, neigh, centers, graph
        ):
            reflected = True
    return reflected


MAX_EZ_PENALTY = 0.1


def compute_ez_penalty(coords: np.ndarray, graph: MolGraph) -> float:
    return sum(
        (
            _wrap(
                _dihedral(coords, s.ligand_a, s.anchor_a, s.anchor_b, s.ligand_b)
                - (0.0 if s.kind == "cis" else math.pi)
            )
            / math.pi
        )
        ** 2
        for s in graph.ez
    )


def geometry_score(
    coords: np.ndarray,
    graph: MolGraph,
    params: Sequence[AtomParams],
    *,
    ideal_bonds: Mapping[tuple[int, int], float] | None = None,
) -> float:
    """Bond, angle, clash, and stereo penalty used to rank embeddings. Lower is better."""
    score = 0.0
    if graph.bonds:
        bi = np.fromiter((i for i, _j, _o in graph.bonds), dtype=np.intp, count=len(graph.bonds))
        bj = np.fromiter((j for _i, j, _o in graph.bonds), dtype=np.intp, count=len(graph.bonds))
        resolved_bonds = resolve_ideal_bonds(graph, params, ideal_bonds)
        r0 = np.asarray([resolved_bonds[bond_key(i, j)] for i, j, _o in graph.bonds], dtype=float)
        dists = np.linalg.norm(coords[bj] - coords[bi], axis=1)
        score += float(np.sum(((dists - r0) / r0) ** 2))
        score += _SCORE_SHORT_BOND_PENALTY * int(np.sum(dists < _SCORE_MIN_BOND_ANG))

    angles = graph.angle_indices()
    if angles:
        ang = np.asarray(angles, dtype=np.intp)
        v1 = coords[ang[:, 0]] - coords[ang[:, 1]]
        v2 = coords[ang[:, 2]] - coords[ang[:, 1]]
        n1 = np.linalg.norm(v1, axis=1)
        n2 = np.linalg.norm(v2, axis=1)
        valid = (n1 >= AXIS_NORM_TOL) & (n2 >= AXIS_NORM_TOL)
        theta = np.zeros(len(angles), dtype=float)
        if np.any(valid):
            cos_t = np.clip(
                np.einsum("ij,ij->i", v1[valid], v2[valid]) / (n1[valid] * n2[valid]), -1.0, 1.0
            )
            theta[valid] = np.arccos(cos_t)
        targets = np.asarray(
            [
                preferred_angle(float(t), math.radians(params[j].theta), params[j].cn)
                for t, (_i, j, _k) in zip(theta, angles, strict=True)
            ],
            dtype=float,
        )
        score += float(np.sum(((theta - targets) / math.pi) ** 2))

    if graph.n_atoms >= 2:
        clashes = [
            (i, j)
            for i, j in cKDTree(coords).query_pairs(r=_SCORE_CLASH_CUTOFF_ANG)
            if bond_key(i, j) not in graph.bond_orders
        ]
        if clashes:
            clash_arr = np.asarray(clashes, dtype=np.intp)
            clash_d = np.linalg.norm(coords[clash_arr[:, 1]] - coords[clash_arr[:, 0]], axis=1)
            score += float(np.sum(_SCORE_CLASH_CUTOFF_ANG - clash_d) * _SCORE_CLASH_WEIGHT)

    return float(
        score
        + _SCORE_CHIRAL_WEIGHT * count_chiral_violations(coords, graph)
        + _SCORE_EZ_WEIGHT * compute_ez_penalty(coords, graph)
    )


def embed_coordinates(
    graph: MolGraph,
    params: Sequence[AtomParams],
    rng: np.random.Generator,
    *,
    deterministic: bool,
    context: EmbedContext | None = None,
) -> np.ndarray:
    """Embed every component, clean up, then enforce annotated stereo."""
    if graph.n_atoms == 0:
        raise ValueError("Cannot embed an empty molecule")
    active = context if context is not None else prepare_embed_context(graph, params)
    pieces = [
        (
            comp.indices,
            _embed_component(
                comp.indices,
                rng,
                deterministic=deterministic,
                bounds=comp.bounds,
                targets=comp.targets,
            ),
        )
        for comp in active.components
    ]
    coords = pack_fragments_along_x(graph.n_atoms, [p.z for p in params], pieces)

    def _relax(pos: np.ndarray) -> np.ndarray:
        separate_clashes(pos)
        return relax_coordinates(pos, graph, params, model=active.uff_model)

    fix_chirality(coords, graph)
    coords = _relax(coords)
    if enforce_ez(coords, graph):
        coords = _relax(coords)
    for _ in range(_CHIRAL_FIX_PASSES):
        if not fix_chirality(coords, graph):
            break
        coords = _relax(coords)
        if enforce_ez(coords, graph):
            coords = _relax(coords)
    coords -= coords.mean(axis=0)
    return coords

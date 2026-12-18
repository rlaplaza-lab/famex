"""Classical metric distance geometry, plus cis/trans and tetrahedral stereo fixes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh as scipy_eigh
from scipy.spatial import cKDTree

from famex.embed.bounds import distance_bounds
from famex.embed.cleanup import _UFFModel, relax_coordinates
from famex.embed.parse import MolGraph
from famex.embed.typing import AtomParams, bond_length, fragment_vdw_gap, preferred_angle


@dataclass(frozen=True)
class _ComponentCache:
    indices: list[int]
    bounds: tuple[np.ndarray, np.ndarray] | None
    targets: list[tuple[int, int, float]]


@dataclass(frozen=True)
class EmbedContext:
    """Precomputed bounds and UFF model shared across conformer trials."""

    components: tuple[_ComponentCache, ...]
    uff_model: _UFFModel | None


def prepare_embed_context(graph: MolGraph, params: Sequence[AtomParams]) -> EmbedContext:
    """Precompute per-component distance bounds and UFF model for ``graph``."""
    cached: list[_ComponentCache] = []
    for component in graph.connected_components():
        if len(component) == 1:
            cached.append(_ComponentCache(indices=component, bounds=None, targets=[]))
            continue
        bounds = distance_bounds(graph, params, component)
        g2l = {global_i: local_i for local_i, global_i in enumerate(component)}
        targets = [
            (g2l[i], g2l[j], bond_length(params[i], params[j], order))
            for i, j, order in graph.bonds
            if i in g2l and j in g2l
        ]
        cached.append(_ComponentCache(indices=component, bounds=bounds, targets=targets))
    uff_model = _UFFModel(graph, params) if graph.n_atoms > 1 else None
    return EmbedContext(components=tuple(cached), uff_model=uff_model)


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
        wide = (hi - lo) >= 0.05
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
    row_mean = d2.mean(axis=1, keepdims=True)
    col_mean = d2.mean(axis=0, keepdims=True)
    grand_mean = float(d2.mean())
    b_mat = -0.5 * (d2 - row_mean - col_mean + grand_mean)
    evals, evecs = scipy_eigh(b_mat, subset_by_index=[max(0, n - 3), n - 1])
    order = np.argsort(evals)[::-1][:3]
    lam = np.clip(evals[order], 0.0, None)
    coords = evecs[:, order] * np.sqrt(lam)
    return np.asarray(coords, dtype=float)


def _line_fallback(
    indices: Sequence[int],
    graph: MolGraph,
    params: Sequence[AtomParams],
) -> np.ndarray:
    g2l = {global_i: local_i for local_i, global_i in enumerate(indices)}
    m = len(indices)
    coords = np.zeros((m, 3), dtype=float)
    neigh: list[list[tuple[int, float]]] = [[] for _ in range(m)]
    for i, j, order in graph.bonds:
        if i not in g2l or j not in g2l:
            continue
        length = bond_length(params[i], params[j], order)
        a = g2l[i]
        b = g2l[j]
        neigh[a].append((b, length))
        neigh[b].append((a, length))
    placed = {0}
    queue = [0]
    while queue:
        node = queue.pop()
        for nb, length in neigh[node]:
            if nb in placed:
                continue
            direction = np.array(
                [1.0, 0.15 * ((nb % 5) - 2), 0.1 * ((node % 3) - 1)],
                dtype=float,
            )
            direction /= float(np.linalg.norm(direction))
            coords[nb] = coords[node] + direction * length
            placed.add(nb)
            queue.append(nb)
    for local_i in range(m):
        if local_i not in placed:
            coords[local_i, 0] = local_i * 1.5
    return coords


def _polish(coords: np.ndarray, targets: list[tuple[int, int, float]]) -> np.ndarray:
    """Pull bonded pairs toward their ideal lengths after the MDS projection."""
    coords = np.array(coords, dtype=float, copy=True)
    if not targets:
        return coords
    idx_i = np.asarray([t[0] for t in targets], dtype=np.intp)
    idx_j = np.asarray([t[1] for t in targets], dtype=np.intp)
    r0 = np.asarray([t[2] for t in targets], dtype=float)
    for _ in range(12):
        vec = coords[idx_j] - coords[idx_i]
        dist = np.linalg.norm(vec, axis=1)
        valid = dist >= 1e-8
        if not np.any(valid):
            break
        forces = np.zeros_like(coords)
        shift = ((r0[valid] - dist[valid]) / dist[valid])[:, None] * vec[valid]
        np.add.at(forces, idx_i[valid], -shift)
        np.add.at(forces, idx_j[valid], shift)
        disp = 0.25 * forces
        scale = float(np.linalg.norm(disp))
        if scale > 0.5:
            disp *= 0.5 / scale
        coords += disp
    return coords


def _separate_clashes(coords: np.ndarray, min_dist: float = 0.35) -> None:
    if len(coords) < 2 or not np.all(np.isfinite(coords)):
        return
    for _ in range(3):
        pairs = sorted(cKDTree(coords).query_pairs(r=min_dist))
        if not pairs:
            return
        for i, j in pairs:
            vec = coords[j] - coords[i]
            dist = float(np.linalg.norm(vec))
            if dist >= min_dist:
                continue
            if dist < 1e-8:
                direction = np.array([1.0, 0.0, 0.0])
            else:
                direction = vec / dist
            shift = 0.5 * (min_dist - dist) * direction
            coords[i] -= shift
            coords[j] += shift


def _embed_component(
    indices: Sequence[int],
    graph: MolGraph,
    params: Sequence[AtomParams],
    rng: np.random.Generator,
    *,
    deterministic: bool,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    targets: list[tuple[int, int, float]],
) -> np.ndarray:
    m = len(indices)
    if m == 1:
        return np.zeros((1, 3), dtype=float)
    if bounds is None:
        raise ValueError("Distance bounds are required for multi-atom components")
    lower, upper = bounds
    dist = _sample_distances(lower, upper, rng, deterministic=deterministic)
    try:
        coords = _classical_mds(dist)
        if not np.isfinite(coords).all():
            raise ValueError("non-finite MDS coordinates")
    except (np.linalg.LinAlgError, ValueError):
        coords = _line_fallback(indices, graph, params)

    coords = _polish(coords, targets)
    _separate_clashes(coords)
    return coords


def _pack(
    graph: MolGraph,
    params: Sequence[AtomParams],
    pieces: list[tuple[list[int], np.ndarray]],
) -> np.ndarray:
    coords = np.zeros((graph.n_atoms, 3), dtype=float)
    cursor = 0.0
    for comp_i, (indices, local) in enumerate(pieces):
        placed = np.array(local, dtype=float, copy=True)
        placed -= placed.mean(axis=0)
        rad = float(np.linalg.norm(placed, axis=1).max()) if len(indices) else 0.0
        placed[:, 0] += cursor + rad
        for local_i, global_i in enumerate(indices):
            coords[global_i] = placed[local_i]
        if comp_i + 1 < len(pieces):
            next_indices = pieces[comp_i + 1][0]
            gap = fragment_vdw_gap(
                [params[i].z for i in indices],
                [params[i].z for i in next_indices],
            )
        else:
            gap = 0.0
        cursor += 2.0 * rad + gap
    coords -= coords.mean(axis=0)
    return coords


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _dihedral(coords: np.ndarray, i: int, j: int, k: int, atom_l: int) -> float:
    b0 = coords[j] - coords[i]
    b1 = coords[k] - coords[j]
    b2 = coords[atom_l] - coords[k]
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    n1_norm = float(np.linalg.norm(n1))
    n2_norm = float(np.linalg.norm(n2))
    b1_norm = float(np.linalg.norm(b1))
    if n1_norm < 1e-8 or n2_norm < 1e-8 or b1_norm < 1e-8:
        return 0.0
    n1 = n1 / n1_norm
    n2 = n2 / n2_norm
    m1 = np.cross(n1, b1 / b1_norm)
    return math.atan2(float(np.dot(m1, n2)), float(np.dot(n1, n2)))


def _angle(coords: np.ndarray, i: int, j: int, k: int) -> float:
    v1 = coords[i] - coords[j]
    v2 = coords[k] - coords[j]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(cos_t)


def _rotate(
    coords: np.ndarray,
    indices: Sequence[int],
    origin: np.ndarray,
    axis: np.ndarray,
    angle: float,
) -> None:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8 or abs(angle) < 1e-8:
        return
    unit = axis / norm
    c = math.cos(angle)
    s = math.sin(angle)
    for idx in indices:
        v = coords[idx] - origin
        coords[idx] = (
            origin + v * c + np.cross(unit, v) * s + unit * float(np.dot(unit, v)) * (1.0 - c)
        )


def _is_bridge(neigh: Sequence[Sequence[int]], a: int, b: int) -> bool:
    seen = {a}
    stack = [nb for nb in neigh[a] if nb != b]
    while stack:
        node = stack.pop()
        if node == b:
            return False
        if node in seen:
            continue
        seen.add(node)
        for nb in neigh[node]:
            if nb not in seen:
                stack.append(nb)
    return True


def _side(neigh: Sequence[Sequence[int]], origin: int, blocked: int) -> list[int]:
    seen = {blocked}
    stack = [origin]
    out: list[int] = []
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        out.append(node)
        for nb in neigh[node]:
            if nb not in seen:
                stack.append(nb)
    return out


def _enforce_ez(coords: np.ndarray, graph: MolGraph, *, threshold: float = 0.65) -> bool:
    """Rotate acyclic double bonds trapped in the opposite E/Z basin; return True if rotated."""
    if not graph.ez:
        return False
    neigh = graph.neighbor_lists
    rotated = False
    for spec in graph.ez:
        if not _is_bridge(neigh, spec.anchor_a, spec.anchor_b):
            continue
        phi = _dihedral(coords, spec.ligand_a, spec.anchor_a, spec.anchor_b, spec.ligand_b)
        target = 0.0 if spec.kind == "cis" else math.pi
        delta = _wrap(target - phi)
        if abs(delta) < threshold:
            continue
        axis = coords[spec.anchor_b] - coords[spec.anchor_a]
        atoms = _side(neigh, spec.anchor_b, spec.anchor_a)
        # A right-handed rotation about the bond changes the dihedral by the opposite angle.
        _rotate(coords, atoms, coords[spec.anchor_a], axis, -delta)
        rotated = True
    return rotated


def _spec_volume(coords: np.ndarray, neighbors: tuple[int, ...]) -> float:
    a, b, c, d = neighbors[0], neighbors[1], neighbors[2], neighbors[3]
    v1 = coords[a] - coords[d]
    v2 = coords[b] - coords[d]
    v3 = coords[c] - coords[d]
    return 0.25 * float(np.dot(v1, np.cross(v2, v3)))


def _chiral_violations(coords: np.ndarray, graph: MolGraph) -> int:
    bad = 0
    for spec in graph.chiral:
        if _spec_volume(coords, spec.neighbors) <= 0.02:
            bad += 1
    return bad


def _reflect_across_origin_normal(
    coords: np.ndarray,
    indices: Sequence[int],
    origin: np.ndarray,
    normal: np.ndarray,
) -> bool:
    norm = float(np.linalg.norm(normal))
    if norm < 1e-8:
        return False
    unit_normal = normal / norm
    for idx in indices:
        vector = coords[idx] - origin
        coords[idx] = coords[idx] - 2.0 * unit_normal * float(np.dot(unit_normal, vector))
    return True


def _reflect_through_plane(
    coords: np.ndarray, indices: Sequence[int], plane: Sequence[int]
) -> bool:
    origin = coords[plane[0]]
    normal = np.cross(coords[plane[1]] - origin, coords[plane[2]] - origin)
    return _reflect_across_origin_normal(coords, indices, origin, normal)


def _reflect_one_center(
    coords: np.ndarray,
    center: int,
    neighbors: tuple[int, int, int, int],
    neigh: Sequence[Sequence[int]],
    centers: set[int],
    graph: MolGraph,
) -> bool:
    before_violations = _chiral_violations(coords, graph)
    ranked: list[tuple[bool, bool, int, int, list[int]]] = []
    neighbor_set = set(neighbors)
    for neighbor in neighbors:
        if neighbor == center:
            continue
        branch = _side(neigh, neighbor, center)
        others = neighbor_set - {neighbor}
        contains_center = any(atom in centers for atom in branch)
        hits_other_ligand = any(atom in others for atom in branch)
        ranked.append((contains_center, hits_other_ligand, len(branch), neighbor, branch))
    ranked.sort()

    center_pos = coords[center].copy()

    # Prefer swapping two acyclic substituent branches across their bisector plane through
    # `center`: this preserves every bond length and all tetrahedral angles around `center`.
    free_branches = [item for item in ranked if not item[1]]
    for idx_a in range(len(free_branches)):
        _ca, _ra, _sa, nb_a, branch_a = free_branches[idx_a]
        set_a = set(branch_a)
        vec_a = coords[nb_a] - center_pos
        norm_a = float(np.linalg.norm(vec_a))
        if norm_a < 1e-8:
            continue
        unit_a = vec_a / norm_a
        for idx_b in range(idx_a + 1, len(free_branches)):
            _cb, _rb, _sb, nb_b, branch_b = free_branches[idx_b]
            if not set_a.isdisjoint(branch_b):
                continue
            vec_b = coords[nb_b] - center_pos
            norm_b = float(np.linalg.norm(vec_b))
            if norm_b < 1e-8:
                continue
            unit_b = vec_b / norm_b
            combined = branch_a + branch_b
            saved = np.array(coords[combined], copy=True)
            if _reflect_across_origin_normal(coords, combined, center_pos, unit_a - unit_b):
                if (
                    _spec_volume(coords, neighbors) > 0.02
                    and _chiral_violations(coords, graph) < before_violations
                ):
                    return True
            coords[combined] = saved

    # Fallback for bridgehead/ring stereocenters with a single movable substituent: reflect that
    # branch across the plane passing through `center` perpendicular to the pyramid axis.
    for _contains, _ring, _size, neighbor, branch in ranked:
        saved = np.array(coords[branch], copy=True)
        other_coords = [coords[atom] for atom in neighbors if atom != neighbor and atom != center]
        ref_point = (
            np.mean(np.asarray(other_coords, dtype=float), axis=0) if other_coords else center_pos
        )
        normal = coords[neighbor] - ref_point
        if float(np.linalg.norm(normal)) < 1e-8:
            normal = coords[neighbor] - center_pos
        if not _reflect_across_origin_normal(coords, branch, center_pos, normal):
            continue
        if (
            _spec_volume(coords, neighbors) > 0.02
            and _chiral_violations(coords, graph) < before_violations
        ):
            return True
        coords[branch] = saved
    return False


def _fix_chirality(coords: np.ndarray, graph: MolGraph) -> bool:
    """Return True when a substituent reflection needs a recovery minimization."""
    if not graph.chiral or _chiral_violations(coords, graph) == 0:
        return False
    flipped = np.array(coords, copy=True)
    flipped[:, 0] *= -1.0
    if _chiral_violations(flipped, graph) == 0:
        coords[:, 0] *= -1.0
        return False
    centers = {spec.center for spec in graph.chiral}
    neigh = graph.neighbor_lists
    reflected = False
    for spec in graph.chiral:
        if _spec_volume(coords, spec.neighbors) > 0.02:
            continue
        if _reflect_one_center(coords, spec.center, spec.neighbors, neigh, centers, graph):
            reflected = True
    return reflected


def _ez_penalty(coords: np.ndarray, graph: MolGraph) -> float:
    penalty = 0.0
    for spec in graph.ez:
        phi = _dihedral(coords, spec.ligand_a, spec.anchor_a, spec.anchor_b, spec.ligand_b)
        target = 0.0 if spec.kind == "cis" else math.pi
        penalty += (_wrap(phi - target) / math.pi) ** 2
    return penalty


def geometry_score(coords: np.ndarray, graph: MolGraph, params: Sequence[AtomParams]) -> float:
    """Bond, angle, clash, and stereo penalty used to rank embeddings. Lower is better."""
    score = 0.0
    for i, j, order in graph.bonds:
        r0 = bond_length(params[i], params[j], order)
        dist = float(np.linalg.norm(coords[j] - coords[i]))
        score += ((dist - r0) / r0) ** 2
        if dist < 0.4:
            score += 50.0
    for i, j, k in graph.angle_indices():
        theta = _angle(coords, i, j, k)
        target = preferred_angle(theta, math.radians(params[j].theta), params[j].cn)
        score += ((theta - target) / math.pi) ** 2
    if graph.n_atoms >= 2:
        pairs = cKDTree(coords).query_pairs(r=0.75)
        if pairs:
            min_d = min(float(np.linalg.norm(coords[j] - coords[i])) for i, j in pairs)
            if min_d < 0.75:
                score += (0.75 - min_d) * 100.0
    score += 8.0 * _chiral_violations(coords, graph)
    score += 3.0 * _ez_penalty(coords, graph)
    return float(score)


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
    pieces: list[tuple[list[int], np.ndarray]] = []
    for comp in active.components:
        local = _embed_component(
            comp.indices,
            graph,
            params,
            rng,
            deterministic=deterministic,
            bounds=comp.bounds,
            targets=comp.targets,
        )
        pieces.append((comp.indices, local))
    coords = _pack(graph, params, pieces)
    _separate_clashes(coords)
    coords = relax_coordinates(coords, graph, params, model=active.uff_model)
    if _enforce_ez(coords, graph):
        _separate_clashes(coords)
        coords = relax_coordinates(coords, graph, params, model=active.uff_model)
    for _attempt in range(2):
        if not _fix_chirality(coords, graph):
            break
        _separate_clashes(coords)
        coords = relax_coordinates(coords, graph, params, model=active.uff_model)
        if _enforce_ez(coords, graph):
            _separate_clashes(coords)
            coords = relax_coordinates(coords, graph, params, model=active.uff_model)
    coords -= coords.mean(axis=0)
    return coords

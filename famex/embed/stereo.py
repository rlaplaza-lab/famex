"""3D stereochemistry checks/fixes and geometric utilities for SMILES embedding and conformers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from famex.embed.parse import ChiralCenter, EZBond, MolGraph
from famex.io.reaction import fragment_vdw_gap
from famex.utils.kabsch import AXIS_NORM_TOL, rodrigues_rotation_matrix

MAX_EZ_PENALTY = 0.1
_MIN_CHIRAL_VOLUME = 0.02
_CLASH_MIN_DIST = 0.70
_CLASH_PASSES = 3
_EZ_ROTATE_THRESHOLD = 0.65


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


def separate_clashes(coords: np.ndarray, min_dist: float = _CLASH_MIN_DIST) -> None:
    """Push apart non-bonded atom pairs closer than ``min_dist`` in-place."""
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


def dihedral(coords: np.ndarray, i: int, j: int, k: int, atom_l: int) -> float:
    """Signed dihedral angle (radians) for atoms ``(i, j, k, atom_l)``."""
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
    """Rotate ``coords[indices]`` around ``(origin, axis)`` by ``angle`` radians in-place."""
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
        phi = dihedral(coords, spec.ligand_a, spec.anchor_a, spec.anchor_b, spec.ligand_b)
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


def compute_ez_penalty(coords: np.ndarray, graph: MolGraph) -> float:
    return sum(
        (
            _wrap(
                dihedral(coords, s.ligand_a, s.anchor_a, s.anchor_b, s.ligand_b)
                - (0.0 if s.kind == "cis" else math.pi)
            )
            / math.pi
        )
        ** 2
        for s in graph.ez
    )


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
        """Proper 180 deg rotation (det=+1) swapping two branches while preserving inner chiralities."""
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
    """Fix inverted tetrahedral stereocenters; return True if substituent inversion occurred."""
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


__all__ = [
    "MAX_EZ_PENALTY",
    "compute_ez_penalty",
    "count_chiral_violations",
    "dihedral",
    "enforce_ez",
    "expand_ez_lookup",
    "fix_chirality",
    "pack_fragments_along_x",
    "rotate_atoms",
    "separate_clashes",
    "signed_tetrahedral_volume",
    "split_bond_side",
]

"""Atom correspondence between reactant and product graphs."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
from ase import Atoms
from scipy.optimize import linear_sum_assignment

from famex.core.charge_spin import extract_charge_spin_from_atoms
from famex.io.geometry import Geometry
from famex.io.reaction_assemble import formula, get_atom_map, get_bonds
from famex.utils.hessian_ops import bond_key
from famex.utils.kabsch import kabsch_transform, proper_rotation_about_origin
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_MAP_NODE_BUDGET = 250_000


class _MappingBudgetExceededError(RuntimeError):
    """Internal signal when heavy-atom backtracking reaches ``_MAP_NODE_BUDGET``."""


def hydrogen_counts(symbols: Sequence[str], bonds: Sequence[tuple[int, int]]) -> list[int]:
    """Count bonded hydrogens for each atom (0 for H itself)."""
    counts = [0] * len(symbols)
    for i, j in bonds:
        if symbols[i] != "H" and symbols[j] == "H":
            counts[i] += 1
        elif symbols[j] != "H" and symbols[i] == "H":
            counts[j] += 1
    return counts


def conserved_bonds(
    mapping: Sequence[int],
    reactant_bonds: Sequence[tuple[int, int]],
    product_bond_set: set[tuple[int, int]],
) -> int:
    count = 0
    for i, j in reactant_bonds:
        if bond_key(mapping[i], mapping[j]) in product_bond_set:
            count += 1
    return count


def bond_changes(
    mapping: Sequence[int],
    reactant_bonds: Sequence[tuple[int, int]],
    product_bonds: Sequence[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``(formed, broken)`` bonds in reactant-index space."""
    mapped_r = {bond_key(mapping[i], mapping[j]) for i, j in reactant_bonds}
    p_set = {bond_key(i, j) for i, j in product_bonds}
    inv = [0] * len(mapping)
    for r_idx, p_idx in enumerate(mapping):
        inv[p_idx] = r_idx
    formed = sorted(bond_key(inv[i], inv[j]) for i, j in p_set - mapped_r)
    broken = sorted(
        bond_key(i, j) for i, j in reactant_bonds if bond_key(mapping[i], mapping[j]) not in p_set
    )
    return formed, broken


def connected_components(n: int, bonds: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Return connected components of an undirected bond graph on ``n`` atoms."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in bonds:
        ra, rb = find(i), find(j)
        if ra != rb:
            parent[rb] = ra
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return [sorted(vals) for vals in groups.values()]


def conserved_components(
    n: int,
    mapping: Sequence[int],
    reactant_bonds: Sequence[tuple[int, int]],
    product_bonds: Sequence[tuple[int, int]],
    *,
    atom_indices: Sequence[int] | None = None,
) -> list[list[int]]:
    """Components of bonds present on both sides after ``mapping`` (reactant indices)."""
    if n == 0:
        return []
    allowed = set(range(n) if atom_indices is None else atom_indices)
    if not allowed:
        return []
    p_set = {bond_key(i, j) for i, j in product_bonds}
    conserved = [
        bond_key(i, j)
        for i, j in reactant_bonds
        if i in allowed
        and j in allowed
        and mapping[i] >= 0
        and mapping[j] >= 0
        and bond_key(mapping[i], mapping[j]) in p_set
    ]
    if atom_indices is None:
        return connected_components(n, conserved)
    ordered = sorted(allowed)
    local_of = {idx: local for local, idx in enumerate(ordered)}
    local_bonds = [(local_of[i], local_of[j]) for i, j in conserved]
    return [[ordered[i] for i in comp] for comp in connected_components(len(ordered), local_bonds)]


def subfragment_rmsd(
    mapping: Sequence[int],
    reactant_bonds: Sequence[tuple[int, int]],
    product_bonds: Sequence[tuple[int, int]],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    *,
    atom_indices: Sequence[int] | None = None,
) -> float:
    """Atom-weighted RMSD after Kabsch of each conserved subfragment."""
    components = conserved_components(
        len(mapping), mapping, reactant_bonds, product_bonds, atom_indices=atom_indices
    )
    sq_sum = 0.0
    count = 0
    for comp in components:
        _, _, rmsd = kabsch_transform(
            r_pos[np.asarray(comp, dtype=int)],
            p_pos[np.asarray([mapping[i] for i in comp], dtype=int)],
        )
        sq_sum += float(rmsd) * float(rmsd) * len(comp)
        count += len(comp)
    return float(np.sqrt(sq_sum / count)) if count else 0.0


def _aligned_product_positions_per_component(
    mapping: Sequence[int],
    r_symbols: Sequence[str],
    r_bonds: Sequence[tuple[int, int]],
    p_bonds: Sequence[tuple[int, int]],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
) -> np.ndarray:
    """Align product coordinates onto reactant per conserved heavy component.

    Aligning each conserved heavy subfragment independently (together with its
    attached product hydrogens) prevents global multi-fragment Kabsch rotations
    from inverting local tetrahedral ``CH2`` frames when fragments rotate relative
    to one another.
    """
    n = len(r_symbols)
    heavy_r = [i for i, sym in enumerate(r_symbols) if sym != "H" and mapping[i] >= 0]
    if not heavy_r:
        return np.asarray(p_pos, dtype=float, copy=True)

    # Global Kabsch fallback for atoms without a conserved multi-heavy component
    glob_rot, glob_trans, _ = kabsch_transform(
        r_pos[heavy_r],
        p_pos[[mapping[i] for i in heavy_r]],
    )
    aligned = np.asarray(p_pos, dtype=float) @ glob_rot + glob_trans

    p_neigh: list[list[int]] = [[] for _ in range(n)]
    for i, j in p_bonds:
        p_neigh[i].append(j)
        p_neigh[j].append(i)

    r_neigh: list[list[int]] = [[] for _ in range(n)]
    for i, j in r_bonds:
        r_neigh[i].append(j)
        r_neigh[j].append(i)

    heavy_comps = conserved_components(n, mapping, r_bonds, p_bonds, atom_indices=heavy_r)
    for comp in heavy_comps:
        p_heavy = [mapping[i] for i in comp]
        # Collect product atoms belonging to this heavy component (the heavy atoms + attached Hs)
        affected_p: set[int] = set(p_heavy)
        for ph in p_heavy:
            for nb in p_neigh[ph]:
                if nb not in affected_p and all(mapping[r_i] != nb for r_i in heavy_r):
                    affected_p.add(nb)
        affected_idx = sorted(affected_p)

        if len(comp) >= 3:
            rot, trans, _ = kabsch_transform(
                r_pos[np.asarray(comp, dtype=int)],
                p_pos[np.asarray(p_heavy, dtype=int)],
            )
            aligned[affected_idx] = p_pos[affected_idx] @ rot + trans
        elif len(comp) == 2:
            # Align the 2-heavy-atom bond vector and any conserved heavy neighbors if present,
            # otherwise align the bond vector with proper SO(3) rotation about midpoint.
            r_mid = 0.5 * (r_pos[comp[0]] + r_pos[comp[1]])
            p_mid = 0.5 * (p_pos[p_heavy[0]] + p_pos[p_heavy[1]])
            rot = proper_rotation_about_origin(
                r_pos[np.asarray(comp, dtype=int)] - r_mid,
                p_pos[np.asarray(p_heavy, dtype=int)] - p_mid,
            )
            aligned[affected_idx] = (p_pos[affected_idx] - p_mid) @ rot + r_mid
        elif len(comp) == 1:
            r_anchor = comp[0]
            p_anchor = p_heavy[0]
            aligned[affected_idx] = (p_pos[affected_idx] - p_pos[p_anchor]) @ glob_rot + r_pos[
                r_anchor
            ]

    return np.asarray(aligned, dtype=float)


def _pair_by_distance(
    r_idxs: Sequence[int],
    p_idxs: Sequence[int],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    mapping: list[int],
    used_p: set[int],
) -> None:
    if not r_idxs or not p_idxs:
        return
    r_list = list(r_idxs)
    p_list = list(p_idxs)
    r_coords = r_pos[r_list]
    p_coords = p_pos[p_list]
    cost = np.linalg.norm(r_coords[:, None, :] - p_coords[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    for row, col in zip(row_ind, col_ind, strict=True):
        r_idx = r_list[int(row)]
        p_idx = p_list[int(col)]
        mapping[r_idx] = p_idx
        used_p.add(p_idx)


def assign_hydrogens(
    mapping: list[int],
    used_p: set[int],
    r_symbols: list[str],
    p_symbols: list[str],
    r_bonds: Sequence[tuple[int, int]],
    p_bonds: Sequence[tuple[int, int]],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
) -> None:
    """Fill unmapped hydrogens by shared heavy parent, then element-grouped distance."""
    n = len(r_symbols)
    r_neigh: list[list[int]] = [[] for _ in range(n)]
    for i, j in r_bonds:
        r_neigh[i].append(j)
        r_neigh[j].append(i)
    p_neigh: list[list[int]] = [[] for _ in range(n)]
    for i, j in p_bonds:
        p_neigh[i].append(j)
        p_neigh[j].append(i)

    unmapped_r = [i for i in range(n) if mapping[i] < 0]
    unmapped_p = [i for i in range(n) if i not in used_p]
    if Counter(r_symbols[i] for i in unmapped_r) != Counter(p_symbols[i] for i in unmapped_p):
        raise ValueError("Hydrogen counts do not match after heavy-atom mapping")

    r_parent: dict[int, int | None] = {}
    p_parent: dict[int, int | None] = {}
    for r_idx in unmapped_r:
        parent = None
        if r_symbols[r_idx] == "H":
            heavies = [nb for nb in r_neigh[r_idx] if r_symbols[nb] != "H" and mapping[nb] >= 0]
            if len(heavies) == 1:
                parent = mapping[heavies[0]]
        r_parent[r_idx] = parent
    for p_idx in unmapped_p:
        parent = None
        if p_symbols[p_idx] == "H":
            heavies = [nb for nb in p_neigh[p_idx] if p_symbols[nb] != "H" and nb in used_p]
            if len(heavies) == 1:
                parent = heavies[0]
        p_parent[p_idx] = parent

    r_by_parent: dict[tuple[str, int], list[int]] = defaultdict(list)
    p_by_parent: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r_idx, parent in r_parent.items():
        if parent is not None:
            r_by_parent[(r_symbols[r_idx], parent)].append(r_idx)
    for p_idx, parent in p_parent.items():
        if parent is not None:
            p_by_parent[(p_symbols[p_idx], parent)].append(p_idx)

    leftover_r: list[int] = []
    leftover_p: list[int] = []
    shared_parents = set(r_by_parent) & set(p_by_parent)
    for key in sorted(shared_parents, key=lambda item: (item[0], item[1])):
        r_idxs = r_by_parent[key]
        p_idxs = p_by_parent[key]
        _pair_by_distance(r_idxs, p_idxs, r_pos, p_pos, mapping, used_p)
        leftover_r.extend(i for i in r_idxs if mapping[i] < 0)
        leftover_p.extend(j for j in p_idxs if j not in used_p)

    for key, r_idxs in r_by_parent.items():
        if key not in shared_parents:
            leftover_r.extend(r_idxs)
    for key, p_idxs in p_by_parent.items():
        if key not in shared_parents:
            leftover_p.extend(p_idxs)

    leftover_r.extend(r_idx for r_idx, parent in r_parent.items() if parent is None)
    leftover_p.extend(p_idx for p_idx, parent in p_parent.items() if parent is None)

    leftover_r = [i for i in leftover_r if mapping[i] < 0]
    leftover_p = [i for i in leftover_p if i not in used_p]
    if Counter(r_symbols[i] for i in leftover_r) != Counter(p_symbols[i] for i in leftover_p):
        raise ValueError(
            "Cannot finish hydrogen assignment: leftover element counts differ "
            f"({formula([r_symbols[i] for i in leftover_r])} vs "
            f"{formula([p_symbols[i] for i in leftover_p])})"
        )
    if leftover_r:
        r_by_el: dict[str, list[int]] = defaultdict(list)
        p_by_el: dict[str, list[int]] = defaultdict(list)
        for i in leftover_r:
            r_by_el[r_symbols[i]].append(i)
        for j in leftover_p:
            p_by_el[p_symbols[j]].append(j)
        for el in sorted(r_by_el):
            _pair_by_distance(r_by_el[el], p_by_el[el], r_pos, p_pos, mapping, used_p)


def mapping_from_atom_maps(
    reactant: Atoms,
    product: Atoms,
    r_map: list[int | None],
    p_map: list[int | None],
    r_bonds: Sequence[tuple[int, int]],
    p_bonds: Sequence[tuple[int, int]],
) -> list[int]:
    r_symbols = list(reactant.get_chemical_symbols())
    p_symbols = list(product.get_chemical_symbols())
    n = len(r_symbols)

    if len([x for x in r_map if x is not None]) != len({x for x in r_map if x is not None}):
        raise ValueError("Duplicate atom-map numbers on the reactant")
    if len([x for x in p_map if x is not None]) != len({x for x in p_map if x is not None}):
        raise ValueError("Duplicate atom-map numbers on the product")

    r_labeled = {num: i for i, num in enumerate(r_map) if num is not None}
    p_labeled = {num: i for i, num in enumerate(p_map) if num is not None}
    if set(r_labeled) != set(p_labeled):
        only_r = sorted(set(r_labeled) - set(p_labeled))
        only_p = sorted(set(p_labeled) - set(r_labeled))
        raise ValueError(
            f"Atom-map id sets differ between reactant {sorted(r_labeled)} and "
            f"product {sorted(p_labeled)} (only on reactant {only_r}, only on product {only_p})"
        )
    if not r_labeled:
        raise ValueError(
            "Partial atom maps are not supported; map numbers were empty on both sides"
        )

    mapping = [-1] * n
    used_p: set[int] = set()
    for num, r_idx in r_labeled.items():
        p_idx = p_labeled[num]
        if r_symbols[r_idx] != p_symbols[p_idx]:
            raise ValueError(f"Atom-map :{num} maps {r_symbols[r_idx]} to {p_symbols[p_idx]}")
        mapping[r_idx] = p_idx
        used_p.add(p_idx)

    unmapped_r = [i for i in range(n) if mapping[i] < 0]
    unmapped_p = [i for i in range(n) if i not in used_p]
    if any(r_symbols[i] != "H" for i in unmapped_r) or any(p_symbols[i] != "H" for i in unmapped_p):
        raise ValueError(
            "Partial atom maps are not supported; every non-hydrogen atom needs a map number"
        )
    if Counter(r_symbols[i] for i in unmapped_r) != Counter(p_symbols[i] for i in unmapped_p):
        raise ValueError(
            "Unmapped atoms have different element counts after applying atom-map numbers"
        )

    r_pos = np.asarray(reactant.get_positions(), dtype=float)
    p_pos = np.asarray(product.get_positions(), dtype=float)
    aligned_p = _aligned_product_positions_per_component(
        mapping, r_symbols, r_bonds, p_bonds, r_pos, p_pos
    )
    assign_hydrogens(
        mapping,
        used_p,
        r_symbols,
        p_symbols,
        r_bonds,
        p_bonds,
        r_pos,
        aligned_p,
    )
    if any(m < 0 for m in mapping):
        raise ValueError("Incomplete atom-map assignment between reactant and product")
    return mapping


def _build_connected_heavy_order(
    heavy_r: Sequence[int],
    classes: dict[tuple[str, int], list[int]],
    heavy_bonds: Sequence[tuple[int, int]],
) -> list[int]:
    """Order heavy atoms greedily by connectivity to already-ordered atoms for early branch pruning."""
    if not heavy_r:
        return []
    key_of = {idx: key for key, vals in classes.items() for idx in vals}
    class_size = {idx: len(classes[key_of[idx]]) for idx in heavy_r}
    adj: dict[int, list[int]] = {idx: [] for idx in heavy_r}
    for u, v in heavy_bonds:
        adj[u].append(v)
        adj[v].append(u)

    remaining = set(heavy_r)
    placed_neighbors = dict.fromkeys(heavy_r, 0)
    order: list[int] = []
    while remaining:
        # Maximize already-mapped neighbors first (so edge upper-bound pruning fires immediately),
        # then minimize candidate class size, then maximize total heavy degree.
        nxt = min(
            remaining,
            key=lambda idx: (
                0 if not order or placed_neighbors[idx] > 0 else 1,
                -placed_neighbors[idx],
                class_size[idx],
                -len(adj[idx]),
                idx,
            ),
        )
        remaining.remove(nxt)
        order.append(nxt)
        for nb in adj[nxt]:
            if nb in remaining:
                placed_neighbors[nb] += 1
    return order


def solve_mapping(reactant: Atoms, product: Atoms) -> list[int]:
    """Return product indices for each reactant atom."""
    r_symbols = list(reactant.get_chemical_symbols())
    p_symbols = list(product.get_chemical_symbols())
    check_same_formula(r_symbols, p_symbols)
    n = len(r_symbols)
    if n == 0:
        return []

    r_map = get_atom_map(reactant)
    p_map = get_atom_map(product)
    r_bonds = get_bonds(reactant)
    p_bonds = get_bonds(product)
    p_bond_set = set(p_bonds)

    if r_map is not None or p_map is not None:
        if r_map is None or p_map is None:
            raise ValueError(
                "Atom-map numbers must be present on both reactant and product when used"
            )
        return mapping_from_atom_maps(reactant, product, r_map, p_map, r_bonds, p_bonds)

    identity = list(range(n))
    r_hcounts = hydrogen_counts(r_symbols, r_bonds)
    p_hcounts = hydrogen_counts(p_symbols, p_bonds)
    r_pos = np.asarray(reactant.get_positions(), dtype=float)
    p_pos = np.asarray(product.get_positions(), dtype=float)
    heavy_r = [i for i, sym in enumerate(r_symbols) if sym != "H"]
    heavy_p = [i for i, sym in enumerate(p_symbols) if sym != "H"]
    heavy_fit = heavy_r or None

    def frag_rmsd(perm: Sequence[int]) -> float:
        return subfragment_rmsd(perm, r_bonds, p_bonds, r_pos, p_pos, atom_indices=heavy_fit)

    if r_symbols == p_symbols:
        identity_score = conserved_bonds(identity, r_bonds, p_bond_set)
        identity_hmatch = sum(1 for i in range(n) if r_hcounts[i] == p_hcounts[i])
        identity_rmsd = frag_rmsd(identity)
    else:
        identity_score = -1
        identity_hmatch = -1
        identity_rmsd = float("inf")

    heavy_r_set = set(heavy_r)
    heavy_p_set = set(heavy_p)
    heavy_bonds = [(i, j) for i, j in r_bonds if i in heavy_r_set and j in heavy_r_set]
    heavy_p_bond_set = {bond_key(i, j) for i, j in p_bonds if i in heavy_p_set and j in heavy_p_set}
    max_possible_heavy = min(len(heavy_bonds), len(heavy_p_bond_set))

    best_heavy: list[int] | None = None
    best_score = -1
    best_hmatch = -1
    best_rmsd = float("inf")
    nodes = 0
    mapping = [-1] * n
    used = [False] * n

    def _run_heavy_search(
        classes: dict[tuple[str, int], list[int]],
        p_classes: dict[tuple[str, int], list[int]],
    ) -> None:
        nonlocal best_heavy, best_score, best_hmatch, best_rmsd, nodes

        r_order = _build_connected_heavy_order(heavy_r, classes, heavy_bonds)
        n_heavy = len(r_order)
        if n_heavy == 0:
            best_heavy = []
            best_score = 0
            best_hmatch = 0
            best_rmsd = 0.0
            return

        pos_in_order = {r_idx: depth for depth, r_idx in enumerate(r_order)}
        key_of = {idx: key for key, vals in classes.items() for idx in vals}
        candidates_for = [list(p_classes[key_of[r_idx]]) for r_idx in r_order]

        prev_neighbors: list[list[int]] = [[] for _ in range(n_heavy)]
        for i, j in heavy_bonds:
            di, dj = pos_in_order[i], pos_in_order[j]
            if di < dj:
                prev_neighbors[dj].append(i)
            else:
                prev_neighbors[di].append(j)

        rem_bonds = [0] * (n_heavy + 1)
        for depth in range(n_heavy - 1, -1, -1):
            rem_bonds[depth] = rem_bonds[depth + 1] + len(prev_neighbors[depth])

        def consider_heavy(score: int, hmatch: int) -> None:
            nonlocal best_heavy, best_score, best_hmatch, best_rmsd
            if score < best_score:
                return
            if score == best_score and hmatch < best_hmatch:
                return
            heavy_map = [mapping[i] for i in heavy_r]
            rmsd = frag_rmsd(mapping)
            better = (
                score > best_score
                or hmatch > best_hmatch
                or rmsd < best_rmsd - 1e-9
                or (
                    abs(rmsd - best_rmsd) <= 1e-9
                    and (best_heavy is None or tuple(heavy_map) < tuple(best_heavy))
                )
            )
            if better:
                best_score = score
                best_hmatch = hmatch
                best_rmsd = rmsd
                best_heavy = heavy_map

        # Iterative explicit-stack DFS prevents RecursionError on large systems
        for i in heavy_r:
            mapping[i] = -1
        for i in range(n):
            used[i] = False

        # Stack frames: (depth, cand_idx, cur_score, cur_hmatch, assigned_p)
        stack: list[list[int]] = [[0, 0, 0, 0, -1]]
        try:
            while stack:
                frame = stack[-1]
                depth, cand_pos, cur_score, cur_hmatch, prev_assigned = frame
                if prev_assigned >= 0:
                    mapping[r_order[depth]] = -1
                    used[prev_assigned] = False
                    frame[4] = -1

                cands = candidates_for[depth]
                if cand_pos == 0:
                    nodes += 1
                    if nodes > _MAP_NODE_BUDGET:
                        raise _MappingBudgetExceededError

                advanced = False
                r_idx = r_order[depth]
                prev_nbs = prev_neighbors[depth]
                rem_after = rem_bonds[depth + 1]
                rem_heavy_after = n_heavy - (depth + 1)
                r_h = r_hcounts[r_idx]

                while cand_pos < len(cands):
                    p_idx = cands[cand_pos]
                    cand_pos += 1
                    if used[p_idx]:
                        continue
                    added = 0
                    for nb in prev_nbs:
                        if bond_key(p_idx, mapping[nb]) in heavy_p_bond_set:
                            added += 1
                    next_score = cur_score + added
                    upper_score = min(next_score + rem_after, max_possible_heavy)
                    if upper_score < best_score:
                        continue
                    next_hmatch = cur_hmatch + (1 if r_h == p_hcounts[p_idx] else 0)
                    if upper_score == best_score and next_hmatch + rem_heavy_after < best_hmatch:
                        continue

                    frame[1] = cand_pos
                    used[p_idx] = True
                    mapping[r_idx] = p_idx
                    if depth + 1 == n_heavy:
                        nodes += 1
                        if nodes > _MAP_NODE_BUDGET:
                            mapping[r_idx] = -1
                            used[p_idx] = False
                            raise _MappingBudgetExceededError
                        consider_heavy(next_score, next_hmatch)
                        mapping[r_idx] = -1
                        used[p_idx] = False
                    else:
                        frame[4] = p_idx
                        stack.append([depth + 1, 0, next_score, next_hmatch, -1])
                        advanced = True
                        break

                if not advanced:
                    stack.pop()
        finally:
            for i in heavy_r:
                mapping[i] = -1
            for i in range(n):
                used[i] = False

    h_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
    h_p_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i in heavy_r:
        h_classes[(r_symbols[i], r_hcounts[i])].append(i)
    for i in heavy_p:
        h_p_classes[(p_symbols[i], p_hcounts[i])].append(i)
    h_classes_match = set(h_classes) == set(h_p_classes) and all(
        len(h_classes[key]) == len(h_p_classes[key]) for key in h_classes
    )

    budget_msg = (
        "Atom mapping search exceeded its budget; add OpenSMILES atom-map "
        "numbers like [C:1] to disambiguate the correspondence"
    )

    if h_classes_match:
        nodes = 0
        try:
            _run_heavy_search(h_classes, h_p_classes)
        except _MappingBudgetExceededError as exc:
            if best_heavy is None:
                raise ValueError(budget_msg) from exc
            logger.debug("Hydrogen-count heavy mapping truncated at budget; keeping incumbent")

    if not h_classes_match or best_score < max_possible_heavy:
        nodes = 0
        el_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
        el_p_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i in heavy_r:
            el_classes[(r_symbols[i], -1)].append(i)
        for i in heavy_p:
            el_p_classes[(p_symbols[i], -1)].append(i)
        try:
            _run_heavy_search(el_classes, el_p_classes)
        except _MappingBudgetExceededError as exc:
            if best_heavy is None:
                raise ValueError(budget_msg) from exc
            logger.debug(
                "Element-only fallback mapping truncated at budget; keeping incumbent mapping"
            )

    if best_heavy is None:
        raise ValueError("Could not find an atom mapping between reactant and product")

    for r_idx, p_idx in zip(heavy_r, best_heavy, strict=True):
        mapping[r_idx] = p_idx
    used_p = set(best_heavy)
    aligned_p = _aligned_product_positions_per_component(
        mapping, r_symbols, r_bonds, p_bonds, r_pos, p_pos
    )
    assign_hydrogens(mapping, used_p, r_symbols, p_symbols, r_bonds, p_bonds, r_pos, aligned_p)
    complete = list(mapping)
    if any(m < 0 for m in complete):
        raise ValueError("Could not finish hydrogen assignment in the atom map")

    complete_score = conserved_bonds(complete, r_bonds, p_bond_set)
    complete_hmatch = sum(1 for i in range(n) if r_hcounts[i] == p_hcounts[complete[i]])
    complete_rmsd = frag_rmsd(complete)
    if identity_score >= 0 and (
        identity_score > complete_score
        or (identity_score == complete_score and identity_hmatch > complete_hmatch)
        or (
            identity_score == complete_score
            and identity_hmatch == complete_hmatch
            and identity_rmsd <= complete_rmsd + 1e-9
        )
    ):
        return identity
    return complete


def check_same_formula(
    left_symbols: Sequence[str],
    right_symbols: Sequence[str],
    *,
    left_label: str = "reactant",
    right_label: str = "product",
) -> None:
    """Raise ``ValueError`` when the two symbol multisets differ."""
    if Counter(left_symbols) != Counter(right_symbols):
        raise ValueError(
            f"Atom formulas do not match: {left_label} {formula(list(left_symbols))} vs "
            f"{right_label} {formula(list(right_symbols))}"
        )


def permute_atoms(atoms: Atoms, product_indices_for_reactant: Sequence[int]) -> Atoms:
    """Reorder ``atoms`` so index ``i`` comes from ``product_indices_for_reactant[i]``."""
    charge, spin, c_present, s_present = extract_charge_spin_from_atoms(atoms, return_presence=True)
    base = (
        atoms.copy()
        if isinstance(atoms, Geometry)
        else Geometry(
            ase_atoms=atoms,
            charge=charge if c_present else None,
            mult=spin if s_present else None,
        )
    )
    if c_present:
        base.charge = charge
        base.info["charge"] = charge
    if s_present:
        base.mult = spin
        base.info["spin"] = spin
    base.info["bonds"] = [list(pair) for pair in get_bonds(atoms)]
    old_map = get_atom_map(atoms)
    if old_map is not None:
        base.info["atom_map"] = old_map
    return base.reorder_atoms(product_indices_for_reactant)

"""Atom correspondence between reactant and product graphs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from ase import Atoms
from scipy.optimize import linear_sum_assignment

from famex.io.geometry import Geometry, serialize_bonds
from famex.io.reaction import formula, get_atom_map, get_bonds
from famex.utils.kabsch import AXIS_NORM_TOL, align_rigid_with_roll, kabsch_transform
from famex.utils.logging import get_famex_logger
from famex.utils.validation import bond_key, validate_unique_index_list

logger = get_famex_logger(__name__)

_MAP_NODE_BUDGET = 250_000
_MIN_ROLL_LEVERAGE_ANG = 0.1
_RMSD_TIE_TOL = 1e-9


def adjacency_lists(n: int, bonds: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Build undirected adjacency lists for ``n`` atoms from ``bonds``."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    return adj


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
    """Count reactant bonds whose mapped endpoints are also bonded in the product."""
    return sum(1 for i, j in reactant_bonds if bond_key(mapping[i], mapping[j]) in product_bond_set)


def _rmsd_tie_break_better(
    cand: float, best: float, *, tol: float = _RMSD_TIE_TOL
) -> tuple[bool, bool]:
    """Return ``(strictly_better, tied)`` treating NaN as no geometric evidence."""
    cand_nan, best_nan = math.isnan(cand), math.isnan(best)
    if cand_nan and best_nan:
        return False, True
    if cand_nan:
        return False, False
    if best_nan:
        return True, False
    if cand < best - tol:
        return True, False
    return False, abs(cand - best) <= tol


def _rmsd_not_worse(lhs: float, rhs: float, *, tol: float = _RMSD_TIE_TOL) -> bool:
    """Return True when ``lhs`` is at least as good as ``rhs`` (NaN = no evidence)."""
    lhs_nan, rhs_nan = math.isnan(lhs), math.isnan(rhs)
    if lhs_nan and rhs_nan:
        return True
    if lhs_nan:
        return False
    if rhs_nan:
        return True
    return lhs <= rhs + tol


def bond_changes(
    mapping: Sequence[int],
    reactant_bonds: Sequence[tuple[int, int]],
    product_bonds: Sequence[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``(formed, broken)`` bonds in reactant-index space."""
    perm = validate_unique_index_list(mapping, len(mapping), name="mapping", allow_empty=True)
    n = len(perm)
    for label, bonds in (("reactant_bonds", reactant_bonds), ("product_bonds", product_bonds)):
        for i, j in bonds:
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError(f"Bond {(i, j)!r} in {label} has atom index outside 0..{n - 1}")
    inv = [0] * n
    for r_idx, p_idx in enumerate(perm):
        inv[p_idx] = r_idx
    r_set = {bond_key(i, j) for i, j in reactant_bonds}
    mapped_r = {bond_key(perm[i], perm[j]) for i, j in r_set}
    p_set = {bond_key(i, j) for i, j in product_bonds}
    formed = sorted(bond_key(inv[i], inv[j]) for i, j in p_set - mapped_r)
    broken = sorted(bond_key(i, j) for i, j in r_set if bond_key(perm[i], perm[j]) not in p_set)
    return formed, broken


def connected_components(n: int, bonds: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Return connected components of an undirected bond graph on ``n`` atoms."""
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in bonds:
        ra, rb = _find(i), _find(j)
        if ra != rb:
            parent[rb] = ra
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[_find(idx)].append(idx)
    return [sorted(vals) for vals in groups.values()]


def conserved_components(
    n: int,
    mapping: Sequence[int],
    reactant_bonds: Sequence[tuple[int, int]],
    product_bonds: Sequence[tuple[int, int]],
    *,
    atom_indices: Sequence[int] | None = None,
    product_bond_set: set[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """Components of bonds present on both sides after ``mapping`` (reactant indices)."""
    if n == 0:
        return []
    allowed = set(range(n) if atom_indices is None else atom_indices)
    if not allowed:
        return []
    p_set = (
        product_bond_set
        if product_bond_set is not None
        else {bond_key(i, j) for i, j in product_bonds}
    )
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
    product_bond_set: set[tuple[int, int]] | None = None,
) -> float:
    """Atom-weighted RMSD after Kabsch of each conserved subfragment."""
    components = conserved_components(
        len(mapping),
        mapping,
        reactant_bonds,
        product_bonds,
        atom_indices=atom_indices,
        product_bond_set=product_bond_set,
    )
    sq_sum = 0.0
    count = 0
    n_p = len(p_pos)
    for comp in components:
        mapped_comp = [mapping[i] for i in comp]
        if any(idx < 0 or idx >= n_p for idx in mapped_comp):
            raise ValueError(
                f"subfragment_rmsd received unmapped or out-of-range product index in {mapped_comp!r}"
            )
        _, _, rmsd = kabsch_transform(
            r_pos[np.asarray(comp, dtype=int)],
            p_pos[np.asarray(mapped_comp, dtype=int)],
        )
        sq_sum += float(rmsd) * float(rmsd) * len(comp)
        count += len(comp)
    return float(np.sqrt(sq_sum / count)) if count else float("nan")


def _aligned_product_positions_per_component(
    mapping: Sequence[int],
    r_symbols: Sequence[str],
    p_symbols: Sequence[str],
    r_bonds: Sequence[tuple[int, int]],
    p_bonds: Sequence[tuple[int, int]],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
) -> np.ndarray:
    """Align product coordinates onto reactant per conserved heavy component."""
    n = len(r_symbols)
    heavy_r = [i for i, sym in enumerate(r_symbols) if sym != "H" and mapping[i] >= 0]
    if not heavy_r:
        rot, trans, _ = kabsch_transform(r_pos, p_pos)
        return np.asarray(np.asarray(p_pos, dtype=float) @ rot + trans, dtype=float)

    glob_rot, glob_trans, _ = kabsch_transform(
        r_pos[heavy_r],
        p_pos[[mapping[i] for i in heavy_r]],
    )
    aligned = np.asarray(p_pos, dtype=float) @ glob_rot + glob_trans
    p_neigh = adjacency_lists(n, p_bonds)
    r_neigh = adjacency_lists(n, r_bonds)
    p_heavy_set = {mapping[r_i] for r_i in heavy_r}

    for comp in conserved_components(n, mapping, r_bonds, p_bonds, atom_indices=heavy_r):
        p_heavy = [mapping[i] for i in comp]
        affected_p = set(p_heavy)
        for ph in p_heavy:
            affected_p.update(
                nb for nb in p_neigh[ph] if nb not in p_heavy_set and p_symbols[nb] == "H"
            )
        affected_idx = sorted(affected_p)

        if len(comp) >= 3:
            aligned[affected_idx] = align_rigid_with_roll(
                r_pos[comp], p_pos[p_heavy], p_pos[affected_idx]
            )
        elif len(comp) == 2:
            axis = r_pos[comp[1]] - r_pos[comp[0]]
            axis_norm = float(np.linalg.norm(axis))
            ref_aux: np.ndarray | None = None
            mov_aux: np.ndarray | None = None
            if axis_norm > AXIS_NORM_TOL:
                u = axis / axis_norm
                rot_init, _, _ = kabsch_transform(r_pos[comp], p_pos[p_heavy])
                pair_hs = sorted(
                    (
                        (
                            r_a,
                            p_a,
                            [nb for nb in r_neigh[r_a] if r_symbols[nb] == "H"],
                            [nb for nb in p_neigh[p_a] if p_symbols[nb] == "H"],
                        )
                        for r_a, p_a in zip(comp, p_heavy, strict=True)
                    ),
                    key=lambda item: 0 if len(item[2]) == len(item[3]) else 1,
                )
                best_leverage = _MIN_ROLL_LEVERAGE_ANG
                for r_a, p_a, r_hs, p_hs in pair_hs:
                    if not (r_hs and p_hs):
                        continue
                    r_mean = r_pos[r_hs].mean(axis=0)
                    p_mean = p_pos[p_hs].mean(axis=0)
                    r_v = r_mean - r_pos[r_a]
                    p_v = (p_mean - p_pos[p_a]) @ rot_init
                    r_perp = r_v - float(np.dot(r_v, u)) * u
                    p_perp = p_v - float(np.dot(p_v, u)) * u
                    leverage = min(float(np.linalg.norm(r_perp)), float(np.linalg.norm(p_perp)))
                    if leverage > best_leverage:
                        best_leverage = leverage
                        ref_aux = r_mean[None, :]
                        mov_aux = p_mean[None, :]
            aligned[affected_idx] = align_rigid_with_roll(
                r_pos[comp],
                p_pos[p_heavy],
                p_pos[affected_idx],
                ref_aux=ref_aux,
                mov_aux=mov_aux,
            )
        elif len(comp) == 1:
            aligned[affected_idx] = (p_pos[affected_idx] - p_pos[p_heavy[0]]) @ glob_rot + r_pos[
                comp[0]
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
    r_list, p_list = list(r_idxs), list(p_idxs)
    cost = np.linalg.norm(r_pos[r_list][:, None, :] - p_pos[p_list][None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    for row, col in zip(row_ind, col_ind, strict=True):
        r_idx, p_idx = r_list[int(row)], p_list[int(col)]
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
    r_neigh = adjacency_lists(n, r_bonds)
    p_neigh = adjacency_lists(n, p_bonds)

    unmapped_r = [i for i in range(n) if mapping[i] < 0]
    unmapped_p = [i for i in range(n) if i not in used_p]
    if Counter(r_symbols[i] for i in unmapped_r) != Counter(p_symbols[i] for i in unmapped_p):
        raise ValueError("Hydrogen counts do not match after heavy-atom mapping")

    r_by_parent: dict[int, list[int]] = defaultdict(list)
    p_by_parent: dict[int, list[int]] = defaultdict(list)
    for r_idx in unmapped_r:
        if r_symbols[r_idx] == "H":
            heavies = [nb for nb in r_neigh[r_idx] if r_symbols[nb] != "H" and mapping[nb] >= 0]
            if len(heavies) == 1:
                r_by_parent[mapping[heavies[0]]].append(r_idx)
    for p_idx in unmapped_p:
        if p_symbols[p_idx] == "H":
            heavies = [nb for nb in p_neigh[p_idx] if p_symbols[nb] != "H" and nb in used_p]
            if len(heavies) == 1:
                p_by_parent[heavies[0]].append(p_idx)

    for key in sorted(set(r_by_parent) & set(p_by_parent)):
        _pair_by_distance(r_by_parent[key], p_by_parent[key], r_pos, p_pos, mapping, used_p)

    leftover_r = [i for i in unmapped_r if mapping[i] < 0]
    leftover_p = [j for j in unmapped_p if j not in used_p]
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
    """Build atom correspondence directly from explicit OpenSMILES atom-map numbers."""
    r_symbols = list(reactant.get_chemical_symbols())
    p_symbols = list(product.get_chemical_symbols())
    check_same_formula(r_symbols, p_symbols)
    n = len(r_symbols)
    if len(r_map) != n or len(p_map) != n:
        raise ValueError(
            f"Atom-map lengths ({len(r_map)}, {len(p_map)}) must match atom count ({n})"
        )

    for side_name, side_map in (("reactant", r_map), ("product", p_map)):
        nums = [x for x in side_map if x is not None]
        if len(nums) != len(set(nums)):
            raise ValueError(f"Duplicate atom-map numbers on the {side_name}")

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

    r_pos = np.asarray(reactant.get_positions(), dtype=float)
    p_pos = np.asarray(product.get_positions(), dtype=float)
    aligned_p = _aligned_product_positions_per_component(
        mapping, r_symbols, p_symbols, r_bonds, p_bonds, r_pos, p_pos
    )
    assign_hydrogens(mapping, used_p, r_symbols, p_symbols, r_bonds, p_bonds, r_pos, aligned_p)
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


def _search_heavy_atom_mapping(
    *,
    n: int,
    heavy_r: Sequence[int],
    heavy_bonds: Sequence[tuple[int, int]],
    heavy_p_bond_set: set[tuple[int, int]],
    max_possible_heavy: int,
    r_hcounts: Sequence[int],
    p_hcounts: Sequence[int],
    classes: dict[tuple[str, int], list[int]],
    p_classes: dict[tuple[str, int], list[int]],
    frag_rmsd: Callable[[Sequence[int]], float],
    incumbent: tuple[list[int] | None, int, int, float | None],
) -> tuple[list[int] | None, int, int, float | None, bool]:
    """Run branch-and-bound DFS over heavy-atom bijections."""
    best_heavy, best_score, best_hmatch, best_rmsd = incumbent
    r_order = _build_connected_heavy_order(heavy_r, classes, heavy_bonds)
    n_heavy = len(r_order)
    if n_heavy == 0:
        return [], 0, 0, 0.0, False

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

    p_adj_sets: list[set[int]] = [set() for _ in range(n)]
    for pi, pj in heavy_p_bond_set:
        p_adj_sets[pi].add(pj)
        p_adj_sets[pj].add(pi)

    rem_bonds = [0] * (n_heavy + 1)
    for depth in range(n_heavy - 1, -1, -1):
        rem_bonds[depth] = rem_bonds[depth + 1] + len(prev_neighbors[depth])

    mapping = [-1] * n
    used = [False] * n
    nodes = 0
    budget_exceeded = False

    def _full_heavy_mapping(heavy_map: Sequence[int]) -> list[int]:
        full = [-1] * n
        for r_idx, p_idx in zip(heavy_r, heavy_map, strict=True):
            full[r_idx] = p_idx
        return full

    def _consider(score: int, hmatch: int) -> None:
        nonlocal best_heavy, best_score, best_hmatch, best_rmsd
        if score < best_score or (score == best_score and hmatch < best_hmatch):
            return
        heavy_map = [mapping[i] for i in heavy_r]
        if best_heavy is None or score > best_score or hmatch > best_hmatch:
            best_score, best_hmatch, best_rmsd, best_heavy = score, hmatch, None, heavy_map
            return
        if best_rmsd is None:
            best_rmsd = frag_rmsd(_full_heavy_mapping(best_heavy))
        rmsd = frag_rmsd(mapping)
        rmsd_better, rmsd_tied = _rmsd_tie_break_better(rmsd, best_rmsd)
        if rmsd_better or (rmsd_tied and tuple(heavy_map) < tuple(best_heavy)):
            best_rmsd, best_heavy = rmsd, heavy_map

    def _dfs(depth: int, cur_score: int, cur_hmatch: int) -> None:
        nonlocal nodes, budget_exceeded
        nodes += 1
        if nodes > _MAP_NODE_BUDGET:
            budget_exceeded = True
            return
        if depth == n_heavy:
            _consider(cur_score, cur_hmatch)
            return

        r_idx = r_order[depth]
        prev_nbs = prev_neighbors[depth]
        rem_after = rem_bonds[depth + 1]
        rem_heavy_after = n_heavy - (depth + 1)
        r_h = r_hcounts[r_idx]

        for p_idx in candidates_for[depth]:
            if used[p_idx]:
                continue
            p_nbs = p_adj_sets[p_idx]
            added = sum(1 for nb in prev_nbs if mapping[nb] in p_nbs)
            next_score = cur_score + added
            upper_score = min(next_score + rem_after, max_possible_heavy)
            if upper_score < best_score:
                continue
            next_hmatch = cur_hmatch + (1 if r_h == p_hcounts[p_idx] else 0)
            if upper_score == best_score and next_hmatch + rem_heavy_after < best_hmatch:
                continue

            used[p_idx] = True
            mapping[r_idx] = p_idx
            _dfs(depth + 1, next_score, next_hmatch)
            mapping[r_idx] = -1
            used[p_idx] = False
            if budget_exceeded:
                return

    _dfs(0, 0, 0)
    return best_heavy, best_score, best_hmatch, best_rmsd, budget_exceeded


def solve_mapping(reactant: Atoms, product: Atoms) -> list[int]:
    """Return product indices for each reactant atom."""
    r_symbols = list(reactant.get_chemical_symbols())
    p_symbols = list(product.get_chemical_symbols())
    check_same_formula(r_symbols, p_symbols)
    n = len(r_symbols)
    if n == 0:
        return []

    r_map, p_map = get_atom_map(reactant), get_atom_map(product)
    r_bonds, p_bonds = get_bonds(reactant), get_bonds(product)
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
    heavy_r_set, heavy_p_set = set(heavy_r), set(heavy_p)
    heavy_bonds = [(i, j) for i, j in r_bonds if i in heavy_r_set and j in heavy_r_set]
    heavy_p_bond_set = {bond_key(i, j) for i, j in p_bonds if i in heavy_p_set and j in heavy_p_set}
    heavy_fit = heavy_r or None
    frag_r_bonds = heavy_bonds if heavy_fit is not None else r_bonds
    frag_p_bond_set = heavy_p_bond_set if heavy_fit is not None else p_bond_set

    def _frag_rmsd(perm: Sequence[int]) -> float:
        return subfragment_rmsd(
            perm,
            frag_r_bonds,
            p_bonds,
            r_pos,
            p_pos,
            atom_indices=heavy_fit,
            product_bond_set=frag_p_bond_set,
        )

    if r_symbols == p_symbols:
        identity_score = conserved_bonds(identity, r_bonds, p_bond_set)
        identity_hmatch = sum(1 for i in range(n) if r_hcounts[i] == p_hcounts[i])
    else:
        identity_score, identity_hmatch = -1, -1

    max_possible_heavy = min(len(heavy_bonds), len(heavy_p_bond_set))

    best_heavy: list[int] | None = None
    best_score, best_hmatch = -1, -1
    best_rmsd: float | None = None
    budget_msg = (
        "Atom mapping search exceeded its budget; add OpenSMILES atom-map "
        "numbers like [C:1] to disambiguate the correspondence"
    )

    passes: tuple[tuple[str, Callable[[str, int], tuple[str, int]]], ...] = (
        ("Hydrogen-count heavy", lambda sym, h: (sym, h)),
        ("Element-only fallback", lambda sym, _h: (sym, -1)),
    )
    for label, key_fn in passes:
        r_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
        p_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i in heavy_r:
            r_classes[key_fn(r_symbols[i], r_hcounts[i])].append(i)
        for i in heavy_p:
            p_classes[key_fn(p_symbols[i], p_hcounts[i])].append(i)
        if set(r_classes) != set(p_classes) or any(
            len(r_classes[k]) != len(p_classes[k]) for k in r_classes
        ):
            continue
        best_heavy, best_score, best_hmatch, best_rmsd, exceeded = _search_heavy_atom_mapping(
            n=n,
            heavy_r=heavy_r,
            heavy_bonds=heavy_bonds,
            heavy_p_bond_set=heavy_p_bond_set,
            max_possible_heavy=max_possible_heavy,
            r_hcounts=r_hcounts,
            p_hcounts=p_hcounts,
            classes=r_classes,
            p_classes=p_classes,
            frag_rmsd=_frag_rmsd,
            incumbent=(best_heavy, best_score, best_hmatch, best_rmsd),
        )
        if exceeded:
            if best_heavy is None:
                raise ValueError(budget_msg)
            logger.debug("%s mapping truncated at budget; keeping incumbent", label)
        if best_score >= max_possible_heavy:
            break

    if best_heavy is None:
        raise ValueError("Could not find an atom mapping between reactant and product")

    mapping = [-1] * n
    for r_idx, p_idx in zip(heavy_r, best_heavy, strict=True):
        mapping[r_idx] = p_idx
    aligned_p = _aligned_product_positions_per_component(
        mapping, r_symbols, p_symbols, r_bonds, p_bonds, r_pos, p_pos
    )
    assign_hydrogens(
        mapping, set(best_heavy), r_symbols, p_symbols, r_bonds, p_bonds, r_pos, aligned_p
    )
    if any(m < 0 for m in mapping):
        raise ValueError("Could not finish hydrogen assignment in the atom map")

    if identity_score >= 0:
        complete_score = conserved_bonds(mapping, r_bonds, p_bond_set)
        complete_hmatch = sum(1 for i in range(n) if r_hcounts[i] == p_hcounts[mapping[i]])
        if identity_score > complete_score or (
            identity_score == complete_score and identity_hmatch > complete_hmatch
        ):
            return identity
        if (
            identity_score == complete_score
            and identity_hmatch == complete_hmatch
            and _rmsd_not_worse(_frag_rmsd(identity), _frag_rmsd(mapping))
            and _rmsd_not_worse(
                subfragment_rmsd(
                    identity, r_bonds, p_bonds, r_pos, p_pos, product_bond_set=p_bond_set
                ),
                subfragment_rmsd(
                    mapping, r_bonds, p_bonds, r_pos, p_pos, product_bond_set=p_bond_set
                ),
            )
        ):
            return identity
    return mapping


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
    base = atoms.copy() if isinstance(atoms, Geometry) else Geometry(ase_atoms=atoms)
    base.info["bonds"] = serialize_bonds(get_bonds(atoms))
    old_map = get_atom_map(atoms)
    if old_map is not None:
        base.info["atom_map"] = old_map
    return base.reorder_atoms(product_indices_for_reactant)

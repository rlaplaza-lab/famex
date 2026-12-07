"""Atom correspondence between reactant and product graphs."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
from ase import Atoms

from famex.core.charge_spin import extract_charge_spin_from_atoms
from famex.io.geometry import Geometry
from famex.io.reaction_assemble import formula, get_atom_map, get_bonds
from famex.utils.hessian_ops import bond_key
from famex.utils.kabsch import kabsch_transform

_MAP_NODE_BUDGET = 250_000


def hydrogen_counts(symbols: Sequence[str], bonds: Sequence[tuple[int, int]]) -> list[int]:
    """Count bonded hydrogens for each atom (0 for H itself)."""
    counts = [0] * len(symbols)
    for i, j in bonds:
        if symbols[j] == "H":
            counts[i] += 1
        if symbols[i] == "H":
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


def _aligned_product_positions(
    mapping: Sequence[int],
    r_symbols: Sequence[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
) -> np.ndarray:
    """Kabsch-align product onto reactant using already-mapped heavy atoms."""
    heavy_r = [i for i, sym in enumerate(r_symbols) if sym != "H" and mapping[i] >= 0]
    if len(heavy_r) < 1:
        return np.asarray(p_pos, dtype=float, copy=True)
    rotation, translation, _rmsd = kabsch_transform(
        r_pos[heavy_r],
        p_pos[[mapping[i] for i in heavy_r]],
    )
    aligned = np.asarray(p_pos, dtype=float) @ rotation + translation
    return np.asarray(aligned, dtype=float)


def _pair_by_distance(
    r_idxs: Sequence[int],
    p_idxs: Sequence[int],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    mapping: list[int],
    used_p: set[int],
) -> None:
    remaining = list(p_idxs)
    if not r_idxs or not remaining:
        return
    r_coords = r_pos[list(r_idxs)]
    for r_local, r_idx in enumerate(r_idxs):
        p_coords = p_pos[remaining]
        dists = np.linalg.norm(r_coords[r_local] - p_coords, axis=1)
        order = np.lexsort((np.asarray(remaining, dtype=np.int64), dists))
        best_local = int(order[0])
        best_p = remaining.pop(best_local)
        mapping[r_idx] = best_p
        used_p.add(best_p)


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
    """Fill unmapped hydrogens by shared heavy parent, then distance.

    Hydrogens that keep the same mapped parent are paired within that parent.
    Only hydrogens that change parent (or have no unique parent) are matched by
    distance. ``p_pos`` should already be Kabsch-aligned onto the reactant.
    """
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
        n_keep = min(len(r_idxs), len(p_idxs))
        _pair_by_distance(r_idxs[:n_keep], p_idxs[:n_keep], r_pos, p_pos, mapping, used_p)
        leftover_r.extend(r_idxs[n_keep:])
        leftover_p.extend(p_idxs[n_keep:])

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
        _pair_by_distance(leftover_r, leftover_p, r_pos, p_pos, mapping, used_p)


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
        raise ValueError(
            f"Atom-map id sets differ between reactant {sorted(r_labeled)} and "
            f"product {sorted(p_labeled)}"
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
    aligned_p = _aligned_product_positions(mapping, r_symbols, r_pos, p_pos)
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


def solve_mapping(reactant: Atoms, product: Atoms) -> list[int]:
    """Return product indices for each reactant atom.

    Without OpenSMILES maps, maximize conserved bonds, then hydrogen-count
    agreement, then per-subfragment Kabsch RMSD.
    """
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

    classes: dict[tuple[str, int], list[int]] = defaultdict(list)
    p_classes: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i in heavy_r:
        classes[(r_symbols[i], r_hcounts[i])].append(i)
    for i in heavy_p:
        p_classes[(p_symbols[i], p_hcounts[i])].append(i)
    if set(classes) != set(p_classes) or any(
        len(classes[key]) != len(p_classes[key]) for key in classes
    ):
        classes = defaultdict(list)
        p_classes = defaultdict(list)
        for i in heavy_r:
            classes[(r_symbols[i], -1)].append(i)
        for i in heavy_p:
            p_classes[(p_symbols[i], -1)].append(i)

    order_keys = sorted(classes.keys(), key=lambda key: (-len(classes[key]), key[0], key[1]))
    r_order = [idx for key in order_keys for idx in classes[key]]
    key_of = {idx: key for key, vals in classes.items() for idx in vals}
    candidates_for = [list(p_classes[key_of[r_idx]]) for r_idx in r_order]

    heavy_r_set = set(heavy_r)
    heavy_p_set = set(heavy_p)
    heavy_bonds = [(i, j) for i, j in r_bonds if i in heavy_r_set and j in heavy_r_set]
    heavy_p_bond_set = {bond_key(i, j) for i, j in p_bonds if i in heavy_p_set and j in heavy_p_set}

    best_heavy: list[int] | None = None
    best_score = -1
    best_hmatch = -1
    best_rmsd = float("inf")
    nodes = 0
    mapping = [-1] * n
    used = [False] * n

    def consider_heavy() -> None:
        nonlocal best_heavy, best_score, best_hmatch, best_rmsd
        heavy_map = [mapping[i] for i in heavy_r]
        score = sum(
            1 for i, j in heavy_bonds if bond_key(mapping[i], mapping[j]) in heavy_p_bond_set
        )
        hmatch = sum(1 for r_idx in heavy_r if r_hcounts[r_idx] == p_hcounts[mapping[r_idx]])
        rmsd = frag_rmsd(mapping)
        better = (
            score > best_score
            or (score == best_score and hmatch > best_hmatch)
            or (score == best_score and hmatch == best_hmatch and rmsd < best_rmsd - 1e-9)
            or (
                score == best_score
                and hmatch == best_hmatch
                and abs(rmsd - best_rmsd) <= 1e-9
                and (best_heavy is None or tuple(heavy_map) < tuple(best_heavy))
            )
        )
        if better:
            best_score = score
            best_hmatch = hmatch
            best_rmsd = rmsd
            best_heavy = list(heavy_map)

    def search(depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > _MAP_NODE_BUDGET:
            raise ValueError(
                "Atom mapping search exceeded its budget; add OpenSMILES atom-map "
                "numbers like [C:1] to disambiguate the correspondence"
            )
        if depth == len(r_order):
            consider_heavy()
            return
        r_idx = r_order[depth]
        for p_idx in candidates_for[depth]:
            if used[p_idx]:
                continue
            used[p_idx] = True
            mapping[r_idx] = p_idx
            search(depth + 1)
            mapping[r_idx] = -1
            used[p_idx] = False

    search(0)
    if best_heavy is None:
        raise ValueError("Could not find an atom mapping between reactant and product")

    for r_idx, p_idx in zip(heavy_r, best_heavy, strict=True):
        mapping[r_idx] = p_idx
    used_p = set(best_heavy)
    aligned_p = _aligned_product_positions(mapping, r_symbols, r_pos, p_pos)
    assign_hydrogens(mapping, used_p, r_symbols, p_symbols, r_bonds, p_bonds, r_pos, aligned_p)
    complete = list(mapping)
    if any(m < 0 for m in complete):
        raise ValueError("Could not finish hydrogen assignment in the atom map")

    complete_score = conserved_bonds(complete, r_bonds, p_bond_set)
    complete_hmatch = sum(1 for i in range(n) if r_hcounts[i] == p_hcounts[complete[i]])
    if (
        identity_score >= 0
        and identity_score == complete_score
        and identity_hmatch == complete_hmatch
        and abs(identity_rmsd - frag_rmsd(complete)) <= 1e-9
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
    order = list(product_indices_for_reactant)
    chemical_symbols = atoms.get_chemical_symbols()
    symbols = [chemical_symbols[j] for j in order]
    positions = np.asarray(atoms.get_positions(), dtype=float)[order]
    inv = [0] * len(order)
    for new_i, old_i in enumerate(order):
        inv[old_i] = new_i
    new_bonds = sorted({bond_key(inv[i], inv[j]) for i, j in get_bonds(atoms)})
    charge, spin = extract_charge_spin_from_atoms(atoms)
    geom = Geometry(atoms=symbols, positions=positions, charge=charge, mult=spin)
    geom.info.update(
        {k: v for k, v in atoms.info.items() if k not in {"bonds", "atom_map", "atom_maps"}}
    )
    geom.info["charge"] = charge
    geom.info["spin"] = spin
    geom.info["bonds"] = [list(pair) for pair in new_bonds]
    old_map = get_atom_map(atoms)
    if old_map is not None:
        geom.info["atom_map"] = [old_map[j] for j in order]
    old_maps = atoms.info.get("atom_maps")
    if old_maps is not None:
        geom.info["atom_maps"] = [old_maps[j] for j in order]
    return geom

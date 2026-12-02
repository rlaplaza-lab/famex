"""Index-match endpoints and dock the fragmented side onto the intact pose."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import cast

import numpy as np
from ase import Atoms

from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.io.reaction_assemble import formula, get_bonds
from famex.io.reaction_mapping import bond_changes, permute_atoms, solve_mapping
from famex.utils.kabsch import kabsch_transform


def connected_components(n: int, bonds: Sequence[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, j in bonds:
        union(i, j)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return [sorted(vals) for vals in groups.values()]


def _is_dockable(atoms: Atoms) -> bool:
    info = getattr(atoms, "info", None) or {}
    return "embedder" in info or bool(info.get("assembled_from_fragments"))


def dock_fragments(mobile: Atoms, reference: Atoms) -> Atoms:
    """Rigidly dock each connected fragment of ``mobile`` onto ``reference``.

    Fits use heavy atoms when present so ambiguous hydrogen maps cannot
    collapse fragments onto each other.
    """
    out = cast(Atoms, mobile.copy())
    n = len(out)
    if n == 0:
        return out
    if len(reference) != n:
        raise ValueError("Pose alignment requires index-matched endpoints")
    symbols = list(out.get_chemical_symbols())
    mov_pos = np.asarray(out.get_positions(), dtype=float)
    ref_pos = np.asarray(reference.get_positions(), dtype=float)
    new_pos = mov_pos.copy()
    for comp in connected_components(n, get_bonds(out)):
        idx = np.asarray(comp, dtype=int)
        heavy = np.asarray([i for i in comp if symbols[i] != "H"], dtype=int)
        fit_idx = heavy if len(heavy) >= 1 else idx
        rotation, translation, _rmsd = kabsch_transform(ref_pos[fit_idx], mov_pos[fit_idx])
        new_pos[idx] = mov_pos[idx] @ rotation + translation
    if len(new_pos):
        new_pos = new_pos - new_pos.mean(axis=0)
    out.set_positions(new_pos)
    return out


def _as_bond_lists(pairs: Sequence[tuple[int, int]]) -> list[list[int]]:
    return [list(pair) for pair in pairs]


def _stamp_bond_changes(atoms: Atoms, formed: list[list[int]], broken: list[list[int]]) -> None:
    atoms.info["formed_bonds"] = list(formed)
    atoms.info["broken_bonds"] = list(broken)


def _reconcile_charge_spin(reactant: Atoms, product: Atoms) -> tuple[int, int]:
    """Return shared charge/spin; raise when both sides set conflicting values."""
    r_c, r_s, r_cp, r_sp = extract_charge_spin_from_atoms(reactant, return_presence=True)
    p_c, p_s, p_cp, p_sp = extract_charge_spin_from_atoms(product, return_presence=True)
    if r_cp and p_cp and r_c != p_c:
        raise ValueError(f"Charge mismatch between endpoints: reactant {r_c} vs product {p_c}")
    if r_sp and p_sp and r_s != p_s:
        raise ValueError(f"Spin mismatch between endpoints: reactant {r_s} vs product {p_s}")
    return (r_c if r_cp else p_c), (r_s if r_sp else p_s)


def align_endpoints(structures: Sequence[Atoms]) -> list[Atoms]:
    """Index-match endpoints and dock the fragmented side onto the intact side.

    Later structures are reordered to the first structure's atom order
    (OpenSMILES maps when present, otherwise a bond-conserving search that
    prefers hydrogen-count agreement). When the mobile side was SMILES-embedded
    or assembled from multiple fragments, that side is rigidly docked
    fragment-wise onto the other so forming (2→1) or breaking (1→2) contacts
    are short. Prepared geometry files are only reordered.

    Raises
    ------
    ValueError
        On formula mismatch, inconsistent explicit maps, charge/spin conflict,
        or an ambiguous map.
    """
    if len(structures) < 2:
        return [atoms.copy() for atoms in structures]

    reactant = structures[0].copy()
    if "bonds" not in getattr(reactant, "info", {}):
        reactant.info["bonds"] = _as_bond_lists(get_bonds(reactant))
    r_symbols = list(reactant.get_chemical_symbols())
    r_bonds = get_bonds(reactant)

    reordered_endpoints: list[Atoms] = []
    formed_lists: list[list[int]] | None = None
    broken_lists: list[list[int]] | None = None
    for idx, endpoint in enumerate(structures[1:], start=1):
        p_symbols = list(endpoint.get_chemical_symbols())
        if Counter(r_symbols) != Counter(p_symbols):
            raise ValueError(
                f"Atom formulas do not match: structure 0 {formula(r_symbols)} vs "
                f"structure {idx} {formula(p_symbols)}"
            )
        mapping = solve_mapping(reactant, endpoint)
        reordered = permute_atoms(endpoint, mapping)
        charge, spin = _reconcile_charge_spin(reactant, reordered)
        ensure_atoms_charge_spin(reactant, charge, spin, overwrite=True)
        ensure_atoms_charge_spin(reordered, charge, spin, overwrite=True)
        reordered.info["endpoint_map"] = list(mapping)
        if list(reordered.get_chemical_symbols()) != r_symbols:
            raise ValueError(f"Mapping failed to produce matching symbol order for structure {idx}")
        if formed_lists is None:
            formed, broken = bond_changes(mapping, r_bonds, get_bonds(endpoint))
            formed_lists = _as_bond_lists(formed)
            broken_lists = _as_bond_lists(broken)
        assert formed_lists is not None and broken_lists is not None
        _stamp_bond_changes(reordered, formed_lists, broken_lists)
        reordered_endpoints.append(reordered)

    assert formed_lists is not None and broken_lists is not None
    product = reordered_endpoints[0]
    r_comps = len(connected_components(len(reactant), get_bonds(reactant)))
    p_comps = len(connected_components(len(product), get_bonds(product)))

    if p_comps > r_comps and _is_dockable(product):
        endpoints = [reactant, dock_fragments(product, reactant), *reordered_endpoints[1:]]
    elif _is_dockable(reactant):
        endpoints = [dock_fragments(reactant, product), *reordered_endpoints]
    else:
        endpoints = [reactant, *reordered_endpoints]

    for atoms in endpoints:
        _stamp_bond_changes(atoms, formed_lists, broken_lists)
    return endpoints

"""Index-match endpoints and dock conserved subfragments onto the intact pose."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from ase import Atoms

from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.io.reaction_assemble import get_bonds
from famex.io.reaction_mapping import (
    bond_changes,
    check_same_formula,
    connected_components,
    conserved_components,
    permute_atoms,
    solve_mapping,
)
from famex.utils.kabsch import kabsch_transform


def _is_dockable(atoms: Atoms) -> bool:
    info = getattr(atoms, "info", None) or {}
    return "embedder" in info or bool(info.get("assembled_from_fragments"))


def _proper_rotation_about_origin(ref_vecs: np.ndarray, mov_vecs: np.ndarray) -> np.ndarray:
    """Return proper SO(3) rotation ``R`` minimizing ``||mov_vecs @ R - ref_vecs||``."""
    cov = mov_vecs.T @ ref_vecs
    u, _s, vt = np.linalg.svd(cov)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return np.asarray(rot, dtype=float)


def _rodrigues_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    ux, uy, uz = float(axis[0]), float(axis[1]), float(axis[2])
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    t = 1.0 - c
    # Matrix for row-vector right-multiplication: v @ R == R^T v
    return np.array(
        [
            [t * ux * ux + c, t * ux * uy + s * uz, t * ux * uz - s * uy],
            [t * ux * uy - s * uz, t * uy * uy + c, t * uy * uz + s * ux],
            [t * ux * uz + s * uy, t * uy * uz - s * ux, t * uz * uz + c],
        ],
        dtype=float,
    )


def dock_fragments(mobile: Atoms, reference: Atoms) -> Atoms:
    """Rigidly dock each conserved subfragment of ``mobile`` onto ``reference``."""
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
    pieces = conserved_components(n, list(range(n)), get_bonds(out), get_bonds(reference))
    for comp in pieces:
        idx = np.asarray(comp, dtype=int)
        heavy = np.asarray([i for i in comp if symbols[i] != "H"], dtype=int)
        if len(heavy) >= 3 or len(heavy) == 0:
            fit_idx = heavy if len(heavy) >= 3 else idx
            rotation, translation, _rmsd = kabsch_transform(ref_pos[fit_idx], mov_pos[fit_idx])
            new_pos[idx] = mov_pos[idx] @ rotation + translation
        elif len(heavy) == 1:
            anchor = int(heavy[0])
            mov_rel = mov_pos[idx] - mov_pos[anchor]
            ref_rel = ref_pos[idx] - ref_pos[anchor]
            if len(idx) > 1:
                rotation = _proper_rotation_about_origin(ref_rel, mov_rel)
                new_pos[idx] = mov_rel @ rotation + ref_pos[anchor]
            else:
                new_pos[idx] = ref_pos[anchor]
        else:
            # 2 heavy atoms: align heavy bond axis exactly, then optimize 1D roll
            # around that axis using all fragment atoms so hydrogens also align.
            rotation, translation, _rmsd = kabsch_transform(ref_pos[heavy], mov_pos[heavy])
            placed = mov_pos[idx] @ rotation + translation
            if len(idx) > 2:
                axis_vec = ref_pos[int(heavy[1])] - ref_pos[int(heavy[0])]
                axis_norm = float(np.linalg.norm(axis_vec))
                if axis_norm > 1e-8:
                    unit = axis_vec / axis_norm
                    origin = 0.5 * (ref_pos[int(heavy[0])] + ref_pos[int(heavy[1])])
                    p_rel = placed - origin
                    q_rel = ref_pos[idx] - origin
                    p_perp = p_rel - np.outer(p_rel @ unit, unit)
                    q_perp = q_rel - np.outer(q_rel @ unit, unit)
                    a_coeff = float(np.sum(q_perp * p_perp))
                    b_coeff = float(np.sum(q_perp * np.cross(unit, p_perp)))
                    if np.hypot(a_coeff, b_coeff) > 1e-12:
                        theta = float(np.arctan2(b_coeff, a_coeff))
                        roll = _rodrigues_matrix(unit, theta)
                        placed = p_rel @ roll + origin
            new_pos[idx] = placed
    out.set_positions(new_pos)
    return out


def _as_bond_lists(pairs: Sequence[tuple[int, int]]) -> list[list[int]]:
    return [list(pair) for pair in pairs]


def _stamp_bond_changes(atoms: Atoms, formed: list[list[int]], broken: list[list[int]]) -> None:
    atoms.info["formed_bonds"] = list(formed)
    atoms.info["broken_bonds"] = list(broken)


def _reconcile_charge_spin(structures: Sequence[Atoms]) -> tuple[int, int]:
    """Return shared charge/spin across all endpoints; raise on conflicting values."""
    resolved_charge: int | None = None
    resolved_charge_idx = 0
    resolved_spin: int | None = None
    resolved_spin_idx = 0
    default_charge = 0
    default_spin = 1
    for idx, atoms in enumerate(structures):
        c, s, c_present, s_present = extract_charge_spin_from_atoms(atoms, return_presence=True)
        if idx == 0:
            default_charge, default_spin = c, s
        if c_present:
            if resolved_charge is not None and c != resolved_charge:
                raise ValueError(
                    f"Charge mismatch between endpoints: "
                    f"structure {resolved_charge_idx} ({resolved_charge}) vs structure {idx} ({c})"
                )
            resolved_charge = c
            resolved_charge_idx = idx
        if s_present:
            if resolved_spin is not None and s != resolved_spin:
                raise ValueError(
                    f"Spin mismatch between endpoints: "
                    f"structure {resolved_spin_idx} ({resolved_spin}) vs structure {idx} ({s})"
                )
            resolved_spin = s
            resolved_spin_idx = idx
    return (
        resolved_charge if resolved_charge is not None else default_charge,
        resolved_spin if resolved_spin is not None else default_spin,
    )


def _sync_charge_spin(atoms: Atoms, charge: int, spin: int) -> None:
    ensure_atoms_charge_spin(atoms, charge, spin, overwrite=True)
    if hasattr(atoms, "charge"):
        atoms.charge = charge
    if hasattr(atoms, "mult"):
        atoms.mult = spin


def align_endpoints(structures: Sequence[Atoms]) -> list[Atoms]:
    """Index-match endpoints and dock conserved subfragments onto the other side.

    Later structures are reordered to the first structure's atom order. When the
    mobile side was SMILES-embedded or assembled from fragments, each conserved
    subfragment is rigidly docked so forming and breaking contacts are short.
    Prepared geometry files are only reordered.
    """
    if len(structures) < 2:
        return [atoms.copy() for atoms in structures]

    reactant = structures[0].copy()
    if "bonds" not in getattr(reactant, "info", {}):
        reactant.info["bonds"] = _as_bond_lists(get_bonds(reactant))
    r_symbols = list(reactant.get_chemical_symbols())
    r_bonds = get_bonds(reactant)

    for idx, endpoint in enumerate(structures[1:], start=1):
        check_same_formula(
            r_symbols,
            list(endpoint.get_chemical_symbols()),
            left_label="structure 0",
            right_label=f"structure {idx}",
        )
    charge, spin = _reconcile_charge_spin(structures)
    _sync_charge_spin(reactant, charge, spin)

    reordered_endpoints: list[Atoms] = []
    endpoint_bond_lists: list[tuple[list[list[int]], list[list[int]]]] = []
    for idx, endpoint in enumerate(structures[1:], start=1):
        mapping = solve_mapping(reactant, endpoint)
        reordered = permute_atoms(endpoint, mapping)
        _sync_charge_spin(reordered, charge, spin)
        reordered.info["endpoint_map"] = list(mapping)
        if list(reordered.get_chemical_symbols()) != r_symbols:
            raise ValueError(f"Mapping failed to produce matching symbol order for structure {idx}")
        formed, broken = bond_changes(mapping, r_bonds, get_bonds(endpoint))
        formed_lists = _as_bond_lists(formed)
        broken_lists = _as_bond_lists(broken)
        endpoint_bond_lists.append((formed_lists, broken_lists))
        reordered_endpoints.append(reordered)

    product = reordered_endpoints[0]
    product_bonds = endpoint_bond_lists[0]
    r_comps = len(connected_components(len(reactant), get_bonds(reactant)))
    p_comps = len(connected_components(len(product), get_bonds(product)))

    if _is_dockable(product) and (p_comps > r_comps or not _is_dockable(reactant)):
        r_out = reactant
        p_out = dock_fragments(product, reactant)
    elif _is_dockable(reactant):
        r_out = dock_fragments(reactant, product)
        p_out = product
    else:
        r_out = reactant
        p_out = product

    extra_out = [
        dock_fragments(extra, r_out) if _is_dockable(extra) else extra
        for extra in reordered_endpoints[1:]
    ]
    endpoints = [r_out, p_out, *extra_out]
    bond_lists_for_endpoints = [product_bonds, *endpoint_bond_lists]

    for atoms, (formed_lists, broken_lists) in zip(
        endpoints, bond_lists_for_endpoints, strict=True
    ):
        _stamp_bond_changes(atoms, formed_lists, broken_lists)
    return endpoints

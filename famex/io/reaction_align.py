"""Index-match endpoints and rigidly dock intact molecular fragments into reactive poses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
)
from famex.io.reaction_assemble import get_atom_map, get_bonds
from famex.io.reaction_mapping import (
    bond_changes,
    check_same_formula,
    connected_components,
    conserved_components,
    permute_atoms,
    solve_mapping,
)
from famex.utils.hessian_ops import bond_key
from famex.utils.kabsch import kabsch_transform, proper_rotation_about_origin
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_REACTIVE_CONTACT_COV_SCALE = 1.45
_NONBONDED_CLEARANCE_COV_SCALE = 1.35
_MIN_REACTIVE_CONTACT_DIST = 1.65
_MIN_NONBONDED_CLEARANCE_DIST = 1.45


def _is_dockable(atoms: Atoms) -> bool:
    info = getattr(atoms, "info", None) or {}
    if not isinstance(info, dict):
        return False
    return (
        "embedder" in info
        or bool(info.get("assembled_from_fragments"))
        or info.get("source") == "pubchem"
    )


def _covalent_radius(symbol: str) -> float:
    z = int(atomic_numbers.get(symbol, 0))
    if 0 < z < len(covalent_radii):
        r = float(covalent_radii[z])
        if np.isfinite(r) and r > 0.1:
            return r
    return 0.75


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


def _align_rigid_molecule_to_core(
    mol_indices: list[int],
    core_indices: list[int],
    symbols: list[str],
    mov_pos: np.ndarray,
    ref_pos: np.ndarray,
) -> np.ndarray:
    """Rigidly transform ``mov_pos[mol_indices]`` so ``core_indices`` align onto ``ref_pos``."""
    mol_idx = np.asarray(mol_indices, dtype=int)
    core_idx = np.asarray(core_indices, dtype=int)
    heavy = np.asarray([i for i in core_indices if symbols[i] != "H"], dtype=int)

    if len(heavy) >= 3 or (len(heavy) == 0 and len(core_idx) >= 3):
        fit_idx = heavy if len(heavy) >= 3 else core_idx
        rotation, translation, _rmsd = kabsch_transform(ref_pos[fit_idx], mov_pos[fit_idx])
        return np.asarray(mov_pos[mol_idx] @ rotation + translation, dtype=float)

    if len(heavy) == 1:
        anchor = int(heavy[0])
        if len(core_idx) > 1:
            mov_rel = mov_pos[core_idx] - mov_pos[anchor]
            ref_rel = ref_pos[core_idx] - ref_pos[anchor]
            rotation = proper_rotation_about_origin(ref_rel, mov_rel)
            return np.asarray(
                (mov_pos[mol_idx] - mov_pos[anchor]) @ rotation + ref_pos[anchor],
                dtype=float,
            )
        if len(mol_idx) > 1:
            mov_rel_all = mov_pos[mol_idx] - mov_pos[anchor]
            ref_rel_all = ref_pos[mol_idx] - ref_pos[anchor]
            rotation = proper_rotation_about_origin(ref_rel_all, mov_rel_all)
            return np.asarray(mov_rel_all @ rotation + ref_pos[anchor], dtype=float)
        return np.asarray(ref_pos[mol_idx], dtype=float)

    if len(heavy) == 2:
        rotation, translation, _rmsd = kabsch_transform(ref_pos[heavy], mov_pos[heavy])
        placed_mol = mov_pos[mol_idx] @ rotation + translation
        placed_core = mov_pos[core_idx] @ rotation + translation
        if len(core_idx) > 2:
            axis_vec = ref_pos[int(heavy[1])] - ref_pos[int(heavy[0])]
            axis_norm = float(np.linalg.norm(axis_vec))
            if axis_norm > 1e-8:
                unit = axis_vec / axis_norm
                origin = 0.5 * (ref_pos[int(heavy[0])] + ref_pos[int(heavy[1])])
                p_rel = placed_core - origin
                q_rel = ref_pos[core_idx] - origin
                p_perp = p_rel - np.outer(p_rel @ unit, unit)
                q_perp = q_rel - np.outer(q_rel @ unit, unit)
                a_coeff = float(np.sum(q_perp * p_perp))
                b_coeff = float(np.sum(q_perp * np.cross(unit, p_perp)))
                if np.hypot(a_coeff, b_coeff) > 1e-12:
                    theta = float(np.arctan2(b_coeff, a_coeff))
                    roll = _rodrigues_matrix(unit, theta)
                    placed_mol = (placed_mol - origin) @ roll + origin
        return np.asarray(placed_mol, dtype=float)

    # 1- or 2-atom H-only fragment
    rotation, translation, _rmsd = kabsch_transform(ref_pos[core_idx], mov_pos[core_idx])
    return np.asarray(mov_pos[mol_idx] @ rotation + translation, dtype=float)


def _required_shift_along_direction(
    anchor_pos: np.ndarray,
    anchor_atoms: list[int],
    guest_pos: np.ndarray,
    guest_atoms: list[int],
    direction: np.ndarray,
    radii: np.ndarray,
    reactive_set: set[tuple[int, int]],
) -> float:
    """Return minimal shift ``s >= 0`` along ``direction`` meeting inter-molecular clearance."""
    s_needed = 0.0
    for local_a, idx_a in enumerate(anchor_atoms):
        pa = anchor_pos[local_a]
        ra = radii[idx_a]
        for local_b, idx_b in enumerate(guest_atoms):
            pb = guest_pos[local_b]
            is_reactive = bond_key(idx_a, idx_b) in reactive_set
            scale = _REACTIVE_CONTACT_COV_SCALE if is_reactive else _NONBONDED_CLEARANCE_COV_SCALE
            floor = _MIN_REACTIVE_CONTACT_DIST if is_reactive else _MIN_NONBONDED_CLEARANCE_DIST
            d_min = max(scale * (ra + radii[idx_b]), floor)
            delta = pb - pa
            proj = float(np.dot(delta, direction))
            perp_sq = max(0.0, float(np.dot(delta, delta)) - proj * proj)
            if perp_sq >= d_min * d_min:
                continue
            need = float(np.sqrt(d_min * d_min - perp_sq)) - proj
            if need > s_needed:
                s_needed = need
    return s_needed


def dock_fragments(mobile: Atoms, reference: Atoms) -> Atoms:
    """Rigidly dock intact covalent molecules of ``mobile`` onto ``reference``.

    Every connected covalent molecule in ``mobile`` is transformed strictly as a
    single rigid body (preserving 100% of intramolecular bond lengths and angles).
    For multi-molecule complexes, non-bonded molecules are backed off along the
    forming/breaking contact vectors to pre-reactive van der Waals approach
    distances without steric clashes or broken covalent bonds.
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
    mob_bonds = get_bonds(out)
    ref_bonds = get_bonds(reference)
    identity = list(range(n))

    mols = connected_components(n, mob_bonds)
    if len(mols) == 1:
        mol = mols[0]
        subpieces = conserved_components(n, identity, mob_bonds, ref_bonds, atom_indices=mol)
        best_core = max(
            subpieces,
            key=lambda comp: (sum(1 for i in comp if symbols[i] != "H"), len(comp)),
            default=mol,
        )
        core = best_core if len(best_core) >= 3 else mol
        aligned_pos = _align_rigid_molecule_to_core(mol, core, symbols, mov_pos, ref_pos)
        new_pos = mov_pos.copy()
        new_pos[np.asarray(mol, dtype=int)] = aligned_pos
        out.set_positions(new_pos)
        return out

    # Multi-molecule mobile complex: align each intact molecule rigidly to its largest conserved core
    new_pos = mov_pos.copy()
    for mol in mols:
        subpieces = conserved_components(n, identity, mob_bonds, ref_bonds, atom_indices=mol)
        best_core = max(
            subpieces,
            key=lambda comp: (sum(1 for i in comp if symbols[i] != "H"), len(comp)),
            default=mol,
        )
        new_pos[np.asarray(mol, dtype=int)] = _align_rigid_molecule_to_core(
            mol, best_core, symbols, mov_pos, ref_pos
        )

    formed, broken = bond_changes(identity, mob_bonds, ref_bonds)
    reactive_set = {bond_key(i, j) for i, j in (*formed, *broken)}
    radii = np.asarray([_covalent_radius(sym) for sym in symbols], dtype=float)

    mob_adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in mob_bonds:
        mob_adj[u].append(v)
        mob_adj[v].append(u)

    # Order molecules largest-first so the primary substrate stays anchored on reference
    ordered_mols = sorted(
        mols,
        key=lambda comp: (-sum(1 for i in comp if symbols[i] != "H"), -len(comp), comp[0]),
    )
    placed_atoms: list[int] = list(ordered_mols[0])

    for guest_mol in ordered_mols[1:]:
        guest_set = set(guest_mol)
        placed_set = set(placed_atoms)
        anchor_coords = new_pos[np.asarray(placed_atoms, dtype=int)]
        guest_coords = new_pos[np.asarray(guest_mol, dtype=int)]

        # Build candidate unit retreat directions from reactive contacts & centroids
        candidate_dirs: list[np.ndarray] = []
        cross_reactive = [
            (a, b) if a in placed_set else (b, a)
            for a, b in reactive_set
            if (a in placed_set and b in guest_set) or (b in placed_set and a in guest_set)
        ]

        if cross_reactive:
            mean_vec = np.zeros(3, dtype=float)
            for a_idx, b_idx in cross_reactive:
                vec = new_pos[b_idx] - new_pos[a_idx]
                norm = float(np.linalg.norm(vec))
                if norm > 1e-8:
                    mean_vec += vec / norm
                # Also consider SN2-style backside direction opposite broken/intact heavy bonds on a_idx
                for nb in mob_adj[a_idx]:
                    if symbols[nb] != "H" or len(mob_adj[a_idx]) == 1:
                        lg_vec = -(new_pos[nb] - new_pos[a_idx])
                        lg_norm = float(np.linalg.norm(lg_vec))
                        if lg_norm > 1e-8:
                            candidate_dirs.append(lg_vec / lg_norm)
            mean_norm = float(np.linalg.norm(mean_vec))
            if mean_norm > 1e-8:
                candidate_dirs.insert(0, mean_vec / mean_norm)

        cent_vec = guest_coords.mean(axis=0) - anchor_coords.mean(axis=0)
        cent_norm = float(np.linalg.norm(cent_vec))
        if cent_norm > 1e-8:
            candidate_dirs.append(cent_vec / cent_norm)
        candidate_dirs.extend(
            [
                np.array([1.0, 0.0, 0.0]),
                np.array([-1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            ]
        )

        # Pick the direction that minimizes final reactive-contact distance (keeping reactive
        # centers close and clear of frontside leaving-group clashes)
        best_guest_coords = guest_coords
        best_metric = float("inf")
        for u_dir in candidate_dirs:
            shift = _required_shift_along_direction(
                anchor_coords,
                placed_atoms,
                guest_coords,
                guest_mol,
                u_dir,
                radii,
                reactive_set,
            )
            shifted_guest = guest_coords + shift * u_dir
            if cross_reactive:
                guest_local = {idx: k for k, idx in enumerate(guest_mol)}
                metric = max(
                    float(np.linalg.norm(shifted_guest[guest_local[b_idx]] - new_pos[a_idx]))
                    for a_idx, b_idx in cross_reactive
                )
            else:
                metric = shift
            if metric < best_metric - 1e-6:
                best_metric = metric
                best_guest_coords = shifted_guest

        new_pos[np.asarray(guest_mol, dtype=int)] = best_guest_coords
        placed_atoms.extend(guest_mol)

    # Preserve reference complex centroid
    centroid_shift = ref_pos.mean(axis=0) - new_pos.mean(axis=0)
    new_pos += centroid_shift
    out.set_positions(new_pos)
    return out


def _as_bond_lists(pairs: Sequence[tuple[int, int]]) -> list[list[int]]:
    return [list(pair) for pair in pairs]


def _stamp_bond_changes(atoms: Atoms, formed: list[list[int]], broken: list[list[int]]) -> None:
    atoms.info["formed_bonds"] = [list(pair) for pair in formed]
    atoms.info["broken_bonds"] = [list(pair) for pair in broken]


def _reconcile_charge_spin(structures: Sequence[Atoms]) -> tuple[int, int, bool, bool]:
    """Return shared ``(charge, spin, charge_explicit, spin_explicit)`` across endpoints."""
    resolved_charge: int | None = None
    resolved_charge_idx = 0
    resolved_spin: int | None = None
    resolved_spin_idx = 0
    inferred_spins: list[int] = []
    default_charge = DEFAULT_CHARGE
    default_spin = DEFAULT_MULTIPLICITY

    for idx, atoms in enumerate(structures):
        c, s, c_present, s_present = extract_charge_spin_from_atoms(atoms, return_presence=True)
        info = getattr(atoms, "info", None) or {}
        spin_inferred = isinstance(info, dict) and bool(info.get("spin_inferred"))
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
        if s_present and not spin_inferred:
            if resolved_spin is not None and s != resolved_spin:
                raise ValueError(
                    f"Spin mismatch between endpoints: "
                    f"structure {resolved_spin_idx} ({resolved_spin}) vs structure {idx} ({s})"
                )
            resolved_spin = s
            resolved_spin_idx = idx
        elif s_present and spin_inferred:
            inferred_spins.append(s)

    final_charge = resolved_charge if resolved_charge is not None else default_charge
    if resolved_spin is not None:
        final_spin = resolved_spin
        spin_explicit = True
    elif inferred_spins:
        # Lowest common spin multiplicity for parity-guessed SMILES/PubChem endpoints
        final_spin = min(inferred_spins)
        spin_explicit = any(val != 1 for val in inferred_spins)
    else:
        final_spin = default_spin
        spin_explicit = False

    return final_charge, final_spin, resolved_charge is not None, spin_explicit


def _sync_charge_spin(
    atoms: Atoms,
    charge: int,
    spin: int,
    *,
    charge_explicit: bool = True,
    spin_explicit: bool = True,
) -> None:
    if charge_explicit or spin_explicit:
        ensure_atoms_charge_spin(
            atoms,
            charge,
            spin,
            overwrite_charge=charge_explicit,
            overwrite_spin=spin_explicit,
        )
    if hasattr(atoms, "charge") and charge_explicit:
        atoms.charge = charge
    if hasattr(atoms, "mult") and spin_explicit:
        atoms.mult = spin


def align_endpoints(structures: Sequence[Atoms], *, remap: bool = False) -> list[Atoms]:
    """Index-match endpoints and rigidly dock multi-fragment molecules into reactive poses."""
    if len(structures) < 2:
        return [atoms.copy() for atoms in structures]

    reactant = structures[0].copy()
    if "bonds" not in getattr(reactant, "info", {}):
        reactant.info["bonds"] = _as_bond_lists(get_bonds(reactant))
    r_symbols = list(reactant.get_chemical_symbols())
    r_bonds = get_bonds(reactant)
    r_dockable = _is_dockable(reactant)
    r_has_map = get_atom_map(reactant) is not None

    for idx, endpoint in enumerate(structures[1:], start=1):
        check_same_formula(
            r_symbols,
            list(endpoint.get_chemical_symbols()),
            left_label="structure 0",
            right_label=f"structure {idx}",
        )
    charge, spin, c_explicit, s_explicit = _reconcile_charge_spin(structures)
    _sync_charge_spin(reactant, charge, spin, charge_explicit=c_explicit, spin_explicit=s_explicit)

    reordered_endpoints: list[Atoms] = []
    endpoint_bond_lists: list[tuple[list[list[int]], list[list[int]]]] = []
    for idx, endpoint in enumerate(structures[1:], start=1):
        e_symbols = list(endpoint.get_chemical_symbols())
        use_identity = (
            not remap
            and not r_dockable
            and not _is_dockable(endpoint)
            and not r_has_map
            and get_atom_map(endpoint) is None
            and e_symbols == r_symbols
        )
        if use_identity:
            mapping = list(range(len(reactant)))
        else:
            mapping = solve_mapping(reactant, endpoint)
        reordered = permute_atoms(endpoint, mapping)
        _sync_charge_spin(
            reordered, charge, spin, charge_explicit=c_explicit, spin_explicit=s_explicit
        )
        reordered.info["endpoint_map"] = list(mapping)
        if list(reordered.get_chemical_symbols()) != r_symbols:
            raise ValueError(f"Mapping failed to produce matching symbol order for structure {idx}")
        formed, broken = bond_changes(mapping, r_bonds, get_bonds(endpoint))
        if use_identity and len(formed) + len(broken) > 6:
            logger.warning(
                "Detected %d bond changes (%d formed, %d broken) under input atom order for "
                "structure %d; pass remap=True (or --remap-atoms) if atom indices are not "
                "pre-matched.",
                len(formed) + len(broken),
                len(formed),
                len(broken),
                idx,
            )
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

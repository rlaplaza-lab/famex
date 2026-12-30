"""Index-match endpoints and rigidly dock intact molecular fragments into reactive poses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from ase import Atoms

from famex.core.charge_spin import (
    reconcile_electronic_states,
    set_explicit_charge_spin,
)
from famex.io.geometry import serialize_bonds
from famex.io.reaction import covalent_radius_for_z, get_atom_map, get_bonds
from famex.io.reaction_mapping import (
    adjacency_lists,
    bond_changes,
    check_same_formula,
    connected_components,
    conserved_components,
    permute_atoms,
    solve_mapping,
)
from famex.utils.kabsch import AXIS_NORM_TOL, ZERO_NORM_TOL, align_rigid_with_roll
from famex.utils.logging import get_famex_logger
from famex.utils.validation import bond_key, require_non_periodic

if TYPE_CHECKING:
    from famex.dock.rigid_dock import RigidDockConfig

DockMode = Literal["geometric", "mlip"]
DOCK_MODES: tuple[DockMode, ...] = ("geometric", "mlip")

logger = get_famex_logger(__name__)

_REACTIVE_CONTACT_COV_SCALE = 1.45
_NONBONDED_CLEARANCE_COV_SCALE = 1.35
_MIN_REACTIVE_CONTACT_DIST = 1.65
_MIN_NONBONDED_CLEARANCE_DIST = 1.45
_UNMAPPED_BOND_CHANGE_WARN_THRESHOLD = 6
_ALIGN_METRIC_IMPROVE_TOL = 1e-6
_CARDINAL_DIRS: tuple[np.ndarray, ...] = (
    np.array([1.0, 0.0, 0.0]),
    np.array([-1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, -1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
    np.array([0.0, 0.0, -1.0]),
)


def order_fragments_largest_first(
    symbols: Sequence[str], components: Sequence[Sequence[int]]
) -> list[list[int]]:
    """Order connected fragments by heavy-atom count desc, total size desc, then first index."""
    ordered: list[list[int]] = []
    for comp in components:
        comp_list = list(comp)
        if not comp_list:
            raise ValueError("Fragment components must be non-empty")
        ordered.append(comp_list)
    return sorted(
        ordered,
        key=lambda comp: (-sum(1 for i in comp if symbols[i] != "H"), -len(comp), comp[0]),
    )


def _is_dockable(atoms: Atoms) -> bool:
    info = getattr(atoms, "info", None)
    return isinstance(info, dict) and (
        "embedder" in info
        or bool(info.get("assembled_from_fragments"))
        or info.get("source") == "pubchem"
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

    if len(heavy) >= 3 or len(heavy) == 0:
        fit_idx = heavy if len(heavy) >= 3 else core_idx
        return align_rigid_with_roll(ref_pos[fit_idx], mov_pos[fit_idx], mov_pos[mol_idx])

    if len(heavy) == 1:
        aux_idx = core_idx if len(core_idx) > 1 else (mol_idx if len(mol_idx) > 1 else None)
    else:
        # Two-heavy-atom core: resolve roll around the bond axis using auxiliary core atoms.
        aux_idx = core_idx if len(core_idx) > 2 else None
    return align_rigid_with_roll(
        ref_pos[heavy],
        mov_pos[heavy],
        mov_pos[mol_idx],
        ref_aux=None if aux_idx is None else ref_pos[aux_idx],
        mov_aux=None if aux_idx is None else mov_pos[aux_idx],
    )


def clearance_matrix(
    anchor_atoms: list[int],
    guest_atoms: list[int],
    radii: np.ndarray,
    reactive_set: set[tuple[int, int]],
) -> np.ndarray:
    a_idx = np.asarray(anchor_atoms, dtype=np.intp)
    g_idx = np.asarray(guest_atoms, dtype=np.intp)
    r_sum = radii[a_idx][:, None] + radii[g_idx][None, :]
    d_min = np.maximum(_NONBONDED_CLEARANCE_COV_SCALE * r_sum, _MIN_NONBONDED_CLEARANCE_DIST)
    if reactive_set:
        a_local = {ia: la for la, ia in enumerate(anchor_atoms)}
        g_local = {ib: lb for lb, ib in enumerate(guest_atoms)}
        for u, v in reactive_set:
            if u in a_local and v in g_local:
                la, lb = a_local[u], g_local[v]
            elif v in a_local and u in g_local:
                la, lb = a_local[v], g_local[u]
            else:
                continue
            d_min[la, lb] = max(
                _REACTIVE_CONTACT_COV_SCALE * float(r_sum[la, lb]),
                _MIN_REACTIVE_CONTACT_DIST,
            )
    return np.asarray(d_min, dtype=float)


def required_shift_along_direction(
    anchor_pos: np.ndarray,
    anchor_atoms: list[int],
    guest_pos: np.ndarray,
    guest_atoms: list[int],
    direction: np.ndarray,
    radii: np.ndarray,
    reactive_set: set[tuple[int, int]],
    *,
    delta_matrix: np.ndarray | None = None,
    dist_sq_matrix: np.ndarray | None = None,
    d_min_sq_matrix: np.ndarray | None = None,
) -> float:
    """Return minimal shift ``s >= 0`` along ``direction`` meeting inter-molecular clearance."""
    dir_arr = np.asarray(direction, dtype=float)
    dir_norm = float(np.linalg.norm(dir_arr))
    if dir_norm < ZERO_NORM_TOL or not anchor_atoms or not guest_atoms:
        return 0.0
    u_dir = dir_arr / dir_norm
    if d_min_sq_matrix is None:
        d_min = clearance_matrix(anchor_atoms, guest_atoms, radii, reactive_set)
        d_min_sq = d_min * d_min
    else:
        d_min_sq = d_min_sq_matrix
    delta = guest_pos[None, :, :] - anchor_pos[:, None, :] if delta_matrix is None else delta_matrix
    proj = np.einsum("ijk,k->ij", delta, u_dir)
    dist_sq = np.einsum("ijk,ijk->ij", delta, delta) if dist_sq_matrix is None else dist_sq_matrix
    perp_sq = np.maximum(0.0, dist_sq - proj * proj)
    mask = perp_sq < d_min_sq
    if not np.any(mask):
        return 0.0
    half = np.sqrt(d_min_sq[mask] - perp_sq[mask])
    neg_proj = -proj[mask]
    hi = neg_proj + half
    active = hi > 0.0
    if not np.any(active):
        return 0.0
    lo = np.maximum(0.0, neg_proj[active] - half[active])
    hi_act = hi[active]
    order = np.argsort(lo)
    s = 0.0
    for idx in order:
        if float(lo[idx]) > s + ZERO_NORM_TOL:
            break
        s = max(s, float(hi_act[idx]))
    return s


def dock_fragments(mobile: Atoms, reference: Atoms) -> Atoms:
    """Rigidly dock intact covalent molecules of ``mobile`` onto ``reference``.

    Single-molecule inputs are anchored onto their largest conserved heavy core
    without global COM recentering (preserving core alignment for path
    interpolation); multi-fragment inputs are packed with clearance and
    globally recentered to ``reference``'s centroid.
    """
    require_non_periodic(mobile, context="dock_fragments")
    require_non_periodic(reference, context="dock_fragments")
    out = cast(Atoms, mobile.copy())
    n = len(out)
    if len(reference) != n:
        raise ValueError("Pose alignment requires index-matched endpoints")
    if list(out.get_chemical_symbols()) != list(reference.get_chemical_symbols()):
        raise ValueError("Pose alignment requires index-matched endpoints with identical elements")
    if n == 0:
        return out

    symbols = list(out.get_chemical_symbols())
    mov_pos = np.asarray(out.get_positions(), dtype=float)
    ref_pos = np.asarray(reference.get_positions(), dtype=float)
    mob_bonds = get_bonds(out)
    ref_bonds = get_bonds(reference)
    identity = list(range(n))

    mols = connected_components(n, mob_bonds)
    ref_bond_set = {bond_key(i, j) for i, j in ref_bonds}
    new_pos = mov_pos.copy()
    for mol in mols:
        subpieces = conserved_components(
            n, identity, mob_bonds, ref_bonds, product_bond_set=ref_bond_set, atom_indices=mol
        )
        best_core = max(
            subpieces,
            key=lambda comp: (sum(1 for i in comp if symbols[i] != "H"), len(comp)),
            default=mol,
        )
        core = best_core if (len(mols) > 1 or len(best_core) >= 3) else mol
        new_pos[np.asarray(mol, dtype=int)] = _align_rigid_molecule_to_core(
            mol, core, symbols, mov_pos, ref_pos
        )

    if len(mols) == 1:
        out.set_positions(new_pos, apply_constraint=False)
        return out

    formed, broken = bond_changes(identity, mob_bonds, ref_bonds)
    reactive_set = {bond_key(i, j) for i, j in (*formed, *broken)}
    radii = np.asarray(
        [covalent_radius_for_z(int(z)) for z in out.get_atomic_numbers()], dtype=float
    )
    mob_adj = adjacency_lists(n, mob_bonds)

    ordered_mols = order_fragments_largest_first(symbols, mols)
    placed_atoms: list[int] = list(ordered_mols[0])

    for guest_mol in ordered_mols[1:]:
        guest_set, placed_set = set(guest_mol), set(placed_atoms)
        anchor_coords = new_pos[np.asarray(placed_atoms, dtype=int)]
        guest_coords = new_pos[np.asarray(guest_mol, dtype=int)]

        candidate_dirs: list[np.ndarray] = []
        cross_reactive = sorted(
            (a, b) if a in placed_set else (b, a)
            for a, b in reactive_set
            if (a in placed_set and b in guest_set) or (b in placed_set and a in guest_set)
        )

        if cross_reactive:
            mean_vec = np.zeros(3, dtype=float)
            for a_idx, b_idx in cross_reactive:
                vec = new_pos[b_idx] - new_pos[a_idx]
                norm = float(np.linalg.norm(vec))
                if norm > AXIS_NORM_TOL:
                    mean_vec += vec / norm
                for nb in mob_adj[a_idx]:
                    if symbols[nb] != "H" or len(mob_adj[a_idx]) == 1:
                        lg_vec = -(new_pos[nb] - new_pos[a_idx])
                        lg_norm = float(np.linalg.norm(lg_vec))
                        if lg_norm > AXIS_NORM_TOL:
                            candidate_dirs.append(lg_vec / lg_norm)
            mean_norm = float(np.linalg.norm(mean_vec))
            if mean_norm > AXIS_NORM_TOL:
                candidate_dirs.insert(0, mean_vec / mean_norm)

        cent_vec = guest_coords.mean(axis=0) - anchor_coords.mean(axis=0)
        cent_norm = float(np.linalg.norm(cent_vec))
        if cent_norm > AXIS_NORM_TOL:
            candidate_dirs.append(cent_vec / cent_norm)
        candidate_dirs.extend(_CARDINAL_DIRS)

        best_guest_coords = guest_coords
        best_metric = float("inf")
        guest_local = {idx: k for k, idx in enumerate(guest_mol)} if cross_reactive else {}
        d_min_mat = clearance_matrix(placed_atoms, guest_mol, radii, reactive_set)
        d_min_sq_mat = d_min_mat * d_min_mat
        delta_mat = guest_coords[None, :, :] - anchor_coords[:, None, :]
        dist_sq_mat = np.einsum("ijk,ijk->ij", delta_mat, delta_mat)
        for u_dir in candidate_dirs:
            shift = required_shift_along_direction(
                anchor_coords,
                placed_atoms,
                guest_coords,
                guest_mol,
                u_dir,
                radii,
                reactive_set,
                delta_matrix=delta_mat,
                dist_sq_matrix=dist_sq_mat,
                d_min_sq_matrix=d_min_sq_mat,
            )
            if cross_reactive:
                shifted_guest = guest_coords + shift * u_dir
                metric = max(
                    float(np.linalg.norm(shifted_guest[guest_local[b_idx]] - new_pos[a_idx]))
                    for a_idx, b_idx in cross_reactive
                )
            else:
                metric = shift
            if metric < best_metric - _ALIGN_METRIC_IMPROVE_TOL:
                best_metric = metric
                best_guest_coords = (
                    shifted_guest if cross_reactive else guest_coords + shift * u_dir
                )

        new_pos[np.asarray(guest_mol, dtype=int)] = best_guest_coords
        placed_atoms.extend(guest_mol)

    new_pos += ref_pos.mean(axis=0) - new_pos.mean(axis=0)
    out.set_positions(new_pos, apply_constraint=False)
    return out


def normalize_dock_mode(dock_mode: str) -> DockMode:
    """Validate and normalize ``dock_mode`` (``'geometric'`` or ``'mlip'``)."""
    key = dock_mode.strip().lower()
    if key == "geometric":
        return "geometric"
    if key == "mlip":
        return "mlip"
    raise ValueError(f"Unknown dock_mode {dock_mode!r}. Choose from: {', '.join(DOCK_MODES)}")


def dock_reaction_endpoints_mlip(
    endpoints: Sequence[Atoms],
    *,
    calculator: Any,
    config: RigidDockConfig | None = None,
    stats_out: dict[str, int] | None = None,
) -> list[Atoms]:
    """MLIP rigid-dock multi-fragment reaction endpoints anchored on largest conserved fragments.

    Expects index-matched ``endpoints`` (as returned by :func:`align_endpoints`).
    Handles unimolecular-to-bimolecular (``A.B>>C`` / ``C>>A.B``) and bilateral
    multimolecular reactions (``A.B>>C.D``), anchoring both sides on the largest
    conserved heavy-atom scaffold.
    """
    if stats_out is not None:
        stats_out.setdefault("n_screened", 0)
        stats_out.setdefault("n_refined", 0)
        stats_out.setdefault("n_opt_steps", 0)
    if len(endpoints) < 2:
        return [a.copy() for a in endpoints]

    from famex.dock.rigid_dock import dock_reaction_mlip

    def _dock_side(
        mobile: Atoms, ref: Atoms, reactive_pairs: Sequence[tuple[int, int]] | None = None
    ) -> Atoms:
        res = dock_reaction_mlip(
            mobile, ref, calculator=calculator, reactive_pairs=reactive_pairs, config=config
        )
        if stats_out is not None:
            stats_out["n_screened"] += res.n_screened
            stats_out["n_refined"] += res.n_refined
            stats_out["n_opt_steps"] += res.n_opt_steps
        return res.best_atoms

    reactant = endpoints[0].copy()
    product = endpoints[-1].copy()
    r_bonds = get_bonds(reactant)
    p_bonds = get_bonds(product)
    r_comps = len(connected_components(len(reactant), r_bonds))
    p_comps = len(connected_components(len(product), p_bonds))

    formed, broken = bond_changes(list(range(len(reactant))), r_bonds, p_bonds)
    all_reactive = list({bond_key(i, j) for i, j in (*formed, *broken)})
    r_reactive = list(formed) if formed else all_reactive
    p_reactive = list(broken) if broken else all_reactive

    r_out = _dock_side(reactant, product, r_reactive) if r_comps > 1 else reactant
    p_out = _dock_side(product, r_out, p_reactive) if p_comps > 1 else product
    middle_out = [
        _dock_side(extra, r_out)
        if len(connected_components(len(extra), get_bonds(extra))) > 1 and _is_dockable(extra)
        else extra.copy()
        for extra in endpoints[1:-1]
    ]

    formed_lists = serialize_bonds(formed)
    broken_lists = serialize_bonds(broken)
    for atoms in (r_out, p_out):
        atoms.info["formed_bonds"] = [list(pair) for pair in formed_lists]
        atoms.info["broken_bonds"] = [list(pair) for pair in broken_lists]
    return [r_out, *middle_out, p_out]


def align_endpoints(
    structures: Sequence[Atoms],
    *,
    remap: bool = False,
    dock_mode: str = "geometric",
    calculator: Any = None,
    dock_config: RigidDockConfig | None = None,
) -> list[Atoms]:
    """Index-match endpoints and rigidly dock multi-fragment molecules into reactive poses."""
    resolved_dock_mode = normalize_dock_mode(dock_mode)
    if resolved_dock_mode == "mlip" and calculator is None:
        raise ValueError("dock_mode='mlip' requires a calculator")
    for atoms in structures:
        require_non_periodic(atoms, context="align_endpoints")
    if len(structures) < 2:
        return [atoms.copy() for atoms in structures]

    reactant = structures[0].copy()
    r_bonds = get_bonds(reactant)
    if "bonds" not in getattr(reactant, "info", {}):
        reactant.info["bonds"] = serialize_bonds(r_bonds)
    r_symbols = list(reactant.get_chemical_symbols())
    r_dockable = _is_dockable(reactant)
    r_has_map = get_atom_map(reactant) is not None

    for idx, endpoint in enumerate(structures[1:], start=1):
        check_same_formula(
            r_symbols,
            list(endpoint.get_chemical_symbols()),
            left_label="structure 0",
            right_label=f"structure {idx}",
        )

    rec_c, rec_s, c_explicit, s_explicit = reconcile_electronic_states(structures)
    explicit_c = rec_c if c_explicit else None
    explicit_s = rec_s if s_explicit else None
    set_explicit_charge_spin(reactant, charge=explicit_c, spin=explicit_s)

    reordered_endpoints: list[Atoms] = []
    endpoint_bond_lists: list[tuple[list[list[int]], list[list[int]]]] = []
    for idx, endpoint in enumerate(structures[1:], start=1):
        e_symbols = list(endpoint.get_chemical_symbols())
        e_bonds = get_bonds(endpoint)
        use_identity = (
            not remap
            and not r_dockable
            and not _is_dockable(endpoint)
            and not r_has_map
            and get_atom_map(endpoint) is None
            and e_symbols == r_symbols
        )
        mapping = list(range(len(reactant))) if use_identity else solve_mapping(reactant, endpoint)
        reordered = permute_atoms(endpoint, mapping)
        set_explicit_charge_spin(reordered, charge=explicit_c, spin=explicit_s)
        reordered.info["endpoint_map"] = list(mapping)
        if list(reordered.get_chemical_symbols()) != r_symbols:
            raise ValueError(f"Mapping failed to produce matching symbol order for structure {idx}")
        formed, broken = bond_changes(mapping, r_bonds, e_bonds)
        if use_identity and len(formed) + len(broken) > _UNMAPPED_BOND_CHANGE_WARN_THRESHOLD:
            logger.warning(
                "Detected %d bond changes (%d formed, %d broken) under input atom order for "
                "structure %d; pass remap=True (or --remap-atoms) if atom indices are not "
                "pre-matched.",
                len(formed) + len(broken),
                len(formed),
                len(broken),
                idx,
            )
        endpoint_bond_lists.append((serialize_bonds(formed), serialize_bonds(broken)))
        reordered_endpoints.append(reordered)

    product = reordered_endpoints[-1]
    product_bonds = endpoint_bond_lists[-1]
    p_dockable = _is_dockable(product)
    r_comps = len(connected_components(len(reactant), r_bonds))
    p_comps = len(connected_components(len(product), get_bonds(product)))
    use_mlip_dock = resolved_dock_mode == "mlip"

    r_out, p_out = reactant, product
    if not use_mlip_dock:
        if p_dockable and r_dockable and p_comps > r_comps:
            p_out = dock_fragments(product, reactant)
            r_out = dock_fragments(reactant, p_out)
        else:
            if r_dockable:
                r_out = dock_fragments(reactant, product)
            if p_dockable:
                p_out = dock_fragments(product, r_out)

    middle_out = [
        dock_fragments(extra, r_out) if (not use_mlip_dock and _is_dockable(extra)) else extra
        for extra in reordered_endpoints[:-1]
    ]
    endpoints = [r_out, *middle_out, p_out]
    for atoms, (formed_lists, broken_lists) in zip(
        endpoints, [product_bonds, *endpoint_bond_lists], strict=True
    ):
        atoms.info["formed_bonds"] = [list(pair) for pair in formed_lists]
        atoms.info["broken_bonds"] = [list(pair) for pair in broken_lists]

    if use_mlip_dock:
        return dock_reaction_endpoints_mlip(endpoints, calculator=calculator, config=dock_config)
    return endpoints

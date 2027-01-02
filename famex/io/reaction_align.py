"""Index-match 3D reaction endpoints, reconcile electronic states, and annotate bond changes."""

from __future__ import annotations

from collections.abc import Sequence

from ase import Atoms

from famex.core.charge_spin import (
    reconcile_electronic_states,
    set_explicit_charge_spin,
)
from famex.io.geometry import serialize_bonds
from famex.io.reaction import get_atom_map, get_bonds
from famex.io.reaction_mapping import (
    bond_changes,
    check_same_formula,
    permute_atoms,
    solve_mapping,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_non_periodic

logger = get_famex_logger(__name__)

_UNMAPPED_BOND_CHANGE_WARN_THRESHOLD = 6


def align_endpoints(
    structures: Sequence[Atoms],
    *,
    remap: bool = False,
) -> list[Atoms]:
    """Index-match endpoints onto ``structures[0]``, reconcile charge/spin, and tag bond changes."""
    for atoms in structures:
        require_non_periodic(atoms, context="align_endpoints")
    if len(structures) < 2:
        return [atoms.copy() for atoms in structures]

    reactant = structures[0].copy()
    r_bonds = get_bonds(reactant)
    if "bonds" not in getattr(reactant, "info", {}):
        reactant.info["bonds"] = serialize_bonds(r_bonds)
    r_symbols = list(reactant.get_chemical_symbols())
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

    endpoints = [reactant, *reordered_endpoints]
    # endpoint_bond_lists is indexed from structures[1:], so prepending the final
    # product's changes gives reactant and product overall (0 -> N-1) bond changes
    # and each intermediate k its own (0 -> k) bond changes.
    for atoms, (formed_lists, broken_lists) in zip(
        endpoints, [endpoint_bond_lists[-1], *endpoint_bond_lists], strict=True
    ):
        atoms.info["formed_bonds"] = [list(pair) for pair in formed_lists]
        atoms.info["broken_bonds"] = [list(pair) for pair in broken_lists]
    return endpoints


__all__ = ["align_endpoints"]

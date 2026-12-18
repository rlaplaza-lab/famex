"""Bimolecular reaction assembly, atom mapping, and endpoint alignment."""

from __future__ import annotations

from collections.abc import Sequence

from ase import Atoms

from famex.backends.constants import DEFAULT_EMBEDDER
from famex.io.reaction_align import align_endpoints
from famex.io.reaction_assemble import (
    concatenate_fragments,
    get_atom_map,
    get_bonds,
    load_complex,
    split_fragment_token,
    split_reaction_smiles,
)
from famex.io.reaction_policy import forbid_reaction_smiles_with_product

__all__ = [
    "align_endpoints",
    "concatenate_fragments",
    "get_atom_map",
    "get_bonds",
    "load_complex",
    "load_reaction_endpoints",
    "split_fragment_token",
    "split_reaction_smiles",
]


def load_reaction_endpoints(
    reactants: Sequence[str],
    products: Sequence[str] | None = None,
    *,
    embedder: str = DEFAULT_EMBEDDER,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
    remap: bool = False,
) -> list[Atoms]:
    """Load reactant (and optional product) complexes, then align atom indices.

    A single reactant token may be a reaction SMILES with one ``>>``. That form
    cannot be combined with ``products``.
    """
    reactant_tokens = list(reactants)
    product_tokens = list(products) if products else []

    if len(reactant_tokens) == 1:
        reaction = split_reaction_smiles(reactant_tokens[0])
        forbid_reaction_smiles_with_product(
            has_reaction_smiles=reaction is not None,
            product_tokens=product_tokens,
        )
        if reaction is not None:
            left, right = reaction
            reactant_tokens = [left]
            product_tokens = [right]

    atoms_list = [
        load_complex(
            reactant_tokens,
            embedder=embedder,
            charge=charge,
            spin=spin,
            overwrite_charge=overwrite_charge,
            overwrite_spin=overwrite_spin,
        )
    ]
    if product_tokens:
        atoms_list.append(
            load_complex(
                product_tokens,
                embedder=embedder,
                charge=charge,
                spin=spin,
                overwrite_charge=overwrite_charge,
                overwrite_spin=overwrite_spin,
            )
        )
        atoms_list = align_endpoints(atoms_list, remap=remap)
    return atoms_list

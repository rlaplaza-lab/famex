"""Shared reaction-SMILES usage rules for loaders and the CLI."""

from __future__ import annotations

from collections.abc import Sequence

from famex.io.reaction_smiles import split_reaction_smiles

_MULTI_ARG_REACTION_SMILES_MSG = (
    "Reaction SMILES (R>>P) must be a single string; do not pass '>>' on either "
    "side when reactant and product are given separately"
)


def forbid_reaction_smiles_single_loader(text: str) -> None:
    if split_reaction_smiles(text.strip()) is not None:
        raise ValueError(
            f"{text!r} looks like a reaction SMILES (R>>P). Pass it as a single "
            "path endpoint, or provide reactant and product separately."
        )


def forbid_reaction_smiles_with_product(
    *, has_reaction_smiles: bool, product_tokens: Sequence[str]
) -> None:
    if has_reaction_smiles and product_tokens:
        raise ValueError("Do not combine a reaction SMILES (>>) with --product")


def forbid_reaction_smiles_split_sides(reactant: str, product: str) -> None:
    if ">>" in reactant or ">>" in product:
        raise ValueError(_MULTI_ARG_REACTION_SMILES_MSG)


def forbid_multi_arg_reaction_smiles(tokens: Sequence[str]) -> None:
    if len(tokens) > 1 and any(">>" in text for text in tokens):
        raise ValueError(_MULTI_ARG_REACTION_SMILES_MSG)

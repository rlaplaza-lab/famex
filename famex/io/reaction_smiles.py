"""Reaction-SMILES parsing and usage rules shared by IO, embed, and the CLI."""

from __future__ import annotations

import re
from collections.abc import Sequence

_NON_DATIVE_ARROW_RE = re.compile(r"(?<!-)>(?!>)")
_MULTI_ARG_REACTION_SMILES_MSG = (
    "Reaction SMILES (R>>P) must be a single string; do not pass '>>' or '>' on either "
    "side when reactant and product are given separately"
)


def is_reaction_smiles(text: str) -> bool:
    """Return True if ``text`` contains reaction-SMILES arrow syntax (``>>`` or non-dative ``>``)."""
    stripped = text.strip()
    return ">>" in stripped or bool(_NON_DATIVE_ARROW_RE.search(stripped))


def split_reaction_smiles(text: str) -> tuple[str, str] | None:
    """Split ``reactant>>product`` into the two sides, or return ``None``."""
    stripped = text.strip()
    if ">>" not in stripped:
        if _NON_DATIVE_ARROW_RE.search(stripped):
            raise ValueError(
                f"Reaction SMILES {text!r} uses '>' agent/reagent syntax; "
                "use 'reactant>>product' without middle agents"
            )
        return None
    left, _, right = stripped.partition(">>")
    reactant = left.strip()
    product = right.strip()
    if not reactant or not product:
        raise ValueError(f"Reaction SMILES {text!r} must have non-empty reactant and product sides")
    if (
        ">>" in product
        or _NON_DATIVE_ARROW_RE.search(reactant)
        or _NON_DATIVE_ARROW_RE.search(product)
    ):
        raise ValueError(f"Reaction SMILES {text!r} must contain exactly one '>>' separator")
    return reactant, product


def forbid_reaction_smiles_single_loader(text: str) -> None:
    """Reject a reaction SMILES passed to a single-structure loader."""
    if split_reaction_smiles(text.strip()) is not None:
        raise ValueError(
            f"{text!r} looks like a reaction SMILES (R>>P). Pass it as a single "
            "path endpoint, or provide reactant and product separately."
        )


def forbid_reaction_smiles_with_product(
    *, has_reaction_smiles: bool, product_tokens: Sequence[str]
) -> None:
    """Reject combining ``R>>P`` with explicit product tokens."""
    if has_reaction_smiles and product_tokens:
        raise ValueError("Do not combine a reaction SMILES (>>) with --product")


def forbid_multi_arg_reaction_smiles(tokens: Sequence[str]) -> None:
    """Reject reaction SMILES inside a multi-argument structure sequence."""
    if len(tokens) > 1 and any(is_reaction_smiles(text) for text in tokens):
        raise ValueError(_MULTI_ARG_REACTION_SMILES_MSG)

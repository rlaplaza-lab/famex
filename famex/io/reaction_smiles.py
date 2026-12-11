"""Reaction-SMILES parsing shared by IO and embed entry points."""

from __future__ import annotations

import re

_NON_DATIVE_ARROW_RE = re.compile(r"(?<!-)>(?!>)")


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

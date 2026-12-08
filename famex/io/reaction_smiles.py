"""Reaction-SMILES parsing shared by IO and embed entry points."""

from __future__ import annotations


def split_reaction_smiles(text: str) -> tuple[str, str] | None:
    """Split ``reactant>>product`` into the two sides, or return ``None``."""
    stripped = text.strip()
    if ">>" not in stripped:
        return None
    left, _, right = stripped.partition(">>")
    reactant = left.strip()
    product = right.strip()
    if not reactant or not product:
        raise ValueError(f"Reaction SMILES {text!r} must have non-empty reactant and product sides")
    if ">>" in product:
        raise ValueError(f"Reaction SMILES {text!r} has more than one '>>' separator")
    return reactant, product

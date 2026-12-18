"""Load a geometry file, PubChem query, or SMILES without CLI dependencies."""

from __future__ import annotations

from pathlib import Path

from ase import Atoms

from famex.embed.api import DEFAULT_EMBEDDER, smiles_to_atoms
from famex.io import pubchem
from famex.io.geometry import read_geometry
from famex.io.reaction_policy import forbid_reaction_smiles_single_loader

_GEOM_SUFFIXES = {
    ".xyz",
    ".extxyz",
    ".traj",
    ".cif",
    ".pdb",
    ".vasp",
    ".json",
    ".com",
    ".gjf",
    ".mol",
    ".mol2",
    ".sdf",
}


def _has_explicit_pubchem_prefix(text: str) -> bool:
    return text.strip().lower().startswith(("pubchem:", "cid:"))


def _is_pubchem_query(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return _has_explicit_pubchem_prefix(stripped) or (stripped.isascii() and stripped.isdigit())


def load_atoms_from_path(path: str | Path) -> Atoms:
    """Load atoms from a structure file (XYZ uses FAMEX metadata-aware I/O)."""
    geom = read_geometry(path)
    if isinstance(geom, list):
        if not geom:
            raise ValueError(f"Structure file {path} contains no frames")
        geom = geom[-1]
    return geom


def load_structure_or_smiles(text: str, *, embedder: str = DEFAULT_EMBEDDER) -> Atoms:
    """Load a geometry file, PubChem compound, or SMILES string."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Structure input cannot be empty")

    if _has_explicit_pubchem_prefix(stripped):
        return pubchem.fetch_pubchem(stripped, embedder=embedder)

    path = Path(stripped)
    try:
        is_existing_file = path.is_file()
    except OSError as exc:
        raise ValueError(f"Cannot read {text!r}: {exc}") from exc
    if is_existing_file:
        return load_atoms_from_path(stripped)

    looks_like_file = path.suffix.lower() in _GEOM_SUFFIXES or stripped.startswith(
        ("/", "./", "../")
    )
    if looks_like_file:
        raise ValueError(f"File not found: {stripped}")

    if _is_pubchem_query(stripped):
        return pubchem.fetch_pubchem(stripped, embedder=embedder)

    forbid_reaction_smiles_single_loader(stripped)

    try:
        return smiles_to_atoms(stripped, embedder=embedder)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(
            f"{text!r} is not an existing file or a valid SMILES string ({exc})"
        ) from exc

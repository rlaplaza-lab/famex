"""Load a geometry file, PubChem query, or SMILES without CLI dependencies."""

from __future__ import annotations

from pathlib import Path

from ase import Atoms

from famex.embed.api import smiles_to_atoms
from famex.embed.mapping import split_reaction_smiles
from famex.io import pubchem
from famex.io.geometry import read_geometry
from famex.io.pubchem import parse_pubchem_query

_GEOM_SUFFIXES = {".xyz", ".cif", ".pdb", ".vasp", ".json", ".com", ".gjf", ".mol", ".sdf"}


def _is_pubchem_query(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(("pubchem:", "cid:")):
        return True
    if stripped.isdigit():
        try:
            parse_pubchem_query(stripped)
        except ValueError:
            return False
        return True
    return False


def load_atoms_from_path(path: str | Path) -> Atoms:
    """Load atoms from a structure file (XYZ uses FAMEX metadata-aware I/O)."""
    geom = read_geometry(path)
    if isinstance(geom, list):
        geom = geom[-1]
    return geom


def load_structure_or_smiles(text: str, *, embedder: str = "pysmiles") -> Atoms:
    """Load a geometry file, PubChem compound, or SMILES string.

    Raises
    ------
    ValueError
        On missing geometry paths or invalid SMILES / PubChem queries.
    ImportError
        When an optional embedder or PubChem dependency is missing.
    """
    path = Path(text)
    try:
        is_existing_file = path.is_file()
    except OSError as exc:
        raise ValueError(f"Cannot read {text!r}: {exc}") from exc
    if is_existing_file:
        return load_atoms_from_path(text)

    looks_like_file = path.suffix.lower() in _GEOM_SUFFIXES or text.startswith(("/", "./", "../"))
    if looks_like_file:
        raise ValueError(f"File not found: {text}")

    stripped = text.strip()
    # Digit-only: always treat as PubChem CID (raises on invalid CID length).
    if stripped.isdigit() or _is_pubchem_query(stripped):
        return pubchem.fetch_pubchem(stripped, embedder=embedder)

    if split_reaction_smiles(stripped) is not None:
        raise ValueError(
            f"{text!r} looks like a reaction SMILES (R>>P). Pass it as a single "
            "path endpoint, or provide reactant and product separately."
        )

    try:
        return smiles_to_atoms(text, embedder=embedder)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(
            f"{text!r} is not an existing file or a valid SMILES string ({exc})"
        ) from exc

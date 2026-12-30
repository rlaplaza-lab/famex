"""RDKit ETKDGv3 embedding (optional extra imported on demand)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from famex.backends.constants import format_install_command
from famex.core.exceptions import DependencyError
from famex.embed.dgeom import pack_fragments_along_x
from famex.embed.parse import MAX_SMILES_ATOMS, validate_smiles_text
from famex.io.geometry import Geometry, serialize_bonds

ToGeometry = Callable[..., Geometry]
_RDKIT_MAX_SEED = 2**31 - 1


def _import_rdkit() -> tuple[Any, Any, Any]:
    """Import RDKit on demand so the core install stays free of RDKit."""
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise DependencyError(
            "rdkit",
            "embedder='rdkit'",
            format_install_command("rdkit"),
        ) from exc
    return Chem, AllChem, rdBase


def _pack_rdkit_fragments(coords: np.ndarray, mol: Any, chem: Any) -> np.ndarray:
    frags = [tuple(int(i) for i in frag) for frag in chem.GetMolFrags(mol)]
    if len(frags) <= 1:
        return coords
    atomic_nums = [int(atom.GetAtomicNum()) for atom in mol.GetAtoms()]
    pieces = [(indices, coords[np.asarray(indices, dtype=int)]) for indices in frags]
    return pack_fragments_along_x(mol.GetNumAtoms(), atomic_nums, pieces)


def _prepare_rdkit_mol(
    smiles: str,
    *,
    add_h: bool,
    chem: Any = None,
    rd_base: Any = None,
    max_atoms: int = MAX_SMILES_ATOMS,
) -> Any:
    if chem is None or rd_base is None:
        chem, _allchem, rd_base = _import_rdkit()
    text = validate_smiles_text(smiles, max_atoms=max_atoms)

    with rd_base.BlockLogs():
        parser_params = chem.SmilesParserParams()
        parser_params.removeHs = False
        mol = chem.MolFromSmiles(text, parser_params)
        if mol is None:
            raise ValueError(f"Invalid SMILES {text!r}")
        if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
            raise ValueError(
                f"SMILES {text!r} contains a wildcard atom; every atom needs an element"
            )
        if add_h:
            mol = chem.AddHs(mol)
    if mol.GetNumAtoms() > max_atoms:
        raise ValueError(
            f"SMILES {text[:40]!r} expands to {mol.GetNumAtoms()} atoms, "
            f"exceeding max_atoms={max_atoms}"
        )
    return mol


def embed_with_rdkit(
    smiles: str,
    *,
    n_conf: int,
    seed: int,
    add_h: bool,
    to_geometry: ToGeometry,
    spin: int | None = None,
) -> list[Geometry]:
    """Embed ``n_conf`` unminimized, unranked starting conformers with RDKit ETKDGv3 (``energy=None``)."""
    chem, allchem, rd_base = _import_rdkit()
    active_mol = _prepare_rdkit_mol(smiles, add_h=add_h, chem=chem, rd_base=rd_base)
    params = allchem.ETKDGv3()
    seed_span = max(1, _RDKIT_MAX_SEED - max(int(n_conf), 1))
    params.randomSeed = int(seed % seed_span)
    params.numThreads = 1
    params.enableSequentialRandomSeeds = True
    with rd_base.BlockLogs():
        conf_ids = list(allchem.EmbedMultipleConfs(active_mol, numConfs=int(n_conf), params=params))
    text = smiles.strip()
    if not conf_ids:
        raise RuntimeError(
            f"RDKit ETKDGv3 failed to embed SMILES {text!r}. "
            "Some metals and nonstandard valences have no RDKit distance-geometry parameters."
        )
    if len(conf_ids) < n_conf:
        raise RuntimeError(
            f"RDKit ETKDGv3 produced {len(conf_ids)} conformer(s) for {text!r}; requested {n_conf}"
        )

    charge = int(sum(atom.GetFormalCharge() for atom in active_mol.GetAtoms()))
    elements = [atom.GetSymbol() for atom in active_mol.GetAtoms()]
    maps = [int(atom.GetAtomMapNum()) for atom in active_mol.GetAtoms()]
    isotopes = [int(atom.GetIsotope()) for atom in active_mol.GetAtoms()]
    bonds = serialize_bonds(
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in active_mol.GetBonds()
    )

    geometries: list[Geometry] = []
    for conf_id in conf_ids:
        coords = np.asarray(active_mol.GetConformer(int(conf_id)).GetPositions(), dtype=float)
        if not np.isfinite(coords).all():
            raise RuntimeError(f"RDKit ETKDGv3 produced non-finite coordinates for SMILES {text!r}")
        coords = _pack_rdkit_fragments(coords, active_mol, chem)
        geometries.append(
            to_geometry(
                text,
                charge,
                elements,
                coords,
                atom_maps=maps,
                spin=spin,
                bonds=bonds,
                isotopes=isotopes,
            )
        )
    return geometries

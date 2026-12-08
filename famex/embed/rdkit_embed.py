"""RDKit ETKDGv3 embedding.

RDKit is an optional extra. This module imports it only when
``embedder='rdkit'`` is selected.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase.data import atomic_numbers

from famex.core.exceptions import DependencyError
from famex.embed.mapping import AtomMapSpec
from famex.embed.parse import _guess_multiplicity
from famex.io.geometry import Geometry
from famex.utils.hessian_ops import bond_key

ToGeometry = Callable[..., Geometry]


def _import_rdkit() -> tuple[Any, Any, Any]:
    """Import RDKit on demand.

    The embed package must stay importable when only ``famex[smiles]`` is
    installed, so RDKit is not a module-level import.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise DependencyError(
            "rdkit",
            "embedder='rdkit'",
            "pip install 'famex[rdkit]'",
        ) from exc
    return Chem, AllChem, RDLogger


def _charge_and_multiplicity(mol: Any) -> tuple[int, int]:
    numbers = [int(atomic_numbers[atom.GetSymbol()]) for atom in mol.GetAtoms()]
    implicit_h = [int(atom.GetNumImplicitHs()) for atom in mol.GetAtoms()]
    charge = int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))
    return charge, _guess_multiplicity(numbers, implicit_h, charge)


def _conformer_coordinates(mol: Any, conf_id: int) -> np.ndarray:
    conf = mol.GetConformer(int(conf_id))
    return np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
        ],
        dtype=float,
    )


def _prepare_rdkit_mol(smiles: str, *, add_h: bool) -> Any:
    chem, _allchem, rdlogger = _import_rdkit()
    rdlogger.DisableLog("rdApp.*")
    text = smiles.strip()
    if not text:
        raise ValueError("SMILES string is empty")
    mol = chem.MolFromSmiles(text)
    if mol is None:
        raise ValueError(f"Invalid SMILES {text!r}")
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError(f"SMILES {text!r} contains a wildcard atom; every atom needs an element")
    if add_h:
        mol = chem.AddHs(mol)
    return mol


def prepare_rdkit_map_spec(smiles: str, *, add_h: bool = True) -> AtomMapSpec:
    """Parse ``smiles`` with RDKit and return its atom-map specification."""
    mol = _prepare_rdkit_mol(smiles, add_h=add_h)
    return AtomMapSpec(
        elements=tuple(atom.GetSymbol() for atom in mol.GetAtoms()),
        atom_maps=tuple(int(atom.GetAtomMapNum()) for atom in mol.GetAtoms()),
        neighbors=tuple(
            tuple(sorted(int(nb.GetIdx()) for nb in atom.GetNeighbors())) for atom in mol.GetAtoms()
        ),
    )


def embed_with_rdkit(
    smiles: str,
    *,
    n_conf: int,
    seed: int,
    add_h: bool,
    to_geometry: ToGeometry,
) -> list[Geometry]:
    """Embed ``n_conf`` conformers with RDKit ETKDGv3.

    ``to_geometry`` is the shared constructor from :mod:`famex.embed.api`.
    It is passed in so this module can stay free of a circular import.
    """
    _chem, allchem, _rdlogger = _import_rdkit()
    mol = _prepare_rdkit_mol(smiles, add_h=add_h)

    params = allchem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.enableSequentialRandomSeeds = True
    conf_ids = list(allchem.EmbedMultipleConfs(mol, numConfs=int(n_conf), params=params))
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

    charge, multiplicity = _charge_and_multiplicity(mol)
    elements = [atom.GetSymbol() for atom in mol.GetAtoms()]
    maps = [int(atom.GetAtomMapNum()) for atom in mol.GetAtoms()]
    bonds = [
        list(bond_key(int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())))
        for bond in mol.GetBonds()
    ]
    bonds.sort()
    return [
        to_geometry(
            text,
            charge,
            multiplicity,
            elements,
            _conformer_coordinates(mol, conf_id),
            maps,
            bonds=bonds,
        )
        for conf_id in conf_ids
    ]

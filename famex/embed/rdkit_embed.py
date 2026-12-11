"""RDKit ETKDGv3 embedding.

RDKit is an optional extra. This module imports it only when
``embedder='rdkit'`` is selected.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from ase.data import vdw_radii

from famex.core.exceptions import DependencyError
from famex.embed.parse import MAX_SMILES_ATOMS, _guess_multiplicity
from famex.io.geometry import Geometry
from famex.utils.hessian_ops import bond_key

ToGeometry = Callable[..., Geometry]
_RDKIT_MAX_SEED = 2**31 - 1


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
    numbers = [int(atom.GetAtomicNum()) for atom in mol.GetAtoms()]
    implicit_h = [int(atom.GetTotalNumHs(includeNeighbors=False)) for atom in mol.GetAtoms()]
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


def _fragment_vdw_gap(mol: Any, frag_a: tuple[int, ...], frag_b: tuple[int, ...]) -> float:
    def max_vdw(indices: tuple[int, ...]) -> float:
        radii: list[float] = []
        for idx in indices:
            z = int(mol.GetAtomWithIdx(int(idx)).GetAtomicNum())
            r = float(vdw_radii[z]) if 0 < z < len(vdw_radii) else float("nan")
            if not math.isfinite(r) or r <= 0.2:
                r = 1.5
            radii.append(r)
        return max(radii, default=1.5)

    raw = 1.6 * math.sqrt(max(max_vdw(frag_a) * max_vdw(frag_b), 1e-8))
    return float(min(4.5, max(2.0, raw)))


def _pack_rdkit_fragments(coords: np.ndarray, mol: Any, chem: Any) -> np.ndarray:
    frags = [tuple(int(i) for i in frag) for frag in chem.GetMolFrags(mol)]
    if len(frags) <= 1:
        return coords
    packed = np.array(coords, dtype=float, copy=True)
    cursor = 0.0
    for frag_i, indices in enumerate(frags):
        idx_arr = np.asarray(indices, dtype=int)
        local = packed[idx_arr] - packed[idx_arr].mean(axis=0)
        rad = float(np.linalg.norm(local, axis=1).max()) if len(indices) else 0.0
        local[:, 0] += cursor + rad
        packed[idx_arr] = local
        gap = _fragment_vdw_gap(mol, indices, frags[frag_i + 1]) if frag_i + 1 < len(frags) else 0.0
        cursor += 2.0 * rad + gap
    packed -= packed.mean(axis=0)
    return packed


def _prepare_rdkit_mol(
    smiles: str,
    *,
    add_h: bool,
    max_atoms: int = MAX_SMILES_ATOMS,
) -> Any:
    chem, _allchem, rdlogger = _import_rdkit()
    rdlogger.DisableLog("rdApp.*")
    text = smiles.strip()
    if not text:
        raise ValueError("SMILES string is empty")
    if len(text) > max_atoms * 16:
        raise ValueError(f"SMILES length {len(text)} exceeds limit for max_atoms={max_atoms}")

    parser_params = chem.SmilesParserParams()
    parser_params.removeHs = False
    mol = chem.MolFromSmiles(text, parser_params)
    if mol is None:
        raise ValueError(f"Invalid SMILES {text!r}")
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError(f"SMILES {text!r} contains a wildcard atom; every atom needs an element")
    if add_h:
        mol = chem.AddHs(mol)
    else:
        remove_params = chem.RemoveHsParameters()
        remove_params.removeMapped = False
        mol = chem.RemoveHs(mol, remove_params)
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
    mol: Any | None = None,
) -> list[Geometry]:
    """Embed ``n_conf`` conformers with RDKit ETKDGv3.

    ``to_geometry`` is the shared constructor from :mod:`famex.embed.api`.
    It is passed in so this module can stay free of a circular import.
    """
    chem, allchem, _rdlogger = _import_rdkit()
    active_mol = mol if mol is not None else _prepare_rdkit_mol(smiles, add_h=add_h)
    if active_mol.GetNumAtoms() > MAX_SMILES_ATOMS:
        raise ValueError(
            f"Molecule has {active_mol.GetNumAtoms()} atoms, exceeding max_atoms={MAX_SMILES_ATOMS}"
        )

    params = allchem.ETKDGv3()
    params.randomSeed = int(seed % _RDKIT_MAX_SEED)
    params.numThreads = 1
    params.enableSequentialRandomSeeds = True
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

    charge, multiplicity = _charge_and_multiplicity(active_mol)
    elements = [atom.GetSymbol() for atom in active_mol.GetAtoms()]
    maps = [int(atom.GetAtomMapNum()) for atom in active_mol.GetAtoms()]
    bonds = [
        list(bond_key(int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())))
        for bond in active_mol.GetBonds()
    ]
    bonds.sort()
    geometries: list[Geometry] = []
    for conf_id in conf_ids:
        coords = _conformer_coordinates(active_mol, conf_id)
        if not np.isfinite(coords).all():
            raise RuntimeError(f"RDKit ETKDGv3 produced non-finite coordinates for SMILES {text!r}")
        coords = _pack_rdkit_fragments(coords, active_mol, chem)
        geometries.append(
            to_geometry(
                text,
                charge,
                multiplicity,
                elements,
                coords,
                maps,
                bonds=bonds,
            )
        )
    return geometries

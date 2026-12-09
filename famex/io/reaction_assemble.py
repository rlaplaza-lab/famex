"""Assemble multi-fragment reactant/product complexes."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii, vdw_radii
from numpy.typing import NDArray

from famex.core.charge_spin import ensure_atoms_charge_spin
from famex.io.geometry import Geometry
from famex.io.reaction_smiles import split_reaction_smiles
from famex.io.structure_load import load_structure_or_smiles
from famex.utils.hessian_ops import bond_key

_FRAGMENT_JOIN = "::"
_COVALENT_SCALE = 1.2

LoadOne = Callable[..., Atoms]

__all__ = [
    "concatenate_fragments",
    "formula",
    "get_atom_map",
    "get_bonds",
    "load_complex",
    "perceive_bonds",
    "split_fragment_token",
    "split_reaction_smiles",
]


def split_fragment_token(text: str) -> list[str]:
    """Split a ``file1.xyz::file2.xyz`` token into fragment paths."""
    if _FRAGMENT_JOIN not in text:
        return [text]
    parts = [part.strip() for part in text.split(_FRAGMENT_JOIN)]
    if any(not part for part in parts):
        raise ValueError(f"Empty fragment in joined token {text!r}")
    return parts


def formula(symbols: Sequence[str]) -> str:
    counts = Counter(symbols)
    parts = [f"{el}{counts[el]}" if counts[el] > 1 else el for el in sorted(counts)]
    return "".join(parts) or "empty"


def normalize_bonds(raw: Any) -> list[tuple[int, int]]:
    if raw is None:
        return []
    bonds: list[tuple[int, int]] = []
    for item in raw:
        if len(item) < 2:
            continue
        bonds.append(bond_key(int(item[0]), int(item[1])))
    return sorted(set(bonds))


def perceive_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Covalent-radius neighbor bonds when ``info['bonds']`` is absent."""
    positions = np.asarray(atoms.get_positions(), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    n = len(atoms)
    if n < 2:
        return []
    max_z = len(covalent_radii)
    radii = np.asarray(
        [
            0.0 if int(z) <= 0 else (float(covalent_radii[int(z)]) if int(z) < max_z else 1.5)
            for z in numbers
        ],
        dtype=float,
    )
    cutoffs = _COVALENT_SCALE * (radii[:, np.newaxis] + radii[np.newaxis, :])
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)
    i_idx, j_idx = np.triu_indices(n, k=1)
    bonded = (
        (numbers[i_idx] > 0)
        & (numbers[j_idx] > 0)
        & (distances[i_idx, j_idx] <= cutoffs[i_idx, j_idx])
    )
    return [(int(i), int(j)) for i, j in zip(i_idx[bonded], j_idx[bonded], strict=True)]


def get_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Return undirected bonds from ``info`` or a covalent-radius perception."""
    info = getattr(atoms, "info", None) or {}
    if "bonds" in info:
        return normalize_bonds(info["bonds"])
    return perceive_bonds(atoms)


def get_atom_map(atoms: Atoms) -> list[int | None] | None:
    """Return per-atom OpenSMILES map numbers, or ``None`` when absent.

    Accepts either ``info['atom_map']`` (``None`` / positive ints) or the embed
    package's ``info['atom_maps']`` (``0`` for unset).
    """
    info = getattr(atoms, "info", None) or {}
    if "atom_map" in info:
        raw = info["atom_map"]
        key = "atom_map"
    elif "atom_maps" in info:
        raw = info["atom_maps"]
        key = "atom_maps"
    else:
        return None
    if len(raw) != len(atoms):
        raise ValueError(f"{key} length {len(raw)} does not match atom count {len(atoms)}")
    out: list[int | None] = []
    for value in raw:
        if value is None:
            out.append(None)
            continue
        number = int(value)
        out.append(number if number > 0 else None)
    if not any(value is not None for value in out):
        return None
    return out


def _component_gap_radii(symbols_a: Sequence[str], symbols_b: Sequence[str]) -> float:
    def max_vdw(symbols: Sequence[str]) -> float:
        values: list[float] = []
        for sym in symbols:
            z = int(atomic_numbers.get(sym, 0))
            r = float(vdw_radii[z]) if 0 < z < len(vdw_radii) else float("nan")
            if not math.isfinite(r) or r <= 0.2:
                r = 1.5
            values.append(r)
        return max(values, default=1.5)

    r_a = max_vdw(symbols_a)
    r_b = max_vdw(symbols_b)
    raw = 1.6 * math.sqrt(max(r_a * r_b, 1e-8))
    return float(min(4.5, max(2.0, raw)))


def _min_distance(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    if len(pos_a) == 0 or len(pos_b) == 0:
        return float("inf")
    diffs = pos_a[:, None, :] - pos_b[None, :, :]
    return float(np.linalg.norm(diffs, axis=2).min())


def _overlap_cutoff(symbols_a: Sequence[str], symbols_b: Sequence[str]) -> float:
    def radius(sym: str) -> float:
        z = int(atomic_numbers.get(sym, 0))
        if z <= 0 or z >= len(covalent_radii):
            return 0.7
        return float(covalent_radii[z])

    radii_a = [radius(sym) for sym in symbols_a]
    radii_b = [radius(sym) for sym in symbols_b]
    return _COVALENT_SCALE * (max(radii_a, default=0.7) + max(radii_b, default=0.7))


def _place_fragment(
    assembled_pos: np.ndarray,
    assembled_symbols: list[str],
    frag_pos: np.ndarray,
    frag_symbols: list[str],
) -> np.ndarray:
    """Keep ``frag_pos`` unless it overlaps the assembled atoms; then shift +x."""
    placed = np.asarray(frag_pos, dtype=float, copy=True)
    if len(assembled_pos) == 0:
        return placed
    if _min_distance(assembled_pos, placed) >= _overlap_cutoff(assembled_symbols, frag_symbols):
        return placed
    ass = np.asarray(assembled_pos, dtype=float)
    placed -= placed.mean(axis=0)
    rad_frag = float(np.linalg.norm(placed, axis=1).max()) if len(placed) else 0.0
    gap = _component_gap_radii(assembled_symbols, frag_symbols)
    xmax = float(ass[:, 0].max())
    placed[:, 0] += xmax + gap + rad_frag
    return placed


def concatenate_fragments(
    fragments: Sequence[Atoms],
    *,
    charge: int = 0,
    spin: int = 1,
) -> Atoms:
    """Join fragments into one complex with overall ``charge`` and ``spin``.

    Per-fragment charge/spin metadata is discarded for multi-fragment assemblies.
    A single fragment keeps existing charge/spin unless missing. Overlapping
    fragments are translated along +x without rotation. Inter-fragment bonds
    are not added.
    """
    if not fragments:
        raise ValueError("At least one fragment is required")
    if len(fragments) == 1:
        atoms = cast(Atoms, fragments[0].copy())
        ensure_atoms_charge_spin(atoms, charge, spin, overwrite=False)
        if "bonds" not in getattr(atoms, "info", {}):
            atoms.info["bonds"] = [list(pair) for pair in get_bonds(atoms)]
        return atoms

    symbols: list[str] = []
    bonds: list[tuple[int, int]] = []
    atom_maps: list[int | None] = []
    have_any_map = False
    offset = 0
    assembled_pos: NDArray[np.floating] = np.zeros((0, 3), dtype=float)
    assembled_symbols: list[str] = []

    for frag in fragments:
        frag_symbols = list(frag.get_chemical_symbols())
        frag_pos = _place_fragment(
            assembled_pos, assembled_symbols, frag.get_positions(), frag_symbols
        )
        for i, j in get_bonds(frag):
            bonds.append(bond_key(i + offset, j + offset))
        frag_map = get_atom_map(frag)
        if frag_map is None:
            atom_maps.extend([None] * len(frag))
        else:
            have_any_map = True
            atom_maps.extend(frag_map)
        symbols.extend(frag_symbols)
        assembled_pos = (
            frag_pos if len(assembled_pos) == 0 else np.vstack([assembled_pos, frag_pos])
        )
        assembled_symbols.extend(frag_symbols)
        offset += len(frag)

    coords = assembled_pos
    if len(coords):
        coords = coords - coords.mean(axis=0)
    geom = Geometry(atoms=symbols, positions=coords, charge=charge, mult=spin)
    ensure_atoms_charge_spin(geom, charge, spin, overwrite=True)
    geom.info["bonds"] = [list(pair) for pair in sorted(set(bonds))]
    geom.info["assembled_from_fragments"] = True
    if have_any_map and any(value is not None for value in atom_maps):
        geom.info["atom_map"] = atom_maps
    return geom


def load_complex(
    fragments: Sequence[str],
    *,
    embedder: str = "pysmiles",
    charge: int = 0,
    spin: int = 1,
    load_one: LoadOne | None = None,
) -> Atoms:
    """Load one or more fragment tokens and assemble them into a complex.

    ``load_one`` defaults to :func:`famex.io.structure_load.load_structure_or_smiles`.
    """
    if not fragments:
        raise ValueError("At least one fragment is required")
    tokens: list[str] = []
    for item in fragments:
        tokens.extend(split_fragment_token(item))
    loader = load_structure_or_smiles if load_one is None else load_one
    loaded = [loader(token, embedder=embedder) for token in tokens]
    return concatenate_fragments(loaded, charge=charge, spin=spin)

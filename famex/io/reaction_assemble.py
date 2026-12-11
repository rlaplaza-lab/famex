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
from scipy.spatial import cKDTree

from famex.core.charge_spin import (
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
    multiplicity_from_electron_count,
)
from famex.io.geometry import Geometry
from famex.io.reaction_smiles import split_reaction_smiles
from famex.io.structure_load import load_structure_or_smiles
from famex.utils.hessian_ops import bond_key, optional_int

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


def normalize_bonds(raw: Any, *, n_atoms: int | None = None) -> list[tuple[int, int]]:
    if raw is None:
        return []
    bonds: list[tuple[int, int]] = []
    for item in raw:
        if len(item) < 2:
            continue
        i = optional_int(item[0])
        j = optional_int(item[1])
        if i is None or j is None or i < 0 or j < 0 or i == j:
            raise ValueError(f"Invalid bond atom indices: {item!r}")
        if n_atoms is not None and (i >= n_atoms or j >= n_atoms):
            raise ValueError(f"Bond atom index out of range 0..{n_atoms - 1}: {(i, j)!r}")
        bonds.append(bond_key(i, j))
    return sorted(set(bonds))


def perceive_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Covalent-radius neighbor bonds when ``info['bonds']`` is absent."""
    positions = np.asarray(atoms.get_positions(), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    n = len(atoms)
    if n < 2 or not np.all(np.isfinite(positions)):
        return []
    max_z = len(covalent_radii)
    radii = np.asarray(
        [
            0.0 if int(z) <= 0 else (float(covalent_radii[int(z)]) if int(z) < max_z else 1.5)
            for z in numbers
        ],
        dtype=float,
    )
    max_radius = float(np.max(radii))
    if max_radius <= 0.0:
        return []

    tree = cKDTree(positions)
    candidate_pairs = tree.query_pairs(r=2.0 * _COVALENT_SCALE * max_radius)
    bonds: list[tuple[int, int]] = []
    for i, j in sorted(candidate_pairs):
        if numbers[i] <= 0 or numbers[j] <= 0:
            continue
        cutoff = _COVALENT_SCALE * (radii[i] + radii[j])
        dist = float(np.linalg.norm(positions[i] - positions[j]))
        if dist <= cutoff:
            bonds.append((int(i), int(j)))
    return bonds


def get_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Return undirected bonds from ``info`` or a covalent-radius perception."""
    info = getattr(atoms, "info", None) or {}
    if isinstance(info, dict) and "bonds" in info and info["bonds"] is not None:
        return normalize_bonds(info["bonds"], n_atoms=len(atoms))
    return perceive_bonds(atoms)


def get_atom_map(atoms: Atoms) -> list[int | None] | None:
    """Return per-atom OpenSMILES map numbers, or ``None`` when absent."""
    info = getattr(atoms, "info", None) or {}
    if not isinstance(info, dict):
        return None
    if info.get("atom_map") is not None:
        raw = info["atom_map"]
        key = "atom_map"
    elif info.get("atom_maps") is not None:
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
        number = optional_int(value)
        if number is None:
            raise ValueError(f"Invalid atom-map value in {key}: {value!r}")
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
    tree = cKDTree(pos_a)
    dists, _ = tree.query(pos_b, k=1)
    return float(np.min(dists))


def _place_fragment(
    assembled_pos: np.ndarray,
    assembled_symbols: list[str],
    frag_pos: np.ndarray,
    frag_symbols: list[str],
) -> np.ndarray:
    """Keep ``frag_pos`` unless it overlaps/clashes with assembled atoms; then shift +x."""
    placed = np.asarray(frag_pos, dtype=float, copy=True)
    if len(assembled_pos) == 0:
        return placed
    gap = _component_gap_radii(assembled_symbols, frag_symbols)
    # Use pre-reactive non-bonded clearance (well above covalent bond perception 1.2 * (r_a + r_b))
    overlap_threshold = max(1.8, 0.85 * gap)
    if _min_distance(assembled_pos, placed) >= overlap_threshold:
        return placed
    ass = np.asarray(assembled_pos, dtype=float)
    placed -= placed.mean(axis=0)
    rad_frag = float(np.linalg.norm(placed, axis=1).max()) if len(placed) else 0.0
    xmax = float(ass[:, 0].max())
    yz_center = ass[:, 1:].mean(axis=0)
    placed[:, 0] += xmax + gap + rad_frag
    placed[:, 1:] += yz_center
    return placed


def _sum_fragment_charges_and_spins(
    fragments: Sequence[Atoms],
) -> tuple[int, int, bool, bool, bool]:
    """Combine fragment charges (additive) and spins (additive unpaired electrons)."""
    total_charge = 0
    total_unpaired = 0
    any_charge_explicit = False
    any_spin_explicit = False
    all_spins_inferred = True
    total_atomic_num = 0

    for frag in fragments:
        c, s, c_present, s_present = extract_charge_spin_from_atoms(
            frag, default_charge=0, default_spin=1, return_presence=True
        )
        info = getattr(frag, "info", None) or {}
        spin_inferred = isinstance(info, dict) and bool(info.get("spin_inferred"))
        total_charge += int(c)
        if c_present:
            any_charge_explicit = True
        if s_present and not spin_inferred:
            any_spin_explicit = True
            all_spins_inferred = False
        total_unpaired += max(0, int(s) - 1)
        total_atomic_num += int(sum(int(z) for z in frag.get_atomic_numbers()))

    if all_spins_inferred and not any_spin_explicit:
        combined_spin = multiplicity_from_electron_count(total_atomic_num - total_charge)
    else:
        combined_spin = 1 + total_unpaired

    return (
        total_charge,
        combined_spin,
        any_charge_explicit,
        any_spin_explicit,
        all_spins_inferred and not any_spin_explicit,
    )


def concatenate_fragments(
    fragments: Sequence[Atoms],
    *,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
) -> Atoms:
    """Join fragments into one complex.

    When ``charge`` / ``spin`` are ``None`` (not explicitly overridden), explicit
    fragment charges are summed and fragment unpaired electrons are combined.
    When ``charge`` / ``spin`` are explicitly supplied, they set the overall
    complex charge/spin (honoring ``overwrite_charge`` / ``overwrite_spin`` on
    single-fragment inputs).
    """
    if not fragments:
        raise ValueError("At least one fragment is required")
    if len(fragments) == 1:
        atoms = cast(Atoms, fragments[0].copy())
        frag_c, frag_s, c_present, s_present = extract_charge_spin_from_atoms(
            atoms,
            default_charge=0 if charge is None else charge,
            default_spin=1 if spin is None else spin,
            return_presence=True,
        )
        eff_charge = int(charge) if (overwrite_charge and charge is not None) else frag_c
        eff_spin = int(spin) if (overwrite_spin and spin is not None) else frag_s
        should_set_c = overwrite_charge or c_present or (charge is not None and charge != 0)
        should_set_s = overwrite_spin or s_present or (spin is not None and spin != 1)
        if should_set_c or should_set_s:
            ensure_atoms_charge_spin(
                atoms,
                eff_charge,
                eff_spin,
                overwrite_charge=overwrite_charge or c_present,
                overwrite_spin=overwrite_spin or s_present,
            )
            if isinstance(atoms, Geometry):
                if overwrite_charge or (charge is not None and not c_present and charge != 0):
                    atoms.charge = eff_charge
                if overwrite_spin or (spin is not None and not s_present and spin != 1):
                    atoms.mult = eff_spin
                    atoms.info.pop("spin_inferred", None)
        if "bonds" not in getattr(atoms, "info", {}):
            atoms.info["bonds"] = [list(pair) for pair in get_bonds(atoms)]
        return atoms

    (
        summed_charge,
        summed_spin,
        any_c_explicit,
        any_s_explicit,
        all_s_inferred,
    ) = _sum_fragment_charges_and_spins(fragments)

    resolved_charge = summed_charge if charge is None else int(charge)
    resolved_spin = summed_spin if spin is None else int(spin)
    charge_was_explicit = (charge is not None) or any_c_explicit
    spin_was_explicit = (spin is not None) or any_s_explicit or not all_s_inferred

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
    geom = Geometry(
        atoms=symbols,
        positions=coords,
        charge=resolved_charge if charge_was_explicit else None,
        mult=resolved_spin if (spin_was_explicit or resolved_spin != 1) else None,
    )
    ensure_atoms_charge_spin(geom, resolved_charge, resolved_spin, overwrite=True)
    if all_s_inferred and spin is None:
        geom.info["spin_inferred"] = True
    geom.info["bonds"] = [list(pair) for pair in sorted(set(bonds))]
    geom.info["assembled_from_fragments"] = True
    if have_any_map and any(value is not None for value in atom_maps):
        geom.info["atom_map"] = atom_maps
    return geom


def load_complex(
    fragments: Sequence[str],
    *,
    embedder: str = "pysmiles",
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
    load_one: LoadOne | None = None,
) -> Atoms:
    """Load one or more fragment tokens and assemble them into a complex."""
    if not fragments:
        raise ValueError("At least one fragment is required")
    tokens: list[str] = []
    for item in fragments:
        tokens.extend(split_fragment_token(item))
    loader = load_structure_or_smiles if load_one is None else load_one
    loaded = [loader(token, embedder=embedder) for token in tokens]
    return concatenate_fragments(
        loaded,
        charge=charge,
        spin=spin,
        overwrite_charge=overwrite_charge,
        overwrite_spin=overwrite_spin,
    )

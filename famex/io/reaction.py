"""Structure loading, multi-fragment complex assembly, and reaction endpoint alignment."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.data import covalent_radii, vdw_radii
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from famex.backends.constants import DEFAULT_EMBEDDER
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    apply_charge_spin_override,
    extract_charge_spin_from_atoms,
    set_explicit_charge_spin,
)
from famex.io.geometry import Geometry, read_geometry, serialize_bonds
from famex.io.reaction_smiles import (
    forbid_reaction_smiles_single_loader,
    forbid_reaction_smiles_with_product,
    split_reaction_smiles,
)
from famex.utils.path_security import safe_is_file
from famex.utils.validation import bond_key, optional_int, require_non_periodic

_FRAGMENT_JOIN = "::"
_COVALENT_SCALE = 1.2
_DEFAULT_COV_RADIUS_ANG = 0.75
_DEFAULT_VDW_RADIUS_ANG = 1.5
_VDW_GAP_SCALE = 1.6
_VDW_GAP_MIN_ANG = 2.0
_VDW_GAP_MAX_ANG = 4.5
_OVERLAP_MIN_DIST_ANG = 1.8
_OVERLAP_GAP_SCALE = 0.85
_GEOM_SUFFIXES = frozenset(
    {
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
)

LoadOne = Callable[..., Atoms]

__all__ = [
    "align_endpoints",
    "concatenate_fragments",
    "covalent_radius_for_z",
    "formula",
    "fragment_vdw_gap",
    "get_atom_map",
    "get_bonds",
    "load_atoms_from_path",
    "load_complex",
    "load_reaction_endpoints",
    "load_structure_or_smiles",
    "perceive_bonds",
    "split_fragment_token",
    "split_reaction_smiles",
]


def _has_explicit_pubchem_prefix(text: str) -> bool:
    return text.strip().lower().startswith(("pubchem:", "cid:"))


def _is_pubchem_query(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and (
        _has_explicit_pubchem_prefix(stripped) or (stripped.isascii() and stripped.isdigit())
    )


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
    from famex.embed.api import smiles_to_atoms
    from famex.io import pubchem

    stripped = text.strip()
    if not stripped:
        raise ValueError("Structure input cannot be empty")
    if _has_explicit_pubchem_prefix(stripped):
        return pubchem.fetch_pubchem(stripped, embedder=embedder)

    path = Path(stripped)
    try:
        is_existing_file = safe_is_file(path)
    except OSError as exc:
        raise ValueError(f"Cannot read {text!r}: {exc}") from exc
    if is_existing_file:
        return load_atoms_from_path(stripped)

    if path.suffix.lower() in _GEOM_SUFFIXES or stripped.startswith(("/", "./", "../")):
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


def split_fragment_token(text: str) -> list[str]:
    """Split a ``file1.xyz::file2.xyz`` token into fragment paths."""
    if _FRAGMENT_JOIN not in text:
        return [text]
    parts = [part.strip() for part in text.split(_FRAGMENT_JOIN)]
    if any(not part for part in parts):
        raise ValueError(f"Empty fragment in joined token {text!r}")
    return parts


def formula(symbols: Sequence[str]) -> str:
    """Return Hill-like sorted chemical formula string for ``symbols``."""
    counts = Counter(symbols)
    return (
        "".join(f"{el}{counts[el]}" if counts[el] > 1 else el for el in sorted(counts)) or "empty"
    )


def normalize_bonds(raw: Any, *, n_atoms: int | None = None) -> list[tuple[int, int]]:
    """Validate and deduplicate raw bond index pairs."""
    if raw is None:
        return []
    bonds: list[tuple[int, int]] = []
    for item in raw:
        if len(item) < 2:
            raise ValueError(f"Invalid bond entry (expected at least 2 atom indices): {item!r}")
        i, j = optional_int(item[0]), optional_int(item[1])
        if i is None or j is None or i < 0 or j < 0 or i == j:
            raise ValueError(f"Invalid bond atom indices: {item!r}")
        if n_atoms is not None and (i >= n_atoms or j >= n_atoms):
            raise ValueError(f"Bond atom index out of range 0..{n_atoms - 1}: {(i, j)!r}")
        bonds.append(bond_key(i, j))
    return sorted(set(bonds))


def covalent_radius_for_z(z: int, *, dummy_zero: bool = False) -> float:
    """Return covalent radius in Å for atomic number ``z`` with a safe positive fallback."""
    z_int = int(z)
    if z_int <= 0:
        return 0.0 if dummy_zero else _DEFAULT_COV_RADIUS_ANG
    if z_int < len(covalent_radii):
        r = float(covalent_radii[z_int])
        if np.isfinite(r) and r > 0.2:
            return r
    return _DEFAULT_COV_RADIUS_ANG


def fragment_vdw_gap(numbers_a: Sequence[int], numbers_b: Sequence[int]) -> float:
    """Compute a clamped van der Waals inter-fragment separation gap (Å) from atomic numbers."""

    def _max_vdw(numbers: Sequence[int]) -> float:
        max_r = _DEFAULT_VDW_RADIUS_ANG
        found = False
        for z in numbers:
            z_int = int(z)
            r = float(vdw_radii[z_int]) if 0 < z_int < len(vdw_radii) else float("nan")
            val = r if (math.isfinite(r) and r > 0.2) else _DEFAULT_VDW_RADIUS_ANG
            if not found or val > max_r:
                max_r = val
                found = True
        return max_r

    raw = _VDW_GAP_SCALE * math.sqrt(max(_max_vdw(numbers_a) * _max_vdw(numbers_b), 1e-8))
    return float(min(_VDW_GAP_MAX_ANG, max(_VDW_GAP_MIN_ANG, raw)))


def perceive_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Covalent-radius neighbor bonds when ``info['bonds']`` is absent."""
    require_non_periodic(atoms, context="perceive_bonds")
    positions = np.asarray(atoms.get_positions(), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    if len(atoms) < 2 or not np.all(np.isfinite(positions)):
        return []
    radii = np.asarray(
        [covalent_radius_for_z(int(z), dummy_zero=True) for z in numbers],
        dtype=float,
    )
    max_radius = float(np.max(radii))
    if max_radius <= 0.0:
        return []

    cutoffs = _COVALENT_SCALE * radii
    pairs = cKDTree(positions).query_pairs(r=2.0 * _COVALENT_SCALE * max_radius)
    bonds: list[tuple[int, int]] = []
    for i, j in pairs:
        if numbers[i] > 0 and numbers[j] > 0:
            if float(np.linalg.norm(positions[i] - positions[j])) < float(cutoffs[i] + cutoffs[j]):
                bonds.append((i, j))
    return sorted(bonds)


def get_bonds(atoms: Atoms) -> list[tuple[int, int]]:
    """Return undirected bonds from ``info`` or a covalent-radius perception."""
    info = getattr(atoms, "info", None)
    if isinstance(info, dict) and info.get("bonds") is not None:
        return normalize_bonds(info["bonds"], n_atoms=len(atoms))
    return perceive_bonds(atoms)


def get_atom_map(atoms: Atoms) -> list[int | None] | None:
    """Return per-atom OpenSMILES map numbers from ``info['atom_map']``, or ``None``."""
    info = getattr(atoms, "info", None)
    if not isinstance(info, dict) or info.get("atom_map") is None:
        return None
    raw = info["atom_map"]
    if len(raw) != len(atoms):
        raise ValueError(f"atom_map length {len(raw)} does not match atom count {len(atoms)}")
    out: list[int | None] = []
    for value in raw:
        if value is None:
            out.append(None)
            continue
        number = optional_int(value)
        if number is None:
            raise ValueError(f"Invalid atom-map value in atom_map: {value!r}")
        out.append(number if number > 0 else None)
    return out if any(value is not None for value in out) else None


def _place_fragment(
    assembled_pos: np.ndarray,
    assembled_numbers: list[int],
    frag_pos: np.ndarray,
    frag_numbers: list[int],
) -> np.ndarray:
    """Keep ``frag_pos`` unless it overlaps/clashes with assembled atoms; then shift +x."""
    placed = np.asarray(frag_pos, dtype=float, copy=True)
    if len(assembled_pos) == 0 or len(placed) == 0:
        return placed
    gap = fragment_vdw_gap(assembled_numbers, frag_numbers)
    overlap_threshold = max(_OVERLAP_MIN_DIST_ANG, _OVERLAP_GAP_SCALE * gap)
    dists, _ = cKDTree(assembled_pos).query(placed, k=1)
    if float(np.min(dists)) >= overlap_threshold:
        return placed
    ass = np.asarray(assembled_pos, dtype=float)
    placed -= placed.mean(axis=0)
    rad_frag = float(np.linalg.norm(placed, axis=1).max())
    placed[:, 0] += float(ass[:, 0].max()) + gap + rad_frag
    placed[:, 1:] += ass[:, 1:].mean(axis=0)
    return placed


def _combine_fragment_charge_and_spin(
    fragments: Sequence[Atoms],
) -> tuple[int, int | None, bool, bool, bool]:
    """Sum fragment charges and validate explicit fragment spins without inferring coupling."""
    total_charge = 0
    any_charge_explicit = False
    explicit_spins: list[int] = []
    for frag in fragments:
        c, s, c_present, s_present = extract_charge_spin_from_atoms(
            frag,
            default_charge=DEFAULT_CHARGE,
            default_spin=DEFAULT_MULTIPLICITY,
            return_presence=True,
        )
        total_charge += int(c)
        any_charge_explicit = any_charge_explicit or c_present
        if s_present:
            explicit_spins.append(int(s))

    if not explicit_spins:
        return total_charge, None, any_charge_explicit, False, False
    if len(explicit_spins) == len(fragments) and all(
        s == DEFAULT_MULTIPLICITY for s in explicit_spins
    ):
        return total_charge, DEFAULT_MULTIPLICITY, any_charge_explicit, True, False
    return total_charge, None, any_charge_explicit, False, True


def concatenate_fragments(
    fragments: Sequence[Atoms],
    *,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool | None = None,
    overwrite_spin: bool | None = None,
) -> Atoms:
    """Join fragments into one complex with charge conservation and non-inferred spin."""
    if not fragments:
        raise ValueError("At least one fragment is required")
    for frag in fragments:
        require_non_periodic(frag, context="concatenate_fragments")
    ow_c = True if overwrite_charge is None else overwrite_charge
    ow_s = True if overwrite_spin is None else overwrite_spin
    if len(fragments) == 1:
        atoms = cast(Atoms, fragments[0].copy())
        apply_charge_spin_override(
            atoms, charge=charge, spin=spin, overwrite_charge=ow_c, overwrite_spin=ow_s
        )
        if "bonds" not in getattr(atoms, "info", {}):
            atoms.info["bonds"] = serialize_bonds(get_bonds(atoms))
        return atoms

    (
        summed_charge,
        combined_spin,
        any_c_explicit,
        all_singlet_explicit,
        spin_ambiguous,
    ) = _combine_fragment_charge_and_spin(fragments)

    use_override_charge = charge is not None and (ow_c or not any_c_explicit)
    use_override_spin = spin is not None and (ow_s or not all_singlet_explicit)
    if spin_ambiguous and not use_override_spin:
        raise ValueError(
            "Cannot infer total spin multiplicity when combining fragments with explicit "
            "open-shell or partial spin states; pass spin=... (or --default-spin) explicitly."
        )
    resolved_charge = int(charge) if (charge is not None and use_override_charge) else summed_charge
    resolved_spin = int(spin) if (spin is not None and use_override_spin) else combined_spin

    symbols: list[str] = []
    masses_parts: list[np.ndarray] = []
    has_custom_masses = False
    bonds: list[tuple[int, int]] = []
    atom_map: list[int | None] = []
    have_any_map = False
    offset = 0
    total_atoms = sum(len(frag) for frag in fragments)
    assembled_pos: NDArray[np.floating] = np.empty((total_atoms, 3), dtype=float)
    assembled_numbers: list[int] = []

    for frag in fragments:
        frag_symbols = list(frag.get_chemical_symbols())
        frag_numbers = [int(z) for z in frag.get_atomic_numbers()]
        has_custom_masses = has_custom_masses or frag.has("masses")
        masses_parts.append(np.asarray(frag.get_masses(), dtype=float))
        frag_pos = _place_fragment(
            assembled_pos[:offset], assembled_numbers, frag.get_positions(), frag_numbers
        )
        bonds.extend(bond_key(i + offset, j + offset) for i, j in get_bonds(frag))
        frag_map = get_atom_map(frag)
        if frag_map is None:
            atom_map.extend([None] * len(frag))
        else:
            have_any_map = True
            atom_map.extend(frag_map)
        symbols.extend(frag_symbols)
        assembled_pos[offset : offset + len(frag)] = frag_pos
        assembled_numbers.extend(frag_numbers)
        offset += len(frag)

    coords = assembled_pos - assembled_pos.mean(axis=0) if len(assembled_pos) else assembled_pos
    geom = Geometry(atoms=symbols, positions=coords)
    want_charge = use_override_charge or any_c_explicit
    want_spin = (use_override_spin or all_singlet_explicit) and resolved_spin is not None
    if want_charge or want_spin:
        set_explicit_charge_spin(
            geom,
            charge=resolved_charge if want_charge else None,
            spin=resolved_spin if want_spin else None,
        )
    if has_custom_masses and masses_parts:
        geom.set_masses(np.concatenate(masses_parts))
    geom.info["bonds"] = serialize_bonds(bonds)
    geom.info["assembled_from_fragments"] = True
    if have_any_map:
        geom.info["atom_map"] = atom_map
    return geom


def load_complex(
    fragments: Sequence[str],
    *,
    embedder: str = DEFAULT_EMBEDDER,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
    load_one: LoadOne | None = None,
) -> Atoms:
    """Load one or more fragment tokens and assemble them into a complex."""
    if isinstance(fragments, (str, bytes)):
        raise TypeError(
            "fragments must be a sequence of fragment strings (e.g. ['CCO']), not a bare string"
        )
    if not fragments:
        raise ValueError("At least one fragment is required")
    tokens = [tok for item in fragments for tok in split_fragment_token(item)]
    loader = load_structure_or_smiles if load_one is None else load_one
    loaded = [loader(token, embedder=embedder) for token in tokens]
    return concatenate_fragments(
        loaded,
        charge=charge,
        spin=spin,
        overwrite_charge=overwrite_charge,
        overwrite_spin=overwrite_spin,
    )


def align_endpoints(structures: Sequence[Atoms], *, remap: bool = False) -> list[Atoms]:
    """Index-match endpoints and rigidly dock multi-fragment molecules into reactive poses."""
    from famex.io.reaction_align import align_endpoints as _align_endpoints

    return _align_endpoints(structures, remap=remap)


def load_reaction_endpoints(
    reactants: Sequence[str],
    products: Sequence[str] | None = None,
    *,
    embedder: str = DEFAULT_EMBEDDER,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
    remap: bool = False,
) -> list[Atoms]:
    """Load reactant (and optional product) complexes, then align atom indices."""
    if isinstance(reactants, (str, bytes)):
        raise TypeError(
            "reactants must be a sequence of structure/SMILES strings (e.g. ['CCO']), not a bare string"
        )
    if isinstance(products, (str, bytes)):
        raise TypeError(
            "products must be a sequence of structure/SMILES strings (e.g. ['COC']), not a bare string"
        )
    reactant_tokens = list(reactants)
    product_tokens = list(products) if products else []

    if len(reactant_tokens) == 1:
        reaction = split_reaction_smiles(reactant_tokens[0])
        forbid_reaction_smiles_with_product(
            has_reaction_smiles=reaction is not None,
            product_tokens=product_tokens,
        )
        if reaction is not None:
            reactant_tokens, product_tokens = [reaction[0]], [reaction[1]]

    common_kwargs: dict[str, Any] = {
        "embedder": embedder,
        "charge": charge,
        "spin": spin,
        "overwrite_charge": overwrite_charge,
        "overwrite_spin": overwrite_spin,
    }
    atoms_list = [load_complex(reactant_tokens, **common_kwargs)]
    if product_tokens:
        atoms_list.append(load_complex(product_tokens, **common_kwargs))
        atoms_list = align_endpoints(atoms_list, remap=remap)
    return atoms_list

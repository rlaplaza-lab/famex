"""Geometry class for representing molecular structures in FAMEX."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import chemical_symbols
from ase.io import read
from ase.symbols import string2symbols

from famex.analysis.physics_constants import isotope_mass_amu
from famex.backends.constants import DEFAULT_EMBEDDER
from famex.constraints import clone_constraint, remap_constraints
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    extract_charge_spin_from_atoms,
    validate_atoms_info_charge_spin,
)
from famex.core.file_io import write_atoms_safely, write_trajectory_safely
from famex.io.xyz_io import (
    VALID_ELEMENT_SYMBOLS,
    copy_extra_arrays,
    read_xyz_with_metadata,
    replace_comment_keys,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    bond_key,
    optional_int,
    require_finite_positions,
    require_non_periodic,
)

logger = get_famex_logger(__name__)

BOND_METADATA_KEYS: tuple[str, ...] = ("bonds", "formed_bonds", "broken_bonds")
_GAUSSIAN_OPT_RE = re.compile(
    r"\bopt\b(?:\s*=\s*\(([^)]*)\)|\s*\(([^)]*)\)|\s*=\s*([^\s,()]+))?",
    re.IGNORECASE,
)


_HYDROGEN_ISOTOPE_MASS_NUMBERS: dict[str, int] = {"D": 2, "T": 3}
_REORDER_HANDLED_INFO_KEYS: frozenset[str] = frozenset({"atom_map", *BOND_METADATA_KEYS})


def _normalize_hydrogen_isotope_symbols(
    atoms: str | Sequence[Any],
) -> tuple[str | Sequence[Any], list[int] | None]:
    """Normalize ``D``/``T`` symbols in formula strings or symbol sequences to ``H`` + mass numbers."""
    if isinstance(atoms, str):
        try:
            tokens = string2symbols(atoms)
        except ValueError:
            return atoms, None
    elif isinstance(atoms, Sequence) and all(isinstance(sym, str) for sym in atoms):
        tokens = list(atoms)
    else:
        return atoms, None
    if not any(sym in _HYDROGEN_ISOTOPE_MASS_NUMBERS for sym in tokens):
        return atoms, None
    normalized: list[str] = []
    mass_numbers: list[int] = []
    for sym in tokens:
        if (iso := _HYDROGEN_ISOTOPE_MASS_NUMBERS.get(sym)) is not None:
            normalized.append("H")
            mass_numbers.append(iso)
        else:
            normalized.append(sym)
            mass_numbers.append(0)
    return normalized, mass_numbers


def serialize_bonds(bonds: Iterable[Sequence[int]]) -> list[list[int]]:
    """Canonicalize undirected bonds as sorted unique ``[i, j]`` pairs with ``i < j``."""
    return [list(pair) for pair in sorted({bond_key(int(i), int(j)) for i, j in bonds})]


def apply_isotope_masses(
    atoms: Atoms,
    *,
    mass_numbers: Sequence[int] | None = None,
) -> None:
    """Apply positive per-atom isotope mass numbers onto ``atoms``."""
    if (
        mass_numbers is None
        or len(mass_numbers) != len(atoms)
        or not any(iso > 0 for iso in mass_numbers)
    ):
        return
    cur = atoms.get_masses().copy()
    symbols = atoms.get_chemical_symbols()
    for idx, iso in enumerate(mass_numbers):
        if iso > 0:
            cur[idx] = isotope_mass_amu(symbols[idx], int(iso))
    atoms.set_masses(cur)


def _sync_info_comment_token(
    info: dict[str, Any],
    aliases: tuple[str, ...],
    canonical_key: str,
    value: int,
) -> None:
    comment = info.get("comment")
    if not isinstance(comment, str) or not comment.strip():
        return
    updated, replaced = replace_comment_keys(comment, aliases, f"{canonical_key}={value}")
    if replaced:
        info["comment"] = re.sub(r" {2,}", " ", updated).strip()


class Geometry(Atoms):
    """Molecular geometry: an ASE ``Atoms`` object with charge and spin multiplicity."""

    def __init__(
        self,
        atoms: str | list[str] | None = None,
        positions: np.ndarray | None = None,
        charge: int | None = None,
        mult: int | None = None,
        ase_atoms: Atoms | None = None,
        **kwargs: Any,
    ) -> None:
        charge_explicit = charge is not None
        mult_explicit = mult is not None
        resolved_charge = self._validate_charge(charge) if charge is not None else DEFAULT_CHARGE
        resolved_mult = self._validate_mult(mult) if mult is not None else DEFAULT_MULTIPLICITY

        if ase_atoms is not None:
            require_non_periodic(ase_atoms, context="Geometry")
            super().__init__(
                symbols=ase_atoms.get_chemical_symbols(),
                positions=ase_atoms.get_positions(),
                pbc=False,
                **kwargs,
            )
            copy_extra_arrays(ase_atoms, self)
            if ase_atoms.calc is not None:
                self.calc = ase_atoms.calc
            if ase_atoms.constraints:
                self.set_constraint([clone_constraint(c) for c in ase_atoms.constraints])
            if hasattr(ase_atoms, "info") and isinstance(ase_atoms.info, dict) and ase_atoms.info:
                self.info = copy.deepcopy(ase_atoms.info)

            validate_atoms_info_charge_spin(
                ase_atoms, check_charge=not charge_explicit, check_spin=not mult_explicit
            )

            src_charge, src_mult, src_c_present, src_s_present = extract_charge_spin_from_atoms(
                ase_atoms,
                default_charge=DEFAULT_CHARGE,
                default_spin=DEFAULT_MULTIPLICITY,
                return_presence=True,
                strict=False,
            )
            if not charge_explicit and src_c_present:
                resolved_charge, charge_explicit = src_charge, True
            if not mult_explicit and src_s_present:
                if src_mult >= 1:
                    resolved_mult, mult_explicit = src_mult, True
                elif src_mult < 0:
                    self._validate_mult(src_mult)
        elif atoms is not None:
            if positions is None:
                raise ValueError("Must provide 'positions' when constructing Geometry from atoms")
            positions = np.array(positions)
            norm_symbols, isotope_mass_numbers = _normalize_hydrogen_isotope_symbols(atoms)
            super().__init__(symbols=norm_symbols, positions=positions, **kwargs)
            if isotope_mass_numbers is not None and "masses" not in kwargs:
                apply_isotope_masses(self, mass_numbers=isotope_mass_numbers)
        else:
            super().__init__(**kwargs)
        require_non_periodic(self, context="Geometry")
        self.set_cell(np.zeros((3, 3)), scale_atoms=False)
        if ase_atoms is None and isinstance(self.info, dict) and self.info:
            info_charge, info_mult, info_c_pres, info_s_pres = extract_charge_spin_from_atoms(
                self, include_comment=False, return_presence=True
            )
            if not charge_explicit and info_c_pres:
                resolved_charge, charge_explicit = info_charge, True
            if not mult_explicit and info_s_pres:
                if info_mult >= 1:
                    resolved_mult, mult_explicit = info_mult, True
                elif info_mult < 0:
                    self._validate_mult(info_mult)

        self._charge = resolved_charge
        self._mult = resolved_mult
        self._charge_explicit = charge_explicit
        self._mult_explicit = mult_explicit
        if charge is not None:
            self._sync_charge_info(resolved_charge)
        if mult is not None:
            self._sync_mult_info(resolved_mult)
        self._energy: float | None = (
            getattr(ase_atoms, "_energy", None) if ase_atoms is not None else None
        )
        raw_forces = getattr(ase_atoms, "_forces", None) if ase_atoms is not None else None
        self._forces: np.ndarray | None = (
            np.array(raw_forces, copy=True) if raw_forces is not None else None
        )

    @staticmethod
    def _validate_charge(value: int) -> int:
        parsed = optional_int(value)
        if parsed is None:
            raise ValueError(f"Invalid charge value: {value!r}")
        return parsed

    @staticmethod
    def _validate_mult(value: int) -> int:
        parsed = optional_int(value)
        if parsed is None or parsed < 1:
            raise ValueError(f"Invalid spin multiplicity value: {value!r} (must be >= 1)")
        return parsed

    def _sync_charge_info(self, value: int) -> None:
        if isinstance(getattr(self, "info", None), dict):
            self.info["charge"] = value
            _sync_info_comment_token(self.info, ("charge",), "charge", value)

    def _sync_mult_info(self, value: int) -> None:
        if isinstance(getattr(self, "info", None), dict):
            self.info["spin"] = value
            self.info.pop("mult", None)
            self.info.pop("multiplicity", None)
            _sync_info_comment_token(self.info, ("spin", "mult", "multiplicity"), "spin", value)

    @property
    def charge(self) -> int:
        """Total molecular charge."""
        return self._charge

    @charge.setter
    def charge(self, value: int) -> None:
        parsed = self._validate_charge(value)
        self._charge = parsed
        self._charge_explicit = True
        self._sync_charge_info(parsed)

    @property
    def mult(self) -> int:
        """Spin multiplicity (2S + 1)."""
        return self._mult

    @mult.setter
    def mult(self, value: int) -> None:
        parsed = self._validate_mult(value)
        self._mult = parsed
        self._mult_explicit = True
        self._sync_mult_info(parsed)

    @property
    def energy(self) -> float | None:
        """Potential energy in eV; can be set."""
        if self.calc is not None:
            return float(self.get_potential_energy())
        return self._energy

    @energy.setter
    def energy(self, value: float | None) -> None:
        if self.calc is not None:
            raise ValueError(
                "Cannot manually set energy while a calculator is attached; "
                "detach geometry.calc = None first."
            )
        self._energy = value

    def get_forces(self, apply_constraint: bool = True, md: bool = False) -> np.ndarray | None:
        """Return the forces in eV/Å."""
        if self.calc is not None:
            return cast(np.ndarray, super().get_forces(apply_constraint, md))
        if self._forces is None:
            return None
        forces = np.array(self._forces, dtype=float, copy=True)
        if apply_constraint and self.constraints:
            for constraint in self.constraints:
                if callable(adj := getattr(constraint, "adjust_forces", None)):
                    adj(self, forces)
        return forces

    def copy(self) -> Geometry:
        require_non_periodic(self, context="Geometry")
        new_geom = cast(Geometry, super().copy())
        new_geom.set_cell(np.zeros((3, 3)), scale_atoms=False)
        new_geom._charge = self._charge
        new_geom._mult = self._mult
        new_geom._charge_explicit = self._charge_explicit
        new_geom._mult_explicit = self._mult_explicit
        new_geom._energy = self._energy
        new_geom._forces = None if self._forces is None else np.array(self._forces, copy=True)
        new_geom.info = copy.deepcopy(self.info)
        return new_geom

    def with_positions(
        self,
        positions: np.ndarray,
        *,
        charge: int | None = None,
        spin: int | None = None,
        calculator: Any | None = None,
    ) -> Geometry:
        """Return a fresh ``Geometry`` with ``positions``, cloned constraints, and bond metadata."""
        from famex.core.charge_spin import set_explicit_charge_spin

        geom = Geometry(
            atoms=list(self.get_chemical_symbols()),
            positions=np.asarray(positions, dtype=float).copy(),
            pbc=False,
        )
        src_c, src_s, src_c_pres, src_s_pres = extract_charge_spin_from_atoms(
            self, include_comment=False, return_presence=True
        )
        resolved_c = charge if charge is not None else (src_c if src_c_pres else None)
        resolved_s = spin if spin is not None else (src_s if src_s_pres else None)
        if resolved_c is not None or resolved_s is not None:
            set_explicit_charge_spin(geom, charge=resolved_c, spin=resolved_s)
        copy_extra_arrays(self, geom)
        geom.arrays.pop("forces", None)
        if isinstance(getattr(self, "info", None), dict):
            for meta_key in (*BOND_METADATA_KEYS, "atom_map"):
                if meta_key in self.info:
                    geom.info[meta_key] = copy.deepcopy(self.info[meta_key])
        if self.constraints:
            geom.set_constraint([clone_constraint(c) for c in self.constraints])
        if calculator is not None:
            geom.calc = calculator
        return geom

    def reorder_atoms(self, order: Sequence[int]) -> Geometry:
        """Return a copy with atoms reordered; ``order[new] = old``.

        Per-atom arrays in ``atoms.arrays`` are permuted automatically. In ``atoms.info``,
        ``atom_map`` and ``BOND_METADATA_KEYS`` are remapped and ``endpoint_map`` is dropped;
        other ``info`` values are deep-copied verbatim (a warning is emitted if a non-trivial
        reorder encounters unhandled sequence/ndarray entries of length ``len(self)``).
        """
        require_non_periodic(self, context="Geometry")
        order_list = [int(i) for i in order]
        n_atoms = len(self)
        if sorted(order_list) != list(range(n_atoms)):
            raise ValueError(
                f"Permutation must be a rearrangement of 0..{n_atoms - 1}, got {order_list!r}"
            )
        symbols = list(self.get_chemical_symbols())
        positions = self.get_positions()
        geom = Geometry(
            atoms=[symbols[old] for old in order_list],
            positions=positions[order_list],
            pbc=False,
        )
        geom._energy = self._energy
        if self._forces is not None:
            geom._forces = np.array(self._forces[order_list], copy=True)

        copy_extra_arrays(self, geom, order=order_list)
        geom.info.update(copy.deepcopy(self.info))
        geom.info.pop("endpoint_map", None)
        if self._charge_explicit:
            geom.charge = self._charge
        if self._mult_explicit:
            geom.mult = self._mult

        inverse = [0] * n_atoms
        for new, old in enumerate(order_list):
            inverse[old] = new

        if self.constraints:
            remapped_constraints, _ = remap_constraints(
                self.constraints,
                lambda idx: inverse[idx],
                order_list=order_list,
                atoms=self,
                allow_fix_com=True,
            )
            if remapped_constraints:
                geom.set_constraint(remapped_constraints)

        atom_map = geom.info.get("atom_map")
        if atom_map is not None:
            if not isinstance(atom_map, (list, tuple, np.ndarray)) or len(atom_map) != n_atoms:
                raise ValueError(
                    f"atom_map must be a sequence of length {n_atoms}, got {atom_map!r}"
                )
            geom.info["atom_map"] = [atom_map[old] for old in order_list]
        for bond_key_name in BOND_METADATA_KEYS:
            bonds = geom.info.get(bond_key_name)
            if bonds is not None:
                from famex.io.reaction import normalize_bonds

                normalized = normalize_bonds(bonds, n_atoms=n_atoms)
                geom.info[bond_key_name] = serialize_bonds(
                    [(inverse[i], inverse[j]) for i, j in normalized]
                )
        if n_atoms > 0 and order_list != list(range(n_atoms)):
            unhandled = [
                key
                for key, val in geom.info.items()
                if key not in _REORDER_HANDLED_INFO_KEYS
                and isinstance(val, (list, tuple, np.ndarray))
                and len(val) == n_atoms
            ]
            if unhandled:
                logger.warning(
                    "Geometry.reorder_atoms copied unhandled length-%d info key(s) %s "
                    "without reordering; store per-atom data in atoms.arrays to permute "
                    "automatically.",
                    n_atoms,
                    ", ".join(sorted(unhandled)),
                )
        return geom

    def __str__(self) -> str:
        return f"Geometry({len(self)} atoms, charge={self.charge}, mult={self.mult})"

    def __repr__(self) -> str:
        return self.__str__()

    @staticmethod
    def from_smiles(
        smiles: str,
        *,
        seed: int = 0,
        add_h: bool = True,
        embedder: str = DEFAULT_EMBEDDER,
        **kwargs: Any,
    ) -> Geometry:
        """Build one 3D geometry from a SMILES string."""
        from famex.embed.api import smiles_to_atoms

        return cast(
            Geometry,
            smiles_to_atoms(smiles, n_conf=1, seed=seed, add_h=add_h, embedder=embedder, **kwargs),
        )

    @staticmethod
    def from_pubchem(
        query: str,
        *,
        embedder: str = DEFAULT_EMBEDDER,
    ) -> Geometry:
        """Download one geometry from PubChem."""
        from famex.io.pubchem import fetch_pubchem

        return fetch_pubchem(query, embedder=embedder)


def _validate_finite_positions(geom: Geometry, filename: str | Path) -> Geometry:
    require_finite_positions(geom, f"Structure file {filename}")
    return geom


def coerce_single_atoms(
    geom: Atoms | Sequence[Atoms],
    *,
    source_label: str,
) -> Atoms:
    """Coerce a loaded structure or trajectory sequence to a single non-empty ``Atoms``."""
    raw: Any = geom
    if isinstance(raw, Atoms):
        atoms_result = raw
    else:
        if isinstance(raw, (str, bytes)):
            raise TypeError(
                f"Structure {source_label} must be an Atoms or sequence of Atoms, "
                f"got {type(raw).__name__}"
            )
        frames = list(raw)
        if not frames:
            raise ValueError(f"Structure {source_label} contains no frames")
        if len(frames) > 1:
            logger.warning(
                "Structure %s contains %d frames; using the last frame only.",
                source_label,
                len(frames),
            )
        atoms_result = frames[-1]
        if not isinstance(atoms_result, Atoms):
            raise TypeError(
                f"Structure {source_label} frame must be an Atoms instance, "
                f"got {type(atoms_result).__name__}"
            )
    if len(atoms_result) == 0:
        raise ValueError(f"Structure {source_label} has no atoms")
    return atoms_result


def read_geometry(filename: str | Path, **kwargs: Any) -> Geometry | list[Geometry]:
    """Read a structure file into FAMEX geometries."""
    path = Path(filename)
    lower_str = str(path).lower()

    if lower_str.endswith((".xyz", ".extxyz")):
        return read_xyz_with_metadata(path, **kwargs)

    if lower_str.endswith((".gjf", ".com")):
        idx = kwargs.get("index")
        is_all = idx == ":" or idx == slice(None)
        if not kwargs or (set(kwargs) == {"index"} and (idx in (0, -1, None) or is_all)):
            geom, _job_type = _parse_gaussian_input(path, require_opt_route=False)
            validated = _validate_finite_positions(geom, path)
            return [validated] if is_all else validated

    atoms = read(str(path), **kwargs)
    if isinstance(atoms, list):
        return [_validate_finite_positions(Geometry(ase_atoms=atom), path) for atom in atoms]
    return _validate_finite_positions(Geometry(ase_atoms=atoms), path)


def write_geometry(
    geometry: Geometry | Atoms | Sequence[Geometry | Atoms],
    filename: str | Path,
    **kwargs: Any,
) -> None:
    """Write one or more structures to a file."""
    path = Path(filename)
    write_kwargs = dict(kwargs)
    fmt = write_kwargs.pop("format", None)
    raw: Any = geometry
    if isinstance(raw, Atoms):
        write_atoms_safely(raw, path, format=fmt, **write_kwargs)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        write_trajectory_safely(list(raw), path, format=fmt, **write_kwargs)
    else:
        raise TypeError(f"Expected Atoms or sequence of Atoms, got {type(geometry).__name__}")


def _is_charge_mult_line(line: str) -> bool:
    parts = line.strip().split()
    if len(parts) != 2:
        return False
    try:
        int(parts[0])
        return int(parts[1]) >= 1
    except ValueError:
        return False


def _parse_gaussian_symbol(token: str) -> str | None:
    """Return canonical element symbol for a Gaussian atomic-number or symbol token."""
    if token.isdigit():
        atomic_num = int(token)
        return chemical_symbols[atomic_num] if 1 <= atomic_num < len(chemical_symbols) else None
    symbol = token.capitalize()
    return symbol if symbol in VALID_ELEMENT_SYMBOLS else None


def _parse_gaussian_coord_line(
    line: str, *, strict_element: bool
) -> tuple[str, list[float], int] | None:
    """Parse a Gaussian Cartesian coordinate line as ``(symbol, xyz, freeze_flag)``."""
    parts = line.strip().split()
    freeze_flag = 0
    if len(parts) == 4:
        symbol_token, coord_tokens = parts[0].strip(), parts[1:4]
    elif len(parts) == 5:
        try:
            freeze_flag = int(parts[1])
        except ValueError:
            return None
        symbol_token, coord_tokens = parts[0].strip(), parts[2:5]
    else:
        return None

    try:
        pos = [float(tok.replace("D", "e").replace("d", "e")) for tok in coord_tokens]
    except ValueError:
        return None

    symbol = _parse_gaussian_symbol(symbol_token)
    if symbol is None:
        if strict_element:
            kind = "atomic number" if symbol_token.isdigit() else "element symbol"
            raise ValueError(f"Invalid {kind} in Gaussian input: {parts[0]!r}")
        return None
    if strict_element:
        require_finite_positions(pos, "Gaussian input")
    return symbol, pos, freeze_flag


def _classify_gaussian_route(route_line: str, *, require_opt_route: bool) -> str:
    match = _GAUSSIAN_OPT_RE.search(route_line)
    if match is None:
        if not require_opt_route:
            return "single_point"
        raise ValueError("Could not determine job type. Route line must contain 'opt' or 'opt=ts'.")

    opt_spec = next((g for g in match.groups() if g is not None), "")
    saddle_match = re.search(r"\bsaddle\s*=\s*(\d+)\b", opt_spec)
    if saddle_match is not None:
        order = int(saddle_match.group(1))
        if order == 0:
            return "minimize"
        if order != 1:
            if require_opt_route:
                raise ValueError(
                    f"Unsupported higher-order saddle={order} in Gaussian route; only "
                    "first-order transition states ('opt=ts' or 'opt=(saddle=1)') and minima "
                    "('opt') are supported."
                )
            return f"saddle_{order}"
        return "transition_state"
    if re.search(r"\b(?:ts|qst2|qst3|saddle)\b(?!\s*=)", opt_spec):
        return "transition_state"
    return "minimize"


def _parse_gaussian_input(
    filename: str | Path, *, require_opt_route: bool = True
) -> tuple[Geometry, str]:
    path = Path(filename)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        lines = path.read_text(encoding="latin-1").splitlines()

    route_start = next((i for i, line in enumerate(lines) if line.strip().startswith("#")), -1)
    if route_start == -1:
        raise ValueError("Route section (starting with #) not found in Gaussian input.")
    route_end = next(
        (i for i in range(route_start, len(lines)) if not lines[i].strip()), len(lines)
    )
    route_text = " ".join(line.strip().lower() for line in lines[route_start:route_end])
    job_type = _classify_gaussian_route(route_text, require_opt_route=require_opt_route)

    def _next_block(pos: int) -> tuple[int, int]:
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        end = pos
        while end < len(lines) and lines[end].strip():
            end += 1
        return pos, end

    title_start, title_end = _next_block(route_end + 1)
    mol_start, mol_end = _next_block(title_end)

    charge_mult_line_index = (
        next((i for i in range(mol_start, mol_end) if _is_charge_mult_line(lines[i])), -1)
        if mol_start < len(lines)
        else -1
    )
    if charge_mult_line_index == -1:
        charge_mult_line_index = next(
            (
                i
                for i in range(title_start, title_end)
                if _is_charge_mult_line(lines[i])
                and (
                    i + 1 >= title_end
                    or _parse_gaussian_coord_line(lines[i + 1], strict_element=False) is not None
                )
            ),
            -1,
        )
    if charge_mult_line_index == -1:
        raise ValueError("Could not find charge and multiplicity line.")

    cm_parts = lines[charge_mult_line_index].strip().split()
    charge, multiplicity = int(cm_parts[0]), int(cm_parts[1])

    symbols: list[str] = []
    positions: list[list[float]] = []
    frozen_indices: list[int] = []
    for line in lines[charge_mult_line_index + 1 :]:
        if not line.strip():
            break
        parsed = _parse_gaussian_coord_line(line, strict_element=True)
        if parsed is None:
            if _parse_gaussian_symbol(line.strip().split()[0]) is not None:
                raise ValueError(f"Malformed Gaussian coordinate line: {line!r}")
            break
        symbol, pos, freeze_flag = parsed
        if freeze_flag == -1:
            frozen_indices.append(len(symbols))
        symbols.append(symbol)
        positions.append(pos)

    if not symbols:
        raise ValueError("No atomic coordinates found in the input file.")

    geom = Geometry(
        ase_atoms=Atoms(symbols=symbols, positions=positions), charge=charge, mult=multiplicity
    )
    if frozen_indices:
        geom.set_constraint(FixAtoms(indices=frozen_indices))
    return geom, job_type


def read_gaussian_input(filename: str | Path) -> tuple[Geometry, str]:
    """Read a Gaussian input file and determine calculation type."""
    return _parse_gaussian_input(filename, require_opt_route=True)

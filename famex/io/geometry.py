"""Geometry class for representing molecular structures in FAMEX."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixInternals
from ase.data import chemical_symbols
from ase.io import read

from famex.backends.constants import DEFAULT_EMBEDDER
from famex.constraints.constants import MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    extract_charge_spin_from_atoms,
)
from famex.core.file_io import write_atoms_safely
from famex.io.xyz_io import read_xyz_with_metadata, write_xyz_with_metadata
from famex.utils.hessian_ops import optional_int


def _copy_managed_constraint_attrs(source: Any, target: Any) -> Any:
    for attr in (MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR):
        if hasattr(source, attr):
            setattr(target, attr, getattr(source, attr))
    return target


def _sync_info_comment_token(
    info: dict[str, Any],
    aliases: tuple[str, ...],
    canonical_key: str,
    value: int,
) -> None:
    comment = info.get("comment")
    if not isinstance(comment, str) or not comment.strip():
        return
    pattern = re.compile(
        rf"""(?<!\w)(?:{"|".join(re.escape(k) for k in aliases)})=(?:"[^"]*"|'[^']*'|[^\s"';,]+)"""
        r"""(?=\s|$|["';,])""",
        re.IGNORECASE,
    )
    replaced = False

    def _repl(_match: re.Match[str]) -> str:
        nonlocal replaced
        if not replaced:
            replaced = True
            return f"{canonical_key}={value}"
        return ""

    updated = pattern.sub(_repl, comment)
    if replaced:
        info["comment"] = re.sub(r" {2,}", " ", updated).strip()


def _remap_constraints_for_order(
    constraints: Sequence[Any],
    inverse: list[int],
    atoms: Atoms | None = None,
) -> list[Any]:
    """Remap atom-index constraints through ``inverse[old] = new``."""
    n_atoms = len(inverse)
    order_list = [0] * n_atoms
    for old_idx, new_idx in enumerate(inverse):
        order_list[new_idx] = old_idx
    ref_atoms = atoms if atoms is not None else Atoms(numbers=[1] * n_atoms)

    remapped: list[Any] = []
    for constraint in constraints:
        if isinstance(constraint, FixInternals):
            raw_kwargs: dict[str, Any] = {}
            if callable(getattr(constraint, "todict", None)):
                raw_dict = constraint.todict()
                if isinstance(raw_dict, dict) and isinstance(raw_dict.get("kwargs"), dict):
                    raw_kwargs = raw_dict["kwargs"]

            bonds = [
                [val, [inverse[int(i)] for i in idxs]]
                for val, idxs in (raw_kwargs.get("bonds") or [])
            ]
            if raw_kwargs.get("angles_deg"):
                angles_deg = [
                    [val, [inverse[int(i)] for i in idxs]] for val, idxs in raw_kwargs["angles_deg"]
                ]
            elif raw_kwargs.get("angles"):
                angles_deg = [
                    [float(np.degrees(val)), [inverse[int(i)] for i in idxs]]
                    for val, idxs in raw_kwargs["angles"]
                ]
            else:
                angles_deg = []

            if raw_kwargs.get("dihedrals_deg"):
                dihedrals_deg = [
                    [val, [inverse[int(i)] for i in idxs]]
                    for val, idxs in raw_kwargs["dihedrals_deg"]
                ]
            elif raw_kwargs.get("dihedrals"):
                dihedrals_deg = [
                    [float(np.degrees(val)), [inverse[int(i)] for i in idxs]]
                    for val, idxs in raw_kwargs["dihedrals"]
                ]
            else:
                dihedrals_deg = []

            bondcombos = [
                [
                    val,
                    [[inverse[int(term[0])], inverse[int(term[1])], *term[2:]] for term in terms],
                ]
                for val, terms in (raw_kwargs.get("bondcombos") or [])
            ]

            fi_kwargs: dict[str, Any] = {
                "epsilon": raw_kwargs.get("epsilon", getattr(constraint, "epsilon", 1e-7)),
            }
            if "mic" in raw_kwargs or hasattr(constraint, "mic"):
                fi_kwargs["mic"] = bool(raw_kwargs.get("mic", getattr(constraint, "mic", False)))
            if bonds:
                fi_kwargs["bonds"] = bonds
            if angles_deg:
                fi_kwargs["angles_deg"] = angles_deg
            if dihedrals_deg:
                fi_kwargs["dihedrals_deg"] = dihedrals_deg
            if bondcombos:
                fi_kwargs["bondcombos"] = bondcombos
            remapped.append(_copy_managed_constraint_attrs(constraint, FixInternals(**fi_kwargs)))
            continue

        cloned = (
            constraint.copy()
            if callable(getattr(constraint, "copy", None))
            else copy.deepcopy(constraint)
        )
        _copy_managed_constraint_attrs(constraint, cloned)
        shuffle = getattr(cloned, "index_shuffle", None)
        if callable(shuffle):
            try:
                shuffle(ref_atoms, order_list)
                remapped.append(cloned)
                continue
            except NotImplementedError:
                pass
            except IndexError:
                continue

        if hasattr(cloned, "indices"):
            was_array = isinstance(cloned.indices, np.ndarray)
            new_idxs = [inverse[int(i)] for i in cloned.indices]
            cloned.indices = np.asarray(new_idxs, dtype=int) if was_array else new_idxs
            remapped.append(cloned)
        elif hasattr(cloned, "index"):
            was_array = isinstance(cloned.index, np.ndarray)
            new_idxs = [inverse[int(i)] for i in cloned.index]
            cloned.index = np.asarray(new_idxs, dtype=int) if was_array else new_idxs
            remapped.append(cloned)
    return remapped


class Geometry(Atoms):
    """Molecular geometry: an ASE ``Atoms`` object with charge and spin multiplicity."""

    def __init__(
        self,
        atoms: str | list[str] | None = None,
        coords: np.ndarray | None = None,
        positions: np.ndarray | None = None,
        charge: int | None = None,
        mult: int | None = None,
        ase_atoms: Atoms | None = None,
        **kwargs: Any,
    ) -> None:
        charge_explicit = charge is not None
        mult_explicit = mult is not None
        resolved_charge = DEFAULT_CHARGE if charge is None else int(charge)
        resolved_mult = DEFAULT_MULTIPLICITY if mult is None else int(mult)

        if ase_atoms is not None:
            super().__init__(
                symbols=ase_atoms.get_chemical_symbols(),
                positions=ase_atoms.get_positions(),
                cell=ase_atoms.get_cell(),
                pbc=ase_atoms.get_pbc(),
                **kwargs,
            )
            for key, value in ase_atoms.arrays.items():
                if key not in ("numbers", "positions"):
                    self.arrays[key] = np.array(value, copy=True)
            if ase_atoms.calc is not None:
                self.calc = ase_atoms.calc
            if ase_atoms.constraints:
                self.set_constraint([copy.deepcopy(c) for c in ase_atoms.constraints])
            if hasattr(ase_atoms, "info") and isinstance(ase_atoms.info, dict) and ase_atoms.info:
                self.info = copy.deepcopy(ase_atoms.info)

            src_charge, src_mult, src_c_present, src_s_present = extract_charge_spin_from_atoms(
                ase_atoms,
                default_charge=DEFAULT_CHARGE,
                default_spin=DEFAULT_MULTIPLICITY,
                return_presence=True,
            )
            if not charge_explicit and src_c_present:
                resolved_charge = src_charge
                charge_explicit = True
            if not mult_explicit and src_s_present:
                resolved_mult = src_mult
                mult_explicit = True
        elif atoms is not None:
            if coords is not None:
                coords_arr = np.array(coords)
                positions = coords_arr.reshape(-1, 3) if coords_arr.ndim == 1 else coords_arr
            elif positions is not None:
                positions = np.array(positions)
            else:
                raise ValueError("Must provide either 'coords' or 'positions'")

            super().__init__(symbols=atoms, positions=positions, **kwargs)
        else:
            super().__init__(**kwargs)

        self._charge = resolved_charge
        self._mult = resolved_mult
        self._charge_explicit = charge_explicit
        self._mult_explicit = mult_explicit
        if charge is not None and isinstance(getattr(self, "info", None), dict):
            self.info["charge"] = resolved_charge
            _sync_info_comment_token(self.info, ("charge",), "charge", resolved_charge)
        if mult is not None and isinstance(getattr(self, "info", None), dict):
            self.info["spin"] = resolved_mult
            self.info.pop("mult", None)
            self.info.pop("multiplicity", None)
            _sync_info_comment_token(
                self.info, ("spin", "mult", "multiplicity"), "spin", resolved_mult
            )
        self._energy: float | None = None
        self._forces: np.ndarray | None = None

    @property
    def charge(self) -> int:
        """Total molecular charge."""
        return self._charge

    @charge.setter
    def charge(self, value: int) -> None:
        parsed = optional_int(value)
        if parsed is None:
            raise ValueError(f"Invalid charge value: {value!r}")
        self._charge = parsed
        self._charge_explicit = True
        if isinstance(getattr(self, "info", None), dict):
            self.info["charge"] = parsed
            _sync_info_comment_token(self.info, ("charge",), "charge", parsed)

    @property
    def mult(self) -> int:
        """Spin multiplicity (2S + 1)."""
        return self._mult

    @mult.setter
    def mult(self, value: int) -> None:
        parsed = optional_int(value)
        if parsed is None:
            raise ValueError(f"Invalid spin multiplicity value: {value!r}")
        self._mult = parsed
        self._mult_explicit = True
        if isinstance(getattr(self, "info", None), dict):
            self.info["spin"] = parsed
            self.info.pop("mult", None)
            self.info.pop("multiplicity", None)
            self.info.pop("spin_inferred", None)
            _sync_info_comment_token(self.info, ("spin", "mult", "multiplicity"), "spin", parsed)

    @property
    def coords3d(self) -> np.ndarray:
        """Atomic positions in Å as an (N, 3) array; can be set."""
        return np.asarray(self.get_positions())

    @coords3d.setter
    def coords3d(self, positions: np.ndarray) -> None:
        self.set_positions(positions)

    @property
    def coords(self) -> np.ndarray:
        """Atomic positions in Å as a flat array of length 3N; can be set."""
        return self.coords3d.flatten()

    @coords.setter
    def coords(self, coords: np.ndarray) -> None:
        coords_arr = np.array(coords)
        self.coords3d = coords_arr.reshape(-1, 3)

    @property
    def energy(self) -> float | None:
        """Potential energy in eV; can be set."""
        if self.calc is not None:
            energy_val = self.get_potential_energy()
            return float(energy_val) if energy_val is not None else None
        return self._energy

    @energy.setter
    def energy(self, value: float | None) -> None:
        self._energy = value

    def get_forces(self, apply_constraint: bool = True, md: bool = False) -> np.ndarray | None:
        """Return the forces in eV/Å."""
        if self.calc is not None:
            forces = super().get_forces(apply_constraint, md)
            return np.array(forces) if forces is not None else None
        return getattr(self, "_forces", None)

    def copy(self) -> Geometry:
        atoms_copy = super().copy()
        new_geom = Geometry(
            ase_atoms=atoms_copy,
            charge=self._charge if self._charge_explicit else None,
            mult=self._mult if self._mult_explicit else None,
        )
        new_geom._charge = self._charge
        new_geom._mult = self._mult
        new_geom._charge_explicit = self._charge_explicit
        new_geom._mult_explicit = self._mult_explicit
        new_geom._energy = self._energy
        new_geom._forces = None if self._forces is None else np.array(self._forces, copy=True)
        return new_geom

    def reorder_atoms(self, order: Sequence[int]) -> Geometry:
        """Return a copy with atoms reordered; ``order[new] = old``."""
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
            charge=self._charge if self._charge_explicit else None,
            mult=self._mult if self._mult_explicit else None,
            cell=self.get_cell(),
            pbc=self.get_pbc(),
        )
        geom._charge = self._charge
        geom._mult = self._mult
        geom._charge_explicit = self._charge_explicit
        geom._mult_explicit = self._mult_explicit
        geom._energy = self._energy
        if self._forces is not None:
            geom._forces = np.array(self._forces[order_list], copy=True)

        for key, value in self.arrays.items():
            if key not in ("numbers", "positions"):
                geom.arrays[key] = np.array(value[order_list], copy=True)
        geom.info.update(copy.deepcopy(self.info))

        inverse = [0] * n_atoms
        for new, old in enumerate(order_list):
            inverse[old] = new

        if self.constraints:
            remapped_constraints = _remap_constraints_for_order(
                self.constraints, inverse, atoms=self
            )
            if remapped_constraints:
                geom.set_constraint(remapped_constraints)

        maps = geom.info.get("atom_maps")
        if maps is not None:
            geom.info["atom_maps"] = [maps[old] for old in order_list]
        atom_map = geom.info.get("atom_map")
        if atom_map is not None:
            geom.info["atom_map"] = [atom_map[old] for old in order_list]
        bonds = geom.info.get("bonds")
        if bonds is not None:
            remapped: list[list[int]] = []
            for pair in bonds:
                i, j = int(pair[0]), int(pair[1])
                if not (0 <= i < n_atoms and 0 <= j < n_atoms) or i == j:
                    raise ValueError(f"Invalid bond atom indices {(i, j)!r} for {n_atoms} atoms")
                a, b = inverse[i], inverse[j]
                remapped.append([a, b] if a < b else [b, a])
            geom.info["bonds"] = sorted(remapped)
        return geom

    def __str__(self) -> str:
        return f"Geometry({len(self)} atoms, charge={self.charge}, mult={self.mult})"

    def __repr__(self) -> str:
        return self.__str__()

    @classmethod
    def from_smiles(
        cls,
        smiles: str,
        *,
        seed: int = 0,
        add_h: bool = True,
        embedder: str = DEFAULT_EMBEDDER,
    ) -> Geometry:
        """Build one 3D geometry from a SMILES string."""
        from famex.embed.api import smiles_to_atoms

        return smiles_to_atoms(smiles, n_conf=1, seed=seed, add_h=add_h, embedder=embedder)

    @classmethod
    def from_pubchem(
        cls,
        query: str,
        *,
        embedder: str = DEFAULT_EMBEDDER,
    ) -> Geometry:
        """Download one geometry from PubChem."""
        from famex.io.pubchem import fetch_pubchem

        return fetch_pubchem(query, embedder=embedder)


def _validate_finite_positions(geom: Geometry, filename: str | Path) -> Geometry:
    pos = geom.get_positions()
    if pos.size and not np.all(np.isfinite(pos)):
        raise ValueError(f"Structure file {filename} contains non-finite (NaN or Inf) coordinates")
    return geom


def read_geometry(filename: str | Path, **kwargs: Any) -> Geometry | list[Geometry]:
    """Read a structure file into FAMEX geometries."""
    path = Path(filename)
    path_str = str(path)
    lower_str = path_str.lower()

    if lower_str.endswith((".xyz", ".extxyz")):
        return read_xyz_with_metadata(path, **kwargs)

    if lower_str.endswith((".gjf", ".com")) and not kwargs:
        geom, _job_type = _parse_gaussian_input(path, require_opt_route=False)
        return _validate_finite_positions(geom, path)

    atoms = read(path_str, **kwargs)
    if isinstance(atoms, list):
        return [_validate_finite_positions(Geometry(ase_atoms=atom), path) for atom in atoms]
    return _validate_finite_positions(Geometry(ase_atoms=atoms), path)


def write_geometry(geometry: Geometry | Atoms, filename: str | Path, **kwargs: Any) -> None:
    """Write a structure to a file."""
    path = Path(filename)

    if str(path).lower().endswith((".xyz", ".extxyz")):
        energy = kwargs.pop("energy", None)
        write_xyz_with_metadata(geometry, path, energy=energy, **kwargs)
        return

    write_atoms_safely(geometry, path, format=kwargs.get("format"))


def _is_charge_mult_line(line: str) -> bool:
    parts = line.strip().split()
    if len(parts) != 2:
        return False
    try:
        int(parts[0])
        mult = int(parts[1])
    except ValueError:
        return False
    return mult >= 1


def _parse_gaussian_float(token: str) -> float:
    return float(token.replace("D", "e").replace("d", "e"))


def _looks_like_gaussian_coord_line(line: str) -> bool:
    parts = line.strip().split()
    if len(parts) == 4:
        coord_tokens = parts[1:4]
    elif len(parts) == 5:
        try:
            int(parts[1])
        except ValueError:
            return False
        coord_tokens = parts[2:5]
    else:
        return False
    sym = parts[0].strip()
    if sym.isdigit():
        if not (1 <= int(sym) < len(chemical_symbols)):
            return False
    elif sym.capitalize() not in chemical_symbols[1:]:
        return False
    try:
        for tok in coord_tokens:
            _parse_gaussian_float(tok)
    except ValueError:
        return False
    return True


def _parse_gaussian_input(
    filename: str | Path, *, require_opt_route: bool = True
) -> tuple[Geometry, str]:
    path = Path(filename)
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        with open(path, encoding="latin-1") as f:
            lines = f.readlines()

    route_lines: list[str] = []
    route_start = -1
    route_end = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if route_start == -1:
            if stripped.startswith("#"):
                route_start = i
                route_lines.append(stripped.lower())
        else:
            if not stripped:
                route_end = i
                break
            route_lines.append(stripped.lower())

    if route_start == -1:
        msg = "Route section (starting with #) not found in Gaussian input."
        raise ValueError(msg)

    if route_end == -1:
        route_end = route_start + len(route_lines)
    route_line = " ".join(route_lines)

    higher_saddle_match = re.search(
        r"\bopt\s*(?:=\s*\([^)]*\bsaddle\s*=\s*(\d+)\b[^)]*\)"
        r"|=\s*saddle\s*=\s*(\d+)\b"
        r"|\([^)]*\bsaddle\s*=\s*(\d+)\b[^)]*\))",
        route_line,
    )
    higher_saddle_order = (
        int(next(g for g in higher_saddle_match.groups() if g is not None))
        if higher_saddle_match is not None
        else None
    )

    if higher_saddle_order is not None and higher_saddle_order != 1:
        if require_opt_route:
            msg = (
                f"Unsupported higher-order saddle={higher_saddle_order} in Gaussian route; "
                "only first-order transition states ('opt=ts' or 'opt=(saddle=1)') and minima "
                "('opt') are supported."
            )
            raise ValueError(msg)
        job_type = f"saddle_{higher_saddle_order}"
    elif re.search(
        r"\bopt\s*(?:=\s*\([^)]*\b(?:ts|qst2|qst3|saddle(?:\s*=\s*1)?)\b(?!\s*=)[^)]*\)"
        r"|=\s*(?:ts|qst2|qst3|saddle(?:\s*=\s*1)?)\b(?!\s*=)"
        r"|\([^)]*\b(?:ts|qst2|qst3|saddle(?:\s*=\s*1)?)\b(?!\s*=)[^)]*\))",
        route_line,
    ):
        job_type = "transition_state"
    elif re.search(r"\bopt\b", route_line):
        job_type = "minimize"
    elif not require_opt_route:
        job_type = "single_point"
    else:
        msg = "Could not determine job type. Route line must contain 'opt' or 'opt=ts'."
        raise ValueError(msg)

    title_start = route_end + 1
    while title_start < len(lines) and not lines[title_start].strip():
        title_start += 1
    title_end = title_start
    while title_end < len(lines) and lines[title_end].strip():
        title_end += 1
    mol_start = title_end
    while mol_start < len(lines) and not lines[mol_start].strip():
        mol_start += 1

    charge_mult_line_index = -1
    if mol_start < len(lines):
        # Standard Gaussian layout: blank line separates title block from molecule specification.
        # Never scan back into the title block so a two-integer title line is not misparsed.
        for i in range(mol_start, len(lines)):
            if not lines[i].strip():
                break
            if _is_charge_mult_line(lines[i]):
                charge_mult_line_index = i
                break
    else:
        # Compact layout without blank line after title: first non-blank line is title.
        for i in range(title_start + 1, title_end):
            if _is_charge_mult_line(lines[i]) and (
                i + 1 >= title_end or _looks_like_gaussian_coord_line(lines[i + 1])
            ):
                charge_mult_line_index = i
                break

    if charge_mult_line_index == -1:
        msg = "Could not find charge and multiplicity line."
        raise ValueError(msg)

    parts = lines[charge_mult_line_index].strip().split()
    charge = int(parts[0])
    multiplicity = int(parts[1])
    if multiplicity < 1:
        raise ValueError(f"Invalid spin multiplicity in Gaussian input: {multiplicity}")

    coord_lines = lines[charge_mult_line_index + 1 :]
    symbols: list[str] = []
    positions: list[list[float]] = []
    frozen_indices: list[int] = []
    for line in coord_lines:
        parts = line.strip().split()
        if not parts:
            break
        freeze_flag = 0
        if len(parts) == 4:
            symbol_token = parts[0].strip()
            coord_tokens = parts[1:4]
        elif len(parts) == 5:
            try:
                freeze_flag = int(parts[1])
            except ValueError:
                break
            symbol_token = parts[0].strip()
            coord_tokens = parts[2:5]
        else:
            break
        try:
            pos = [_parse_gaussian_float(p) for p in coord_tokens]
        except ValueError:
            break
        if symbol_token.isdigit():
            atomic_num = int(symbol_token)
            if 1 <= atomic_num < len(chemical_symbols):
                symbol_token = chemical_symbols[atomic_num]
            else:
                msg = f"Invalid atomic number in Gaussian input: {symbol_token!r}"
                raise ValueError(msg)
        else:
            symbol_token = symbol_token.capitalize()
            if symbol_token not in chemical_symbols[1:]:
                msg = f"Invalid element symbol in Gaussian input: {parts[0]!r}"
                raise ValueError(msg)
        if not all(np.isfinite(pos)):
            raise ValueError("Gaussian input contains non-finite atomic coordinates.")
        if freeze_flag == -1:
            frozen_indices.append(len(symbols))
        symbols.append(symbol_token)
        positions.append(pos)

    if not symbols:
        msg = "No atomic coordinates found in the input file."
        raise ValueError(msg)

    atoms = Atoms(symbols=symbols, positions=positions)
    geom = Geometry(ase_atoms=atoms, charge=charge, mult=multiplicity)
    if frozen_indices:
        geom.set_constraint(FixAtoms(indices=frozen_indices))
    geom.info["charge"] = charge
    geom.info["spin"] = multiplicity
    return geom, job_type


def read_gaussian_input(filename: str | Path) -> tuple[Geometry, str]:
    """Read a Gaussian input file and determine calculation type."""
    return _parse_gaussian_input(filename, require_opt_route=True)

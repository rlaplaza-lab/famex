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

from famex.core.file_io import write_atoms_safely
from famex.io.xyz_io import parse_xyz_comment, read_xyz_with_metadata, write_xyz_with_metadata
from famex.utils.hessian_ops import optional_int


def _remap_constraints_for_order(constraints: Sequence[Any], inverse: list[int]) -> list[Any]:
    """Remap supported atom-index constraints through ``inverse[old] = new``."""
    remapped: list[Any] = []
    for constraint in constraints:
        if isinstance(constraint, FixAtoms):
            new_indices = sorted(inverse[int(idx)] for idx in constraint.get_indices())
            remapped.append(FixAtoms(indices=new_indices))
        elif isinstance(constraint, FixInternals):
            bonds = [
                [val, [inverse[int(i)] for i in idxs]] for val, idxs in (constraint.bonds or [])
            ]
            angles = [
                [val, [inverse[int(i)] for i in idxs]] for val, idxs in (constraint.angles or [])
            ]
            dihedrals = [
                [val, [inverse[int(i)] for i in idxs]] for val, idxs in (constraint.dihedrals or [])
            ]
            remapped.append(
                FixInternals(
                    bonds=bonds or None,
                    angles_deg=None,
                    dihedrals_deg=None,
                    angles=angles or None,
                    dihedrals=dihedrals or None,
                    epsilon=getattr(constraint, "epsilon", 1e-7),
                )
            )
        elif hasattr(constraint, "indices") and hasattr(constraint, "copy"):
            cloned = copy.deepcopy(constraint)
            with_new = [inverse[int(i)] for i in cloned.indices]
            cloned.indices = with_new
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
        resolved_charge = 0 if charge is None else int(charge)
        resolved_mult = 1 if mult is None else int(mult)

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

            if isinstance(ase_atoms, Geometry):
                src_charge_explicit = bool(getattr(ase_atoms, "_charge_explicit", False))
                src_mult_explicit = bool(getattr(ase_atoms, "_mult_explicit", False))
                if (not charge_explicit or resolved_charge == 0) and src_charge_explicit:
                    resolved_charge = ase_atoms.charge
                    charge_explicit = True
                if (not mult_explicit or resolved_mult == 1) and src_mult_explicit:
                    resolved_mult = ase_atoms.mult
                    mult_explicit = True

            if hasattr(ase_atoms, "info") and isinstance(ase_atoms.info, dict) and ase_atoms.info:
                self.info = copy.deepcopy(ase_atoms.info)
                comment = ase_atoms.info.get("comment")
                comment_meta = parse_xyz_comment(comment) if isinstance(comment, str) else {}

                if not charge_explicit or resolved_charge == 0:
                    info_charge = optional_int(ase_atoms.info.get("charge"))
                    if info_charge is None and "charge" in comment_meta:
                        info_charge = optional_int(comment_meta["charge"])
                    if info_charge is not None:
                        resolved_charge = info_charge
                        charge_explicit = True

                if not mult_explicit or resolved_mult == 1:
                    info_spin: int | None = None
                    for key in ("spin", "mult", "multiplicity"):
                        if key in ase_atoms.info:
                            info_spin = optional_int(ase_atoms.info.get(key))
                            if info_spin is not None:
                                break
                    if info_spin is None and "spin" in comment_meta:
                        info_spin = optional_int(comment_meta["spin"])
                    if info_spin is not None:
                        resolved_mult = info_spin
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
            remapped_constraints = _remap_constraints_for_order(self.constraints, inverse)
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
        embedder: str = "pysmiles",
    ) -> Geometry:
        """Build one 3D geometry from a SMILES string."""
        from famex.embed.api import smiles_to_atoms

        return smiles_to_atoms(smiles, n_conf=1, seed=seed, add_h=add_h, embedder=embedder)

    @classmethod
    def from_pubchem(
        cls,
        query: str,
        *,
        embedder: str = "pysmiles",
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

    if re.search(
        r"\bopt\s*(?:=\s*\([^)]*\b(?:ts|saddle)\b[^)]*\)|=\s*(?:ts|saddle)\b|\([^)]*\b(?:ts|saddle)\b[^)]*\))",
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

    idx = route_end + 1
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    while idx < len(lines) and lines[idx].strip():
        idx += 1
    while idx < len(lines) and not lines[idx].strip():
        idx += 1

    charge_mult_line_index = -1
    for scan_start in (idx, route_end + 1):
        for i in range(scan_start, len(lines)):
            if _is_charge_mult_line(lines[i]):
                charge_mult_line_index = i
                break
        if charge_mult_line_index != -1:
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
    symbols = []
    positions = []
    for line in coord_lines:
        parts = line.strip().split()
        if not parts:
            break
        if len(parts) == 4:
            symbol_token = parts[0]
            coord_tokens = parts[1:4]
        elif len(parts) == 5:
            try:
                int(parts[1])
            except ValueError:
                break
            symbol_token = parts[0]
            coord_tokens = parts[2:5]
        else:
            break
        if symbol_token.isdigit():
            atomic_num = int(symbol_token)
            if 1 <= atomic_num < len(chemical_symbols):
                symbol_token = chemical_symbols[atomic_num]
            else:
                msg = f"Invalid atomic number in Gaussian input: {symbol_token!r}"
                raise ValueError(msg)
        try:
            pos = [_parse_gaussian_float(p) for p in coord_tokens]
        except ValueError:
            break
        if not all(np.isfinite(pos)):
            raise ValueError("Gaussian input contains non-finite atomic coordinates.")
        symbols.append(symbol_token)
        positions.append(pos)

    if not symbols:
        msg = "No atomic coordinates found in the input file."
        raise ValueError(msg)

    atoms = Atoms(symbols=symbols, positions=positions)
    geom = Geometry(ase_atoms=atoms, charge=charge, mult=multiplicity)
    geom.info["charge"] = charge
    geom.info["spin"] = multiplicity
    return geom, job_type


def read_gaussian_input(filename: str | Path) -> tuple[Geometry, str]:
    """Read a Gaussian input file and determine calculation type."""
    return _parse_gaussian_input(filename, require_opt_route=True)

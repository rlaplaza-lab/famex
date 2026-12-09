"""Geometry class for representing molecular structures in FAMEX."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import read

from famex.core.file_io import write_atoms_safely
from famex.io.xyz_io import read_xyz_with_metadata, write_xyz_with_metadata


class Geometry(Atoms):
    """Molecular geometry: an ASE ``Atoms`` object with charge and spin multiplicity.

    Build it from an existing ``Atoms`` object (``ase_atoms``) or from element
    symbols plus coordinates (``atoms`` with ``coords`` or ``positions``).

    Parameters
    ----------
    atoms : str or list[str], optional
        Element symbols, e.g. ``["O", "H", "H"]``.
    coords : np.ndarray, optional
        Coordinates in Å, flat (3N) or shaped (N, 3).
    positions : np.ndarray, optional
        Coordinates in Å, shaped (N, 3). Used when ``coords`` is not given.
    charge : int, default 0
        Total charge. Overridden by ``ase_atoms.info["charge"]`` when present.
    mult : int, default 1
        Spin multiplicity. Overridden by ``ase_atoms.info["spin"]`` when present.
    ase_atoms : Atoms, optional
        Structure to copy symbols, positions, cell, calculator and ``info`` from.
    **kwargs
        Passed to :class:`ase.Atoms`.

    Raises
    ------
    ValueError
        If ``atoms`` is given without ``coords`` or ``positions``.

    """

    def __init__(
        self,
        atoms: str | list[str] | None = None,
        coords: np.ndarray | None = None,
        positions: np.ndarray | None = None,
        charge: int = 0,
        mult: int = 1,
        ase_atoms: Atoms | None = None,
        **kwargs: Any,
    ) -> None:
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
                self.set_constraint(ase_atoms.constraints)
            if hasattr(ase_atoms, "info") and ase_atoms.info:
                self.info = copy.deepcopy(ase_atoms.info)
                if "charge" in ase_atoms.info:
                    charge = ase_atoms.info["charge"]
                if "spin" in ase_atoms.info:
                    mult = ase_atoms.info["spin"]
        elif atoms is not None:
            if coords is not None:
                coords = np.array(coords)
                positions = coords.reshape(-1, 3) if coords.ndim == 1 else coords
            elif positions is not None:
                positions = np.array(positions)
            else:
                raise ValueError("Must provide either 'coords' or 'positions'")

            super().__init__(symbols=atoms, positions=positions, **kwargs)
        else:
            super().__init__(**kwargs)

        self.charge = charge
        self.mult = mult
        self._energy: float | None = None
        self._forces: np.ndarray | None = None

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
        coords = np.array(coords)
        self.coords3d = coords.reshape(-1, 3)

    @property
    def energy(self) -> float | None:
        """Potential energy in eV; can be set.

        Taken from the attached calculator when there is one, otherwise the stored
        value (``None`` if never set).

        """
        if self.calc is not None:
            energy_val = self.get_potential_energy()
            return float(energy_val) if energy_val is not None else None
        return self._energy

    @energy.setter
    def energy(self, value: float | None) -> None:
        self._energy = value

    def get_forces(self, apply_constraint: bool = True, md: bool = False) -> np.ndarray | None:
        """Return the forces in eV/Å.

        Uses the attached calculator when there is one; otherwise returns the
        stored forces. Calculator failures propagate.

        Parameters
        ----------
        apply_constraint : bool, default True
            Apply the structure's constraints to the forces.
        md : bool, default False
            Passed to :meth:`ase.Atoms.get_forces`.

        Returns
        -------
        np.ndarray or None
            Forces with shape (N, 3), or ``None`` if none are available.

        """
        if self.calc is not None:
            forces = super().get_forces(apply_constraint, md)
            return np.array(forces) if forces is not None else None
        return getattr(self, "_forces", None)

    def copy(self) -> Geometry:
        atoms_copy = super().copy()
        new_geom = Geometry(ase_atoms=atoms_copy, charge=self.charge, mult=self.mult)
        new_geom.charge = self.charge
        new_geom.mult = self.mult
        new_geom._energy = self._energy
        new_geom._forces = None if self._forces is None else np.array(self._forces, copy=True)
        return new_geom

    def reorder_atoms(self, order: Sequence[int]) -> Geometry:
        """Return a copy with atoms reordered; ``order[new] = old``."""
        order_list = list(order)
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
            charge=self.charge,
            mult=self.mult,
            cell=self.get_cell(),
            pbc=self.get_pbc(),
        )
        for key, value in self.arrays.items():
            if key not in ("numbers", "positions"):
                geom.arrays[key] = np.array(value[order_list], copy=True)
        geom.info.update(copy.deepcopy(self.info))
        maps = geom.info.get("atom_maps")
        if maps is not None:
            geom.info["atom_maps"] = [maps[old] for old in order_list]
        atom_map = geom.info.get("atom_map")
        if atom_map is not None:
            geom.info["atom_map"] = [atom_map[old] for old in order_list]
        bonds = geom.info.get("bonds")
        if bonds is not None:
            inverse = [0] * n_atoms
            for new, old in enumerate(order_list):
                inverse[old] = new
            remapped: list[list[int]] = []
            for pair in bonds:
                i, j = int(pair[0]), int(pair[1])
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
        """Build one 3D geometry from a SMILES string.

        Parameters
        ----------
        smiles : str
            OpenSMILES string.
        seed : int, default 0
            Seed for distance sampling.
        add_h : bool, default True
            Add implicit hydrogens before embedding.
        embedder : {"pysmiles", "rdkit"}, default "pysmiles"
            ``pysmiles`` is UFF distance geometry (``pip install famex[smiles]``).
            ``rdkit`` is ETKDGv3 (``pip install famex[rdkit]``).

        Returns
        -------
        Geometry
            One conformer. Charge and multiplicity come from the SMILES graph
            (odd electron counts use multiplicity 2).
        """
        # Circular: embed.api imports Geometry.
        from famex.embed.api import smiles_to_atoms

        return smiles_to_atoms(smiles, n_conf=1, seed=seed, add_h=add_h, embedder=embedder)

    @classmethod
    def from_pubchem(
        cls,
        query: str,
        *,
        embedder: str = "pysmiles",
    ) -> Geometry:
        """Download one geometry from PubChem.

        Parameters
        ----------
        query : str
            Compound name, CID, or a ``pubchem:`` / ``cid:`` prefixed form.
        embedder : {"pysmiles", "rdkit"}, default "pysmiles"
            Used when PubChem has no computed 3D conformer.

        Returns
        -------
        Geometry
        """
        # Circular: pubchem imports Geometry.
        from famex.io.pubchem import fetch_pubchem

        return fetch_pubchem(query, embedder=embedder)


def read_geometry(filename: str | Path, **kwargs: Any) -> Geometry | list[Geometry]:
    """Read a structure file into FAMEX geometries.

    XYZ files are read with :func:`~famex.io.xyz_io.read_xyz_with_metadata`, which
    also parses ``charge``/``spin`` from the comment line. Other formats are read
    with :func:`ase.io.read`.

    Parameters
    ----------
    filename : str or Path
        Path to the structure file (any format supported by ASE).
    **kwargs
        Extra options. For XYZ files, ``frame`` selects ``"first"``, ``"last"``
        (default; see :func:`~famex.io.xyz_io.read_xyz_with_metadata`), ``"all"``
        or an integer index. Other keywords go to the reader.

    Returns
    -------
    Geometry or list[Geometry]
        One geometry, or a list when several frames are selected.

    """
    path = Path(filename)
    path_str = str(path)

    if path_str.lower().endswith(".xyz"):
        return read_xyz_with_metadata(path, **kwargs)

    atoms = read(path_str, **kwargs)
    if isinstance(atoms, list):
        return [Geometry(ase_atoms=atom) for atom in atoms]
    return Geometry(ase_atoms=atoms)


def write_geometry(geometry: Geometry | Atoms, filename: str | Path, **kwargs: Any) -> None:
    """Write a structure to a file.

    XYZ files are written with :func:`~famex.io.xyz_io.write_xyz_with_metadata`,
    so charge, spin and energy are stored in the comment line. Other formats use
    :func:`~famex.core.file_io.write_atoms_safely`.

    Parameters
    ----------
    geometry : Geometry or Atoms
        Structure to write.
    filename : str or Path
        Output path; the format is taken from the extension.
    **kwargs
        Extra options. For XYZ files, ``energy`` (eV) is added to the comment line.
        For other formats, ``format`` is forwarded to the safe writer.

    """
    path = Path(filename)

    if str(path).lower().endswith(".xyz"):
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
        int(parts[1])
    except ValueError:
        return False
    return True


def read_gaussian_input(filename: str | Path) -> tuple[Geometry, str]:
    """Read a Gaussian input file and determine calculation type."""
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
    else:
        msg = "Could not determine job type. Route line must contain 'opt' or 'opt=ts'."
        raise ValueError(msg)

    # Advance past the title section and its terminating blank line before
    # scanning for charge and multiplicity; fall back to scanning from
    # route_end + 1 only if no blank line separates title and charge/mult.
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
            pos = [float(p) for p in coord_tokens]
        except ValueError:
            break
        symbols.append(symbol_token)
        positions.append(pos)

    if not symbols:
        msg = "No atomic coordinates found in the input file."
        raise ValueError(msg)

    atoms = Atoms(symbols=symbols, positions=positions)
    return Geometry(ase_atoms=atoms, charge=charge, mult=multiplicity), job_type

"""Custom XYZ file I/O with metadata preservation and validation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read as ase_read
from ase.io import write as ase_write
from scipy.spatial.distance import pdist

from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import optional_int
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import validate_output_path

if TYPE_CHECKING:
    from famex.io.geometry import Geometry

logger = get_famex_logger(__name__)
_VALID_SYMBOLS: frozenset[str] = frozenset(atomic_numbers.keys())


def _raise_xyz_write_error(filename: Path | str, error: Exception, *, data_error: bool) -> None:
    if data_error:
        logger.debug("Failed to write XYZ file %s: data format error", filename, exc_info=True)
        detail = "This may indicate invalid or corrupted structure data."
    else:
        logger.debug("Failed to write XYZ file %s: file system error", filename, exc_info=True)
        detail = (
            "This may be due to file system permissions, insufficient disk space, "
            "or an invalid file path."
        )
    msg = f"Failed to write XYZ file {filename}: {error}. {detail}"
    raise OSError(msg) from error


def parse_xyz_comment(comment: str) -> dict[str, Any]:
    """Parse XYZ comment line for metadata (supports key=value pairs)."""
    metadata: dict[str, Any] = {}
    if not comment or not comment.strip():
        return metadata

    pattern = r"(\w+)=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    matches = re.findall(pattern, comment)

    for key, value in matches:
        key = key.lower()
        if "." in value or "e" in value.lower():
            metadata[key] = float(value)
        else:
            metadata[key] = int(value)

    return metadata


def format_xyz_comment(atoms: Atoms, energy: float | None = None) -> str:
    """Build the XYZ comment line for a structure.

    Parameters
    ----------
    atoms : Atoms
        Structure whose charge, spin and ``info`` entries (``iteration``, ``image``,
        ``step``, ``mode``, ``frequency``) are written.
    energy : float, optional
        Energy in eV to include.

    Returns
    -------
    str
        Space-separated ``key=value`` pairs, or ``"FAMEX structure"`` when there is
        no metadata.

    """
    parts = []

    charge = None
    spin = None

    if hasattr(atoms, "charge"):
        charge = optional_int(atoms.charge)

    if hasattr(atoms, "mult"):
        spin = optional_int(atoms.mult)

    info = atoms.info if hasattr(atoms, "info") and atoms.info else {}
    if charge is None and "charge" in info:
        charge = optional_int(info["charge"])
    if spin is None and "spin" in info:
        spin = optional_int(info["spin"])

    if charge is not None:
        parts.append(f"charge={charge}")
    if spin is not None:
        parts.append(f"spin={spin}")

    if energy is None and info and "energy" in info:
        try:
            energy = float(info["energy"])
        except (TypeError, ValueError):
            energy = None
    if energy is None and getattr(atoms, "calc", None) is not None:
        try:
            energy = float(atoms.get_potential_energy())
        except CALCULATION_ERRORS:
            energy = None
    if energy is not None:
        parts.append(f"energy={energy:.6f}")

    for key in ("iteration", "image", "step", "mode"):
        if key not in info:
            continue
        coerced = optional_int(info[key])
        if coerced is not None:
            parts.append(f"{key}={coerced}")

    if "frequency" in info:
        try:
            parts.append(f"frequency={float(info['frequency']):.6f}")
        except (TypeError, ValueError):
            pass

    if not parts:
        parts.append("FAMEX structure")

    return " ".join(parts)


def validate_xyz_structure(atoms: Atoms, strict: bool = False) -> list[str]:
    """Check a structure for common problems.

    Parameters
    ----------
    atoms : Atoms
        Structure to check.
    strict : bool, default False
        Also check that the charge and spin multiplicity in ``atoms.info`` are
        sensible.

    Returns
    -------
    list[str]
        Description of each problem found (empty, unknown elements, NaN or
        infinite coordinates, atoms closer than 0.1 Å, coordinates beyond 1000 Å).
        An empty list means no problems.

    """
    issues = []

    if len(atoms) == 0:
        issues.append("Structure has no atoms")
        return issues

    invalid_symbols = set(atoms.get_chemical_symbols()) - _VALID_SYMBOLS
    if invalid_symbols:
        issues.append(f"Invalid atomic symbols: {sorted(invalid_symbols)}")

    positions = atoms.get_positions()
    if positions.size == 0:
        issues.append("No atomic coordinates found")
        return issues

    if not np.all(np.isfinite(positions)):
        if np.any(np.isnan(positions)):
            issues.append("NaN coordinates detected")
        if np.any(np.isinf(positions)):
            issues.append("Infinite coordinates detected")
    else:
        max_distance = np.max(np.linalg.norm(positions, axis=1))
        if max_distance > 1000.0:
            issues.append(f"Very large coordinates detected (max distance: {max_distance:.1f} Å)")

        if len(atoms) > 1:
            pair_distances = pdist(positions)
            min_distance = float(np.min(pair_distances)) if pair_distances.size else float("inf")
            if min_distance < 0.1:
                issues.append(f"Atoms very close together (min distance: {min_distance:.3f} Å)")

    if strict and hasattr(atoms, "info") and atoms.info:
        spin_raw = atoms.info.get("spin")
        if spin_raw is not None:
            spin = optional_int(spin_raw)
            if spin is None or spin < 1:
                issues.append(f"Invalid spin multiplicity: {spin_raw} (must be >= 1)")
        charge_raw = atoms.info.get("charge")
        if charge_raw is not None:
            charge = optional_int(charge_raw)
            if charge is None:
                issues.append(f"Invalid charge: {charge_raw}")
            elif abs(charge) > 100:
                issues.append(f"Unusual charge: {charge}")

    return issues


def read_xyz_with_metadata(
    filename: str | Path,
    frame: str | int = "last",
    validate: bool = True,
    **kwargs: Any,
) -> Geometry | list[Geometry]:
    """Read an XYZ file, including charge, spin and energy from the comment line.

    Parameters
    ----------
    filename : str or Path
        Path to the XYZ file.
    frame : str or int, default "last"
        Frame to read: ``"first"``, ``"last"``, ``"all"`` or an integer index.
    validate : bool, default True
        Log a warning for structural problems found by
        :func:`validate_xyz_structure`.
    **kwargs
        Passed to :func:`ase.io.read`.

    Returns
    -------
    Geometry or list[Geometry]
        One geometry, or a list when ``frame="all"``.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file cannot be read, is empty, or ``frame`` is invalid.

    """
    filename = Path(filename)
    if not filename.exists():
        logger.debug("XYZ file not found: %s", filename)
        raise FileNotFoundError(f"XYZ file not found: {filename}")

    if frame == "all":
        ase_index: int | str = ":"
    elif frame == "first":
        ase_index = 0
    elif frame == "last":
        ase_index = -1
    elif isinstance(frame, int) and not isinstance(frame, bool):
        if frame < 0:
            logger.debug("Frame index %d out of range for file %s", frame, filename)
            raise ValueError(f"Frame index {frame} out of range")
        ase_index = frame
    else:
        logger.debug("Invalid frame selection '%s' for file %s", frame, filename)
        raise ValueError(f"Invalid frame selection: {frame}")

    try:
        # Single-frame ASE indices avoid parsing later frames; ":" still reads all.
        atoms_list = ase_read(str(filename), ase_index, **kwargs)
    except StopIteration as e:
        logger.debug("Failed to read XYZ file %s", filename, exc_info=True)
        raise ValueError(f"Frame index {ase_index} out of range for file {filename}") from e
    except (OSError, ValueError, IndexError) as e:
        logger.debug("Failed to read XYZ file %s", filename, exc_info=True)
        raise ValueError(f"Failed to read XYZ file {filename}: {e}") from e

    if not isinstance(atoms_list, list):
        atoms_list = [atoms_list]

    if not atoms_list:
        logger.debug("XYZ file %s contains no structures", filename)
        raise ValueError(f"XYZ file {filename} contains no structures")

    from famex.io.geometry import Geometry

    geometries = []
    for atoms in atoms_list:
        geom = Geometry(ase_atoms=atoms)
        comment = str((getattr(atoms, "info", None) or {}).get("comment", "") or "")
        metadata = parse_xyz_comment(comment)
        if "energy" in metadata:
            energy_val = float(metadata["energy"])
            geom.energy = energy_val
            geom.info["energy"] = energy_val
        if "charge" in metadata:
            charge_val = optional_int(metadata["charge"])
            if charge_val is not None:
                geom.charge = charge_val
                geom.info["charge"] = charge_val
        if "spin" in metadata:
            spin_val = optional_int(metadata["spin"])
            if spin_val is not None:
                geom.mult = spin_val
                geom.info["spin"] = spin_val
        for key in ("iteration", "image", "step", "mode", "frequency"):
            if key in metadata and key not in geom.info:
                geom.info[key] = metadata[key]

        if validate:
            issues = validate_xyz_structure(geom)
            if issues:
                logger.warning(
                    "XYZ validation issues in %s: %s",
                    filename,
                    "; ".join(issues),
                )

        geometries.append(geom)

    if len(geometries) == 1 and frame != "all":
        return geometries[0]
    return geometries


def write_xyz_with_metadata(
    atoms: Atoms | Geometry | list[Atoms | Geometry],
    filename: str | Path,
    energy: float | None = None,
    **kwargs: Any,
) -> None:
    """Write one or more structures to an XYZ file with metadata in the comment line.

    Parameters
    ----------
    atoms : Atoms, Geometry or list
        Structure or list of structures; a list is written as a multi-frame file.
    filename : str or Path
        Output path. Parent directories are created if needed.
    energy : float, optional
        Energy in eV written to every frame's comment line.
    **kwargs
        Passed to :func:`ase.io.write`.

    Raises
    ------
    OSError
        If the file cannot be written.

    """
    filename = validate_output_path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(atoms, list):
        atoms_list = [atoms]
    else:
        atoms_list = atoms

    prepared_atoms = []
    for atom in atoms_list:
        comment = format_xyz_comment(atom, energy)
        comment_meta = parse_xyz_comment(comment)
        atom_copy = atom.copy()

        if atom_copy.info is None:
            atom_copy.info = {}
        atom_copy.info["comment"] = comment
        if "charge" in comment_meta:
            atom_copy.info["charge"] = int(comment_meta["charge"])
        if "spin" in comment_meta:
            atom_copy.info["spin"] = int(comment_meta["spin"])
        if energy is not None:
            atom_copy.info["energy"] = float(energy)
        elif "energy" in comment_meta:
            atom_copy.info["energy"] = float(comment_meta["energy"])
        else:
            atom_copy.info.pop("energy", None)

        prepared_atoms.append(atom_copy)

    try:
        if len(prepared_atoms) == 1:
            ase_write(str(filename), prepared_atoms[0], **kwargs)
        else:
            ase_write(str(filename), prepared_atoms, **kwargs)
    except OSError as e:
        _raise_xyz_write_error(filename, e, data_error=False)
    except (ValueError, TypeError, KeyError) as e:
        _raise_xyz_write_error(filename, e, data_error=True)


__all__ = [
    "parse_xyz_comment",
    "format_xyz_comment",
    "validate_xyz_structure",
    "read_xyz_with_metadata",
    "write_xyz_with_metadata",
]

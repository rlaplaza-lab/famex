"""Custom XYZ file I/O with metadata preservation and validation."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import atomic_numbers
from ase.io import read as ase_read
from ase.io import write as ase_write
from scipy.spatial import cKDTree

from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import optional_int
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import PathSecurityError, atomic_temp_path, validate_output_path

if TYPE_CHECKING:
    from famex.io.geometry import Geometry

logger = get_famex_logger(__name__)
_VALID_SYMBOLS: frozenset[str] = frozenset(atomic_numbers.keys())
_KEYVAL_RE = re.compile(
    r"""(?<!\w)(\w+)=(?:"([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)"|'([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)'|([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?))(?=\s|$|["';,])"""
)
_EXTXYZ_HEADER_RE = re.compile(r"(?:^|\s)Properties=", re.IGNORECASE)


def _raise_xyz_write_error(filename: Path | str, error: Exception, *, data_error: bool) -> None:
    if data_error:
        logger.debug("Failed to write XYZ file %s: data format error", filename, exc_info=error)
        detail = "This may indicate invalid or corrupted structure data."
    else:
        logger.debug("Failed to write XYZ file %s: file system error", filename, exc_info=error)
        detail = (
            "This may be due to file system permissions, insufficient disk space, "
            "or an invalid file path."
        )
    msg = f"Failed to write XYZ file {filename}: {error}. {detail}"
    raise OSError(msg) from error


def parse_xyz_comment(comment: str) -> dict[str, Any]:
    """Parse XYZ comment line for numeric metadata (supports ``key=value`` pairs)."""
    metadata: dict[str, Any] = {}
    if not isinstance(comment, str) or not comment.strip():
        return metadata

    for match in _KEYVAL_RE.finditer(comment):
        key = match.group(1).lower()
        value = match.group(2) or match.group(3) or match.group(4) or ""
        parsed: int | float
        if "." in value or "e" in value.lower():
            parsed = float(value)
        else:
            parsed = int(value)
        metadata[key] = parsed

    if "spin" not in metadata:
        if "mult" in metadata:
            metadata["spin"] = metadata["mult"]
        elif "multiplicity" in metadata:
            metadata["spin"] = metadata["multiplicity"]

    return metadata


def _resolve_comment_charge_spin_energy(
    atoms: Atoms, explicit_energy: float | None = None
) -> tuple[int | None, int | None, float | None]:
    """Resolve ``(charge, spin, energy)`` prioritizing live calculators over stale info."""
    from famex.core.charge_spin import extract_charge_spin_from_atoms

    info = atoms.info if hasattr(atoms, "info") and isinstance(atoms.info, dict) else {}
    raw_c, raw_s, c_pres, s_pres = extract_charge_spin_from_atoms(
        atoms,
        include_comment=False,
        return_presence=True,
    )
    charge = raw_c if c_pres else (optional_int(atoms.charge) if hasattr(atoms, "charge") else None)
    spin = raw_s if s_pres else (optional_int(atoms.mult) if hasattr(atoms, "mult") else None)

    resolved_energy: float | None = None
    if explicit_energy is not None and not isinstance(explicit_energy, bool):
        try:
            cand = float(explicit_energy)
            if math.isfinite(cand):
                resolved_energy = cand
        except (TypeError, ValueError):
            resolved_energy = None

    if resolved_energy is None and getattr(atoms, "calc", None) is not None:
        try:
            cand = float(atoms.get_potential_energy())
            if math.isfinite(cand):
                resolved_energy = cand
        except CALCULATION_ERRORS:
            resolved_energy = None

    if resolved_energy is None:
        raw_stored = getattr(atoms, "_energy", None)
        if raw_stored is not None and not isinstance(raw_stored, bool):
            try:
                cand = float(raw_stored)
                if math.isfinite(cand):
                    resolved_energy = cand
            except (TypeError, ValueError):
                resolved_energy = None

    if resolved_energy is None and info:
        for e_key in ("energy", "potential_energy"):
            raw_info_e = info.get(e_key)
            if raw_info_e is not None and not isinstance(raw_info_e, bool):
                try:
                    cand = float(raw_info_e)
                    if math.isfinite(cand):
                        resolved_energy = cand
                        break
                except (TypeError, ValueError):
                    continue

    return charge, spin, resolved_energy


def format_xyz_comment(atoms: Atoms, energy: float | None = None) -> str:
    """Build the XYZ comment line for a structure."""
    parts: list[str] = []
    info = atoms.info if hasattr(atoms, "info") and isinstance(atoms.info, dict) else {}

    charge, spin, resolved_energy = _resolve_comment_charge_spin_energy(atoms, energy)

    if charge is not None:
        parts.append(f"charge={charge}")
    if spin is not None:
        parts.append(f"spin={spin}")
    if resolved_energy is not None:
        parts.append(f"energy={resolved_energy:.6f}")

    for key in ("iteration", "image", "step", "mode"):
        if key not in info:
            continue
        coerced = optional_int(info[key])
        if coerced is not None:
            parts.append(f"{key}={coerced}")

    if "frequency" in info and not isinstance(info["frequency"], bool):
        try:
            freq_val = float(info["frequency"])
            if math.isfinite(freq_val):
                parts.append(f"frequency={freq_val:.6f}")
        except (TypeError, ValueError):
            pass

    if not parts:
        parts.append("FAMEX structure")

    return " ".join(parts)


def validate_xyz_structure(atoms: Atoms, strict: bool = False) -> list[str]:
    """Check a structure for common problems."""
    issues: list[str] = []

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
        max_distance = float(np.max(np.linalg.norm(positions, axis=1)))
        if max_distance > 1000.0:
            issues.append(f"Very large coordinates detected (max distance: {max_distance:.1f} Å)")

        if len(atoms) > 1:
            tree = cKDTree(positions)
            dists, _ = tree.query(positions, k=2)
            min_distance = float(np.min(np.asarray(dists, dtype=float)[:, 1]))
            if min_distance < 0.1:
                issues.append(f"Atoms very close together (min distance: {min_distance:.3f} Å)")

    if strict:
        info = atoms.info if hasattr(atoms, "info") and isinstance(atoms.info, dict) else {}
        spin_raw = info.get("spin")
        if spin_raw is None and hasattr(atoms, "mult"):
            spin_raw = atoms.mult
        if spin_raw is not None:
            spin = optional_int(spin_raw)
            if spin is None or spin < 1:
                issues.append(f"Invalid spin multiplicity: {spin_raw} (must be >= 1)")

        charge_raw = info.get("charge")
        if charge_raw is None and hasattr(atoms, "charge"):
            charge_raw = atoms.charge
        if charge_raw is not None:
            charge = optional_int(charge_raw)
            if charge is None:
                issues.append(f"Invalid charge: {charge_raw}")
            elif abs(charge) > 100:
                issues.append(f"Unusual charge: {charge}")

    return issues


def _extract_raw_xyz_comments(filename: Path) -> list[str] | None:
    """Scan an XYZ file and return each frame's raw line-2 comment string."""
    comments: list[str] = []
    try:
        with open(filename, encoding="utf-8", errors="replace") as handle:
            while True:
                count_line = handle.readline()
                if not count_line:
                    break
                stripped = count_line.strip()
                if not stripped:
                    continue
                n_atoms = int(stripped)
                if n_atoms < 0:
                    return None
                comment_line = handle.readline()
                if not comment_line and n_atoms > 0:
                    return None
                comments.append(comment_line.rstrip("\r\n"))
                for _ in range(n_atoms):
                    atom_line = handle.readline()
                    if not atom_line:
                        return None
    except (OSError, ValueError):
        return None
    return comments


def _sanitize_info_value(value: Any) -> Any:
    """Sanitize ``atoms.info`` values for safe single-line extxyz serialization."""
    if isinstance(value, str):
        return re.sub(r"[\x00-\x1f\x7f]+", " ", value).strip()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, int):
        return value
    if isinstance(value, np.ndarray):
        if not np.all(np.isfinite(value)) if np.issubdtype(value.dtype, np.number) else False:
            return None
        return [_sanitize_info_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        cleaned_list = [_sanitize_info_value(item) for item in value]
        return (
            None
            if any(
                item is None and orig is not None
                for item, orig in zip(cleaned_list, value, strict=True)
            )
            else cleaned_list
        )
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        for k, v in value.items():
            clean_k = re.sub(r"[\x00-\x1f\x7f]+", "_", str(k))
            clean_v = _sanitize_info_value(v)
            if clean_v is not None or v is None:
                out_dict[clean_k] = clean_v
        return out_dict
    return value


def _parse_string_slice(index_str: str) -> slice | None:
    if ":" not in index_str:
        return None
    parts = index_str.split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        vals = [int(p) if p.strip() else None for p in parts]
    except ValueError:
        return None
    return slice(*vals)


def read_xyz_with_metadata(
    filename: str | Path,
    frame: str | int = "last",
    validate: bool = True,
    **kwargs: Any,
) -> Geometry | list[Geometry]:
    """Read an XYZ file, including charge, spin and energy from the comment line."""
    filename = Path(filename)
    if not filename.exists():
        logger.debug("XYZ file not found: %s", filename)
        raise FileNotFoundError(f"XYZ file not found: {filename}")

    return_multiple = False
    comment_selector: int | slice | None = None
    ase_index: int | str | slice

    if "index" in kwargs:
        explicit_index = kwargs.pop("index")
        if explicit_index is None:
            explicit_index = frame
        if isinstance(explicit_index, bool):
            raise ValueError(f"Invalid frame selection: {explicit_index}")
        if isinstance(explicit_index, slice):
            ase_index = explicit_index
            return_multiple = True
            comment_selector = explicit_index
        elif isinstance(explicit_index, int):
            ase_index = explicit_index
            comment_selector = explicit_index
        elif isinstance(explicit_index, str):
            if explicit_index in ("all", ":"):
                ase_index = ":"
                return_multiple = True
                comment_selector = slice(None)
            elif explicit_index == "first":
                ase_index = 0
                comment_selector = 0
            elif explicit_index == "last":
                ase_index = -1
                comment_selector = -1
            else:
                parsed_slice = _parse_string_slice(explicit_index)
                if parsed_slice is not None:
                    ase_index = explicit_index
                    return_multiple = True
                    comment_selector = parsed_slice
                else:
                    try:
                        int_idx = int(explicit_index)
                    except ValueError as exc:
                        raise ValueError(f"Invalid frame selection: {explicit_index}") from exc
                    ase_index = int_idx
                    comment_selector = int_idx
        else:
            raise ValueError(f"Invalid frame selection: {explicit_index}")
    elif frame == "all":
        ase_index = ":"
        return_multiple = True
        comment_selector = slice(None)
    elif frame == "first":
        ase_index = 0
        comment_selector = 0
    elif frame == "last":
        ase_index = -1
        comment_selector = -1
    elif isinstance(frame, int) and not isinstance(frame, bool):
        if frame < 0:
            logger.debug("Frame index %d out of range for file %s", frame, filename)
            raise ValueError(f"Frame index {frame} out of range")
        ase_index = frame
        comment_selector = frame
    else:
        logger.debug("Invalid frame selection '%s' for file %s", frame, filename)
        raise ValueError(f"Invalid frame selection: {frame}")

    try:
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
        if return_multiple:
            return []
        logger.debug("XYZ file %s contains no structures", filename)
        raise ValueError(f"XYZ file {filename} contains no structures")

    raw_comments = _extract_raw_xyz_comments(filename)
    selected_comments: list[str | None]
    if raw_comments:
        if isinstance(comment_selector, slice):
            sliced: list[str | None] = list(raw_comments[comment_selector])
            selected_comments = (
                sliced if len(sliced) == len(atoms_list) else [None] * len(atoms_list)
            )
        elif isinstance(comment_selector, int) and -len(raw_comments) <= comment_selector < len(
            raw_comments
        ):
            selected_comments = [raw_comments[comment_selector]]
        else:
            selected_comments = [None] * len(atoms_list)
    else:
        selected_comments = [None] * len(atoms_list)

    from famex.io.geometry import Geometry

    geometries = []
    for atoms, raw_line in zip(atoms_list, selected_comments, strict=True):
        positions = atoms.get_positions()
        if positions.size and not np.all(np.isfinite(positions)):
            raise ValueError(f"XYZ file {filename} contains non-finite (NaN or Inf) coordinates")

        orig_info = (
            dict(atoms.info) if hasattr(atoms, "info") and isinstance(atoms.info, dict) else {}
        )
        is_extxyz = bool(raw_line and _EXTXYZ_HEADER_RE.search(raw_line))

        # Capture valid SinglePointCalculator energy before detaching ASE's SPC
        spc_energy: float | None = None
        if isinstance(atoms.calc, SinglePointCalculator):
            raw_spc_e = atoms.calc.results.get("energy")
            if raw_spc_e is not None and not isinstance(raw_spc_e, (bool, np.bool_)):
                try:
                    cand_e = float(raw_spc_e)
                    if math.isfinite(cand_e):
                        spc_energy = cand_e
                except (TypeError, ValueError):
                    spc_energy = None
            atoms.calc = None

        # Strip bare prose words that ASE extxyz turned into True booleans on plain XYZ lines
        if not is_extxyz:
            for k in list(orig_info.keys()):
                if orig_info[k] is True:
                    del orig_info[k]
        else:
            for meta_key in ("charge", "spin", "mult", "multiplicity", "energy", "comment"):
                if orig_info.get(meta_key) is True:
                    del orig_info[meta_key]

        atoms.info = orig_info
        geom = Geometry(ase_atoms=atoms)

        info_comment = orig_info.get("comment")
        if isinstance(info_comment, str) and info_comment.strip():
            comment_source = info_comment
        elif raw_line is not None and not is_extxyz:
            comment_source = raw_line
        else:
            comment_source = raw_line or ""

        metadata = parse_xyz_comment(comment_source)
        if "energy" in metadata:
            energy_val = float(metadata["energy"])
            if math.isfinite(energy_val):
                geom.energy = energy_val
                geom.info["energy"] = energy_val
        elif spc_energy is not None:
            geom.energy = spc_energy
            geom.info["energy"] = spc_energy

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

    if len(geometries) == 1 and not return_multiple:
        return geometries[0]
    return geometries


def write_xyz_with_metadata(
    atoms: Atoms | Geometry | list[Atoms | Geometry],
    filename: str | Path,
    energy: float | None = None,
    **kwargs: Any,
) -> None:
    """Write one or more structures to an XYZ file atomically with comment metadata."""
    target_path = validate_output_path(filename)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_symlink():
        raise PathSecurityError(f"Refusing to write XYZ file through symlink: {target_path}")

    atoms_list = atoms if isinstance(atoms, list) else [atoms]

    prepared_atoms: list[Atoms] = []
    for atom in atoms_list:
        charge, spin, resolved_energy = _resolve_comment_charge_spin_energy(atom, energy)
        comment = format_xyz_comment(atom, resolved_energy)

        raw_info = atom.info if hasattr(atom, "info") and isinstance(atom.info, dict) else {}
        clean_info: dict[str, Any] = {}
        for k, v in raw_info.items():
            clean_k = re.sub(r"[\x00-\x1f\x7f]+", "_", str(k))
            clean_v = _sanitize_info_value(v)
            if clean_v is not None:
                clean_info[clean_k] = clean_v

        clean_info["comment"] = comment
        if charge is not None:
            clean_info["charge"] = int(charge)
        if spin is not None:
            clean_info["spin"] = int(spin)
        if resolved_energy is not None:
            clean_info["energy"] = float(resolved_energy)
        else:
            clean_info.pop("energy", None)

        frame_atoms = Atoms(
            symbols=atom.get_chemical_symbols(),
            positions=atom.get_positions(),
            cell=atom.get_cell(),
            pbc=atom.get_pbc(),
        )
        for arr_key, arr_val in atom.arrays.items():
            if arr_key not in ("numbers", "positions"):
                frame_atoms.arrays[arr_key] = np.array(arr_val, copy=True)
        frame_atoms.info = clean_info
        prepared_atoms.append(frame_atoms)

    write_kwargs = dict(kwargs)
    if "format" not in write_kwargs:
        write_kwargs["format"] = "extxyz"

    payload_to_write: Atoms | list[Atoms] = (
        prepared_atoms[0] if len(prepared_atoms) == 1 else prepared_atoms
    )
    try:
        with atomic_temp_path(
            target_path,
            symlink_error_msg=f"Refusing to write XYZ file through symlink: {target_path}",
        ) as tmp_path:
            ase_write(str(tmp_path), payload_to_write, **write_kwargs)
    except PathSecurityError:
        raise
    except OSError as e:
        _raise_xyz_write_error(target_path, e, data_error=False)
    except (ValueError, TypeError, KeyError) as e:
        _raise_xyz_write_error(target_path, e, data_error=True)


__all__ = [
    "parse_xyz_comment",
    "format_xyz_comment",
    "validate_xyz_structure",
    "read_xyz_with_metadata",
    "write_xyz_with_metadata",
]

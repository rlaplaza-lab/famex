"""Custom XYZ file I/O with metadata preservation and validation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixCartesian
from ase.data import chemical_symbols
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.io.formats import UnknownFileTypeError
from scipy.spatial import cKDTree

from famex.constraints.constraints import (
    apply_ase_energy_constraints,
    apply_ase_force_constraints,
)
from famex.core.exceptions import CALCULATION_ERRORS
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import (
    PathSecurityError,
    prepare_output_file,
    write_output_target,
)
from famex.utils.validation import optional_finite_float, optional_int, require_non_periodic

if TYPE_CHECKING:
    from famex.io.geometry import Geometry

logger = get_famex_logger(__name__)
VALID_ELEMENT_SYMBOLS: frozenset[str] = frozenset(chemical_symbols[1:])
CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MAX_COORD_WARN_ANG = 1000.0
_MIN_INTERATOMIC_WARN_ANG = 0.1
_MAX_ABS_CHARGE_WARN = 100
_INTERNAL_INFO_KEY_PREFIX = "_famex_"
_NUMERIC_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_COMMENT_TOKEN_RE = re.compile(
    r"""(?P<quoted>"[^"]*"|'[^']*')"""
    r"""|(?P<kv>(?:^|(?<=[\s,;]))(?P<key>\w+)=(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\s"';,]+))(?=\s|$|["';,]))"""
)
_STRUCTURED_COMMENT_KEYS: frozenset[str] = frozenset(
    {
        "charge",
        "spin",
        "mult",
        "multiplicity",
        "energy",
        "iteration",
        "image",
        "step",
        "mode",
        "frequency",
    }
)
_EXTXYZ_HEADER_RE = re.compile(r"(?:^|\s)Properties=", re.IGNORECASE)
_FRAME_ALIASES: dict[str, int] = {"first": 0, "last": -1}


def replace_comment_keys(
    comment: str,
    keys: Sequence[str] | frozenset[str],
    replacement: str | None = None,
) -> tuple[str, bool]:
    """Replace or strip bare ``key=value`` tokens matching ``keys`` while skipping quoted strings."""
    targets = {k.lower() for k in keys}
    matched = False

    def _repl(m: re.Match[str]) -> str:
        nonlocal matched
        key = m.group("key")
        if key is None or key.lower() not in targets:
            return m.group(0)
        if replacement is None:
            matched = True
            return ""
        if not matched:
            matched = True
            return replacement
        return ""

    updated = _COMMENT_TOKEN_RE.sub(_repl, comment)
    return updated, matched


def _extract_free_text_comment(comment: str) -> str:
    """Return non-structured prose tokens from an XYZ comment string."""
    if not isinstance(comment, str) or not comment.strip() or _EXTXYZ_HEADER_RE.search(comment):
        return ""
    stripped, _ = replace_comment_keys(comment, _STRUCTURED_COMMENT_KEYS)
    residual = re.sub(r"\s+", " ", stripped).strip()
    return "" if residual == "FAMEX structure" else residual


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
    raise OSError(f"Failed to write XYZ file {filename}: {error}. {detail}") from error


def parse_xyz_comment(comment: str) -> dict[str, Any]:
    """Parse XYZ comment line for numeric metadata (supports ``key=value`` pairs)."""
    metadata: dict[str, Any] = {}
    if not isinstance(comment, str) or not comment.strip():
        return metadata

    for match in _COMMENT_TOKEN_RE.finditer(comment):
        key_raw = match.group("key")
        if key_raw is None:
            continue
        value = match.group("dq")
        if value is None:
            value = match.group("sq")
        if value is None:
            value = match.group("bare") or ""
        if not _NUMERIC_TOKEN_RE.match(value):
            continue
        key = key_raw.lower()
        metadata[key] = float(value) if ("." in value or "e" in value.lower()) else int(value)

    if "spin" not in metadata:
        for alias in ("mult", "multiplicity"):
            if alias in metadata:
                metadata["spin"] = metadata[alias]
                break
    return metadata


def _atoms_info(atoms: Atoms) -> dict[str, Any]:
    info = getattr(atoms, "info", None)
    return info if isinstance(info, dict) else {}


def cached_atoms_energy(atoms: Atoms) -> float | None:
    """Return finite cached energy from ``_energy`` or ``atoms.info`` without calling a calc."""
    raw = getattr(atoms, "_energy", None)
    if raw is None:
        info = _atoms_info(atoms)
        raw = info.get("energy")
        if raw is None:
            raw = info.get("potential_energy")
    return optional_finite_float(raw)


def _cached_calculator_results(atoms: Atoms) -> dict[str, Any]:
    """Return cached calculator results for ``atoms`` without triggering evaluation."""
    calc = getattr(atoms, "calc", None)
    if calc is None:
        return {}
    results = getattr(calc, "results", None)
    if not isinstance(results, dict) or not results:
        return {}
    check_state = getattr(calc, "check_state", None)
    if callable(check_state):
        try:
            if check_state(atoms):
                return {}
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            return {}
    elif getattr(calc, "atoms", None) is not None and calc.atoms != atoms:
        return {}
    return results


def cached_calculator_energy(atoms: Atoms) -> float | None:
    """Return cached calculator energy (including constraint adjustments) without evaluating."""
    energy = optional_finite_float(_cached_calculator_results(atoms).get("energy"))
    if energy is None:
        return None
    try:
        adjusted = apply_ase_energy_constraints(atoms, energy)
    except CALCULATION_ERRORS:
        return energy
    return optional_finite_float(adjusted)


def _cached_forces_for_write(atoms: Atoms) -> np.ndarray | None:
    """Return finite ``(N, 3)`` forces matching ``Geometry.get_forces()`` without evaluating."""
    has_calc = getattr(atoms, "calc", None) is not None
    raw = (
        _cached_calculator_results(atoms).get("forces")
        if has_calc
        else getattr(atoms, "_forces", None)
    )
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=float)
    except (ValueError, TypeError):
        return None
    if arr.shape != (len(atoms), 3) or not np.all(np.isfinite(arr)):
        return None
    if has_calc and getattr(atoms, "constraints", None):
        try:
            arr = apply_ase_force_constraints(atoms, arr)
        except CALCULATION_ERRORS:
            return None
        return arr if np.all(np.isfinite(arr)) else None
    return arr.copy()


def _resolve_comment_charge_spin_energy(
    atoms: Atoms, explicit_energy: float | None = None
) -> tuple[int | None, int | None, float | None]:
    """Resolve ``(charge, spin, energy)`` using cached calculator results without evaluating."""
    from famex.core.charge_spin import extract_charge_spin_from_atoms

    info = _atoms_info(atoms)
    raw_c, raw_s, c_pres, s_pres = extract_charge_spin_from_atoms(
        atoms, include_comment=False, return_presence=True, strict=False
    )

    def _first_int(*candidates: Any) -> int | None:
        for val in candidates:
            if (parsed := optional_int(val)) is not None:
                return parsed
        return None

    charge = raw_c if c_pres else _first_int(info.get("charge"), getattr(atoms, "charge", None))
    spin = raw_s if s_pres else _first_int(info.get("spin"), getattr(atoms, "mult", None))

    resolved_energy = optional_finite_float(explicit_energy)
    if resolved_energy is None and atoms.calc is not None:
        resolved_energy = cached_calculator_energy(atoms)
    if resolved_energy is None:
        resolved_energy = cached_atoms_energy(atoms)
    return charge, spin, resolved_energy


def _format_xyz_comment_parts(
    info: dict[str, Any],
    charge: int | None,
    spin: int | None,
    resolved_energy: float | None,
) -> str:
    parts: list[str] = []
    if charge is not None:
        parts.append(f"charge={charge}")
    if spin is not None:
        parts.append(f"spin={spin}")
    if resolved_energy is not None:
        parts.append(f"energy={resolved_energy:.6f}")

    for key in ("iteration", "image", "step", "mode"):
        if key in info:
            coerced = optional_int(info[key])
            if coerced is not None:
                parts.append(f"{key}={coerced}")

    freq_val = optional_finite_float(info.get("frequency"))
    if freq_val is not None:
        parts.append(f"frequency={freq_val:.6f}")

    raw_comment = info.get("comment")
    if isinstance(raw_comment, str):
        free_text = _extract_free_text_comment(raw_comment)
        if free_text:
            parts.append(free_text)

    return " ".join(parts) if parts else "FAMEX structure"


def format_xyz_comment(atoms: Atoms, energy: float | None = None) -> str:
    """Build the XYZ comment line for a structure."""
    charge, spin, resolved_energy = _resolve_comment_charge_spin_energy(atoms, energy)
    return _format_xyz_comment_parts(_atoms_info(atoms), charge, spin, resolved_energy)


def validate_xyz_structure(atoms: Atoms, strict: bool = False) -> list[str]:
    """Check a structure for common problems."""
    issues: list[str] = []
    if len(atoms) == 0:
        return ["Structure has no atoms"]

    invalid_symbols = set(atoms.get_chemical_symbols()) - VALID_ELEMENT_SYMBOLS
    if invalid_symbols:
        issues.append(f"Invalid atomic symbols: {sorted(invalid_symbols)}")

    positions = atoms.get_positions()

    if not np.all(np.isfinite(positions)):
        if np.any(np.isnan(positions)):
            issues.append("NaN coordinates detected")
        if np.any(np.isinf(positions)):
            issues.append("Infinite coordinates detected")
    else:
        max_distance = float(np.max(np.linalg.norm(positions, axis=1)))
        if max_distance > _MAX_COORD_WARN_ANG:
            issues.append(f"Very large coordinates detected (max distance: {max_distance:.1f} Å)")
        if len(atoms) > 1:
            dists, _ = cKDTree(positions).query(positions, k=2)
            min_distance = float(np.min(np.asarray(dists, dtype=float)[:, 1]))
            if min_distance < _MIN_INTERATOMIC_WARN_ANG:
                issues.append(f"Atoms very close together (min distance: {min_distance:.3f} Å)")

    if strict:
        info = _atoms_info(atoms)
        spin_raw = info.get("spin", getattr(atoms, "mult", None))
        if spin_raw is not None:
            spin = optional_int(spin_raw)
            if spin is None or spin < 1:
                issues.append(f"Invalid spin multiplicity: {spin_raw} (must be >= 1)")

        charge_raw = info.get("charge", getattr(atoms, "charge", None))
        if charge_raw is not None:
            charge = optional_int(charge_raw)
            if charge is None:
                issues.append(f"Invalid charge: {charge_raw}")
            elif abs(charge) > _MAX_ABS_CHARGE_WARN:
                issues.append(f"Unusual charge: {charge}")
    return issues


def _extract_raw_xyz_comments(
    filename: Path,
    *,
    max_frames: int | None = None,
    last_only: bool = False,
) -> list[str] | None:
    """Scan an XYZ file and return each frame's raw line-2 comment string (or just the last)."""
    comments: list[str] = []
    last_comment: str | None = None
    blank_separated = False
    try:
        with open(filename, encoding="utf-8", errors="replace") as handle:
            while max_frames is None or len(comments) < max_frames:
                count_line = handle.readline()
                if not count_line:
                    break
                stripped = count_line.strip()
                if not stripped:
                    if any(trailing.strip() for trailing in handle):
                        blank_separated = True
                    break
                n_atoms = int(stripped)
                if n_atoms < 0:
                    return None
                comment_line = handle.readline()
                if not comment_line and n_atoms > 0:
                    return None
                cleaned = comment_line.rstrip("\r\n")
                if last_only:
                    last_comment = cleaned
                else:
                    comments.append(cleaned)
                for _ in range(n_atoms):
                    if not handle.readline():
                        return None
    except (OSError, ValueError):
        return None
    if blank_separated:
        raise ValueError(
            f"Blank line separates XYZ frames in {filename}; remove blank lines between frames."
        )
    if last_only:
        return [last_comment] if last_comment is not None else []
    return comments


def _select_raw_xyz_comments(
    filename: Path,
    comment_selector: int | slice,
    expected_count: int,
) -> list[str | None]:
    """Read and slice raw XYZ comments matching ``comment_selector`` and ``expected_count``."""
    last_only = comment_selector == -1
    if isinstance(comment_selector, int) and comment_selector >= 0:
        max_frames: int | None = comment_selector + 1
    elif (
        isinstance(comment_selector, slice)
        and (comment_selector.step is None or comment_selector.step > 0)
        and (comment_selector.start is None or comment_selector.start >= 0)
        and comment_selector.stop is not None
        and comment_selector.stop >= 0
    ):
        max_frames = comment_selector.stop
    else:
        max_frames = None
    raw_comments = _extract_raw_xyz_comments(filename, max_frames=max_frames, last_only=last_only)
    if not raw_comments:
        return [None] * expected_count
    if isinstance(comment_selector, slice):
        sliced: list[str | None] = list(raw_comments[comment_selector])
        if len(sliced) == expected_count:
            return sliced
        logger.warning(
            "XYZ comment count (%d) != frame count (%d) in %s; dropping frame comments",
            len(sliced),
            expected_count,
            filename,
        )
        return [None] * expected_count
    if -len(raw_comments) <= comment_selector < len(raw_comments):
        return [raw_comments[comment_selector]]
    return [None] * expected_count


def _sanitize_info_value(value: Any) -> Any:
    """Sanitize ``atoms.info`` values for safe single-line extxyz serialization."""
    from famex.core.file_io import to_json_safe

    if value is None or (
        isinstance(value, np.ndarray)
        and np.issubdtype(value.dtype, np.number)
        and not np.all(np.isfinite(value))
    ):
        return None

    def _clean(orig: Any, safe: Any) -> Any:
        if safe is None:
            return None
        if isinstance(safe, str):
            return CTRL_CHARS_RE.sub(" ", safe).strip()
        if isinstance(safe, dict):
            src = orig if isinstance(orig, dict) else {}
            return {
                CTRL_CHARS_RE.sub("_", k): cv
                for k, v in safe.items()
                if (cv := _clean(src.get(k), v)) is not None or src.get(k) is None
            }
        if isinstance(safe, list):
            if isinstance(orig, (list, tuple)):
                cleaned = [_clean(o, c) for o, c in zip(orig, safe, strict=True)]
                return (
                    None
                    if any(c is None and o is not None for c, o in zip(cleaned, orig, strict=True))
                    else cleaned
                )
            cleaned = [_clean(None, c) for c in safe]
            return None if any(c is None for c in cleaned) else cleaned
        return safe

    return _clean(value, to_json_safe(value))


def _parse_string_slice(index_str: str) -> slice | None:
    if ":" not in index_str:
        return None
    parts = index_str.split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        return slice(*(int(p) if p.strip() else None for p in parts))
    except ValueError:
        return None


def _resolve_frame_selection(
    selector: Any, *, allow_negative_int: bool, allow_slices: bool
) -> tuple[int | str | slice, int | slice, bool]:
    """Return ``(ase_index, comment_selector, return_multiple)`` for ``frame`` or ``index``."""
    if isinstance(selector, (bool, np.bool_)):
        raise ValueError(f"Invalid frame selection: {selector}")
    if isinstance(selector, slice):
        if not allow_slices:
            raise ValueError(f"Invalid frame selection: {selector}")
        return selector, selector, True
    if isinstance(selector, (int, np.integer)):
        idx = int(selector)
        if not allow_negative_int and idx < 0:
            raise ValueError(f"Frame index {idx} out of range")
        return idx, idx, False
    if isinstance(selector, str):
        if selector == "all" or (allow_slices and selector == ":"):
            return ":", slice(None), True
        if selector in _FRAME_ALIASES:
            idx = _FRAME_ALIASES[selector]
            return idx, idx, False
        if allow_slices:
            parsed_slice = _parse_string_slice(selector)
            if parsed_slice is not None:
                return selector, parsed_slice, True
            try:
                int_idx = int(selector)
            except ValueError as exc:
                raise ValueError(f"Invalid frame selection: {selector}") from exc
            return int_idx, int_idx, False
    raise ValueError(f"Invalid frame selection: {selector}")


def _hydrate_geometry_from_frame(
    atoms: Atoms,
    raw_line: str | None,
    filename: Path,
    *,
    validate: bool,
    strict: bool,
) -> Geometry:
    """Convert one ASE frame and its optional raw XYZ comment line into a ``Geometry``."""
    from famex.io.geometry import Geometry

    positions = atoms.get_positions()
    if positions.size and not np.all(np.isfinite(positions)):
        raise ValueError(f"XYZ file {filename} contains non-finite (NaN or Inf) coordinates")

    orig_info = dict(_atoms_info(atoms))
    is_extxyz = bool(raw_line and _EXTXYZ_HEADER_RE.search(raw_line))

    spc_energy: float | None = None
    spc_forces: np.ndarray | None = None
    if isinstance(atoms.calc, SinglePointCalculator):
        spc_energy = optional_finite_float(atoms.calc.results.get("energy"))
        raw_forces = atoms.calc.results.get("forces")
        if raw_forces is not None:
            f_arr = np.asarray(raw_forces, dtype=float)
            if f_arr.shape == (len(atoms), 3) and np.all(np.isfinite(f_arr)):
                spc_forces = f_arr.copy()
        atoms.calc = None

    if not is_extxyz:
        for k in [k for k, v in orig_info.items() if v is True]:
            del orig_info[k]
    else:
        for meta_key in ("charge", "spin", "mult", "multiplicity", "energy", "comment"):
            if orig_info.get(meta_key) is True:
                del orig_info[meta_key]

    def _invalid_meta_error(kind: str, raw: Any) -> ValueError:
        detail = (
            f"Invalid charge: {raw!r}"
            if kind == "charge"
            else f"Invalid spin multiplicity: {raw!r} (must be >= 1)"
        )
        return ValueError(f"XYZ validation failed for {filename}: {detail}")

    from famex.core.charge_spin import resolve_spin_aliases, set_explicit_charge_spin

    for meta_key in ("charge", "spin", "mult", "multiplicity"):
        if orig_info.get(meta_key) is None:
            orig_info.pop(meta_key, None)

    if "charge" in orig_info and optional_int(orig_info["charge"]) is None:
        bad_charge = orig_info.pop("charge")
        if strict:
            raise _invalid_meta_error("charge", bad_charge)

    min_spin = 1 if strict else 0
    spin_keys = [k for k in ("spin", "mult", "multiplicity") if k in orig_info]
    if not strict:
        for spin_key in list(spin_keys):
            parsed_s = optional_int(orig_info[spin_key])
            if parsed_s is None or parsed_s < min_spin:
                orig_info.pop(spin_key, None)
                spin_keys.remove(spin_key)
    if spin_keys:
        try:
            resolved_info_spin = resolve_spin_aliases(
                ((k, orig_info[k]) for k in spin_keys), context=f"XYZ {filename}"
            )
        except ValueError as exc:
            if strict:
                if "Conflicting spin" in str(exc):
                    raise ValueError(
                        f"XYZ validation failed for {filename}: Conflicting spin multiplicity values"
                    ) from exc
                bad_spin = next(
                    (orig_info[k] for k in spin_keys if optional_int(orig_info[k]) is None),
                    orig_info[spin_keys[0]],
                )
                raise _invalid_meta_error("spin", bad_spin) from exc
            for spin_key in spin_keys:
                orig_info.pop(spin_key, None)
            resolved_info_spin = None
        if resolved_info_spin is not None and resolved_info_spin < min_spin:
            if strict:
                raise _invalid_meta_error("spin", resolved_info_spin)
            for spin_key in spin_keys:
                orig_info.pop(spin_key, None)

    has_extxyz_charge = is_extxyz and "charge" in orig_info
    has_extxyz_spin = is_extxyz and any(k in orig_info for k in ("spin", "mult", "multiplicity"))

    atoms.info = orig_info
    geom = Geometry(ase_atoms=atoms)
    if spc_forces is not None:
        geom._forces = spc_forces

    info_comment = orig_info.get("comment")
    if isinstance(info_comment, str) and info_comment.strip():
        comment_source = info_comment
    elif raw_line is not None and not is_extxyz:
        comment_source = raw_line
    else:
        comment_source = ""

    if not is_extxyz and raw_line is not None and raw_line.strip():
        if _extract_free_text_comment(raw_line) and "comment" not in geom.info:
            geom.info["comment"] = raw_line.strip()

    metadata = parse_xyz_comment(comment_source)
    extxyz_energy = (
        spc_energy
        if spc_energy is not None
        else (optional_finite_float(orig_info.get("energy")) if is_extxyz else None)
    )
    comment_energy = optional_finite_float(metadata.get("energy"))
    resolved_energy = (
        extxyz_energy
        if (is_extxyz and extxyz_energy is not None)
        else (comment_energy if comment_energy is not None else extxyz_energy)
    )
    if resolved_energy is not None:
        geom.energy = resolved_energy
        geom.info["energy"] = resolved_energy

    if "charge" in metadata and not has_extxyz_charge:
        charge_val = optional_int(metadata["charge"])
        if charge_val is not None:
            geom.charge = charge_val
        elif strict:
            raise _invalid_meta_error("charge", metadata["charge"])
    if "spin" in metadata and not has_extxyz_spin:
        spin_val = optional_int(metadata["spin"])
        if spin_val is not None and spin_val >= 1:
            geom.mult = spin_val
        elif spin_val == 0 and not strict:
            set_explicit_charge_spin(geom, spin=0)
        elif strict:
            raise _invalid_meta_error("spin", metadata["spin"])
    for key in ("iteration", "image", "step", "mode", "frequency"):
        if key in metadata and key not in geom.info:
            geom.info[key] = metadata[key]

    if validate or strict:
        issues = validate_xyz_structure(geom, strict=strict)
        if issues:
            if strict:
                raise ValueError(f"XYZ validation failed for {filename}: {'; '.join(issues)}")
            logger.warning("XYZ validation issues in %s: %s", filename, "; ".join(issues))

    return geom


def read_xyz_with_metadata(
    filename: str | Path,
    frame: str | int | np.integer[Any] = "last",
    validate: bool = True,
    strict: bool = False,
    **kwargs: Any,
) -> Geometry | list[Geometry]:
    """Read an XYZ file, including charge, spin and energy from the comment line."""
    filename = Path(filename)
    if not filename.exists():
        logger.debug("XYZ file not found: %s", filename)
        raise FileNotFoundError(f"XYZ file not found: {filename}")

    if "index" in kwargs:
        explicit_index = kwargs.pop("index")
        selector = frame if explicit_index is None else explicit_index
        ase_index, comment_selector, return_multiple = _resolve_frame_selection(
            selector, allow_negative_int=True, allow_slices=True
        )
    else:
        ase_index, comment_selector, return_multiple = _resolve_frame_selection(
            frame, allow_negative_int=False, allow_slices=False
        )

    try:
        atoms_list = ase_read(str(filename), ase_index, **kwargs)
    except StopIteration as e:
        logger.debug("Failed to read XYZ file %s", filename, exc_info=True)
        raise ValueError(f"Frame index {ase_index} out of range for file {filename}") from e
    except (OSError, ValueError, KeyError, IndexError, RuntimeError, UnknownFileTypeError) as e:
        logger.debug("Failed to read XYZ file %s", filename, exc_info=True)
        raise ValueError(f"Failed to read XYZ file {filename}: {e}") from e

    if not isinstance(atoms_list, list):
        atoms_list = [atoms_list]
    if not atoms_list:
        if return_multiple:
            return []
        raise ValueError(f"XYZ file {filename} contains no structures")

    selected_comments = _select_raw_xyz_comments(filename, comment_selector, len(atoms_list))
    geometries = [
        _hydrate_geometry_from_frame(atoms, raw_line, filename, validate=validate, strict=strict)
        for atoms, raw_line in zip(atoms_list, selected_comments, strict=True)
    ]

    return geometries[0] if (len(geometries) == 1 and not return_multiple) else geometries


def copy_extra_arrays(source: Atoms, target: Atoms, *, order: Sequence[int] | None = None) -> None:
    """Copy auxiliary per-atom arrays (excluding ``numbers`` and ``positions``) to ``target``."""
    idx = list(order) if order is not None else None
    for arr_key, arr_val in source.arrays.items():
        if arr_key not in ("numbers", "positions"):
            target.arrays[arr_key] = np.array(
                arr_val[idx] if idx is not None else arr_val, copy=True
            )


def write_xyz_with_metadata(
    atoms: Atoms | Geometry | Sequence[Atoms | Geometry],
    filename: str | Path,
    energy: float | Sequence[float | None] | np.ndarray | None = None,
    *,
    _validated: bool = False,
    **kwargs: Any,
) -> None:
    """Write one or more structures to an XYZ file atomically with comment metadata."""
    target_path = Path(filename) if _validated else prepare_output_file(filename)

    raw_atoms: Any = atoms
    if isinstance(raw_atoms, Atoms):
        atoms_list: list[Atoms] = [raw_atoms]
    elif isinstance(raw_atoms, Sequence) and not isinstance(raw_atoms, (str, bytes)):
        atoms_list = list(raw_atoms)
        if not atoms_list:
            raise ValueError("Cannot write an empty sequence of structures to XYZ")
    else:
        raise TypeError(f"Expected Atoms or sequence of Atoms, got {type(atoms).__name__}")

    raw_energy: Any = energy
    if isinstance(raw_energy, np.ndarray):
        if raw_energy.ndim != 1:
            raise ValueError(f"Expected a 1D energy array, got shape {raw_energy.shape}")
        raw_energy = raw_energy.tolist()

    if raw_energy is None:
        per_frame_energies: list[float | None] = [None] * len(atoms_list)
    elif isinstance(raw_energy, Sequence) and not isinstance(raw_energy, (str, bytes)):
        if len(raw_energy) != len(atoms_list):
            raise ValueError(
                f"Expected {len(atoms_list)} energies for {len(atoms_list)} XYZ frames, "
                f"got {len(raw_energy)}"
            )
        per_frame_energies = list(raw_energy)
    else:
        if isinstance(raw_energy, (str, bytes)):
            raise TypeError(
                f"Expected numeric energy or sequence of energies, got {type(energy).__name__}"
            )
        if len(atoms_list) > 1:
            raise ValueError(
                "Pass a per-frame energy sequence (not a single scalar) when writing "
                "multiple XYZ frames"
            )
        per_frame_energies = [raw_energy]

    prepared_atoms: list[Atoms] = []
    dropped_constraint_types: list[str] = []
    for atom, frame_energy in zip(atoms_list, per_frame_energies, strict=True):
        charge, spin, resolved_energy = _resolve_comment_charge_spin_energy(atom, frame_energy)
        raw_info = _atoms_info(atom)
        comment = _format_xyz_comment_parts(raw_info, charge, spin, resolved_energy)
        clean_info: dict[str, Any] = {}
        for k, v in raw_info.items():
            key_str = str(k)
            if key_str.startswith(_INTERNAL_INFO_KEY_PREFIX):
                continue
            clean_k = CTRL_CHARS_RE.sub("_", key_str)
            clean_v = _sanitize_info_value(v)
            if clean_v is not None:
                clean_info[clean_k] = clean_v

        clean_info["comment"] = comment
        if charge is not None:
            clean_info["charge"] = int(charge)
        if spin is not None:
            clean_info["spin"] = int(spin)
            clean_info.pop("mult", None)
            clean_info.pop("multiplicity", None)
        if resolved_energy is not None:
            clean_info["energy"] = float(resolved_energy)
            clean_info.pop("potential_energy", None)
        else:
            clean_info.pop("energy", None)

        require_non_periodic(atom, context="write_xyz_with_metadata")
        frame_atoms = Atoms(
            symbols=atom.get_chemical_symbols(),
            positions=atom.get_positions(),
            pbc=False,
        )
        raw_constraints = list(getattr(atom, "constraints", ()))
        xyz_constraints = [
            c.copy() for c in raw_constraints if isinstance(c, (FixAtoms, FixCartesian))
        ]
        for c in raw_constraints:
            if not isinstance(c, (FixAtoms, FixCartesian)):
                cls_name = type(c).__name__
                if cls_name not in dropped_constraint_types:
                    dropped_constraint_types.append(cls_name)
        if xyz_constraints:
            frame_atoms.set_constraint(xyz_constraints)
        copy_extra_arrays(atom, frame_atoms)
        if xyz_constraints:
            # ASE's extxyz writer derives move_mask from FixAtoms/FixCartesian
            # and raises ValueError if a pre-existing move_mask array is also present.
            frame_atoms.arrays.pop("move_mask", None)
        cached_forces = _cached_forces_for_write(atom)
        if cached_forces is not None:
            frame_atoms.arrays["forces"] = cached_forces
        frame_atoms.info = clean_info
        prepared_atoms.append(frame_atoms)

    if dropped_constraint_types:
        logger.warning(
            "XYZ format only serializes FixAtoms and FixCartesian constraints; "
            "omitting %s when writing %s.",
            ", ".join(dropped_constraint_types),
            target_path,
        )

    write_kwargs = dict(kwargs)
    append_mode = bool(write_kwargs.get("append", False))
    fmt = write_kwargs.get("format")
    if fmt is None or (isinstance(fmt, str) and fmt.strip().lower() == "xyz"):
        write_kwargs["format"] = "extxyz"

    payload_to_write: Atoms | list[Atoms] = (
        prepared_atoms[0] if len(prepared_atoms) == 1 else prepared_atoms
    )
    try:
        with write_output_target(
            target_path,
            append=append_mode,
            symlink_error_msg=f"Refusing to write XYZ file through symlink: {target_path}",
        ) as dest_path:
            ase_write(str(dest_path), payload_to_write, **write_kwargs)
    except PathSecurityError:
        raise
    except OSError as e:
        _raise_xyz_write_error(target_path, e, data_error=False)
    except (ValueError, TypeError, KeyError) as e:
        _raise_xyz_write_error(target_path, e, data_error=True)


__all__ = [
    "cached_atoms_energy",
    "copy_extra_arrays",
    "format_xyz_comment",
    "parse_xyz_comment",
    "read_xyz_with_metadata",
    "replace_comment_keys",
    "validate_xyz_structure",
    "write_xyz_with_metadata",
]

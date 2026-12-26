"""File I/O helper functions for FAMEX Explorer."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import write

from famex.io.xyz_io import copy_extra_arrays, write_xyz_with_metadata
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import (
    PathSecurityError,
    atomic_write_text,
    validate_output_path,
    write_output_target,
)
from famex.utils.validation import optional_int, require_non_periodic

logger = get_famex_logger(__name__)

__all__ = [
    "atomic_write_json",
    "is_xyz_target",
    "to_json_safe",
    "write_atoms_safely",
    "write_trajectory_safely",
]

_ASE_WRITE_ERRORS = (ValueError, TypeError, KeyError)
_ASE_CLEAN_RETRY_ERRORS = (OSError, ValueError, TypeError, KeyError)


def to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Path/collection/non-finite values into strict JSON primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        if (
            np.issubdtype(value.dtype, np.bool_)
            or np.issubdtype(value.dtype, np.integer)
            or (np.issubdtype(value.dtype, np.floating) and bool(np.all(np.isfinite(value))))
        ):
            return value.tolist()
        return to_json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return [to_json_safe(item) for item in sorted(value, key=repr)]
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return to_json_safe(value.tolist())
        except (AttributeError, ValueError, TypeError):
            pass
    return str(value)


def _prepare_output_file(output_file: str | Path) -> Path:
    prepared = validate_output_path(output_file)
    prepared.parent.mkdir(parents=True, exist_ok=True)
    return prepared


def atomic_write_json(
    output_file: str | Path,
    data: Any,
    *,
    indent: int = 2,
    already_safe: bool = False,
) -> Path:
    """Validate ``output_file`` and atomically write strict (NaN-free) JSON."""
    prepared = _prepare_output_file(output_file)
    safe_data = data if already_safe else to_json_safe(data)
    payload = json.dumps(safe_data, indent=indent, allow_nan=False)
    atomic_write_text(prepared, payload)
    return prepared


_COMPRESSED_SUFFIXES: tuple[str, ...] = (".gz", ".bz2", ".xz")


def is_xyz_target(path: str | Path, fmt: str | None = None) -> bool:
    """Return True when ``path`` / ``fmt`` targets uncompressed XYZ or extended-XYZ output."""
    path_lower = str(path).lower()
    if path_lower.endswith(_COMPRESSED_SUFFIXES):
        return False
    if fmt is None:
        return path_lower.endswith((".xyz", ".extxyz"))
    return fmt.strip().lower() in {"xyz", "extxyz"}


def _sanitize_atoms_for_write(atoms: Atoms) -> Atoms:
    """Create a constraint-free, minimal-info copy preserving arrays, masses, momenta, tags."""
    sanitized = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        pbc=False,
    )
    copy_extra_arrays(atoms, sanitized)
    raw_info = getattr(atoms, "info", None)
    if isinstance(raw_info, dict) and raw_info:
        sanitized.info = {
            key: parsed
            for key in ("charge", "spin")
            if key in raw_info and (parsed := optional_int(raw_info[key])) is not None
        }
    else:
        sanitized.info = {}
    return sanitized


def _write_safely(
    payload: Atoms | list[Atoms],
    output_file: str | Path,
    format: str | None,
    *,
    entity_label: str,
    write_kwargs: dict[str, Any],
) -> None:
    frames = [payload] if isinstance(payload, Atoms) else payload
    pbc_context = "write_atoms_safely" if isinstance(payload, Atoms) else "write_trajectory_safely"
    for frame in frames:
        require_non_periodic(frame, context=pbc_context)
    if is_xyz_target(output_file, format):
        try:
            write_xyz_with_metadata(payload, output_file, **write_kwargs)
            return
        except PathSecurityError:
            raise
        except (OSError, ValueError, TypeError) as e:
            raise RuntimeError(f"Failed to save XYZ {entity_label} to {output_file}: {e}") from e
    prepared = _prepare_output_file(output_file)

    from ase.io.formats import UnknownFileTypeError, filetype, get_compression

    resolved_format = format
    if resolved_format is None:
        try:
            resolved_format = filetype(str(prepared), read=False)
        except (UnknownFileTypeError, OSError, ValueError):
            resolved_format = None

    _, compression = get_compression(str(prepared))
    if compression:
        tmp_suffix = f".tmp.{compression}"
    elif resolved_format is None and prepared.suffix:
        tmp_suffix = f".tmp{prepared.suffix}"
    else:
        tmp_suffix = ".tmp"
    append_mode = bool(write_kwargs.get("append", False))
    append_orig_size: int | None = None
    if append_mode:
        try:
            append_orig_size = prepared.stat().st_size
        except FileNotFoundError:
            append_orig_size = None
        except OSError:
            append_orig_size = None

    def do_write(data: Atoms | list[Atoms]) -> None:
        with write_output_target(prepared, append=append_mode, suffix=tmp_suffix) as dest_path:
            if resolved_format is not None:
                write(str(dest_path), data, format=resolved_format, **write_kwargs)
            else:
                write(str(dest_path), data, **write_kwargs)

    try:
        do_write(payload)
    except PathSecurityError:
        raise
    except _ASE_WRITE_ERRORS as first_exc:
        if append_mode:
            with contextlib.suppress(OSError):
                if append_orig_size is None:
                    prepared.unlink(missing_ok=True)
                elif prepared.exists():
                    with prepared.open("r+b") as handle:
                        handle.truncate(append_orig_size)
        logger.warning(
            "Write of %s to %s failed (%s); retrying with sanitized copy",
            entity_label,
            prepared,
            first_exc,
        )
        sanitized = (
            _sanitize_atoms_for_write(payload)
            if isinstance(payload, Atoms)
            else [_sanitize_atoms_for_write(a) for a in payload]
        )
        try:
            do_write(sanitized)
        except PathSecurityError:
            raise
        except _ASE_CLEAN_RETRY_ERRORS as retry_exc:
            raise RuntimeError(
                f"Failed to save {entity_label} to {prepared}: {first_exc}. "
                f"Clean attempt also failed: {retry_exc}"
            ) from retry_exc
    except OSError as e:
        raise RuntimeError(f"Failed to save {entity_label} to {prepared}: {e}") from e


def write_atoms_safely(
    atoms: Atoms,
    output_file: str | Path,
    format: str | None = None,
    **kwargs: Any,
) -> None:
    _write_safely(atoms, output_file, format, entity_label="structure", write_kwargs=kwargs)


def write_trajectory_safely(
    atoms_list: list[Atoms],
    output_file: str | Path,
    format: str | None = None,
    **kwargs: Any,
) -> None:
    _write_safely(atoms_list, output_file, format, entity_label="trajectory", write_kwargs=kwargs)

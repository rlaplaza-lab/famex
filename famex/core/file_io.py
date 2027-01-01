"""File I/O helper functions for FAMEX Explorer."""

from __future__ import annotations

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
    prepare_output_file,
    write_output_target,
)
from famex.utils.validation import optional_int, require_non_periodic

logger = get_famex_logger(__name__)

__all__ = [
    "atomic_write_json",
    "to_json_safe",
    "write_atoms_safely",
    "write_trajectory_safely",
]

_ASE_WRITE_ERRORS = (ValueError, TypeError, KeyError)
_ASE_CLEAN_RETRY_ERRORS = (OSError, ValueError, TypeError, KeyError)
_COMPRESSED_SUFFIXES: tuple[str, ...] = (".gz", ".bz2", ".xz")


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
        out: dict[str, Any] = {}
        for k, v in value.items():
            str_key = str(k)
            if str_key in out:
                raise ValueError(f"Duplicate JSON key after string conversion: {str_key!r}")
            out[str_key] = to_json_safe(v)
        return out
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


def atomic_write_json(
    output_file: str | Path,
    data: Any,
    *,
    indent: int = 2,
    already_safe: bool = False,
) -> Path:
    """Validate ``output_file`` and atomically write strict (NaN-free) JSON."""
    prepared = prepare_output_file(output_file)
    payload = json.dumps(
        data if already_safe else to_json_safe(data), indent=indent, allow_nan=False
    )
    atomic_write_text(prepared, payload)
    return prepared


def _sanitize_atoms_for_write(atoms: Atoms) -> Atoms:
    """Create a constraint-free, minimal-info copy preserving arrays, masses, momenta, tags."""
    sanitized = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        pbc=False,
    )
    copy_extra_arrays(atoms, sanitized)
    raw_info = getattr(atoms, "info", None)
    sanitized.info = (
        {
            key: parsed
            for key in ("charge", "spin")
            if key in raw_info and (parsed := optional_int(raw_info[key])) is not None
        }
        if isinstance(raw_info, dict) and raw_info
        else {}
    )
    return sanitized


def _write_safely(
    payload: Atoms | list[Atoms],
    output_file: str | Path,
    format: str | None,
    *,
    entity_label: str,
    write_kwargs: dict[str, Any],
) -> None:
    frames: list[Atoms] = [payload] if isinstance(payload, Atoms) else payload
    pbc_context = "write_atoms_safely" if isinstance(payload, Atoms) else "write_trajectory_safely"
    for frame in frames:
        require_non_periodic(frame, context=pbc_context)
    prepared = prepare_output_file(output_file)

    path_lower = str(prepared).lower()
    is_xyz = not path_lower.endswith(_COMPRESSED_SUFFIXES) and (
        path_lower.endswith((".xyz", ".extxyz"))
        if format is None
        else format.strip().lower() in {"xyz", "extxyz"}
    )
    if is_xyz:
        try:
            write_xyz_with_metadata(payload, prepared, _validated=True, **write_kwargs)
            return
        except PathSecurityError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"Failed to save XYZ {entity_label} to {output_file}: {exc}"
            ) from exc

    from ase.io.formats import UnknownFileTypeError, filetype, get_compression

    resolved_format = format
    if resolved_format is None:
        try:
            resolved_format = filetype(str(prepared), read=False)
        except (UnknownFileTypeError, OSError, ValueError):
            resolved_format = None

    _, compression = get_compression(str(prepared))
    tmp_suffix = (
        f".tmp.{compression}"
        if compression
        else (f".tmp{prepared.suffix}" if resolved_format is None and prepared.suffix else ".tmp")
    )
    append_mode = bool(write_kwargs.get("append", False))
    ase_kwargs = {**write_kwargs, **({"format": resolved_format} if resolved_format else {})}

    def do_write(data: Atoms | list[Atoms]) -> None:
        with write_output_target(prepared, append=append_mode, suffix=tmp_suffix) as dest_path:
            write(str(dest_path), data, **ase_kwargs)

    try:
        do_write(payload)
    except PathSecurityError:
        raise
    except _ASE_WRITE_ERRORS as first_exc:
        has_sanitizable = any(
            bool(frame.constraints)
            or frame.calc is not None
            or (
                isinstance(getattr(frame, "info", None), dict)
                and any(
                    k not in {"charge", "spin"} or optional_int(v) is None
                    for k, v in frame.info.items()
                )
            )
            for frame in frames
        )
        if not has_sanitizable:
            raise RuntimeError(
                f"Failed to save {entity_label} to {prepared}: {first_exc}"
            ) from first_exc
        logger.warning(
            "Write of %s to %s failed (%s); retrying with sanitized copy",
            entity_label,
            prepared,
            first_exc,
        )
        sanitized: Atoms | list[Atoms] = (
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
    except OSError as exc:
        raise RuntimeError(f"Failed to save {entity_label} to {prepared}: {exc}") from exc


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

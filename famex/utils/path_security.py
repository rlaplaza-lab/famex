"""Path security utilities for FAMEX."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath


class PathSecurityError(ValueError):
    """Raised when an unsafe path is detected."""


_ENCODED_TRAVERSAL_MARKERS = ("%2e", "%2f", "%5c", "%00", "\\x")


def has_unsafe_components(path: Path | str, *, reject_parent_refs: bool = True) -> bool:
    """Return True if ``path`` has ``..``, nulls, or shell-expansion markers."""
    try:
        path_obj = Path(path)
    except (TypeError, ValueError):
        return True

    path_str = os.fspath(path)
    if "\x00" in path_str:
        return True
    if reject_parent_refs:
        # Use both POSIX and Windows parsers so ``..\..`` is caught on Linux hosts.
        parts = set(path_obj.parts)
        parts.update(PurePosixPath(path_str).parts)
        parts.update(PureWindowsPath(path_str).parts)
        if ".." in parts:
            return True
    lowered = path_str.lower()
    if any(marker in lowered for marker in _ENCODED_TRAVERSAL_MARKERS):
        return True
    if "$" in path_str:
        return True
    return bool(re.search(r"(^|[/\\])~", path_str))


def sanitize_filename(filename: str, allow_path_sep: bool = False) -> str:
    """Return a safe basename, or a sanitized relative path when ``allow_path_sep=True``."""
    if allow_path_sep:
        normalized = filename.replace("\\", "/")
        sanitized_parts: list[str] = []
        for part in normalized.split("/"):
            stripped = part.strip()
            if not stripped or stripped == ".":
                continue
            if stripped == "..":
                raise PathSecurityError(f"Filename '{filename}' contains unsafe traversal")
            clean_part = stripped.strip(". ").replace("..", "_")
            clean_part = re.sub(r"[^\w\-.]", "_", clean_part)
            if not clean_part or clean_part.isspace():
                raise PathSecurityError(f"Filename '{filename}' contains unsafe path segment")
            sanitized_parts.append(clean_part)
        if not sanitized_parts:
            raise PathSecurityError(f"Filename '{filename}' contains no safe characters")
        return "/".join(sanitized_parts)

    safe = os.path.basename(filename).strip(". ").replace("..", "_")
    safe = re.sub(r"[^\w\-.]", "_", safe)
    if not safe or safe.isspace():
        raise PathSecurityError(f"Filename '{filename}' contains no safe characters")
    return safe


def validate_safe_path(
    path: Path | str,
    base_dir: Path | str | None = None,
    must_exist: bool = False,
    allow_absolute: bool = False,
) -> Path:
    """Validate that a path is safe and within ``base_dir`` when provided."""
    try:
        path_obj = Path(path)
    except (TypeError, ValueError) as e:
        raise PathSecurityError(f"Invalid path: {e}") from e

    path_str = str(path)
    base_path = Path(base_dir).resolve() if base_dir else None
    reject_parent_refs = base_path is None
    if has_unsafe_components(path_obj, reject_parent_refs=reject_parent_refs):
        if "\x00" in path_str:
            raise PathSecurityError("Path contains null bytes")
        if reject_parent_refs and ".." in path_obj.parts:
            raise PathSecurityError("Path contains parent-directory components")
        raise PathSecurityError(f"Unsafe path detected: {path_str}")

    if not allow_absolute and not base_dir and path_obj.is_absolute():
        raise PathSecurityError(f"Absolute paths not allowed: {path_str}")

    try:
        if base_path is not None:
            resolved = (
                path_obj.resolve() if path_obj.is_absolute() else (base_path / path_obj).resolve()
            )
        else:
            resolved = path_obj.resolve()
    except (OSError, RuntimeError) as e:
        raise PathSecurityError(f"Cannot resolve path: {e}") from e

    if must_exist and not resolved.exists():
        raise PathSecurityError(f"Path does not exist: {path_str}")

    if base_path is not None:
        try:
            resolved.relative_to(base_path)
        except ValueError as e:
            raise PathSecurityError(
                f"Path '{path_str}' attempts to escape base directory '{base_dir}'",
            ) from e

    return resolved


def is_safe_relative_path(path: str) -> bool:
    """Lightweight relative-path safety check for validators."""
    if not path or not isinstance(path, str):
        return False
    if has_unsafe_components(path) or os.path.isabs(path):
        return False
    return bool(re.match(r"^[\w\-./]+\Z", path))


def validate_output_path(output_file: str | Path) -> Path:
    """Validate output file path for security and return a normalized ``Path``."""
    try:
        output_path = Path(output_file)
    except (TypeError, ValueError) as e:
        raise PathSecurityError(f"Invalid output path: {e}") from e

    if has_unsafe_components(output_path):
        raise PathSecurityError(f"Unsafe output path detected: {output_path}")

    return output_path


__all__ = [
    "PathSecurityError",
    "has_unsafe_components",
    "sanitize_filename",
    "validate_safe_path",
    "is_safe_relative_path",
    "validate_output_path",
]

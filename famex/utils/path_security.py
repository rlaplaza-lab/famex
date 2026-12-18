"""Path security utilities for FAMEX."""

from __future__ import annotations

import contextlib
import os
import re
import stat
import tempfile
from collections.abc import Generator
from pathlib import Path, PurePosixPath, PureWindowsPath

from famex.core.exceptions import FAMEXError


class PathSecurityError(FAMEXError, ValueError):
    """Raised when an unsafe path is detected."""

    def __init__(self, message: str, suggestion: str | None = None) -> None:
        FAMEXError.__init__(self, message, suggestion=suggestion)
        ValueError.__init__(self, message)


_ENCODED_TRAVERSAL_MARKERS = ("%2e", "%2f", "%5c", "%00")
_HEX_ESCAPE_TRAVERSAL_RE = re.compile(r"\\x(?:00|2e|2f|5c)", re.IGNORECASE)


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
    if _HEX_ESCAPE_TRAVERSAL_RE.search(path_str):
        return True
    if "$" in path_str:
        return True
    return bool(re.search(r"(^|[/\\])~", path_str))


def sanitize_filename(filename: str, allow_path_sep: bool = False) -> str:
    """Return a safe basename, or a sanitized relative path when ``allow_path_sep=True``."""
    normalized = filename.replace("\\", "/")
    if allow_path_sep:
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

    safe = os.path.basename(normalized).strip(". ").replace("..", "_")
    safe = re.sub(r"[^\w\-.]", "_", safe)
    if not safe or safe.isspace():
        raise PathSecurityError(f"Filename '{filename}' contains no safe characters")
    return safe


def validate_safe_path(
    path: Path | str,
    base_dir: Path | str | None = None,
    must_exist: bool = False,
    allow_absolute: bool | None = None,
) -> Path:
    """Validate that a path is safe and within ``base_dir`` when provided."""
    try:
        path_obj = Path(path)
    except (TypeError, ValueError) as e:
        raise PathSecurityError(f"Invalid path: {e}") from e

    path_str = str(path)
    if "\x00" in path_str:
        raise PathSecurityError("Path contains null bytes")

    raw_base_obj: Path | None = None
    if base_dir is not None:
        base_str = str(base_dir)
        if not base_str.strip():
            raise PathSecurityError("Base directory cannot be empty")
        raw_base_obj = Path(base_dir)
        base_path: Path | None = raw_base_obj.resolve()
    else:
        base_path = None

    effective_allow_absolute = (base_path is not None) if allow_absolute is None else allow_absolute
    reject_parent_refs = base_path is None

    check_target: Path | None = path_obj
    if base_path is not None and path_obj.is_absolute():
        check_target = None
        for candidate_base in (raw_base_obj, base_path):
            if candidate_base is None:
                continue
            try:
                check_target = path_obj.relative_to(candidate_base)
                break
            except ValueError:
                continue

    if check_target is not None and has_unsafe_components(
        check_target, reject_parent_refs=reject_parent_refs
    ):
        if reject_parent_refs and ".." in check_target.parts:
            raise PathSecurityError("Path contains parent-directory components")
        raise PathSecurityError(f"Unsafe path detected: {path_str}")

    if not effective_allow_absolute and path_obj.is_absolute():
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
        raw_str = os.fspath(output_file)
        output_path = Path(output_file)
    except (TypeError, ValueError) as e:
        raise PathSecurityError(f"Invalid output path: {e}") from e

    if not str(raw_str).strip() or str(raw_str).strip() in {".", ".."}:
        raise PathSecurityError(f"Unsafe output path detected: {output_file!r}")

    if has_unsafe_components(output_path):
        raise PathSecurityError(f"Unsafe output path detected: {output_path}")

    try:
        if output_path.is_symlink():
            raise PathSecurityError(f"Refusing to write output through symlink: {output_path}")
        if not output_path.is_absolute():
            cwd_resolved = Path.cwd().resolve()
            parent_resolved = (cwd_resolved / output_path.parent).resolve()
            try:
                parent_resolved.relative_to(cwd_resolved)
            except ValueError as e:
                raise PathSecurityError(
                    f"Unsafe output path detected (escapes working directory): {output_path}"
                ) from e
        else:
            # Reject symlinked ancestor components on explicit paths if any component is a symlink
            # only when targeting a symlinked file; directory symlinks like macOS /var -> /private/var
            # or system /tmp symlinks are valid, while output_path.is_symlink() above blocks file symlinks.
            pass
    except PathSecurityError:
        raise
    except OSError as e:
        raise PathSecurityError(f"Invalid output path: {e}") from e

    return output_path


def _current_process_umask() -> int:
    try:
        status_text = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in status_text.splitlines():
            if line.startswith("Umask:"):
                return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    current = os.umask(0o077)
    os.umask(current)
    return current


def _resolve_target_file_mode(target: Path, symlink_error_msg: str) -> int:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return 0o666 & ~_current_process_umask()
    if stat.S_ISLNK(st.st_mode):
        raise PathSecurityError(symlink_error_msg)
    return stat.S_IMODE(st.st_mode)


@contextlib.contextmanager
def atomic_temp_path(
    target: Path,
    *,
    symlink_error_msg: str | None = None,
) -> Generator[Path, None, None]:
    """Yield a sibling temp ``Path`` and atomically ``os.replace`` onto ``target``."""
    err_msg = symlink_error_msg or f"Refusing to write through symlink: {target}"
    target_mode = _resolve_target_file_mode(target, err_msg)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name[:160]}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
        yield Path(tmp_path)
        target_mode = _resolve_target_file_mode(target, err_msg)
        os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    symlink_error_msg: str | None = None,
) -> None:
    """Atomically write ``data`` to ``target`` via a sibling temp file."""
    with atomic_temp_path(target, symlink_error_msg=symlink_error_msg) as tmp_path:
        tmp_path.write_bytes(data)


def atomic_write_text(
    target: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    symlink_error_msg: str | None = None,
) -> None:
    """Atomically write ``text`` to ``target`` via a sibling temp file."""
    atomic_write_bytes(
        target,
        text.encode(encoding),
        symlink_error_msg=symlink_error_msg,
    )


__all__ = [
    "PathSecurityError",
    "atomic_temp_path",
    "atomic_write_bytes",
    "atomic_write_text",
    "has_unsafe_components",
    "sanitize_filename",
    "validate_safe_path",
    "is_safe_relative_path",
    "validate_output_path",
]

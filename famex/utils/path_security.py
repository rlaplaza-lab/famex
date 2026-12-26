"""Path security utilities for FAMEX."""

from __future__ import annotations

import contextlib
import errno
import os
import re
import stat
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path, PurePosixPath, PureWindowsPath

from famex.core.exceptions import FAMEXError


class PathSecurityError(FAMEXError, ValueError):
    """Raised when an unsafe path is detected."""


_UMASK_LOCK = threading.Lock()
_SAFE_TOKEN_NO_DOT_RE = re.compile(r"^[A-Za-z0-9_-]+\Z")
_SAFE_TOKEN_WITH_DOT_RE = re.compile(r"^[A-Za-z0-9_.-]+\Z")
_ENCODED_TRAVERSAL_MARKERS = ("%2e", "%2f", "%5c", "%00")
_HEX_ESCAPE_TRAVERSAL_RE = re.compile(r"\\x(?:00|2e|2f|5c)", re.IGNORECASE)
_TILDE_COMPONENT_RE = re.compile(r"(^|[/\\])~")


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
        parts = (
            set(path_obj.parts)
            | set(PurePosixPath(path_str).parts)
            | set(PureWindowsPath(path_str).parts)
        )
        if ".." in parts:
            return True
    lowered = path_str.lower()
    return (
        any(marker in lowered for marker in _ENCODED_TRAVERSAL_MARKERS)
        or bool(_HEX_ESCAPE_TRAVERSAL_RE.search(path_str))
        or "$" in path_str
        or bool(_TILDE_COMPONENT_RE.search(path_str))
    )


def validate_filename_token(
    value: str,
    *,
    name: str = "filename",
    allow_empty: bool = False,
    allow_dots: bool = False,
) -> str:
    """Validate a single filename token/prefix using a strict allowlist."""
    if not isinstance(value, str):
        raise PathSecurityError(f"Invalid {name}: expected string, got {type(value).__name__}")
    if not value:
        if allow_empty:
            return ""
        raise PathSecurityError(f"Invalid {name}: cannot be empty")
    if value in {".", ".."} or ".." in value:
        raise PathSecurityError(f"Invalid {name}: {value!r} contains unsafe dot components")
    pattern = _SAFE_TOKEN_WITH_DOT_RE if allow_dots else _SAFE_TOKEN_NO_DOT_RE
    if not pattern.match(value):
        allowed = (
            "ASCII letters, digits, '_', '-' and '.'"
            if allow_dots
            else "ASCII letters, digits, '_' and '-'"
        )
        raise PathSecurityError(f"Invalid {name}: {value!r} (only {allowed} are allowed)")
    return value


def _shortest_unshared_tail(path_obj: Path, bases: tuple[Path | None, ...]) -> Path:
    best: Path = path_obj
    for candidate in bases:
        if candidate is None:
            continue
        common_len = 0
        for p_part, b_part in zip(path_obj.parts, candidate.parts, strict=False):
            if p_part != b_part:
                break
            common_len += 1
        tail_parts = path_obj.parts[common_len:]
        tail = Path(*tail_parts) if tail_parts else Path(".")
        if len(tail.parts) < len(best.parts):
            best = tail
    return best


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
    base_path: Path | None = None
    if base_dir is not None:
        try:
            base_str = os.fspath(base_dir)
            if not isinstance(base_str, str) or not base_str.strip():
                raise PathSecurityError("Base directory cannot be empty")
            if "\x00" in base_str:
                raise PathSecurityError("Base directory contains null bytes")
            raw_base_obj = Path(base_str)
            base_path = raw_base_obj.resolve()
        except PathSecurityError:
            raise
        except (TypeError, ValueError, OSError, RuntimeError) as e:
            raise PathSecurityError(f"Invalid base directory: {e}") from e

    effective_allow_absolute = (base_path is not None) if allow_absolute is None else allow_absolute
    reject_parent_refs = base_path is None

    check_target: Path = path_obj
    if base_path is not None and path_obj.is_absolute():
        check_target = _shortest_unshared_tail(path_obj, (raw_base_obj, base_path))

    if has_unsafe_components(check_target, reject_parent_refs=reject_parent_refs):
        if reject_parent_refs and ".." in check_target.parts:
            raise PathSecurityError("Path contains parent-directory components")
        raise PathSecurityError(f"Unsafe path detected: {path_str}")

    if not effective_allow_absolute and path_obj.is_absolute():
        raise PathSecurityError(f"Absolute paths not allowed: {path_str}")

    try:
        if base_path is not None and not path_obj.is_absolute():
            resolved = (base_path / path_obj).resolve()
        else:
            resolved = path_obj.resolve()
    except (OSError, RuntimeError) as e:
        raise PathSecurityError(f"Cannot resolve path: {e}") from e

    if must_exist and not resolved.exists():
        raise PathSecurityError(f"Path does not exist: {path_str}")

    if base_path is not None:
        try:
            resolved_rel = resolved.relative_to(base_path)
        except ValueError as e:
            raise PathSecurityError(
                f"Path '{path_str}' attempts to escape base directory '{base_dir}'",
            ) from e
        if has_unsafe_components(resolved_rel, reject_parent_refs=True):
            raise PathSecurityError(f"Unsafe path detected: {path_str}")

    return resolved


def validate_output_path(output_file: str | Path) -> Path:
    """Validate output file path for security and return a normalized ``Path``."""
    try:
        raw_str = os.fspath(output_file)
        output_path = Path(output_file)
    except (TypeError, ValueError) as e:
        raise PathSecurityError(f"Invalid output path: {e}") from e

    if (
        not str(raw_str).strip()
        or str(raw_str).strip() in {".", ".."}
        or output_path in {Path("."), Path("..")}
    ):
        raise PathSecurityError(f"Unsafe output path detected: {output_file!r}")
    if has_unsafe_components(output_path):
        raise PathSecurityError(f"Unsafe output path detected: {output_path}")

    try:
        if output_path.is_symlink():
            raise PathSecurityError(f"Refusing to write output through symlink: {output_path}")
        if not output_path.is_absolute():
            cwd = Path.cwd()
            cursor = cwd
            for part in output_path.parent.parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    raise PathSecurityError(
                        f"Refusing to write output through symlinked directory: {cursor}"
                    )
            cwd_resolved = cwd.resolve()
            try:
                (cwd_resolved / output_path.parent).resolve().relative_to(cwd_resolved)
            except ValueError as e:
                raise PathSecurityError(
                    f"Unsafe output path detected (escapes working directory): {output_path}"
                ) from e
        else:
            for ancestor in output_path.parents:
                if ancestor.parent in (ancestor, ancestor.parent.parent):
                    break
                if ancestor.is_symlink():
                    raise PathSecurityError(
                        f"Refusing to write output through symlinked directory: {ancestor}"
                    )
    except PathSecurityError:
        raise
    except OSError as e:
        raise PathSecurityError(f"Invalid output path: {e}") from e

    return output_path


_DEFAULT_FILE_MODE = 0o666
_FALLBACK_UMASK = 0o077


def _current_process_umask() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Umask:"):
                return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    try:
        with tempfile.TemporaryDirectory(prefix=".famex-umask-") as tmp_dir:
            fd = os.open(
                os.path.join(tmp_dir, "probe"),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                _DEFAULT_FILE_MODE,
            )
            try:
                mode = stat.S_IMODE(os.fstat(fd).st_mode)
            finally:
                os.close(fd)
            return _DEFAULT_FILE_MODE & ~mode
    except OSError:
        with _UMASK_LOCK:
            current = os.umask(_FALLBACK_UMASK)
            os.umask(current)
            return current


def _resolve_target_file_mode(target: Path, symlink_error_msg: str) -> int:
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return _DEFAULT_FILE_MODE & ~_current_process_umask()
    if stat.S_ISLNK(st.st_mode):
        raise PathSecurityError(symlink_error_msg)
    return stat.S_IMODE(st.st_mode)


# Leave headroom for leading '.', random suffix, and extension under 255-byte POSIX NAME_MAX.
_MAX_TMP_PREFIX_LEN = 160


def safe_is_file(candidate: str | Path) -> bool:
    """Return True if ``candidate`` refers to an existing regular file without raising on non-paths."""
    try:
        return Path(candidate).is_file()
    except ValueError:
        return False
    except OSError as exc:
        if exc.errno in (errno.ENAMETOOLONG, errno.ENOTDIR, errno.EINVAL, errno.ENOENT):
            return False
        raise


@contextlib.contextmanager
def atomic_temp_path(
    target: Path,
    *,
    suffix: str = ".tmp",
    symlink_error_msg: str | None = None,
) -> Generator[Path, None, None]:
    """Yield a sibling temp ``Path`` and atomically ``os.replace`` onto ``target``."""
    err_msg = symlink_error_msg or f"Refusing to write through symlink: {target}"
    if target.is_symlink():
        raise PathSecurityError(err_msg)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name[:_MAX_TMP_PREFIX_LEN]}.",
            suffix=suffix,
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
        yield Path(tmp_path)
        os.chmod(tmp_path, _resolve_target_file_mode(target, err_msg))
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


@contextlib.contextmanager
def write_output_target(
    target: Path,
    *,
    append: bool = False,
    suffix: str = ".tmp",
    symlink_error_msg: str | None = None,
) -> Generator[Path, None, None]:
    """Yield ``target`` (for append mode) or an atomic temp path (for replace mode)."""
    err_msg = symlink_error_msg or f"Refusing to write through symlink: {target}"
    if append:
        if target.is_symlink():
            raise PathSecurityError(err_msg)
        yield target
        return
    with atomic_temp_path(target, suffix=suffix, symlink_error_msg=err_msg) as tmp_path:
        yield tmp_path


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
    atomic_write_bytes(target, text.encode(encoding), symlink_error_msg=symlink_error_msg)


__all__ = [
    "PathSecurityError",
    "atomic_temp_path",
    "atomic_write_bytes",
    "atomic_write_text",
    "has_unsafe_components",
    "safe_is_file",
    "validate_filename_token",
    "validate_output_path",
    "validate_safe_path",
    "write_output_target",
]

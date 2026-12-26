"""Shared helpers for backend calculator loading."""

from __future__ import annotations

import inspect
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

from famex.core.exceptions import FAMEXError
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading
from famex.utils.path_security import (
    PathSecurityError,
    has_unsafe_components,
    validate_safe_path,
)

logger = get_famex_logger(__name__)

_LOAD_ERROR_RULES: tuple[tuple[tuple[type[BaseException], ...], type[BaseException], str], ...] = (
    ((ImportError,), ImportError, "missing required dependencies"),
    ((ValueError, TypeError, KeyError), ValueError, "invalid model configuration"),
    ((OSError,), RuntimeError, "file access error"),
    ((RuntimeError,), RuntimeError, "runtime error"),
)

BACKEND_LOAD_EXCEPTIONS: tuple[type[BaseException], ...] = tuple(
    exc_type for catch_types, _, _ in _LOAD_ERROR_RULES for exc_type in catch_types
)


def callable_parameters(fn: Any) -> Mapping[str, Any]:
    """Return ``inspect.signature(fn).parameters`` or an empty mapping if uninspectable."""
    try:
        return inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}


def validate_local_checkpoint_path(
    model_path: str,
    *,
    must_exist: bool = True,
    allow_absolute: bool = True,
) -> str:
    """Validate a user-supplied local model checkpoint path."""
    if not isinstance(model_path, str) or not model_path.strip():
        raise PathSecurityError(f"Unsafe model path: {model_path!r}")
    if has_unsafe_components(model_path):
        raise PathSecurityError(
            f"Unsafe model path detected (path traversal attempt): {model_path}"
        )
    is_abs = os.path.isabs(model_path)
    if os.path.islink(model_path):
        raise PathSecurityError(f"Symlink model path not allowed: {model_path}")

    resolved = validate_safe_path(
        model_path,
        base_dir=None if (is_abs and allow_absolute) else os.getcwd(),
        must_exist=must_exist,
        allow_absolute=allow_absolute,
    )
    if not must_exist:
        return model_path
    if not resolved.is_file():
        raise ValueError(f"Model path is not a file: {model_path}")
    return str(resolved)


@contextmanager
def load_backend_calculator(
    backend: str,
    model_name: str | None,
    *,
    quiet: bool = True,
) -> Generator[None, None, None]:
    """Quiet-load a backend calculator and rewrite load failures."""
    try:
        if quiet:
            with quiet_backend_loading(
                backend,
                model_name,
                show_model_info=False,
            ):
                yield
        else:
            yield
    except FAMEXError:
        raise
    except BACKEND_LOAD_EXCEPTIONS as exc:
        label = model_name or backend
        for catch_types, raise_type, reason in _LOAD_ERROR_RULES:
            if isinstance(exc, catch_types):
                msg = f"Failed to load {backend} model '{label}': {reason}. Error: {exc}"
                logger.debug("%s", msg)
                raise raise_type(msg) from exc
        raise

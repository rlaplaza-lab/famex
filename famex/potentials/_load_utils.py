"""Shared helpers for backend calculator loading."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import NoReturn

from famex.core.exceptions import FAMEXError
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading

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


def raise_backend_load_error(
    backend: str,
    model_name: str | None,
    exc: BaseException,
) -> NoReturn:
    """Re-raise *exc* with a backend-specific message."""
    if isinstance(exc, FAMEXError):
        raise exc
    label = model_name or backend
    for catch_types, raise_type, reason in _LOAD_ERROR_RULES:
        if isinstance(exc, catch_types):
            msg = f"Failed to load {backend} model '{label}': {reason}. Error: {exc}"
            logger.debug("%s", msg)
            raise raise_type(msg) from exc
    raise TypeError(f"Unexpected backend load exception type: {type(exc).__name__}") from exc


@contextmanager
def load_backend_calculator(
    backend: str,
    model_name: str | None,
    model_path: str | None = None,
    device: str | None = None,
    *,
    show_model_info: bool = False,
    quiet: bool = True,
) -> Generator[None, None, None]:
    """Quiet-load a backend calculator and rewrite load failures."""
    try:
        if quiet:
            with quiet_backend_loading(
                backend,
                model_name,
                model_path,
                device,
                show_model_info=show_model_info,
            ):
                yield
        else:
            yield
    except FAMEXError:
        raise
    except BACKEND_LOAD_EXCEPTIONS as exc:
        raise_backend_load_error(backend, model_name, exc)

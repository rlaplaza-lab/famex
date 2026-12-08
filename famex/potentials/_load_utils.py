"""Shared helpers for backend calculator loading."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import NoReturn

from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading

logger = get_famex_logger(__name__)

BACKEND_LOAD_EXCEPTIONS = (ImportError, ValueError, TypeError, KeyError, OSError, RuntimeError)


def raise_backend_load_error(
    backend: str,
    model_name: str | None,
    exc: BaseException,
) -> NoReturn:
    """Re-raise *exc* with a backend-specific message."""
    label = model_name or backend
    if isinstance(exc, ImportError):
        msg = (
            f"Failed to load {backend} model '{label}': missing required dependencies. Error: {exc}"
        )
        logger.debug("%s", msg)
        raise ImportError(msg) from exc
    if isinstance(exc, ValueError | TypeError | KeyError):
        msg = f"Failed to load {backend} model '{label}': invalid model configuration. Error: {exc}"
        logger.debug("%s", msg)
        raise ValueError(msg) from exc
    if isinstance(exc, OSError):
        msg = f"Failed to load {backend} model '{label}': file access error. Error: {exc}"
        logger.debug("%s", msg)
        raise RuntimeError(msg) from exc
    if isinstance(exc, RuntimeError):
        msg = f"Failed to load {backend} model '{label}': runtime error. Error: {exc}"
        logger.debug("%s", msg)
        raise RuntimeError(msg) from exc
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
    except BACKEND_LOAD_EXCEPTIONS as exc:
        raise_backend_load_error(backend, model_name, exc)

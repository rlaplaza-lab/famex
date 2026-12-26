"""Core API exports for FAMEX."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from famex.core.exceptions import (
    BackendError,
    ConfigurationError,
    DependencyError,
    DownloadError,
    FAMEXError,
    StrategyError,
    StrategyNotFoundError,
    TSValidationError,
)

if TYPE_CHECKING:
    from famex.core.explorer import Explorer

__all__ = [
    "BackendError",
    "ConfigurationError",
    "DependencyError",
    "DownloadError",
    "Explorer",
    "FAMEXError",
    "StrategyError",
    "StrategyNotFoundError",
    "TSValidationError",
]


def __getattr__(name: str) -> Any:
    if name == "Explorer":
        import famex.strategies  # noqa: F401
        from famex.core.explorer import Explorer

        globals()[name] = Explorer
        return Explorer
    msg = f"module '{__name__}' has no attribute '{name}'"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

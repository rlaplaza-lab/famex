"""Core API exports for FAMEX."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from famex.core.exceptions import (
    CALCULATION_ERRORS,
    BackendError,
    ConfigurationError,
    DependencyError,
    DownloadError,
    FAMEXError,
    StrategyError,
    StrategyNotFoundError,
    TSValidationError,
)
from famex.utils.validation import lazy_module_getattr

if TYPE_CHECKING:
    from famex.core.explorer import Explorer, compute_needs_hessian

__all__ = [
    "CALCULATION_ERRORS",
    "BackendError",
    "ConfigurationError",
    "DependencyError",
    "DownloadError",
    "Explorer",
    "FAMEXError",
    "StrategyError",
    "StrategyNotFoundError",
    "TSValidationError",
    "compute_needs_hessian",
]


_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "Explorer": ("famex.core.explorer", "Explorer"),
    "compute_needs_hessian": ("famex.core.explorer", "compute_needs_hessian"),
}


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

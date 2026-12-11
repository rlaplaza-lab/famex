"""Utility functions for FAMEX.

This module lazily exposes backend availability, profiling, validation, and
device management helpers so importing ``famex.utils.*`` submodules stays fast.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "PerformanceProfiler": ("famex.utils.profiler", "PerformanceProfiler"),
    "FAMEXError": ("famex.core.exceptions", "FAMEXError"),
    "BackendError": ("famex.core.exceptions", "BackendError"),
    "DependencyError": ("famex.core.exceptions", "DependencyError"),
    "validate_atoms_compatibility": ("famex.utils.validation", "validate_atoms_compatibility"),
    "get_available_backends": ("famex.backends.availability", "get_available_backends"),
    "is_backend_available": ("famex.backends.availability", "is_backend_available"),
    "get_device_info": ("famex.utils.device", "get_device_info"),
    "get_optimal_device": ("famex.utils.device", "get_optimal_device"),
    "normalize_device": ("famex.utils.device", "normalize_device"),
    "resolve_backend_device": ("famex.utils.device", "resolve_backend_device"),
}

__all__ = [
    "PerformanceProfiler",
    "FAMEXError",
    "BackendError",
    "DependencyError",
    "validate_atoms_compatibility",
    "get_available_backends",
    "is_backend_available",
    "get_device_info",
    "get_optimal_device",
    "normalize_device",
    "resolve_backend_device",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

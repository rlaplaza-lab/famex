"""Backend management for FAMEX.

This module provides a unified interface for backend availability checking,
dependency management, calculator creation, and caching.
"""

from __future__ import annotations

import importlib
from typing import Any

from famex.backends.constants import (
    ALL_BACKENDS,
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_MOCK,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_SO3LR,
    BACKEND_TBLITE,
    BACKEND_UMA,
    ML_BACKENDS,
)

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "is_backend_available": ("famex.backends.availability", "is_backend_available"),
    "get_available_backends": ("famex.backends.availability", "get_available_backends"),
    "get_available_ml_backends": ("famex.backends.availability", "get_available_ml_backends"),
    "get_availability_reason": ("famex.backends.availability", "get_availability_reason"),
    "get_backend_error_message": ("famex.backends.availability", "get_backend_error_message"),
    "clear_availability_cache": ("famex.backends.availability", "clear_availability_cache"),
    "filter_available_backends": ("famex.backends.availability", "filter_available_backends"),
    "CalculatorRegistry": ("famex.backends.registry", "CalculatorRegistry"),
    "calculator_registry": ("famex.backends.registry", "calculator_registry"),
    "create_calculator": ("famex.backends.registry", "create_calculator"),
    "get_cached_calculator": ("famex.backends.cache", "get_cached_calculator"),
    "cache_calculator": ("famex.backends.cache", "cache_calculator"),
    "get_model_cache": ("famex.backends.cache", "get_model_cache"),
    "download_and_cache_model": ("famex.backends.cache", "download_and_cache_model"),
    "get_unified_cache": ("famex.backends.cache", "get_unified_cache"),
    "clear_all_caches": ("famex.backends.cache", "clear_all_caches"),
    "deps": ("famex.backends.dependencies", "deps"),
}

__all__ = [
    "is_backend_available",
    "get_available_backends",
    "get_available_ml_backends",
    "get_availability_reason",
    "get_backend_error_message",
    "clear_availability_cache",
    "filter_available_backends",
    "CalculatorRegistry",
    "calculator_registry",
    "create_calculator",
    "get_cached_calculator",
    "cache_calculator",
    "get_model_cache",
    "download_and_cache_model",
    "get_unified_cache",
    "clear_all_caches",
    "deps",
    "ALL_BACKENDS",
    "ML_BACKENDS",
    "BACKEND_MOCK",
    "BACKEND_AIMNET2",
    "BACKEND_UMA",
    "BACKEND_MACE",
    "BACKEND_SO3LR",
    "BACKEND_ORB",
    "BACKEND_TBLITE",
    "BACKEND_PET",
    "BACKEND_PYSCF",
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

"""Backend management for FAMEX."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from famex.backends.availability import (
        clear_availability_cache,
        filter_available_backends,
        get_availability_reason,
        get_available_backends,
        get_available_ml_backends,
        get_backend_error_message,
        is_backend_available,
    )
    from famex.backends.cache import (
        cache_calculator,
        clear_all_caches,
        evict_cached_calculator,
        get_cached_calculator,
        get_calculator_cache,
    )
    from famex.backends.dependencies import deps
    from famex.backends.registry import (
        CalculatorRegistry,
        calculator_registry,
        create_calculator,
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
    "get_calculator_cache": ("famex.backends.cache", "get_calculator_cache"),
    "get_cached_calculator": ("famex.backends.cache", "get_cached_calculator"),
    "cache_calculator": ("famex.backends.cache", "cache_calculator"),
    "evict_cached_calculator": ("famex.backends.cache", "evict_cached_calculator"),
    "clear_all_caches": ("famex.backends.cache", "clear_all_caches"),
    "deps": ("famex.backends.dependencies", "deps"),
}

__all__ = [
    "ALL_BACKENDS",
    "BACKEND_AIMNET2",
    "BACKEND_MACE",
    "BACKEND_MOCK",
    "BACKEND_ORB",
    "BACKEND_PET",
    "BACKEND_PYSCF",
    "BACKEND_SO3LR",
    "BACKEND_TBLITE",
    "BACKEND_UMA",
    "ML_BACKENDS",
    "CalculatorRegistry",
    "cache_calculator",
    "calculator_registry",
    "clear_all_caches",
    "clear_availability_cache",
    "create_calculator",
    "deps",
    "evict_cached_calculator",
    "filter_available_backends",
    "get_availability_reason",
    "get_available_backends",
    "get_available_ml_backends",
    "get_backend_error_message",
    "get_cached_calculator",
    "get_calculator_cache",
    "is_backend_available",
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

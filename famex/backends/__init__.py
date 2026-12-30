"""Backend management for FAMEX."""

from __future__ import annotations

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
from famex.utils.validation import lazy_module_getattr

if TYPE_CHECKING:
    from famex.backends.availability import (
        clear_availability_cache,
        filter_available_backends,
        get_availability_reason,
        get_available_backends,
        get_available_ml_backends,
        is_backend_available,
    )
    from famex.backends.cache import (
        clear_all_caches,
        evict_cached_calculator,
        get_or_create_cached_calculator,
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
    "clear_availability_cache": ("famex.backends.availability", "clear_availability_cache"),
    "filter_available_backends": ("famex.backends.availability", "filter_available_backends"),
    "CalculatorRegistry": ("famex.backends.registry", "CalculatorRegistry"),
    "calculator_registry": ("famex.backends.registry", "calculator_registry"),
    "create_calculator": ("famex.backends.registry", "create_calculator"),
    "get_or_create_cached_calculator": ("famex.backends.cache", "get_or_create_cached_calculator"),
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
    "get_or_create_cached_calculator",
    "is_backend_available",
]


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_IMPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

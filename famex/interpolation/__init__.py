"""Interpolation strategies for FAMEX with PEP 562 lazy imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from famex.interpolation.strategies import (
        INTERPOLATION_REGISTRY,
        GeodesicInterpolation,
        IDPPInterpolation,
        InterpolationStrategy,
        LinearInterpolation,
        get_interpolation_strategy,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "INTERPOLATION_REGISTRY": ("famex.interpolation.strategies", "INTERPOLATION_REGISTRY"),
    "GeodesicInterpolation": ("famex.interpolation.strategies", "GeodesicInterpolation"),
    "IDPPInterpolation": ("famex.interpolation.strategies", "IDPPInterpolation"),
    "InterpolationStrategy": ("famex.interpolation.strategies", "InterpolationStrategy"),
    "LinearInterpolation": ("famex.interpolation.strategies", "LinearInterpolation"),
    "get_interpolation_strategy": ("famex.interpolation.strategies", "get_interpolation_strategy"),
}

__all__ = [
    "INTERPOLATION_REGISTRY",
    "GeodesicInterpolation",
    "IDPPInterpolation",
    "InterpolationStrategy",
    "LinearInterpolation",
    "get_interpolation_strategy",
]


def __getattr__(name: str) -> Any:
    from famex.utils.validation import lazy_module_getattr

    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""Validation and coercion helpers for FAMEX."""

from __future__ import annotations

import decimal
import importlib
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeGuard, TypeVar

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms

_T = TypeVar("_T")

ZERO_NORM_TOL: float = 1e-12

__all__ = [
    "ZERO_NORM_TOL",
    "bond_key",
    "clean_optional_str",
    "is_finite_number",
    "lazy_module_getattr",
    "optional_finite_float",
    "optional_int",
    "require_compatible_structures",
    "require_int",
    "require_int_at_least",
    "require_non_empty_molecular_atoms",
    "require_non_negative_float",
    "require_non_periodic",
    "require_positive_float",
    "require_positive_int",
    "resolve_optional_param",
    "validate_unique_index_list",
]


def _is_numpy_type(value: Any, *names: str) -> bool:
    cls = type(value)
    return cls.__module__.startswith("numpy") and (not names or cls.__name__ in names)


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or _is_numpy_type(value, "bool")


def _is_rejected_scalar(value: Any) -> bool:
    return (
        _is_bool_like(value)
        or (isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real))
        or (
            _is_numpy_type(value)
            and (_is_numpy_type(value, "ndarray") or getattr(value, "ndim", 0) > 0)
        )
    )


def is_finite_number(value: Any) -> TypeGuard[int | float | np.integer | np.floating]:
    """Return True if ``value`` is a finite real number (rejecting ``bool``)."""
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def optional_finite_float(value: Any) -> float | None:
    """Coerce ``value`` to a finite ``float``, or return ``None`` if invalid."""
    if value is None or _is_rejected_scalar(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def optional_int(value: Any) -> int | None:
    """Coerce ``value`` to ``int``, or return ``None`` if that fails."""
    if value is None or _is_rejected_scalar(value):
        return None
    if isinstance(value, decimal.Decimal):
        if not value.is_finite() or value != value.to_integral_value():
            return None
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        fval = float(value)
        if not math.isfinite(fval) or not fval.is_integer():
            return None
        return int(fval)
    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def clean_optional_str(value: str | None) -> str | None:
    """Return stripped ``value`` if non-blank, otherwise ``None``."""
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    return None


def bond_key(i: int, j: int) -> tuple[int, int]:
    """Return a canonical unordered bond key ``(min, max)``."""
    return (i, j) if i < j else (j, i)


def _require_float(name: str, value: Any, *, strictly_positive: bool) -> float:
    if is_finite_number(value):
        out = float(value)
        if (out > 0.0) if strictly_positive else (out >= 0.0):
            return out
    label = "positive" if strictly_positive else "non-negative"
    raise ValueError(f"{name} must be {label} and finite, got {value!r}")


def require_positive_float(name: str, value: Any) -> float:
    """Validate that ``value`` is a positive finite real number (rejecting ``bool``)."""
    return _require_float(name, value, strictly_positive=True)


def require_non_negative_float(name: str, value: Any) -> float:
    """Validate that ``value`` is a non-negative finite real number (rejecting ``bool``)."""
    return _require_float(name, value, strictly_positive=False)


def _is_valid_int(value: Any, minimum: int) -> bool:
    return (
        not _is_bool_like(value) and isinstance(value, numbers.Integral) and int(value) >= minimum
    )


def require_int(name: str, value: Any) -> int:
    """Validate that ``value`` is an integer (rejecting ``bool``)."""
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def require_int_at_least(name: str, value: Any, minimum: int = 0) -> int:
    """Validate that ``value`` is an integer ``>= minimum`` (rejecting ``bool``)."""
    if not _is_valid_int(value, minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def require_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a strictly positive integer (rejecting ``bool``)."""
    if not _is_valid_int(value, 1):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def resolve_optional_param(
    value: Any,
    default: _T,
    validator: Callable[[str, Any], _T],
    name: str,
) -> _T:
    """Return ``default`` when ``value is None``, otherwise ``validator(name, value)``."""
    return default if value is None else validator(name, value)


def validate_unique_index_list(
    indices: Any,
    n_items: int | None = None,
    *,
    name: str = "indices",
    allow_empty: bool = False,
    deduplicate: bool = False,
) -> list[int]:
    """Validate a sequence of unique non-negative (or ``0..n_items - 1``) integer indices."""
    if not (
        (isinstance(indices, Sequence) and not isinstance(indices, (str, bytes)))
        or (_is_numpy_type(indices, "ndarray") and getattr(indices, "ndim", 0) == 1)
    ):
        raise ValueError(f"{name} must be a sequence of integer indices, got {type(indices)!r}")
    resolved: list[int] = []
    for raw_idx in indices:
        if _is_bool_like(raw_idx) or not isinstance(raw_idx, numbers.Integral):
            raise ValueError(f"{name} entries must be integers, got {raw_idx!r}")
        idx = int(raw_idx)
        if n_items is None:
            if idx < 0:
                raise ValueError(f"{name} index {idx} must be non-negative")
        elif idx < 0 or idx >= n_items:
            raise ValueError(f"{name} index {idx} is outside 0..{n_items - 1} (out of range)")
        resolved.append(idx)
    if deduplicate:
        resolved = list(dict.fromkeys(resolved))
    elif len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} must not contain duplicate indices")
    if not allow_empty and not resolved:
        raise ValueError(f"{name} must be non-empty")
    return resolved


def lazy_module_getattr(
    module_name: str,
    exports: Mapping[str, tuple[str, str | None]],
    name: str,
    module_globals: dict[str, Any],
) -> Any:
    """Resolve and cache a PEP 562 lazy export on ``module_name``."""
    target = exports.get(name)
    if target is None:
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
    mod_path, attr = target
    mod = importlib.import_module(mod_path)
    value = mod if attr is None else getattr(mod, attr)
    module_globals[name] = value
    return value


def require_non_periodic(atoms: Atoms, context: str = "FAMEX") -> None:
    """Reject periodic structures; FAMEX supports non-periodic molecular systems only."""
    if any(bool(flag) for flag in atoms.get_pbc()):
        raise ValueError(
            f"{context} only supports non-periodic molecular systems (atoms.pbc must be False)."
        )


def require_non_empty_molecular_atoms(atoms: Atoms, context: str = "FAMEX") -> None:
    """Reject empty or periodic ``Atoms`` objects."""
    if len(atoms) == 0:
        raise ValueError("Atoms object must contain at least one atom")
    require_non_periodic(atoms, context)


def require_compatible_structures(structures: Sequence[Atoms], labels: Sequence[str]) -> None:
    """Reject endpoint sets with different sizes or per-index elements."""
    if len(structures) < 2:
        return

    counts = [len(atoms) for atoms in structures]
    if len(set(counts)) != 1:
        detail = ", ".join(
            f"{label} ({count} atoms)" for label, count in zip(labels, counts, strict=True)
        )
        raise ValueError(f"Atom counts do not match: {detail}")

    symbols_0 = structures[0].get_chemical_symbols()
    for atoms, label in zip(structures[1:], labels[1:], strict=True):
        for index, (elem_0, elem_i) in enumerate(
            zip(symbols_0, atoms.get_chemical_symbols(), strict=True)
        ):
            if elem_0 != elem_i:
                raise ValueError(
                    f"Element mismatch at index {index}: {labels[0]} has {elem_0}, "
                    f"{label} has {elem_i}"
                )

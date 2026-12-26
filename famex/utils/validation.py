"""Validation and coercion helpers for FAMEX."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, TypeGuard

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

__all__ = [
    "bond_key",
    "clean_optional_str",
    "is_finite_number",
    "optional_finite_float",
    "optional_int",
    "require_compatible_structures",
    "require_int_at_least",
    "require_non_empty_molecular_atoms",
    "require_non_negative_float",
    "require_non_periodic",
    "require_positive_float",
    "require_positive_int",
]


_REJECTED_SCALAR_TYPES = (bool, np.bool_, complex, np.complexfloating, np.ndarray)


def is_finite_number(value: Any) -> TypeGuard[int | float | np.integer | np.floating]:
    """Return True if ``value`` is a finite real number (rejecting ``bool``)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def optional_finite_float(value: Any) -> float | None:
    """Coerce ``value`` to a finite ``float``, or return ``None`` if invalid."""
    if value is None or isinstance(value, _REJECTED_SCALAR_TYPES):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def optional_int(value: Any) -> int | None:
    """Coerce ``value`` to ``int``, or return ``None`` if that fails."""
    if value is None or isinstance(value, _REJECTED_SCALAR_TYPES):
        return None
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or not float(value).is_integer():
            return None
        return int(value)
    try:
        return int(value)
    except (ValueError, TypeError):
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
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, np.integer))
        and int(value) >= minimum
    )


def require_int_at_least(name: str, value: Any, minimum: int) -> int:
    """Validate that ``value`` is an integer ``>= minimum`` (rejecting ``bool``)."""
    if not _is_valid_int(value, minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def require_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a strictly positive integer (rejecting ``bool``)."""
    if not _is_valid_int(value, 1):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def require_non_periodic(atoms: Atoms, context: str = "FAMEX") -> None:
    """Reject periodic structures; FAMEX supports non-periodic molecular systems only."""
    if bool(np.any(atoms.get_pbc())):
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

"""Shared utilities for analysis module."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from ase import Atoms

COORD_NAMES = ("x", "y", "z")


def displaced_atoms(atoms: Atoms, atom_index: int, direction: int, displacement: float) -> Atoms:
    out = cast(Atoms, atoms.copy())
    out.positions[atom_index, direction] += displacement
    return out


def hessian_column_failure_message(
    column_index: int,
    indices: list[int],
    n_coords: int,
    error: BaseException,
) -> str:
    atom_index = indices[column_index // 3]
    coord_name = COORD_NAMES[column_index % 3]
    return (
        f"Failed to compute Hessian column for atom {atom_index}, "
        f"coordinate {coord_name} (index {column_index}/{n_coords - 1}): {error}"
    )


def validate_indices(atoms: Atoms, indices: list[int] | None) -> list[int]:
    if indices is None:
        return list(range(len(atoms)))
    if not isinstance(indices, list) or len(indices) == 0:
        raise ValueError("indices must be a non-empty list")
    if any(isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) for idx in indices):
        invalid_types = [
            idx
            for idx in indices
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer))
        ]
        raise ValueError(f"indices must contain integers, got: {invalid_types}")
    cleaned = [int(idx) for idx in indices]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("indices must be unique")
    if not all(0 <= idx < len(atoms) for idx in cleaned):
        invalid = [idx for idx in cleaned if not (0 <= idx < len(atoms))]
        raise ValueError(f"indices out of bounds: {invalid} (system has {len(atoms)} atoms)")
    return cleaned


_GET_PROPERTY_RAISE = object()


def _supports_calculator_property(calculator: Any, property_name: str) -> bool:
    if (
        hasattr(calculator, "implemented_properties")
        and property_name in calculator.implemented_properties
        and hasattr(calculator, "get_property")
    ):
        return True
    if hasattr(calculator, f"get_{property_name}"):
        return True
    return bool(hasattr(calculator, f"calculate_{property_name}"))


def get_calculator_property(
    calculator: Any,
    property_name: str,
    atoms: Atoms | None = None,
    default: Any = _GET_PROPERTY_RAISE,
) -> Any:
    if (
        hasattr(calculator, "implemented_properties")
        and property_name in calculator.implemented_properties
        and hasattr(calculator, "get_property")
    ):
        if atoms is not None:
            return calculator.get_property(property_name, atoms)
        return calculator.get_property(property_name)

    method_name = f"get_{property_name}"
    if hasattr(calculator, method_name):
        method = getattr(calculator, method_name)
        if atoms is not None:
            return method(atoms)
        return method()

    alt_method_name = f"calculate_{property_name}"
    if hasattr(calculator, alt_method_name):
        method = getattr(calculator, alt_method_name)
        if atoms is not None:
            return method(atoms)
        return method()

    if default is not _GET_PROPERTY_RAISE:
        return default

    raise AttributeError(f"Calculator does not support property '{property_name}'")


def has_calculator_property(calculator: Any, property_name: str) -> bool:
    return _supports_calculator_property(calculator, property_name)

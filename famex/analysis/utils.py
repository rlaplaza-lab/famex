"""Shared utilities for analysis module."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.constraints import SOFT_CONSTRAINT_TYPES
from famex.utils.hessian_ops import symmetrize_hessian

COORD_NAMES = ("x", "y", "z")


def displaced_atoms(atoms: Atoms, atom_index: int, direction: int, displacement: float) -> Atoms:
    out = cast(Atoms, atoms.copy())
    out.set_constraint()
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


def validate_adaptive_delta_params(
    delta_range: tuple[float, float],
    target_noise: float,
    max_iterations: int,
) -> tuple[float, float]:
    """Validate adaptive-delta search settings and return ``(min_delta, max_delta)``."""
    if not isinstance(delta_range, (tuple, list)) or len(delta_range) != 2:
        raise ValueError(f"Invalid delta_range: expected 2-element sequence, got {delta_range!r}")
    min_delta, max_delta = delta_range
    if (
        isinstance(min_delta, bool)
        or isinstance(max_delta, bool)
        or not np.isfinite(min_delta)
        or not np.isfinite(max_delta)
        or min_delta <= 0
        or max_delta <= 0
        or min_delta >= max_delta
    ):
        msg = (
            f"Invalid delta_range: require 0 < min_delta < max_delta, "
            f"got ({min_delta}, {max_delta})"
        )
        raise ValueError(msg)
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or int(max_iterations) < 1
    ):
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations!r}")
    if isinstance(target_noise, bool) or not np.isfinite(target_noise) or target_noise < 0:
        raise ValueError(f"target_noise must be non-negative and finite, got {target_noise!r}")
    return float(min_delta), float(max_delta)


_GET_PROPERTY_RAISE = object()


def _resolve_calculator_property_getter(
    calculator: Any,
    property_name: str,
) -> tuple[Callable[..., Any], bool] | None:
    """Resolve the callable getter for ``property_name`` on ``calculator``.

    Returns ``(getter, takes_property_name)`` or ``None`` if unsupported.
    """
    implemented = getattr(calculator, "implemented_properties", None)
    if (
        isinstance(implemented, Iterable)
        and not isinstance(implemented, (str, bytes))
        and property_name in implemented
    ):
        get_prop = getattr(calculator, "get_property", None)
        if callable(get_prop):
            return get_prop, True

    for prefix in ("get_", "calculate_"):
        method = getattr(calculator, f"{prefix}{property_name}", None)
        if callable(method):
            return method, False

    return None


def get_calculator_property(
    calculator: Any,
    property_name: str,
    atoms: Atoms | None = None,
    default: Any = _GET_PROPERTY_RAISE,
) -> Any:
    resolved = _resolve_calculator_property_getter(calculator, property_name)
    if resolved is not None:
        getter, takes_property_name = resolved
        if takes_property_name:
            if atoms is not None:
                return getter(property_name, atoms)
            return getter(property_name)
        if atoms is not None:
            return getter(atoms)
        return getter()

    if default is not _GET_PROPERTY_RAISE:
        return default

    raise AttributeError(f"Calculator does not support property '{property_name}'")


def has_calculator_property(calculator: Any, property_name: str) -> bool:
    return _resolve_calculator_property_getter(calculator, property_name) is not None


def compute_soft_constraint_hessian(
    atoms: Atoms,
    delta: float = 1e-4,
    *,
    indices: Sequence[int] | None = None,
    constraints: Sequence[Any] | None = None,
) -> np.ndarray | None:
    """Return finite-difference Hessian of soft spring constraints on ``atoms``, or ``None``."""
    raw_constraints = atoms.constraints if constraints is None else constraints
    soft = [c for c in raw_constraints if isinstance(c, SOFT_CONSTRAINT_TYPES)]
    if not soft:
        return None

    base_pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    if indices is None:
        active_dofs = np.arange(base_pos.size, dtype=int)
    else:
        active_dofs = np.asarray(
            [3 * int(i) + c for i in indices for c in range(3)],
            dtype=int,
        )
    n_active = int(active_dofs.size)
    if n_active == 0:
        return np.zeros((0, 0), dtype=np.float64)

    probe = atoms.copy()
    probe.set_constraint([])
    probe.calc = None

    h_soft = np.zeros((n_active, n_active), dtype=np.float64)
    flat_base = base_pos.ravel()
    for col_idx, dof in enumerate(active_dofs):
        trial = flat_base.copy()
        trial[dof] += delta
        probe.positions = trial.reshape(base_pos.shape)
        f_plus = np.zeros_like(base_pos)
        for constraint in soft:
            constraint.adjust_forces(probe, f_plus)

        trial[dof] = flat_base[dof] - delta
        probe.positions = trial.reshape(base_pos.shape)
        f_minus = np.zeros_like(base_pos)
        for constraint in soft:
            constraint.adjust_forces(probe, f_minus)

        col_full = -(f_plus - f_minus).ravel() / (2.0 * delta)
        h_soft[:, col_idx] = col_full[active_dofs]

    return symmetrize_hessian(h_soft)

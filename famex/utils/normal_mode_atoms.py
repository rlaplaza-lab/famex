"""Helpers for mapping normal modes to atom indices and fixed atoms."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from famex.utils.validation import validate_unique_index_list

__all__ = ["fixed_atom_indices", "free_atom_indices", "mode_atom_indices"]


def fixed_atom_indices(atoms: Atoms) -> np.ndarray:
    """Atom indices held fixed by any ``FixAtoms`` constraint on ``atoms``."""
    n_atoms = len(atoms)
    chunks: list[np.ndarray] = []
    for constraint in getattr(atoms, "constraints", ()):
        if not isinstance(constraint, FixAtoms):
            continue
        get_indices = getattr(constraint, "get_indices", None)
        if not callable(get_indices):
            continue
        raw = np.asarray(get_indices(), dtype=int).ravel()
        if raw.size:
            chunks.append(raw)
    if not chunks:
        return np.zeros(0, dtype=int)
    raw_all = np.concatenate(chunks)
    normalized = np.where(raw_all < 0, raw_all + n_atoms, raw_all)
    return np.unique(normalized[(normalized >= 0) & (normalized < n_atoms)])


def free_atom_indices(atoms: Atoms) -> list[int]:
    """Return sorted atom indices not held fixed by any ``FixAtoms`` constraint on ``atoms``."""
    fixed_set = {int(i) for i in fixed_atom_indices(atoms)}
    return [i for i in range(len(atoms)) if i not in fixed_set]


def mode_atom_indices(
    n_atoms: int,
    normal_modes: np.ndarray,
    frequency_result: dict[str, Any],
) -> list[int] | None:
    """Map normal-mode rows to atom indices, including partial Hessian analyses."""
    modes_arr = np.asarray(normal_modes)
    if modes_arr.ndim != 2 or n_atoms < 0:
        return None

    indices = frequency_result.get("indices")
    if indices is not None:
        try:
            resolved = validate_unique_index_list(indices, n_atoms, allow_empty=True)
        except ValueError:
            return None
        return resolved if modes_arr.shape[0] == 3 * len(resolved) else None

    if modes_arr.shape[0] == 3 * n_atoms:
        return list(range(n_atoms))
    return None

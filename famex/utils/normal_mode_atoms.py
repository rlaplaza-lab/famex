"""Helpers for mapping normal modes to atom indices and fixed atoms."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from famex.utils.validation import optional_int


def fixed_atom_indices(atoms: Atoms) -> np.ndarray:
    """Atom indices held fixed by any ``FixAtoms`` constraint on ``atoms``."""
    n_atoms = len(atoms)
    chunks = [
        np.asarray(c.get_indices(), dtype=int).ravel()
        for c in atoms.constraints
        if isinstance(c, FixAtoms)
    ]
    if not chunks:
        return np.zeros(0, dtype=int)
    raw = np.concatenate(chunks)
    normalized = np.where(raw < 0, raw + n_atoms, raw)
    return np.unique(normalized[(normalized >= 0) & (normalized < n_atoms)])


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
        if not isinstance(indices, (list, tuple, np.ndarray)):
            return None
        if modes_arr.shape[0] != 3 * len(indices):
            return None
        resolved: list[int] = []
        for raw_idx in indices:
            parsed = optional_int(raw_idx)
            if parsed is None or parsed < 0 or parsed >= n_atoms:
                return None
            resolved.append(parsed)
        if len(set(resolved)) != len(resolved):
            return None
        return resolved

    if modes_arr.shape[0] == 3 * n_atoms:
        return list(range(n_atoms))
    return None

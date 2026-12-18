"""Normal mode calculations for frequency analysis.

Uses ASE's ``VibrationsData`` for consistency with ASE conventions.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms, units
from numpy.typing import NDArray

from famex.analysis.ase_integration import frequencies_via_ase
from famex.analysis.physics_constants import SPEED_OF_LIGHT

__all__ = ["convert_frequency_unit", "diagonalize_mass_weighted_hessian"]


def diagonalize_mass_weighted_hessian(
    hessian: np.ndarray,
    atoms: Atoms,
    indices: list[int],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Diagonalize mass-weighted Hessian to obtain frequencies and Cartesian normal modes.

    Parameters
    ----------
    hessian : np.ndarray
        Hessian matrix (3N x 3N for N selected atoms) in eV/Å².
    atoms : Atoms
        ASE Atoms object.
    indices : list[int]
        Indices of atoms included in ``hessian``.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        ``(frequencies_cm1, modes)`` where ``frequencies_cm1`` are signed real
        values in cm⁻¹ (negative for imaginary modes) and ``modes`` has shape
        ``(3N, 3N)`` (one mode per column). Following ASE's ``VibrationsData``
        convention, each Cartesian column ``u_k = M^{-1/2} q_k`` is mass-weighted
        normalized (``u_k^T M u_k = 1``, units amu⁻¹/²) rather than Euclidean
        unit-norm.
    """
    return frequencies_via_ase(hessian, atoms, indices)


def convert_frequency_unit(frequencies: np.ndarray, unit: str) -> np.ndarray:
    """Convert frequencies from cm⁻¹ into ``'cm-1'``, ``'meV'``, or ``'THz'``."""
    if unit == "cm-1":
        return frequencies
    if unit == "meV":
        return np.asarray(frequencies * units.invcm * 1000, dtype=np.float64)
    if unit == "THz":
        return np.asarray(frequencies * SPEED_OF_LIGHT / 1e12, dtype=np.float64)
    msg = f"Unknown frequency unit: {unit} (supported units: cm-1, meV, THz)"
    raise ValueError(msg)

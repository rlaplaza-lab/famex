"""Molecular geometry property utilities for frequency analysis.

This module provides utility functions for determining molecular properties
such as linearity and degrees of freedom, which are needed for proper
frequency analysis.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import (
    AMU_ANGSTROM2_TO_KG_M2,
    BOLTZMANN_CONSTANT,
    HBAR,
    LINEARITY_MOMENT_THRESHOLD_AMU_ANG2,
    MOMENT_OF_INERTIA_FLOOR_KG_M2,
    ROTATIONAL_TEMPERATURE_FLOOR,
)

__all__ = [
    "determine_degrees_of_freedom",
    "is_linear_molecule",
    "rotational_temperatures_from_atoms",
]


def is_linear_molecule(atoms: Atoms, indices: list[int]) -> bool:
    """Check if molecule is linear based on geometry.

    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    indices : list[int]
        Indices of atoms to consider

    Returns
    -------
    bool
        True if molecule is linear, False otherwise

    """
    if len(indices) <= 2:
        return True

    return _check_linearity_inertia(atoms, indices)


def _check_linearity_inertia(atoms: Atoms, indices: list[int]) -> bool:
    """Check linearity using moment of inertia tensor.

    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    indices : list[int]
        Indices of atoms to consider

    Returns
    -------
    bool
        True if molecule is linear (smallest eigenvalue of inertia tensor is near zero)

    """
    atoms_subset = atoms[indices]
    masses = atoms_subset.get_masses()
    positions = atoms_subset.positions

    # Center of mass
    com = atoms_subset.get_center_of_mass()
    positions_centered = positions - com

    # Moment of inertia tensor
    r_sq = np.sum(positions_centered * positions_centered, axis=1)
    inertia_tensor = (float(np.sum(masses * r_sq)) * np.eye(3)) - (
        positions_centered.T * masses
    ) @ positions_centered

    # Eigenvalues of symmetric moment of inertia tensor (returned sorted ascending)
    eigenvalues = np.linalg.eigvalsh(inertia_tensor)

    return bool(eigenvalues[0] < LINEARITY_MOMENT_THRESHOLD_AMU_ANG2)


def determine_degrees_of_freedom(atoms: Atoms, indices: list[int]) -> int:
    """Determine number of degrees of freedom to remove (translation + rotation).

    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    indices : list[int]
        Indices of atoms to consider

    Returns
    -------
    int
        Number of degrees of freedom to remove:
        - 3 for single atom (translation only)
        - 5 for 2-atom or linear molecules (3 translation + 2 rotation)
        - 6 for non-linear molecules (3 translation + 3 rotation)

    """
    if len(indices) == 0:
        return 0
    if len(indices) == 1:
        return 3  # Only translation for single atom
    if len(indices) == 2:
        return 5  # 3 translation + 2 rotation for 2-atom molecules (always linear)
    if is_linear_molecule(atoms, indices):
        return 5  # 3 translation + 2 rotation for linear molecules
    return 6  # 3 translation + 3 rotation for non-linear molecules


def rotational_temperatures_from_atoms(atoms: Atoms, linear: bool) -> np.ndarray:
    """Compute rotational temperatures (K) from principal moments of inertia."""
    if len(atoms) == 1:
        return np.array([0.0, 0.0, 0.0])

    moments_amu_ang2 = np.sort(atoms.get_moments_of_inertia(vectors=False))
    moments_kg_m2 = moments_amu_ang2 * AMU_ANGSTROM2_TO_KG_M2

    with np.errstate(divide="ignore", invalid="ignore"):
        thetas = (HBAR**2) / (2 * moments_kg_m2 * BOLTZMANN_CONSTANT)

    thetas = np.where(moments_kg_m2 > MOMENT_OF_INERTIA_FLOOR_KG_M2, thetas, 0.0)
    positive_thetas = thetas[thetas > ROTATIONAL_TEMPERATURE_FLOOR]

    if linear:
        if len(positive_thetas) == 0:
            return np.array([0.0])
        return np.array([positive_thetas[-1]])

    if len(positive_thetas) >= 3:
        return positive_thetas[-3:]
    if len(positive_thetas) >= 1:
        return positive_thetas
    return np.array([0.0, 0.0, 0.0])

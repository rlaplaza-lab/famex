"""ASE integration layer for Hessian and frequency calculations.

This module provides wrapper functions to leverage ASE's Vibrations class
for basic cases while preserving FAMEX's advanced features.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms
from ase.vibrations import Vibrations
from ase.vibrations.data import VibrationsData
from numpy.typing import NDArray

from famex.analysis.physics_constants import normalize_frequencies_cm1
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from famex.analysis.hessian import CalculatorProtocol

logger = get_famex_logger(__name__)

__all__ = [
    "hessian_via_ase",
    "frequencies_via_ase",
    "can_use_ase",
]


def can_use_ase(
    method: str,
    richardson: bool,
    adaptive_delta: bool,
) -> bool:
    """Check if ASE can handle this Hessian calculation case.

    ASE's Vibrations class supports:
    - Central difference (3-point) method
    - Basic finite differences without advanced features

    ASE does NOT support:
    - 5-point or 7-point schemes
    - Richardson extrapolation
    - Adaptive delta selection

    Parameters
    ----------
    method : str
        Finite difference method ('forward', 'central', '5point', '7point')
    richardson : bool
        Whether Richardson extrapolation is requested
    adaptive_delta : bool
        Whether adaptive delta selection is requested

    Returns
    -------
    bool
        True if ASE can handle this case, False otherwise
    """
    if method != "central":
        return False

    # ASE doesn't support Richardson extrapolation
    if richardson:
        return False

    return not adaptive_delta


def _canonical_index_permutation(
    indices: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Return ``(sorted_indices, order, inv_order)`` mapping between caller and sorted order."""
    order = sorted(range(len(indices)), key=lambda k: indices[k])
    sorted_indices = [indices[k] for k in order]
    inv_order = [0] * len(order)
    for sorted_pos, orig_pos in enumerate(order):
        inv_order[orig_pos] = sorted_pos
    return sorted_indices, order, inv_order


def hessian_via_ase(
    atoms: Atoms,
    calculator: CalculatorProtocol,
    delta: float,
    indices: list[int] | None = None,
) -> NDArray[np.float64]:
    """Compute Hessian matrix using ASE's Vibrations class.

    This function wraps ASE's Vibrations class to compute the Hessian
    using finite differences. ASE uses central differences (3-point scheme).

    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    calculator : CalculatorProtocol
        Calculator compatible with ASE
    delta : float
        Displacement step size (Å)
    indices : list[int] | None
        Atom indices to include. If None, all atoms included.

    Returns
    -------
    NDArray[np.float64]
        Hessian matrix of shape (3N, 3N) where N is number of atoms in indices.
        Units are eV/Å².

    Notes
    -----
    - Uses ASE's Vibrations class which computes Hessian via central differences
    - Creates temporary directory for ASE's cache files
    - Cleans up temporary files after calculation
    - Forward / multi-point FD methods are selected in ``HessianCalculator``,
      not in this ASE wrapper
    """
    # Keep caller's calculator attached to atoms while running displaced FD on
    # an unconstrained, unwrapped copy so symmetry-breaking displacements and
    # constrained atoms still yield unconstrained PES derivatives.
    atoms.calc = calculator
    atoms_work = atoms.copy()
    atoms_work.set_constraint()
    atoms_work.calc = unwrap_symmetry_calculator(calculator)

    ase_indices: list[int] | None = None
    inv_order: list[int] | None = None
    if indices is not None:
        indices_list = list(indices)
        sorted_indices, _order, inv_order_calc = _canonical_index_permutation(indices_list)
        ase_indices = sorted_indices
        if sorted_indices != indices_list:
            inv_order = inv_order_calc

    hessian: NDArray[np.float64]
    with tempfile.TemporaryDirectory() as tmpdir:
        vib = Vibrations(
            atoms_work,
            indices=ase_indices,
            delta=delta,
            name=str(Path(tmpdir) / "vib"),
        )

        logger.info("Computing Hessian using ASE Vibrations...")

        # Run calculations
        vib.run()

        # Read results
        vib.read()

        # Extract Hessian
        hessian_raw: Any = vib.H
        if hessian_raw is None:
            msg = "ASE Vibrations failed to compute Hessian"
            raise RuntimeError(msg)
        hessian = cast(NDArray[np.float64], np.asarray(hessian_raw, dtype=np.float64).copy())

    if inv_order is not None:
        inv_coord_order = [3 * idx + axis for idx in inv_order for axis in range(3)]
        hessian = hessian[np.ix_(inv_coord_order, inv_coord_order)].copy()

    logger.debug("Hessian computed via ASE: shape %s", hessian.shape)

    return hessian


def frequencies_via_ase(
    hessian: NDArray[np.float64],
    atoms: Atoms,
    indices: list[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute frequencies and normal modes from Hessian using ASE's VibrationsData.

    This function uses ASE's VibrationsData.from_2d() to compute frequencies
    and normal modes from a Hessian matrix, ensuring consistency with ASE's
    conventions.

    Parameters
    ----------
    hessian : NDArray[np.float64]
        Hessian matrix (3N x 3N) where N is number of atoms in indices
    atoms : Atoms
        ASE Atoms object
    indices : list[int] | None
        Atom indices included in Hessian. If None, assumes all atoms.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Frequencies in cm^-1 and normal mode eigenvectors (Cartesian coordinates).
        Modes are for indices only (shape: 3N x 3N where N=len(indices)).
        Frequencies are signed real values in cm^-1 (negative for imaginary modes).

    Notes
    -----
    - Uses ASE's VibrationsData.from_2d() for consistency
    - Returns frequencies in cm^-1 as signed real values (negative for imaginary modes)
    - Normal modes are in Cartesian coordinates, normalized, for indices only
    """
    indices_list = list(range(len(atoms))) if indices is None else list(indices)
    sorted_indices, order, inv_order = _canonical_index_permutation(indices_list)
    needs_permute = sorted_indices != indices_list

    hessian_for_ase = np.asarray(hessian, dtype=np.float64)
    if needs_permute:
        coord_order = [3 * idx + axis for idx in order for axis in range(3)]
        hessian_for_ase = hessian_for_ase[np.ix_(coord_order, coord_order)]

    # Create VibrationsData from Hessian using sorted indices (ASE masks in ascending order)
    vib_data = VibrationsData.from_2d(atoms, hessian_for_ase, indices=sorted_indices)

    # Get frequencies (in cm^-1)
    frequencies = normalize_frequencies_cm1(vib_data.get_frequencies())

    # Get modes for indices only (not all atoms)
    # ASE returns modes as (3N, N, 3) array: (mode_index, atom_index, direction)
    # We need to convert to (3N, 3N) where each column is a mode (coordinate, mode)
    modes_3d = vib_data.get_modes(all_atoms=False)  # Shape: (3N, N, 3)
    if needs_permute:
        modes_3d = modes_3d[:, inv_order, :]

    # Reshape to (3N, 3N) with columns as modes
    modes = modes_3d.reshape(modes_3d.shape[0], -1).T

    return frequencies, modes

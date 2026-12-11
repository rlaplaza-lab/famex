"""ASE integration layer for Hessian and frequency calculations."""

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
    "can_use_ase",
    "frequencies_via_ase",
    "hessian_via_ase",
]


def can_use_ase(
    method: str,
    richardson: bool,
    adaptive_delta: bool,
) -> bool:
    """Check if ASE's Vibrations class can handle this Hessian calculation case."""
    if method != "central":
        return False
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
    """Compute Hessian matrix using ASE's Vibrations class without mutating ``atoms``."""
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
        vib.run()
        vib.read()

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
    """Compute frequencies and mass-weighted normal modes using ASE ``VibrationsData``."""
    indices_list = list(range(len(atoms))) if indices is None else list(indices)
    sorted_indices, order, inv_order = _canonical_index_permutation(indices_list)
    needs_permute = sorted_indices != indices_list

    hessian_for_ase = np.asarray(hessian, dtype=np.float64)
    if needs_permute:
        coord_order = [3 * idx + axis for idx in order for axis in range(3)]
        hessian_for_ase = hessian_for_ase[np.ix_(coord_order, coord_order)]

    vib_data = VibrationsData.from_2d(atoms, hessian_for_ase, indices=sorted_indices)
    frequencies = normalize_frequencies_cm1(vib_data.get_frequencies())

    modes_3d = vib_data.get_modes(all_atoms=False)
    if needs_permute:
        modes_3d = modes_3d[:, inv_order, :]

    modes = modes_3d.reshape(modes_3d.shape[0], -1).T
    return frequencies, modes

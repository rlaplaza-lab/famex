"""Symmetry-reduced finite-difference Hessians via libmolsymm DisplacementSet."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.physics_constants import DEFAULT_SYMMETRY_TOLERANCE
from famex.analysis.symmetry import (
    MolecularSymmetry,
    _centered_positions,
    expected_point_group_order,
    finalize_assembled_hessian,
    molecular_symmetry_from_calculator,
    unwrap_symmetry_calculator,
)
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class _LabFrameDisplacementSet:
    """Wrap a COM-centered ``molsymm.DisplacementSet`` to return lab-frame coordinates."""

    def __init__(self, inner: Any, com_offset: NDArray[np.float64]) -> None:
        self._inner = inner
        self._offset = np.asarray(com_offset, dtype=np.float64).reshape(1, 3)

    @property
    def n(self) -> int:
        return int(self._inner.n)

    @property
    def plus(self) -> list[NDArray[np.float64]]:
        return [
            np.asarray(geom, dtype=np.float64).reshape(-1, 3) + self._offset
            for geom in self._inner.plus
        ]

    @property
    def minus(self) -> list[NDArray[np.float64]]:
        return [
            np.asarray(geom, dtype=np.float64).reshape(-1, 3) + self._offset
            for geom in self._inner.minus
        ]

    def hessian_from_gradients(
        self,
        g_plus: Sequence[NDArray[np.float64]],
        g_minus: Sequence[NDArray[np.float64]],
    ) -> Any:
        return self._inner.hessian_from_gradients(g_plus, g_minus)


def unique_displacement_count(displacement_set: Any) -> int:
    """Return the number of unique ± geometries in a DisplacementSet."""
    return int(displacement_set.n)


def build_symmetry_displacement_set(
    atoms: Atoms,
    *,
    delta: float,
    molecular_symmetry: MolecularSymmetry | None = None,
    calculator: Any | None = None,
    indices: list[int] | None = None,
) -> Any | None:
    """Return a libmolsymm ``DisplacementSet`` when symmetry-reduced FD applies."""
    import molsymm

    symmetry = molecular_symmetry or molecular_symmetry_from_calculator(calculator)
    if symmetry is None or not symmetry.should_project:
        return None
    if indices is not None and list(indices) != list(range(len(atoms))):
        return None

    primary = float(getattr(symmetry.policy, "primary", DEFAULT_SYMMETRY_TOLERANCE))
    point_group = symmetry.resolved_point_group
    numbers = [int(z) for z in atoms.get_atomic_numbers()]
    centered, com = _centered_positions(atoms)

    try:
        analysis = molsymm.analyze(numbers, centered, primary=primary)
        if point_group and point_group != "C1" and str(analysis.point_group) != point_group:
            try:
                analysis.select_subgroup(point_group)
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.debug(
                    "Could not select subgroup %s on Analysis (%s); falling back to Cartesian FD",
                    point_group,
                    exc,
                )
                return None

        active_pg = str(analysis.point_group)
        exp_order = expected_point_group_order(active_pg)
        if exp_order is not None and int(analysis.order) != exp_order:
            tighter = min(primary * 0.25, DEFAULT_SYMMETRY_TOLERANCE)
            if tighter < primary:
                analysis = molsymm.analyze(numbers, centered, primary=tighter)
                if point_group and point_group != "C1" and str(analysis.point_group) != point_group:
                    analysis.select_subgroup(point_group)
                active_pg = str(analysis.point_group)
                exp_order = expected_point_group_order(active_pg)
            if exp_order is not None and int(analysis.order) != exp_order:
                logger.debug(
                    "Detected group %s has incomplete order %d (expected %d); skipping symmetry FD",
                    active_pg,
                    int(analysis.order),
                    exp_order,
                )
                return None

        if active_pg == "C1" or int(analysis.order) <= 1:
            return None
        displacement_set = analysis.displacements(step=float(delta))
        n_unique = int(displacement_set.n)
        if n_unique <= 0:
            return None
        return _LabFrameDisplacementSet(displacement_set, com)
    except CALCULATION_ERRORS as exc:
        logger.debug("libmolsymm DisplacementSet unavailable: %s", exc)
        return None


def atoms_from_displacement_geometry(
    reference: Atoms,
    geometry: NDArray[np.floating],
) -> Atoms:
    """Copy ``reference`` and set positions from a DisplacementSet geometry."""
    displaced = reference.copy()
    displaced.set_constraint()
    positions = np.asarray(geometry, dtype=np.float64)
    if positions.ndim == 1:
        positions = positions.reshape(-1, 3)
    displaced.positions = positions
    if reference.calc is not None:
        displaced.calc = unwrap_symmetry_calculator(reference.calc)
    return cast(Atoms, displaced)


def unique_displaced_atoms(
    atoms: Atoms,
    displacement_set: Any,
) -> tuple[list[Atoms], list[Atoms]]:
    """Build ASE Atoms for each plus/minus unique displacement geometry."""
    plus_geoms = displacement_set.plus
    minus_geoms = displacement_set.minus
    plus_atoms = [atoms_from_displacement_geometry(atoms, geom) for geom in plus_geoms]
    minus_atoms = [atoms_from_displacement_geometry(atoms, geom) for geom in minus_geoms]
    return plus_atoms, minus_atoms


def hessian_from_displacement_forces(
    atoms: Atoms,
    displacement_set: Any,
    forces_plus: Sequence[NDArray[np.floating]],
    forces_minus: Sequence[NDArray[np.floating]],
    *,
    calculator: Any | None = None,
    molecular_symmetry: MolecularSymmetry | None = None,
) -> NDArray[np.float64]:
    """Assemble a full Cartesian Hessian from unique ± force evaluations."""
    g_plus = [-np.asarray(f, dtype=np.float64).reshape(-1) for f in forces_plus]
    g_minus = [-np.asarray(f, dtype=np.float64).reshape(-1) for f in forces_minus]
    hessian = np.asarray(
        displacement_set.hessian_from_gradients(g_plus, g_minus),
        dtype=np.float64,
    )
    return finalize_assembled_hessian(
        atoms,
        hessian,
        calculator=calculator,
        molecular_symmetry=molecular_symmetry,
    )


def evaluate_symmetry_reduced_hessian(
    atoms: Atoms,
    displacement_set: Any,
    *,
    calculator: Any,
    batch: bool = False,
    molecular_symmetry: MolecularSymmetry | None = None,
) -> NDArray[np.float64]:
    """Evaluate unique ± displacements and assemble the Cartesian Hessian."""
    plus_atoms, minus_atoms = unique_displaced_atoms(atoms, displacement_set)
    raw_calculator = unwrap_symmetry_calculator(calculator)

    if batch:
        batch_results = raw_calculator.calculate_batch(
            plus_atoms + minus_atoms,
            properties=["forces"],
        )
        n_unique = len(plus_atoms)
        expected_results = 2 * n_unique
        if len(batch_results) != expected_results:
            raise RuntimeError(
                f"Batch evaluation returned {len(batch_results)} results, "
                f"expected {expected_results}"
            )
        forces_all: list[NDArray[np.float64]] = []
        for idx, result in enumerate(batch_results):
            raw_forces = result.get("forces") if isinstance(result, dict) else None
            if raw_forces is None:
                raise RuntimeError(f"Missing forces in batch result {idx}")
            arr = np.asarray(raw_forces, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Calculator returned non-finite forces in batch result {idx}")
            forces_all.append(arr)
        forces_plus = forces_all[:n_unique]
        forces_minus = forces_all[n_unique:]
    else:

        def _forces_for(geoms: list[Atoms]) -> list[NDArray[np.float64]]:
            out: list[NDArray[np.float64]] = []
            for displaced in geoms:
                displaced.set_constraint()
                displaced.calc = raw_calculator
                forces = np.asarray(displaced.get_forces(), dtype=np.float64)
                if not np.all(np.isfinite(forces)):
                    raise RuntimeError(
                        "Calculator returned non-finite forces at symmetry displacement"
                    )
                out.append(forces)
            return out

        forces_plus = _forces_for(plus_atoms)
        forces_minus = _forces_for(minus_atoms)

    return hessian_from_displacement_forces(
        atoms,
        displacement_set,
        forces_plus,
        forces_minus,
        calculator=calculator,
        molecular_symmetry=molecular_symmetry,
    )

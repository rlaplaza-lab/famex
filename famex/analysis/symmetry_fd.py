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
    finalize_assembled_hessian,
    molecular_symmetry_from_calculator,
    unwrap_symmetry_calculator,
)
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


def _displacement_attr(displacement_set: Any, name: str) -> Any:
    """Read ``n`` / ``plus`` / ``minus`` / ``step`` across molsymm API variants."""
    value = getattr(displacement_set, name)
    return value() if callable(value) else value


def unique_displacement_count(displacement_set: Any) -> int:
    """Return the number of unique ± geometries in a DisplacementSet."""
    return int(_displacement_attr(displacement_set, "n"))


def build_symmetry_displacement_set(
    atoms: Atoms,
    *,
    delta: float,
    molecular_symmetry: MolecularSymmetry | None = None,
    calculator: Any | None = None,
    indices: list[int] | None = None,
) -> Any | None:
    """Return a libmolsymm ``DisplacementSet`` when symmetry-reduced FD applies.

    Returns ``None`` when projection is inactive, the point group is C1, only a
    subset of atoms is selected, or libmolsymm cannot build the set.
    """
    import molsymm

    symmetry = molecular_symmetry or molecular_symmetry_from_calculator(calculator)
    if symmetry is None or not symmetry.should_project:
        return None
    if indices is not None and list(indices) != list(range(len(atoms))):
        return None

    primary = float(getattr(symmetry.policy, "primary", DEFAULT_SYMMETRY_TOLERANCE))
    point_group = symmetry.resolved_point_group
    numbers = [int(z) for z in atoms.get_atomic_numbers()]
    positions = np.asarray(atoms.get_positions(), dtype=np.float64)

    try:
        analysis = molsymm.analyze(numbers, positions, primary=primary)
        # Prefer the already-resolved explorer group when it matches detection.
        if point_group and point_group != "C1" and analysis.point_group != point_group:
            try:
                analysis.select_subgroup(point_group)
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.debug(
                    "Could not select subgroup %s on Analysis (%s); falling back to Cartesian FD",
                    point_group,
                    exc,
                )
                return None
        if analysis.point_group == "C1" or int(analysis.order) <= 1:
            return None
        displacement_set = analysis.displacements(step=float(delta))
        n_unique = int(_displacement_attr(displacement_set, "n"))
        if n_unique <= 0:
            return None
        return displacement_set
    except CALCULATION_ERRORS as exc:
        logger.debug("libmolsymm DisplacementSet unavailable: %s", exc)
        return None


def atoms_from_displacement_geometry(
    reference: Atoms,
    geometry: NDArray[np.floating],
) -> Atoms:
    """Copy ``reference`` and set positions from a DisplacementSet geometry."""
    displaced = reference.copy()
    positions = np.asarray(geometry, dtype=np.float64)
    if positions.ndim == 1:
        positions = positions.reshape(-1, 3)
    displaced.set_positions(positions)
    if reference.calc is not None:
        displaced.calc = unwrap_symmetry_calculator(reference.calc)
    return cast(Atoms, displaced)


def unique_displaced_atoms(
    atoms: Atoms,
    displacement_set: Any,
) -> tuple[list[Atoms], list[Atoms]]:
    """Build ASE Atoms for each plus/minus unique displacement geometry."""
    plus_geoms = _displacement_attr(displacement_set, "plus")
    minus_geoms = _displacement_attr(displacement_set, "minus")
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
    """Assemble a full Cartesian Hessian from unique ± force evaluations.

    ``displacement_set.hessian_from_gradients`` expects energy gradients
    ``g = ∇E = -F``, so forces are negated before assembly.
    """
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
    attach_calc: Any | None = None,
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
                calc_for_disp = attach_calc() if attach_calc is not None else raw_calculator
                displaced.calc = unwrap_symmetry_calculator(calc_for_disp)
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

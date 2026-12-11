"""Shared utilities for strategy implementations."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class StrategyUtils:
    @staticmethod
    def ensure_charge_spin_info(atoms: Atoms, charge: int = 0, spin: int = 1) -> None:
        resolved_charge, resolved_spin = extract_charge_spin_from_atoms(
            atoms,
            default_charge=charge,
            default_spin=spin,
        )
        ensure_atoms_charge_spin(atoms, resolved_charge, resolved_spin, overwrite=False)

    @staticmethod
    def get_step_count(optimizer: Any) -> int | None:
        if hasattr(optimizer, "get_number_of_steps"):
            steps = optimizer.get_number_of_steps()
            return (
                int(steps)
                if isinstance(steps, int | float) and not isinstance(steps, bool)
                else None
            )

        nsteps = getattr(optimizer, "nsteps", None)
        if isinstance(nsteps, int | float) and not isinstance(nsteps, bool):
            return int(nsteps)

        return None

    @staticmethod
    def get_convergence_status(optimizer: Any, atoms: Atoms) -> bool:
        converged_attr = getattr(optimizer, "converged", None)

        if callable(converged_attr):
            try:
                result = converged_attr()
                return bool(result)
            except TypeError:
                forces = atoms.get_forces()
                result = converged_attr(forces.flatten())
                return bool(result)

        return bool(converged_attr)

    @staticmethod
    def check_batch_support(calculator: Any) -> bool:
        return (
            calculator is not None
            and callable(getattr(calculator, "calculate_batch", None))
            and getattr(calculator, "supports_batch_evaluation", False) is True
        )

    @staticmethod
    def calculate_batch_energies_forces(
        path: list[Atoms],
        calculator: Any,
        supports_batch: bool,
    ) -> tuple[list[float], list[np.ndarray], bool]:
        energies: list[float] = []
        forces_list: list[np.ndarray] = []
        batch_ok = supports_batch

        if batch_ok:
            try:
                batch_results = calculator.calculate_batch(path, properties=["energy", "forces"])
                if len(batch_results) != len(path):
                    raise ValueError(
                        f"Batch result length {len(batch_results)} != path length {len(path)}"
                    )

                for atoms, result in zip(path, batch_results, strict=True):
                    if "energy" not in result or "forces" not in result:
                        raise KeyError("Batch result missing energy or forces")
                    energy_val = float(result["energy"])
                    force_arr = np.asarray(result["forces"], dtype=np.float64).copy()
                    for constraint in atoms.constraints:
                        adjust_forces = getattr(constraint, "adjust_forces", None)
                        if callable(adjust_forces):
                            adjust_forces(atoms, force_arr)
                    energies.append(energy_val)
                    forces_list.append(force_arr)

            except CALCULATION_ERRORS as e:
                logger.warning(
                    "Batch evaluation failed, falling back to individual calculations: %s",
                    e,
                )
                energies.clear()
                forces_list.clear()
                batch_ok = False

        if not batch_ok:
            for atoms in path:
                forces_list.append(np.asarray(atoms.get_forces(), dtype=np.float64))
                energies.append(float(atoms.get_potential_energy()))

        return energies, forces_list, batch_ok

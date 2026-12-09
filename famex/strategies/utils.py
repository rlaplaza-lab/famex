"""Shared utilities for strategy implementations."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from famex.core.charge_spin import ensure_atoms_charge_spin
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class StrategyUtils:
    @staticmethod
    def ensure_charge_spin_info(atoms: Atoms, charge: int = 0, spin: int = 1) -> None:
        ensure_atoms_charge_spin(atoms, charge, spin, overwrite=False)

    @staticmethod
    def get_step_count(optimizer: Any) -> int | None:
        if hasattr(optimizer, "get_number_of_steps"):
            steps = optimizer.get_number_of_steps()
            return int(steps) if isinstance(steps, int | float) else None

        nsteps = getattr(optimizer, "nsteps", None)
        if isinstance(nsteps, int | float):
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
            and hasattr(calculator, "calculate_batch")
            and hasattr(calculator, "supports_batch_evaluation")
            and calculator.supports_batch_evaluation
        )

    @staticmethod
    def calculate_batch_energies_forces(
        path: list[Atoms],
        calculator: Any,
        supports_batch: bool,
    ) -> tuple[list[float], list[np.ndarray], bool]:
        energies = []
        forces_list = []
        batch_ok = supports_batch

        if batch_ok:
            try:
                batch_results = calculator.calculate_batch(path, properties=["energy", "forces"])

                for result in batch_results:
                    if "energy" not in result or "forces" not in result:
                        raise KeyError("Batch result missing energy or forces")
                    energies.append(result["energy"])
                    forces_list.append(result["forces"])

                if len(energies) != len(path):
                    raise ValueError(
                        f"Batch result length {len(energies)} != path length {len(path)}"
                    )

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
                forces_list.append(atoms.get_forces())
                energies.append(atoms.get_potential_energy())

        return energies, forces_list, batch_ok

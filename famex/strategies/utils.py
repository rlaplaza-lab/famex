"""Shared utilities for strategy implementations."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
)
from famex.potentials.torchsim_batch import (
    check_calculator_batch_support,
    evaluate_atoms_batch_properties,
)


class StrategyUtils:
    @staticmethod
    def ensure_charge_spin_info(
        atoms: Atoms,
        charge: int = DEFAULT_CHARGE,
        spin: int = DEFAULT_MULTIPLICITY,
    ) -> None:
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
                constrained_fn = getattr(optimizer, "_constrained_forces", None)
                forces = constrained_fn() if callable(constrained_fn) else atoms.get_forces()
                result = converged_attr(np.asarray(forces, dtype=float).flatten())
                return bool(result)

        return bool(converged_attr)

    @staticmethod
    def check_batch_support(calculator: Any) -> bool:
        return check_calculator_batch_support(calculator)

    @staticmethod
    def calculate_batch_energies_forces(
        path: list[Atoms],
        calculator: Any,
        supports_batch: bool,
    ) -> tuple[list[float], list[np.ndarray], bool]:
        batch_entries = evaluate_atoms_batch_properties(
            path,
            calculator,
            properties=("energy", "forces"),
            supports_batch=supports_batch,
        )
        if batch_entries is not None:
            energies = [float(item["energy"]) for item in batch_entries]
            forces_list = [np.asarray(item["forces"], dtype=np.float64) for item in batch_entries]
            return energies, forces_list, True

        energies = []
        forces_list = []
        for atoms in path:
            forces_list.append(np.asarray(atoms.get_forces(), dtype=np.float64))
            energies.append(float(atoms.get_potential_energy()))
        return energies, forces_list, False

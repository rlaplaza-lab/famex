"""Calculator management for FAMEX Explorer."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_MOCK,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_SO3LR,
    BACKEND_TBLITE,
    BACKEND_UMA,
    DEFAULT_AIMNET2_MODEL,
    DEFAULT_MACE_MODEL,
    DEFAULT_ORB_MODEL,
    DEFAULT_PET_MODEL,
    DEFAULT_PYSCF_MODEL,
    DEFAULT_SO3LR_MODEL,
    DEFAULT_TBLITE_MODEL,
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
)
from famex.backends.registry import calculator_registry, create_calculator
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    check_electron_spin_parity,
    effective_uma_default_spin,
    extract_charge_spin_from_atoms,
    sync_atoms_charge_spin,
)
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.utils.device import resolve_backend_device
from famex.utils.logging import get_famex_logger, is_in_quiet_context, print_model_info

logger = get_famex_logger(__name__)


class CalculatorManager:
    """Manages calculator creation and attachment for Explorer."""

    def __init__(
        self,
        backend: str,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        verbose: int = 1,
        task_name: str | None = None,
        dftd3_functional: str | None = None,
        molecular_symmetry: Any = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.model_path = model_path
        self.device = resolve_backend_device(backend, device)
        self.default_charge = default_charge
        self.default_spin = default_spin
        self.verbose = verbose
        self.task_name = task_name
        self.dftd3_functional = dftd3_functional
        self.molecular_symmetry = molecular_symmetry
        self._model_info_printed = False
        self._warned_about_defaults = False
        self._warned_parity = False
        self._created_calculators: list[Any] = []

    def reset_structure_warnings(self) -> None:
        """Reset per-structure default/parity warning flags when a new structure is loaded."""
        self._warned_about_defaults = False
        self._warned_parity = False

    def _effective_default_spin(self) -> int:
        if self.backend.lower() == BACKEND_UMA and self.task_name is not None:
            return effective_uma_default_spin(self.task_name, self.default_spin)
        return self.default_spin

    def get_effective_model_name(self) -> str:
        if self.model_name is not None:
            return self.model_name

        backend_lower = self.backend.lower()
        if backend_lower == BACKEND_UMA:
            return DEFAULT_UMA_MODEL
        if backend_lower == BACKEND_AIMNET2:
            return self.model_path or DEFAULT_AIMNET2_MODEL
        if backend_lower == BACKEND_MACE:
            return DEFAULT_MACE_MODEL
        if backend_lower == BACKEND_ORB:
            return DEFAULT_ORB_MODEL
        if backend_lower == BACKEND_SO3LR:
            return DEFAULT_SO3LR_MODEL
        if backend_lower == BACKEND_PET:
            return self.model_path or DEFAULT_PET_MODEL
        if backend_lower == BACKEND_MOCK:
            return "mock-model"
        if backend_lower == BACKEND_TBLITE:
            return DEFAULT_TBLITE_MODEL
        if backend_lower == BACKEND_PYSCF:
            return DEFAULT_PYSCF_MODEL
        if calculator_registry.is_registered(self.backend):
            return self.backend
        raise ValueError(f"Unknown backend: {self.backend!r}")

    def _is_non_omol_uma(self) -> bool:
        return (
            self.backend.lower() == BACKEND_UMA
            and self.task_name is not None
            and self.task_name.strip().lower() != DEFAULT_UMA_TASK
        )

    def create_and_attach_calculator(
        self,
        atoms: Atoms,
        *,
        needs_hessian: bool = False,
    ) -> Any:
        effective_default_spin = self._effective_default_spin()
        ignore_inferred_spin = self._is_non_omol_uma()
        charge, spin, charge_present, spin_present = extract_charge_spin_from_atoms(
            atoms,
            self.default_charge,
            effective_default_spin,
            return_presence=True,
            ignore_inferred_spin=ignore_inferred_spin,
        )

        if (not charge_present or not spin_present) and not self._warned_about_defaults:
            missing_parts = []
            if not charge_present:
                missing_parts.append(f"charge={charge}")
            if not spin_present:
                missing_parts.append(f"spin={spin}")
            missing_msg = ", ".join(missing_parts)

            if charge != 0 or spin != effective_default_spin:
                logger.warning(
                    "Charge and/or spin not specified in atoms. Using defaults: %s",
                    missing_msg,
                )
            else:
                logger.debug(
                    "Charge and/or spin not specified in atoms. Using defaults: %s",
                    missing_msg,
                )
            self._warned_about_defaults = True

        if len(atoms) > 0 and spin >= 1 and not self._warned_parity:
            parity_warning = check_electron_spin_parity(
                atoms,
                charge,
                spin,
            )
            if parity_warning is not None:
                logger.warning("%s", parity_warning)
                self._warned_parity = True

        sync_atoms_charge_spin(
            atoms,
            charge,
            spin,
            charge_present=charge_present,
            spin_present=spin_present,
            ignore_inferred_spin=ignore_inferred_spin,
        )

        effective_model_name = self.get_effective_model_name()
        calc = create_calculator(
            backend=self.backend,
            model_name=self.model_name,
            model_path=self.model_path,
            device=self.device,
            default_charge=self.default_charge,
            default_spin=effective_default_spin,
            charge=None,
            mult=None,
            verbose=self.verbose,
            needs_hessian=needs_hessian,
            task_name=self.task_name,
            dftd3_functional=self.dftd3_functional,
        )

        if not self._model_info_printed and not is_in_quiet_context():
            print_model_info(
                self.backend,
                effective_model_name,
                self.model_path,
                self.device,
                verbose=self.verbose,
            )
            self._model_info_printed = True

        if not any(existing is calc for existing in self._created_calculators):
            self._created_calculators.append(calc)
            if len(self._created_calculators) > 8:
                del self._created_calculators[:-8]

        if self.molecular_symmetry is not None and self.molecular_symmetry.should_project:
            calc = SymmetryCalculatorWrapper(calc, self.molecular_symmetry)
        atoms.calc = calc
        return calc

"""Calculator management for FAMEX Explorer."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.backends.constants import (
    DEFAULT_MACE_MODEL,
    DEFAULT_ORB_MODEL,
    DEFAULT_PET_MODEL,
    DEFAULT_PYSCF_MODEL,
    DEFAULT_SO3LR_MODEL,
    DEFAULT_TBLITE_MODEL,
    DEFAULT_UMA_MODEL,
)
from famex.backends.registry import create_calculator
from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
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
        default_charge: int = 0,
        default_spin: int = 1,
        verbose: int = 1,
        task_name: str | None = None,
        dftd3_functional: str | None = None,
        molecular_symmetry: Any | None = None,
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

    def get_effective_model_name(self) -> str:
        if self.model_name is not None:
            return self.model_name

        backend_lower = self.backend.lower()
        if backend_lower == "uma":
            return DEFAULT_UMA_MODEL
        if backend_lower == "aimnet2":
            return "aimnet2"
        if backend_lower == "mace":
            return DEFAULT_MACE_MODEL
        if backend_lower == "orb":
            return DEFAULT_ORB_MODEL
        if backend_lower == "so3lr":
            return self.model_path or DEFAULT_SO3LR_MODEL
        if backend_lower == "pet":
            return DEFAULT_PET_MODEL
        if backend_lower == "mock":
            return "mock-model"
        if backend_lower == "tblite":
            return DEFAULT_TBLITE_MODEL
        if backend_lower == "pyscf":
            return DEFAULT_PYSCF_MODEL
        raise ValueError(f"Unknown backend: {self.backend!r}")

    def create_and_attach_calculator(
        self,
        atoms: Atoms,
        *,
        needs_hessian: bool = False,
    ) -> Any:
        charge, spin, charge_present, spin_present = extract_charge_spin_from_atoms(
            atoms,
            self.default_charge,
            self.default_spin,
            return_presence=True,
        )

        if (not charge_present or not spin_present) and not self._warned_about_defaults:
            missing_parts = []
            if not charge_present:
                missing_parts.append(f"charge={charge}")
            if not spin_present:
                missing_parts.append(f"spin={spin}")
            missing_msg = ", ".join(missing_parts)

            if self.verbose >= 2:
                logger.debug(
                    "Charge and/or spin not specified in atoms. Using defaults: %s",
                    missing_msg,
                )
            elif charge != 0 or spin != 1:
                logger.warning(
                    "Charge and/or spin not specified in atoms. Using defaults: %s",
                    missing_msg,
                )
            self._warned_about_defaults = True

        ensure_atoms_charge_spin(atoms, charge, spin, overwrite=False)

        if not self._model_info_printed:
            if not is_in_quiet_context():
                effective_model_name = self.get_effective_model_name()
                print_model_info(
                    self.backend,
                    effective_model_name,
                    self.model_path,
                    self.device,
                    verbose=self.verbose,
                )
            self._model_info_printed = True

        calc = create_calculator(
            backend=self.backend,
            model_name=self.model_name,
            model_path=self.model_path,
            device=self.device,
            default_charge=self.default_charge,
            default_spin=self.default_spin,
            charge=charge,
            mult=spin,
            verbose=self.verbose,
            needs_hessian=needs_hessian,
            task_name=self.task_name,
            dftd3_functional=self.dftd3_functional,
        )
        if self.molecular_symmetry is not None and self.molecular_symmetry.should_project:
            calc = SymmetryCalculatorWrapper(calc, self.molecular_symmetry)
        atoms.calc = calc
        return calc

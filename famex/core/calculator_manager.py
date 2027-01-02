"""Calculator management for FAMEX Explorer."""

from __future__ import annotations

import contextlib
import weakref
from typing import Any

from ase import Atoms

from famex.backends.constants import (
    BACKEND_UMA,
    DEFAULT_MODELS,
    DEFAULT_UMA_TASK,
    MODEL_PATH_BACKENDS,
    normalize_backend_name,
)
from famex.backends.model_names import (
    backend_model_supports_charge_spin,
    backend_model_supports_open_shell_spin,
    format_unsupported_charge_spin_warning,
)
from famex.backends.registry import (
    calculator_registry,
    create_calculator,
    unavailable_backend_error,
)
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    effective_uma_default_spin,
    normalize_uma_task_name,
    resolve_charge_and_spin,
    sync_atoms_charge_spin,
)
from famex.utils.device import resolve_backend_device
from famex.utils.logging import get_famex_logger, is_in_quiet_context, print_model_info
from famex.utils.validation import clean_optional_str, require_int, require_int_at_least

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
        self.backend = backend.strip()
        self.model_name = model_name
        self.model_path = model_path
        self.device = resolve_backend_device(self.backend, device)
        self.default_charge = default_charge
        self.default_spin = default_spin
        self.verbose = verbose
        self.task_name = task_name
        self.dftd3_functional = dftd3_functional
        self.molecular_symmetry = molecular_symmetry
        self._model_info_printed = False
        self._logged_default_levels: set[bool] = set()
        self._warned_charge_spin_keys: set[tuple[str, str]] = set()
        self._created_calculators: weakref.WeakSet[Any] = weakref.WeakSet()

    @property
    def default_charge(self) -> int:
        return self._default_charge

    @default_charge.setter
    def default_charge(self, value: Any) -> None:
        self._default_charge = require_int("default_charge", value)

    @property
    def default_spin(self) -> int:
        return self._default_spin

    @default_spin.setter
    def default_spin(self, value: Any) -> None:
        self._default_spin = require_int_at_least("default_spin", value, 0)

    def reset_structure_warnings(self) -> None:
        """Reset per-structure default warning flags when a new structure is loaded."""
        self._logged_default_levels.clear()
        self._warned_charge_spin_keys.clear()

    def is_managed_calculator(self, calc: Any) -> bool:
        """Return True if ``calc`` (or any unwrapped inner calculator) was created here."""
        if calc is None or not self._created_calculators:
            return False
        from famex.analysis.symmetry import iter_unwrapped_calculators

        return any(inner in self._created_calculators for inner in iter_unwrapped_calculators(calc))

    def _effective_default_spin(self) -> int:
        return (
            effective_uma_default_spin(self.task_name, self.default_spin)
            if normalize_backend_name(self.backend) == BACKEND_UMA
            else self.default_spin
        )

    def _is_non_omol_uma(self) -> bool:
        return (
            normalize_backend_name(self.backend) == BACKEND_UMA
            and normalize_uma_task_name(self.task_name) != DEFAULT_UMA_TASK
        )

    def validate_electronic_state(
        self, atoms: Atoms, *, warn_unsupported: bool = True
    ) -> tuple[int, int, bool, bool]:
        """Resolve and validate ``(charge, spin, charge_present, spin_present)`` for ``atoms``."""
        charge, spin, c_pres, s_pres = resolve_charge_and_spin(
            atoms,
            default_charge=self.default_charge,
            default_spin=self._effective_default_spin(),
            allow_zero_spin=self._is_non_omol_uma(),
            return_presence=True,
        )
        if warn_unsupported:
            backend_key = normalize_backend_name(self.backend)
            if (
                charge != DEFAULT_CHARGE or spin != DEFAULT_MULTIPLICITY
            ) and not backend_model_supports_charge_spin(
                self.backend, model_name=self.model_name, model_path=self.model_path
            ):
                eff_model, msg = format_unsupported_charge_spin_warning(
                    self.backend,
                    model_name=self.model_name,
                    model_path=self.model_path,
                    charge=charge,
                    mult=spin,
                )
                warn_key = (backend_key, eff_model)
                if warn_key not in self._warned_charge_spin_keys:
                    self._warned_charge_spin_keys.add(warn_key)
                    logger.warning("%s", msg)
            elif spin > 1 and not backend_model_supports_open_shell_spin(
                self.backend, model_name=self.model_name, model_path=self.model_path
            ):
                eff_model = self.get_effective_model_name()
                warn_key = (backend_key, f"{eff_model}:spin")
                if warn_key not in self._warned_charge_spin_keys:
                    self._warned_charge_spin_keys.add(warn_key)
                    logger.warning(
                        "%s model '%s' is closed-shell and does not model open-shell spin "
                        "(got mult=%d); evaluating closed-shell potential.",
                        self.backend,
                        eff_model,
                        int(spin),
                    )
        return charge, spin, c_pres, s_pres

    def get_effective_model_name(self) -> str:
        if (cleaned := clean_optional_str(self.model_name)) is not None:
            return cleaned
        backend_lower = normalize_backend_name(self.backend)
        if backend_lower in DEFAULT_MODELS:
            if (
                backend_lower in MODEL_PATH_BACKENDS
                and (cleaned_path := clean_optional_str(self.model_path)) is not None
            ):
                return cleaned_path
            return DEFAULT_MODELS[backend_lower]
        if calculator_registry.is_registered(self.backend):
            return self.backend
        raise unavailable_backend_error(self.backend)

    def create_and_attach_calculator(
        self,
        atoms: Atoms,
        *,
        needs_hessian: bool = False,
        molecular_symmetry: Any = None,
        use_manager_symmetry: bool = True,
    ) -> Any:
        # BasePotential emits the warning on evaluation; warn_unsupported=True is used for
        # preflight / --dry-run checks where no calculator is instantiated.
        charge, spin, charge_present, spin_present = self.validate_electronic_state(
            atoms, warn_unsupported=False
        )
        effective_model_name = self.get_effective_model_name()
        calc = create_calculator(
            backend=self.backend,
            model_name=self.model_name,
            model_path=self.model_path,
            device=self.device,
            default_charge=self.default_charge,
            default_spin=self.default_spin,
            verbose=self.verbose,
            needs_hessian=needs_hessian,
            task_name=self.task_name,
            dftd3_functional=self.dftd3_functional,
        )

        if not charge_present or not spin_present:
            expected_default_spin = 0 if self._is_non_omol_uma() else DEFAULT_MULTIPLICITY
            non_standard = (not charge_present and charge != DEFAULT_CHARGE) or (
                not spin_present and spin != expected_default_spin
            )
            if non_standard not in self._logged_default_levels:
                missing = [
                    part
                    for cond, part in (
                        (not charge_present, f"charge={charge}"),
                        (not spin_present, f"spin={spin}"),
                    )
                    if cond
                ]
                (logger.warning if non_standard else logger.debug)(
                    "Charge and/or spin not specified in atoms. Using defaults: %s",
                    ", ".join(missing),
                )
                self._logged_default_levels.add(non_standard)

        sync_atoms_charge_spin(
            atoms, charge, spin, charge_present=charge_present, spin_present=spin_present
        )

        if self.verbose > 0 and not self._model_info_printed and not is_in_quiet_context():
            cleaned_path = clean_optional_str(self.model_path)
            print_model_info(
                self.backend,
                effective_model_name,
                None if cleaned_path == effective_model_name else cleaned_path,
                self.device,
                verbose=self.verbose,
            )
            self._model_info_printed = True

        with contextlib.suppress(TypeError):
            self._created_calculators.add(calc)

        sym = self.molecular_symmetry if use_manager_symmetry else molecular_symmetry
        if sym is not None and sym.should_project:
            from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper

            calc = SymmetryCalculatorWrapper(calc, sym)
        atoms.calc = calc
        return calc

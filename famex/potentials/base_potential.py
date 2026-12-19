"""Base potential classes for FAMEX.

This base class centralizes attributes expected by concrete potential
implementations (model_name, device, atoms, results, implemented_properties)
and provides a compatible ``calculate`` signature so subclasses can call
``super().calculate(atoms, properties, system_changes)`` to perform common
setup work.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase.calculators.calculator import Calculator, all_changes, compare_atoms

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ase import Atoms

    from famex.analysis.hessian import CalculatorProtocol


from famex.analysis.hessian import HessianCalculator
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
    resolve_charge_and_spin,
    sync_atoms_charge_spin,
)
from famex.optimizers.constants import STATE_CHANGE_TOL
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.device import resolve_backend_device
from famex.utils.hessian_ops import coerce_square_hessian_shape, symmetrize_hessian
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class BasePotential(Calculator):
    """Abstract base class for ML and QM potential calculators."""

    implemented_properties: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the base potential calculator."""
        existing_charge = getattr(self, "charge", None)
        existing_mult = getattr(self, "mult", None)
        existing_default_charge = getattr(self, "default_charge", None)
        existing_default_spin = getattr(self, "default_spin", None)

        Calculator.__init__(self)

        self.backend: str = kwargs.get("backend", "generic")
        self.model_name: str | None = kwargs.get("model_name")
        self.device: str = resolve_backend_device(self.backend, kwargs.get("device"))

        if existing_charge is not None:
            self.charge: int | None = existing_charge
        else:
            self.charge = kwargs.get("charge")

        spin_candidates: list[tuple[str, Any]] = []
        if existing_mult is not None:
            spin_candidates.append(("mult", existing_mult))
        for key in ("mult", "spin", "multiplicity"):
            val = kwargs.get(key)
            if val is not None:
                spin_candidates.append((key, val))
        if len(spin_candidates) > 1:
            first_key, first_val = spin_candidates[0]
            for other_key, other_val in spin_candidates[1:]:
                if other_val != first_val:
                    raise ValueError(
                        f"Conflicting spin values: {first_key}={first_val}, {other_key}={other_val}"
                    )
        self.mult: int | None = spin_candidates[0][1] if spin_candidates else None

        if existing_default_charge is not None:
            self.default_charge: int = int(existing_default_charge)
        else:
            self.default_charge = int(kwargs.get("default_charge", DEFAULT_CHARGE))
        if existing_default_spin is not None:
            self.default_spin: int = int(existing_default_spin)
        else:
            self.default_spin = int(kwargs.get("default_spin", DEFAULT_MULTIPLICITY))

        # ASE-style state
        self.atoms: Atoms | None = None
        self.results: dict[str, Any] = {}
        self._results_atoms_copy: Atoms | None = None
        self._results_charge_mult: tuple[int, int] | None = None

        if "implemented_properties" in kwargs:
            self.implemented_properties = list(kwargs["implemented_properties"])

        self._supports_batch_evaluation: bool = kwargs.get("supports_batch_evaluation", False)

    def _reset_backend_calculators(self) -> None:
        """Reset wrapped backend calculator(s) without unloading models."""
        backend = self._backend_obj()
        reset_fn = getattr(backend, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def reset(self) -> None:
        """Clear cached results and reset any wrapped backend calculator."""
        self.atoms = None
        self.results = {}
        self._results_atoms_copy = None
        self._results_charge_mult = None
        self._reset_backend_calculators()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Perform minimal setup for calculation."""
        _ = (properties, system_changes)
        if atoms is not None:
            self.atoms = atoms
        if self.atoms is not None:
            new_cm = self._resolve_charge_mult(self.atoms)
            self._reset_backend_if_electronic_state_changed(self.atoms, new_cm)
            if self._results_are_stale(self.atoms):
                self.results = {}
                self._results_atoms_copy = self.atoms.copy()
                self._results_charge_mult = new_cm
        elif self._results_are_stale(None):
            self.results = {}
            self._results_atoms_copy = None
            self._results_charge_mult = None

    def _record_results(self, atoms: Atoms, **values: Any) -> None:
        """Store calculated property values for ``atoms``, clearing stale entries."""
        new_cm = self._resolve_charge_mult(atoms)
        if self._results_are_stale(atoms):
            self.results = {}
            self._results_atoms_copy = atoms.copy()
        elif self._results_atoms_copy is None:
            self._results_atoms_copy = atoms.copy()
        self.results.update(values)
        self._results_charge_mult = new_cm

    def _reset_backend_if_electronic_state_changed(
        self,
        atoms: Atoms,
        charge_mult: tuple[int, int],
    ) -> None:
        """Reset wrapped ASE backend calculator when charge/spin changes at fixed geometry."""
        _ = atoms
        cached_cm = getattr(self, "_results_charge_mult", None)
        if cached_cm is not None and cached_cm != charge_mult:
            self._reset_backend_calculators()
            self.results = {}
            self._results_atoms_copy = None
            self._results_charge_mult = None

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> tuple[int, int]:
        """Resolve and synchronize ``(charge, mult)`` onto ``atoms.info``."""
        _c, _s, c_pres, s_pres = extract_charge_spin_from_atoms(
            atoms,
            default_charge=int(getattr(self, "default_charge", DEFAULT_CHARGE)),
            default_spin=int(getattr(self, "default_spin", DEFAULT_MULTIPLICITY)),
            return_presence=True,
        )
        charge, mult = self._resolve_charge_mult(atoms)
        self._reset_backend_if_electronic_state_changed(atoms, (charge, mult))
        sync_atoms_charge_spin(
            atoms,
            charge,
            mult,
            charge_present=c_pres,
            spin_present=s_pres,
            force_charge=getattr(self, "charge", None) is not None,
            force_spin=getattr(self, "mult", None) is not None,
        )
        return charge, mult

    def _prepare_calculation(self, atoms: Atoms | None = None) -> Any | None:
        """Prepare for a calculation by setting atoms and ensuring backend is loaded."""
        if atoms is not None:
            self.atoms = atoms
        return self.ensure_loaded()

    def _backend_obj(self) -> Any | None:
        """Return the standardized backend calculator stored in ``self._calc``."""
        return getattr(self, "_calc", None)

    def ensure_loaded(self) -> Any | None:
        """Ensure the underlying backend calculator is loaded."""
        if self._backend_obj() is not None:
            return self._backend_obj()

        self._load_calculator()
        return self._backend_obj()

    def _load_calculator(self) -> None:
        """Load the backend calculator into ``self._calc``."""
        raise NotImplementedError(f"{type(self).__name__} must implement _load_calculator()")

    def _require_calc(self) -> Any:
        """Return the loaded backend calculator or raise ``RuntimeError``."""
        calc = self.ensure_loaded()
        if calc is None:
            label = self.backend or self.__class__.__name__
            raise RuntimeError(f"Failed to load {label} calculator")
        return calc

    @staticmethod
    def _set_atoms_charge_spin(atoms: Atoms, charge: int, spin: int) -> None:
        """Ensure ``atoms.info`` contains integer charge and spin values."""
        ensure_atoms_charge_spin(atoms, charge, spin, overwrite=False)

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        """Prepare ``target`` for single-point evaluation and return the backend input ``Atoms``."""
        self._prepare_atoms_charge_spin(target)
        return target

    def _backend_for_property(self, target: Atoms) -> Any | None:
        """Return the underlying backend calculator for single-point energy/force evaluation."""
        return self._prepare_calculation(target)

    def _invoke_backend_call(
        self,
        fn: Callable[[], Any],
        *,
        context: str = "calculation",
    ) -> Any:
        """Execute a backend calculator call, allowing subclasses to wrap contexts/fallbacks."""
        _ = context
        return fn()

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy by delegating to underlying backend or fresh cache."""
        if atoms is not None:
            self.atoms = atoms
        if self.atoms is not None:
            eval_atoms = self._prepare_evaluation_atoms(self.atoms)
            backend = self._backend_for_property(self.atoms)
        else:
            eval_atoms = None
            backend = self._prepare_calculation(None)

        if backend is not None and hasattr(backend, "get_potential_energy"):
            energy = float(
                self._invoke_backend_call(
                    lambda: backend.get_potential_energy(eval_atoms, force_consistent),
                    context="energy calculation",
                )
            )
            if self.atoms is not None:
                self._record_results(self.atoms, energy=energy)
            return energy

        if not self._results_are_stale(self.atoms) and "energy" in self.results:
            return float(self.results["energy"])

        self.calculate(self.atoms, properties=["energy"], system_changes=all_changes)
        energy = float(self.results["energy"])
        if self.atoms is not None:
            self._record_results(self.atoms, energy=energy)
        return energy

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces by delegating to underlying backend or fresh cache."""
        if atoms is not None:
            self.atoms = atoms
        if self.atoms is not None:
            eval_atoms = self._prepare_evaluation_atoms(self.atoms)
            backend = self._backend_for_property(self.atoms)
        else:
            eval_atoms = None
            backend = self._prepare_calculation(None)

        if backend is not None and hasattr(backend, "get_forces"):
            forces = self._invoke_backend_call(
                lambda: backend.get_forces(eval_atoms),
                context="force calculation",
            )
        else:
            if not self._results_are_stale(self.atoms) and "forces" in self.results:
                cached = self.results.get("forces")
                if cached is not None:
                    return np.asarray(cached, dtype=np.float64)
            self.calculate(self.atoms, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")

        if forces is None:
            label = getattr(self, "backend", None) or self.__class__.__name__
            raise RuntimeError(f"{label} calculator did not return forces")
        forces_arr = np.asarray(forces, dtype=np.float64)
        if self.atoms is not None:
            self._record_results(self.atoms, forces=forces_arr)
        return forces_arr

    def _resolve_charge_mult(self, atoms: Atoms | None = None) -> tuple[int, int]:
        return resolve_charge_and_spin(
            atoms,
            explicit_charge=getattr(self, "charge", None),
            explicit_spin=getattr(self, "mult", None),
            default_charge=int(getattr(self, "default_charge", DEFAULT_CHARGE)),
            default_spin=int(getattr(self, "default_spin", DEFAULT_MULTIPLICITY)),
            allow_zero_spin=False,
            coerce_zero_spin_to_one=True,
        )

    def _results_are_stale(self, atoms: Atoms | None = None) -> bool:
        """Return True if cached ``self.results`` do not match ``atoms`` or its charge/spin."""
        target = atoms if atoms is not None else self.atoms
        reference = getattr(self, "_results_atoms_copy", None)
        if target is None or reference is None:
            return True
        if bool(compare_atoms(reference, target)):
            return True
        cached_cm = getattr(self, "_results_charge_mult", None)
        if cached_cm is not None:
            try:
                if cached_cm != self._resolve_charge_mult(target):
                    return True
            except ValueError:
                return True
        return False

    def check_state(self, atoms: Atoms, tol: float = STATE_CHANGE_TOL) -> list[str]:
        """Return list of ASE system changes relative to cached results."""
        reference = getattr(self, "_results_atoms_copy", None)
        if reference is None:
            return list(all_changes)
        changes = list(compare_atoms(reference, atoms, tol=tol))
        cached_cm = getattr(self, "_results_charge_mult", None)
        if cached_cm is not None:
            try:
                if cached_cm != self._resolve_charge_mult(atoms) and "info" not in changes:
                    changes.append("info")
            except ValueError:
                if "info" not in changes:
                    changes.append("info")
        return changes

    def calculation_required(self, atoms: Atoms | None, quantities: Sequence[str]) -> bool:
        """Return True if any requested property is missing or cached state is stale."""
        target = atoms if atoms is not None else self.atoms
        if target is None:
            return True
        if self._results_are_stale(target):
            return True
        if all(prop in self.results for prop in quantities):
            return False
        if "hessian" in quantities and "hessian" not in self.results:
            return True
        non_hessian = [prop for prop in quantities if prop != "hessian"]
        backend = self._backend_obj()
        if (
            non_hessian
            and backend is not None
            and callable(getattr(backend, "calculation_required", None))
        ):
            return bool(backend.calculation_required(target, non_hessian))
        return any(prop not in self.results for prop in quantities)

    def get_property(
        self, prop: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        """Get energy, forces, stress, hessian, charges, or dipole via the ASE protocol."""
        if not allow_calculation:
            if self._results_are_stale(atoms):
                return None
            return self.results.get(prop)

        if atoms is not None:
            self.atoms = atoms

        if prop == "energy":
            return self.get_potential_energy(atoms)
        if prop == "forces":
            return self.get_forces(atoms)
        if prop == "stress":
            return self.get_stress(atoms)
        optional_getters = {
            "hessian": "get_hessian",
            "charges": "get_charges",
            "dipole": "get_dipole_moment",
        }
        getter_name = optional_getters.get(prop)
        if getter_name is not None:
            getter = getattr(self, getter_name, None)
            if callable(getter):
                return getter(atoms)

        msg = f"Property '{prop}' not supported by {self.__class__.__name__}"
        raise KeyError(msg)

    def get_stress(self, atoms: Atoms | None = None) -> Any:
        """Get stress tensor by delegating to the underlying backend."""
        if atoms is not None:
            self.atoms = atoms
        if self.atoms is not None:
            if not self._results_are_stale(self.atoms) and "stress" in self.results:
                return np.asarray(self.results["stress"], dtype=np.float64).copy()
            eval_atoms = self._prepare_evaluation_atoms(self.atoms)
            backend = self._backend_for_property(self.atoms)
        else:
            eval_atoms = None
            backend = self._prepare_calculation(None)

        if backend is not None and hasattr(backend, "get_stress"):
            stress_backend = backend
            if self.atoms is not None:
                charge_mult = self._resolve_charge_mult(self.atoms)
                self._reset_backend_if_electronic_state_changed(self.atoms, charge_mult)
            stress = self._invoke_backend_call(
                lambda: stress_backend.get_stress(eval_atoms),
                context="stress calculation",
            )
            stress_arr = np.asarray(stress, dtype=np.float64)
            if self.atoms is not None:
                self._record_results(self.atoms, stress=stress_arr)
            return stress_arr
        label = self.backend or self.__class__.__name__
        msg = f"Stress calculation not supported by {label}"
        raise NotImplementedError(msg)

    @property
    def supports_batch_evaluation(self) -> bool:
        """Whether this calculator supports batch evaluation."""
        return self._supports_batch_evaluation

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Calculate properties for a batch of structures."""
        if not self.supports_batch_evaluation:
            msg = (
                f"Batch evaluation not supported by {self.__class__.__name__}. "
                "Use individual calculations instead."
            )
            raise NotImplementedError(msg)

        results = []
        for atoms in atoms_list:
            self.calculate(atoms, properties)
            results.append(self.results.copy())

        return results

    def _require_atoms(self) -> Atoms:
        if self.atoms is None:
            raise ValueError("No atoms provided for calculation")
        return self.atoms

    def _get_cached_hessian(self, target: Atoms) -> np.ndarray | None:
        """Return a defensive copy of cached Hessian when ``target`` matches cached state."""
        if not self._results_are_stale(target) and "hessian" in self.results:
            cached = self.results.get("hessian")
            if cached is not None:
                return np.asarray(cached, dtype=np.float64).copy()
        return None

    def _finalize_hessian(
        self,
        hessian_np: np.ndarray,
        *,
        symmetrize: bool = True,
    ) -> np.ndarray:
        target = self._require_atoms()
        hessian_np = coerce_square_hessian_shape(
            np.asarray(hessian_np, dtype=np.float64),
            len(target),
        )
        if symmetrize:
            hessian_np = symmetrize_hessian(hessian_np)
        self._record_results(target, hessian=hessian_np)
        return hessian_np

    def _hessian_via_finite_differences(
        self,
        *,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        verbose: int = 0,
    ) -> np.ndarray:
        """Fallback Hessian from central finite differences (batched when supported)."""
        target = self._require_atoms()
        if self.supports_batch_evaluation:
            try:
                from famex.analysis.frequency import FrequencyAnalysis

                batch_hessian = FrequencyAnalysis(
                    atoms=target,
                    calculator=self,
                    delta=delta,
                    verbose=verbose,
                ).calculate_hessian(method="batch")
                if batch_hessian is not None:
                    return np.asarray(batch_hessian, dtype=np.float64)
            except CALCULATION_ERRORS as exc:
                logger.debug("Batch FD Hessian fallback failed (%s); using serial FD.", exc)
        return np.asarray(
            HessianCalculator(
                target,
                cast("CalculatorProtocol", self),
                delta=delta,
                verbose=verbose,
            ).calculate_numerical_hessian(),
            dtype=np.float64,
        )

    def _compute_hessian_with_fd_fallback(
        self,
        target: Atoms,
        compute_fn: Callable[[], np.ndarray],
        *,
        backend_label: str,
        extra_exceptions: tuple[type[BaseException], ...] = (),
        finalize: bool = True,
    ) -> np.ndarray:
        """Run ``compute_fn()`` for an analytical Hessian, falling back to FD on calculation errors."""
        caught_errors: tuple[type[BaseException], ...] = (*extra_exceptions, *CALCULATION_ERRORS)
        try:
            hessian = compute_fn()
        except caught_errors as exc:
            subclass_mod = sys.modules.get(type(self).__module__)
            active_logger = getattr(subclass_mod, "logger", logger)
            active_logger.warning(
                "%s analytical Hessian failed (%s); falling back to finite differences.",
                backend_label,
                exc,
            )
            hessian = self._hessian_via_finite_differences()
            self.atoms = target
        return self._finalize_hessian(hessian) if finalize else hessian


__all__ = ["BasePotential"]

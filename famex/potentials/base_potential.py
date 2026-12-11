"""Base potential classes for FAMEX.

This base class centralizes attributes expected by concrete potential
implementations (model_name, device, atoms, results, implemented_properties)
and provides a compatible ``calculate`` signature so subclasses can call
``super().calculate(atoms, properties, system_changes)`` to perform common
setup work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase.calculators.calculator import all_changes, compare_atoms

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

    from famex.analysis.hessian import CalculatorProtocol


from famex.analysis.hessian import DEFAULT_FD_HESSIAN_DELTA, HessianCalculator
from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.utils.device import resolve_backend_device
from famex.utils.hessian_ops import coerce_square_hessian_shape, optional_int, symmetrize_hessian
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class BasePotential:
    """Abstract base class for ML and QM potential calculators."""

    implemented_properties: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the base potential calculator."""
        self.backend: str = kwargs.get("backend", "generic")
        self.model_name: str | None = kwargs.get("model_name")
        self.device: str = resolve_backend_device(self.backend, kwargs.get("device"))

        if not hasattr(self, "charge"):
            self.charge: int | None = kwargs.get("charge")
        if not hasattr(self, "mult"):
            self.mult: int | None = kwargs.get("mult")
        if not hasattr(self, "default_charge"):
            self.default_charge: int = int(kwargs.get("default_charge", 0))
        if not hasattr(self, "default_spin"):
            self.default_spin: int = int(kwargs.get("default_spin", 1))

        # ASE-style state
        self.atoms: Atoms | None = None
        self.results: dict[str, Any] = {}
        self._results_atoms_copy: Atoms | None = None
        self._results_charge_mult: tuple[int, int] | None = None

        if "implemented_properties" in kwargs:
            self.implemented_properties = list(kwargs["implemented_properties"])

        self._supports_batch_evaluation: bool = kwargs.get("supports_batch_evaluation", False)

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
        self.results = {}
        self._results_atoms_copy = self.atoms.copy() if self.atoms is not None else None
        self._results_charge_mult = (
            self._resolve_charge_mult(self.atoms) if self.atoms is not None else None
        )

    def _record_results(self, atoms: Atoms, **values: Any) -> None:
        """Store calculated property values for ``atoms``, clearing stale entries."""
        if self._results_are_stale(atoms):
            self.results = {}
        self.results.update(values)
        self._results_atoms_copy = atoms.copy()
        self._results_charge_mult = self._resolve_charge_mult(atoms)

    def _reset_backend_if_electronic_state_changed(
        self,
        atoms: Atoms,
        charge_mult: tuple[int, int],
    ) -> None:
        """Reset wrapped ASE backend calculator when charge/spin changes at fixed geometry."""
        _ = atoms
        cached_cm = getattr(self, "_results_charge_mult", None)
        if cached_cm is not None and cached_cm != charge_mult:
            backend = self._backend_obj()
            reset_fn = getattr(backend, "reset", None)
            if callable(reset_fn):
                reset_fn()
            self.results = {}
            self._results_atoms_copy = None
            self._results_charge_mult = None

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> tuple[int, int]:
        """Resolve and synchronize ``(charge, mult)`` onto ``atoms.info``."""
        charge, mult = self._resolve_charge_mult(atoms)
        self._reset_backend_if_electronic_state_changed(atoms, (charge, mult))
        overwrite_charge = getattr(self, "charge", None) is not None
        overwrite_spin = getattr(self, "mult", None) is not None
        ensure_atoms_charge_spin(
            atoms,
            charge,
            mult,
            overwrite_charge=overwrite_charge,
            overwrite_spin=overwrite_spin,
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

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy by delegating to underlying backend or fresh cache."""
        backend = self._prepare_calculation(atoms)
        if backend is None:
            if not self._results_are_stale(self.atoms) and "energy" in self.results:
                return float(self.results["energy"])
            self.calculate(self.atoms, properties=["energy"], system_changes=all_changes)
            energy = float(self.results["energy"])
            if self.atoms is not None:
                self._record_results(self.atoms, energy=energy)
            return energy

        if hasattr(backend, "get_potential_energy"):
            if self.atoms is not None:
                charge_mult = self._resolve_charge_mult(self.atoms)
                self._reset_backend_if_electronic_state_changed(self.atoms, charge_mult)
            energy = float(backend.get_potential_energy(self.atoms, force_consistent))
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

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray | None:
        """Get forces by delegating to underlying backend or fresh cache."""
        backend = self._prepare_calculation(atoms)
        if backend is None:
            if not self._results_are_stale(self.atoms) and "forces" in self.results:
                cached = self.results.get("forces")
                return np.asarray(cached) if cached is not None else None
            self.calculate(self.atoms, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")
        elif hasattr(backend, "get_forces"):
            if self.atoms is not None:
                charge_mult = self._resolve_charge_mult(self.atoms)
                self._reset_backend_if_electronic_state_changed(self.atoms, charge_mult)
            forces = backend.get_forces(self.atoms)
        else:
            if not self._results_are_stale(self.atoms) and "forces" in self.results:
                cached = self.results.get("forces")
                return np.asarray(cached) if cached is not None else None
            self.calculate(self.atoms, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")

        if forces is None:
            return None
        forces_arr = np.asarray(forces)
        if self.atoms is not None:
            self._record_results(self.atoms, forces=forces_arr)
        return forces_arr

    def _resolve_charge_mult(self, atoms: Atoms | None = None) -> tuple[int, int]:
        charge_attr = getattr(self, "charge", None)
        mult_attr = getattr(self, "mult", None)
        default_charge = int(getattr(self, "default_charge", 0))
        default_spin = int(getattr(self, "default_spin", 1))

        if atoms is not None:
            atoms_charge, atoms_spin = extract_charge_spin_from_atoms(
                atoms,
                default_charge=default_charge,
                default_spin=default_spin,
            )
        else:
            atoms_charge, atoms_spin = default_charge, default_spin

        explicit_charge = optional_int(charge_attr) if charge_attr is not None else None
        if charge_attr is not None and explicit_charge is None:
            raise ValueError(f"Invalid charge value: {charge_attr!r}")
        explicit_mult = optional_int(mult_attr) if mult_attr is not None else None
        if mult_attr is not None and explicit_mult is None:
            raise ValueError(f"Invalid spin multiplicity value: {mult_attr!r}")

        resolved_charge = explicit_charge if explicit_charge is not None else atoms_charge
        resolved_mult = explicit_mult if explicit_mult is not None else atoms_spin

        if resolved_mult == 0:
            resolved_mult = 1
        if resolved_mult < 1:
            msg = f"Spin multiplicity must be >= 1, got {resolved_mult}"
            raise ValueError(msg)
        return resolved_charge, resolved_mult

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

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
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
        backend = self._backend_obj()
        if backend is not None and callable(getattr(backend, "calculation_required", None)):
            target = atoms if atoms is not None else self.atoms
            if target is None:
                return True
            cached_cm = getattr(self, "_results_charge_mult", None)
            if cached_cm is not None:
                try:
                    if cached_cm != self._resolve_charge_mult(target):
                        return True
                except ValueError:
                    return True
            return bool(backend.calculation_required(target, list(quantities)))
        if self._results_are_stale(atoms):
            return True
        return any(prop not in self.results for prop in quantities)

    def get_property(
        self, prop: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        """Get energy, forces, or hessian via the ASE property protocol."""
        if not allow_calculation:
            if self._results_are_stale(atoms):
                return None
            if prop in self.results:
                return self.results[prop]
            return None

        if atoms is not None:
            self.atoms = atoms

        if prop == "energy":
            return self.get_potential_energy(atoms)
        if prop == "forces":
            return self.get_forces(atoms)
        if prop == "hessian":
            get_hessian = getattr(self, "get_hessian", None)
            if callable(get_hessian):
                return get_hessian(atoms)
            msg = f"Property 'hessian' not supported by {self.__class__.__name__}"
            raise KeyError(msg)

        msg = f"Property '{prop}' not supported by {self.__class__.__name__}"
        raise KeyError(msg)

    def get_stress(self, atoms: Atoms | None = None) -> Any:
        """Get stress tensor by delegating to the underlying backend."""
        backend = self._prepare_calculation(atoms)
        if backend is not None and hasattr(backend, "get_stress"):
            return backend.get_stress(self.atoms)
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
        """Fallback Hessian from central finite differences of forces."""
        return np.asarray(
            HessianCalculator(
                self._require_atoms(),
                cast("CalculatorProtocol", self),
                delta=delta,
                verbose=verbose,
            ).calculate_numerical_hessian(),
            dtype=np.float64,
        )


__all__ = ["BasePotential"]

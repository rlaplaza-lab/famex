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
from famex.core.charge_spin import ensure_atoms_charge_spin
from famex.utils.device import resolve_backend_device
from famex.utils.hessian_ops import coerce_square_hessian_shape, symmetrize_hessian
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class BasePotential:
    """Abstract base class for ML potential calculators.

    Concrete backends should implement a compatible interface or provide
    an ASE Calculator wrapper. The base class stores commonly-used
    attributes and provides a no-op ``calculate`` implementation that
    performs standard setup.

    Parameters
    ----------
    backend : str, default "generic"
        Backend identifier (e.g., 'uma', 'mace', 'aimnet2', 'mock')
    model_name : str, optional
        Name of the model to use
    device : str, optional
        Device for computations ('cpu', 'cuda')
    implemented_properties : list of str, default []
        List of properties this calculator can compute
    supports_batch_evaluation : bool, default False
        Whether this calculator supports batch evaluation
    **kwargs
        Additional arguments for specific backends

    """

    implemented_properties: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the base potential calculator.

        Parameters
        ----------
        **kwargs
            Keyword arguments for configuration

        """
        # Generic backend label (e.g., 'uma', 'mace', 'aimnet2', 'mock')
        self.backend: str = kwargs.get("backend", "generic")

        # Common configuration passed by derived classes
        self.model_name: str | None = kwargs.get("model_name")
        # MLIP backends: CUDA when available. TBLite (and other CPU-only backends)
        # stay on CPU and raise if CUDA is requested explicitly.
        # See famex.utils.device.resolve_backend_device.
        self.device: str = resolve_backend_device(self.backend, kwargs.get("device"))

        # ASE-style state
        self.atoms: Atoms | None = None
        self.results: dict[str, Any] = {}
        self._results_atoms_copy: Atoms | None = None

        # Subclasses define class-level implemented_properties; kwargs may override.
        if "implemented_properties" in kwargs:
            self.implemented_properties = list(kwargs["implemented_properties"])

        # Batch evaluation support
        self._supports_batch_evaluation: bool = kwargs.get("supports_batch_evaluation", False)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Perform minimal setup for calculation.

        Subclasses should call this via super().calculate(...) to ensure
        ``self.atoms`` is set and stale ``self.results`` are cleared.
        """
        if atoms is not None:
            self.atoms = atoms
        self.results = {}
        self._results_atoms_copy = self.atoms.copy() if self.atoms is not None else None

    def _record_results(self, atoms: Atoms, **values: Any) -> None:
        """Store calculated property values for ``atoms``, clearing stale entries."""
        if self._results_are_stale(atoms):
            self.results = {}
        self.results.update(values)
        self._results_atoms_copy = atoms.copy()

    def _prepare_calculation(self, atoms: Atoms | None = None) -> Any | None:
        """Prepare for a calculation by setting atoms and ensuring backend is loaded.

        Parameters
        ----------
        atoms : Atoms, optional
            An optional ASE Atoms object. If provided, it will be set
            as `self.atoms`.

        Returns
        -------
        Any or None
            The loaded backend calculator object, or None if loading failed.

        """
        if atoms is not None:
            self.atoms = atoms
        return self.ensure_loaded()

    def _backend_obj(self) -> Any | None:
        """Return the standardized backend calculator stored in ``self._calc``.

        If the attribute is not present or is None, return None.
        """
        return getattr(self, "_calc", None)

    def ensure_loaded(self) -> Any | None:
        """Ensure the underlying backend calculator is loaded.

        Calls subclass ``_load_calculator`` if no backend object is present.
        After calling the loader this will return the backend object or
        None if loading failed.
        """
        if self._backend_obj() is not None:
            return self._backend_obj()

        self._load_calculator()
        return self._backend_obj()

    def _load_calculator(self) -> None:
        """Load the backend calculator into ``self._calc``.

        Subclasses must implement this.
        """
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
        """Get potential energy by delegating to underlying backend.

        If the backend provides ``get_potential_energy`` it is delegated to.
        Otherwise, a ``calculate`` call is performed and the stored
        ``self.results['energy']`` is returned.
        """
        backend = self._prepare_calculation(atoms)
        if backend is None:
            # Fallback: run a calculation to populate results
            self.calculate(self.atoms, properties=["energy"], system_changes=all_changes)
            energy = float(self.results["energy"])
            if self.atoms is not None:
                self._record_results(self.atoms, energy=energy)
            return energy

        if hasattr(backend, "get_potential_energy"):
            # Delegate to backend implementation
            energy = float(backend.get_potential_energy(self.atoms, force_consistent))
            if self.atoms is not None:
                self._record_results(self.atoms, energy=energy)
            return energy

        # Backend does not implement the ASE helper -> run calculate
        self.calculate(self.atoms, properties=["energy"], system_changes=all_changes)
        energy = float(self.results["energy"])
        if self.atoms is not None:
            self._record_results(self.atoms, energy=energy)
        return energy

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray | None:
        """Get forces by delegating to underlying backend.

        If the backend provides ``get_forces`` it is delegated to. Otherwise a
        ``calculate`` call is performed and the stored ``self.results['forces']``
        is returned. Non-``None`` results are coerced with ``np.asarray``.
        """
        backend = self._prepare_calculation(atoms)
        if backend is None:
            self.calculate(self.atoms, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")
        elif hasattr(backend, "get_forces"):
            forces = backend.get_forces(self.atoms)
        else:
            self.calculate(self.atoms, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")

        if forces is None:
            return None
        forces_arr = np.asarray(forces)
        if self.atoms is not None:
            self._record_results(self.atoms, forces=forces_arr)
        return forces_arr

    def _resolve_charge_mult(self, atoms: Atoms | None = None) -> tuple[int, int]:
        info = atoms.info if atoms is not None else {}
        charge = getattr(self, "charge", None)
        mult = getattr(self, "mult", None)
        default_charge = int(getattr(self, "default_charge", 0))
        default_spin = int(getattr(self, "default_spin", 1))
        info_charge = info.get("charge")
        info_spin = info.get("spin")
        if info_spin is None:
            info_spin = info.get("mult")
        resolved_charge = (
            int(charge)
            if charge is not None
            else int(default_charge if info_charge is None else info_charge)
        )
        resolved_mult = (
            int(mult) if mult is not None else int(default_spin if info_spin is None else info_spin)
        )
        if resolved_mult == 0:
            resolved_mult = 1
        if resolved_mult < 1:
            msg = f"Spin multiplicity must be >= 1, got {resolved_mult}"
            raise ValueError(msg)
        return resolved_charge, resolved_mult

    def _results_are_stale(self, atoms: Atoms | None = None) -> bool:
        """Return True if cached ``self.results`` do not match ``atoms``."""
        reference = getattr(self, "_results_atoms_copy", None)
        if atoms is not None:
            baseline = reference if reference is not None else self.atoms
            if baseline is None:
                return True
            return bool(compare_atoms(baseline, atoms))
        if reference is not None and self.atoms is not None:
            return bool(compare_atoms(reference, self.atoms))
        return False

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
        atoms_list: list[Atoms],
        properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Calculate properties for a batch of structures.

        Parameters
        ----------
        atoms_list : List[Atoms]
            List of ASE Atoms objects to calculate properties for
        properties : List[str], optional
            Forwarded to ``calculate``; ``None`` uses each backend's default.

        Returns
        -------
        List[dict]
            List of result dictionaries, one for each structure

        """
        if not self.supports_batch_evaluation:
            msg = (
                f"Batch evaluation not supported by {self.__class__.__name__}. "
                "Use individual calculations instead."
            )
            raise NotImplementedError(
                msg,
            )

        # Default implementation: calculate individually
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

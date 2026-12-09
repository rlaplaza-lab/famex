"""TBLite Semi-empirical Quantum Chemistry integration for ASE.

This module implements a TBLite calculator integration using the TBLite library
for semi-empirical quantum chemistry calculations with xTB methods.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_TBLITE, DEFAULT_TBLITE_MODEL
from famex.backends.dependencies import deps
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_TBLITE_OUTPUT_LOCK = threading.Lock()


@contextlib.contextmanager
def suppress_tblite_output() -> Any:
    """Context manager to suppress TBLite stdout/stderr.

    Redirects stdout and stderr at the file descriptor level using os.dup2()
    to catch output from TBLite's Fortran/C backend that bypasses Python's
    stdout/stderr redirection. A lock serializes FD redirection under concurrency.
    """
    with _TBLITE_OUTPUT_LOCK:
        try:
            stdout_fd = sys.stdout.fileno()
            stderr_fd = sys.stderr.fileno()
        except (AttributeError, OSError, io.UnsupportedOperation):
            # Captured/virtual streams (pytest, Jupyter) have no OS file descriptor.
            yield
            return

        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_stdout_fd = None
        saved_stderr_fd = None
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            saved_stdout_fd = os.dup(stdout_fd)
            saved_stderr_fd = os.dup(stderr_fd)
            os.dup2(devnull_fd, stdout_fd)
            os.dup2(devnull_fd, stderr_fd)
            yield
        finally:
            if saved_stdout_fd is not None:
                os.dup2(saved_stdout_fd, stdout_fd)
                os.close(saved_stdout_fd)
            if saved_stderr_fd is not None:
                os.dup2(saved_stderr_fd, stderr_fd)
                os.close(saved_stderr_fd)
            os.close(devnull_fd)


class TBLitePotential(BasePotential):
    """TBLite semi-empirical quantum chemistry calculator.

    This calculator provides access to TBLite's xTB methods (GFN1-xTB, GFN2-xTB)
    for fast semi-empirical quantum chemistry calculations. TBLite is particularly
    useful for large systems and rapid screening calculations.
    """

    implemented_properties = [
        "energy",
        "forces",
        "charges",
        "dipole",
        "stress",
    ]

    def __init__(
        self,
        method: str | None = None,
        model_name: str | None = None,
        charge: int | None = None,
        mult: int | None = None,
        multiplicity: int | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
        accuracy: float = 1.0,
        electronic_temperature: float = 300.0,
        max_iterations: int = 250,
        initial_guess: str = "sad",
        mixer_damping: float = 0.4,
        electric_field: list[float] | None = None,
        spin_polarization: float | None = None,
        solvation: tuple[str, ...] | None = None,
        cache_api: bool = True,
        verbosity: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize TBLite potential calculator.

        Level of theory is ``method`` / ``model_name`` (default ``GFN2-xTB``),
        matching how PySCF uses ``model_name="xc/basis"``.
        ``mult`` is the factory name; ``multiplicity`` is a TBLite-style alias.
        """
        if mult is not None and multiplicity is not None and mult != multiplicity:
            msg = f"Conflicting spin values: mult={mult}, multiplicity={multiplicity}"
            raise ValueError(msg)

        resolved = method or model_name or DEFAULT_TBLITE_MODEL
        self.method = resolved
        self.charge = charge
        self.mult = mult if mult is not None else multiplicity
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)
        self.accuracy = accuracy
        self.electronic_temperature = electronic_temperature
        self.max_iterations = max_iterations
        self.initial_guess = initial_guess
        self.mixer_damping = mixer_damping
        self.electric_field = electric_field
        self.spin_polarization = spin_polarization
        self.solvation = solvation
        self.cache_api = cache_api
        self.verbosity = verbosity
        self._calc: Any | None = None

        super().__init__(backend=BACKEND_TBLITE, model_name=resolved, **kwargs)

    def _load_calculator(self) -> None:
        """Load the TBLite calculator implementation."""
        # Skip if already loaded
        if self._calc is not None:
            return

        with load_backend_calculator("tblite", self.method, None, None, show_model_info=False):
            deps.require(BACKEND_TBLITE, purpose="TBLite backend")

            from tblite.ase import TBLite

            charge, mult = self._resolve_charge_mult(self.atoms)
            calc_kwargs: dict[str, Any] = {
                "method": self.method,
                "charge": charge,
                "multiplicity": mult,
                "accuracy": self.accuracy,
                "electronic_temperature": self.electronic_temperature,
                "max_iterations": self.max_iterations,
                "initial_guess": self.initial_guess,
                "mixer_damping": self.mixer_damping,
                "cache_api": self.cache_api,
                "verbosity": self.verbosity,
            }

            if self.electric_field is not None:
                calc_kwargs["electric_field"] = self.electric_field
            if self.spin_polarization is not None:
                calc_kwargs["spin_polarization"] = self.spin_polarization
            if self.solvation is not None:
                calc_kwargs["solvation"] = self.solvation

            self._calc = TBLite(**calc_kwargs)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate properties using the TBLite calculator."""
        props = list(properties) if properties is not None else list(self.implemented_properties)
        changes = all_changes if system_changes is None else system_changes
        # Common setup
        super().calculate(atoms, props, changes)

        target = self._require_atoms()
        calc = self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        calc.set(charge=charge, multiplicity=mult)

        try:
            with suppress_tblite_output():
                calc.calculate(target, props, changes)
        except (AttributeError, RuntimeError) as e:
            logger.debug("TBLite calculation failed", exc_info=True)
            msg = f"TBLite calculation failed: {e}"
            raise RuntimeError(msg) from e

        recorded: dict[str, Any] = {}
        for prop in props:
            if (
                prop in self.implemented_properties
                and hasattr(calc, "results")
                and prop in calc.results
            ):
                recorded[prop] = calc.results[prop]
        self._record_results(target, **recorded)

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy on atoms."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        calc = self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        calc.set(charge=charge, multiplicity=mult)
        if hasattr(calc, "get_potential_energy"):
            with suppress_tblite_output():
                energy = float(calc.get_potential_energy(target, force_consistent))
            self._record_results(target, energy=energy)
            return energy
        self.calculate(target, properties=["energy"], system_changes=all_changes)
        return float(self.results["energy"])

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces on atoms."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        calc = self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        calc.set(charge=charge, multiplicity=mult)
        forces: Any = None
        if hasattr(calc, "get_forces"):
            with suppress_tblite_output():
                forces = calc.get_forces(target)
        if forces is None:
            # Calculate forces if not already calculated
            self.calculate(target, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")
            if forces is None:
                msg = "Failed to calculate forces"
                raise RuntimeError(msg)
        # Ensure we return a numpy array
        forces_arr = forces if isinstance(forces, np.ndarray) else np.asarray(forces)
        self._record_results(target, forces=forces_arr)
        return forces_arr

    def _get_backend_property(self, name: str, atoms: Atoms | None = None) -> np.ndarray:
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        calc = self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        calc.set(charge=charge, multiplicity=mult)
        result_keys = {
            "get_charges": "charges",
            "get_dipole_moment": "dipole",
            "get_stress": "stress",
        }
        getter = getattr(calc, name, None)
        if getter is not None:
            with suppress_tblite_output():
                value = getter(target)
            result_key = result_keys.get(name)
            if result_key is not None:
                self._record_results(target, **{result_key: value})
            return value  # type: ignore[no-any-return]
        labels = {
            "get_charges": "Charge",
            "get_dipole_moment": "Dipole moment",
            "get_stress": "Stress",
        }
        label = labels.get(name, name.removeprefix("get_").replace("_", " ").capitalize())
        msg = f"{label} calculation not supported by this TBLite method"
        raise NotImplementedError(msg)

    def get_charges(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get Mulliken charges (if supported)."""
        return self._get_backend_property("get_charges", atoms)

    def get_dipole_moment(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get dipole moment (if supported)."""
        return self._get_backend_property("get_dipole_moment", atoms)

    def get_stress(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get stress tensor (if supported)."""
        return self._get_backend_property("get_stress", atoms)

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        """Get a property from the calculator.

        Parameters
        ----------
        name : str
            Property name ('energy', 'forces', 'charges', etc.)
        atoms : Atoms, optional
            Atoms object
        allow_calculation : bool, default True
            Whether to allow calculation if property not cached

        Returns
        -------
        Any
            The requested property
        """
        if not allow_calculation:
            if self._results_are_stale(atoms):
                return None
            return self.results.get(name)

        if atoms is not None:
            self.atoms = atoms
        if name not in self.implemented_properties:
            msg = f"Property '{name}' not available from TBLite calculator"
            raise KeyError(msg)
        target = self._require_atoms()

        if name == "energy":
            return self.get_potential_energy(target)
        if name == "forces":
            return self.get_forces(target)
        if name == "charges":
            return self.get_charges(target)
        if name == "dipole":
            return self.get_dipole_moment(target)
        if name == "stress":
            return self.get_stress(target)

        calc = self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        calc.set(charge=charge, multiplicity=mult)
        get_property = getattr(calc, "get_property", None)
        if get_property is not None:
            with suppress_tblite_output():
                value = get_property(name, target, allow_calculation)
            self._record_results(target, **{name: value})
            return value

        msg = f"Property '{name}' not available from TBLite calculator"
        raise KeyError(msg)

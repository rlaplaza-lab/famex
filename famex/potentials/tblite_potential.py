"""TBLite Semi-empirical Quantum Chemistry integration for ASE.

This module implements a TBLite calculator integration using the TBLite library
for semi-empirical quantum chemistry calculations with xTB methods.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

from famex.backends.constants import BACKEND_TBLITE, DEFAULT_TBLITE_MODEL, format_install_command
from famex.backends.dependencies import deps
from famex.potentials._load_utils import raise_backend_load_error
from famex.potentials.base_potential import BasePotential
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading

logger = get_famex_logger(__name__)


@contextlib.contextmanager
def suppress_tblite_output() -> Any:
    """Context manager to suppress TBLite verbose output when FAMEX verbosity < 3.

    This redirects stdout and stderr at the file descriptor level using os.dup2()
    to catch output from TBLite's Fortran/C backend that bypasses Python's
    stdout/stderr redirection. This silences verbose SCF cycle tables, timings,
    and dictionary dumps.

    TBLite output is suppressed at verbosity levels 0, 1, and 2, and only
    appears at verbosity 3 or higher (if supported in the future).
    """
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
        "energies",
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

        super().__init__(backend="tblite", model_name=resolved, **kwargs)

    def _resolve_charge_mult(self, atoms: Atoms | None = None) -> tuple[int, int]:
        """Resolve total charge and spin multiplicity for TBLite."""
        info = atoms.info if atoms is not None else {}
        charge = (
            int(self.charge)
            if self.charge is not None
            else int(info.get("charge", self.default_charge))
        )
        mult = int(self.mult) if self.mult is not None else int(info.get("spin", self.default_spin))
        if mult < 1:
            msg = f"Spin multiplicity must be >= 1, got {mult}"
            raise ValueError(msg)
        return charge, mult

    def _load_calculator(self) -> None:
        """Load the TBLite calculator implementation."""
        # Skip if already loaded
        if self._calc is not None:
            return

        try:
            with quiet_backend_loading("tblite", self.method, None, None, show_model_info=False):
                if not deps.has("tblite"):
                    msg = (
                        "TBLite is required for TBLite backend. "
                        f"Install with: {format_install_command(BACKEND_TBLITE)}"
                    )
                    raise ImportError(msg)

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
                    "verbosity": 0,
                }

                if self.electric_field is not None:
                    calc_kwargs["electric_field"] = self.electric_field
                if self.spin_polarization is not None:
                    calc_kwargs["spin_polarization"] = self.spin_polarization
                if self.solvation is not None:
                    calc_kwargs["solvation"] = self.solvation

                self._calc = TBLite(**calc_kwargs)
        except (ImportError, ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            raise_backend_load_error("tblite", self.model_name, exc)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = None,
    ) -> None:
        """Calculate properties using the TBLite calculator."""
        # Common setup
        super().calculate(atoms, properties, system_changes)

        # Ensure calculator is loaded
        if self._calc is None:
            self._load_calculator()
        # After _load_calculator() returns without exception, _calc is guaranteed to be set
        assert self._calc is not None

        charge, mult = self._resolve_charge_mult(self.atoms)
        self._calc.set(charge=charge, multiplicity=mult)

        try:
            with suppress_tblite_output():
                self._calc.calculate(self.atoms, properties, system_changes)
        except (AttributeError, RuntimeError) as e:
            logger.exception("TBLite calculation failed")
            msg = f"TBLite calculation failed: {e}"
            raise RuntimeError(msg) from e

        # Extract results from underlying calculator
        # Match UMA pattern: directly access results for requested properties
        if properties is None:
            properties = self.implemented_properties

        # Extract all requested properties explicitly to ensure they're populated
        for prop in properties:
            if prop in self.implemented_properties and hasattr(self._calc, "results"):
                self.results[prop] = self._calc.results[prop]

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces on atoms."""
        if atoms is not None:
            self.atoms = atoms
        # Ensure calculator is loaded
        forces = super().get_forces(atoms)
        if forces is None:
            # Calculate forces if not already calculated
            self.calculate(atoms, properties=["forces"], system_changes=None)
            forces = self.results.get("forces")
            if forces is None:
                msg = "Failed to calculate forces"
                raise RuntimeError(msg)
        # Ensure we return a numpy array
        if not isinstance(forces, np.ndarray):
            forces = np.asarray(forces)
        return forces

    def _ensure_loaded_calc(self, atoms: Atoms | None = None) -> Any:
        if atoms is not None:
            self.atoms = atoms
        if self._calc is None:
            self._load_calculator()
        assert self._calc is not None
        return self._calc

    def get_charges(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get Mulliken charges (if supported)."""
        calc = self._ensure_loaded_calc(atoms)
        get_charges = getattr(calc, "get_charges", None)
        if get_charges is not None:
            # TBLite calculator methods return Any (untyped), but we know it's np.ndarray
            return get_charges(atoms)  # type: ignore[no-any-return]
        msg = "Charge calculation not supported by this TBLite method"
        raise NotImplementedError(msg)

    def get_dipole_moment(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get dipole moment (if supported)."""
        calc = self._ensure_loaded_calc(atoms)
        get_dipole_moment = getattr(calc, "get_dipole_moment", None)
        if get_dipole_moment is not None:
            # TBLite calculator methods return Any (untyped), but we know it's np.ndarray
            return get_dipole_moment(atoms)  # type: ignore[no-any-return]
        msg = "Dipole moment calculation not supported by this TBLite method"
        raise NotImplementedError(msg)

    def get_stress(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get stress tensor (if supported)."""
        calc = self._ensure_loaded_calc(atoms)
        get_stress = getattr(calc, "get_stress", None)
        if get_stress is not None:
            # TBLite calculator methods return Any (untyped), but we know it's np.ndarray
            return get_stress(atoms)  # type: ignore[no-any-return]
        msg = "Stress calculation not supported by this TBLite method"
        raise NotImplementedError(msg)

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
        if atoms is not None:
            self.atoms = atoms

        # Handle special cases that need their own methods
        if name == "charges":
            return self.get_charges(atoms)
        elif name == "dipole":
            return self.get_dipole_moment(atoms)
        elif name == "stress":
            return self.get_stress(atoms)

        # For standard properties, check if calculator has it
        if self._calc is not None:
            get_property = getattr(self._calc, "get_property", None)
            if get_property is not None:
                return get_property(name, atoms, allow_calculation)

        # Fallback: check results
        if hasattr(self, "results") and name in self.results:
            return self.results[name]

        msg = f"Property '{name}' not available from TBLite calculator"
        raise KeyError(msg)

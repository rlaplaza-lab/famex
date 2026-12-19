"""TBLite Semi-empirical Quantum Chemistry integration for ASE.

This module implements a TBLite calculator integration using the TBLite library
for semi-empirical quantum chemistry calculations with xTB methods.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import os
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_TBLITE, DEFAULT_TBLITE_MODEL
from famex.backends.dependencies import deps
from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_TBLITE_OUTPUT_LOCK = threading.RLock()
_TBLITE_SUPPRESS_DEPTH = 0


def _resolve_stream_fd(stream: Any, fallback_stream: Any) -> int | None:
    """Return a valid OS file descriptor from ``stream`` or ``fallback_stream``."""
    for candidate in (stream, fallback_stream):
        if candidate is None:
            continue
        try:
            fd = candidate.fileno()
        except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
            continue
        if not isinstance(fd, int) or isinstance(fd, bool) or fd < 0:
            continue
        try:
            os.fstat(fd)
        except OSError:
            continue
        return fd
    return None


def _flush_quietly(*streams: Any) -> None:
    seen: set[int] = set()
    for stream in streams:
        if stream is None or id(stream) in seen:
            continue
        seen.add(id(stream))
        with contextlib.suppress(AttributeError, OSError, ValueError):
            stream.flush()


@contextlib.contextmanager
def suppress_tblite_output() -> Iterator[None]:
    """Context manager to suppress TBLite stdout/stderr at the OS FD level."""
    global _TBLITE_SUPPRESS_DEPTH
    with _TBLITE_OUTPUT_LOCK:
        if _TBLITE_SUPPRESS_DEPTH > 0:
            _TBLITE_SUPPRESS_DEPTH += 1
            try:
                yield
            finally:
                _TBLITE_SUPPRESS_DEPTH -= 1
            return

        stdout_fd = _resolve_stream_fd(sys.stdout, getattr(sys, "__stdout__", None))
        stderr_fd = _resolve_stream_fd(sys.stderr, getattr(sys, "__stderr__", None))
        if stdout_fd is None and stderr_fd is None:
            yield
            return

        if stderr_fd == stdout_fd:
            stderr_fd = None

        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_stdout_fd: int | None = None
        saved_stderr_fd: int | None = None
        _TBLITE_SUPPRESS_DEPTH = 1
        try:
            _flush_quietly(
                sys.stdout,
                sys.stderr,
                getattr(sys, "__stdout__", None),
                getattr(sys, "__stderr__", None),
            )
            if stdout_fd is not None:
                saved_stdout_fd = os.dup(stdout_fd)
                os.dup2(devnull_fd, stdout_fd)
            if stderr_fd is not None:
                saved_stderr_fd = os.dup(stderr_fd)
                os.dup2(devnull_fd, stderr_fd)
            yield
        finally:
            _flush_quietly(
                sys.stdout,
                sys.stderr,
                getattr(sys, "__stdout__", None),
                getattr(sys, "__stderr__", None),
            )
            if saved_stdout_fd is not None and stdout_fd is not None:
                with contextlib.suppress(OSError):
                    os.dup2(saved_stdout_fd, stdout_fd)
                with contextlib.suppress(OSError):
                    os.close(saved_stdout_fd)
            if saved_stderr_fd is not None and stderr_fd is not None:
                with contextlib.suppress(OSError):
                    os.dup2(saved_stderr_fd, stderr_fd)
                with contextlib.suppress(OSError):
                    os.close(saved_stderr_fd)
            with contextlib.suppress(OSError):
                os.close(devnull_fd)
            _TBLITE_SUPPRESS_DEPTH = 0


class TBLitePotential(BasePotential):
    """TBLite semi-empirical quantum chemistry calculator."""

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
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        accuracy: float = 1.0,
        electronic_temperature: float = 300.0,
        max_iterations: int = 250,
        initial_guess: str = "sad",
        guess: str | None = None,
        mixer_damping: float = 0.4,
        electric_field: list[float] | None = None,
        spin_polarization: float | None = None,
        solvation: tuple[str, ...] | None = None,
        cache_api: bool = True,
        verbosity: int | None = None,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> None:
        if mult is not None and multiplicity is not None and mult != multiplicity:
            msg = f"Conflicting spin values: mult={mult}, multiplicity={multiplicity}"
            raise ValueError(msg)

        resolved = method or model_name or DEFAULT_TBLITE_MODEL
        resolved_guess = guess if guess is not None else initial_guess
        resolved_verbosity = (
            int(verbosity)
            if verbosity is not None
            else (int(verbose) if verbose is not None else 0)
        )
        self.method = resolved
        self.charge = charge
        self.mult = mult if mult is not None else multiplicity
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)
        self.accuracy = accuracy
        self.electronic_temperature = electronic_temperature
        self.max_iterations = max_iterations
        self.initial_guess = resolved_guess
        self.mixer_damping = mixer_damping
        self.electric_field = electric_field
        self.spin_polarization = spin_polarization
        self.solvation = solvation
        self.cache_api = cache_api
        self.verbosity = resolved_verbosity
        self._calc: Any | None = None

        super().__init__(backend=BACKEND_TBLITE, model_name=resolved, **kwargs)

    @contextlib.contextmanager
    def _output_context(self) -> Iterator[None]:
        if self.verbosity > 0:
            yield
            return
        with suppress_tblite_output():
            yield

    def _load_calculator(self) -> None:
        """Load the TBLite calculator implementation."""
        if self._calc is not None:
            return

        with load_backend_calculator(
            BACKEND_TBLITE, self.method, None, None, show_model_info=False
        ):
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
                "mixer_damping": self.mixer_damping,
                "cache_api": self.cache_api,
                "verbosity": self.verbosity,
            }

            tblite_params: Mapping[str, Any]
            try:
                tblite_params = inspect.signature(TBLite).parameters
            except (TypeError, ValueError):
                tblite_params = {}
            if "guess" in tblite_params or "initial_guess" not in tblite_params:
                calc_kwargs["guess"] = self.initial_guess
            else:
                calc_kwargs["initial_guess"] = self.initial_guess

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
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)

        target = self._require_atoms()
        calc = self._require_calc()
        charge, mult = self._prepare_atoms_charge_spin(target)
        calc.set(charge=charge, multiplicity=mult)

        try:
            with self._output_context():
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

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        calc = self._require_calc()
        charge, mult = self._prepare_atoms_charge_spin(target)
        calc.set(charge=charge, multiplicity=mult)
        return target

    def _invoke_backend_call(
        self,
        fn: Callable[[], Any],
        *,
        context: str = "calculation",
    ) -> Any:
        _ = context
        with self._output_context():
            return fn()

    def _get_backend_property(self, name: str, atoms: Atoms | None = None) -> np.ndarray:
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        calc = self._require_calc()
        charge, mult = self._prepare_atoms_charge_spin(target)
        calc.set(charge=charge, multiplicity=mult)
        result_keys = {
            "get_charges": "charges",
            "get_dipole_moment": "dipole",
            "get_stress": "stress",
        }
        getter = getattr(calc, name, None)
        if getter is not None:
            with self._output_context():
                value = np.asarray(getter(target), dtype=np.float64)
            result_key = result_keys.get(name)
            if result_key is not None:
                self._record_results(target, **{result_key: value})
            return value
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

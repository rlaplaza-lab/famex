"""TBLite semi-empirical quantum chemistry integration for ASE."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.backends.constants import (
    BACKEND_TBLITE,
    DEFAULT_TBLITE_INITIAL_GUESS,
    DEFAULT_TBLITE_MODEL,
)
from famex.backends.dependencies import deps
from famex.backends.model_names import TBLITE_EXTRA_KWARGS, resolve_tblite_verbosity
from famex.potentials.base_potential import BasePotential
from famex.utils.logging import get_famex_logger
from famex.utils.validation import clean_optional_str

logger = get_famex_logger(__name__)

_TBLITE_OUTPUT_LOCK = threading.RLock()
_TBLITE_SUPPRESS_DEPTH = 0


def _resolve_stream_fd(stream: Any, fallback_stream: Any) -> int | None:
    for candidate in (stream, fallback_stream):
        if candidate is None:
            continue
        try:
            fd = candidate.fileno()
        except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
            continue
        if isinstance(fd, int) and not isinstance(fd, bool) and fd >= 0:
            try:
                os.fstat(fd)
                return fd
            except OSError:
                continue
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
    """Suppress TBLite stdout/stderr at the OS file-descriptor level."""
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
        saved_fds: list[tuple[int, int]] = []
        streams = (
            sys.stdout,
            sys.stderr,
            getattr(sys, "__stdout__", None),
            getattr(sys, "__stderr__", None),
        )
        try:
            _TBLITE_SUPPRESS_DEPTH = 1
            _flush_quietly(*streams)
            for target_fd in (stdout_fd, stderr_fd):
                if target_fd is not None:
                    saved_fds.append((target_fd, os.dup(target_fd)))
                    os.dup2(devnull_fd, target_fd)
            yield
        finally:
            _flush_quietly(*streams)
            for target_fd, saved_fd in saved_fds:
                with contextlib.suppress(OSError):
                    os.dup2(saved_fd, target_fd)
                with contextlib.suppress(OSError):
                    os.close(saved_fd)
            with contextlib.suppress(OSError):
                os.close(devnull_fd)
            _TBLITE_SUPPRESS_DEPTH = 0


class TBLitePotential(BasePotential):
    """TBLite semi-empirical quantum chemistry calculator."""

    implemented_properties = ["energy", "forces", "charges", "dipole"]
    _default_backend = BACKEND_TBLITE
    _default_model_name = DEFAULT_TBLITE_MODEL
    _use_delegated_calculate = True

    def __init__(
        self,
        method: str | None = None,
        model_name: str | None = None,
        initial_guess: str = DEFAULT_TBLITE_INITIAL_GUESS,
        guess: str | None = None,
        verbosity: int | None = None,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> None:
        resolved = (
            clean_optional_str(model_name) or clean_optional_str(method) or DEFAULT_TBLITE_MODEL
        )
        self.method = resolved
        self.initial_guess = guess if guess is not None else initial_guess
        self.verbosity = resolve_tblite_verbosity(verbosity, verbose)
        self._tblite_kwargs = {
            k: val
            for k in list(kwargs)
            if k in TBLITE_EXTRA_KWARGS and (val := kwargs.pop(k)) is not None
        }
        self._last_tblite_cm: tuple[int, int] | None = None
        super().__init__(model_name=resolved, **kwargs)

    def _reset_backend_calculators(self) -> None:
        self._last_tblite_cm = None
        super()._reset_backend_calculators()

    @contextlib.contextmanager
    def _output_context(self) -> Iterator[None]:
        if self.verbosity > 0:
            yield
            return
        with suppress_tblite_output():
            yield

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        charge, mult = self._resolve_charge_mult(self.atoms)
        with self._load_context(label=self.method), self._output_context():
            deps.require(BACKEND_TBLITE, purpose="TBLite backend")
            from tblite.ase import TBLite

            self._calc = TBLite(
                method=self.method,
                charge=charge,
                multiplicity=mult,
                guess=self.initial_guess,
                verbosity=self.verbosity,
                **self._tblite_kwargs,
            )
            self._last_tblite_cm = (charge, mult)

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        charge, mult = self._prepare_atoms_charge_spin(target)
        calc = self._require_calc()
        if self._last_tblite_cm != (charge, mult):
            calc.set(charge=charge, multiplicity=mult)
            self._last_tblite_cm = (charge, mult)
        return target

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        with self._output_context():
            return fn()

    def get_charges(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get Mulliken charges (if supported)."""
        return cast(
            np.ndarray,
            self._get_delegated_property(
                "charges",
                "get_charges",
                atoms,
                not_supported_msg="Charge calculation not supported by this TBLite method",
            ),
        )

    def get_dipole_moment(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get dipole moment (if supported)."""
        return cast(
            np.ndarray,
            self._get_delegated_property(
                "dipole",
                "get_dipole_moment",
                atoms,
                not_supported_msg="Dipole moment calculation not supported by this TBLite method",
            ),
        )

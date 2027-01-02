"""TBLite semi-empirical quantum chemistry integration for ASE."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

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


@contextlib.contextmanager
def _suppress_tblite_output() -> Iterator[None]:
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
        saved: list[tuple[int, int]] = []
        devnull = os.open(os.devnull, os.O_WRONLY)
        _TBLITE_SUPPRESS_DEPTH = 1
        try:
            for s in (sys.stdout, sys.stderr):
                with contextlib.suppress(AttributeError, OSError, ValueError):
                    s.flush()
            for fd in (1, 2):
                with contextlib.suppress(OSError):
                    saved.append((fd, os.dup(fd)))
                    os.dup2(devnull, fd)
            yield
        finally:
            for s in (sys.stdout, sys.stderr):
                with contextlib.suppress(AttributeError, OSError, ValueError):
                    s.flush()
            for fd, orig in saved:
                with contextlib.suppress(OSError):
                    os.dup2(orig, fd)
                with contextlib.suppress(OSError):
                    os.close(orig)
            with contextlib.suppress(OSError):
                os.close(devnull)
            _TBLITE_SUPPRESS_DEPTH = 0


class TBLitePotential(BasePotential):
    """TBLite semi-empirical quantum chemistry calculator."""

    implemented_properties = ["energy", "free_energy", "forces", "charges", "dipole"]
    _default_backend = BACKEND_TBLITE
    _default_model_name = DEFAULT_TBLITE_MODEL

    def __init__(
        self,
        model_name: str | None = None,
        initial_guess: str = DEFAULT_TBLITE_INITIAL_GUESS,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> None:
        resolved = clean_optional_str(model_name) or DEFAULT_TBLITE_MODEL
        self.method = resolved
        self.initial_guess = initial_guess
        self.verbosity = resolve_tblite_verbosity(verbose)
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

    def _output_context(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext() if self.verbosity > 0 else _suppress_tblite_output()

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

    def _prepare_evaluation_atoms(
        self, target: Atoms, *, charge_mult: tuple[int, int] | None = None
    ) -> Atoms:
        charge, mult = (
            charge_mult if charge_mult is not None else self._prepare_atoms_charge_spin(target)
        )
        calc = self._require_calc()
        if self._last_tblite_cm != (charge, mult):
            calc.set(charge=charge, multiplicity=mult)
            self._last_tblite_cm = (charge, mult)
        return target

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        with self._output_context():
            return fn()

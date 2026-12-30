"""SO3LR Neural Network Potential integration for ASE."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_SO3LR, DEFAULT_SO3LR_MODEL
from famex.backends.dependencies import deps
from famex.potentials.base_potential import BasePotential
from famex.utils.device import jax_device_context, resolve_jax_device
from famex.utils.logging import get_famex_logger
from famex.utils.validation import clean_optional_str

if TYPE_CHECKING:
    from collections.abc import Callable

    from ase import Atoms

logger = get_famex_logger(__name__)

# Large long-range cutoff (Å) effectively disables truncation for gas-phase molecules.
_GAS_PHASE_LR_CUTOFF = 1000.0
_UNSET = object()


class SO3LRPotential(BasePotential):
    """ASE Calculator interface for SO3LR neural network potential."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_SO3LR
    _default_model_name = DEFAULT_SO3LR_MODEL
    _use_delegated_calculate = True
    _calculate_hessian_first = True
    _extra_calc_attrs = ("_hessian_calc",)

    def __init__(self, model_name: str | None = None, **kwargs: Any) -> None:
        cleaned = clean_optional_str(model_name)
        accepted_defaults = {
            DEFAULT_SO3LR_MODEL.lower(),
            BACKEND_SO3LR,
        }
        if cleaned is not None and cleaned.lower() not in accepted_defaults:
            logger.warning(
                "SO3LR uses its built-in pretrained model; custom model_name=%r is ignored.",
                cleaned,
            )
        self._hessian_calc: Any | None = None
        self._jax_device: Any = _UNSET
        super().__init__(model_name=DEFAULT_SO3LR_MODEL, **kwargs)

    def _release_for_reload(self) -> None:
        self._jax_device = _UNSET
        super()._release_for_reload()

    def _device_context(self) -> contextlib.AbstractContextManager[None]:
        if self._jax_device is _UNSET:
            self._jax_device = resolve_jax_device(self.device)
        return jax_device_context(resolved=self._jax_device)

    def _prepare_so3lr_atoms(
        self,
        atoms: Atoms,
        *,
        charge_mult: tuple[int, int] | None = None,
    ) -> None:
        _charge, mult = (
            charge_mult if charge_mult is not None else self._prepare_atoms_charge_spin(atoms)
        )
        if mult > 1:
            self._warn_once(
                "open_shell",
                "SO3LR does not model spin multiplicity (got mult=%d); "
                "evaluating closed-shell potential.",
                mult,
            )

    def _get_so3lr(self, *, hessian: bool) -> Any:
        existing = self._hessian_calc if hessian else self._calc
        if existing is not None:
            return existing
        with self._load_context():
            so3lr = deps.require(BACKEND_SO3LR, purpose="SO3LR potentials")
            with self._device_context():
                created = so3lr.So3lrCalculator(
                    calculate_stress=False,
                    calculate_hessian=hessian,
                    lr_cutoff=_GAS_PHASE_LR_CUTOFF,
                    dtype=np.float64 if hessian else np.float32,
                )
        if hessian:
            self._hessian_calc = created
        else:
            self._calc = created
        return created

    def ensure_loaded(self) -> Any | None:
        if self._calc is not None:
            return self._calc
        if self._hessian_calc is not None:
            return self._hessian_calc
        self._load_calculator()
        return self._calc

    def _load_calculator(self) -> None:
        self._get_so3lr(hessian=False)

    def _prepare_evaluation_atoms(
        self,
        target: Atoms,
        *,
        charge_mult: tuple[int, int] | None = None,
    ) -> Atoms:
        self._prepare_so3lr_atoms(target, charge_mult=charge_mult)
        return target

    def _backend_for_property(self, target: Atoms) -> Any | None:
        self.atoms = target
        return self._get_so3lr(hessian=False)

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        with self._device_context():
            return fn()

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical Hessian (3N x 3N, eV/Å²) from SO3LR's JAX second derivatives."""

        def _analytical_hessian(target: Atoms) -> np.ndarray:
            hessian_calc = self._get_so3lr(hessian=True)
            self._invoke_backend_call(
                lambda: hessian_calc.calculate(
                    target, ["energy", "forces", "hessian"], all_changes
                ),
            )
            if not hessian_calc.results or hessian_calc.results.get("hessian") is None:
                raise RuntimeError("SO3LR calculator did not return 'hessian' in results")
            self._record_requested_results(target, hessian_calc.results, ("energy", "forces"))
            return np.asarray(hessian_calc.results["hessian"], dtype=np.float64)

        return self._get_hessian_with_fallback(
            atoms,
            _analytical_hessian,
            backend_label="SO3LR",
            prepare_fn=self._prepare_so3lr_atoms,
        )

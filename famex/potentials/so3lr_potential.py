"""SO3LR Neural Network Potential integration for ASE."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_SO3LR, DEFAULT_SO3LR_MODEL
from famex.backends.dependencies import deps
from famex.core.exceptions import ConfigurationError
from famex.potentials.base_potential import BasePotential
from famex.utils.device import is_cuda_device, parse_cuda_device_index
from famex.utils.logging import get_famex_logger
from famex.utils.validation import clean_optional_str

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ase import Atoms

logger = get_famex_logger(__name__)

# Large long-range cutoff (Å) effectively disables truncation for gas-phase molecules.
_GAS_PHASE_LR_CUTOFF = 1000.0


@contextlib.contextmanager
def _jax_device_context(device_spec: str) -> Iterator[None]:
    """Bind JAX execution to CPU or GPU matching ``device_spec`` when JAX is installed."""
    try:
        import jax
    except ImportError:
        yield
        return

    backend_name = "gpu" if is_cuda_device(device_spec) else "cpu"
    try:
        devices = jax.devices(backend_name)
    except RuntimeError:
        devices = []
    if not devices:
        if backend_name == "gpu":
            raise ConfigurationError(
                f"Requested CUDA device '{device_spec}' for SO3LR, but JAX has no GPU devices."
            )
        yield
        return

    parsed_index = parse_cuda_device_index(str(device_spec))
    index = 0 if parsed_index is None else parsed_index
    if index >= len(devices):
        raise ConfigurationError(
            f"Requested CUDA device '{device_spec}' (index {index}), "
            f"but JAX reports only {len(devices)} {backend_name} device(s)"
        )
    with jax.default_device(devices[index]):
        yield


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
        if cleaned is not None and cleaned.lower() != DEFAULT_SO3LR_MODEL.lower():
            logger.warning(
                "SO3LR uses its built-in pretrained model; custom model_name=%r is ignored.",
                cleaned,
            )
        self._hessian_calc: Any | None = None
        super().__init__(model_name=DEFAULT_SO3LR_MODEL, **kwargs)

    def _prepare_so3lr_atoms(self, atoms: Atoms) -> None:
        _charge, mult = self._prepare_atoms_charge_spin(atoms)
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
            with _jax_device_context(self.device):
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

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        self._prepare_so3lr_atoms(target)
        return target

    def _backend_for_property(self, target: Atoms) -> Any | None:
        self.atoms = target
        return self._get_so3lr(hessian=False)

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        with _jax_device_context(self.device):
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

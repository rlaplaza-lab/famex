"""MACE Machine Learning Potential integration for ASE."""

from __future__ import annotations

import contextlib
import os
import threading
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from famex.backends.constants import BACKEND_MACE, DEFAULT_MACE_MODEL, DEFAULT_MACE_SIZE
from famex.backends.dependencies import deps
from famex.backends.model_names import backend_model_supports_charge_spin, parse_mace_model_name
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin, torchsim_force_stress_kwargs
from famex.utils.device import tensor_to_numpy
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ase import Atoms

logger = get_famex_logger(__name__)

_WEIGHTS_ONLY_ENV = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
_WEIGHTS_ONLY_ENV_LOCK = threading.Lock()
__all__ = ["MACEPotential"]


@contextlib.contextmanager
def _preserve_torch_weights_only_env() -> Iterator[None]:
    """Enable ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`` for MACE load and restore afterwards."""
    with _WEIGHTS_ONLY_ENV_LOCK:
        prev = os.environ.get(_WEIGHTS_ONLY_ENV)
        os.environ.setdefault(_WEIGHTS_ONLY_ENV, "1")
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop(_WEIGHTS_ONLY_ENV, None)
            else:
                os.environ[_WEIGHTS_ONLY_ENV] = prev


class MACEPotential(TorchSimBatchMixin, BasePotential):
    """MACE potential calculator using foundation models."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_MACE
    _default_model_name = DEFAULT_MACE_MODEL
    _use_delegated_calculate = True
    _torchsim_wrapper_module = "torch_sim.models.mace"

    @property
    def supports_charge_spin(self) -> bool:
        return backend_model_supports_charge_spin(BACKEND_MACE, model_name=self.model_name)

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        with _preserve_torch_weights_only_env(), self._load_context():
            deps.require("torch", purpose="MACE backend")
            deps.require(BACKEND_MACE, purpose="MACE backend")

            family, model_size = parse_mace_model_name(self.model_name)
            if family == "mp":
                from mace.calculators import mace_mp

                self._calc = mace_mp(model=model_size or DEFAULT_MACE_SIZE, device=self.device)
            elif family == "off":
                from mace.calculators import mace_off

                self._calc = mace_off(model=model_size or DEFAULT_MACE_SIZE, device=self.device)
            else:
                from mace.calculators import mace_omol

                self._calc = (
                    mace_omol(device=self.device)
                    if model_size is None
                    else mace_omol(model=model_size, device=self.device)
                )

    def _torchsim_batch_allowed(self) -> bool:
        models = getattr(self._calc, "models", None) if self._calc is not None else None
        return models is None or len(models) == 1

    def _build_torchsim_model(self) -> Any:
        import torch
        from torch_sim.models.mace import MaceModel

        calc = self._require_calc()
        models = getattr(calc, "models", None)
        if not models:
            raise RuntimeError("MACE calculator has no loaded models")
        if len(models) != 1:
            raise RuntimeError(
                f"TorchSim batching does not support multi-model MACE ensembles (got {len(models)} models)"
            )
        init_kwargs: dict[str, Any] = {
            "model": models[0],
            "device": torch.device(self.device),
            **torchsim_force_stress_kwargs(MaceModel),
        }
        calc_dtype = getattr(calc, "default_dtype", None)
        if calc_dtype in {"float32", "float64"}:
            init_kwargs["dtype"] = getattr(torch, calc_dtype)
        calc_head = getattr(calc, "head", None)
        if isinstance(calc_head, str) and calc_head:
            init_kwargs["head"] = calc_head
        return cast(Any, MaceModel)(**init_kwargs)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical Hessian (3N x 3N, eV/Å²), with FD fallback if unavailable."""

        def _compute_mace_hessian(target: Atoms) -> np.ndarray:
            get_hessian_fn = getattr(self._calc, "get_hessian", None)
            if not callable(get_hessian_fn):
                raise RuntimeError("MACE calculator does not provide analytical get_hessian")
            hessian = get_hessian_fn(atoms=target)
            if isinstance(hessian, list):
                return np.asarray(
                    np.mean([tensor_to_numpy(member) for member in hessian], axis=0),
                    dtype=np.float64,
                )
            return tensor_to_numpy(hessian)

        return self._get_hessian_with_fallback(
            atoms, _compute_mace_hessian, backend_label="MACE", require_calc=True
        )

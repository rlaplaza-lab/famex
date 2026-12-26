"""Orb Machine Learning Potential integration for ASE (orb-models>=0.7.0)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
from ase import Atoms

from famex.backends.constants import BACKEND_ORB, DEFAULT_ORB_MODEL, format_install_command
from famex.backends.dependencies import deps
from famex.backends.model_names import (
    ORB_CANONICAL_NAMES,
    ORB_LOADER_ATTRS,
    canonicalize_orb_model_name,
    resolve_orb_compile_model,
)
from famex.core.exceptions import DependencyError
from famex.potentials._load_utils import callable_parameters
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.device import tensor_to_numpy
from famex.utils.hessian_ops import autograd_hessian_rows_from_forces
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)
_ORB_HESSIAN_PATCH_LOCK = threading.Lock()


@contextlib.contextmanager
def _temporary_torch_dynamo_disable() -> Iterator[None]:
    """Disable torch dynamo for a block without leaving process-global state."""
    import torch

    dynamo_config = getattr(getattr(torch, "_dynamo", None), "config", None)
    if dynamo_config is None:
        yield
        return
    previous = bool(getattr(dynamo_config, "disable", False))
    dynamo_config.disable = True
    try:
        yield
    finally:
        dynamo_config.disable = previous


def _resolve_orb_loader(pretrained: Any, model_name: str) -> tuple[Any, str]:
    canonical = canonicalize_orb_model_name(model_name)
    loader = getattr(pretrained, ORB_LOADER_ATTRS[canonical], None)
    if loader is None:
        raise DependencyError(
            "orb-models",
            f"Orb model '{model_name}' (orb-models>=0.7.0 on Python 3.12+)",
            format_install_command(BACKEND_ORB),
        )
    return loader, canonical


class OrbPotential(TorchSimBatchMixin, BasePotential):
    """ASE Calculator interface for Orb neural network potentials."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_ORB
    _default_model_name = DEFAULT_ORB_MODEL
    _use_delegated_calculate = True
    _calculate_hessian_first = True
    _torchsim_wrapper_module = "torch_sim.models.orb"

    def __init__(
        self,
        model_name: str = DEFAULT_ORB_MODEL,
        needs_hessian: bool = False,
        compile_model: bool = False,
        **kwargs: Any,
    ) -> None:
        canonical_model = (
            ORB_CANONICAL_NAMES.get(model_name.strip().lower(), model_name)
            if isinstance(model_name, str)
            else model_name
        )
        self._compile_model = resolve_orb_compile_model(compile_model, needs_hessian)
        self.needs_hessian = bool(needs_hessian) or not self._compile_model

        super().__init__(model_name=canonical_model, **kwargs)

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        with self._load_context():
            deps.require(BACKEND_ORB, purpose="Orb potentials")
            deps.require("torch", purpose="Orb potentials")
            from orb_models.forcefield import pretrained
            from orb_models.forcefield.inference.calculator import ORBCalculator

            model_loader, self.model_name = _resolve_orb_loader(
                pretrained, self.model_name or DEFAULT_ORB_MODEL
            )
            orbff, atoms_adapter = model_loader(device=self.device, compile=self._compile_model)
            self._calc = ORBCalculator(orbff, atoms_adapter=atoms_adapter, device=self.device)

    def _build_torchsim_model(self) -> Any:
        import torch
        from torch_sim.models.orb import OrbModel

        calc = self._require_calc()
        orb_module = getattr(calc, "model", None)
        if orb_module is None:
            raise RuntimeError("Orb calculator has no underlying forcefield module")
        model_cls: Any = OrbModel
        init_kwargs: dict[str, Any] = {"device": torch.device(self.device)}
        sig_params = callable_parameters(model_cls)
        if "compute_stress" in sig_params:
            init_kwargs["compute_stress"] = False
        adapter = getattr(calc, "adapter", None)
        if adapter is not None and "atoms_adapter" in sig_params:
            init_kwargs["atoms_adapter"] = adapter
        if "model" in sig_params:
            return model_cls(model=orb_module, **init_kwargs)
        return model_cls(orb_module, **init_kwargs)

    def _requires_fd_hessian(self, calc: Any) -> bool:
        if not getattr(calc, "conservative", False):
            return True
        model_obj = getattr(calc, "model", None)
        return model_obj is not None and (
            "d3" in type(model_obj).__name__.lower() or hasattr(model_obj, "d3_model")
        )

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Analytical Hessian (3N x 3N, eV/Å²) for conservative Orb models, else FD fallback."""
        target, cached_hessian, _ = self._prepare_hessian_request(atoms)
        if cached_hessian is not None:
            return cached_hessian
        model_lower = (self.model_name or "").strip().lower()
        pre_uncompile = self._calc is None and self._compile_model and model_lower != "orb-v2"
        prev_compile, prev_needs_hessian = self._compile_model, self.needs_hessian
        if pre_uncompile:
            self._compile_model = False
            self.needs_hessian = True
        try:
            calc = self._require_calc()
            if pre_uncompile:
                from famex.backends.cache import evict_cached_calculator

                evict_cached_calculator(self, release_cuda=False)
            use_fd = self._requires_fd_hessian(calc)
            if not use_fd and self._compile_model:
                self._compile_model = False
                self.needs_hessian = True
                self._release_for_reload()
                calc = self._require_calc()
        except BaseException:
            if self._calc is None:
                self._compile_model = prev_compile
                self.needs_hessian = prev_needs_hessian
            raise
        if use_fd:
            return self._finalize_hessian(self._hessian_via_finite_differences())

        def _compute_autograd_hessian() -> np.ndarray:
            import orb_models.forcefield.models.conservative_regressor as orb_regressor
            import torch

            batch = calc.adapter.from_ase_atoms(
                atoms=target,
                max_num_neighbors=calc.max_num_neighbors,
                edge_method=calc.edge_method,
                half_supercell=calc.half_supercell,
                device=calc.device,
            )

            with _ORB_HESSIAN_PATCH_LOCK, _temporary_torch_dynamo_disable():
                original = orb_regressor.compute_gradient_forces_and_stress

                def _keep_force_graph(*args: Any, **kwargs: Any) -> Any:
                    kwargs["training"] = True
                    return original(*args, **kwargs)

                orb_regressor.compute_gradient_forces_and_stress = _keep_force_graph
                was_training = calc.model.training
                calc.model.eval()
                try:
                    prediction = calc.model(batch)
                    forces = prediction[calc.model.grad_forces_name]
                    positions = batch.node_features["positions"]
                    rows = autograd_hessian_rows_from_forces(forces, positions)
                    hessian = torch.stack(rows)
                    self._record_optional_energy_forces(target, prediction.get("energy"), forces)
                finally:
                    orb_regressor.compute_gradient_forces_and_stress = original
                    calc.model.train(was_training)

            return tensor_to_numpy(hessian)

        return self._compute_hessian_with_fd_fallback(
            target,
            _compute_autograd_hessian,
            backend_label="Orb",
            extra_exceptions=(ImportError,),
        )

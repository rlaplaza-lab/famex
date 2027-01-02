"""Orb Machine Learning Potential integration for ASE (orb-models>=0.7.0)."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from ase import Atoms

from famex.backends.constants import BACKEND_ORB, DEFAULT_ORB_MODEL, format_install_command
from famex.backends.dependencies import deps
from famex.backends.model_names import canonicalize_orb_model_name
from famex.core.exceptions import DependencyError
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.device import tensor_to_numpy
from famex.utils.hessian_ops import autograd_hessian_rows_from_forces
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)
_ORB_HESSIAN_PATCH_LOCK = threading.Lock()


def _resolve_orb_loader(pretrained: Any, model_name: str) -> tuple[Any, str]:
    canonical = canonicalize_orb_model_name(model_name)
    loader = getattr(pretrained, canonical.replace("-", "_"), None)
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
    _calculate_hessian_first = True
    _torchsim_wrapper_module = "torch_sim.models.orb"

    def __init__(
        self,
        model_name: str = DEFAULT_ORB_MODEL,
        needs_hessian: bool = False,
        compile_model: bool = False,
        **kwargs: Any,
    ) -> None:
        canonical_model = model_name
        if isinstance(model_name, str):
            try:
                canonical_model = canonicalize_orb_model_name(model_name)
            except ValueError:
                canonical_model = model_name
        self._compile_model = bool(compile_model) and not bool(needs_hessian)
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
        init_kwargs: dict[str, Any] = {
            "device": torch.device(self.device),
            "compute_forces": True,
            "compute_stress": False,
        }
        if (adapter := getattr(calc, "adapter", None)) is not None:
            init_kwargs["atoms_adapter"] = adapter
        return OrbModel(model=orb_module, **init_kwargs)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Analytical Hessian (3N x 3N, eV/Å²) for conservative Orb models, else FD fallback."""
        target, cached_hessian, charge_mult = self._prepare_hessian_request(atoms)
        if cached_hessian is not None:
            return cached_hessian
        model_lower = (self.model_name or "").strip().lower()
        pre_uncompile = (
            self._calc is None
            and self._compile_model
            and "v2" not in model_lower
            and "direct" not in model_lower
        )
        hessian_attrs = {"_compile_model": False, "needs_hessian": True}
        calc = (
            self._upgrade_for_hessian(attr_updates=hessian_attrs, needs_reload=False)
            if pre_uncompile
            else self._require_calc()
        )
        use_fd = not getattr(calc, "conservative", False)
        if not use_fd and self._compile_model:
            calc = self._upgrade_for_hessian(attr_updates=hessian_attrs, needs_reload=True)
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

            with _ORB_HESSIAN_PATCH_LOCK, torch._dynamo.config.patch(disable=True):
                original = orb_regressor.compute_gradient_forces_and_stress
                was_training = calc.model.training

                def _keep_force_graph(*args: Any, **kwargs: Any) -> Any:
                    kwargs["training"] = True
                    return original(*args, **kwargs)

                try:
                    orb_regressor.compute_gradient_forces_and_stress = _keep_force_graph
                    calc.model.eval()
                    prediction = calc.model(batch)
                    forces = prediction[calc.model.grad_forces_name]
                    positions = batch.node_features["positions"]
                    hessian = torch.stack(autograd_hessian_rows_from_forces(forces, positions))
                    self._record_requested_results(
                        target,
                        {"energy": prediction.get("energy"), "forces": forces},
                        ("energy", "forces"),
                        charge_mult=charge_mult,
                    )
                finally:
                    orb_regressor.compute_gradient_forces_and_stress = original
                    calc.model.train(was_training)

            return tensor_to_numpy(hessian)

        return self._compute_hessian_with_fd_fallback(
            target, _compute_autograd_hessian, backend_label="Orb", extra_exceptions=(ImportError,)
        )

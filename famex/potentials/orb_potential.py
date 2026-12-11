"""Orb Machine Learning Potential integration for ASE.

This module implements integration with Orbital Materials' Orb models,
providing universal forcefields for molecular and materials calculations.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_ORB, DEFAULT_ORB_MODEL, format_install_command
from famex.backends.dependencies import deps
from famex.core.exceptions import DependencyError
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.calculation_errors import CALCULATION_ERRORS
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


_ORB_INSTALL = format_install_command(BACKEND_ORB)

# Public model names mapped onto pretrained loaders. orb-models>=0.7.0
# loaders return (model, atoms_adapter); older releases return the model.
_ORB_LOADERS = {
    "orb-v3-conservative-omol": "orb_v3_conservative_omol",
    "orb-v3-conservative-inf-omat": "orb_v3_conservative_inf_omat",
    "orb-v2": "orb_v2",
    "orb-v3-omol": "orb_v3_conservative_omol",
    "orb-v3-omat": "orb_v3_conservative_inf_omat",
    "omol": "orb_v3_conservative_omol",
    "omat": "orb_v3_conservative_inf_omat",
    "orbmol-v2": "orbmol_v2",
    "orbmol_v2": "orbmol_v2",
}


def _import_orb_calculator() -> Any:
    from orb_models.forcefield.inference.calculator import ORBCalculator

    return ORBCalculator


def _resolve_orb_loader(pretrained: Any, model_name: str) -> tuple[Any, str]:
    """Return the pretrained loader and the canonical model name."""
    if model_name not in _ORB_LOADERS:
        valid = ", ".join(sorted(_ORB_LOADERS))
        msg = f"Unknown Orb model '{model_name}'. Valid models: {valid}"
        raise ValueError(msg)
    attr = _ORB_LOADERS[model_name]
    loader = getattr(pretrained, attr, None)
    if loader is None:
        raise DependencyError(
            "orb-models",
            f"Orb model '{model_name}' (orb-models>=0.7.0 on Python 3.12+)",
            _ORB_INSTALL,
        )
    return loader, model_name


class OrbPotential(TorchSimBatchMixin, BasePotential):
    """ASE Calculator interface for Orb neural network potential."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str = DEFAULT_ORB_MODEL,
        device: str | None = None,
        charge: int | None = None,
        spin: int | None = None,
        mult: int | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
        needs_hessian: bool = False,
        compile_model: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize Orb potential calculator."""
        if spin is not None and mult is not None and spin != mult:
            msg = f"Conflicting spin values: spin={spin}, mult={mult}"
            raise ValueError(msg)

        deps.require(BACKEND_ORB, purpose="Orb potentials")
        deps.require("torch", purpose="Orb potentials")

        self._calc: Any | None = None
        self._init_torchsim_batch_state()
        self.charge = charge
        self.mult = mult if mult is not None else spin
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)
        self.needs_hessian = bool(needs_hessian)
        self._compile_model = bool(compile_model) and not self.needs_hessian

        super().__init__(
            backend=BACKEND_ORB,
            model_name=model_name,
            device=device,
            **kwargs,
        )

    def _load_calculator(self) -> None:
        """Load the Orb model and create calculator."""
        with load_backend_calculator(
            BACKEND_ORB,
            self.model_name,
            "pretrained",
            self.device,
            show_model_info=False,
        ):
            from orb_models.forcefield import pretrained

            orb_calculator = _import_orb_calculator()
            if self.model_name is None:
                self.model_name = DEFAULT_ORB_MODEL
            model_loader, self.model_name = _resolve_orb_loader(pretrained, self.model_name)

            try:
                loaded = model_loader(device=self.device, compile=self._compile_model)
            except TypeError:
                loaded = model_loader(device=self.device)
            atoms_adapter = None
            if isinstance(loaded, tuple):
                orbff, atoms_adapter = loaded[0], loaded[1]
            else:
                orbff = loaded
            calc_kwargs: dict[str, Any] = {"device": self.device}
            if atoms_adapter is not None:
                calc_kwargs["atoms_adapter"] = atoms_adapter
            self._calc = orb_calculator(orbff, **calc_kwargs)

    def _apply_charge_spin(self, atoms: Atoms | None = None) -> None:
        target = atoms if atoms is not None else self.atoms
        if target is None:
            return
        self._prepare_atoms_charge_spin(target)

    def _prepare_batch_atoms(self, atoms_list: Sequence[Atoms]) -> None:
        for atoms in atoms_list:
            self._apply_charge_spin(atoms)

    def _build_torchsim_model(self) -> Any:
        import torch
        from torch_sim.models.orb import OrbModel

        calc = self._require_calc()
        orb_module = getattr(calc, "model", None) or getattr(calc, "orbff", None)
        if orb_module is None:
            raise RuntimeError("Orb calculator has no underlying forcefield module")
        model_cls: Any = OrbModel
        init_kwargs: dict[str, Any] = {"device": torch.device(self.device)}
        adapter = getattr(calc, "adapter", None) or getattr(calc, "atoms_adapter", None)
        if adapter is not None:
            try:
                return model_cls(orb_module, atoms_adapter=adapter, **init_kwargs)
            except TypeError:
                try:
                    return model_cls(model=orb_module, atoms_adapter=adapter, **init_kwargs)
                except TypeError:
                    pass
        try:
            return model_cls(orb_module, **init_kwargs)
        except TypeError:
            return model_cls(model=orb_module, **init_kwargs)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate properties using Orb potential."""
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)

        target = self._require_atoms()
        self._apply_charge_spin(target)
        calc = self._require_calc()
        ef_props = [p for p in props if p != "hessian"]
        if ef_props:
            calc.calculate(target, ef_props, changes)
            if hasattr(calc, "results") and isinstance(calc.results, dict):
                self._record_results(target, **calc.results)
        if "hessian" in props:
            self.get_hessian(target)

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._apply_charge_spin(target)
        return super().get_potential_energy(target, force_consistent)

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._apply_charge_spin(target)
        forces = super().get_forces(target)
        if forces is None:
            raise RuntimeError("Orb calculator did not return forces")
        return np.asarray(forces, dtype=np.float64)

    def _requires_fd_hessian(self, calc: Any, target: Atoms) -> bool:
        if not getattr(calc, "conservative", False):
            return True
        model_obj = getattr(calc, "model", None)
        if model_obj is not None:
            cls_name = type(model_obj).__name__.lower()
            if "d3" in cls_name or hasattr(model_obj, "d3_model"):
                return True
        return bool(np.any(target.pbc)) and (self.model_name or "").replace("-", "_") == "orbmol_v2"

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Analytical Hessian (3N x 3N, eV/Å²) for conservative Orb models, else FD fallback."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()

        self._apply_charge_spin(target)
        if self._compile_model and self._calc is not None:
            self._compile_model = False
            self._calc = None
            self._torchsim_model = None
        calc = self._require_calc()
        if self._requires_fd_hessian(calc, target):
            hessian_fd = self._hessian_via_finite_differences()
            self.atoms = target
            return self._finalize_hessian(hessian_fd)

        try:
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
                finally:
                    orb_regressor.compute_gradient_forces_and_stress = original
                    calc.model.train(was_training)

            hessian_np = np.asarray(hessian.detach().cpu().numpy(), dtype=np.float64)
            return self._finalize_hessian(hessian_np)
        except CALCULATION_ERRORS as exc:
            logger.warning(
                "Orb analytical Hessian failed (%s); falling back to finite differences.",
                exc,
            )
            hessian_fd = self._hessian_via_finite_differences()
            self.atoms = target
            return self._finalize_hessian(hessian_fd)

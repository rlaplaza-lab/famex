"""PET (UPET) Machine Learning Potential integration for ASE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from famex.backends.constants import BACKEND_PET, DEFAULT_PET_MODEL, DEFAULT_PET_VERSION
from famex.backends.dependencies import deps
from famex.backends.model_names import is_pet_checkpoint_spec, parse_pet_model_name
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.device import tensor_to_numpy
from famex.utils.hessian_ops import autograd_hessian_rows_from_forces
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import (
    PathSecurityError,
    has_unsafe_components,
    validate_optional_model_path,
)

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)


class PETPotential(TorchSimBatchMixin, BasePotential):
    """ASE Calculator interface for UPET neural network potentials."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_PET
    _default_model_name = DEFAULT_PET_MODEL
    _calculate_hessian_first = True
    _torchsim_wrapper_module = "metatomic_torchsim"
    _extra_calc_attrs = ("_hessian_calc",)
    _reload_clear_attrs = ("_exported_atomistic_model",)

    def __init__(
        self,
        model_name: str | None = None,
        model_path: str | None = None,
        version: str | None = DEFAULT_PET_VERSION,
        **kwargs: Any,
    ) -> None:
        self._hessian_calc: Any | None = None
        self._exported_atomistic_model: Any | None = None

        validate_optional_model_path(model_path, must_exist=False)
        self.model_path = model_path

        resolved_version = (version or "").strip() or DEFAULT_PET_VERSION
        if (
            self.model_path is None
            and model_name is not None
            and is_pet_checkpoint_spec(model_name)
        ):
            stripped_model = model_name.strip()
            validate_optional_model_path(stripped_model, must_exist=False)
            self.model_path = stripped_model
            parsed_model = stripped_model
        else:
            parsed_model, parsed_version = parse_pet_model_name(model_name)
            if model_name is not None and "@" in model_name:
                resolved_version = parsed_version
            if has_unsafe_components(parsed_model):
                raise PathSecurityError(f"Unsafe model name: {parsed_model}")

        if has_unsafe_components(resolved_version):
            raise PathSecurityError(f"Unsafe model version: {resolved_version}")
        self.pet_model = parsed_model
        self.pet_version = resolved_version
        super().__init__(model_name=model_name or DEFAULT_PET_MODEL, **kwargs)

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        resolved_path = validate_optional_model_path(self.model_path, must_exist=True)
        with self._load_context(label=self.model_path or self.pet_model):
            deps.require("torch", purpose="PET backend")
            deps.require(BACKEND_PET, purpose="PET backend")
            from upet.ase import UPETCalculator

            if resolved_path is not None:
                self._calc = UPETCalculator(checkpoint_path=resolved_path, device=self.device)
            else:
                self._calc = UPETCalculator(
                    model=self.pet_model, version=self.pet_version, device=self.device
                )

    def _load_exported_atomistic_model(self) -> Any:
        if self._exported_atomistic_model is not None:
            return self._exported_atomistic_model
        calc = self._require_calc()
        model = getattr(calc, "_model", None)
        if model is None or not callable(getattr(model, "parameters", None)):
            raise RuntimeError("UPET calculator does not expose an exported atomistic '_model'")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._exported_atomistic_model = model.eval()
        return self._exported_atomistic_model

    def _ensure_hessian_calculator(self) -> Any:
        if self._hessian_calc is None:
            from metatomic_ase import MetatomicCalculator

            self._hessian_calc = MetatomicCalculator(
                self._load_exported_atomistic_model(),
                device=self.device,
                do_gradients_with_energy=False,
            )
        return self._hessian_calc

    def _build_torchsim_model(self) -> Any:
        from metatomic_torchsim import MetatomicModel

        return MetatomicModel(
            self._load_exported_atomistic_model(),
            device=self.device,
            compute_forces=True,
            compute_stress=False,
        )

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return the analytical Hessian (3N x 3N) in eV/Å²."""
        target, cached, charge_mult = self._prepare_hessian_request(atoms)
        if cached is not None:
            return cached
        if self._exported_atomistic_model is None:
            self._require_calc()
        return self._compute_hessian_with_fd_fallback(
            target,
            lambda: self._compute_analytical_hessian(target, charge_mult=charge_mult),
            backend_label="PET",
            extra_exceptions=(ImportError,),
        )

    def _compute_analytical_hessian(
        self, atoms: Atoms, *, charge_mult: tuple[int, int] | None = None
    ) -> np.ndarray:
        import torch
        from metatomic.torch import ModelEvaluationOptions, System
        from metatomic_ase._calculator import _ase_to_torch_data, _get_ase_input
        from torch.nn.attention import SDPBackend, sdpa_kernel

        hessian_calc = self._ensure_hessian_calculator()
        types, positions, cell, pbc = _ase_to_torch_data(
            atoms=atoms, dtype=hessian_calc._dtype, device=hessian_calc._device
        )
        positions = positions.clone().detach().requires_grad_(True)
        input_system = hessian_calc._nl_calculators.compute(
            systems=[System(types, positions, cell, pbc)]
        )[0]

        for name, option in hessian_calc._model.requested_inputs(use_new_names=True).items():
            input_system.add_data(
                name,
                _get_ase_input(
                    atoms, name, option, dtype=hessian_calc._dtype, device=hessian_calc._device
                ),
            )

        outputs = hessian_calc._ase_properties_to_metatensor_outputs(
            properties=["energy"],
            calculate_forces=False,
            calculate_stress=False,
            calculate_stresses=False,
        )
        with sdpa_kernel([SDPBackend.MATH]):
            predictions = hessian_calc._model(
                systems=[input_system],
                options=ModelEvaluationOptions(length_unit="angstrom", outputs=outputs),
                check_consistency=False,
            )
            energy = predictions[hessian_calc._energy_key].block().values.sum()
            if energy.grad_fn is None:
                raise RuntimeError(
                    "PET energy has no autograd graph; cannot form an analytical Hessian"
                )
            forces = -torch.autograd.grad(energy, positions, create_graph=True, retain_graph=True)[
                0
            ]
            rows = autograd_hessian_rows_from_forces(forces, positions)
        self._record_requested_results(
            atoms,
            {"energy": energy, "forces": forces},
            ("energy", "forces"),
            charge_mult=charge_mult,
        )
        return tensor_to_numpy(torch.stack(rows))

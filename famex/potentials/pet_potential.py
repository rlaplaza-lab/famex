"""PET (UPET) Machine Learning Potential integration for ASE.

This module implements integration with lab-cosmo's UPET universal interatomic
potentials based on the Point Edge Transformer architecture.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_PET, DEFAULT_PET_MODEL
from famex.backends.dependencies import deps
from famex.potentials._load_utils import (
    load_backend_calculator,
    validate_local_checkpoint_path,
)
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import autograd_hessian_rows_from_forces, symmetrize_hessian
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ase import Atoms

logger = get_famex_logger(__name__)


@contextmanager
def _math_attention_context() -> Iterator[None]:
    """Force math SDPA so CUDA second-order autograd can run."""
    deps.require("torch", purpose="PET Hessian math-attention context")
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        import torch

        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
        ):
            yield
        return

    with sdpa_kernel([SDPBackend.MATH]):
        yield


def parse_pet_model_name(model_name: str | None) -> tuple[str, str]:
    """Parse FAMEX model_name into UPET model and version.

    Supports optional version suffix: ``pet-mad-s@1.5.0`` → ``("pet-mad-s", "1.5.0")``.
    """
    if model_name is None:
        return DEFAULT_PET_MODEL, "latest"
    if "@" in model_name:
        model, version = model_name.rsplit("@", 1)
        return model, version
    return model_name, "latest"


class PETPotential(TorchSimBatchMixin, BasePotential):
    """ASE Calculator interface for UPET neural network potentials."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        model_path: str | None = None,
        version: str = "latest",
        charge: int | None = None,
        mult: int | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
        **kwargs: Any,
    ) -> None:
        self._calc: Any | None = None
        self._hessian_calc: Any | None = None
        self._exported_atomistic_model: Any | None = None
        self._init_torchsim_batch_state()
        self.charge = charge
        self.mult = mult
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)

        if model_path is not None:
            validate_local_checkpoint_path(model_path, must_exist=False, allow_absolute=True)
        self.model_path = model_path

        parsed_model, parsed_version = parse_pet_model_name(model_name)
        if model_name is not None and "@" in model_name:
            version = parsed_version
        validate_local_checkpoint_path(parsed_model, must_exist=False, allow_absolute=True)
        self.pet_model = parsed_model
        self.pet_version = version
        if self.model_path is None and (
            os.path.exists(self.pet_model) or os.path.islink(self.pet_model)
        ):
            validate_local_checkpoint_path(self.pet_model, must_exist=True, allow_absolute=True)
            self.model_path = self.pet_model

        super().__init__(
            backend=BACKEND_PET,
            model_name=model_name or DEFAULT_PET_MODEL,
            device=device,
            **kwargs,
        )

    def _prepare_batch_atoms(self, atoms_list: Sequence[Atoms]) -> None:
        for atoms in atoms_list:
            self._prepare_atoms_charge_spin(atoms)

    def _load_calculator(self) -> None:
        """Load the UPET calculator implementation."""
        if self._calc is not None:
            return

        if self.model_path is not None:
            validate_local_checkpoint_path(self.model_path, must_exist=False, allow_absolute=True)
        with load_backend_calculator(
            "pet",
            self.pet_model,
            self.model_path,
            self.device,
            show_model_info=False,
        ):
            deps.require("torch", purpose="PET backend")
            deps.require(BACKEND_PET, purpose="PET backend")

            try:
                from upet.ase import UPETCalculator
            except ImportError:
                from upet.calculator import UPETCalculator

            device = self.device
            if self.model_path is not None:
                self._calc = UPETCalculator(checkpoint_path=self.model_path, device=device)
            else:
                self._calc = UPETCalculator(
                    model=self.pet_model,
                    version=self.pet_version,
                    device=device,
                )

    def _load_exported_atomistic_model(self) -> Any:
        """Load the unscripted UPET AtomisticModel shared by Hessian and TorchSim."""
        if self._exported_atomistic_model is not None:
            return self._exported_atomistic_model

        from upet._models import _get_upet_exported_atomistic_model

        resolved_path = (
            validate_local_checkpoint_path(self.model_path, must_exist=True, allow_absolute=True)
            if self.model_path is not None
            else None
        )
        with quiet_backend_loading(
            "pet",
            self.pet_model,
            resolved_path,
            self.device,
            show_model_info=False,
        ):
            if resolved_path is not None:
                model = _get_upet_exported_atomistic_model(checkpoint_path=resolved_path)
            else:
                if "-" not in self.pet_model:
                    msg = (
                        f"Cannot infer PET model family and size from '{self.pet_model}' "
                        "(expected '<family>-<size>', e.g. 'pet-mad-s')."
                    )
                    raise ValueError(msg)
                base_model, size = self.pet_model.rsplit("-", 1)
                if not base_model or not size:
                    msg = f"Invalid PET model identifier '{self.pet_model}'"
                    raise ValueError(msg)
                model = _get_upet_exported_atomistic_model(
                    model=base_model,
                    size=size,
                    version=self.pet_version,
                )

            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self._exported_atomistic_model = model.eval()
        return self._exported_atomistic_model

    def _ensure_hessian_calculator(self) -> Any:
        """Load an unscripted model; TorchScripted ASE path cannot second-differentiate."""
        if self._hessian_calc is not None:
            return self._hessian_calc

        from metatomic_ase import MetatomicCalculator

        model = self._load_exported_atomistic_model()
        self._hessian_calc = MetatomicCalculator(
            model,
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

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate properties using the UPET calculator."""
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)

        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)
        calc = self._require_calc()
        ef_props = [p for p in props if p != "hessian"]
        if ef_props:
            calc.calculate(target, ef_props, changes)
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
        self._prepare_atoms_charge_spin(target)
        return super().get_potential_energy(target, force_consistent)

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces as a numpy array (required by HessianCalculator protocol)."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)
        forces = super().get_forces(target)
        if forces is None:
            raise RuntimeError("PET calculator did not return forces")
        return np.asarray(forces, dtype=np.float64)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return the analytical Hessian (3N x 3N) in eV/Å²."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)

        try:
            hessian = self._compute_analytical_hessian(target)
        except (ImportError, *CALCULATION_ERRORS) as exc:
            logger.warning(
                "PET analytical Hessian failed (%s); falling back to finite differences.",
                exc,
            )
            hessian = self._hessian_via_finite_differences()
            self.atoms = target

        return self._finalize_hessian(hessian)

    def _compute_analytical_hessian(self, atoms: Atoms) -> np.ndarray:
        import torch
        from metatomic.torch import ModelEvaluationOptions, System
        from metatomic_ase._calculator import _ase_to_torch_data, _get_ase_input

        hessian_calc = self._ensure_hessian_calculator()
        types, positions, cell, pbc = _ase_to_torch_data(
            atoms=atoms,
            dtype=hessian_calc._dtype,
            device=hessian_calc._device,
        )
        positions = positions.clone().detach().requires_grad_(True)
        system = System(types, positions, cell, pbc)
        input_system = hessian_calc._nl_calculators.compute(systems=[system])[0]

        for name, option in hessian_calc._model.requested_inputs(use_new_names=True).items():
            input_system.add_data(
                name,
                _get_ase_input(
                    atoms,
                    name,
                    option,
                    dtype=hessian_calc._dtype,
                    device=hessian_calc._device,
                ),
            )

        outputs = hessian_calc._ase_properties_to_metatensor_outputs(
            properties=["energy"],
            calculate_forces=False,
            calculate_stress=False,
            calculate_stresses=False,
        )
        with _math_attention_context():
            predictions = hessian_calc._model(
                systems=[input_system],
                options=ModelEvaluationOptions(length_unit="angstrom", outputs=outputs),
                check_consistency=False,
            )
            energy = predictions[hessian_calc._energy_key].block().values.sum()
            if energy.grad_fn is None:
                msg = "PET energy has no autograd graph; cannot form an analytical Hessian"
                raise RuntimeError(msg)

            forces = -torch.autograd.grad(energy, positions, create_graph=True, retain_graph=True)[
                0
            ]
            rows = autograd_hessian_rows_from_forces(forces, positions)
        hessian_np = np.asarray(torch.stack(rows).detach().cpu().numpy(), dtype=np.float64)
        return symmetrize_hessian(hessian_np)

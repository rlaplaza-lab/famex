"""PET (UPET) Machine Learning Potential integration for ASE.

This module implements integration with lab-cosmo's UPET universal interatomic
potentials based on the Point Edge Transformer architecture.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_PET, DEFAULT_PET_MODEL
from famex.backends.dependencies import deps
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import autograd_hessian_rows_from_forces, symmetrize_hessian
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading
from famex.utils.path_security import PathSecurityError, has_unsafe_components

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ase import Atoms

logger = get_famex_logger(__name__)


@contextmanager
def _math_attention_context() -> Iterator[None]:
    """Force math SDPA so CUDA second-order autograd can run.

    Efficient/flash SDPA kernels do not implement higher-order backward.
    Requires torch (same as PET calculator load).
    """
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
    """ASE Calculator interface for UPET neural network potentials.

    Wraps UPET's ``UPETCalculator`` for universal materials and molecular
    modeling with PET-MAD, PET-OAM, PET-OMat, and related model families.
    """

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        model_path: str | None = None,
        version: str = "latest",
        **kwargs: Any,
    ) -> None:
        """Initialize PET potential calculator.

        Parameters
        ----------
        model_name : str, optional
            UPET model identifier (e.g. ``pet-mad-s``, ``pet-oam-xl``).
            An optional version suffix is supported: ``pet-mad-s@1.5.0``.
        device : str, optional
            Device for computations (``cpu``, ``cuda``). Auto-detected if None.
        model_path : str, optional
            Path to a local UPET checkpoint file. When set, ``model_name`` and
            ``version`` are ignored by UPET (parsed from filename).
        version : str, default "latest"
            UPET model version. Overridden by ``@`` suffix in ``model_name``.
        **kwargs
            Additional arguments passed to BasePotential.
        """
        self._calc: Any | None = None
        self._hessian_calc: Any | None = None
        self._exported_atomistic_model: Any | None = None
        self._init_torchsim_batch_state()
        if model_path is not None and has_unsafe_components(model_path):
            raise PathSecurityError(f"Unsafe PET model path detected: {model_path}")
        self.model_path = model_path

        parsed_model, parsed_version = parse_pet_model_name(model_name)
        if model_name is not None and "@" in model_name:
            version = parsed_version
        if has_unsafe_components(parsed_model):
            raise PathSecurityError(f"Unsafe PET model name/path detected: {parsed_model}")
        self.pet_model = parsed_model
        self.pet_version = version
        # A checkpoint path passed as model_name loads locally and skips the
        # Hugging Face repository listing that UPET otherwise does on startup.
        if self.model_path is None and Path(self.pet_model).is_file():
            self.model_path = self.pet_model

        super().__init__(
            backend=BACKEND_PET,
            model_name=model_name or DEFAULT_PET_MODEL,
            device=device,
            **kwargs,
        )

    def _load_calculator(self) -> None:
        """Load the UPET calculator implementation."""
        if self._calc is not None:
            return

        with load_backend_calculator(
            "pet",
            self.pet_model,
            self.model_path,
            self.device,
            show_model_info=False,
        ):
            deps.require("torch", purpose="PET backend")
            deps.require(BACKEND_PET, purpose="PET backend")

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

        with quiet_backend_loading(
            "pet",
            self.pet_model,
            self.model_path,
            self.device,
            show_model_info=False,
        ):
            if self.model_path is not None:
                model = _get_upet_exported_atomistic_model(checkpoint_path=self.model_path)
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
        calc = self._require_calc()
        calc.calculate(target, props, changes)
        self._record_results(target, **calc.results)

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces as a numpy array (required by HessianCalculator protocol)."""
        forces = super().get_forces(atoms)
        if forces is None:
            raise RuntimeError("PET calculator did not return forces")
        return forces

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return the analytical Hessian (3N x 3N) in eV/Å².

        Uses double-backward through an unscripted PET model under math SDPA.
        Falls back to finite differences if analytical autograd fails (same
        pattern as UMA).
        """
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()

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
        # Math SDPA must wrap the forward: the attention op is chosen then.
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

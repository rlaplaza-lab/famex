"""UMA Machine Learning Potential integration for ASE."""

from __future__ import annotations

import gc
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from ase.calculators.calculator import all_changes

from famex.backends.constants import (
    BACKEND_UMA,
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    format_install_command,
)
from famex.backends.dependencies import deps
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.hessian_ops import coerce_square_hessian_shape, symmetrize_hessian
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

logger = get_famex_logger(__name__)

_DFTD3_FUNCTIONALS = frozenset({"r2scan", "pbe"})


class UMAPotential(TorchSimBatchMixin, BasePotential):
    """ASE calculator for UMA (Universal Model for Atoms) via fairchem-core."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str = DEFAULT_UMA_MODEL,
        device: str | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
        needs_hessian: bool = False,
        task_name: str = DEFAULT_UMA_TASK,
        dftd3_functional: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.predictor: Any = None
        self._calc: Any = None
        self._fairchem_calc: Any = None
        self._init_torchsim_batch_state()
        self.default_charge = default_charge
        self.default_spin = default_spin
        self.needs_hessian = needs_hessian
        self._hessian_capable = False
        self.task_name = str(task_name or DEFAULT_UMA_TASK).lower()
        self.dftd3_functional = self._normalize_dftd3_functional(dftd3_functional)

        super().__init__(model_name=model_name, device=device, backend=BACKEND_UMA, **kwargs)

    @staticmethod
    def _normalize_dftd3_functional(dftd3_functional: str | None) -> str | None:
        if dftd3_functional is None:
            return None
        functional = str(dftd3_functional).strip().lower()
        if functional not in _DFTD3_FUNCTIONALS:
            raise ValueError(
                f"Unsupported dftd3_functional={dftd3_functional!r}. "
                f"Valid options: {sorted(_DFTD3_FUNCTIONALS)}"
            )
        return functional

    def _effective_default_spin(self) -> int:
        """Spin default for the active task; non-omol FairChem heads expect 0."""
        if self.task_name == DEFAULT_UMA_TASK or self.default_spin != 1:
            return self.default_spin
        return 0

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> None:
        spin = self._effective_default_spin()
        if (
            self.task_name != DEFAULT_UMA_TASK
            and self.default_spin == 1
            and "spin" not in atoms.info
        ):
            warnings.warn(
                f"UMA task_name={self.task_name!r} typically expects spin=0; "
                "overriding FAMEX molecular default spin=1. Pass default_spin=0 "
                "explicitly for materials/catalysis heads.",
                UserWarning,
                stacklevel=3,
            )
        self._set_atoms_charge_spin(atoms, self.default_charge, spin)

    def _set_model_precision(self, precision: str = "float32") -> None:
        if self.predictor is None:
            return
        if not hasattr(self.predictor, "model"):
            return
        model = self.predictor.model
        if precision == "float32" and hasattr(model, "float"):
            model.float()
        elif precision == "double" and hasattr(model, "double"):
            model.double()

    def _inference_settings_for_load(self, *, hessian_capable: bool) -> Any:
        """Return fairchem InferenceSettings, or "default" for force-only loads."""
        InferenceSettings = deps.get("fairchem_inference_settings")
        if hessian_capable and not InferenceSettings:
            raise RuntimeError(
                "fairchem InferenceSettings required for needs_hessian=True; "
                f"install/upgrade fairchem-core ({format_install_command(BACKEND_UMA)})"
            )
        if not InferenceSettings:
            return "default"
        if hessian_capable:
            # hessian_vmap=True peaks far above 16 GB for ~80-atom omol systems;
            # the loop path is slower but fits consumer GPUs.
            return InferenceSettings(
                compile=False,
                merge_mole=False,
                execution_mode="general",
                predict_untrained_hessian={self.task_name},
                hessian_vmap=False,
                activation_checkpointing=True,
                tf32=False,
            )
        return "default"

    def _wrap_dftd3(self, fairchem_calc: Any) -> Any:
        if self.dftd3_functional is None:
            return fairchem_calc
        DFTD3Calculator = deps.get("fairchem_dftd3_calculator")
        if not DFTD3Calculator:
            raise RuntimeError(
                f"DFTD3Calculator is unavailable. Install with: {format_install_command(BACKEND_UMA)}"
            )
        device_param = "cuda" if self.device == "cuda" else "cpu"
        return DFTD3Calculator(
            fairchem_calc,
            functional=self.dftd3_functional,
            device=device_param,
        )

    def _load_calculator(self) -> None:
        if getattr(self, "_calc", None) is not None:
            return

        with load_backend_calculator(
            "UMA",
            self.model_name,
            None,
            self.device,
            show_model_info=False,
        ):
            if not deps.has("fairchem"):
                msg = (
                    f"fairchem-core is required for UMA potentials. "
                    f"Install with: {format_install_command(BACKEND_UMA)}"
                )
                raise ImportError(msg)

            pretrained_mlip = deps.get("fairchem_pretrained_mlip")
            fairchem_calculator = deps.get("fairchem_calculator")
            if not pretrained_mlip or not fairchem_calculator:
                raise RuntimeError("FairChem v2 components not available")

            model_name = self.model_name or DEFAULT_UMA_MODEL
            device_param = "cuda" if self.device == "cuda" else "cpu"
            settings = self._inference_settings_for_load(
                hessian_capable=self.needs_hessian,
            )
            self.predictor = pretrained_mlip.get_predict_unit(
                model_name, inference_settings=settings, device=device_param
            )
            self._set_model_precision("float32")
            self._fairchem_calc = fairchem_calculator(self.predictor, task_name=self.task_name)
            self._calc = self._wrap_dftd3(self._fairchem_calc)
            self._hessian_capable = self.needs_hessian

    def _ensure_uma_calc(self) -> Any:
        if self._calc is None:
            self._load_calculator()
        if self._calc is None:
            msg = "Failed to load UMA calculator"
            logger.error("%s", msg)
            raise RuntimeError(msg)
        return self._calc

    def _ensure_fairchem_calc(self) -> Any:
        self._ensure_uma_calc()
        if self._fairchem_calc is None:
            raise RuntimeError("FairChem calculator not loaded")
        return self._fairchem_calc

    def _reload_for_hessian(self) -> None:
        """Drop a compiled predictor and load Hessian-capable settings once."""
        logger.info(
            "Reloading UMA predictor without compile for analytical Hessian "
            "(execution_mode=general).",
        )
        self.predictor = None
        self._calc = None
        self._fairchem_calc = None
        self.needs_hessian = True
        self._hessian_capable = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._load_calculator()

    def _ensure_hessian_capable(self) -> None:
        self._ensure_uma_calc()
        if not self._hessian_capable:
            self._reload_for_hessian()
        if not self._hessian_capable or self._calc is None:
            raise RuntimeError("Failed to reload UMA calculator for analytical Hessian")

    def _torchsim_batch_allowed(self) -> bool:
        # FairChemModel has no DFT-D3 path; keep serial ASE+D3 evaluation.
        return self.dftd3_functional is None

    def _prepare_batch_atoms(self, atoms_list: Sequence[Atoms]) -> None:
        for atoms in atoms_list:
            self._prepare_atoms_charge_spin(atoms)

    def _build_torchsim_model(self) -> Any:
        from torch_sim.models.fairchem import FairChemModel

        # TorchSim stubs mark ModelInterface.forward abstract; runtime FairChemModel is concrete.
        model_cls: Any = FairChemModel
        return model_cls(
            model=self.model_name or DEFAULT_UMA_MODEL,
            device=torch.device(self.device),
            dtype=torch.float32,
            compute_stress=False,
            task_name=self.task_name,
        )

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        if atoms is None:
            raise ValueError("atoms cannot be None")
        super().calculate(atoms, properties, system_changes)

        self._prepare_atoms_charge_spin(atoms)
        calc = self._ensure_uma_calc()

        try:
            calc.calculate(atoms, properties, system_changes)
        except RuntimeError as exc:
            message = str(exc)
            if "expected scalar type Double but found Float" in message:
                self._set_model_precision("double")
                calc.calculate(atoms, properties, system_changes)
            elif "mat1 and mat2 must have the same dtype, but got Double and Float" in message:
                self._set_model_precision("float32")
                calc.calculate(atoms, properties, system_changes)
            else:
                logger.exception("Unexpected error during UMA calculation")
                raise

        if properties is not None:
            if "energy" in properties:
                self.results["energy"] = calc.results["energy"]
            if "forces" in properties:
                self.results["forces"] = calc.results["forces"]

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces as a numpy array (required by HessianCalculator protocol)."""
        forces = super().get_forces(atoms)
        if forces is None:
            raise RuntimeError("UMA calculator did not return forces")
        return forces

    def get_hessian(
        self,
        atoms: Atoms | None = None,
        method: str = "auto",
        symmetrize: bool = True,
    ) -> np.ndarray:
        """Return the analytical Hessian (3N x 3N) in eV/Å².

        Uses fairchem's Hessian task (``method='auto'``). Reloads once without
        compile if needed. With DFT-D3, analytical Hessian omits D3 second
        derivatives. Older local autograd method names are rejected.
        """
        if atoms is not None:
            self.atoms = atoms

        if self.atoms is None:
            raise ValueError("atoms cannot be None")
        if method != "auto":
            raise ValueError(
                f"Unsupported UMA Hessian method={method!r}. "
                "Only method='auto' (FairChem Hessian task) is supported; "
                "legacy autograd paths (vmap/double_backward/fairchem*) were removed."
            )
        self._prepare_atoms_charge_spin(self.atoms)

        try:
            self._ensure_hessian_capable()
            hessian_np = self._hessian_via_fairchem_task()
            return self._finalize_hessian(hessian_np, symmetrize=symmetrize)
        except ImportError as exc:
            raise ImportError(
                f"PyTorch is required for analytical Hessian calculation. Install PyTorch: {exc}"
            ) from exc

    def _finalize_hessian(self, hessian_np: np.ndarray, *, symmetrize: bool) -> np.ndarray:
        if self.atoms is None:
            raise ValueError("atoms cannot be None")
        n_atoms = len(self.atoms)
        hessian_np = coerce_square_hessian_shape(hessian_np, n_atoms)

        if symmetrize:
            asymmetry = np.abs(hessian_np - hessian_np.T)
            max_asymmetry = float(np.max(asymmetry))
            # ML analytical Hessians are typically noisy at ~1e-5; only warn when
            # asymmetry is large enough to suggest a real problem.
            if max_asymmetry > 1e-3:
                warnings.warn(
                    f"Hessian asymmetry detected (max deviation: {max_asymmetry:.2e}). "
                    "Symmetrization will be applied.",
                    UserWarning,
                    stacklevel=3,
                )
            hessian_np = symmetrize_hessian(hessian_np)

        hessian_np = np.asarray(hessian_np, dtype=np.float64)
        self.results["hessian"] = hessian_np
        return hessian_np

    def _hessian_via_fairchem_task(self) -> np.ndarray:
        # Unwrapped FairChem calc: DFTD3Calculator does not expose hessian.
        calc = self._ensure_fairchem_calc()
        if self.atoms is None:
            raise ValueError("atoms cannot be None")
        calc.calculate(self.atoms, ["energy", "forces", "hessian"], all_changes)
        if "hessian" not in calc.results:
            raise RuntimeError("FairChem calculator did not return a Hessian")
        hessian = np.asarray(calc.results["hessian"], dtype=np.float64)
        if "energy" in calc.results:
            self.results["energy"] = calc.results["energy"]
        if "forces" in calc.results:
            self.results["forces"] = calc.results["forces"]
        return hessian

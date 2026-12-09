"""UMA Machine Learning Potential integration for ASE."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes

from famex.analysis.physics_constants import DEFAULT_SYMMETRY_TOLERANCE
from famex.backends.cache import evict_cached_calculator
from famex.backends.constants import (
    BACKEND_UMA,
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    format_install_command,
)
from famex.backends.dependencies import deps
from famex.core.charge_spin import ensure_atoms_charge_spin
from famex.core.exceptions import DependencyError, FAMEXError
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin, calculate_batch_via_torchsim
from famex.utils.hessian_ops import coerce_square_hessian_shape
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = get_famex_logger(__name__)

_DFTD3_FUNCTIONALS = frozenset({"r2scan", "pbe"})


def _atoms_for_fairchem(target: Atoms) -> Atoms:
    """Return a clean Atoms copy with scalar charge/spin only in ``info``.

    ``FAIRChemCalculator.check_state`` compares ``atoms.info`` with ``!=``,
    which raises ``ValueError`` when ``atoms.info`` contains NumPy arrays
    (e.g. ``bonds`` from ``extxyz`` or ``embed_smiles``).
    """
    clean = Atoms(
        numbers=target.get_atomic_numbers(),
        positions=target.get_positions(),
        cell=target.cell.copy(),
        pbc=target.pbc.copy(),
    )
    if target.has("masses"):
        clean.set_masses(target.get_masses())
    if target.constraints:
        clean.set_constraint(list(target.constraints))
    info = getattr(target, "info", None) or {}
    if "charge" in info and info["charge"] is not None:
        clean.info["charge"] = int(info["charge"])
    if "spin" in info and info["spin"] is not None:
        clean.info["spin"] = int(info["spin"])
    return clean


class UMAPotential(TorchSimBatchMixin, BasePotential):
    """ASE calculator for UMA (Universal Model for Atoms) via fairchem-core."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str = DEFAULT_UMA_MODEL,
        device: str | None = None,
        charge: int | None = None,
        mult: int | None = None,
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
        self.charge = charge
        self.mult = mult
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
        default_spin = self._effective_default_spin()
        info = getattr(atoms, "info", None) or {}
        has_spin_key = "spin" in info and info.get("spin") is not None
        has_mult_key = "mult" in info and info.get("mult") is not None
        if (
            self.mult is None
            and self.task_name != DEFAULT_UMA_TASK
            and self.default_spin == 1
            and not has_spin_key
            and not has_mult_key
        ):
            logger.warning(
                "UMA task_name=%r typically expects spin=0; "
                "overriding FAMEX molecular default spin=1. Pass default_spin=0 "
                "explicitly for materials/catalysis heads.",
                self.task_name,
            )
        charge = self.default_charge if self.charge is None else int(self.charge)
        if self.mult is not None:
            spin = int(self.mult)
        elif not has_spin_key and has_mult_key:
            spin = int(info["mult"])
        else:
            spin = default_spin
        overwrite_charge = self.charge is not None
        overwrite_spin = self.mult is not None
        if overwrite_charge and overwrite_spin:
            ensure_atoms_charge_spin(atoms, charge, spin, overwrite=True)
        else:
            self._set_atoms_charge_spin(atoms, charge, spin)
            if overwrite_charge:
                atoms.info["charge"] = charge
            if overwrite_spin:
                atoms.info["spin"] = spin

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
        device_param = "cuda" if str(self.device).lower().startswith("cuda") else "cpu"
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
            deps.require(BACKEND_UMA, purpose="UMA potentials")

            pretrained_mlip = deps.get("fairchem_pretrained_mlip")
            fairchem_calculator = deps.get("fairchem_calculator")
            if not pretrained_mlip or not fairchem_calculator:
                raise RuntimeError("FairChem v2 components not available")

            model_name = self.model_name or DEFAULT_UMA_MODEL
            device_param = "cuda" if str(self.device).lower().startswith("cuda") else "cpu"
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

    def _ensure_fairchem_calc(self) -> Any:
        self._require_calc()
        if self._fairchem_calc is None:
            raise RuntimeError("FairChem calculator not loaded")
        return self._fairchem_calc

    def _reload_for_hessian(self) -> None:
        """Drop a compiled predictor and load Hessian-capable settings once."""
        logger.info(
            "Reloading UMA predictor without compile for analytical Hessian "
            "(execution_mode=general).",
        )
        # Evict from the global calculator cache so callers requesting a compiled
        # (needs_hessian=False) UMA calculator do not receive this mutated instance.
        evict_cached_calculator(self)
        self.predictor = None
        self._calc = None
        self._fairchem_calc = None
        self._torchsim_model = None
        self._torchsim_probe_failed = False
        self._supports_batch_evaluation = False
        self.needs_hessian = True
        self._hessian_capable = False
        gc.collect()
        torch_mod = deps.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        self._load_calculator()

    def _ensure_hessian_capable(self) -> None:
        self._require_calc()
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

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        atoms = list(atoms_list)
        self._prepare_batch_atoms(atoms)
        clean_atoms = [_atoms_for_fairchem(a) for a in atoms]
        return calculate_batch_via_torchsim(self, clean_atoms, properties)

    def _build_torchsim_model(self) -> Any:
        import torch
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

    def _run_with_dtype_fallback(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except RuntimeError as exc:
            message = str(exc)
            if "expected scalar type Double but found Float" in message:
                self._set_model_precision("double")
                return fn()
            if "mat1 and mat2 must have the same dtype, but got Double and Float" in message:
                self._set_model_precision("float32")
                return fn()
            logger.debug("Unexpected error during UMA calculation", exc_info=True)
            raise

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)
        target = self._require_atoms()

        self._prepare_atoms_charge_spin(target)
        calc = self._require_calc()
        fairchem_atoms = _atoms_for_fairchem(target)

        self._run_with_dtype_fallback(lambda: calc.calculate(fairchem_atoms, props, changes))

        recorded: dict[str, Any] = {}
        if "energy" in props and "energy" in calc.results:
            recorded["energy"] = calc.results["energy"]
        if "forces" in props and "forces" in calc.results:
            recorded["forces"] = calc.results["forces"]
        self._record_results(target, **recorded)

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy with charge/spin setup and dtype fallback."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)
        calc = self._require_calc()
        fairchem_atoms = _atoms_for_fairchem(target)
        if hasattr(calc, "get_potential_energy"):
            energy = float(
                self._run_with_dtype_fallback(
                    lambda: calc.get_potential_energy(fairchem_atoms, force_consistent)
                )
            )
            self._record_results(target, energy=energy)
            return energy
        self.calculate(target, properties=["energy"], system_changes=all_changes)
        return float(self.results["energy"])

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces as a numpy array (required by HessianCalculator protocol)."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)
        calc = self._require_calc()
        fairchem_atoms = _atoms_for_fairchem(target)
        if hasattr(calc, "get_forces"):
            forces = self._run_with_dtype_fallback(lambda: calc.get_forces(fairchem_atoms))
        else:
            self.calculate(target, properties=["forces"], system_changes=all_changes)
            forces = self.results.get("forces")
        if forces is None:
            raise RuntimeError("UMA calculator did not return forces")
        forces_arr = np.asarray(forces)
        self._record_results(target, forces=forces_arr)
        return forces_arr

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
        except FAMEXError:
            raise
        except ImportError as exc:
            raise DependencyError(
                "torch",
                "analytical Hessian calculation",
                format_install_command("torch"),
            ) from exc

    def _finalize_hessian(self, hessian_np: np.ndarray, *, symmetrize: bool = True) -> np.ndarray:
        if symmetrize and self.atoms is not None:
            shaped = coerce_square_hessian_shape(
                np.asarray(hessian_np, dtype=np.float64),
                len(self.atoms),
            )
            max_asymmetry = float(np.max(np.abs(shaped - shaped.T)))
            # Analytical ML Hessians are noisy near 1e-5; warn only for larger asymmetry.
            if max_asymmetry > DEFAULT_SYMMETRY_TOLERANCE:
                logger.warning(
                    "Hessian asymmetry detected (max deviation: %.2e). "
                    "Symmetrization will be applied.",
                    max_asymmetry,
                )
            return super()._finalize_hessian(shaped, symmetrize=symmetrize)
        return super()._finalize_hessian(hessian_np, symmetrize=symmetrize)

    def _hessian_via_fairchem_task(self) -> np.ndarray:
        # Unwrapped FairChem calc: DFTD3Calculator does not expose hessian.
        calc = self._ensure_fairchem_calc()
        if self.atoms is None:
            raise ValueError("atoms cannot be None")
        target = self.atoms
        fairchem_atoms = _atoms_for_fairchem(target)
        calc.calculate(fairchem_atoms, ["energy", "forces", "hessian"], all_changes)
        if "hessian" not in calc.results:
            raise RuntimeError("FairChem calculator did not return a Hessian")
        hessian = np.asarray(calc.results["hessian"], dtype=np.float64)
        if self.dftd3_functional is None:
            recorded: dict[str, Any] = {}
            if "energy" in calc.results:
                recorded["energy"] = calc.results["energy"]
            if "forces" in calc.results:
                recorded["forces"] = calc.results["forces"]
            if recorded:
                self._record_results(target, **recorded)
        return hessian

"""UMA Machine Learning Potential integration for ASE."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from famex.analysis.hessian import HessianCalculator
from famex.analysis.physics_constants import (
    DEFAULT_FD_HESSIAN_DELTA,
    HESSIAN_ASYMMETRY_WARN_THRESHOLD,
)
from famex.analysis.utils import CalculatorProtocol
from famex.backends.constants import (
    BACKEND_UMA,
    DEFAULT_MULTIPLICITY,
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
)
from famex.backends.dependencies import deps
from famex.backends.model_names import normalize_uma_dftd3_functional
from famex.core.charge_spin import (
    effective_uma_default_spin,
    extract_charge_spin_from_atoms,
    normalize_uma_task_name,
    validate_atoms_info_charge_spin,
)
from famex.potentials._load_utils import run_with_oom_release
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin, torchsim_force_stress_kwargs
from famex.utils.device import is_cuda_device, torch_cuda_device_context
from famex.utils.hessian_ops import coerce_square_hessian_shape, max_hessian_asymmetry
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_non_periodic

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = get_famex_logger(__name__)
__all__ = ["UMAPotential"]


class _ZeroASECalculator(Calculator):
    """Zero-energy/force ASE calculator used to isolate D3 dispersion forces for FD Hessians."""

    implemented_properties = ["energy", "forces"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        super().calculate(
            atoms,
            properties or self.implemented_properties,
            all_changes if system_changes is None else system_changes,
        )
        n_atoms = len(self.atoms) if self.atoms is not None else 0
        self.results = {"energy": 0.0, "forces": np.zeros((n_atoms, 3), dtype=np.float64)}


def _atoms_for_fairchem(
    target: Atoms,
    *,
    charge_override: int | None = None,
    spin_override: int | None = None,
    copy_constraints: bool = True,
) -> Atoms:
    """Return a clean Atoms copy with scalar charge/spin only in ``info``."""
    require_non_periodic(target, "UMAPotential")
    validate_atoms_info_charge_spin(target)
    clean = Atoms(
        numbers=target.get_atomic_numbers(),
        positions=target.get_positions(),
        pbc=False,
    )
    if target.has("masses"):
        clean.set_masses(target.get_masses())
    if copy_constraints and target.constraints:
        clean.set_constraint(list(target.constraints))
    raw_c, raw_s, c_pres, s_pres = extract_charge_spin_from_atoms(
        target,
        include_comment=True,
        return_presence=True,
    )
    for key, override, raw, present in (
        ("charge", charge_override, raw_c, c_pres),
        ("spin", spin_override, raw_s, s_pres),
    ):
        val = int(override) if override is not None else (int(raw) if present else None)
        if val is not None:
            clean.info[key] = val
    return clean


class UMAPotential(TorchSimBatchMixin, BasePotential):
    """ASE calculator for UMA (Universal Model for Atoms) via fairchem-core."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_UMA
    _default_model_name = DEFAULT_UMA_MODEL
    _use_delegated_calculate = True
    _calculate_hessian_first = True
    _torchsim_wrapper_module = "torch_sim.models.fairchem"
    _extra_calc_attrs = ("_fairchem_calc", "_d3_only_calc")
    _reload_clear_attrs = ("predictor",)

    def __init__(
        self,
        model_name: str = DEFAULT_UMA_MODEL,
        needs_hessian: bool = False,
        task_name: str = DEFAULT_UMA_TASK,
        dftd3_functional: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.predictor: Any = None
        self._fairchem_calc: Any = None
        self._d3_only_calc: Any = None
        self._results_hessian_symmetrized: bool | None = None
        self.needs_hessian = needs_hessian
        self._hessian_capable = False
        self.task_name = normalize_uma_task_name(task_name)
        self.dftd3_functional = normalize_uma_dftd3_functional(dftd3_functional)

        super().__init__(model_name=model_name, **kwargs)

    def _release_for_reload(self) -> None:
        self._hessian_capable = False
        super()._release_for_reload()

    def _reset_backend_calculators(self) -> None:
        self._results_hessian_symmetrized = None
        super()._reset_backend_calculators()

    def _cuda_device_context(self) -> contextlib.AbstractContextManager[Any]:
        return torch_cuda_device_context(str(self.device))

    def _batch_device_context(self) -> Any:
        return self._cuda_device_context()

    def _sanitize_batch_atoms(self, atoms_list: Sequence[Atoms]) -> list[Atoms]:
        return [
            _atoms_for_fairchem(a, charge_override=self.charge, spin_override=self.mult)
            for a in atoms_list
        ]

    def _effective_default_spin(self) -> int:
        return effective_uma_default_spin(self.task_name, self.default_spin)

    def _allow_zero_spin(self) -> bool:
        return self.task_name != DEFAULT_UMA_TASK

    def _charge_spin_task_label(self) -> str | None:
        return self.task_name

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> tuple[int, int]:
        charge, mult, c_pres, s_pres = self._resolve_charge_mult_with_presence(atoms)
        if (
            not s_pres
            and self.mult is None
            and self.task_name != DEFAULT_UMA_TASK
            and self.default_spin == DEFAULT_MULTIPLICITY
        ):
            self._warn_once(
                "non_omol_spin",
                "UMA task_name=%r typically expects spin=0; "
                "overriding FAMEX molecular default spin=1. Pass default_spin=0 "
                "explicitly for materials/catalysis heads.",
                self.task_name,
            )
        return self._sync_prepared_charge_spin(
            atoms, charge, mult, charge_present=c_pres, spin_present=s_pres
        )

    def _set_model_precision(self, precision: str = "float32") -> None:
        model = getattr(self.predictor, "model", None)
        if model is None:
            return
        if precision == "float32" and hasattr(model, "float"):
            model.float()
            self._torchsim_model = None
        elif precision == "double" and hasattr(model, "double"):
            model.double()
            self._torchsim_model = None

    def _inference_settings_for_load(self, *, hessian_capable: bool) -> Any:
        inference_settings_cls = deps.require(
            "fairchem_inference_settings",
            purpose="UMA analytical Hessians" if hessian_capable else "UMA potentials",
        )
        if not hessian_capable:
            # Matches FairChem's single_point/batch FP32 preset across fairchem-core 2.27+.
            return inference_settings_cls(
                tf32=False,
                activation_checkpointing=True,
                merge_mole=False,
                compile=False,
                external_graph_gen=False,
                internal_graph_gen_version=2,
            )
        return inference_settings_cls(
            compile=False,
            merge_mole=False,
            execution_mode="general",
            predict_untrained_hessian={self.task_name},
            hessian_vmap=False,
            activation_checkpointing=True,
            tf32=False,
        )

    def _wrap_dftd3(self, fairchem_calc: Any) -> Any:
        if self.dftd3_functional is None:
            return fairchem_calc
        dftd3_cls = deps.require("fairchem_dftd3_calculator", purpose="UMA DFT-D3 dispersion")
        device_param = "cuda" if is_cuda_device(self.device) else "cpu"
        with self._cuda_device_context():
            return dftd3_cls(fairchem_calc, functional=self.dftd3_functional, device=device_param)

    def _d3_dispersion_hessian(self, target: Atoms) -> np.ndarray | None:
        if self.dftd3_functional is None:
            return None
        if self._d3_only_calc is None:
            self._d3_only_calc = self._wrap_dftd3(_ZeroASECalculator())
        d3_calc = self._d3_only_calc
        clean = _atoms_for_fairchem(target, copy_constraints=False)

        def _run_d3_fd() -> np.ndarray:
            with self._cuda_device_context():
                return np.asarray(
                    HessianCalculator(
                        clean,
                        cast(CalculatorProtocol, d3_calc),
                        delta=DEFAULT_FD_HESSIAN_DELTA,
                        verbose=0,
                    ).calculate_numerical_hessian(),
                    dtype=np.float64,
                )

        res, _, exc = run_with_oom_release(
            _run_d3_fd, caught=(RuntimeError, TypeError, ValueError, AttributeError)
        )
        if exc is not None or res is None:
            logger.warning("Standalone D3 FD Hessian failed: %s", exc)
            raise RuntimeError(
                f"DFT-D3 dispersion Hessian failed for functional {self.dftd3_functional!r}: {exc}"
            ) from exc
        return res

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        with self._load_context():
            deps.require(BACKEND_UMA, purpose="UMA potentials")
            pretrained_mlip = deps.require("fairchem_pretrained_mlip", purpose="UMA potentials")
            fairchem_calculator = deps.require("fairchem_calculator", purpose="UMA potentials")

            model_name = self.model_name or DEFAULT_UMA_MODEL
            device_param = "cuda" if is_cuda_device(self.device) else "cpu"
            settings = self._inference_settings_for_load(hessian_capable=self.needs_hessian)
            with self._cuda_device_context():
                try:
                    self.predictor = pretrained_mlip.get_predict_unit(
                        model_name, inference_settings=settings, device=device_param
                    )
                    self._set_model_precision("float32")
                    self._fairchem_calc = fairchem_calculator(
                        self.predictor, task_name=self.task_name
                    )
                    self._calc = self._wrap_dftd3(self._fairchem_calc)
                except BaseException:
                    if self._calc is None:
                        self.predictor = None
                        self._fairchem_calc = None
                    raise
            self._hessian_capable = self.needs_hessian

    def _ensure_hessian_capable(self) -> None:
        if self._calc is not None and self._hessian_capable:
            return
        needs_reload = self._calc is not None
        if needs_reload:
            logger.info("Reloading UMA predictor for analytical Hessian (execution_mode=general).")
        self._upgrade_for_hessian(attr_updates={"needs_hessian": True}, needs_reload=needs_reload)

    def _torchsim_batch_allowed(self) -> bool:
        return self.dftd3_functional is None

    def _build_torchsim_model(self) -> Any:
        import torch
        from torch_sim.models.fairchem import FairChemModel

        self._require_calc()
        if self.predictor is None:
            raise RuntimeError("UMA predictor is not loaded; cannot build TorchSim model")
        model_dtype = torch.float32
        predictor_model = getattr(self.predictor, "model", None)
        if predictor_model is not None and callable(getattr(predictor_model, "parameters", None)):
            first_param = next(predictor_model.parameters(), None)
            if first_param is not None and getattr(first_param, "dtype", None) in (
                torch.float32,
                torch.float64,
            ):
                model_dtype = first_param.dtype
        with self._cuda_device_context():
            return FairChemModel(
                model=self.predictor,
                device=torch.device(self.device),
                dtype=model_dtype,
                task_name=self.task_name,
                **torchsim_force_stress_kwargs(FairChemModel),
            )

    def _run_with_dtype_fallback(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except RuntimeError as exc:
            message = str(exc)
            if "expected scalar type Double but found Float" in message:
                self._set_model_precision("double")
                return fn()
            if (
                "mat1 and mat2 must have the same dtype, but got Double and Float" in message
                or "mat1 and mat2 must have the same dtype, but got Float and Double" in message
            ):
                self._set_model_precision("float32")
                return fn()
            raise

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        charge, mult = self._prepare_atoms_charge_spin(target)
        return _atoms_for_fairchem(target, charge_override=charge, spin_override=mult)

    def _clear_results_cache(self) -> None:
        super()._clear_results_cache()
        self._results_hessian_symmetrized = None

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        with self._cuda_device_context():
            return self._run_with_dtype_fallback(fn)

    def get_hessian(self, atoms: Atoms | None = None, symmetrize: bool = True) -> np.ndarray:
        """Return the Hessian (3N x 3N) in eV/Å², including D3 dispersion when enabled."""
        target, cached, _ = self._prepare_hessian_request(atoms)
        if cached is not None:
            if self._results_hessian_symmetrized == symmetrize:
                return cached
            if symmetrize and self._results_hessian_symmetrized is False:
                return self._finalize_hessian(cached, symmetrize=True)

        analytical_succeeded = False

        def _compute_uma_hessian() -> np.ndarray:
            nonlocal analytical_succeeded
            with self._cuda_device_context():
                self._ensure_hessian_capable()
                hessian_np = self._hessian_via_fairchem_task()
            analytical_succeeded = True
            return hessian_np

        hessian = self._compute_hessian_with_fd_fallback(
            target,
            _compute_uma_hessian,
            backend_label="UMA",
            finalize=False,
        )
        if analytical_succeeded and self.dftd3_functional is not None:
            hessian_sq = coerce_square_hessian_shape(hessian, len(target))
            d3_hess = self._d3_dispersion_hessian(target)
            if d3_hess is None or d3_hess.shape != hessian_sq.shape:
                raise RuntimeError(
                    f"DFT-D3 dispersion Hessian invalid for functional {self.dftd3_functional!r}"
                )
            hessian = hessian_sq + d3_hess
        return self._finalize_hessian(hessian, symmetrize=symmetrize)

    def _finalize_hessian(self, hessian_np: np.ndarray, *, symmetrize: bool = True) -> np.ndarray:
        if symmetrize and self.atoms is not None:
            hessian_np = coerce_square_hessian_shape(
                np.asarray(hessian_np, dtype=np.float64), len(self.atoms)
            )
            asym = max_hessian_asymmetry(hessian_np)
            if asym is not None and asym > HESSIAN_ASYMMETRY_WARN_THRESHOLD:
                logger.warning(
                    "Hessian asymmetry detected (max deviation: %.2e). "
                    "Symmetrization will be applied.",
                    asym,
                )
        finalized = super()._finalize_hessian(hessian_np, symmetrize=symmetrize)
        self._results_hessian_symmetrized = symmetrize
        return finalized

    def _hessian_via_fairchem_task(self) -> np.ndarray:
        self._require_calc()
        calc = self._fairchem_calc
        if calc is None:
            raise RuntimeError("FairChem calculator is not loaded; cannot compute Hessian")
        target = self._require_atoms()
        charge, mult = self._resolve_charge_mult(target)
        fairchem_atoms = _atoms_for_fairchem(target, charge_override=charge, spin_override=mult)
        self._run_with_dtype_fallback(
            lambda: calc.calculate(fairchem_atoms, ["energy", "forces", "hessian"], all_changes)
        )
        if "hessian" not in calc.results:
            raise RuntimeError("FairChem calculator did not return a Hessian")
        hessian = np.asarray(calc.results["hessian"], dtype=np.float64)
        if self.dftd3_functional is None:
            self._record_requested_results(target, calc.results, ("energy", "forces"))
        return hessian

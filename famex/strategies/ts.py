"""Local transition state optimization strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.optimizers.constants import DEFAULT_FMAX, DEFAULT_OPT_STEPS
from famex.strategies.helpers import (
    _run_local_optimization_common,
    _validate_ts_optimization_setup,
    build_optimizer_kwargs,
    finalize_ts_frequency_result,
    force_fd_frequency_kwargs,
    resolve_require_ts,
    supports_initial_hessian,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class LocalTSStrategy(BaseStrategy):
    """Local transition state optimization strategy."""

    metadata = StrategyMetadata(
        name="ts:local",
        target="ts",
        strategy="local",
        description="Local transition-state optimization (RFO preferred)",
        aliases=["ts", "local:ts", "local-ts"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        require_ts: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Atoms | list[Atoms] | bool | int | float | str]:
        run_extra = take_allowed_kwargs(kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context="ts:local")
        local_optimizer_name = run_extra.get("local_optimizer_name", "rfo")
        verbose = int(run_extra.get("verbose", getattr(self.explorer, "verbose", 1)))
        temperature = run_extra.get("temperature", STANDARD_TEMPERATURE_K)
        if cleanup_frequencies is None:
            cleanup_frequencies = bool(getattr(self.explorer, "cleanup_frequencies", False))

        require_ts = resolve_require_ts(require_ts, self.explorer)
        _validate_ts_optimization_setup(self.explorer.backend, local_optimizer_name)

        def post_ts_optimization_hook(opt: Any, atoms: Atoms, opt_kwargs: dict[str, Any]) -> None:
            if hasattr(opt, "hessian_calls"):
                logger.info(
                    "Hessian computed %s time(s) over %s steps (update_freq=%s)",
                    opt.hessian_calls,
                    StrategyUtils.get_step_count(opt),
                    opt_kwargs.get("hessian_update_freq", "default"),
                )

        def ts_validation_hook(results: list[Atoms]) -> list[dict[str, Any] | None]:
            return [
                cast(dict[str, Any], validate_ts_structure(atoms_copy, self.explorer))
                for atoms_copy in results
            ]

        def _prepare(name: str, explorer: Any) -> dict[str, Any]:
            opt_kwargs = build_optimizer_kwargs(name, explorer, target="ts")
            if (
                "initial_hessian" in run_extra
                and run_extra["initial_hessian"] is not None
                and supports_initial_hessian(name)
            ):
                opt_kwargs["initial_hessian"] = run_extra["initial_hessian"]
            return opt_kwargs

        has_post_freq = calculate_frequencies or cleanup_frequencies
        result = _run_local_optimization_common(
            strategy=self,
            atoms_list=atoms_list,
            fmax=fmax,
            steps=steps,
            local_optimizer_name=local_optimizer_name,
            verbose=verbose,
            calculate_frequencies=calculate_frequencies,
            temperature=temperature,
            prepare_optimizer_kwargs=_prepare,
            post_optimization_hook=post_ts_optimization_hook,
            validation_hook=(ts_validation_hook if validate_ts and not has_post_freq else None),
            prepare_frequency_kwargs=force_fd_frequency_kwargs(self.explorer),
            result_key_name="is_ts",
            log_prefix="Transition state",
            cleanup_frequencies=cleanup_frequencies,
            stationary_point_target="ts",
            prepare_cleanup_optimizer_kwargs=_prepare,
            record_history=bool(run_extra.get("record_history", False)),
            require_ts=require_ts,
        )

        optimized_atoms = result.get("optimized_atoms")
        if isinstance(optimized_atoms, list):
            raw_freqs = result.get("frequency_analysis")
            freq_list: list[dict[str, Any] | None] = (
                list(raw_freqs) if isinstance(raw_freqs, list) else [None] * len(optimized_atoms)
            )
            raw_vals = result.get("ts_validation")
            val_list: list[dict[str, Any] | None] = (
                list(raw_vals) if isinstance(raw_vals, list) else [None] * len(optimized_atoms)
            )
            raw_conv = result.get("converged")
            conv_list: list[bool] = (
                [bool(c) for c in raw_conv]
                if isinstance(raw_conv, list)
                else [bool(raw_conv)] * len(optimized_atoms)
            )
            final_freqs: list[dict[str, Any] | None] = []
            final_is_ts: list[Any] = []
            final_vals: list[dict[str, Any] | None] = []
            for idx, atoms_i in enumerate(optimized_atoms):
                item_result: dict[str, Any] = {}
                freq_i = freq_list[idx] if idx < len(freq_list) else None
                if isinstance(freq_i, dict):
                    item_result["frequency_analysis"] = freq_i
                val_i = val_list[idx] if idx < len(val_list) else None
                if isinstance(val_i, dict):
                    item_result["ts_validation"] = val_i
                item_conv = conv_list[idx] if idx < len(conv_list) else True
                finalized_freq = finalize_ts_frequency_result(
                    item_result,
                    atoms_i if isinstance(atoms_i, Atoms) else None,
                    self.explorer,
                    validate_ts=validate_ts and has_post_freq,
                    require_ts=require_ts,
                    freq_analysis=freq_i if isinstance(freq_i, dict) else None,
                    check_converged=(False if not item_conv else None),
                    temperature=temperature,
                )
                final_vals.append(
                    item_result.get("ts_validation")
                    if isinstance(item_result.get("ts_validation"), dict)
                    else None
                )
                final_freqs.append(finalized_freq)
                final_is_ts.append(
                    finalized_freq.get("is_ts") if isinstance(finalized_freq, dict) else None
                )
            if any(v is not None for v in final_vals):
                result["ts_validation"] = final_vals
            if any(f is not None for f in final_freqs):
                result["frequency_analysis"] = final_freqs
                result["is_ts"] = final_is_ts
                result["free_energy_correction"] = [
                    read_free_energy_correction(f) for f in final_freqs
                ]
        else:
            freq_val = result.get("frequency_analysis")
            freq_analysis = freq_val if isinstance(freq_val, dict) else None
            finalize_ts_frequency_result(
                result,
                optimized_atoms if isinstance(optimized_atoms, Atoms) else None,
                self.explorer,
                validate_ts=validate_ts and has_post_freq,
                require_ts=require_ts,
                freq_analysis=freq_analysis,
                check_converged=(False if not result.get("converged") else None),
                temperature=temperature,
            )
        return result


REGISTRY.register(LocalTSStrategy)

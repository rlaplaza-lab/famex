"""Local transition state optimization strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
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
            if "initial_hessian" in run_extra:
                opt_kwargs["initial_hessian"] = run_extra["initial_hessian"]
            return opt_kwargs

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
            validation_hook=(
                ts_validation_hook if validate_ts and not calculate_frequencies else None
            ),
            prepare_frequency_kwargs=force_fd_frequency_kwargs(self.explorer),
            result_key_name="is_ts",
            log_prefix="Transition state",
            cleanup_frequencies=cleanup_frequencies,
            stationary_point_target="ts",
            prepare_cleanup_optimizer_kwargs=_prepare,
            record_history=bool(run_extra.get("record_history", False)),
        )

        optimized_atoms = result.get("optimized_atoms")
        freq_val = result.get("frequency_analysis")
        freq_analysis = freq_val if isinstance(freq_val, dict) else None

        finalize_ts_frequency_result(
            result,
            optimized_atoms if isinstance(optimized_atoms, Atoms) else None,
            self.explorer,
            validate_ts=validate_ts and calculate_frequencies,
            require_ts=require_ts,
            freq_analysis=freq_analysis,
            check_converged=(False if not result.get("converged") else None),
            temperature=temperature,
        )
        return result


REGISTRY.register(LocalTSStrategy)

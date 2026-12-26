"""Local minima and transition-state optimization strategies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.optimizers.constants import DEFAULT_FMAX, DEFAULT_OPT_STEPS
from famex.strategies.helpers import (
    LocalOptimizationConfig,
    _run_local_optimization_common,
    _validate_minima_optimizer,
    resolve_and_validate_ts_setup,
    resolve_cleanup_frequencies,
    resolve_local_optimizer_name,
    resolve_require_ts,
    resolve_temperature,
    resolve_verbose,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs
from famex.utils.validation import require_int_at_least, require_positive_float


def _run_local_strategy(
    strategy: BaseStrategy,
    target: str,
    atoms_list: Sequence[Atoms],
    fmax: float,
    steps: int,
    calculate_frequencies: bool,
    cleanup_frequencies: bool | None,
    kwargs: dict[str, Any],
    *,
    validate_ts: bool = False,
    require_ts: bool | None = None,
    use_explorer_optimizer_kwargs: bool = True,
    include_explorer_hessian: bool = True,
) -> dict[str, Any]:
    is_ts = target == "ts"
    run_extra = take_allowed_kwargs(kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context=f"{target}:local")
    local_opt = (
        resolve_and_validate_ts_setup(strategy.explorer, run_extra)
        if is_ts
        else resolve_local_optimizer_name(run_extra.get("local_optimizer_name"), target="minima")
    )
    if not is_ts:
        _validate_minima_optimizer(local_opt, context="minima optimization")
    return _run_local_optimization_common(
        strategy,
        atoms_list,
        LocalOptimizationConfig(
            fmax=require_positive_float("fmax", fmax),
            steps=require_int_at_least("steps", steps, 0),
            local_optimizer_name=local_opt,
            verbose=resolve_verbose(run_extra, strategy.explorer),
            calculate_frequencies=calculate_frequencies,
            temperature=resolve_temperature(run_extra),
            stationary_point_target="ts" if is_ts else "minima",
            cleanup_frequencies=resolve_cleanup_frequencies(cleanup_frequencies, strategy.explorer),
            record_history=bool(run_extra.get("record_history", False)),
            validate_ts=validate_ts if is_ts else False,
            require_ts=resolve_require_ts(require_ts, strategy.explorer) if is_ts else False,
            initial_hessian=run_extra.get("initial_hessian"),
            use_explorer_optimizer_kwargs=use_explorer_optimizer_kwargs,
            include_explorer_hessian=include_explorer_hessian,
        ),
    )


class LocalMinimaStrategy(BaseStrategy):
    """Local minima optimization strategy."""

    metadata = StrategyMetadata(
        name="minima:local",
        target="minima",
        strategy="local",
        description="Local minima optimization (ASE/LBFGS or SELLA)",
        aliases=["minima", "local:minima", "local-minima"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        *,
        use_explorer_optimizer_kwargs: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return _run_local_strategy(
            self,
            "minima",
            atoms_list,
            fmax,
            steps,
            calculate_frequencies,
            cleanup_frequencies,
            kwargs,
            use_explorer_optimizer_kwargs=use_explorer_optimizer_kwargs,
        )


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
        *,
        include_explorer_hessian: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return _run_local_strategy(
            self,
            "ts",
            atoms_list,
            fmax,
            steps,
            calculate_frequencies,
            cleanup_frequencies,
            kwargs,
            validate_ts=validate_ts,
            require_ts=require_ts,
            include_explorer_hessian=include_explorer_hessian,
        )


REGISTRY.register(LocalMinimaStrategy)
REGISTRY.register(LocalTSStrategy)

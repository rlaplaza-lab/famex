"""Local minima optimization strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.optimizers.constants import DEFAULT_FMAX, DEFAULT_OPT_STEPS
from famex.strategies.helpers import (
    OptimizerKwargsTarget,
    _run_local_optimization_common,
    _validate_minima_optimizer,
    build_optimizer_kwargs,
    force_fd_frequency_kwargs,
    supports_initial_hessian,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs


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
        **kwargs: Any,
    ) -> dict[str, Any]:
        run_extra = take_allowed_kwargs(kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context="minima:local")
        local_optimizer_name = str(run_extra.get("local_optimizer_name", "lbfgs"))
        _validate_minima_optimizer(local_optimizer_name, context="minima optimization")
        verbose = int(run_extra.get("verbose", getattr(self.explorer, "verbose", 1)))
        temperature = run_extra.get("temperature", STANDARD_TEMPERATURE_K)
        if cleanup_frequencies is None:
            cleanup_frequencies = bool(getattr(self.explorer, "cleanup_frequencies", False))

        def _prepare(name: str, explorer: Any, *, target: OptimizerKwargsTarget) -> dict[str, Any]:
            opt_kwargs = build_optimizer_kwargs(name, explorer, target=target)
            if (
                "initial_hessian" in run_extra
                and run_extra["initial_hessian"] is not None
                and supports_initial_hessian(name)
            ):
                opt_kwargs["initial_hessian"] = run_extra["initial_hessian"]
            return opt_kwargs

        return _run_local_optimization_common(
            strategy=self,
            atoms_list=atoms_list,
            fmax=fmax,
            steps=steps,
            local_optimizer_name=local_optimizer_name,
            verbose=verbose,
            calculate_frequencies=calculate_frequencies,
            temperature=temperature,
            prepare_optimizer_kwargs=lambda name, explorer: _prepare(
                name, explorer, target="minima_local"
            ),
            post_optimization_hook=None,
            validation_hook=None,
            prepare_frequency_kwargs=force_fd_frequency_kwargs(self.explorer),
            result_key_name="is_minimum",
            log_prefix="Minima",
            cleanup_frequencies=cleanup_frequencies,
            stationary_point_target="minima",
            prepare_cleanup_optimizer_kwargs=lambda name, explorer: _prepare(
                name, explorer, target="minima_hessian"
            ),
            record_history=bool(run_extra.get("record_history", False)),
        )


REGISTRY.register(LocalMinimaStrategy)

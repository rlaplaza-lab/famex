"""Multi-structure TS guess strategy via CI-NEB with local TS refinement."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATH_NPOINTS,
    DEFAULT_TS_INTERPOLATION,
)
from famex.strategies.helpers import (
    interpolate_and_preflight,
    neb_method_name,
    refine_ts_guess_workflow,
)
from famex.strategies.kwargs_policy import (
    NEB_OPTIMIZER_KEYS,
    TS_GUESS_RUN_KEYS,
    pick_pass_through_kwargs,
    reject_unknown_kwargs,
)
from famex.strategies.neb_optimizer import NEBOptimizer
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class MultiStructureTSCINEBStrategy(BaseStrategy):
    """Multi-structure TS guess strategy via CI-NEB with local TS refinement."""

    metadata = StrategyMetadata(
        name="ts:cineb",
        target="ts",
        strategy="cineb",
        description="TS guess via CI-NEB with local TS refinement",
        aliases=[],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_TS_INTERPOLATION,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        path_fmax: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run multi-structure TS search via CI-NEB."""
        self.validate_inputs(atoms_list)

        reject_unknown_kwargs(kwargs, TS_GUESS_RUN_KEYS | NEB_OPTIMIZER_KEYS, context="ts:cineb")
        run_extra = pick_pass_through_kwargs(kwargs, TS_GUESS_RUN_KEYS)
        local_optimizer_name = run_extra.get("local_optimizer_name", "rfo")
        record_history = bool(run_extra.get("record_history", False))
        band_fmax = 0.10 if path_fmax is None else float(path_fmax)

        path = interpolate_and_preflight(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            method_name=neb_method_name(climb=True),
        )

        neb_kwargs = pick_pass_through_kwargs(kwargs, NEB_OPTIMIZER_KEYS)
        neb_kwargs.pop("record_history", None)
        neb_opt = NEBOptimizer(
            images=path,
            spring_constant=spring_constant,
            climb=True,
            fmax=band_fmax,
            steps=steps,
            **neb_kwargs,
        )
        optimized_path, _band_converged = neb_opt.optimize()

        if neb_opt.climbing_image is not None:
            ts_guess = optimized_path[neb_opt.climbing_image]
            ts_index = neb_opt.climbing_image
            logger.info("Using climbing image %d as TS guess", ts_index)
        else:
            ts_guess, ts_index = PathManager.find_ts_guess(optimized_path)
            logger.info("Using highest-energy image %d as TS guess", ts_index)

        ts_run_kwargs = {
            k: v
            for k, v in run_extra.items()
            if k not in {"local_optimizer_name", "record_history"}
        }
        search_path = optimized_path if record_history and optimized_path else None
        return refine_ts_guess_workflow(
            self,
            ts_guess,
            fmax=fmax,
            steps=steps,
            local_optimizer_name=local_optimizer_name,
            calculate_frequencies=calculate_frequencies,
            validate_ts=validate_ts,
            ts_run_kwargs=ts_run_kwargs,
            prepare_result_kwargs={"climb": True, "ts_guess_index": ts_index},
            record_history=record_history,
            search_path=search_path,
            initial_steps_taken=neb_opt.steps_taken,
        )


REGISTRY.register(MultiStructureTSCINEBStrategy)

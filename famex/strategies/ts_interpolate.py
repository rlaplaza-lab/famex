"""Multi-structure TS guess strategy via interpolation with local TS refinement."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATH_NPOINTS,
    DEFAULT_TS_INTERPOLATION,
)
from famex.strategies.helpers import interpolate_and_preflight, refine_ts_guess_workflow
from famex.strategies.kwargs_policy import TS_GUESS_RUN_KEYS, take_allowed_kwargs


class MultiStructureTSGuessStrategy(BaseStrategy):
    """Multi-structure TS guess strategy via interpolation with local TS refinement."""

    metadata = StrategyMetadata(
        name="ts:interpolate",
        target="ts",
        strategy="interpolate",
        description="TS guess via interpolation with local TS refinement",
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
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run multi-structure TS guess via interpolation.

        Parameters
        ----------
        atoms_list : list[Atoms]
            List of structures defining the path endpoints
        npoints : int, default=11
            Number of images in the interpolated path
        method : str, default="idpp"
            Interpolation method for initial path generation
        fmax : float, default=0.05
            Force convergence threshold
        steps : int, default=1000
            Maximum optimization steps
        validate_ts : bool, default=False
            Whether to validate TS structure via basic frequency analysis
        calculate_frequencies : bool, default=False
            Whether to perform comprehensive frequency analysis after optimization
        **kwargs
            Additional keyword arguments

        Returns
        -------
        dict[str, Any]
            Standardized result dictionary

        """
        self.validate_inputs(atoms_list)

        run_extra = take_allowed_kwargs(kwargs, TS_GUESS_RUN_KEYS, context="ts:interpolate")
        local_optimizer_name = run_extra.get("local_optimizer_name", "rfo")
        record_history = bool(run_extra.get("record_history", False))

        path = interpolate_and_preflight(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            method_name="TS interpolation",
        )

        ts_guess, _ts_index = PathManager.find_ts_guess(path)
        ts_run_kwargs = {
            k: v
            for k, v in run_extra.items()
            if k not in {"local_optimizer_name", "record_history"}
        }
        return refine_ts_guess_workflow(
            self,
            ts_guess,
            fmax=fmax,
            steps=steps,
            local_optimizer_name=local_optimizer_name,
            calculate_frequencies=calculate_frequencies,
            validate_ts=validate_ts,
            ts_run_kwargs=ts_run_kwargs,
            record_history=record_history,
            search_path=path if record_history else None,
        )


# Register the strategy
REGISTRY.register(MultiStructureTSGuessStrategy)

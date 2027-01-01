"""Interpolation-based path, minima, and transition-state guess strategies."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATH_INTERPOLATION,
    DEFAULT_PATH_NPOINTS,
    DEFAULT_TS_INTERPOLATION,
)
from famex.strategies.helpers import (
    interpolate_and_preflight,
    prepare_ts_run,
    profiler_section,
    run_ts_refinement,
)
from famex.strategies.kwargs_policy import (
    LOCAL_OPTIMIZATION_RUN_KEYS,
    reject_unknown_kwargs,
    take_allowed_kwargs,
)
from famex.strategies.local import LocalMinimaStrategy
from famex.utils.validation import require_int_at_least, require_positive_float


class PathInterpolateStrategy(BaseStrategy):
    """Generate interpolated path only (no optimization)."""

    metadata = StrategyMetadata(
        name="path:interpolate",
        target="path",
        strategy="interpolate",
        description="Generate interpolated path only (no optimization)",
        aliases=["interpolate"],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_PATH_INTERPOLATION,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.validate_inputs(atoms_list)
        npoints = require_int_at_least("npoints", npoints, 2)
        reject_unknown_kwargs(kwargs, frozenset(), context="path:interpolate")
        path, converged = interpolate_and_preflight(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            method_name="path interpolation",
            profiler=self.profiler,
            attach_calculators=False,
        )
        result = self.prepare_result(
            optimized_atoms=path, steps_taken=0, converged=converged, trajectory=list(path)
        )
        return self._merge_profiler_results(result)


class MultiStructureMinimaInterpolateStrategy(BaseStrategy):
    """Multi-structure minima optimization strategy via interpolation."""

    metadata = StrategyMetadata(
        name="minima:interpolate",
        target="minima",
        strategy="interpolate",
        description="Minima optimization via interpolated path",
        aliases=[],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_PATH_INTERPOLATION,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.validate_inputs(atoms_list)
        npoints = require_int_at_least("npoints", npoints, 2)
        fmax = require_positive_float("fmax", fmax)
        steps = require_int_at_least("steps", steps, 0)
        run_extra = take_allowed_kwargs(
            kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context="minima:interpolate"
        )
        initial_path, interp_converged = interpolate_and_preflight(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            method_name="minima interpolation",
            profiler=self.profiler,
            attach_calculators=False,
        )

        local_result = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler).run(
            atoms_list=initial_path,
            fmax=fmax,
            steps=steps,
            calculate_frequencies=calculate_frequencies,
            cleanup_frequencies=cleanup_frequencies,
            **run_extra,
        )
        optimized = local_result["optimized_atoms"]
        local_result["strategy"] = self.metadata.name
        local_result["trajectory"] = list(optimized)
        local_result["interpolation_converged"] = interp_converged
        return local_result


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
        cleanup_frequencies: bool | None = None,
        require_ts: bool | None = None,
        ts_refinement_steps: int | None = None,
        ts_refinement_fmax: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        setup = prepare_ts_run(
            self,
            atoms_list,
            fmax=fmax,
            steps=steps,
            kwargs=kwargs,
            allowed_keys=LOCAL_OPTIMIZATION_RUN_KEYS,
            context="ts:interpolate",
            ts_refinement_steps=ts_refinement_steps,
            ts_refinement_fmax=ts_refinement_fmax,
        )
        npoints = require_int_at_least("npoints", npoints, 3)

        path, interp_converged = interpolate_and_preflight(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            method_name="TS interpolation",
            profiler=self.profiler,
        )
        with profiler_section(self.profiler, "ts_guess_selection"):
            ts_guess, ts_index = PathManager.find_ts_guess(path)
        return run_ts_refinement(
            self,
            setup,
            ts_guess,
            calculate_frequencies=calculate_frequencies,
            validate_ts=validate_ts,
            cleanup_frequencies=cleanup_frequencies,
            require_ts=require_ts,
            prepare_result_kwargs={
                "ts_guess_index": ts_index,
                "interpolation_converged": interp_converged,
            },
            search_path=path,
            initial_steps_taken=len(path),
        )


REGISTRY.register(PathInterpolateStrategy)
REGISTRY.register(MultiStructureMinimaInterpolateStrategy)
REGISTRY.register(MultiStructureTSGuessStrategy)

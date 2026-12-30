"""NEB, CI-NEB path optimization, and CI-NEB transition-state guess strategies."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import (
    DEFAULT_DEDUP_ENERGY_THRESHOLD,
    DEFAULT_DEDUP_RMSD_THRESHOLD,
    PathManager,
)
from famex.optimizers.constants import (
    DEFAULT_CINEB_BAND_FMAX,
    DEFAULT_FMAX,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATH_INTERPOLATION,
    DEFAULT_PATH_NPOINTS,
    DEFAULT_TS_INTERPOLATION,
)
from famex.strategies.helpers import (
    neb_method_name,
    prepare_ts_run,
    run_ts_refinement,
)
from famex.strategies.kwargs_policy import (
    LOCAL_OPTIMIZATION_RUN_KEYS,
    NEB_FILTER_KEYS,
    NEB_OPTIMIZER_KEYS,
    pick_pass_through_kwargs,
    take_allowed_kwargs,
)
from famex.strategies.neb_optimizer import run_neb_band
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
)

logger = get_famex_logger(__name__)


def _require_neb_npoints(npoints: int, method_name: str) -> int:
    try:
        return require_int_at_least("npoints", npoints, 3)
    except ValueError as exc:
        raise ValueError(
            f"{method_name} requires at least 3 images (npoints >= 3), got {npoints!r}"
        ) from exc


class MultiStructureNEBStrategy(BaseStrategy):
    """Unified NEB strategy supporting both regular NEB and CI-NEB."""

    metadata = StrategyMetadata(
        name="path:neb",
        target="path",
        strategy="neb",
        description="NEB path optimization with geodesic interpolation",
        aliases=["neb"],
        requires_multiple_structures=True,
    )
    _default_climb: bool = False

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_PATH_INTERPOLATION,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
        climb: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.validate_inputs(atoms_list)
        if climb is None:
            climb = self._default_climb
        npoints = _require_neb_npoints(npoints, neb_method_name(climb=climb))
        fmax = require_positive_float("fmax", fmax)
        steps = require_int_at_least("steps", steps, 0)
        spring_constant = require_non_negative_float("spring_constant", spring_constant)

        neb_extra = take_allowed_kwargs(
            kwargs, NEB_OPTIMIZER_KEYS | NEB_FILTER_KEYS, context=self.metadata.name
        )
        has_filter_thresholds = "rmsd_threshold" in neb_extra or "energy_threshold" in neb_extra
        explicit_filter = (
            bool(neb_extra.pop("filter_redundant"))
            if "filter_redundant" in neb_extra
            else has_filter_thresholds
        )
        if not explicit_filter and has_filter_thresholds:
            logger.warning(
                "rmsd_threshold/energy_threshold ignored because filter_redundant=False."
            )
        rmsd_threshold = require_non_negative_float(
            "rmsd_threshold", neb_extra.pop("rmsd_threshold", DEFAULT_DEDUP_RMSD_THRESHOLD)
        )
        energy_threshold = require_non_negative_float(
            "energy_threshold", neb_extra.pop("energy_threshold", DEFAULT_DEDUP_ENERGY_THRESHOLD)
        )

        neb_opt, optimized_path, converged = run_neb_band(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            spring_constant=spring_constant,
            climb=climb,
            fmax=fmax,
            steps=steps,
            neb_kwargs=neb_extra,
            profiler=self.profiler,
        )
        iteration_frames = list(neb_opt.iteration_frames)

        if optimized_path and explicit_filter:
            optimized_path, _removed, warnings_list = PathManager.filter_redundant_structures(
                optimized_path,
                input_structures=atoms_list,
                rmsd_threshold=rmsd_threshold,
                energy_threshold=energy_threshold,
                strategy_name=self.metadata.name,
                preserve_path_continuity=True,
            )
            for warning_msg in warnings_list:
                logger.warning("%s", warning_msg)

        result = self.prepare_result(
            optimized_path,
            steps_taken=neb_opt.steps_taken,
            converged=converged,
            trajectory=list(optimized_path),
            climb=climb,
        )
        if iteration_frames:
            result["optimization_trajectory"] = iteration_frames
        return self._merge_profiler_results(result)


class MultiStructureCINEBStrategy(MultiStructureNEBStrategy):
    """CI-NEB (Climbing Image Nudged Elastic Band) path optimization strategy."""

    metadata = StrategyMetadata(
        name="path:cineb",
        target="path",
        strategy="cineb",
        description="Climbing Image NEB (CI-NEB) optimization with geodesic interpolation",
        aliases=["cineb"],
        requires_multiple_structures=True,
    )
    _default_climb: bool = True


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
        cleanup_frequencies: bool | None = None,
        require_ts: bool | None = None,
        path_fmax: float | None = None,
        ts_refinement_steps: int | None = None,
        ts_refinement_fmax: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        npoints = _require_neb_npoints(npoints, "CI-NEB")
        spring_constant = require_non_negative_float("spring_constant", spring_constant)
        band_fmax = (
            DEFAULT_CINEB_BAND_FMAX
            if path_fmax is None
            else require_positive_float("path_fmax", path_fmax)
        )
        setup = prepare_ts_run(
            self,
            atoms_list,
            fmax=fmax,
            steps=steps,
            kwargs=kwargs,
            allowed_keys=LOCAL_OPTIMIZATION_RUN_KEYS | NEB_OPTIMIZER_KEYS,
            context="ts:cineb",
            ts_refinement_steps=ts_refinement_steps,
            ts_refinement_fmax=ts_refinement_fmax,
        )

        neb_kwargs = pick_pass_through_kwargs(
            setup.run_extra, NEB_OPTIMIZER_KEYS - {"record_history"}
        )
        neb_kwargs["record_history"] = False
        neb_opt, optimized_path, band_converged = run_neb_band(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            spring_constant=spring_constant,
            climb=True,
            fmax=band_fmax,
            steps=setup.steps,
            neb_kwargs=neb_kwargs,
            profiler=self.profiler,
        )
        if not band_converged:
            logger.warning(
                "CI-NEB band did not reach fmax=%.4f within %d steps; "
                "proceeding with local TS refinement from best candidate.",
                band_fmax,
                setup.steps,
            )

        if neb_opt.climbing_image is not None:
            ts_index = neb_opt.climbing_image
            ts_guess = optimized_path[ts_index]
            logger.info("Using climbing image %d as TS guess", ts_index)
        else:
            ts_guess, ts_index = PathManager.find_ts_guess(optimized_path)
            logger.info("Using energy-ranked image %d as TS guess (no climbing image)", ts_index)

        return run_ts_refinement(
            self,
            setup,
            ts_guess,
            calculate_frequencies=calculate_frequencies,
            validate_ts=validate_ts,
            cleanup_frequencies=cleanup_frequencies,
            require_ts=require_ts,
            prepare_result_kwargs={
                "climb": True,
                "ts_guess_index": ts_index,
                "band_converged": band_converged,
            },
            search_path=optimized_path,
            initial_steps_taken=neb_opt.steps_taken,
        )


REGISTRY.register(MultiStructureNEBStrategy)
REGISTRY.register(MultiStructureCINEBStrategy)
REGISTRY.register(MultiStructureTSCINEBStrategy)

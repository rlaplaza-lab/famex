"""NEB, CI-NEB path optimization, and CI-NEB transition-state guess strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from famex.constraints import (
    apply_holonomic_force_constraints,
    has_nonlinear_holonomic_constraints,
    linear_frozen_mask,
    project_holonomic_tangent,
)
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.core.registry import REGISTRY
from famex.interpolation.band_fire import (
    compute_neb_forces,
    energy_weighted_spring_constants,
    prepare_band_fire_params,
    resolve_neb_spring_bounds,
    run_interior_fire_relaxation,
)
from famex.io.path_manager import (
    DEFAULT_DEDUP_ENERGY_THRESHOLD,
    DEFAULT_DEDUP_RMSD_THRESHOLD,
    PathManager,
)
from famex.optimizers.batched_opt import BatchedMLIPEvaluator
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
    copy_labeled_frame,
    interpolate_and_preflight,
    prepare_ts_run,
    profiler_section,
    run_ts_refinement,
)
from famex.strategies.kwargs_policy import (
    LOCAL_OPTIMIZATION_RUN_KEYS,
    NEB_FILTER_KEYS,
    NEB_OPTIMIZER_KEYS,
    pick_pass_through_kwargs,
    take_allowed_kwargs,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
)

logger = get_famex_logger(__name__)

__all__ = [
    "MultiStructureCINEBStrategy",
    "MultiStructureNEBStrategy",
    "MultiStructureTSCINEBStrategy",
    "NEBOptimizer",
]


def _require_neb_npoints(npoints: int, method_name: str) -> int:
    try:
        return require_int_at_least("npoints", npoints, 3)
    except ValueError as exc:
        raise ValueError(
            f"{method_name} requires at least 3 images (npoints >= 3), got {npoints!r}"
        ) from exc


class NEBOptimizer:
    """NEB / CI-NEB with ASE improved-tangent forces and FIRE steps."""

    def __init__(
        self,
        images: Sequence[Atoms],
        spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
        climb: bool = False,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        spring_constant_lower: float | None = None,
        profiler: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if len(images) < 3:
            raise ValueError("NEB requires at least 3 images")

        self.images: list[Atoms] = [
            copy_atoms_preserving_charge_spin(atoms, copy_calc=True) for atoms in images
        ]
        self.spring_constant, self.spring_constant_lower = resolve_neb_spring_bounds(
            spring_constant,
            spring_constant_lower,
            upper_name="spring_constant",
            lower_name="spring_constant_lower",
        )
        self.climb = climb
        # Honor explicit spring_constant_lower even when climb=False (orthogonal to climb,
        # matching ASE); default plain NEB (climb=False, spring_constant_lower=None) keeps
        # uniform springs while CI-NEB defaults to ORCA energy-weighted springs.
        self._use_energy_weighted_springs = bool(self.climb or spring_constant_lower is not None)
        self.fmax = require_positive_float("fmax", fmax)
        self.steps = require_int_at_least("steps", steps, 0)
        self.climbing_image: int | None = None
        self.steps_taken: int = 0
        self.record_history = bool(kwargs.pop("record_history", False))
        self.iteration_frames: list[Atoms] = []

        self._evaluator = BatchedMLIPEvaluator.for_images(self.images, profiler=profiler)
        self._fire_params = prepare_band_fire_params(kwargs)
        if kwargs:
            raise TypeError(f"Unknown keyword arguments for NEBOptimizer: {sorted(kwargs)}")
        self._interior_has_holonomic: list[bool] = [
            has_nonlinear_holonomic_constraints(img) or bool(np.any(linear_frozen_mask(img)))
            for img in self.images[1:-1]
        ]
        self._any_holonomic: bool = any(self._interior_has_holonomic)

        method_name = "CI-NEB" if self.climb else "NEB"
        logger.info(
            "Using batch evaluation for %s optimization with %d images"
            if self.supports_batch
            else "Starting %s optimization with %d images",
            method_name,
            len(self.images),
        )

    @property
    def supports_batch(self) -> bool:
        return self._evaluator.supports_batch

    def get_spring_constants(self, energies: Sequence[float]) -> np.ndarray:
        """Return per-segment spring constants (energy-weighted when CI-NEB or lower bound set)."""
        if self._use_energy_weighted_springs:
            return energy_weighted_spring_constants(
                energies, k_u=self.spring_constant, k_l=self.spring_constant_lower
            )
        return np.full(len(self.images) - 1, self.spring_constant, dtype=float)

    def compute_forces(
        self,
        energies: Sequence[float],
        true_forces: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        positions = [img.positions for img in self.images]
        active_true_forces: list[np.ndarray] = []
        for idx, (img, force) in enumerate(zip(self.images, true_forces, strict=True)):
            f_arr = np.asarray(force, dtype=float).copy()
            if 0 < idx < len(self.images) - 1 and self._interior_has_holonomic[idx - 1]:
                apply_holonomic_force_constraints(img, f_arr)
            active_true_forces.append(f_arr)

        neb_forces, climbing_image = compute_neb_forces(
            positions,
            energies,
            active_true_forces,
            k=self.get_spring_constants(energies),
            climb=self.climb,
            tangent_projector=(
                (lambda i, tau: project_holonomic_tangent(self.images[i], tau))
                if self._any_holonomic
                else None
            ),
        )
        if self._any_holonomic:
            for i in range(1, len(self.images) - 1):
                if self._interior_has_holonomic[i - 1]:
                    apply_holonomic_force_constraints(self.images[i], neb_forces[i])
        self.climbing_image = climbing_image
        return neb_forces

    def _snapshot_band(self, iteration: int) -> None:
        if not self.record_history:
            return
        for image_index, img in enumerate(self.images):
            self.iteration_frames.append(
                copy_labeled_frame(img, iteration=iteration, image=image_index)
            )

    def optimize(self) -> tuple[list[Atoms], bool]:
        method_name = "CI-NEB" if self.climb else "NEB"
        self._snapshot_band(0)

        converged_step = 0
        converged_max_force = 0.0
        steps_taken = 0
        endpoint_energies: tuple[float, float] | None = None
        zero_endpoint_force = np.zeros_like(self.images[0].positions, dtype=float)

        def _interior_forces() -> list[np.ndarray]:
            nonlocal endpoint_energies
            if endpoint_energies is None:
                if self.supports_batch:
                    all_energies, all_forces = self._evaluator.evaluate_strict(self.images)
                    endpoint_energies = (float(all_energies[0]), float(all_energies[-1]))
                    return list(self.compute_forces(all_energies, all_forces)[1:-1])
                ep_energies, _ = self._evaluator.evaluate_strict(
                    [self.images[0], self.images[-1]], properties=("energy",)
                )
                endpoint_energies = (float(ep_energies[0]), float(ep_energies[1]))
            int_energies, int_forces = self._evaluator.evaluate_strict(self.images[1:-1])
            energies = [endpoint_energies[0], *int_energies, endpoint_energies[1]]
            forces_list = [zero_endpoint_force, *int_forces, zero_endpoint_force]
            return list(self.compute_forces(energies, forces_list)[1:-1])

        def _apply_interior(new_positions: list[np.ndarray]) -> None:
            for img, pos in zip(self.images[1:-1], new_positions, strict=True):
                img.set_positions(pos)

        def _on_iteration(step: int) -> None:
            nonlocal steps_taken
            steps_taken = step
            self._snapshot_band(step)

        def _on_converged(step: int, max_force: float) -> None:
            nonlocal converged_step, converged_max_force
            converged_step = step
            converged_max_force = max_force

        converged = run_interior_fire_relaxation(
            fmax=self.fmax,
            max_steps=self.steps,
            interior_forces=_interior_forces,
            interior_positions=lambda: [img.positions for img in self.images[1:-1]],
            apply_interior_positions=_apply_interior,
            fire_params=self._fire_params,
            on_iteration=_on_iteration,
            on_converged=_on_converged,
        )
        self.steps_taken = steps_taken

        if converged:
            logger.info(
                "%s converged after %d steps (max force: %.6f)",
                method_name,
                converged_step,
                converged_max_force,
            )
            if self.climb and self.climbing_image is not None:
                logger.info("Climbing image was image %d", self.climbing_image)
        else:
            logger.warning("%s did not converge within %d steps", method_name, self.steps)
        return self.images, converged


def _run_neb_band(
    atoms_list: Sequence[Atoms],
    explorer: Any,
    *,
    npoints: int,
    method: str,
    spring_constant: float,
    climb: bool,
    fmax: float,
    steps: int,
    neb_kwargs: Mapping[str, Any] | None = None,
    profiler: Any | None = None,
) -> tuple[NEBOptimizer, list[Atoms], bool, bool]:
    path, interp_converged = interpolate_and_preflight(
        atoms_list,
        explorer,
        npoints=npoints,
        method=method,
        method_name="CI-NEB" if climb else "NEB",
        profiler=profiler,
    )
    if profiler is not None:
        profiler.snapshot_memory()
    neb_opt = NEBOptimizer(
        images=path,
        spring_constant=spring_constant,
        climb=climb,
        fmax=fmax,
        steps=steps,
        profiler=profiler,
        **dict(neb_kwargs or {}),
    )
    with profiler_section(profiler, "neb_optimization"):
        optimized_path, converged = neb_opt.optimize()
    if profiler is not None:
        profiler.increment_call("optimizer_steps", neb_opt.steps_taken)
    return neb_opt, optimized_path, converged, interp_converged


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
        npoints = _require_neb_npoints(npoints, "CI-NEB" if climb else "NEB")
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

        neb_opt, optimized_path, converged, interpolation_converged = _run_neb_band(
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
            interpolation_converged=interpolation_converged,
        )
        if iteration_frames:
            result["optimization_trajectory"] = iteration_frames
        return self._merge_profiler_results(result)


class MultiStructureCINEBStrategy(MultiStructureNEBStrategy):
    """CI-NEB path optimization strategy."""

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
        band_fmax = (
            max(DEFAULT_CINEB_BAND_FMAX, setup.fmax)
            if path_fmax is None
            else require_positive_float("path_fmax", path_fmax)
        )

        neb_kwargs = pick_pass_through_kwargs(
            setup.run_extra, NEB_OPTIMIZER_KEYS - {"record_history"}
        )
        neb_kwargs["record_history"] = False
        neb_opt, optimized_path, band_converged, interpolation_converged = _run_neb_band(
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
                "interpolation_converged": interpolation_converged,
            },
            search_path=optimized_path,
            initial_steps_taken=neb_opt.steps_taken,
        )


REGISTRY.register(MultiStructureNEBStrategy)
REGISTRY.register(MultiStructureCINEBStrategy)
REGISTRY.register(MultiStructureTSCINEBStrategy)

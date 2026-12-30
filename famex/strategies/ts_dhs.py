"""Dewar–Healy–Stewart (DHS) two-image bracket TS strategy."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from famex.constraints import (
    apply_holonomic_force_constraints,
    linear_frozen_mask,
    project_holonomic_perpendicular_force,
)
from famex.constraints.constraints import CONSTRAINT_HOLONOMIC_MAX_SWEEPS
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    CONSTRAINT_TANGENT_NORM_FLOOR,
    DEFAULT_DHS_CONSTRAIN_STEPS,
    DEFAULT_DHS_DIST_TOL,
    DEFAULT_DHS_LARGE_STEP,
    DEFAULT_DHS_SMALL_STEP,
    DEFAULT_DHS_SWITCH_THRESH,
    DEFAULT_DHS_TRUST_RADIUS,
    DEFAULT_FMAX,
    DEFAULT_STRATEGY_STEPS,
    max_atomic_force,
)
from famex.strategies.helpers import (
    copy_labeled_frame,
    prepare_ts_run,
    profiler_section,
    run_ts_refinement,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    ZERO_NORM_TOL,
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
    resolve_optional_param,
)

logger = get_famex_logger(__name__)

_DHS_MAX_BACKTRACKS = 8
_DHS_TARGET_DIST_FLOOR = 1e-8
_DHS_INIT_STEP_SCALE = 0.1
_DHS_MAX_STEP_SCALE = 1.0
_DHS_STEP_GROWTH_FACTOR = 1.5
_DHS_MIN_TRIAL_STEP = 1e-7


def _euclidean_distance(a: Atoms, b: Atoms) -> float:
    return float(np.linalg.norm(a.positions - b.positions))


def _distance_constrained_minimize_with_steps(
    atoms: Atoms,
    pivot: Atoms,
    *,
    fmax: float = DEFAULT_FMAX,
    max_steps: int = DEFAULT_DHS_CONSTRAIN_STEPS,
    trust_radius: float = DEFAULT_DHS_TRUST_RADIUS,
) -> tuple[bool, int, float, np.ndarray]:
    """Minimize ``atoms`` at fixed Euclidean distance from ``pivot``, returning ``(ok, steps, E, F)``."""
    target_dist = _euclidean_distance(atoms, pivot)
    forces = np.asarray(atoms.get_forces(), dtype=float)
    energy = float(atoms.get_potential_energy())
    if target_dist < _DHS_TARGET_DIST_FLOOR:
        return True, 0, energy, forces

    pivot_pos = pivot.positions.copy()
    frozen_mask = linear_frozen_mask(atoms)
    step_scale = _DHS_INIT_STEP_SCALE
    micro_steps = 0

    for _ in range(max_steps):
        if not (np.isfinite(energy) and bool(np.all(np.isfinite(forces)))):
            return False, micro_steps, energy, forces
        tangential = project_holonomic_perpendicular_force(
            atoms, forces, atoms.positions - pivot_pos
        )
        if max_atomic_force(tangential) < fmax:
            return True, micro_steps, energy, forces

        tangential_norm = float(np.linalg.norm(tangential))
        if tangential_norm < ZERO_NORM_TOL:
            return True, micro_steps, energy, forces

        base_pos = atoms.positions.copy()
        accepted = False
        trial_scale = min(step_scale, trust_radius / tangential_norm)
        radial_frozen = np.where(frozen_mask, base_pos - pivot_pos, 0.0)
        frozen_sq = float(np.dot(radial_frozen.ravel(), radial_frozen.ravel()))
        rem_sq = target_dist * target_dist - frozen_sq
        if rem_sq < -ZERO_NORM_TOL:
            raise ValueError(
                f"Frozen atoms already exceed target distance {target_dist:.4f} Å "
                f"(frozen_norm={float(np.sqrt(frozen_sq)):.4f} Å)"
            )
        target_free_norm = float(np.sqrt(max(0.0, rem_sq)))

        for _bt in range(_DHS_MAX_BACKTRACKS):
            step = trial_scale * tangential

            atoms.set_positions(base_pos + step)
            projected_ok = False
            sphere_tol = CONSTRAINT_TANGENT_NORM_FLOOR * max(1.0, target_dist)
            for _proj_iter in range(CONSTRAINT_HOLONOMIC_MAX_SWEEPS):
                radial = atoms.positions - pivot_pos
                radial_free = np.where(frozen_mask, 0.0, radial)
                free_norm = float(np.linalg.norm(radial_free))
                if free_norm <= ZERO_NORM_TOL:
                    projected_ok = (
                        abs(_euclidean_distance(atoms, pivot) - target_dist) <= sphere_tol
                    )
                    break
                projected_pos = (
                    pivot_pos + radial_frozen + radial_free * (target_free_norm / free_norm)
                )
                atoms.set_positions(projected_pos)
                if abs(_euclidean_distance(atoms, pivot) - target_dist) <= sphere_tol:
                    projected_ok = True
                    break

            if not projected_ok:
                trial_scale *= 0.5
                if trial_scale * tangential_norm < _DHS_MIN_TRIAL_STEP:
                    break
                continue

            trial_forces = np.asarray(atoms.get_forces(), dtype=float)
            trial_energy = float(atoms.get_potential_energy())
            if (
                np.isfinite(trial_energy)
                and np.all(np.isfinite(trial_forces))
                and trial_energy <= energy + ZERO_NORM_TOL
            ):
                energy, forces = trial_energy, trial_forces
                step_scale = min(_DHS_MAX_STEP_SCALE, trial_scale * _DHS_STEP_GROWTH_FACTOR)
                accepted = True
                micro_steps += 1
                break
            trial_scale *= 0.5
            if trial_scale * tangential_norm < _DHS_MIN_TRIAL_STEP:
                break

        if not accepted:
            atoms.set_positions(base_pos)
            return False, micro_steps, energy, forces

    tangential = project_holonomic_perpendicular_force(atoms, forces, atoms.positions - pivot_pos)
    return max_atomic_force(tangential) < fmax, micro_steps, energy, forces


class MultiStructureTSDHSStrategy(BaseStrategy):
    """Dewar–Healy–Stewart bracket method for TS search."""

    metadata = StrategyMetadata(
        name="ts:dhs",
        target="ts",
        strategy="dhs",
        description="Dewar-Healy-Stewart two-image bracket TS search",
        aliases=["dhs"],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_STRATEGY_STEPS,
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        require_ts: bool | None = None,
        dist_tol: float = DEFAULT_DHS_DIST_TOL,
        large_step: float = DEFAULT_DHS_LARGE_STEP,
        small_step: float = DEFAULT_DHS_SMALL_STEP,
        switch_thresh: float = DEFAULT_DHS_SWITCH_THRESH,
        constrain_fmax: float | None = None,
        constrain_steps: int = DEFAULT_DHS_CONSTRAIN_STEPS,
        trust_radius: float = DEFAULT_DHS_TRUST_RADIUS,
        ts_refinement_steps: int | None = None,
        ts_refinement_fmax: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if len(atoms_list) != 2:
            self.validate_inputs(atoms_list)
            raise ValueError(f"DHS requires exactly 2 structures, got {len(atoms_list)}")
        constrain_steps = require_int_at_least("constrain_steps", constrain_steps, 0)
        large_step = require_positive_float("large_step", large_step)
        small_step = require_positive_float("small_step", small_step)
        switch_thresh = require_non_negative_float("switch_thresh", switch_thresh)
        trust_radius = require_positive_float("trust_radius", trust_radius)
        dist_tol = require_non_negative_float("dist_tol", dist_tol)
        setup = prepare_ts_run(
            self,
            atoms_list,
            fmax=fmax,
            steps=steps,
            kwargs=kwargs,
            allowed_keys=LOCAL_OPTIMIZATION_RUN_KEYS,
            context="ts:dhs",
            ts_refinement_steps=ts_refinement_steps,
            ts_refinement_fmax=ts_refinement_fmax,
        )
        constrain_fmax_val = resolve_optional_param(
            constrain_fmax, setup.fmax, require_positive_float, "constrain_fmax"
        )

        left, right = PathManager.prepare_constrained_endpoints(self.explorer, atoms_list)
        if self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [left, right])
        if self.profiler is not None:
            wrap_calculator_with_profiler(left, self.profiler)
            wrap_calculator_with_profiler(right, self.profiler)

        init_dist = _euclidean_distance(left, right)
        logger.info("DHS start: dist=%.4f Å", init_dist)
        record_history = setup.record_history
        converged_bracket = init_dist <= dist_tol
        search_path: list[Atoms] = []

        def _record_bracket(iteration: int) -> None:
            if record_history:
                search_path.append(copy_labeled_frame(left, iteration=iteration, image=0))
                search_path.append(copy_labeled_frame(right, iteration=iteration, image=1))

        if self.profiler is not None:
            self.profiler.snapshot_memory()
        _record_bracket(0)
        energies = PathManager.path_energies([left, right], image_label="dhs")
        left_energy, right_energy = float(energies[0]), float(energies[1])
        if not (np.isfinite(left_energy) and np.isfinite(right_energy)):
            raise RuntimeError(
                f"DHS initial bracket returned non-finite energies: ({left_energy}, {right_energy})"
            )
        dhs_steps = 0

        with profiler_section(self.profiler, "dhs_bracket"):
            for macro in range(setup.steps):
                dist = _euclidean_distance(left, right)
                if dist <= dist_tol:
                    converged_bracket = True
                    logger.info("DHS converged at distance %.4f Å", dist)
                    break

                step_size = large_step if dist > switch_thresh else small_step
                move_left = left_energy <= right_energy
                moving, pivot = (left, right) if move_left else (right, left)

                direction = (pivot.positions - moving.positions).copy()
                apply_holonomic_force_constraints(moving, direction)
                direction_norm = float(np.linalg.norm(direction))
                if direction_norm < ZERO_NORM_TOL:
                    break
                actual_step = min(step_size, 0.5 * direction_norm)
                pre_macro_pos = moving.positions.copy()
                moving.set_positions(moving.positions + direction * (actual_step / direction_norm))

                constrained_ok, micro_steps, updated_energy, updated_forces = (
                    _distance_constrained_minimize_with_steps(
                        moving,
                        pivot,
                        fmax=constrain_fmax_val,
                        max_steps=constrain_steps,
                        trust_radius=min(actual_step, trust_radius),
                    )
                )
                step_inc = 1 + micro_steps
                dhs_steps += step_inc
                if self.profiler is not None:
                    self.profiler.increment_call("optimizer_steps", step_inc)
                if not (np.isfinite(updated_energy) and bool(np.all(np.isfinite(updated_forces)))):
                    moving.set_positions(pre_macro_pos)
                    logger.warning(
                        "DHS encountered non-finite energy/forces at macro step %d; stopping",
                        macro + 1,
                    )
                    converged_bracket = False
                    break
                dist_after = _euclidean_distance(left, right)
                if dist_after >= dist - ZERO_NORM_TOL:
                    moving.set_positions(pre_macro_pos)
                    logger.warning(
                        "DHS bracket stalled at macro step %d (constrained_ok=%s); stopping",
                        macro + 1,
                        constrained_ok,
                    )
                    converged_bracket = False
                    break
                if move_left:
                    left_energy = updated_energy
                else:
                    right_energy = updated_energy
                _record_bracket(macro + 1)
                logger.info("DHS macro %d: dist=%.4f Å", macro + 1, dist_after)
                if dist_after <= dist_tol:
                    converged_bracket = True
                    logger.info("DHS converged at distance %.4f Å", dist_after)
                    break

        ts_guess = left if left_energy >= right_energy else right
        return run_ts_refinement(
            self,
            setup,
            ts_guess,
            calculate_frequencies=calculate_frequencies,
            validate_ts=validate_ts,
            cleanup_frequencies=cleanup_frequencies,
            require_ts=require_ts,
            prepare_result_kwargs={
                "dhs_distance": _euclidean_distance(left, right),
                "dhs_converged": converged_bracket,
            },
            search_path=search_path,
            initial_steps_taken=dhs_steps,
        )


REGISTRY.register(MultiStructureTSDHSStrategy)

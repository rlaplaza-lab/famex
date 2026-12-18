"""Dewar–Healy–Stewart (DHS) two-image bracket TS strategy."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    DEFAULT_DHS_DIST_TOL,
    DEFAULT_DHS_LARGE_STEP,
    DEFAULT_DHS_SMALL_STEP,
    DEFAULT_DHS_SWITCH_THRESH,
    DEFAULT_FMAX,
    DEFAULT_STRATEGY_STEPS,
    DEFAULT_TS_REFINEMENT_STEPS,
)
from famex.optimizers.messages import max_atomic_force
from famex.strategies.helpers import (
    copy_labeled_frame,
    refine_ts_guess_workflow,
)
from famex.strategies.kwargs_policy import DHS_RUN_KEYS, take_allowed_kwargs
from famex.strategies.neb_optimizer import apply_holonomic_force_constraints
from famex.strategies.ts import LocalTSStrategy
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


def _euclidean_distance(a: Atoms, b: Atoms) -> float:
    return float(np.linalg.norm(a.positions - b.positions))


def _project_orthogonal_to_vector(force: np.ndarray, vector: np.ndarray) -> np.ndarray:
    vec = vector.ravel()
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.asarray(force, dtype=float).copy()
    unit = vec / norm
    f = np.asarray(force, dtype=float).ravel()
    return np.asarray((f - float(np.dot(f, unit)) * unit).reshape(force.shape), dtype=np.float64)


def _constrained_tangential_force(
    atoms: Atoms,
    forces: np.ndarray,
    radial_vec: np.ndarray,
) -> np.ndarray:
    tangential = _project_orthogonal_to_vector(forces, radial_vec)
    apply_holonomic_force_constraints(atoms, tangential)
    return tangential


def distance_constrained_minimize(
    atoms: Atoms,
    pivot: Atoms,
    *,
    fmax: float = DEFAULT_FMAX,
    max_steps: int = 50,
    trust_radius: float = 0.1,
) -> bool:
    """Minimize ``atoms`` at fixed Euclidean distance from ``pivot``."""
    if trust_radius <= 0:
        msg = f"trust_radius must be positive, got {trust_radius}"
        raise ValueError(msg)

    target_dist = _euclidean_distance(atoms, pivot)
    if target_dist < 1e-8:
        return True

    pivot_pos = pivot.positions.copy()
    step_scale = 0.1
    min_step_scale = 1e-6
    max_backtracks = 8

    forces = np.asarray(atoms.get_forces(), dtype=float)
    energy = float(atoms.get_potential_energy())

    for _ in range(max_steps):
        tangential = _constrained_tangential_force(atoms, forces, atoms.positions - pivot_pos)
        if max_atomic_force(tangential) < fmax:
            return True

        tangential_norm = float(np.linalg.norm(tangential))
        if tangential_norm < 1e-12:
            return True

        base_pos = atoms.positions.copy()
        accepted = False
        trial_scale = step_scale

        for _bt in range(max_backtracks):
            step = trial_scale * tangential
            step_norm = float(np.linalg.norm(step))
            if step_norm > trust_radius:
                step = step * (trust_radius / step_norm)

            new_pos = base_pos + step
            radial = new_pos - pivot_pos
            radial_norm = float(np.linalg.norm(radial))
            if radial_norm > 1e-12:
                new_pos = pivot_pos + radial * (target_dist / radial_norm)

            atoms.set_positions(new_pos)
            trial_forces = np.asarray(atoms.get_forces(), dtype=float)
            trial_energy = float(atoms.get_potential_energy())

            if np.isfinite(trial_energy) and trial_energy <= energy + 1e-12:
                energy = trial_energy
                forces = trial_forces
                step_scale = min(1.0, trial_scale * 1.5)
                accepted = True
                break

            trial_scale *= 0.5
            if trial_scale < min_step_scale:
                break

        if not accepted:
            atoms.set_positions(base_pos)
            return False

    tangential = _constrained_tangential_force(atoms, forces, atoms.positions - pivot_pos)
    return max_atomic_force(tangential) < fmax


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

    @staticmethod
    def _pair_energies(left: Atoms, right: Atoms) -> tuple[float, float]:
        """Evaluate both bracket energies without computing forces."""
        energies = PathManager.path_energies([left, right], image_label="dhs")
        return float(energies[0]), float(energies[1])

    def run(
        self,
        atoms_list: list[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_STRATEGY_STEPS,
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        dist_tol: float = DEFAULT_DHS_DIST_TOL,
        large_step: float = DEFAULT_DHS_LARGE_STEP,
        small_step: float = DEFAULT_DHS_SMALL_STEP,
        switch_thresh: float = DEFAULT_DHS_SWITCH_THRESH,
        constrain_fmax: float = DEFAULT_FMAX,
        constrain_steps: int = 50,
        trust_radius: float = 0.1,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.validate_inputs(atoms_list)
        if len(atoms_list) != 2:
            msg = f"DHS requires exactly 2 structures, got {len(atoms_list)}"
            raise ValueError(msg)
        if large_step <= 0 or small_step <= 0:
            msg = f"DHS step sizes must be positive, got large_step={large_step}, small_step={small_step}"
            raise ValueError(msg)
        if trust_radius <= 0:
            msg = f"trust_radius must be positive, got {trust_radius}"
            raise ValueError(msg)
        if dist_tol < 0:
            msg = f"dist_tol must be non-negative, got {dist_tol}"
            raise ValueError(msg)

        left = atoms_list[0].copy()
        right = atoms_list[1].copy()
        if self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [left, right])
            StrategyUtils.ensure_charge_spin_info(left)
            StrategyUtils.ensure_charge_spin_info(right)

        run_extra = take_allowed_kwargs(kwargs, DHS_RUN_KEYS, context="ts:dhs")

        logger.info(
            "DHS start: dist=%.4f Å",
            _euclidean_distance(left, right),
        )

        max_macro = int(run_extra.get("max_macro_steps", steps))
        record_history = bool(run_extra.get("record_history", False))
        converged_bracket = False
        search_path: list[Atoms] = []

        def _record_bracket(iteration: int) -> None:
            if not record_history:
                return
            search_path.append(copy_labeled_frame(left, iteration=iteration, image=0))
            search_path.append(copy_labeled_frame(right, iteration=iteration, image=1))

        _record_bracket(0)
        left_energy, right_energy = self._pair_energies(left, right)

        for macro in range(max_macro):
            dist = _euclidean_distance(left, right)
            if dist <= dist_tol:
                converged_bracket = True
                logger.info("DHS converged at distance %.4f Å", dist)
                break

            step_size = large_step if dist > switch_thresh else small_step
            move_left = left_energy <= right_energy
            moving, pivot = (left, right) if move_left else (right, left)

            direction = pivot.positions - moving.positions
            direction_norm = float(np.linalg.norm(direction))
            if direction_norm < 1e-12:
                converged_bracket = True
                break
            actual_step = min(step_size, 0.5 * direction_norm)
            moving.set_positions(moving.positions + direction * (actual_step / direction_norm))

            constrained_ok = distance_constrained_minimize(
                moving,
                pivot,
                fmax=constrain_fmax,
                max_steps=constrain_steps,
                trust_radius=min(actual_step, trust_radius),
            )
            updated_energy = float(moving.get_potential_energy())
            if move_left:
                left_energy = updated_energy
            else:
                right_energy = updated_energy

            if not constrained_ok:
                logger.warning(
                    "DHS constrained minimization failed to converge at macro step %d; "
                    "stopping bracket search",
                    macro + 1,
                )
                converged_bracket = False
                break
            _record_bracket(macro + 1)
            dist_after = _euclidean_distance(left, right)
            logger.info(
                "DHS macro %d: dist=%.4f Å",
                macro + 1,
                dist_after,
            )
            if dist_after <= dist_tol:
                converged_bracket = True
                logger.info("DHS converged at distance %.4f Å", dist_after)
                break

        ts_guess = left if left_energy >= right_energy else right
        local_optimizer_name = str(run_extra.get("local_optimizer_name", "rfo"))
        refinement_steps = int(run_extra.get("ts_refinement_steps", DEFAULT_TS_REFINEMENT_STEPS))
        ts_run_kwargs: dict[str, Any] = {
            k: v
            for k, v in run_extra.items()
            if k
            not in {
                "local_optimizer_name",
                "max_macro_steps",
                "ts_refinement_steps",
                "record_history",
            }
        }
        if cleanup_frequencies is not None:
            ts_run_kwargs["cleanup_frequencies"] = cleanup_frequencies

        return refine_ts_guess_workflow(
            self,
            ts_guess,
            fmax=fmax,
            steps=refinement_steps,
            local_optimizer_name=local_optimizer_name,
            calculate_frequencies=calculate_frequencies,
            validate_ts=validate_ts,
            ts_run_kwargs=ts_run_kwargs,
            prepare_result_kwargs={
                "dhs_distance": _euclidean_distance(left, right),
                "dhs_converged": converged_bracket,
            },
            record_history=record_history,
            search_path=search_path if record_history and search_path else None,
            ts_strategy_cls=LocalTSStrategy,
        )


REGISTRY.register(MultiStructureTSDHSStrategy)

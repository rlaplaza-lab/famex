"""Growing string method (DE-GSM style) strategy for TS search."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.constraints import (
    has_nonlinear_holonomic_constraints,
    project_holonomic_perpendicular_force,
)
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.core.exceptions import CALCULATION_ERRORS
from famex.core.registry import REGISTRY
from famex.interpolation.band_fire import improved_tangent, normalize_flat_tangent
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    CONSTRAINT_TANGENT_NORM_FLOOR,
    DEFAULT_FMAX,
    DEFAULT_GSM_DISTANCE_THRESHOLD,
    DEFAULT_GSM_MAX_NODES,
    DEFAULT_GSM_PERP_MAX_STEPS,
    DEFAULT_GSM_PERP_THRESH_RELAXED,
    DEFAULT_GSM_REPARAM_EVERY,
    DEFAULT_GSM_REPARAM_EVERY_FULL,
    DEFAULT_GSM_STEP_SIZE,
    DEFAULT_GSM_TS_CANDIDATES,
    DEFAULT_GSM_TS_REFINEMENT_FMAX,
    DEFAULT_STRATEGY_STEPS,
    max_atomic_force,
)
from famex.strategies.helpers import (
    BatchBandEvaluator,
    coerce_step_count,
    finalize_ts_frequency_result,
    prepare_ts_run,
    profiler_section,
    resolve_cleanup_frequencies,
    resolve_require_ts,
    resolve_temperature,
    resolve_verbose,
    run_single_point_frequencies_no_cleanup,
    run_ts_refinement,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS
from famex.strategies.local import LocalMinimaStrategy
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    ZERO_NORM_TOL,
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
    require_positive_int,
    resolve_optional_param,
)

logger = get_famex_logger(__name__)

_GSM_MAX_RELAXED_GROWTH_STREAK = 2
_GSM_EARLY_GROWTH_SIZE = 6
_GSM_MAX_GROWTH_FRAC = 0.9
_GSM_FRONTIER_IMPROVE_RATIO = 0.9
_GSM_RELAXED_MULTIPLIER = 5.0
_GSM_PERP_MIN_STEP_FLOOR = 1e-4
_GSM_PERP_MIN_STEP_RATIO = 0.1
_GSM_PERP_INIT_STEP_MIN = 0.01
_GSM_PERP_INIT_FORCE_SCALE = 0.001
_GSM_PERP_STEP_GROW = 1.2
_GSM_PERP_STEP_SHRINK = 0.5
# Looser than DHS (1e-12 eV exact sphere line search) and IRC (1e-6 eV monotonic descent)
# to tolerate small numerical noise during approximate perpendicular relaxation.
_GSM_PERP_ENERGY_TOL = 1e-4


class MultiStructureGrowingStringStrategy(BaseStrategy):
    """Growing string method strategy for TS search (DE-GSM style)."""

    metadata = StrategyMetadata(
        name="ts:growing_string",
        target="ts",
        strategy="growing_string",
        description="Growing string method for TS search (DE-GSM style)",
        aliases=["growing_string", "gsm"],
        requires_multiple_structures=True,
    )

    def __init__(self, explorer: Any, profiler: Any | None = None) -> None:
        super().__init__(explorer, profiler)
        self.left_string: list[Atoms] = []
        self.right_string: list[Atoms] = []
        self.images: list[Atoms] = []
        self.reparam_in: int = 0
        self.max_nodes: int = DEFAULT_GSM_MAX_NODES
        self.sk: float = 0.0
        self.reparam_check: str = "rms"
        self.perp_thresh_relaxed: float = DEFAULT_GSM_PERP_THRESH_RELAXED
        self._perp_max_step: float = DEFAULT_GSM_STEP_SIZE
        self._reset_run_state()

    def _reset_run_state(self) -> None:
        self.supports_batch: bool | None = None
        self._last_energies: list[float] | None = None
        self._last_forces: list[np.ndarray] | None = None
        self._endpoint_eval_cache: dict[int, tuple[np.ndarray, float, np.ndarray]] = {}
        self._growth_steps: int = 0
        self._prev_frontier_perp: dict[str, float | None] = {"left": None, "right": None}
        self._relaxed_growth_streak: dict[str, int] = {"left": 0, "right": 0}
        self._energies_valid_for_current_images: bool = False
        self._perp_converged: bool = False
        self._cached_evaluator: BatchBandEvaluator | None = None
        self._cached_evaluator_len: int = -1

    @property
    def left_size(self) -> int:
        return len(self.left_string)

    @property
    def right_size(self) -> int:
        return len(self.right_string)

    @property
    def string_size(self) -> int:
        return len(self.images)

    @property
    def nodes_missing(self) -> int:
        return max(0, self.max_nodes - self.string_size)

    @property
    def fully_grown(self) -> bool:
        return self.string_size >= self.max_nodes

    @property
    def lf_ind(self) -> int:
        return self.left_size - 1

    @property
    def rf_ind(self) -> int:
        return self.left_size

    def _set_images_from_strings(self) -> None:
        self.images = self.left_string + self.right_string[::-1]

    def _eval_subset(
        self, evaluator: BatchBandEvaluator, subset: Sequence[Atoms]
    ) -> tuple[list[float], list[np.ndarray]]:
        energies, forces = evaluator.evaluate(subset)
        self.supports_batch = evaluator.supports_batch
        return energies, forces

    @property
    def full_string_image_inds(self) -> np.ndarray:
        left_inds = np.arange(self.left_size, dtype=int)
        right_inds = (
            np.arange(self.max_nodes - self.right_size, self.max_nodes, dtype=int)
            if self.right_size > 0
            else np.empty(0, dtype=int)
        )
        return np.concatenate((left_inds, right_inds))

    def get_cur_param_density(self) -> np.ndarray:
        """Arc-length parametrization of the current band, normalized to [0, 1]."""
        positions = np.stack([img.positions for img in self.images], axis=0)
        diffs = np.diff(positions, axis=0)
        norms = np.concatenate(([0.0], np.linalg.norm(diffs.reshape(len(diffs), -1), axis=1)))
        param_density = np.cumsum(norms)
        total_length = float(param_density[-1])
        if total_length <= 0.0:
            logger.warning("String length is zero, using equal spacing")
            return np.linspace(0.0, 1.0, len(self.images))
        return np.asarray(param_density / total_length, dtype=float)

    def get_tangent(
        self,
        i: int,
        energies: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate tangent vector for image ``i``."""
        nimages = len(self.images)
        if nimages < 2:
            return np.zeros(self.images[0].positions.shape, dtype=float).ravel()

        if not self.fully_grown:
            if i == self.lf_ind and i < nimages - 1:
                return normalize_flat_tangent(
                    self.images[i + 1].positions - self.images[i].positions
                )
            if i == self.rf_ind and i > 0:
                return normalize_flat_tangent(
                    self.images[i].positions - self.images[i - 1].positions
                )

        if i == 0:
            return normalize_flat_tangent(self.images[1].positions - self.images[0].positions)
        if i == nimages - 1:
            return normalize_flat_tangent(self.images[-1].positions - self.images[-2].positions)

        live_energies: np.ndarray | None = None
        if energies is not None and len(energies) == nimages:
            live_energies = np.asarray(energies, dtype=float)
        elif self._last_energies is not None and len(self._last_energies) == nimages:
            live_energies = np.asarray(self._last_energies, dtype=float)
        if live_energies is not None:
            return improved_tangent([img.positions for img in self.images], live_energies, i)

        tau_plus = normalize_flat_tangent(self.images[i + 1].positions - self.images[i].positions)
        tau_minus = normalize_flat_tangent(self.images[i].positions - self.images[i - 1].positions)
        blended = tau_plus + tau_minus
        return (
            normalize_flat_tangent(blended)
            if float(np.linalg.norm(blended)) > ZERO_NORM_TOL
            else normalize_flat_tangent(self.images[i + 1].positions - self.images[i - 1].positions)
        )

    def _perpendicular_force(
        self,
        image_i: int,
        forces: np.ndarray,
        energies: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return ``(perp_force, max_per_atom_perp)`` for a free node."""
        raw_tangent = self.get_tangent(image_i, energies=energies)
        perp = project_holonomic_perpendicular_force(self.images[image_i], forces, raw_tangent)
        return perp, max_atomic_force(perp)

    def get_new_image(self, ref_index: int) -> Atoms:
        """Create a new frontier image stepping from ``ref_index`` toward the opposite frontier."""
        new_img = copy_atoms_preserving_charge_spin(self.images[ref_index], copy_calc=True)
        tangent_ind = ref_index + 1 if ref_index <= self.lf_ind else ref_index - 1
        if not (0 <= tangent_ind < len(self.images)):
            return new_img

        distance = self.images[tangent_ind].positions - new_img.positions
        cpd = self.get_cur_param_density()
        param_diff = abs(float(cpd[ref_index] - cpd[tangent_ind]))
        step_length = (
            min(self.sk / param_diff, _GSM_MAX_GROWTH_FRAC)
            if param_diff > CONSTRAINT_TANGENT_NORM_FLOOR
            else _GSM_MAX_GROWTH_FRAC
        )
        new_img.set_positions(new_img.positions + step_length * distance)
        if new_img.calc is None and self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [new_img])
        return new_img

    def reparam_cart(self, desired_param_density: np.ndarray) -> None:
        """Reparametrize interior images simultaneously along the frozen polyline."""
        n_images = len(self.images)
        if n_images <= 2:
            return

        frozen_positions = np.stack([img.positions.copy() for img in self.images], axis=0)
        cur = self.get_cur_param_density()
        desired = np.asarray(desired_param_density, dtype=float)

        for i in range(1, n_images - 1):
            target_s = float(np.clip(desired[i], 0.0, 1.0))
            seg = max(0, min(int(np.searchsorted(cur, target_s, side="right")) - 1, n_images - 2))
            ds = float(cur[seg + 1] - cur[seg])
            frac = float(
                np.clip((target_s - float(cur[seg])) / ds if ds > ZERO_NORM_TOL else 0.0, 0.0, 1.0)
            )
            self.images[i].set_positions(
                (1.0 - frac) * frozen_positions[seg] + frac * frozen_positions[seg + 1]
            )
        self._energies_valid_for_current_images = False

    def reparametrize(
        self,
        perp_thresh: float = DEFAULT_FMAX,
        reparam_every: int = DEFAULT_GSM_REPARAM_EVERY,
        reparam_every_full: int = DEFAULT_GSM_REPARAM_EVERY_FULL,
    ) -> bool:
        """Grow converged frontier nodes and periodically reparametrize the band."""
        self.reparam_in -= 1

        if not self.fully_grown and self._last_forces:
            last_forces = self._last_forces
            live_energies = (
                self._last_energies
                if self._last_energies is not None and len(self._last_energies) == len(self.images)
                else None
            )
            lf, rf_force_idx = self.lf_ind, self.rf_ind

            def _frontier_metric(idx: int) -> float | None:
                if idx >= len(last_forces):
                    return None
                pf = self._perpendicular_force(idx, last_forces[idx], energies=live_energies)[
                    0
                ].ravel()
                return (
                    float(np.linalg.norm(pf))
                    if self.reparam_check == "norm"
                    else float(np.sqrt(np.mean(pf**2)))
                )

            lf_val = _frontier_metric(lf)
            rf_val = _frontier_metric(rf_force_idx)
            prev_frontier = self._prev_frontier_perp
            relaxed_streak = self._relaxed_growth_streak

            def _frontier_ready(cur_val: float | None, side: str) -> bool:
                if cur_val is None:
                    return False
                prev_val = prev_frontier.get(side)
                prev_frontier[side] = cur_val
                strict = cur_val <= perp_thresh
                improved = prev_val is not None and cur_val < prev_val * _GSM_FRONTIER_IMPROVE_RATIO
                relaxed = False
                if not strict and relaxed_streak.get(side, 0) < _GSM_MAX_RELAXED_GROWTH_STREAK:
                    if self.string_size < _GSM_EARLY_GROWTH_SIZE:
                        relaxed = cur_val <= self.perp_thresh_relaxed
                    elif improved and cur_val <= max(
                        self.perp_thresh_relaxed,
                        perp_thresh * _GSM_RELAXED_MULTIPLIER,
                    ):
                        relaxed = True
                if strict:
                    relaxed_streak[side] = 0
                elif relaxed:
                    relaxed_streak[side] = 0 if improved else relaxed_streak.get(side, 0) + 1
                return strict or relaxed

            rf = rf_force_idx
            if _frontier_ready(lf_val, "left"):
                self.left_string.append(self.get_new_image(lf))
                self._set_images_from_strings()
                self._energies_valid_for_current_images = False
                prev_frontier["left"] = None
                logger.info("Added new left frontier node.")
                self.reparam_in = 0
                rf = self.rf_ind

            if (not self.fully_grown) and _frontier_ready(rf_val, "right"):
                self.right_string.append(self.get_new_image(rf))
                self._set_images_from_strings()
                self._energies_valid_for_current_images = False
                prev_frontier["right"] = None
                logger.info("Added new right frontier node.")
                self.reparam_in = 0

        if self.reparam_in > 0:
            return False

        self.reparam_cart(self.sk * self.full_string_image_inds)
        self.reparam_in = reparam_every_full if self.fully_grown else reparam_every
        return True

    def optimize_perpendicular(
        self, fmax: float, max_steps: int = DEFAULT_GSM_PERP_MAX_STEPS
    ) -> tuple[list[float], list[np.ndarray], int]:
        """Optimize free interior nodes perpendicular to the path tangent."""
        if self._cached_evaluator is None or self._cached_evaluator_len != len(self.images):
            self._cached_evaluator = BatchBandEvaluator.for_images(
                self.images, enabled=self.supports_batch, profiler=self.profiler
            )
            self._cached_evaluator_len = len(self.images)
        evaluator = self._cached_evaluator
        self.supports_batch = evaluator.supports_batch
        free_indices = list(range(1, len(self.images) - 1))
        if not free_indices:
            energies, forces_list = self._eval_subset(evaluator, self.images)
            return energies, forces_list, 0

        last_energies = self._last_energies
        last_forces = self._last_forces
        can_reuse = (
            self._energies_valid_for_current_images
            and last_energies is not None
            and last_forces is not None
            and len(last_energies) == len(self.images)
            and len(last_forces) == len(self.images)
        )
        node_energies: dict[int, float] = {}
        node_forces: dict[int, np.ndarray] = {}
        if can_reuse and last_energies is not None and last_forces is not None:
            for i in range(len(self.images)):
                node_energies[i] = float(last_energies[i])
                node_forces[i] = np.asarray(last_forces[i], dtype=float).copy()
            band_energies = [node_energies[i] for i in range(len(self.images))]
        else:
            n_images = len(self.images)
            endpoint_slots = (0, n_images - 1) if n_images > 1 else (0,)
            uncached_eps: list[tuple[int, int, np.ndarray]] = []
            for slot_key, ep_idx in enumerate(endpoint_slots):
                pos = self.images[ep_idx].positions
                cached = self._endpoint_eval_cache.get(slot_key)
                if cached is None or not np.array_equal(cached[0], pos):
                    uncached_eps.append((slot_key, ep_idx, pos.copy()))
            eval_indices = [
                *(ep_idx for _, ep_idx, _ in uncached_eps if ep_idx not in free_indices),
                *free_indices,
            ]
            energies, forces_list = self._eval_subset(
                evaluator, [self.images[i] for i in eval_indices]
            )
            ep_lookup = {
                ep_idx: (slot_key, pos_copy) for slot_key, ep_idx, pos_copy in uncached_eps
            }
            for local_i, image_i in enumerate(eval_indices):
                e_val = float(energies[local_i])
                f_arr = np.asarray(forces_list[local_i], dtype=float)
                node_energies[image_i] = e_val
                node_forces[image_i] = f_arr
                if image_i in ep_lookup:
                    slot_key, pos_copy = ep_lookup[image_i]
                    self._endpoint_eval_cache[slot_key] = (pos_copy, e_val, f_arr)
            band_energies, _ = self._assemble_band_evaluations(
                node_energies, node_forces, evaluator
            )

        max_step_size = float(self._perp_max_step)
        min_step_size = min(_GSM_PERP_MIN_STEP_FLOOR, _GSM_PERP_MIN_STEP_RATIO * max_step_size)
        active: dict[int, dict[str, Any]] = {}
        if not all(np.isfinite(e) for e in band_energies):
            logger.warning(
                "GSM initial band contains non-finite energies; skipping perpendicular steps"
            )
            return band_energies, [node_forces[i] for i in range(len(self.images))], 0
        for image_i in free_indices:
            if not bool(np.all(np.isfinite(node_forces[image_i]))):
                logger.warning("GSM image %d has non-finite initial forces; skipping node", image_i)
                continue
            perp0, max_perp = self._perpendicular_force(
                image_i, node_forces[image_i], energies=band_energies
            )
            if np.isfinite(max_perp) and max_perp >= fmax:
                active[image_i] = {
                    "step_size": min(
                        max_step_size,
                        max(_GSM_PERP_INIT_STEP_MIN, max_perp * _GSM_PERP_INIT_FORCE_SCALE),
                    ),
                    "previous_energy": node_energies[image_i],
                    "forces": node_forces[image_i],
                    "perp": perp0,
                    "max_perp": max_perp,
                }

        def _revert_and_shrink(img_idx: int, old_pos: np.ndarray) -> None:
            self.images[img_idx].set_positions(old_pos)
            new_step = float(active[img_idx]["step_size"]) * _GSM_PERP_STEP_SHRINK
            if new_step < min_step_size:
                del active[img_idx]
            else:
                active[img_idx]["step_size"] = new_step

        micro_steps = 0
        for step_idx in range(max_steps):
            if not active:
                break
            live_energies = [node_energies[i] for i in range(len(self.images))]
            pending_steps: dict[int, np.ndarray] = {}
            old_positions: dict[int, np.ndarray] = {}
            for image_i, state in list(active.items()):
                if step_idx == 0 and "perp" in state:
                    perp, max_perp = state.pop("perp"), state.pop("max_perp")
                else:
                    perp, max_perp = self._perpendicular_force(
                        image_i, state["forces"], energies=live_energies
                    )
                perp_norm = float(np.linalg.norm(perp))
                if (
                    not np.isfinite(max_perp)
                    or max_perp < fmax
                    or not np.isfinite(perp_norm)
                    or perp_norm < CONSTRAINT_TANGENT_NORM_FLOOR
                ):
                    del active[image_i]
                    continue
                pending_steps[image_i] = float(state["step_size"]) * (perp / perp_norm)

            for image_i, step in pending_steps.items():
                atoms = self.images[image_i]
                old_positions[image_i] = atoms.positions.copy()
                atoms.set_positions(atoms.positions + step)

            if not active:
                break

            eval_indices = list(active.keys())
            try:
                new_energies, new_forces = self._eval_subset(
                    evaluator, [self.images[i] for i in eval_indices]
                )
            except CALCULATION_ERRORS as exc:
                logger.warning("GSM perpendicular batch failed; reverting step: %s", exc)
                for image_i in eval_indices:
                    _revert_and_shrink(image_i, old_positions[image_i])
                continue

            step_accepted = False
            for local_i, image_i in enumerate(eval_indices):
                new_energy = float(new_energies[local_i])
                new_force_arr = np.asarray(new_forces[local_i], dtype=float)
                delta_e = new_energy - float(active[image_i]["previous_energy"])
                if (
                    np.isfinite(new_energy)
                    and bool(np.all(np.isfinite(new_force_arr)))
                    and delta_e <= _GSM_PERP_ENERGY_TOL
                ):
                    if delta_e < 0.0:
                        active[image_i]["step_size"] = min(
                            max_step_size, float(active[image_i]["step_size"]) * _GSM_PERP_STEP_GROW
                        )
                    active[image_i]["previous_energy"] = new_energy
                    active[image_i]["forces"] = new_force_arr
                    node_energies[image_i] = new_energy
                    node_forces[image_i] = new_force_arr
                    step_accepted = True
                else:
                    _revert_and_shrink(image_i, old_positions[image_i])
            if step_accepted:
                micro_steps += 1

        final_energies, final_forces = self._assemble_band_evaluations(
            node_energies, node_forces, evaluator
        )
        return final_energies, final_forces, micro_steps

    def _assemble_band_evaluations(
        self,
        node_energies: dict[int, float],
        node_forces: dict[int, np.ndarray],
        evaluator: BatchBandEvaluator,
    ) -> tuple[list[float], list[np.ndarray]]:
        """Combine tracked interior evaluations with cached fixed-endpoint evaluations."""
        n_images = len(self.images)
        endpoint_slots = (0, n_images - 1) if n_images > 1 else (0,)
        uncached: list[tuple[int, int, np.ndarray]] = []
        for slot_key, img_idx in enumerate(endpoint_slots):
            pos = self.images[img_idx].positions
            cached = self._endpoint_eval_cache.get(slot_key)
            if cached is not None and np.array_equal(cached[0], pos):
                node_energies[img_idx], node_forces[img_idx] = cached[1], cached[2]
            else:
                uncached.append((slot_key, img_idx, pos.copy()))

        if uncached:
            ep_energies, ep_forces = self._eval_subset(
                evaluator, [self.images[img_idx] for _, img_idx, _ in uncached]
            )
            for (slot_key, img_idx, pos_copy), energy_val, force_val in zip(
                uncached, ep_energies, ep_forces, strict=True
            ):
                e_f, f_arr = float(energy_val), np.asarray(force_val, dtype=float)
                self._endpoint_eval_cache[slot_key] = (pos_copy, e_f, f_arr)
                node_energies[img_idx], node_forces[img_idx] = e_f, f_arr

        return (
            [node_energies[i] for i in range(n_images)],
            [node_forces[i] for i in range(n_images)],
        )

    def _initialize_growth_strings(
        self, reactant: Atoms, product: Atoms, reparam_every: int
    ) -> None:
        self._reset_run_state()

        left_ep = copy_atoms_preserving_charge_spin(reactant, copy_calc=True)
        right_ep = copy_atoms_preserving_charge_spin(product, copy_calc=True)
        self.left_string, self.right_string = [left_ep], [right_ep]
        self._set_images_from_strings()

        if self.explorer is not None:
            missing = [img for img in self.images if img.calc is None]
            if missing:
                PathManager.attach_calculators(self.explorer, missing)

        self.reparam_in = reparam_every
        if self.nodes_missing > 0:
            self.left_string.append(self.get_new_image(self.lf_ind))
            self._set_images_from_strings()
            if self.nodes_missing > 0:
                self.right_string.append(self.get_new_image(self.rf_ind))
                self._set_images_from_strings()

    def _run_growth_and_reparam_loop(
        self,
        *,
        fmax: float,
        max_steps: int,
        perp_thresh: float,
        perp_max_steps: int,
        reparam_every: int,
        reparam_every_full: int,
        distance_threshold: float,
    ) -> bool:
        strings_met = False

        def _check_strings_met() -> bool:
            if self.fully_grown:
                return True
            if not self.left_string or not self.right_string:
                return False
            diff = self.left_string[-1].positions - self.right_string[-1].positions
            max_disp = float(np.max(np.linalg.norm(diff, axis=1))) if diff.size else 0.0
            return max_disp < distance_threshold and self.string_size >= min(
                _GSM_EARLY_GROWTH_SIZE, self.max_nodes // 2
            )

        for iteration in range(max_steps):
            was_fully_grown = self.fully_grown
            energies, forces_list, perp_steps = self.optimize_perpendicular(
                fmax, max_steps=perp_max_steps
            )
            step_inc = max(1, perp_steps)
            self._growth_steps += step_inc
            if self.profiler is not None:
                self.profiler.increment_call("optimizer_steps", step_inc)
            self._energies_valid_for_current_images = True
            self._last_energies = energies
            self._last_forces = forces_list

            strings_met = _check_strings_met()

            if was_fully_grown or strings_met:
                if all(np.isfinite(e) for e in energies) and all(
                    bool(np.all(np.isfinite(forces_list[i])))
                    for i in range(1, len(self.images) - 1)
                ):
                    perp_vals = [
                        self._perpendicular_force(i, forces_list[i], energies=energies)[1]
                        for i in range(1, len(self.images) - 1)
                    ]
                    if all(np.isfinite(v) for v in perp_vals):
                        max_interior_perp = max(perp_vals, default=0.0)
                        if max_interior_perp < fmax:
                            self._perp_converged = True
                            logger.info(
                                "Growing String: Full-string perpendicular forces converged (%.6f < %.6f)",
                                max_interior_perp,
                                fmax,
                            )
                            break

            if iteration + 1 < max_steps:
                self.reparametrize(perp_thresh, reparam_every, reparam_every_full)
                strings_met = _check_strings_met()

            if (iteration + 1) % 10 == 0 and logger.isEnabledFor(logging.INFO) and energies:
                e_arr = np.asarray(energies, dtype=float)
                hei = int(np.argmax(e_arr))
                logger.info(
                    "Growing String: iter %d, string=%d+%d, HEI=%02d/%02d, barrier=%.2f eV",
                    iteration + 1,
                    self.left_size,
                    self.right_size,
                    hei + 1,
                    e_arr.size,
                    float(e_arr[hei] - e_arr[0]),
                )

        return strings_met

    def run(
        self,
        atoms_list: list[Atoms],
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        require_ts: bool | None = None,
        *,
        npoints: int = DEFAULT_GSM_MAX_NODES,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_STRATEGY_STEPS,
        perp_thresh: float | None = None,
        perp_thresh_relaxed: float = DEFAULT_GSM_PERP_THRESH_RELAXED,
        perp_max_steps: int = DEFAULT_GSM_PERP_MAX_STEPS,
        reparam_every: int = DEFAULT_GSM_REPARAM_EVERY,
        reparam_every_full: int = DEFAULT_GSM_REPARAM_EVERY_FULL,
        optimize_endpoints: bool = True,
        refine_ts: bool = True,
        reparam_check: str = "rms",
        distance_threshold: float = DEFAULT_GSM_DISTANCE_THRESHOLD,
        step_size: float = DEFAULT_GSM_STEP_SIZE,
        cleanup_frequencies: bool | None = None,
        ts_refinement_fmax: float | None = None,
        ts_refinement_steps: int | None = None,
        ts_refinement_candidates: int = DEFAULT_GSM_TS_CANDIDATES,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run growing string method TS search from reactant and product endpoints."""
        if len(atoms_list) != 2:
            self.validate_inputs(atoms_list)
            raise ValueError(
                f"Growing string method requires exactly 2 Atoms objects, got {len(atoms_list)}"
            )

        do_refine = bool(refine_ts)
        setup = prepare_ts_run(
            self,
            atoms_list,
            fmax=fmax,
            steps=steps,
            kwargs=kwargs,
            allowed_keys=LOCAL_OPTIMIZATION_RUN_KEYS,
            context="ts:growing_string",
            ts_refinement_steps=ts_refinement_steps,
            ts_refinement_fmax=ts_refinement_fmax,
            default_refinement_fmax=min(
                require_positive_float("fmax", fmax), DEFAULT_GSM_TS_REFINEMENT_FMAX
            ),
            validate_ts_setup=do_refine,
        )
        fmax_val = setup.fmax
        steps_val = setup.steps
        run_extra = setup.run_extra
        self.max_nodes = require_int_at_least("npoints", npoints, 3)
        perp_thresh_val = resolve_optional_param(
            perp_thresh, fmax_val, require_positive_float, "perp_thresh"
        )
        self.perp_thresh_relaxed = require_positive_float(
            "perp_thresh_relaxed", perp_thresh_relaxed
        )
        perp_max_steps_val = require_positive_int("perp_max_steps", perp_max_steps)
        reparam_every_val = require_positive_int("reparam_every", reparam_every)
        reparam_every_full_val = require_positive_int("reparam_every_full", reparam_every_full)
        distance_threshold_val = require_non_negative_float(
            "distance_threshold", distance_threshold
        )
        self._perp_max_step = require_positive_float("step_size", step_size)
        self.reparam_check = str(reparam_check)
        if self.reparam_check not in {"rms", "norm"}:
            raise ValueError(f"reparam_check must be 'rms' or 'norm', got {self.reparam_check!r}")
        self.sk = 1.0 / max(self.max_nodes - 1, 1)

        max_candidates = require_positive_int("ts_refinement_candidates", ts_refinement_candidates)

        resolved_require_ts = resolve_require_ts(require_ts, self.explorer)
        record_history = setup.record_history

        if self.profiler is not None:
            self.profiler.snapshot_memory()

        reactant, product = PathManager.prepare_constrained_endpoints(self.explorer, atoms_list)
        endpoint_steps = 0
        if optimize_endpoints:
            ep_opt = (
                "sella"
                if any(has_nonlinear_holonomic_constraints(ep) for ep in (reactant, product))
                else "lbfgs"
            )
            opt_res = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler).run(
                [reactant, product],
                fmax=fmax_val,
                steps=steps_val,
                local_optimizer_name=ep_opt,
                calculate_frequencies=False,
                cleanup_frequencies=False,
                verbose=resolve_verbose(run_extra, self.explorer),
                use_explorer_optimizer_kwargs=False,
            )
            opt_pair = opt_res["optimized_atoms"]
            reactant, product = cast(Atoms, opt_pair[0]), cast(Atoms, opt_pair[1])
            raw_ep_steps = opt_res.get("steps_taken")
            endpoint_steps = sum(
                coerce_step_count(s)
                for s in (raw_ep_steps if isinstance(raw_ep_steps, list) else [raw_ep_steps])
            )
        elif self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [reactant, product])

        self._initialize_growth_strings(reactant, product, reparam_every_val)
        self._growth_steps += endpoint_steps
        with profiler_section(self.profiler, "growing_string"):
            strings_met = self._run_growth_and_reparam_loop(
                fmax=fmax_val,
                max_steps=steps_val,
                perp_thresh=perp_thresh_val,
                perp_max_steps=perp_max_steps_val,
                reparam_every=reparam_every_val,
                reparam_every_full=reparam_every_full_val,
                distance_threshold=distance_threshold_val,
            )

        self._set_images_from_strings()
        full_path = list(self.images)
        energies = (
            list(self._last_energies)
            if (
                self._energies_valid_for_current_images
                and self._last_energies is not None
                and len(self._last_energies) == len(full_path)
            )
            else PathManager.path_energies(full_path, image_label="growing-string")
        )
        if not any(np.isfinite(e) for e in energies):
            raise RuntimeError("Growing String path produced no finite image energies")
        ts_candidates = PathManager.rank_ts_candidate_indices(energies)
        logger.info(
            "Growing String: Selected TS guess at image %s (E = %.6f eV)",
            ts_candidates[0][0],
            ts_candidates[0][1],
        )
        extra_result = {
            "trajectory": full_path,
            "forward_string": self.left_string,
            "backward_string": self.right_string,
            "strings_met": strings_met,
            "perp_converged": self._perp_converged,
            "string_converged": bool(strings_met and self._perp_converged),
        }

        if do_refine:
            return run_ts_refinement(
                self,
                setup,
                [full_path[idx] for idx, _ in ts_candidates],
                calculate_frequencies=calculate_frequencies,
                validate_ts=validate_ts,
                cleanup_frequencies=cleanup_frequencies,
                require_ts=resolved_require_ts,
                prepare_result_kwargs=extra_result,
                search_path=full_path,
                initial_steps_taken=self._growth_steps,
                max_candidates=max_candidates,
            )

        ts_structure = full_path[ts_candidates[0][0]]
        result = self.prepare_result(
            ts_structure,
            steps_taken=self._growth_steps,
            converged=bool(strings_met and self._perp_converged),
            **extra_result,
        )
        if record_history:
            result["search_path"] = [img.copy() for img in full_path]
        temperature = resolve_temperature(run_extra)
        effective_cleanup = resolve_cleanup_frequencies(cleanup_frequencies, self.explorer)
        precomputed_freq = run_single_point_frequencies_no_cleanup(
            ts_structure,
            self.explorer,
            calculate_frequencies=calculate_frequencies,
            cleanup_frequencies=effective_cleanup,
            temperature=temperature,
            context="ts:growing_string with refine_ts=False",
            profiler=self.profiler,
        )
        finalize_ts_frequency_result(
            result,
            ts_structure,
            self.explorer,
            validate_ts=validate_ts,
            require_ts=resolved_require_ts,
            freq_analysis=precomputed_freq,
            check_converged=(False if not result["converged"] else None),
            temperature=temperature,
            publish_frequency_fields=bool(calculate_frequencies or effective_cleanup),
        )
        return self._merge_profiler_results(result)


REGISTRY.register(MultiStructureGrowingStringStrategy)

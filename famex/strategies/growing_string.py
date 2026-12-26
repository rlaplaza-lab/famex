"""Growing string method (DE-GSM style) strategy for TS search."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, TypeVar, cast

import numpy as np
from ase import Atoms

from famex.constraints import project_holonomic_perpendicular_force
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.interpolation.band_fire import improved_tangent, normalize_flat_tangent
from famex.io.geometry import copy_atoms_with_calc
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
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
    DEFAULT_TS_REFINEMENT_STEPS,
    ZERO_NORM_TOL,
    max_atomic_force,
)
from famex.strategies.helpers import (
    BatchBandEvaluator,
    finalize_ts_frequency_result,
    profiler_section,
    refine_ts_guess_workflow,
    resolve_and_validate_ts_setup,
    resolve_cleanup_frequencies,
    resolve_require_ts,
    resolve_temperature,
    resolve_verbose,
    run_frequency_analysis_for_atoms,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs
from famex.strategies.local import LocalMinimaStrategy
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)

_T = TypeVar("_T")

_GSM_MAX_RELAXED_GROWTH_STREAK = 2
_GSM_EARLY_GROWTH_SIZE = 6
_GSM_PARAM_DIFF_TOL = 1e-10
_GSM_MAX_GROWTH_FRAC = 0.9
_GSM_FRONTIER_IMPROVE_RATIO = 0.9
_GSM_RELAXED_MULTIPLIER = 5.0
_GSM_PERP_MIN_STEP_FLOOR = 1e-4
_GSM_PERP_INIT_STEP_MIN = 0.01
_GSM_PERP_INIT_FORCE_SCALE = 0.001
_GSM_PERP_ZERO_FORCE_TOL = 1e-10
_GSM_PERP_STEP_GROW = 1.2
_GSM_PERP_STEP_SHRINK = 0.5
# Looser than DHS (1e-12 eV exact sphere line search) and IRC (1e-6 eV monotonic descent)
# to tolerate small numerical noise during approximate perpendicular relaxation.
_GSM_PERP_ENERGY_TOL = 1e-4


def _resolve_param(name: str, value: Any, default: _T, validator: Callable[[str, Any], _T]) -> _T:
    return default if value is None else validator(name, value)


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
        self.all_energies: list[list[float]] = []
        self.all_forces: list[list[np.ndarray]] = []
        self.reparam_in: int = 0
        self.max_nodes: int = DEFAULT_GSM_MAX_NODES
        self.sk: float = 0.0
        self.reparam_check: str = "rms"
        self.perp_thresh_relaxed: float = DEFAULT_GSM_PERP_THRESH_RELAXED
        self.supports_batch: bool | None = None
        self._endpoint_eval_cache: dict[int, tuple[np.ndarray, float, np.ndarray]] = {}
        self._growth_steps: int = 0
        self._perp_max_step: float = DEFAULT_GSM_STEP_SIZE
        self._prev_frontier_perp: dict[str, float | None] = {"left": None, "right": None}
        self._relaxed_growth_streak: dict[str, int] = {"left": 0, "right": 0}
        self._energies_valid_for_current_images: bool = False
        self._perp_converged: bool = False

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
        right_inds = np.arange(self.max_nodes, dtype=int)[-self.right_size :]
        return np.concatenate((left_inds, right_inds))

    def get_cur_param_density(self) -> np.ndarray:
        """Arc-length parametrization of the current band, normalized to [0, 1]."""
        if len(self.images) < 2:
            return np.array([0.0, 1.0])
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
        elif self.all_energies and len(self.all_energies[-1]) == nimages:
            live_energies = np.asarray(self.all_energies[-1], dtype=float)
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
        new_img = copy_atoms_with_calc(self.images[ref_index])
        tangent_ind = ref_index + 1 if ref_index <= self.lf_ind else ref_index - 1
        if not (0 <= tangent_ind < len(self.images)):
            return new_img

        distance = self.images[tangent_ind].positions - new_img.positions
        cpd = self.get_cur_param_density()
        param_diff = (
            abs(float(cpd[ref_index] - cpd[tangent_ind]))
            if len(cpd) > max(ref_index, tangent_ind)
            else 0.0
        )
        step_length = min(
            self.sk / param_diff if param_diff > _GSM_PARAM_DIFF_TOL else self.sk * 10.0,
            _GSM_MAX_GROWTH_FRAC,
        )
        new_img.set_positions(new_img.positions + step_length * distance)

        if self.explorer is not None:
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

        if not self.fully_grown and self.all_forces:
            last_forces = self.all_forces[-1]
            live_energies = (
                self.all_energies[-1]
                if self.all_energies and len(self.all_energies[-1]) == len(self.images)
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

    def _rank_ts_guess_candidates(
        self, full_path: list[Atoms], energies: list[float]
    ) -> list[tuple[int, float]]:
        """Rank interior images: local energy peaks first, then remaining interior by energy."""
        ranked = PathManager.rank_ts_candidate_indices(energies)
        if not ranked:
            mid = len(full_path) // 2
            return [(mid, energies[mid] if mid < len(energies) else 0.0)]
        logger.info(
            "Growing String: Selected TS guess at image %s (E = %.6f eV)",
            ranked[0][0],
            ranked[0][1],
        )
        return ranked

    def optimize_perpendicular(
        self, fmax: float, max_steps: int = DEFAULT_GSM_PERP_MAX_STEPS
    ) -> tuple[list[float], list[np.ndarray]]:
        """Optimize free interior nodes perpendicular to the path tangent."""
        evaluator = BatchBandEvaluator.for_images(
            self.images, enabled=self.supports_batch, profiler=self.profiler
        )
        self.supports_batch = evaluator.supports_batch
        free_indices = list(range(1, len(self.images) - 1))
        if not free_indices:
            return self._eval_subset(evaluator, self.images)

        can_reuse = (
            self._energies_valid_for_current_images
            and self.all_energies
            and self.all_forces
            and len(self.all_energies[-1]) == len(self.images)
            and len(self.all_forces[-1]) == len(self.images)
        )
        node_energies: dict[int, float] = {}
        node_forces: dict[int, np.ndarray] = {}
        if can_reuse:
            for i in range(len(self.images)):
                node_energies[i] = float(self.all_energies[-1][i])
                node_forces[i] = np.asarray(self.all_forces[-1][i], dtype=float).copy()
            band_energies = [node_energies[i] for i in range(len(self.images))]
        else:
            energies, forces_list = self._eval_subset(
                evaluator, [self.images[i] for i in free_indices]
            )
            for local_i, image_i in enumerate(free_indices):
                node_energies[image_i] = float(energies[local_i])
                node_forces[image_i] = np.asarray(forces_list[local_i], dtype=float)
            band_energies, _ = self._assemble_band_evaluations(
                node_energies, node_forces, evaluator
            )

        max_step_size = float(self._perp_max_step)
        min_step_size = min(_GSM_PERP_MIN_STEP_FLOOR, 0.1 * max_step_size)
        active: dict[int, dict[str, Any]] = {}
        for image_i in free_indices:
            perp0, max_perp = self._perpendicular_force(
                image_i, node_forces[image_i], energies=band_energies
            )
            if max_perp >= fmax:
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
                    or perp_norm < _GSM_PERP_ZERO_FORCE_TOL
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
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                logger.warning("GSM perpendicular batch failed; reverting step: %s", exc)
                for image_i in eval_indices:
                    self.images[image_i].set_positions(old_positions[image_i])
                    new_step = float(active[image_i]["step_size"]) * _GSM_PERP_STEP_SHRINK
                    if new_step < min_step_size:
                        del active[image_i]
                    else:
                        active[image_i]["step_size"] = new_step
                continue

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
                else:
                    self.images[image_i].set_positions(old_positions[image_i])
                    new_step = float(active[image_i]["step_size"]) * _GSM_PERP_STEP_SHRINK
                    if new_step < min_step_size:
                        del active[image_i]
                    else:
                        active[image_i]["step_size"] = new_step

        return self._assemble_band_evaluations(node_energies, node_forces, evaluator)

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
        self.supports_batch = None
        self.all_energies = []
        self.all_forces = []
        self._endpoint_eval_cache = {}
        self._growth_steps = 0
        self._prev_frontier_perp = {"left": None, "right": None}
        self._relaxed_growth_streak = {"left": 0, "right": 0}
        self._energies_valid_for_current_images = False
        self._perp_converged = False

        left_ep = copy_atoms_with_calc(reactant)
        right_ep = copy_atoms_with_calc(product)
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
            distance = float(
                np.linalg.norm(self.left_string[-1].positions - self.right_string[-1].positions)
            )
            return distance < distance_threshold and self.string_size >= min(
                _GSM_EARLY_GROWTH_SIZE, self.max_nodes // 2
            )

        for iteration in range(max_steps):
            was_fully_grown = self.fully_grown
            energies, forces_list = self.optimize_perpendicular(fmax, max_steps=perp_max_steps)
            self._growth_steps += 1
            if self.profiler is not None:
                self.profiler.increment_call("optimizer_steps", 1)
            self._energies_valid_for_current_images = True
            self.all_energies = [*self.all_energies[-1:], energies]
            self.all_forces = [*self.all_forces[-1:], forces_list]

            if not strings_met and _check_strings_met():
                strings_met = True

            if was_fully_grown or strings_met:
                max_interior_perp = max(
                    (
                        self._perpendicular_force(i, forces_list[i], energies=energies)[1]
                        for i in range(1, len(self.images) - 1)
                    ),
                    default=0.0,
                )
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
                if not strings_met and _check_strings_met():
                    strings_met = True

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
        npoints: int | None = None,
        max_images: int | None = None,
        fmax: float | None = DEFAULT_FMAX,
        steps: int | None = DEFAULT_STRATEGY_STEPS,
        perp_thresh: float | None = None,
        perp_thresh_relaxed: float | None = DEFAULT_GSM_PERP_THRESH_RELAXED,
        perp_max_steps: int | None = DEFAULT_GSM_PERP_MAX_STEPS,
        reparam_every: int | None = DEFAULT_GSM_REPARAM_EVERY,
        reparam_every_full: int | None = DEFAULT_GSM_REPARAM_EVERY_FULL,
        optimize_endpoints: bool | None = True,
        refine_ts: bool | None = True,
        reparam_check: str | None = "rms",
        distance_threshold: float | None = DEFAULT_GSM_DISTANCE_THRESHOLD,
        step_size: float | None = DEFAULT_GSM_STEP_SIZE,
        cleanup_frequencies: bool | None = None,
        ts_refinement_fmax: float | None = None,
        ts_refinement_steps: int | None = None,
        ts_refinement_candidates: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run growing string method TS search from reactant and product endpoints."""
        self.validate_inputs(atoms_list)
        if len(atoms_list) != 2:
            raise ValueError(
                f"Growing string method requires exactly 2 Atoms objects, got {len(atoms_list)}"
            )

        run_extra = take_allowed_kwargs(
            kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context="ts:growing_string"
        )
        raw_nodes = max_images if max_images is not None else npoints
        self.max_nodes = require_int_at_least(
            "npoints / max_images", DEFAULT_GSM_MAX_NODES if raw_nodes is None else raw_nodes, 3
        )
        fmax_val = _resolve_param("fmax", fmax, DEFAULT_FMAX, require_positive_float)
        steps_val = _resolve_param(
            "steps", steps, DEFAULT_STRATEGY_STEPS, lambda n, v: require_int_at_least(n, v, 0)
        )
        perp_thresh_val = _resolve_param(
            "perp_thresh", perp_thresh, fmax_val, require_positive_float
        )
        self.perp_thresh_relaxed = _resolve_param(
            "perp_thresh_relaxed",
            perp_thresh_relaxed,
            DEFAULT_GSM_PERP_THRESH_RELAXED,
            require_positive_float,
        )
        perp_max_steps_val = _resolve_param(
            "perp_max_steps", perp_max_steps, DEFAULT_GSM_PERP_MAX_STEPS, require_positive_int
        )
        reparam_every_val = _resolve_param(
            "reparam_every", reparam_every, DEFAULT_GSM_REPARAM_EVERY, require_positive_int
        )
        reparam_every_full_val = _resolve_param(
            "reparam_every_full",
            reparam_every_full,
            DEFAULT_GSM_REPARAM_EVERY_FULL,
            require_positive_int,
        )
        distance_threshold_val = _resolve_param(
            "distance_threshold",
            distance_threshold,
            DEFAULT_GSM_DISTANCE_THRESHOLD,
            require_non_negative_float,
        )
        self._perp_max_step = _resolve_param(
            "step_size", step_size, DEFAULT_GSM_STEP_SIZE, require_positive_float
        )
        self.reparam_check = "rms" if reparam_check is None else str(reparam_check)
        if self.reparam_check not in {"rms", "norm"}:
            raise ValueError(f"reparam_check must be 'rms' or 'norm', got {self.reparam_check!r}")
        self.sk = 1.0 / max(self.max_nodes - 1, 1)

        ref_fmax = _resolve_param(
            "ts_refinement_fmax",
            ts_refinement_fmax,
            min(fmax_val, DEFAULT_GSM_TS_REFINEMENT_FMAX),
            require_positive_float,
        )
        ref_steps = _resolve_param(
            "ts_refinement_steps",
            ts_refinement_steps,
            DEFAULT_TS_REFINEMENT_STEPS,
            lambda n, v: require_int_at_least(n, v, 0),
        )
        max_candidates = _resolve_param(
            "ts_refinement_candidates",
            ts_refinement_candidates,
            DEFAULT_GSM_TS_CANDIDATES,
            require_positive_int,
        )

        resolved_require_ts = resolve_require_ts(require_ts, self.explorer)
        do_refine = True if refine_ts is None else bool(refine_ts)
        local_optimizer_name = (
            resolve_and_validate_ts_setup(self.explorer, run_extra) if do_refine else ""
        )
        record_history = bool(run_extra.get("record_history", False))

        if self.profiler is not None:
            self.profiler.snapshot_memory()

        reactant, product = PathManager.prepare_constrained_endpoints(self.explorer, atoms_list)
        if True if optimize_endpoints is None else bool(optimize_endpoints):
            opt_res = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler).run(
                [reactant, product],
                fmax=fmax_val,
                steps=DEFAULT_STRATEGY_STEPS,
                local_optimizer_name="lbfgs",
                calculate_frequencies=False,
                cleanup_frequencies=False,
                verbose=resolve_verbose(run_extra, self.explorer),
                use_explorer_optimizer_kwargs=False,
            )
            opt_pair = opt_res["optimized_atoms"]
            reactant, product = cast(Atoms, opt_pair[0]), cast(Atoms, opt_pair[1])
        elif self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [reactant, product])

        self._initialize_growth_strings(reactant, product, reparam_every_val)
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
            list(self.all_energies[-1])
            if (
                self._energies_valid_for_current_images
                and self.all_energies
                and len(self.all_energies[-1]) == len(full_path)
            )
            else PathManager.path_energies(full_path, image_label="growing-string")
        )
        ts_candidates = self._rank_ts_guess_candidates(full_path, energies)
        extra_result = {
            "trajectory": full_path,
            "forward_string": self.left_string,
            "backward_string": self.right_string,
            "strings_met": strings_met,
        }

        if do_refine:
            return refine_ts_guess_workflow(
                self,
                [full_path[idx] for idx, _ in ts_candidates],
                fmax=ref_fmax,
                steps=ref_steps,
                local_optimizer_name=local_optimizer_name,
                calculate_frequencies=calculate_frequencies,
                validate_ts=validate_ts,
                ts_run_kwargs=run_extra,
                cleanup_frequencies=cleanup_frequencies,
                require_ts=resolved_require_ts,
                prepare_result_kwargs=extra_result,
                record_history=record_history,
                search_path=(full_path if record_history else None),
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
        if effective_cleanup:
            logger.warning(
                "cleanup_frequencies=True requested with refine_ts=False; "
                "computing frequencies without local TS cleanup refinement."
            )
        precomputed_freq = (
            run_frequency_analysis_for_atoms(
                ts_structure, self.explorer, temperature=temperature, save_hessian=False
            )
            if ((calculate_frequencies or effective_cleanup) and self.explorer is not None)
            else None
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

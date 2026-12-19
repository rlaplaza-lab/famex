"""Growing string method strategy for TS search.

This implementation follows the pysisyphus GrowingString algorithm,
which properly handles perpendicular force convergence, reparametrization,
and node growth based on parametrization density.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_GSM_DISTANCE_THRESHOLD,
    DEFAULT_GSM_MAX_NODES,
    DEFAULT_IRC_STEP_SIZE,
    DEFAULT_STRATEGY_STEPS,
    DEFAULT_TS_REFINEMENT_STEPS,
)
from famex.strategies.helpers import (
    finalize_ts_frequency_result,
    force_fd_frequency_kwargs,
    resolve_require_ts,
    take_optimization_trajectory,
    try_batched_minima_lbfgs,
    ts_has_one_imaginary_mode,
)
from famex.strategies.kwargs_policy import (
    GSM_RUN_KEYS,
    LOCAL_OPTIMIZATION_RUN_KEYS,
    pick_pass_through_kwargs,
    reject_unknown_kwargs,
)
from famex.strategies.minima import LocalMinimaStrategy
from famex.strategies.neb_optimizer import (
    apply_holonomic_force_constraints,
    improved_tangent,
    normalize_flat_tangent,
    project_holonomic_tangent,
)
from famex.strategies.ts import LocalTSStrategy
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


def ensure_atoms(obj: Any, context: str) -> Atoms:
    """Ensure the provided object is an ASE Atoms instance."""
    if isinstance(obj, Atoms):
        return obj
    if isinstance(obj, list) and obj and all(isinstance(item, Atoms) for item in obj):
        first_item = cast(Atoms, obj[0])
        return cast(Atoms, first_item.copy())
    msg = f"{context} expected ase.Atoms, received {type(obj).__name__}"
    raise TypeError(msg)


class MultiStructureGrowingStringStrategy(BaseStrategy):
    """Growing string method strategy for TS search.

    Implements the proper GSM algorithm with:
    - Perpendicular force convergence checking
    - Arc length-based reparametrization
    - Node growth based on parametrization density
    """

    metadata = StrategyMetadata(
        name="ts:growing_string",
        target="ts",
        strategy="growing_string",
        description="Growing string method for TS search (DE-GSM style)",
        aliases=["growing_string", "gsm"],
        requires_multiple_structures=True,
    )

    _perp_max_step: float = DEFAULT_IRC_STEP_SIZE
    _energies_valid_for_current_images: bool = False

    def __init__(self, explorer: Any, profiler: Any | None = None) -> None:
        """Initialize growing string strategy."""
        super().__init__(explorer, profiler)
        # These will be set in run()
        self.left_string: list[Atoms] = []
        self.right_string: list[Atoms] = []
        self.images: list[Atoms] = []
        self.all_energies: list[list[float]] = []
        self.all_forces: list[list[np.ndarray]] = []
        self.reparam_in: int = 0
        self.max_nodes: int = DEFAULT_GSM_MAX_NODES
        self.sk: float = 0.0  # Desired spacing on normalized arclength
        self.reparam_check: str = "rms"  # Method for checking convergence: "rms" or "norm"
        self.perp_thresh_relaxed: float = 1.0
        self.supports_batch: bool = False
        self._endpoint_eval_cache: dict[int, tuple[bytes, float, np.ndarray]] = {}
        self._growth_steps: int = 0
        self._perp_max_step: float = DEFAULT_IRC_STEP_SIZE
        self._prev_frontier_perp: dict[str, float | None] = {"left": None, "right": None}
        self._relaxed_growth_streak: dict[str, int] = {"left": 0, "right": 0}
        self._energies_valid_for_current_images: bool = False
        self._perp_converged: bool = False

    @property
    def left_size(self) -> int:
        """Number of images in the left string."""
        return len(self.left_string)

    @property
    def right_size(self) -> int:
        """Number of images in the right string."""
        return len(self.right_string)

    @property
    def string_size(self) -> int:
        """Total number of images in the string."""
        return len(self.images)

    @property
    def nodes_missing(self) -> int:
        """Number of nodes still to be grown."""
        return max(0, self.max_nodes - self.string_size)

    @property
    def fully_grown(self) -> bool:
        """Whether the string has reached maximum size."""
        return self.string_size >= self.max_nodes

    @property
    def lf_ind(self) -> int:
        """Index of the left frontier node."""
        return self.left_size - 1

    @property
    def rf_ind(self) -> int:
        """Index of the right frontier in the reactant-to-product band."""
        return self.left_size

    def _set_images_from_strings(self) -> None:
        """Rebuild the working band in reactant-to-product order.

        ``right_string`` is stored product-first, ``[product, ..., frontier]``.
        """
        self.images = self.left_string + self.right_string[::-1]

    def _band_calculator(self) -> Any | None:
        """Return the calculator shared by band images, if any."""
        for atoms in self.images:
            if atoms.calc is not None:
                return atoms.calc
        return None

    def _evaluate_band(self) -> tuple[list[float], list[np.ndarray]]:
        """Return potential energies and forces for the current band."""
        calculator = self._band_calculator()
        if not self.supports_batch and calculator is not None:
            self.supports_batch = StrategyUtils.check_batch_support(calculator)
        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            self.images,
            calculator,
            self.supports_batch,
        )
        self.supports_batch = batch_ok
        return energies, forces_list

    @property
    def full_string_image_inds(self) -> np.ndarray:
        """Finished-string indices, with the product at the last node.

        The left string keeps the leading indices and the right string the
        trailing ones, so the gap stays between the frontiers.
        """
        left_inds = np.arange(self.left_size, dtype=int)
        right_inds = np.arange(self.max_nodes, dtype=int)[-self.right_size :]
        return np.concatenate((left_inds, right_inds))

    def get_cur_param_density(self) -> np.ndarray:
        """Arc-length parametrization of the current band, normalized to [0, 1]."""
        if len(self.images) < 2:
            return np.array([0.0, 1.0])

        positions = np.stack([img.positions for img in self.images], axis=0)
        diffs = np.diff(positions, axis=0)
        segment_norms = np.linalg.norm(diffs.reshape(len(diffs), -1), axis=1)
        norms = np.concatenate(([0.0], segment_norms))
        param_density = np.cumsum(norms)
        total_length = param_density[-1]

        if total_length <= 0:
            logger.warning("String length is zero, using equal spacing")
            return np.linspace(0.0, 1.0, len(self.images))

        logger.debug("Current string length=%.6f Å", total_length)
        param_density /= total_length
        return param_density

    def get_tangent(
        self,
        i: int,
        energies: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate tangent vector for image ``i``."""
        nimages = len(self.images)
        if nimages < 2:
            return np.zeros(self.images[0].positions.shape, dtype=float).flatten()

        # Frontier nodes only have a gap while the string is still growing.
        if not self.fully_grown:
            lf_ind = self.lf_ind
            rf_ind = self.rf_ind
            if i == lf_ind and i < nimages - 1:
                tangent = self.images[i + 1].positions - self.images[i].positions
                return normalize_flat_tangent(tangent)
            if i == rf_ind and i > 0:
                tangent = self.images[i].positions - self.images[i - 1].positions
                return normalize_flat_tangent(tangent)

        if i == 0:
            return normalize_flat_tangent(self.images[1].positions - self.images[0].positions)
        if i == nimages - 1:
            return normalize_flat_tangent(
                self.images[nimages - 1].positions - self.images[nimages - 2].positions
            )

        live_energies: np.ndarray | None = None
        if energies is not None and len(energies) == nimages:
            live_energies = np.asarray(energies, dtype=float)
        elif len(self.all_energies) > 0 and len(self.all_energies[-1]) == nimages:
            live_energies = np.asarray(self.all_energies[-1], dtype=float)

        if live_energies is not None:
            positions = [image.positions for image in self.images]
            return improved_tangent(positions, live_energies, i)

        # Symmetric central fallback when energies are unavailable.
        tau_plus = normalize_flat_tangent(self.images[i + 1].positions - self.images[i].positions)
        tau_minus = normalize_flat_tangent(self.images[i].positions - self.images[i - 1].positions)
        blended = tau_plus + tau_minus
        if float(np.linalg.norm(blended)) > 1e-12:
            return normalize_flat_tangent(blended)
        return normalize_flat_tangent(self.images[i + 1].positions - self.images[i - 1].positions)

    def get_perpendicular_forces(self) -> list[np.ndarray]:
        """Calculate forces perpendicular to the path tangent."""
        if len(self.all_forces) == 0:
            return []

        forces_list = self.all_forces[-1]
        live_energies = (
            self.all_energies[-1]
            if len(self.all_energies) > 0 and len(self.all_energies[-1]) == len(self.images)
            else None
        )
        return [
            self._perpendicular_force(i, forces, energies=live_energies)[0]
            for i, forces in enumerate(forces_list)
        ]

    def get_new_image(self, ref_index: int) -> Atoms:
        """Get new image by taking a step from ref_index towards the center.

        Parameters
        ----------
        ref_index : int
            Reference image index

        Returns
        -------
        Atoms
            New image
        """
        new_img = cast(Atoms, self.images[ref_index].copy())

        # Determine tangent direction and insertion index
        if ref_index <= self.lf_ind:
            tangent_ind = ref_index + 1
        else:
            tangent_ind = ref_index - 1

        if tangent_ind < 0 or tangent_ind >= len(self.images):
            # Fallback: just copy the reference
            logger.warning(
                "get_new_image: Invalid tangent_ind %s for ref_index %s, string_size=%s",
                tangent_ind,
                ref_index,
                self.string_size,
            )
            return new_img

        tangent_img = self.images[tangent_ind]

        distance = -(new_img.positions - tangent_img.positions)
        cpd = self.get_cur_param_density()
        if len(cpd) > max(ref_index, tangent_ind):
            param_dens_diff = abs(cpd[ref_index] - cpd[tangent_ind])
            if param_dens_diff > 1e-10:
                step_length = self.sk / param_dens_diff
            else:
                step_length = self.sk * 10.0
                logger.debug(
                    "get_new_image: Small param_dens_diff (%.2e), using fallback step_length",
                    param_dens_diff,
                )
        else:
            step_length = self.sk * 10.0
            logger.debug(
                "get_new_image: Invalid cpd length (%s), using fallback step_length", len(cpd)
            )

        step_length = min(step_length, 0.9)
        step = step_length * distance
        new_img.set_positions(new_img.positions + step)

        # Attach calculator using PathManager
        if self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [new_img])
            StrategyUtils.ensure_charge_spin_info(new_img)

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
            seg = int(np.searchsorted(cur, target_s, side="right")) - 1
            seg = max(0, min(seg, n_images - 2))
            s0 = float(cur[seg])
            s1 = float(cur[seg + 1])
            ds = s1 - s0
            frac = (target_s - s0) / ds if ds > 1e-12 else 0.0
            frac = float(np.clip(frac, 0.0, 1.0))
            new_pos = (1.0 - frac) * frozen_positions[seg] + frac * frozen_positions[seg + 1]
            self.images[i].set_positions(new_pos)

        self._energies_valid_for_current_images = False
        logger.debug("Reparametrization complete. Param density: %s", self.get_cur_param_density())

    def reparametrize(
        self,
        perp_thresh: float = 0.05,
        reparam_every: int = 2,
        reparam_every_full: int = 3,
    ) -> bool:
        """Perform main reparametrization routine.

        Checks perpendicular forces on frontier nodes and adds new nodes if converged.
        Reparametrizes the string periodically.

        Parameters
        ----------
        perp_thresh : float
            Perpendicular force threshold for frontier convergence
        reparam_every : int
            Reparametrization frequency for growing string
        reparam_every_full : int
            Reparametrization frequency for fully grown string

        Returns
        -------
        bool
            True if reparametrization occurred
        """
        reparametrized = False
        # If this counter reaches 0 reparametrization will occur
        self.reparam_in -= 1

        # Check if new images can be added for incomplete strings
        if not self.fully_grown:
            perp_forces = self.get_perpendicular_forces()
            if len(perp_forces) > 0:
                perp_forces_reshaped = np.array([pf.flatten() for pf in perp_forces])

                # Calculate norm and rms of the perpendicular force for every node/image
                to_check = {
                    "norm": np.linalg.norm(perp_forces_reshaped, axis=1),
                    "rms": np.sqrt(np.mean(perp_forces_reshaped**2, axis=1)),
                }

                logger.debug("Checking frontier node convergence, threshold=%.6f", perp_thresh)

                prev_frontier = self.__dict__.setdefault(
                    "_prev_frontier_perp", {"left": None, "right": None}
                )
                relaxed_streak = self.__dict__.setdefault(
                    "_relaxed_growth_streak", {"left": 0, "right": 0}
                )

                def converged(i: int, side: str) -> bool:
                    if i >= len(to_check[self.reparam_check]):
                        return False
                    cur_val: float = float(to_check[self.reparam_check][i])
                    prev_val = prev_frontier.get(side)
                    prev_frontier[side] = cur_val

                    is_converged_strict: bool = cur_val <= perp_thresh

                    is_converged_relaxed = False
                    if not is_converged_strict and relaxed_streak.get(side, 0) < 2:
                        if self.string_size < 6:
                            is_converged_relaxed = cur_val <= self.perp_thresh_relaxed
                        elif (
                            prev_val is not None
                            and cur_val < prev_val * 0.9
                            and cur_val <= max(1.0, perp_thresh * 5.0)
                        ):
                            is_converged_relaxed = True

                    is_converged = is_converged_strict or is_converged_relaxed
                    if is_converged_strict:
                        relaxed_streak[side] = 0
                    elif is_converged_relaxed:
                        relaxed_streak[side] = relaxed_streak.get(side, 0) + 1
                    conv_str = ", converged" if is_converged else ""
                    logger.debug(
                        "node %02d (%s): %s(perp_forces)=%.6f%s",
                        i,
                        side,
                        self.reparam_check,
                        cur_val,
                        conv_str,
                    )
                    return bool(is_converged)

                lf, rf = self.lf_ind, self.rf_ind
                rf_force_idx = rf
                new_image_inds: list[int] = []

                if converged(lf, "left"):
                    new_left_frontier = self.get_new_image(lf)
                    new_image_inds.append(self.left_size)
                    self.left_string.append(new_left_frontier)
                    self._set_images_from_strings()
                    self._energies_valid_for_current_images = False
                    prev_frontier["left"] = None
                    logger.info("Added new left frontier node.")
                    self.reparam_in = 0
                    rf = self.rf_ind

                if (not self.fully_grown) and converged(rf_force_idx, "right"):
                    new_right_frontier = self.get_new_image(rf)
                    new_image_inds.append(self.left_size)
                    self.right_string.append(new_right_frontier)
                    self._set_images_from_strings()
                    self._energies_valid_for_current_images = False
                    prev_frontier["right"] = None
                    logger.info("Added new right frontier node.")
                    self.reparam_in = 0

                logger.debug("New image indices: %s", new_image_inds)

        if self.fully_grown:
            logger.debug("String is fully grown.")
        else:
            logger.debug(
                "Current string size is %s+%s=%s. There are still %s nodes to be grown.",
                self.left_size,
                self.right_size,
                self.string_size,
                self.nodes_missing,
            )

        if self.reparam_in > 0:
            logger.debug(
                "Skipping reparametrization. Next reparametrization in %s cycles.", self.reparam_in
            )
        else:
            # Prepare image reparametrization
            desired_param_density = self.sk * self.full_string_image_inds
            pd_str = np.array2string(desired_param_density, precision=4)
            logger.debug("Desired param density: %s", pd_str)

            # Reparametrize images
            self.reparam_cart(desired_param_density)

            self.reparam_in = reparam_every_full if self.fully_grown else reparam_every
            reparametrized = True

        return reparametrized

    def _rank_ts_guess_candidates(
        self,
        full_path: list[Atoms],
        energies: list[float],
    ) -> list[tuple[int, float]]:
        """Rank all interior images (``1 .. nimages - 2``) for TS refinement.

        Local energy peaks (``E[i] >= E[i-1]`` and ``E[i] >= E[i+1]``) are ranked
        first by energy descending so early/late barriers are never clipped out,
        followed by remaining interior images by energy descending.
        """
        nimages = len(full_path)
        search_start = 1 if nimages > 2 else 0
        search_end = nimages - 1 if nimages > 2 else nimages

        peaks: list[tuple[int, float]] = []
        non_peaks: list[tuple[int, float]] = []
        for i in range(search_start, search_end):
            e_i = energies[i]
            if not np.isfinite(e_i):
                continue
            is_peak = (
                i > 0
                and i < nimages - 1
                and np.isfinite(energies[i - 1])
                and np.isfinite(energies[i + 1])
                and e_i >= energies[i - 1]
                and e_i >= energies[i + 1]
            )
            if is_peak:
                peaks.append((i, e_i))
            else:
                non_peaks.append((i, e_i))

        peaks.sort(key=lambda x: x[1], reverse=True)
        non_peaks.sort(key=lambda x: x[1], reverse=True)
        valid_energies = peaks + non_peaks
        if not valid_energies:
            midpoint = nimages // 2
            logger.warning("No valid interior energies, using middle image as TS guess")
            return [(midpoint, energies[midpoint] if midpoint < len(energies) else 0.0)]

        best_index, best_energy = valid_energies[0]
        logger.info(
            "Growing String: Selected TS guess at image %s (E = %.6f eV, search range %s-%s)",
            best_index,
            best_energy,
            search_start,
            search_end - 1,
        )
        return valid_energies

    def _refine_ts_candidates(
        self,
        ts_candidates: list[tuple[int, float]],
        full_path: list[Atoms],
        *,
        local_optimizer_name: str,
        calculate_frequencies: bool = False,
        validate_ts: bool = False,
        require_ts: bool = False,
        kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, Atoms, bool]:
        """Refine TS guesses, trying fallbacks when refinement lands on a minimum."""
        logger.info("Growing String: Refining TS with local optimization...")
        ts_strategy = LocalTSStrategy(explorer=self.explorer, profiler=self.profiler)
        raw_ref_fmax = kwargs.get("ts_refinement_fmax")
        ts_refinement_fmax = 0.01 if raw_ref_fmax is None else float(raw_ref_fmax)
        raw_ref_steps = kwargs.get("ts_refinement_steps")
        ts_refinement_steps = (
            DEFAULT_TS_REFINEMENT_STEPS if raw_ref_steps is None else int(raw_ref_steps)
        )
        raw_max_cand = kwargs.get("ts_refinement_candidates")
        max_candidates = 3 if raw_max_cand is None else int(raw_max_cand)
        ts_refinement_optimizer = local_optimizer_name

        ts_call_kwargs = pick_pass_through_kwargs(kwargs, LOCAL_OPTIMIZATION_RUN_KEYS)
        ts_call_kwargs.pop("local_optimizer_name", None)
        cleanup_frequencies = kwargs.get("cleanup_frequencies")

        best_result: dict[str, Any] | None = None
        best_structure: Atoms | None = None
        best_converged = False

        selected_candidates = ts_candidates[: max(1, max_candidates)]
        need_candidate_freqs = (
            len(selected_candidates) > 1
            or calculate_frequencies
            or validate_ts
            or require_ts
            or bool(cleanup_frequencies)
        )

        for rank, (candidate_index, candidate_energy) in enumerate(selected_candidates):
            ts_guess = full_path[candidate_index]
            if rank > 0:
                logger.info(
                    "Growing String: Trying fallback TS guess at image %s (E = %.6f eV)",
                    candidate_index,
                    candidate_energy,
                )

            # Defer require_ts enforcement until after candidate selection.
            ts_result = ts_strategy.run(
                [ts_guess],
                fmax=ts_refinement_fmax,
                steps=ts_refinement_steps,
                local_optimizer_name=ts_refinement_optimizer,
                calculate_frequencies=need_candidate_freqs,
                cleanup_frequencies=cleanup_frequencies,
                require_ts=False,
                **ts_call_kwargs,
            )
            ts_structure = ensure_atoms(ts_result["optimized_atoms"], "TS refinement")
            ts_converged = bool(ts_result.get("converged", False))
            freq_analysis_val = ts_result.get("frequency_analysis")
            freq_analysis = freq_analysis_val if isinstance(freq_analysis_val, dict) else None

            if best_result is None:
                best_result = ts_result
                best_structure = ts_structure
                best_converged = ts_converged

            if ts_has_one_imaginary_mode(freq_analysis):
                logger.info(
                    "Growing String: Valid TS found from image %s after refinement", candidate_index
                )
                return ts_result, ts_structure, ts_converged

        assert best_result is not None and best_structure is not None
        logger.warning(
            "Growing String: TS refinement did not yield a first-order saddle; "
            "returning best-effort refined structure"
        )
        return best_result, best_structure, best_converged

    def _perpendicular_force(
        self,
        image_i: int,
        forces: np.ndarray,
        energies: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (perp force, max per-atom |perp|) for a free node."""
        active_forces = np.asarray(forces, dtype=float).copy()
        raw_tangent = self.get_tangent(image_i, energies=energies)
        if image_i < len(self.images):
            apply_holonomic_force_constraints(self.images[image_i], active_forces)
            tangent = project_holonomic_tangent(self.images[image_i], raw_tangent)
        else:
            tangent = raw_tangent
        forces_flat = active_forces.ravel()
        parallel = float(np.dot(forces_flat, tangent)) * tangent
        perp = (forces_flat - parallel).reshape(active_forces.shape)
        if image_i < len(self.images):
            apply_holonomic_force_constraints(self.images[image_i], perp)
        max_perp = float(np.max(np.linalg.norm(perp, axis=1)))
        return perp, max_perp

    def optimize_perpendicular(
        self, fmax: float, max_steps: int = 20
    ) -> tuple[list[float], list[np.ndarray]]:
        """Optimize free nodes perpendicular to the path (iteration-major batching).

        Each micro-step evaluates all active free nodes in one packed forward,
        then applies per-node accept/reject and step-length adaptation.
        """
        free_indices = list(range(1, len(self.images) - 1))
        if not free_indices:
            return self._evaluate_band()

        calculator = self._band_calculator()
        if not self.supports_batch and calculator is not None:
            self.supports_batch = StrategyUtils.check_batch_support(calculator)

        can_reuse_cached_band = (
            self._energies_valid_for_current_images
            and len(self.all_energies) > 0
            and len(self.all_forces) > 0
            and len(self.all_energies[-1]) == len(self.images)
            and len(self.all_forces[-1]) == len(self.images)
        )
        node_energies: dict[int, float] = {}
        node_forces: dict[int, np.ndarray] = {}
        if can_reuse_cached_band:
            cached_energies = self.all_energies[-1]
            cached_forces = self.all_forces[-1]
            for image_i in range(len(self.images)):
                node_energies[image_i] = float(cached_energies[image_i])
                node_forces[image_i] = np.asarray(cached_forces[image_i], dtype=float).copy()
            band_energies = [node_energies[i] for i in range(len(self.images))]
        else:
            energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
                [self.images[i] for i in free_indices],
                calculator,
                self.supports_batch,
            )
            self.supports_batch = batch_ok
            for local_i, image_i in enumerate(free_indices):
                node_energies[image_i] = float(energies[local_i])
                node_forces[image_i] = np.asarray(forces_list[local_i], dtype=float)
            band_energies, _band_forces = self._assemble_band_evaluations(
                node_energies, node_forces, calculator
            )

        max_step_size = float(self._perp_max_step)
        min_step_size = min(1e-4, 0.1 * max_step_size)
        active: dict[int, dict[str, Any]] = {}
        for image_i in free_indices:
            energy_i = node_energies[image_i]
            forces = node_forces[image_i]
            _perp, max_perp = self._perpendicular_force(image_i, forces, energies=band_energies)
            if max_perp < fmax:
                continue
            active[image_i] = {
                "step_size": min(max_step_size, max(0.01, max_perp * 0.001)),
                "previous_energy": energy_i,
                "forces": forces,
            }

        for _step_iter in range(max_steps):
            if not active:
                break

            live_energies = [node_energies[i] for i in range(len(self.images))]
            old_positions: dict[int, np.ndarray] = {}
            for image_i, state in list(active.items()):
                atoms = self.images[image_i]
                perp, max_perp = self._perpendicular_force(
                    image_i, state["forces"], energies=live_energies
                )
                if max_perp < fmax:
                    del active[image_i]
                    continue
                perp_norm = float(np.linalg.norm(perp))
                if perp_norm < 1e-10:
                    del active[image_i]
                    continue
                step = float(state["step_size"]) * (perp / perp_norm)
                old_positions[image_i] = atoms.positions.copy()
                atoms.set_positions(atoms.positions + step)

            if not active:
                break

            eval_indices = list(active.keys())
            try:
                new_energies, new_forces, batch_ok = StrategyUtils.calculate_batch_energies_forces(
                    [self.images[i] for i in eval_indices],
                    calculator,
                    self.supports_batch,
                )
                self.supports_batch = batch_ok
            except (RuntimeError, ValueError, OSError, FloatingPointError) as exc:
                logger.debug("GSM perpendicular batch failed; reverting: %s", exc, exc_info=True)
                for image_i in eval_indices:
                    self.images[image_i].set_positions(old_positions[image_i])
                    new_step = float(active[image_i]["step_size"]) * 0.5
                    if new_step < min_step_size:
                        del active[image_i]
                    else:
                        active[image_i]["step_size"] = new_step
                continue

            for local_i, image_i in enumerate(eval_indices):
                if image_i not in active:
                    continue
                new_energy = float(new_energies[local_i])
                energy_change = new_energy - float(active[image_i]["previous_energy"])
                if np.isfinite(new_energy) and energy_change <= 1e-4:
                    new_force_arr = np.asarray(new_forces[local_i], dtype=float)
                    if energy_change < 0.0:
                        active[image_i]["step_size"] = min(
                            max_step_size, float(active[image_i]["step_size"]) * 1.2
                        )
                    active[image_i]["previous_energy"] = new_energy
                    active[image_i]["forces"] = new_force_arr
                    node_energies[image_i] = new_energy
                    node_forces[image_i] = new_force_arr
                else:
                    self.images[image_i].set_positions(old_positions[image_i])
                    new_step = float(active[image_i]["step_size"]) * 0.5
                    if new_step < min_step_size:
                        del active[image_i]
                    else:
                        active[image_i]["step_size"] = new_step

        return self._assemble_band_evaluations(node_energies, node_forces, calculator)

    def _assemble_band_evaluations(
        self,
        node_energies: dict[int, float],
        node_forces: dict[int, np.ndarray],
        calculator: Any | None,
    ) -> tuple[list[float], list[np.ndarray]]:
        """Combine tracked interior evaluations with cached fixed-endpoint evaluations."""
        n_images = len(self.images)
        cache = self._endpoint_eval_cache

        endpoint_slots = (0, n_images - 1) if n_images > 1 else (0,)
        uncached_slots: list[tuple[int, int, bytes]] = []
        for slot_key, img_idx in enumerate(endpoint_slots):
            pos_key = np.asarray(self.images[img_idx].positions, dtype=float).tobytes()
            cached = cache.get(slot_key)
            if cached is not None and cached[0] == pos_key:
                node_energies[img_idx] = cached[1]
                node_forces[img_idx] = cached[2]
            else:
                uncached_slots.append((slot_key, img_idx, pos_key))

        if uncached_slots:
            ep_energies, ep_forces, batch_ok = StrategyUtils.calculate_batch_energies_forces(
                [self.images[img_idx] for _slot, img_idx, _pos in uncached_slots],
                calculator,
                self.supports_batch,
            )
            self.supports_batch = batch_ok
            for (slot_key, img_idx, pos_key), energy_val, force_val in zip(
                uncached_slots, ep_energies, ep_forces, strict=True
            ):
                energy_f = float(energy_val)
                force_arr = np.asarray(force_val, dtype=float)
                cache[slot_key] = (pos_key, energy_f, force_arr)
                node_energies[img_idx] = energy_f
                node_forces[img_idx] = force_arr

        band_energies = [node_energies[i] for i in range(n_images)]
        band_forces = [node_forces[i] for i in range(n_images)]
        return band_energies, band_forces

    def _optimize_endpoints_lbfgs(
        self,
        reactant: Atoms,
        product: Atoms,
        *,
        fmax: float,
    ) -> tuple[Atoms, Atoms]:
        """Relax both endpoints; use one batched TorchSim LBFGS when available."""
        batched = try_batched_minima_lbfgs(
            self.explorer,
            [reactant, product],
            fmax=fmax,
            steps=DEFAULT_STRATEGY_STEPS,
        )
        if batched is not None:
            logger.info("Growing String: Batched LBFGS of reactant and product endpoints...")
            optimized, _converged, _steps = batched
            reactant_out = ensure_atoms(optimized[0], "Batched endpoint optimization")
            product_out = ensure_atoms(optimized[1], "Batched endpoint optimization")
            return reactant_out, product_out

        logger.info("Growing String: Optimizing reactant to local minimum...")
        minima_strategy = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler)
        r_result = minima_strategy.run(
            [reactant],
            fmax=fmax,
            steps=DEFAULT_STRATEGY_STEPS,
            local_optimizer_name="lbfgs",
            calculate_frequencies=False,
            cleanup_frequencies=False,
        )
        reactant_out = ensure_atoms(r_result["optimized_atoms"], "Local minima optimization")

        logger.info("Growing String: Optimizing product to local minimum...")
        p_result = minima_strategy.run(
            [product],
            fmax=fmax,
            steps=DEFAULT_STRATEGY_STEPS,
            local_optimizer_name="lbfgs",
            calculate_frequencies=False,
            cleanup_frequencies=False,
        )
        product_out = ensure_atoms(p_result["optimized_atoms"], "Local minima optimization")
        return reactant_out, product_out

    def _prepare_growth_run(
        self,
        atoms_list: list[Atoms],
        require_ts: bool | None,
        kwargs: dict[str, Any],
    ) -> tuple[Atoms, Atoms, dict[str, Any]]:
        """Validate input, attach calculators, and optionally relax endpoints."""
        if len(atoms_list) != 2:
            msg = f"Growing string method requires exactly 2 Atoms objects, got {len(atoms_list)}"
            raise ValueError(msg)

        reject_unknown_kwargs(
            kwargs, GSM_RUN_KEYS | LOCAL_OPTIMIZATION_RUN_KEYS, context="ts:growing_string"
        )
        run_extra = pick_pass_through_kwargs(kwargs, GSM_RUN_KEYS | LOCAL_OPTIMIZATION_RUN_KEYS)
        resolved_require_ts = resolve_require_ts(require_ts, self.explorer)

        raw_max_images = run_extra.get("max_images")
        raw_npoints = run_extra.get("npoints")
        self.max_nodes = int(
            raw_max_images
            if raw_max_images is not None
            else (raw_npoints if raw_npoints is not None else DEFAULT_GSM_MAX_NODES)
        )
        if self.max_nodes < 3:
            raise ValueError(
                f"Growing string method requires npoints / max_images >= 3, got {self.max_nodes}"
            )
        raw_fmax = run_extra.get("fmax")
        fmax = DEFAULT_FMAX if raw_fmax is None else float(raw_fmax)
        raw_perp_relaxed = run_extra.get("perp_thresh_relaxed")
        perp_thresh_relaxed = 1.0 if raw_perp_relaxed is None else float(raw_perp_relaxed)
        raw_reparam_check = run_extra.get("reparam_check")
        self.reparam_check = "rms" if raw_reparam_check is None else str(raw_reparam_check)
        if self.reparam_check not in {"rms", "norm"}:
            raise ValueError(f"reparam_check must be 'rms' or 'norm', got {self.reparam_check!r}")
        self.perp_thresh_relaxed = perp_thresh_relaxed
        self.sk = 1.0 / max(self.max_nodes - 1, 1)

        explorer_obj: Any = self.explorer
        reactant, product = PathManager.prepare_constrained_endpoints(explorer_obj, atoms_list)
        if explorer_obj is not None:
            PathManager.attach_calculators(explorer_obj, [reactant, product])
            StrategyUtils.ensure_charge_spin_info(reactant)
            StrategyUtils.ensure_charge_spin_info(product)

        raw_opt_endpoints = run_extra.get("optimize_endpoints")
        if True if raw_opt_endpoints is None else bool(raw_opt_endpoints):
            reactant, product = self._optimize_endpoints_lbfgs(reactant, product, fmax=fmax)
            StrategyUtils.ensure_charge_spin_info(reactant)
            StrategyUtils.ensure_charge_spin_info(product)

        raw_steps = run_extra.get("steps")
        raw_perp_thresh = run_extra.get("perp_thresh")
        raw_reparam_every = run_extra.get("reparam_every")
        raw_reparam_every_full = run_extra.get("reparam_every_full")
        raw_dist_thresh = run_extra.get("distance_threshold")
        raw_step_size = run_extra.get("step_size")
        distance_threshold = (
            DEFAULT_GSM_DISTANCE_THRESHOLD if raw_dist_thresh is None else float(raw_dist_thresh)
        )
        perp_max_step = DEFAULT_IRC_STEP_SIZE if raw_step_size is None else float(raw_step_size)
        if perp_max_step <= 0.0:
            raise ValueError(f"step_size must be positive, got {perp_max_step}")
        self._perp_max_step = perp_max_step
        growth_settings = {
            **run_extra,
            "require_ts": resolved_require_ts,
            "fmax": fmax,
            "max_steps": DEFAULT_STRATEGY_STEPS if raw_steps is None else int(raw_steps),
            "perp_thresh": DEFAULT_FMAX if raw_perp_thresh is None else float(raw_perp_thresh),
            "reparam_every": 2 if raw_reparam_every is None else int(raw_reparam_every),
            "reparam_every_full": (
                3 if raw_reparam_every_full is None else int(raw_reparam_every_full)
            ),
            "distance_threshold": distance_threshold,
        }
        return reactant, product, growth_settings

    def _initialize_growth_strings(
        self, reactant: Atoms, product: Atoms, reparam_every: int
    ) -> None:
        self.all_energies = []
        self.all_forces = []
        self._endpoint_eval_cache = {}
        self._growth_steps = 0
        self._prev_frontier_perp = {"left": None, "right": None}
        self._relaxed_growth_streak = {"left": 0, "right": 0}
        self._energies_valid_for_current_images = False
        self._perp_converged = False

        left_endpoint = cast(Atoms, reactant.copy())
        right_endpoint = cast(Atoms, product.copy())
        if reactant.calc is not None:
            left_endpoint.calc = reactant.calc
        if product.calc is not None:
            right_endpoint.calc = product.calc
        self.left_string = [left_endpoint]
        self.right_string = [right_endpoint]
        self._set_images_from_strings()

        if self.explorer is not None:
            missing_calc = [img for img in self.images if img.calc is None]
            if missing_calc:
                PathManager.attach_calculators(self.explorer, missing_calc)
            for atoms in self.images:
                StrategyUtils.ensure_charge_spin_info(atoms)

        logger.info(
            "Growing String: Starting with %s images, max %s", len(self.images), self.max_nodes
        )
        self.reparam_in = reparam_every

        if len(self.images) == 2 and self.nodes_missing > 0:
            logger.info("Growing String: Starting with 2 images, growing initial nodes...")
            left_frontier = self.get_new_image(self.lf_ind)
            self.left_string.append(left_frontier)
            self._set_images_from_strings()
            if self.nodes_missing > 0:
                right_frontier = self.get_new_image(self.rf_ind)
                self.right_string.append(right_frontier)
                self._set_images_from_strings()

            logger.info(
                "Growing String: Initial growth complete. Now have %s images", len(self.images)
            )

    def _run_growth_and_reparam_loop(self, growth_settings: dict[str, Any]) -> bool:
        fmax = float(growth_settings["fmax"])
        max_steps = int(growth_settings["max_steps"])
        perp_thresh = float(growth_settings["perp_thresh"])
        reparam_every = int(growth_settings["reparam_every"])
        reparam_every_full = int(growth_settings["reparam_every_full"])
        distance_threshold = float(growth_settings["distance_threshold"])

        strings_met = False
        logged_full_growth = False

        def _total_string_arc_length() -> float:
            if len(self.images) < 2:
                return 0.0
            positions = np.stack([img.positions for img in self.images], axis=0)
            diffs = np.diff(positions, axis=0)
            return float(np.sum(np.linalg.norm(diffs.reshape(len(diffs), -1), axis=1)))

        def _check_strings_met() -> bool:
            if len(self.left_string) == 0 or len(self.right_string) == 0:
                return False
            forward_tip = self.left_string[-1].positions
            backward_tip = self.right_string[-1].positions
            distance = float(np.linalg.norm(forward_tip - backward_tip))
            min_images_for_convergence = min(6, self.max_nodes // 2)
            if self.fully_grown:
                arc_spacing = _total_string_arc_length() / max(self.max_nodes - 1, 1)
                effective_threshold = max(distance_threshold, 1.5 * arc_spacing)
                if distance <= effective_threshold:
                    logger.info(
                        "Strings met (fully grown): distance=%.6f Å <= threshold=%.6f Å, "
                        "string_size=%s",
                        distance,
                        effective_threshold,
                        self.string_size,
                    )
                    return True
                return False
            if distance < distance_threshold and self.string_size >= min_images_for_convergence:
                logger.info(
                    "Strings met: distance=%.6f Å < threshold=%.6f Å, string_size=%s",
                    distance,
                    distance_threshold,
                    self.string_size,
                )
                return True
            return False

        for iteration in range(max_steps):
            was_fully_grown = self.fully_grown
            if was_fully_grown and not logged_full_growth:
                logger.info(
                    "Growing String: Reached maximum images (%s). String size: %s+%s=%s; "
                    "relaxing full string",
                    self.max_nodes,
                    self.left_size,
                    self.right_size,
                    self.string_size,
                )
                logged_full_growth = True

            energies, forces_list = self.optimize_perpendicular(fmax, max_steps=20)
            self._growth_steps += 1
            self._energies_valid_for_current_images = True
            self.all_energies.append(energies)
            if len(self.all_energies) > 2:
                del self.all_energies[:-2]
            self.all_forces.append(forces_list)
            if len(self.all_forces) > 2:
                del self.all_forces[:-2]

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
                        "Growing String: Full-string perpendicular forces converged "
                        "(max_perp=%.6f < fmax=%.6f)",
                        max_interior_perp,
                        fmax,
                    )
                    break

            if not strings_met or was_fully_grown:
                self.reparametrize(perp_thresh, reparam_every, reparam_every_full)
                if not strings_met and _check_strings_met():
                    strings_met = True

            if (iteration + 1) % 10 == 0:
                size_str = f"{self.left_size}+{self.right_size}"
                size_info = f"String={size_str: >5s}"
                barrier_info = ""
                hei_info = ""
                hei_str = ""
                if len(energies) > 0:
                    energies_arr = np.array(energies)
                    barrier = energies_arr.max() - energies_arr[0]
                    barrier_info = f"(E_hei-E_0)={barrier:6.1f} eV"
                    hei_ind = energies_arr.argmax()
                    if len(forces_list) > hei_ind:
                        hei_norm = np.linalg.norm(forces_list[hei_ind])
                        hei_info = f"norm(forces_true,hei)={hei_norm:.6f} eV/Å"
                    hei_str = f"HEI={hei_ind + 1:02d}/{energies_arr.size:02d}"

                strs = [size_info]
                if hei_str:
                    strs.append(hei_str)
                if barrier_info:
                    strs.append(barrier_info)
                if hei_info:
                    strs.append(hei_info)

                logger.info("Growing String: Iteration %s, %s", iteration + 1, "\t".join(strs))

        return strings_met

    def _finalize_growth_run(
        self,
        strings_met: bool,
        growth_settings: dict[str, Any],
        *,
        validate_ts: bool,
        calculate_frequencies: bool,
    ) -> dict[str, Any]:
        full_path = self.left_string + self.right_string[::-1]

        logger.info(
            "Growing String: Complete with %s images (left: %s, right: %s, strings_met=%s)",
            len(full_path),
            len(self.left_string),
            len(self.right_string),
            strings_met,
        )

        refine_ts = bool(growth_settings.get("refine_ts", True))
        local_optimizer_name = growth_settings.get("local_optimizer_name", "rfo")
        require_ts = bool(growth_settings["require_ts"])

        if (
            self._energies_valid_for_current_images
            and self.all_energies
            and len(self.all_energies[-1]) == len(full_path)
        ):
            energies = list(self.all_energies[-1])
        else:
            energies = PathManager.path_energies(full_path, image_label="growing-string")
        ts_candidates = self._rank_ts_guess_candidates(full_path, energies)
        ts_guess = full_path[ts_candidates[0][0]]

        ts_result: dict[str, Any] | None = None
        if refine_ts:
            ts_result, ts_structure, ts_converged = self._refine_ts_candidates(
                ts_candidates,
                full_path,
                local_optimizer_name=local_optimizer_name,
                calculate_frequencies=calculate_frequencies,
                validate_ts=validate_ts,
                require_ts=require_ts,
                kwargs=growth_settings,
            )
        else:
            ts_structure = ts_guess
            ts_converged = bool(strings_met or self._perp_converged)

        ts_structure = ensure_atoms(ts_structure, "Growing string TS candidate")

        raw_ts_steps = ts_result.get("steps_taken") if ts_result is not None else None
        ts_steps = int(raw_ts_steps) if isinstance(raw_ts_steps, int | float) else 0
        total_steps = self._growth_steps + ts_steps

        result = self.prepare_result(
            ts_structure,
            steps_taken=total_steps,
            converged=ts_converged,
            trajectory=full_path,
            forward_string=self.left_string,
            backward_string=self.right_string,
            strings_met=strings_met,
        )
        if growth_settings.get("record_history"):
            result["search_path"] = [img.copy() for img in full_path]

        if ts_result is not None:
            take_optimization_trajectory(result, ts_result)

        raw_temp = growth_settings.get("temperature")
        temperature = STANDARD_TEMPERATURE_K if raw_temp is None else float(raw_temp)
        precomputed_freq: dict[str, Any] | None = None
        if ts_result is None and calculate_frequencies and self.explorer is not None:
            freq_kwargs: dict[str, Any] = {
                "atoms": ts_structure,
                "temperature": temperature,
                "save_hessian": False,
            }
            freq_kwargs.update(force_fd_frequency_kwargs(self.explorer)(ts_structure))
            computed = self.explorer.calculate_frequencies(**freq_kwargs)
            if isinstance(computed, dict):
                precomputed_freq = computed

        if (
            ts_result is not None
            and not calculate_frequencies
            and not require_ts
            and not bool(growth_settings.get("cleanup_frequencies"))
        ):
            ts_result = dict(ts_result)
            if validate_ts and "frequency_analysis" in ts_result:
                precomputed_freq = (
                    ts_result["frequency_analysis"]
                    if isinstance(ts_result["frequency_analysis"], dict)
                    else None
                )
            for key in ("frequency_analysis", "is_ts", "free_energy_correction"):
                ts_result.pop(key, None)

        finalize_ts_frequency_result(
            result,
            ts_structure,
            self.explorer,
            ts_result=ts_result,
            validate_ts=validate_ts,
            require_ts=require_ts,
            freq_analysis=precomputed_freq,
            check_converged=(False if (refine_ts and not ts_converged) else None),
            temperature=temperature,
            publish_frequency_fields=bool(
                calculate_frequencies or growth_settings.get("cleanup_frequencies")
            ),
        )

        return self._merge_profiler_results(result)

    def run(
        self,
        atoms_list: list[Atoms],
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        require_ts: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run growing string method.

        Parameters
        ----------
        atoms_list : list[Atoms]
            List of exactly 2 structures (reactant, product)
        validate_ts : bool, default=False
            Whether to validate TS structure
        calculate_frequencies : bool, default=False
            Whether to calculate frequencies
        require_ts : bool, optional
            If True, raise an error unless the refined structure is vibrationally
            characterized as a first-order saddle (exactly one imaginary mode).
            Whether the growing-string sides formally met is recorded in
            ``strings_met`` but does **not** affect TS validity.
        **kwargs : Any
            Additional parameters:
            - npoints: Maximum number of images (default: 15)
            - fmax: Force convergence threshold (default: 0.05)
            - steps: Maximum iterations (default: 200)
            - perp_thresh: Perpendicular force threshold (default: 0.05)
            - reparam_every: Reparametrization frequency (default: 2)
            - reparam_every_full: Reparametrization frequency when fully grown (default: 3)
            - optimize_endpoints: Optimize endpoints first (default: True)
            - refine_ts: Refine TS after finding (default: True)

        Returns
        -------
        dict
            Result dictionary with optimized_atoms, trajectory, etc.
        """
        self.validate_inputs(atoms_list)

        reactant, product, growth_settings = self._prepare_growth_run(
            atoms_list, require_ts, dict(kwargs)
        )
        self._initialize_growth_strings(reactant, product, growth_settings["reparam_every"])
        strings_met = self._run_growth_and_reparam_loop(growth_settings)
        return self._finalize_growth_run(
            strings_met,
            growth_settings,
            validate_ts=validate_ts,
            calculate_frequencies=calculate_frequencies,
        )


# Register the strategy
REGISTRY.register(MultiStructureGrowingStringStrategy)

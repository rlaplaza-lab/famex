"""Growing string method strategy for TS search.

This implementation follows the pysisyphus GrowingString algorithm,
which properly handles perpendicular force convergence, reparametrization,
and node growth based on parametrization density.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.analysis.symmetry import molecular_symmetry_from_calculator
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.strategies.helpers import (
    finalize_ts_frequency_result,
    force_fd_frequency_kwargs,
    resolve_require_ts,
    take_optimization_trajectory,
    ts_has_one_imaginary_mode,
)
from famex.strategies.kwargs_policy import (
    GSM_RUN_KEYS,
    LOCAL_OPTIMIZATION_RUN_KEYS,
    pick_pass_through_kwargs,
    reject_unknown_kwargs,
)
from famex.strategies.minima import LocalMinimaStrategy
from famex.strategies.neb_optimizer import improved_tangent, normalize_flat_tangent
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

    def __init__(self, explorer: Any, profiler: Any | None = None) -> None:
        """Initialize growing string strategy."""
        super().__init__(explorer, profiler)
        # These will be set in run()
        self.left_string: list[Atoms] = []
        self.right_string: list[Atoms] = []
        self.images: list[Atoms] = []
        self.all_energies: list[list[float]] = []
        self.all_forces: list[list[np.ndarray]] = []
        self.perp_forces_list: list[np.ndarray] = []
        self.reparam_in: int = 0
        self.max_nodes: int = 15
        self.sk: float = 0.0  # Desired spacing on normalized arclength
        self.new_image_inds: list[int] = []  # Track indices of newly added images
        self.reparam_check: str = "rms"  # Method for checking convergence: "rms" or "norm"
        self.perp_thresh_relaxed: float = 1.0
        self.supports_batch: bool = False
        self._endpoint_eval_cache: dict[int, tuple[bytes, float, np.ndarray]] = {}
        self._growth_steps: int = 0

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

    def get_tangent(self, i: int) -> np.ndarray:
        """Calculate tangent vector for image i.

        For frontier nodes, uses simple normalized coordinate difference.
        For internal nodes, uses the improved NEB tangent.

        Parameters
        ----------
        i : int
            Image index

        Returns
        -------
        np.ndarray
            Normalized tangent vector
        """
        nimages = len(self.images)
        if nimages < 2:
            result: np.ndarray = np.zeros(self.images[0].positions.shape).flatten()
            return result

        # Check if this is a frontier node
        lf_ind = self.lf_ind
        rf_ind = self.rf_ind

        # For frontier nodes, use simple normalized coordinate difference
        if i == lf_ind and i < nimages - 1:
            tangent = self.images[i + 1].positions - self.images[i].positions
            return normalize_flat_tangent(tangent)

        if i == rf_ind and i > 0:
            tangent = self.images[i].positions - self.images[i - 1].positions
            return normalize_flat_tangent(tangent)

        # For internal nodes, use the improved NEB tangent
        if len(self.all_energies) > 0 and len(self.all_energies[-1]) == nimages:
            energies = np.array(self.all_energies[-1])

            if i == 0:
                tangent = self.images[1].positions - self.images[0].positions
            elif i == nimages - 1:
                tangent = self.images[nimages - 1].positions - self.images[nimages - 2].positions
            else:
                positions = [image.positions for image in self.images]
                return improved_tangent(positions, energies, i)

            return normalize_flat_tangent(tangent)

        # Fallback: simple difference
        if i < nimages - 1:
            tangent = self.images[i + 1].positions - self.images[i].positions
        elif i > 0:
            tangent = self.images[i].positions - self.images[i - 1].positions
        else:
            zero_tangent = np.zeros(self.images[0].positions.shape).flatten()
            return zero_tangent

        return normalize_flat_tangent(tangent)

    def get_perpendicular_forces(self) -> list[np.ndarray]:
        """Calculate forces perpendicular to the path tangent.

        Returns
        -------
        list[np.ndarray]
            Perpendicular forces for each image
        """
        if len(self.all_forces) == 0:
            return []

        forces_list = self.all_forces[-1]
        perp_forces = []

        for i, forces in enumerate(forces_list):
            tangent = self.get_tangent(i)
            forces_flat = forces.flatten()

            # Project forces perpendicular to tangent
            parallel_component = np.dot(forces_flat, tangent) * tangent
            perp_force = forces_flat - parallel_component
            perp_forces.append(perp_force.reshape(forces.shape))

        return perp_forces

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
        """Reparametrize images in cartesian coordinates.

        Parameters
        ----------
        desired_param_density : np.ndarray
            Desired parametrization density (0 to 1)
        """
        max_micro_cycles = 5
        for i in range(1, len(self.images) - 1):  # Skip endpoints
            desired = desired_param_density[i]
            reparam_image = self.images[i]

            for _ in range(max_micro_cycles):
                cur = self.get_cur_param_density()
                diff = cur[i] - desired

                if abs(diff) < 1e-4:  # Convergence threshold
                    break

                # Determine direction to shift
                sign = -1 if diff > 0 else 1
                tangent_ind = i + sign

                if tangent_ind < 0 or tangent_ind >= len(self.images):
                    break

                tangent_image = self.images[tangent_ind]
                distance = -(reparam_image.positions - tangent_image.positions)

                param_dens_diff = abs(cur[tangent_ind] - cur[i])
                if param_dens_diff > 1e-10:
                    step_length = abs(diff) / param_dens_diff
                else:
                    step_length = abs(diff) * 10.0

                step_length = min(step_length, 0.9)
                step = step_length * distance
                reparam_image.set_positions(reparam_image.positions + step)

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

        self.new_image_inds = []

        # Check if new images can be added for incomplete strings
        if not self.fully_grown:
            perp_forces = self.get_perpendicular_forces()
            if len(perp_forces) > 0:
                perp_forces_reshaped = np.array([pf.flatten() for pf in perp_forces])
                self.perp_forces_list.append(perp_forces_reshaped)
                if len(self.perp_forces_list) > 2:
                    del self.perp_forces_list[:-2]

                # Calculate norm and rms of the perpendicular force for every node/image
                to_check = {
                    "norm": np.linalg.norm(perp_forces_reshaped, axis=1),
                    "rms": np.sqrt(np.mean(perp_forces_reshaped**2, axis=1)),
                }

                logger.debug("Checking frontier node convergence, threshold=%.6f", perp_thresh)

                # We can add a new node if the norm/rms of the perpendicular force is below
                # the threshold. Also allow growth if string is small and forces are improving.
                def converged(i: int) -> bool:
                    if i >= len(to_check[self.reparam_check]):
                        return False
                    cur_val: float = float(to_check[self.reparam_check][i])

                    # Strict convergence check
                    is_converged_strict: bool = cur_val <= perp_thresh

                    # Relaxed convergence: allow growth if string is small (< 6 images) and
                    # forces are below relaxed threshold, or if forces are decreasing
                    is_converged_relaxed = False
                    if self.string_size < 6:
                        is_converged_relaxed = cur_val <= self.perp_thresh_relaxed
                    else:
                        # Check if forces are decreasing (comparing to previous iteration)
                        if len(self.perp_forces_list) > 1:
                            prev_forces = self.perp_forces_list[-2]
                            if i < len(prev_forces):
                                prev_val = float(
                                    np.linalg.norm(prev_forces[i])
                                    if self.reparam_check == "norm"
                                    else np.sqrt(np.mean(prev_forces[i] ** 2))
                                )
                                # Allow growth if forces decreased by at least 10%
                                if cur_val < prev_val * 0.9:
                                    is_converged_relaxed = True

                    is_converged = is_converged_strict or is_converged_relaxed
                    conv_str = ", converged" if is_converged else ""
                    logger.debug(
                        "node %02d: %s(perp_forces)=%.6f%s",
                        i,
                        self.reparam_check,
                        cur_val,
                        conv_str,
                    )
                    return bool(is_converged)

                lf, rf = self.lf_ind, self.rf_ind
                rf_force_idx = rf

                # New images are added with the same coordinates as the frontier image.
                # We force reparametrization by setting self.reparam_in to 0 to get sane
                # coordinates for the new image(s).
                if converged(lf):
                    # Insert at the end of the left string, just before the right frontier node
                    new_left_frontier = self.get_new_image(lf)
                    self.new_image_inds.append(self.left_size)
                    self.left_string.append(new_left_frontier)
                    self._set_images_from_strings()
                    logger.info("Added new left frontier node.")
                    self.reparam_in = 0
                    rf = self.rf_ind

                # If an image was just grown in the left substring the string may now
                # be fully grown, so we re-evaluate 'self.fully_grown' here
                if (not self.fully_grown) and converged(rf_force_idx):
                    # Insert at the end of the right string, just before the current right frontier node
                    # Match pysisyphus: append to right_string (grows forward from product)
                    new_right_frontier = self.get_new_image(rf)
                    self.new_image_inds.append(self.left_size)
                    self.right_string.append(new_right_frontier)
                    self._set_images_from_strings()
                    logger.info("Added new right frontier node.")
                    self.reparam_in = 0

                logger.debug("New image indices: %s", self.new_image_inds)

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
        """Rank interior images by energy for TS refinement (highest first)."""
        nimages = len(full_path)
        margin = max(2, nimages // 5)
        search_start = margin
        search_end = nimages - margin
        if search_start >= search_end:
            search_start = 1 if nimages > 2 else 0
            search_end = nimages - 1 if nimages > 2 else nimages

        valid_energies = [
            (i, energies[i])
            for i in range(search_start, search_end)
            if energies[i] != float("-inf")
        ]
        if not valid_energies:
            midpoint = nimages // 2
            logger.warning("No valid interior energies, using middle image as TS guess")
            return [(midpoint, energies[midpoint] if midpoint < len(energies) else 0.0)]

        valid_energies.sort(key=lambda x: x[1], reverse=True)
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
        kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, Atoms, bool]:
        """Refine TS guesses, trying fallbacks when refinement lands on a minimum."""
        logger.info("Growing String: Refining TS with local optimization...")
        ts_strategy = LocalTSStrategy(explorer=self.explorer, profiler=self.profiler)
        raw_ref_fmax = kwargs.get("ts_refinement_fmax")
        ts_refinement_fmax = 0.01 if raw_ref_fmax is None else float(raw_ref_fmax)
        raw_ref_steps = kwargs.get("ts_refinement_steps")
        ts_refinement_steps = 500 if raw_ref_steps is None else int(raw_ref_steps)
        raw_max_cand = kwargs.get("ts_refinement_candidates")
        max_candidates = 3 if raw_max_cand is None else int(raw_max_cand)
        ts_refinement_optimizer = local_optimizer_name

        ts_call_kwargs = pick_pass_through_kwargs(kwargs, LOCAL_OPTIMIZATION_RUN_KEYS)
        ts_call_kwargs.pop("local_optimizer_name", None)
        cleanup_frequencies = kwargs.get("cleanup_frequencies")

        best_result: dict[str, Any] | None = None
        best_structure: Atoms | None = None
        best_converged = False

        for rank, (candidate_index, candidate_energy) in enumerate(ts_candidates[:max_candidates]):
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
                calculate_frequencies=True,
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

        if best_result is not None and best_structure is not None:
            logger.warning(
                "Growing String: TS refinement did not yield a first-order saddle; "
                "returning best-effort refined structure"
            )
            return best_result, best_structure, best_converged

        midpoint = full_path[len(full_path) // 2]
        return None, ensure_atoms(midpoint, "TS fallback"), False

    def _perpendicular_force(self, image_i: int, forces: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (perp force, max per-atom |perp|) for a free node."""
        forces_arr = np.asarray(forces, dtype=float)
        forces_flat = forces_arr.flatten()
        tangent = self.get_tangent(image_i)
        parallel = np.dot(forces_flat, tangent) * tangent
        perp = (forces_flat - parallel).reshape(forces_arr.shape)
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

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            [self.images[i] for i in free_indices],
            calculator,
            self.supports_batch,
        )
        self.supports_batch = batch_ok

        node_energies: dict[int, float] = {}
        node_forces: dict[int, np.ndarray] = {}
        active: dict[int, dict[str, Any]] = {}
        for local_i, image_i in enumerate(free_indices):
            energy_i = float(energies[local_i])
            forces = np.asarray(forces_list[local_i], dtype=float)
            node_energies[image_i] = energy_i
            node_forces[image_i] = forces
            _perp, max_perp = self._perpendicular_force(image_i, forces)
            if max_perp < fmax:
                continue
            active[image_i] = {
                "step_size": min(0.1, max(0.01, max_perp * 0.001)),
                "previous_energy": energy_i,
                "forces": forces,
            }

        min_step_size = 1e-4
        max_step_size = 0.1

        for _step_iter in range(max_steps):
            if not active:
                break

            old_positions: dict[int, np.ndarray] = {}
            for image_i, state in list(active.items()):
                atoms = self.images[image_i]
                perp, max_perp = self._perpendicular_force(image_i, state["forces"])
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
                if energy_change < 0:
                    new_force_arr = np.asarray(new_forces[local_i], dtype=float)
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
        cache: dict[int, tuple[bytes, float, np.ndarray]] | None = getattr(
            self, "_endpoint_eval_cache", None
        )
        if cache is None:
            cache = {}
            self._endpoint_eval_cache = cache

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
        from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

        calc = reactant.calc or product.calc
        sym = molecular_symmetry_from_calculator(calc)
        has_active_symmetry = sym is not None and sym.should_project
        has_constraints = bool(
            getattr(reactant, "constraints", None)
            or getattr(product, "constraints", None)
            or getattr(self.explorer, "constraints", None)
        )
        has_custom_opt_kwargs = bool(getattr(self.explorer, "optimizer_kwargs", None))
        has_initial_hessian = getattr(self.explorer, "initial_hessian", None) is not None
        can_batch = (
            not has_active_symmetry
            and not has_constraints
            and not has_custom_opt_kwargs
            and not has_initial_hessian
        )
        batched = (
            try_optimize_independent_lbfgs(calc, [reactant, product], fmax=fmax, max_steps=200)
            if can_batch
            else None
        )
        if batched is not None:
            logger.info("Growing String: Batched LBFGS of reactant and product endpoints...")
            optimized, _converged, _steps = batched
            reactant_out = ensure_atoms(optimized[0], "Batched endpoint optimization")
            product_out = ensure_atoms(optimized[1], "Batched endpoint optimization")
            if reactant_out.calc is None and reactant.calc is not None:
                reactant_out.calc = reactant.calc
            if product_out.calc is None and product.calc is not None:
                product_out.calc = product.calc
            return reactant_out, product_out

        logger.info("Growing String: Optimizing reactant to local minimum...")
        minima_strategy = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler)
        r_result = minima_strategy.run(
            [reactant], fmax=fmax, steps=200, local_optimizer_name="lbfgs"
        )
        reactant_out = ensure_atoms(r_result["optimized_atoms"], "Local minima optimization")

        logger.info("Growing String: Optimizing product to local minimum...")
        p_result = minima_strategy.run(
            [product], fmax=fmax, steps=200, local_optimizer_name="lbfgs"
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
            else (raw_npoints if raw_npoints is not None else 15)
        )
        raw_fmax = run_extra.get("fmax")
        fmax = 0.05 if raw_fmax is None else float(raw_fmax)
        raw_perp_relaxed = run_extra.get("perp_thresh_relaxed")
        perp_thresh_relaxed = 1.0 if raw_perp_relaxed is None else float(raw_perp_relaxed)
        raw_reparam_check = run_extra.get("reparam_check")
        self.reparam_check = "rms" if raw_reparam_check is None else str(raw_reparam_check)
        self.perp_thresh_relaxed = perp_thresh_relaxed
        self.sk = 1.0 / max(self.max_nodes - 1, 1)

        reactant, product = atoms_list[0].copy(), atoms_list[1].copy()
        if self.explorer is not None:
            PathManager.attach_calculators(self.explorer, [reactant, product])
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
        distance_threshold = float(
            raw_dist_thresh
            if raw_dist_thresh is not None
            else (raw_step_size if raw_step_size is not None else 0.05)
        )
        growth_settings = {
            **run_extra,
            "require_ts": resolved_require_ts,
            "fmax": fmax,
            "max_steps": 200 if raw_steps is None else int(raw_steps),
            "perp_thresh": 0.05 if raw_perp_thresh is None else float(raw_perp_thresh),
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
        self.perp_forces_list = []
        self.new_image_inds = []
        self._endpoint_eval_cache = {}
        self._growth_steps = 0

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

        def _check_strings_met() -> bool:
            if len(self.left_string) == 0 or len(self.right_string) == 0:
                return False
            forward_tip = self.left_string[-1].positions
            backward_tip = self.right_string[-1].positions
            distance = float(np.linalg.norm(forward_tip - backward_tip))
            min_images_for_convergence = min(6, self.max_nodes // 2)
            if distance < distance_threshold and (
                self.string_size >= min_images_for_convergence or self.fully_grown
            ):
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
            self.all_energies.append(energies)
            if len(self.all_energies) > 2:
                del self.all_energies[:-2]
            self.all_forces.append(forces_list)
            if len(self.all_forces) > 2:
                del self.all_forces[:-2]

            if _check_strings_met():
                strings_met = True
                break

            if was_fully_grown:
                max_interior_perp = max(
                    (
                        self._perpendicular_force(i, forces_list[i])[1]
                        for i in range(1, len(self.images) - 1)
                    ),
                    default=0.0,
                )
                if max_interior_perp < fmax:
                    logger.info(
                        "Growing String: Full-string perpendicular forces converged "
                        "(max_perp=%.6f < fmax=%.6f)",
                        max_interior_perp,
                        fmax,
                    )
                    break

            self.reparametrize(perp_thresh, reparam_every, reparam_every_full)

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

        energies = PathManager.path_energies(full_path, image_label="growing-string")
        ts_candidates = self._rank_ts_guess_candidates(full_path, energies)
        ts_guess = full_path[ts_candidates[0][0]]

        ts_result: dict[str, Any] | None = None
        if refine_ts:
            ts_result, ts_structure, ts_converged = self._refine_ts_candidates(
                ts_candidates,
                full_path,
                local_optimizer_name=local_optimizer_name,
                kwargs=growth_settings,
            )
        else:
            ts_structure = ts_guess
            ts_converged = strings_met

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
            result["search_path"] = full_path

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
            publish_frequency_fields=True,
        )

        return self._merge_profiler_results(result)

    def run(
        self,
        atoms_list: list[Atoms],
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        require_ts: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Atoms | list[Atoms] | bool | int | float | str]:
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

"""IRC (Intrinsic Reaction Coordinate) path calculation strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_IRC_STEP_SIZE,
    DEFAULT_IRC_STEPS,
)
from famex.optimizers.messages import max_atomic_force
from famex.strategies.helpers import (
    _get_local_optimizer_class,
    _validate_minima_optimizer,
    build_optimizer_kwargs,
    optimizer_context,
    profiler_section,
    try_batched_minima_lbfgs,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import IRC_RUN_KEYS, take_allowed_kwargs
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_non_negative_float,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)


class LocalIRCStrategy(BaseStrategy):
    """IRC (Intrinsic Reaction Coordinate) path calculation strategy."""

    metadata = StrategyMetadata(
        name="path:irc",
        target="path",
        strategy="irc",
        description="IRC (Intrinsic Reaction Coordinate) path from transition state",
        aliases=["irc", "local:irc", "local-irc"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_IRC_STEPS,
        step_size: float = DEFAULT_IRC_STEP_SIZE,
        direction: str = "both",
        validate_ts: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        atoms_list = list(atoms_list)
        self.validate_inputs(atoms_list)

        fmax = require_positive_float("fmax", fmax)
        step_size = require_positive_float("step_size", step_size)
        steps = require_positive_int("steps", steps)

        direction_key = direction.lower()
        if direction_key not in ("forward", "backward", "both"):
            msg = f"Invalid direction: {direction}. Must be 'forward', 'backward', or 'both'"
            raise ValueError(msg)

        run_extra = take_allowed_kwargs(kwargs, IRC_RUN_KEYS, context="path:irc")
        local_optimizer_name = str(run_extra.get("local_optimizer_name", "lbfgs"))
        _validate_minima_optimizer(local_optimizer_name, context="IRC endpoint optimization")
        verbose = int(run_extra.get("verbose", getattr(self.explorer, "verbose", 1)))
        raw_imag = run_extra.get("imag_threshold", IMAGINARY_MODE_THRESHOLD_CM)
        imag_threshold = require_non_negative_float("imag_threshold", raw_imag)

        if self.profiler is not None:
            self.profiler.snapshot_memory()

        if len(atoms_list) != 1:
            msg = (
                "IRC runner expects a single structure (transition state), "
                f"got {len(atoms_list)} structures"
            )
            raise ValueError(msg)
        atoms_input = atoms_list[0]

        ts_atoms = atoms_input.copy()

        with profiler_section(self.profiler, "calculator_setup"):
            self.explorer._create_and_attach_calculator(ts_atoms, needs_hessian=True)
            self.explorer._apply_constraints(ts_atoms)

        validated_freq: FrequencyAnalysis | None = None
        if validate_ts:
            with profiler_section(self.profiler, "ts_validation"):
                _validation_result, freq_raw = validate_ts_structure(
                    ts_atoms,
                    self.explorer,
                    threshold=imag_threshold,
                    return_hessian=True,
                )
                if isinstance(freq_raw, FrequencyAnalysis):
                    validated_freq = freq_raw

        transition_mode, hessian_used = self._get_transition_vector(
            ts_atoms,
            freq_analysis=validated_freq,
            imag_threshold=imag_threshold,
        )

        logger.info("Starting IRC calculation from transition state")
        logger.info("Direction: %s, Max steps: %s, Step size: %s", direction, steps, step_size)
        logger.info("Force threshold: %s eV/Å", fmax)

        forward_path: list[Atoms] = []
        backward_path: list[Atoms] = []
        total_irc_steps = 0

        def snapshot(atoms: Atoms, energy: float | None = None) -> Atoms:
            """Copy a frame and keep its potential energy after the calculator is dropped."""
            if energy is None:
                energy = float(atoms.get_potential_energy())
            if not np.isfinite(energy):
                raise RuntimeError("Calculator returned non-finite energy during IRC")
            saved = cast(Atoms, atoms.copy())
            saved.info["potential_energy"] = float(energy)
            saved.info["energy"] = float(energy)
            return saved

        ts_energy_ref = float(ts_atoms.get_potential_energy())
        if not np.isfinite(ts_energy_ref):
            raise RuntimeError("Calculator returned non-finite energy at IRC transition state")

        def displace_along_mode(sign: float) -> Atoms:
            mode_3d = transition_mode.reshape((-1, 3))
            masses = np.maximum(np.asarray(ts_atoms.get_masses(), dtype=float), 1e-12)
            sqrt_m = np.sqrt(masses[:, np.newaxis])
            q_vec = mode_3d * sqrt_m
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm < 1e-12:
                raise RuntimeError("IRC transition vector has zero mass-weighted norm")
            q_hat = q_vec / q_norm
            base_pos = ts_atoms.get_positions()
            trial_step = step_size
            displaced = cast(Atoms, ts_atoms.copy())
            self.explorer._create_and_attach_calculator(displaced)
            for _attempt in range(5):
                cart_disp = sign * trial_step * (q_hat / sqrt_m)
                displaced.set_positions(base_pos + cart_disp)
                trial_e = float(displaced.get_potential_energy())
                if np.isfinite(trial_e) and trial_e <= ts_energy_ref + 1e-4:
                    return displaced
                trial_step *= 0.5
            # If rectilinear displacement remains slightly uphill after 4 halvings,
            # preserve the requested initial kick so flat/anharmonic saddles still advance.
            displaced.set_positions(base_pos + sign * step_size * (q_hat / sqrt_m))
            return displaced

        def _mass_weighted_forces(current: Atoms, forces: np.ndarray) -> np.ndarray:
            if not np.all(np.isfinite(forces)):
                raise RuntimeError("Calculator returned non-finite forces during IRC")
            masses = np.maximum(np.asarray(current.get_masses(), dtype=float), 1e-12)
            return np.asarray(forces / np.sqrt(masses[:, np.newaxis]), dtype=float)

        def _advance_one_step(
            current: Atoms,
            mw_forces: np.ndarray,
            effective_step: float,
        ) -> Atoms | None:
            mw_forces_norm = float(np.linalg.norm(mw_forces))
            if mw_forces_norm < 1e-10:
                return None
            masses = np.maximum(np.asarray(current.get_masses(), dtype=float), 1e-12)
            step_direction = mw_forces / mw_forces_norm
            displacement = effective_step * step_direction / np.sqrt(masses[:, np.newaxis])
            next_atoms = current.copy()
            next_atoms.set_positions(current.get_positions() + displacement)
            if current.calc is not None:
                next_atoms.calc = current.calc
            else:
                self.explorer._create_and_attach_calculator(next_atoms)
            return cast(Atoms, next_atoms)

        def _follow_irc_branches(
            branch_starts: dict[str, Atoms],
            max_steps: int,
        ) -> tuple[dict[str, list[Atoms]], dict[str, bool]]:
            """Advance one or two IRC tips in lockstep with optional batched force evals."""
            nonlocal total_irc_steps
            branch_labels = tuple(branch_starts.keys())
            tips: dict[str, Atoms] = {
                label: start_atoms.copy() for label, start_atoms in branch_starts.items()
            }
            paths: dict[str, list[Atoms]] = {label: [] for label in branch_labels}
            active: dict[str, bool] = dict.fromkeys(branch_labels, True)
            converged: dict[str, bool] = dict.fromkeys(branch_labels, False)
            eff_steps: dict[str, float] = dict.fromkeys(branch_labels, step_size)
            min_damped_step = 0.1 * step_size
            prev_mw_map: dict[str, np.ndarray] = {}
            prev_energy_map: dict[str, float] = {}

            calculator: Any = None
            for tip in tips.values():
                if tip.calc is None:
                    self.explorer._create_and_attach_calculator(tip)
                if calculator is None and tip.calc is not None:
                    calculator = tip.calc

            supports_batch = len(branch_labels) > 1 and StrategyUtils.check_batch_support(
                calculator
            )
            pending_polish: list[tuple[str, Atoms]] = []

            init_energies, init_forces, supports_batch = (
                StrategyUtils.calculate_batch_energies_forces(
                    [tips[label] for label in branch_labels],
                    calculator,
                    supports_batch,
                )
            )
            cur_forces_map: dict[str, np.ndarray] = {}
            for label, energy_val, force_val in zip(
                branch_labels, init_energies, init_forces, strict=True
            ):
                f_arr = np.asarray(force_val, dtype=float)
                prev_mw_map[label] = _mass_weighted_forces(tips[label], f_arr)
                prev_energy_map[label] = float(energy_val)
                cur_forces_map[label] = f_arr
                paths[label].append(snapshot(tips[label], energy=float(energy_val)))

            accepted_steps_map: dict[str, int] = dict.fromkeys(branch_labels, 0)
            while any(active.values()):
                step_labels: list[str] = []
                next_tips: dict[str, Atoms] = {}
                for label in branch_labels:
                    if not active[label]:
                        continue
                    if accepted_steps_map[label] >= max_steps:
                        active[label] = False
                        continue
                    max_force = max_atomic_force(cur_forces_map[label])
                    if max_force < fmax:
                        logger.debug(
                            "IRC converged to minimum (max force: %.6f eV/Å), optimizing endpoint",
                            max_force,
                        )
                        pending_polish.append((label, tips[label]))
                        active[label] = False
                        converged[label] = True
                        continue
                    advanced = _advance_one_step(tips[label], prev_mw_map[label], eff_steps[label])
                    if advanced is None:
                        active[label] = False
                        continue
                    step_labels.append(label)
                    next_tips[label] = advanced

                if not step_labels:
                    break

                eval_batch = supports_batch and len(step_labels) > 1
                batch_energies, forces_list, batch_used = (
                    StrategyUtils.calculate_batch_energies_forces(
                        [next_tips[label] for label in step_labels],
                        calculator,
                        eval_batch,
                    )
                )
                if eval_batch:
                    supports_batch = batch_used

                accepted_any = False
                for label, energy_val, force_val in zip(
                    step_labels, batch_energies, forces_list, strict=True
                ):
                    f_arr = np.asarray(force_val, dtype=float)
                    mw_new = _mass_weighted_forces(next_tips[label], f_arr)
                    e_new = float(energy_val)
                    overshot = (
                        float(np.dot(mw_new.ravel(), prev_mw_map[label].ravel())) < 0.0
                        or e_new > prev_energy_map[label] + 1e-6
                    )
                    if overshot:
                        eff_steps[label] *= 0.5
                        if eff_steps[label] < min_damped_step:
                            best_tip = (
                                next_tips[label] if e_new <= prev_energy_map[label] else tips[label]
                            )
                            pending_polish.append((label, best_tip))
                            active[label] = False
                        continue

                    paths[label].append(snapshot(next_tips[label], energy=e_new))
                    tips[label] = next_tips[label]
                    cur_forces_map[label] = f_arr
                    prev_mw_map[label] = mw_new
                    prev_energy_map[label] = e_new
                    eff_steps[label] = min(step_size, eff_steps[label] * 1.25)
                    accepted_steps_map[label] += 1
                    accepted_any = True

                if accepted_any:
                    total_irc_steps += 1

            if pending_polish:
                labels = [label for label, _atoms in pending_polish]
                polished = self._polish_irc_endpoints(
                    [atoms for _label, atoms in pending_polish],
                    fmax=fmax,
                    local_optimizer_name=local_optimizer_name,
                    verbose=verbose,
                )
                for label, polished_atoms in zip(labels, polished, strict=True):
                    p_forces = np.asarray(polished_atoms.get_forces(), dtype=float)
                    _ = _mass_weighted_forces(polished_atoms, p_forces)
                    polished_energy = float(polished_atoms.get_potential_energy())
                    paths[label].append(snapshot(polished_atoms, energy=polished_energy))
                    if not converged[label]:
                        converged[label] = (
                            max_atomic_force(p_forces) < fmax
                            and polished_energy <= prev_energy_map[label] + 1e-4
                        )

            return paths, converged

        def follow_irc_downhill(initial_atoms: Atoms, max_steps: int) -> tuple[list[Atoms], bool]:
            paths, converged = _follow_irc_branches({"single": initial_atoms}, max_steps)
            return paths["single"], converged["single"]

        def follow_irc_downhill_both(
            forward_start: Atoms,
            backward_start: Atoms,
            max_steps: int,
        ) -> tuple[list[Atoms], bool, list[Atoms], bool]:
            paths, converged = _follow_irc_branches(
                {"forward": forward_start, "backward": backward_start},
                max_steps,
            )
            return (
                paths["forward"],
                converged["forward"],
                paths["backward"],
                converged["backward"],
            )

        forward_converged = True
        backward_converged = True
        with profiler_section(self.profiler, "irc_calculation"):
            if direction_key == "both":
                logger.debug("Following IRC in forward and backward directions (batched)")
                forward_path, forward_converged, backward_path, backward_converged = (
                    follow_irc_downhill_both(
                        displace_along_mode(1.0),
                        displace_along_mode(-1.0),
                        steps,
                    )
                )
            else:
                if direction_key == "forward":
                    logger.debug("Following IRC in forward direction")
                    forward_path, forward_converged = follow_irc_downhill(
                        displace_along_mode(1.0), steps
                    )
                if direction_key == "backward":
                    logger.debug("Following IRC in backward direction")
                    backward_path, backward_converged = follow_irc_downhill(
                        displace_along_mode(-1.0), steps
                    )

        ts_snapshot = snapshot(ts_atoms, energy=ts_energy_ref)
        if direction_key == "both":
            trajectory = [
                *list(reversed(backward_path)),
                ts_snapshot,
                *forward_path,
            ]
            irc_converged = forward_converged and backward_converged
        elif direction_key == "forward":
            trajectory = [ts_snapshot, *forward_path]
            irc_converged = forward_converged
        else:
            trajectory = [*list(reversed(backward_path)), ts_snapshot]
            irc_converged = backward_converged

        logger.info("IRC calculation completed: %s images generated", len(trajectory))
        logger.info(
            "Forward path: %s images, Backward path: %s images",
            len(forward_path),
            len(backward_path),
        )

        result = self.prepare_result(
            trajectory,
            steps_taken=total_irc_steps,
            converged=irc_converged,
            trajectory=trajectory,
            forward_path=forward_path,
            backward_path=backward_path,
        )

        result["hessian_computed"] = True
        result["hessian"] = hessian_used

        return self._merge_profiler_results(result)

    def _polish_irc_endpoints(
        self,
        tips: list[Atoms],
        *,
        fmax: float,
        local_optimizer_name: str = "lbfgs",
        verbose: int = 1,
    ) -> list[Atoms]:
        """Polish one or two IRC endpoints; use batched LBFGS when possible."""
        _validate_minima_optimizer(local_optimizer_name, context="IRC endpoint optimization")
        if not tips:
            return []

        prepared: list[Atoms] = []
        for tip in tips:
            opt_copy = tip.copy()
            self.explorer._create_and_attach_calculator(opt_copy)
            self.explorer._apply_constraints(opt_copy)
            prepared.append(opt_copy)

        batched = try_batched_minima_lbfgs(
            self.explorer,
            prepared,
            fmax=fmax,
            steps=DEFAULT_IRC_STEPS,
            local_optimizer_name=local_optimizer_name,
        )
        if batched is not None:
            return batched[0]

        opt_class = _get_local_optimizer_class(local_optimizer_name)
        opt_kwargs_base = build_optimizer_kwargs(
            local_optimizer_name, self.explorer, target="minima_local"
        )
        opt_kwargs_base.setdefault("verbose", verbose)
        if self.profiler is not None:
            opt_kwargs_base["profiler"] = self.profiler

        polished: list[Atoms] = []
        for atoms in prepared:
            opt = opt_class(atoms, **dict(opt_kwargs_base))
            with optimizer_context(opt):
                opt.run(fmax=fmax, steps=DEFAULT_IRC_STEPS)
            polished.append(atoms)
        return polished

    def _get_transition_vector(
        self,
        ts_atoms: Atoms,
        imag_threshold: float,
        freq_analysis: FrequencyAnalysis | None = None,
    ) -> tuple[np.ndarray, NDArray[np.float64]]:
        """Return the imaginary-mode eigenvector and the Hessian used for it."""
        if freq_analysis is not None:
            freq = freq_analysis
            if freq._hessian is None:
                raise RuntimeError("Validated FrequencyAnalysis is missing a Hessian matrix")
            hessian_used = np.asarray(freq._hessian, dtype=np.float64)
        else:
            if ts_atoms.calc is None:
                self.explorer._create_and_attach_calculator(ts_atoms, needs_hessian=True)
            hessian_method = (
                "finite_differences"
                if getattr(self.explorer, "force_finite_diff_hessian", False)
                else "auto"
            )
            freq = FrequencyAnalysis(
                atoms=ts_atoms,
                calculator=ts_atoms.calc,
                verbose=0,
                respect_constraints=True,
            )
            hessian_used = np.asarray(freq.require_hessian(method=hessian_method), dtype=np.float64)
            freq.diagonalize_hessian()

        frequencies = freq.get_frequencies(unit="cm-1", imag_threshold=imag_threshold)
        modes = freq.get_normal_modes()

        imag = frequencies < -imag_threshold
        if not np.any(imag):
            msg = (
                "IRC requires a transition-state imaginary mode "
                f"(frequency < -{imag_threshold} cm^-1); none found."
            )
            raise RuntimeError(msg)

        mode_idx = int(np.argmin(np.where(imag, frequencies, np.inf)))
        raw_mode = np.asarray(modes[:, mode_idx], dtype=np.float64)
        if len(freq.indices) < len(ts_atoms):
            full_mode = np.zeros((len(ts_atoms), 3), dtype=np.float64)
            full_mode[np.asarray(freq.indices, dtype=int)] = raw_mode.reshape(-1, 3)
            mode = full_mode.ravel()
        else:
            mode = raw_mode
        norm = float(np.linalg.norm(mode))
        if norm < 1e-12:
            msg = "IRC transition vector has zero norm"
            raise RuntimeError(msg)

        logger.debug(
            "IRC transition vector from mode %.1f cm^-1",
            float(frequencies[mode_idx]),
        )
        return mode / norm, hessian_used


REGISTRY.register(LocalIRCStrategy)

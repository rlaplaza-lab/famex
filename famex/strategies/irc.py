"""IRC (Intrinsic Reaction Coordinate) path calculation strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM, STANDARD_TEMPERATURE_K
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.core.registry import REGISTRY
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    CONSTRAINT_TANGENT_NORM_FLOOR,
    DEFAULT_FMAX,
    DEFAULT_IRC_STEP_SIZE,
    DEFAULT_IRC_STEPS,
    max_atomic_force,
)
from famex.strategies.helpers import (
    BatchBandEvaluator,
    coerce_step_count,
    compute_diagonalized_frequencies,
    profiler_section,
    resolve_and_validate_minima_optimizer,
    resolve_verbose,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import IRC_RUN_KEYS, take_allowed_kwargs
from famex.strategies.local import LocalOptimizationConfig, run_local_optimization_pass
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    ZERO_NORM_TOL,
    require_non_negative_float,
    require_positive_float,
    require_positive_int,
    resolve_optional_param,
)

logger = get_famex_logger(__name__)

_IRC_DISPLACE_MAX_HALVINGS = 5
_IRC_DISPLACE_ENERGY_TOL = 1e-4  # eV tolerance on initial uphill kick / endpoint polish
_IRC_MONOTONIC_ENERGY_TOL = 1e-6  # eV tolerance on step-to-step energy rise
_IRC_MIN_DAMPING_RATIO = 0.1
_IRC_STEP_GROWTH_FACTOR = 1.25


class LocalIRCStrategy(BaseStrategy):
    """IRC (Intrinsic Reaction Coordinate) path calculation strategy."""

    metadata = StrategyMetadata(
        name="path:irc",
        target="path",
        strategy="irc",
        description="IRC (Intrinsic Reaction Coordinate) path from transition state",
        aliases=["irc"],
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
        atoms_seq = list(atoms_list)
        self.validate_inputs(atoms_seq)
        fmax = require_positive_float("fmax", fmax)
        step_size = require_positive_float("step_size", step_size)
        steps = require_positive_int("steps", steps)

        direction_key = direction.lower()
        if direction_key not in ("forward", "backward", "both"):
            raise ValueError(
                f"Invalid direction: {direction}. Must be 'forward', 'backward', or 'both'"
            )
        if len(atoms_seq) != 1:
            raise ValueError(
                f"IRC runner expects a single structure (transition state), got {len(atoms_seq)} structures"
            )

        run_extra = take_allowed_kwargs(kwargs, IRC_RUN_KEYS, context="path:irc")
        local_optimizer_name = resolve_and_validate_minima_optimizer(
            run_extra.get("local_optimizer_name"), context="IRC endpoint optimization"
        )
        verbose = resolve_verbose(run_extra, self.explorer)
        imag_threshold = resolve_optional_param(
            run_extra.get("imag_threshold"),
            IMAGINARY_MODE_THRESHOLD_CM,
            require_non_negative_float,
            "imag_threshold",
        )

        if self.profiler is not None:
            self.profiler.snapshot_memory()

        ts_atoms = atoms_seq[0].copy()
        want_hessian_calc = not getattr(self.explorer, "force_finite_diff_hessian", False)
        with profiler_section(self.profiler, "calculator_setup"):
            self.explorer._create_and_attach_calculator(ts_atoms, needs_hessian=want_hessian_calc)
            self.explorer.apply_constraints(ts_atoms)
            wrap_calculator_with_profiler(ts_atoms, self.profiler)

        validated_freq: FrequencyAnalysis | None = None
        validation_result: dict[str, Any] | None = None
        if validate_ts:
            with profiler_section(self.profiler, "ts_validation"):
                val_raw, freq_raw = validate_ts_structure(
                    ts_atoms, self.explorer, threshold=imag_threshold, return_hessian=True
                )
                if isinstance(val_raw, dict):
                    validation_result = val_raw
                if isinstance(freq_raw, FrequencyAnalysis):
                    validated_freq = freq_raw

        transition_mode, hessian_used, raw_indices = self._get_transition_vector(
            ts_atoms, freq_analysis=validated_freq, imag_threshold=imag_threshold
        )
        hessian_indices = list(raw_indices)

        logger.info(
            "Starting IRC calculation: direction=%s, steps=%s, step_size=%s, fmax=%s",
            direction,
            steps,
            step_size,
            fmax,
        )

        ts_energy_ref = float(ts_atoms.get_potential_energy())
        if not np.isfinite(ts_energy_ref):
            raise RuntimeError("Calculator returned non-finite energy at IRC transition state")

        sqrt_m = np.sqrt(np.maximum(np.asarray(ts_atoms.get_masses(), dtype=float), ZERO_NORM_TOL))[
            :, None
        ]

        # Unwrap TS point-group projection before stepping onto symmetry-breaking IRC branches.
        branch_seed = copy_atoms_preserving_charge_spin(ts_atoms, copy_calc=True)
        if branch_seed.calc is not None:
            branch_seed.calc = unwrap_symmetry_calculator(branch_seed.calc)

        directions: list[tuple[str, float]] = []
        if direction_key in ("forward", "both"):
            directions.append(("forward", 1.0))
        if direction_key in ("backward", "both"):
            directions.append(("backward", -1.0))

        branch_starts, initial_evals, evaluator = self._displace_along_mode(
            branch_seed,
            transition_mode,
            sqrt_m,
            ts_energy_ref,
            step_size,
            directions=directions,
        )

        with profiler_section(self.profiler, "irc_calculation"):
            branch_paths, branch_conv, total_irc_steps = self._follow_irc_branches(
                branch_starts,
                initial_evals=initial_evals,
                evaluator=evaluator,
                sqrt_m=sqrt_m,
                step_size=step_size,
                fmax=fmax,
                max_steps=steps,
                local_optimizer_name=local_optimizer_name,
                verbose=verbose,
            )

        forward_path = branch_paths.get("forward", [])
        backward_path = branch_paths.get("backward", [])
        ts_snapshot = self._snapshot_irc_frame(ts_atoms, energy=ts_energy_ref)
        trajectory = [*reversed(backward_path), ts_snapshot, *forward_path]
        irc_converged = all(branch_conv.values())

        result = self.prepare_result(
            trajectory,
            steps_taken=total_irc_steps,
            converged=irc_converged,
            trajectory=list(trajectory),
            forward_path=forward_path,
            backward_path=backward_path,
        )
        result["hessian_computed"] = True
        result["hessian"] = hessian_used
        result["indices"] = hessian_indices
        if validation_result is not None:
            result["ts_validation"] = validation_result
        return self._merge_profiler_results(result)

    @staticmethod
    def _snapshot_irc_frame(atoms: Atoms, energy: float) -> Atoms:
        e_val = float(energy)
        if not np.isfinite(e_val):
            raise RuntimeError("Calculator returned non-finite energy during IRC")
        saved = cast(Atoms, atoms.copy())
        saved.info["potential_energy"] = e_val
        saved.info["energy"] = e_val
        return saved

    @staticmethod
    def _mw_forces(forces: np.ndarray, sqrt_m: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(forces)):
            raise RuntimeError("Calculator returned non-finite forces during IRC")
        return np.asarray(forces / sqrt_m, dtype=float)

    def _displace_along_mode(
        self,
        ts_atoms: Atoms,
        transition_mode: np.ndarray,
        sqrt_m: np.ndarray,
        ts_energy_ref: float,
        step_size: float,
        *,
        directions: Sequence[tuple[str, float]],
    ) -> tuple[dict[str, Atoms], dict[str, tuple[float, np.ndarray]], BatchBandEvaluator]:
        q_vec = transition_mode.reshape((-1, 3)) * sqrt_m
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm < ZERO_NORM_TOL:
            raise RuntimeError("IRC transition vector has zero mass-weighted norm")
        q_hat = q_vec / q_norm
        base_pos = ts_atoms.get_positions()
        unit_disp = q_hat / sqrt_m

        candidates: dict[str, Atoms] = {
            label: copy_atoms_preserving_charge_spin(ts_atoms, copy_calc=True)
            for label, _ in directions
        }
        evaluator = BatchBandEvaluator.for_images(
            list(candidates.values()),
            enabled=(len(directions) > 1),
            profiler=self.profiler,
        )
        signs = dict(directions)
        pending = [label for label, _ in directions]
        trial_steps = dict.fromkeys(pending, step_size)
        last_trials = dict(trial_steps)
        initial_evals: dict[str, tuple[float, np.ndarray]] = {}

        for _ in range(_IRC_DISPLACE_MAX_HALVINGS):
            if not pending:
                break
            for label in pending:
                last_trials[label] = trial_steps[label]
                candidates[label].set_positions(
                    base_pos + signs[label] * trial_steps[label] * unit_disp
                )
            energies, forces_list = evaluator.evaluate(
                [candidates[label] for label in pending],
                allow_batch=(len(pending) > 1),
            )
            next_pending: list[str] = []
            for label, e_val, f_val in zip(pending, energies, forces_list, strict=True):
                trial_e = float(e_val)
                trial_f = np.asarray(f_val, dtype=float)
                initial_evals[label] = (trial_e, trial_f)
                if np.isfinite(trial_e) and trial_e <= ts_energy_ref + _IRC_DISPLACE_ENERGY_TOL:
                    continue
                trial_steps[label] *= 0.5
                next_pending.append(label)
            pending = next_pending

        for label in pending:
            logger.warning(
                "IRC initial displacement (sign=%+.0f) did not decrease energy after %d halvings; "
                "proceeding with smallest trial step (%.4f)",
                signs[label],
                _IRC_DISPLACE_MAX_HALVINGS,
                last_trials[label],
            )
        return candidates, initial_evals, evaluator

    def _advance_irc_step(
        self,
        current: Atoms,
        mw_f: np.ndarray,
        sqrt_m: np.ndarray,
        eff_step: float,
    ) -> Atoms | None:
        norm = float(np.linalg.norm(mw_f))
        if norm < CONSTRAINT_TANGENT_NORM_FLOOR:
            return None
        next_atoms = copy_atoms_preserving_charge_spin(current, copy_calc=True)
        next_atoms.set_positions(current.get_positions() + eff_step * (mw_f / norm) / sqrt_m)
        return next_atoms

    def _follow_irc_branches(
        self,
        branch_starts: dict[str, Atoms],
        *,
        initial_evals: dict[str, tuple[float, np.ndarray]] | None = None,
        evaluator: BatchBandEvaluator | None = None,
        sqrt_m: np.ndarray,
        step_size: float,
        fmax: float,
        max_steps: int,
        local_optimizer_name: str,
        verbose: int,
    ) -> tuple[dict[str, list[Atoms]], dict[str, bool], int]:
        total_irc_steps = 0
        labels = tuple(branch_starts)
        tips: dict[str, Atoms] = {
            label: copy_atoms_preserving_charge_spin(start, copy_calc=True)
            for label, start in branch_starts.items()
        }

        if evaluator is None:
            evaluator = BatchBandEvaluator.for_images(
                list(tips.values()),
                enabled=(len(labels) > 1),
                profiler=self.profiler,
            )

        paths: dict[str, list[Atoms]] = {label: [] for label in labels}
        active = dict.fromkeys(labels, True)
        converged = dict.fromkeys(labels, False)
        eff_steps = dict.fromkeys(labels, step_size)
        min_damped = _IRC_MIN_DAMPING_RATIO * step_size
        prev_mw: dict[str, np.ndarray] = {}
        prev_e: dict[str, float] = {}
        cur_f: dict[str, np.ndarray] = {}
        pending_polish: list[tuple[str, Atoms]] = []

        if initial_evals is not None and all(label in initial_evals for label in labels):
            init_e = [initial_evals[label][0] for label in labels]
            init_f = [initial_evals[label][1] for label in labels]
        else:
            init_e, init_f = evaluator.evaluate([tips[label] for label in labels])
        for label, e_val, f_val in zip(labels, init_e, init_f, strict=True):
            e_init, f_arr = float(e_val), np.asarray(f_val, dtype=float)
            if not (np.isfinite(e_init) and np.all(np.isfinite(f_arr))):
                logger.warning(
                    "IRC %s initial displaced geometry returned non-finite energy/forces; stopping branch",
                    label,
                )
                active[label] = False
                continue
            prev_mw[label] = self._mw_forces(f_arr, sqrt_m)
            prev_e[label] = e_init
            cur_f[label] = f_arr
            paths[label].append(self._snapshot_irc_frame(tips[label], energy=e_init))

        accepted_steps = dict.fromkeys(labels, 0)
        while any(active.values()):
            step_labels: list[str] = []
            next_tips: dict[str, Atoms] = {}
            for label in labels:
                if not active[label]:
                    continue
                if max_atomic_force(cur_f[label]) < fmax:
                    active[label] = False
                    converged[label] = True
                    continue
                if accepted_steps[label] >= max_steps:
                    active[label] = False
                    continue
                advanced = self._advance_irc_step(
                    tips[label], prev_mw[label], sqrt_m, eff_steps[label]
                )
                if advanced is None:
                    pending_polish.append((label, tips[label]))
                    active[label] = False
                    continue
                step_labels.append(label)
                next_tips[label] = advanced

            if not step_labels:
                break

            b_e, b_f = evaluator.evaluate(
                [next_tips[label] for label in step_labels], allow_batch=(len(step_labels) > 1)
            )
            accepted_count = 0
            for label, e_val, f_val in zip(step_labels, b_e, b_f, strict=True):
                e_new, f_arr = float(e_val), np.asarray(f_val, dtype=float)
                if not (np.isfinite(e_new) and np.all(np.isfinite(f_arr))):
                    eff_steps[label] *= 0.5
                    if eff_steps[label] < min_damped:
                        logger.warning(
                            "IRC %s branch encountered non-finite energy/forces; stopping branch",
                            label,
                        )
                        active[label] = False
                        converged[label] = False
                    continue
                mw_new = self._mw_forces(f_arr, sqrt_m)
                if (
                    float(np.dot(mw_new.ravel(), prev_mw[label].ravel())) < 0.0
                    or e_new > prev_e[label] + _IRC_MONOTONIC_ENERGY_TOL
                ):
                    eff_steps[label] *= 0.5
                    if eff_steps[label] < min_damped:
                        best_tip = next_tips[label] if e_new <= prev_e[label] else tips[label]
                        pending_polish.append((label, best_tip))
                        active[label] = False
                    continue

                paths[label].append(self._snapshot_irc_frame(next_tips[label], energy=e_new))
                tips[label], cur_f[label], prev_mw[label], prev_e[label] = (
                    next_tips[label],
                    f_arr,
                    mw_new,
                    e_new,
                )
                eff_steps[label] = min(step_size, eff_steps[label] * _IRC_STEP_GROWTH_FACTOR)
                accepted_steps[label] += 1
                accepted_count += 1

            if accepted_count > 0:
                total_irc_steps += accepted_count
                if self.profiler is not None:
                    self.profiler.increment_call("optimizer_steps", accepted_count)

        if pending_polish:
            p_labels = [lbl for lbl, _ in pending_polish]
            budgets = [max(0, max_steps - accepted_steps[lbl]) for lbl in p_labels]
            groups = (
                [([a for _, a in pending_polish], budgets[0])]
                if len(pending_polish) > 1 and len(set(budgets)) == 1
                else [([a], b) for (_, a), b in zip(pending_polish, budgets, strict=True)]
            )
            polished: list[Atoms] = []
            for g_atoms, g_budget in groups:
                if g_budget > 0:
                    g_pol, polish_steps = self._polish_irc_endpoints(
                        g_atoms,
                        fmax=fmax,
                        steps=g_budget,
                        local_optimizer_name=local_optimizer_name,
                        verbose=verbose,
                    )
                    total_irc_steps += polish_steps
                    polished.extend(g_pol)
                else:
                    polished.extend(g_atoms)

            polish_evaluator = BatchBandEvaluator.for_images(
                polished,
                enabled=(len(polished) > 1 and evaluator.supports_batch),
                profiler=self.profiler,
            )
            pol_e, pol_f = polish_evaluator.evaluate(polished, allow_batch=(len(polished) > 1))
            for label, p_atoms, e_val, f_val in zip(p_labels, polished, pol_e, pol_f, strict=True):
                p_e, p_f = float(e_val), np.asarray(f_val, dtype=float)
                if not (np.isfinite(p_e) and np.all(np.isfinite(p_f))):
                    converged[label] = False
                    continue
                is_monotone = p_e <= prev_e[label] + _IRC_DISPLACE_ENERGY_TOL
                differs = not paths[label] or not np.allclose(
                    p_atoms.positions,
                    paths[label][-1].positions,
                    atol=CONSTRAINT_TANGENT_NORM_FLOOR,
                    rtol=0.0,
                )
                if is_monotone and differs:
                    paths[label].append(self._snapshot_irc_frame(p_atoms, energy=p_e))
                converged[label] = is_monotone and max_atomic_force(p_f) < fmax

        return paths, converged, total_irc_steps

    def _polish_irc_endpoints(
        self,
        tips: list[Atoms],
        *,
        fmax: float,
        steps: int = DEFAULT_IRC_STEPS,
        local_optimizer_name: str = "lbfgs",
        verbose: int = 1,
    ) -> tuple[list[Atoms], int]:
        """Polish one or two IRC endpoints via the shared local minima pass."""
        polished, step_counts, _, _ = run_local_optimization_pass(
            self,
            tips,
            LocalOptimizationConfig(
                fmax=fmax,
                steps=steps,
                local_optimizer_name=local_optimizer_name,
                verbose=verbose,
                calculate_frequencies=False,
                temperature=STANDARD_TEMPERATURE_K,
                stationary_point_target="minima",
                use_manager_symmetry=False,
                include_explorer_hessian=False,
                reuse_existing_calculator=True,
            ),
            local_optimizer_name,
        )
        return polished, sum(coerce_step_count(c) for c in step_counts)

    def _get_transition_vector(
        self,
        ts_atoms: Atoms,
        imag_threshold: float,
        freq_analysis: FrequencyAnalysis | None = None,
    ) -> tuple[np.ndarray, NDArray[np.float64], list[int]]:
        """Return the imaginary-mode eigenvector, Hessian, and Hessian atom indices."""
        if freq_analysis is not None:
            freq = freq_analysis
            if freq._hessian is None:
                raise RuntimeError("Validated FrequencyAnalysis is missing a Hessian matrix")
        else:
            freq = compute_diagonalized_frequencies(
                ts_atoms, self.explorer, require_hessian_matrix=True
            )
        hessian_used = np.asarray(freq._hessian, dtype=np.float64)

        frequencies = freq.get_frequencies(unit="cm-1", imag_threshold=imag_threshold)
        modes = freq.get_normal_modes(imag_threshold=imag_threshold)
        imag = frequencies < -imag_threshold
        if not np.any(imag):
            raise RuntimeError(
                f"IRC requires a transition-state imaginary mode (frequency < -{imag_threshold} cm^-1); none found."
            )

        mode_idx = int(np.argmin(np.where(imag, frequencies, np.inf)))
        raw_mode = np.asarray(modes[:, mode_idx], dtype=np.float64)
        if len(freq.indices) < len(ts_atoms):
            full_mode = np.zeros((len(ts_atoms), 3), dtype=np.float64)
            full_mode[np.asarray(freq.indices, dtype=int)] = raw_mode.reshape(-1, 3)
            mode = full_mode.ravel()
        else:
            mode = raw_mode
        norm = float(np.linalg.norm(mode))
        if norm < ZERO_NORM_TOL:
            raise RuntimeError("IRC transition vector has zero norm")

        logger.debug("IRC transition vector from mode %.1f cm^-1", float(frequencies[mode_idx]))
        return mode / norm, hessian_used, list(freq.indices)


REGISTRY.register(LocalIRCStrategy)

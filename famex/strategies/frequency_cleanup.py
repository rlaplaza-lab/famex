"""Post-optimization frequency cleanup using Hessian-based optimizers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM
from famex.analysis.symmetry import (
    molecular_symmetry_from_calculator,
    unwrap_symmetry_calculator,
)
from famex.analysis.utils import embed_sub_hessian, has_calculator_property
from famex.constraints import linear_frozen_mask
from famex.optimizers.constants import (
    DEFAULT_CLEANUP_MAX_ATTEMPTS,
    DEFAULT_STRATEGY_STEPS,
    ZERO_NORM_TOL,
    max_atomic_force,
)
from famex.strategies.helpers import (
    StationaryPointTarget,
    StrategyUtils,
    _get_local_optimizer_class,
    _validate_minima_optimizer,
    _validate_ts_optimization_setup,
    attach_step_recorder,
    optimizer_context,
    resolve_local_optimizer_name,
    supports_initial_hessian,
)
from famex.utils.logging import get_famex_logger
from famex.utils.normal_mode_atoms import fixed_atom_indices, mode_atom_indices
from famex.utils.validation import require_positive_int

__all__ = [
    "default_cleanup_optimizer_name",
    "relevant_imaginary_count",
    "run_frequency_cleanup",
    "stationary_point_is_clean",
    "target_imaginary_count",
]

logger = get_famex_logger(__name__)
_BASE_PERTURBATION_AMPLITUDE = 0.1


def _attach_initial_hessian_kwarg(
    opt_kwargs: dict[str, Any],
    atoms: Atoms,
    frequency_result: dict[str, Any],
) -> None:
    """Populate ``opt_kwargs['initial_hessian']`` from a full or partial frequency Hessian."""
    init_h = frequency_result.get("hessian")
    if init_h is None:
        return
    init_h_arr = np.asarray(init_h, dtype=float)
    n_atoms = len(atoms)
    if init_h_arr.shape == (3 * n_atoms, 3 * n_atoms):
        opt_kwargs["initial_hessian"] = init_h_arr
        return
    raw_indices = frequency_result.get("indices")
    if isinstance(raw_indices, (list, tuple, np.ndarray)) and init_h_arr.shape == (
        3 * len(raw_indices),
        3 * len(raw_indices),
    ):
        opt_kwargs["initial_hessian"] = embed_sub_hessian(init_h_arr, list(raw_indices), n_atoms)


def default_cleanup_optimizer_name(
    target: StationaryPointTarget, *, atoms: Atoms | None = None
) -> str:
    if atoms is not None:
        from famex.constraints import has_nonlinear_holonomic_constraints

        if has_nonlinear_holonomic_constraints(atoms):
            return "sella"
    return "rfo" if target == "ts" else "trust-krylov"


def relevant_imaginary_count(
    frequency_result: dict[str, Any], target: StationaryPointTarget
) -> int:
    if target == "minima":
        return int(
            (frequency_result.get("minima_analysis") or {}).get(
                "n_significant_imaginary_frequencies", 0
            )
        )
    return int((frequency_result.get("ts_analysis") or {}).get("n_imaginary_frequencies", 0))


def stationary_point_is_clean(
    frequency_result: dict[str, Any], target: StationaryPointTarget
) -> bool:
    return bool(frequency_result.get("is_minimum" if target == "minima" else "is_ts", False))


def target_imaginary_count(target: StationaryPointTarget) -> int:
    return 1 if target == "ts" else 0


def _resolve_cleanup_settings(
    explorer: Any, target: StationaryPointTarget, *, atoms: Atoms | None = None
) -> tuple[str, int, int]:
    ts_kwargs = getattr(explorer, "ts_kwargs", {}) or {}
    opt_kwargs = getattr(explorer, "optimizer_kwargs", {}) or {}
    sources = (opt_kwargs, ts_kwargs) if target == "minima" else (ts_kwargs, opt_kwargs)

    def _get(key: str, default: Any = None) -> Any:
        for src in sources:
            if key in src:
                return src[key]
        return default

    cleanup_opt = resolve_local_optimizer_name(
        _get("cleanup_frequency_optimizer"),
        target=target,
        default=default_cleanup_optimizer_name(target, atoms=atoms),
    )
    return (
        cleanup_opt,
        require_positive_int(
            "cleanup_frequency_max_attempts",
            _get("cleanup_frequency_max_attempts", DEFAULT_CLEANUP_MAX_ATTEMPTS),
        ),
        require_positive_int(
            "cleanup_frequency_steps",
            _get("cleanup_frequency_steps", DEFAULT_STRATEGY_STEPS),
        ),
    )


def _apply_normalized_displacement(
    atoms: Atoms, raw_direction: np.ndarray, amplitude: float
) -> bool:
    """Zero frozen DOFs, normalize ``raw_direction`` to ``amplitude``, and displace ``atoms``."""
    disp = np.asarray(raw_direction, dtype=float).copy()
    if disp.shape != atoms.positions.shape:
        raise ValueError(
            f"Displacement shape {disp.shape} does not match atomic positions {atoms.positions.shape}"
        )
    frozen = linear_frozen_mask(atoms)
    if np.any(frozen):
        disp[frozen] = 0.0
    norm = float(np.linalg.norm(disp))
    if norm < ZERO_NORM_TOL:
        return False
    before = atoms.positions.copy()
    atoms.set_positions(atoms.positions + float(amplitude) * (disp / norm))
    return not bool(np.allclose(atoms.positions, before, atol=ZERO_NORM_TOL, rtol=0.0))


def _select_modes_to_follow(frequencies: np.ndarray, target: StationaryPointTarget) -> list[int]:
    imaginary_idx = [int(i) for i in np.where(frequencies < -IMAGINARY_MODE_THRESHOLD_CM)[0]]
    if target == "minima":
        return imaginary_idx
    if len(imaginary_idx) >= 2:
        reaction_global = imaginary_idx[int(frequencies[imaginary_idx].argmin())]
        return [idx for idx in imaginary_idx if idx != reaction_global]
    if len(imaginary_idx) == 0:
        real_idx = np.where(frequencies > IMAGINARY_MODE_THRESHOLD_CM)[0]
        return [int(real_idx[int(frequencies[real_idx].argmin())])] if real_idx.size else []
    return []


def _perturb_along_modes(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
    amplitude: float,
    rng: np.random.Generator,
) -> bool:
    frequencies = np.asarray(frequency_result.get("frequencies", []), dtype=float)
    normal_modes = np.asarray(frequency_result.get("normal_modes", []), dtype=float)
    if (
        frequencies.ndim != 1
        or frequencies.size == 0
        or normal_modes.ndim != 2
        or normal_modes.shape[1] != frequencies.shape[0]
    ):
        return False

    atom_indices = mode_atom_indices(len(atoms), normal_modes, frequency_result)
    if atom_indices is None:
        fixed_set = {int(i) for i in fixed_atom_indices(atoms)}
        free_candidates = [i for i in range(len(atoms)) if i not in fixed_set]
        if normal_modes.shape[0] != 3 * len(free_candidates):
            return False
        atom_indices = free_candidates

    modes_to_follow = _select_modes_to_follow(frequencies, target)
    if not modes_to_follow:
        return False

    displacement = np.zeros((len(atoms), 3))
    for col in modes_to_follow:
        mode_vec = normal_modes[:, col].reshape(len(atom_indices), 3)
        norm = float(np.linalg.norm(mode_vec))
        if norm < ZERO_NORM_TOL:
            continue
        unit_mode = (1.0 if rng.random() < 0.5 else -1.0) * (mode_vec / norm)
        for local_i, atom_i in enumerate(atom_indices):
            displacement[atom_i] += unit_mode[local_i]

    return _apply_normalized_displacement(atoms, displacement, amplitude)


def _perturb_random(atoms: Atoms, amplitude: float, rng: np.random.Generator) -> None:
    _apply_normalized_displacement(
        atoms, rng.normal(scale=1.0, size=atoms.positions.shape), amplitude
    )


def _apply_perturbation(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
    amplitude: float,
    rng: np.random.Generator,
) -> str:
    if _perturb_along_modes(atoms, frequency_result, target, amplitude, rng):
        return "mode"
    _perturb_random(atoms, amplitude, rng)
    return "random"


def run_frequency_cleanup(
    atoms: Atoms,
    explorer: Any,
    *,
    target: StationaryPointTarget,
    fmax: float,
    temperature: float,
    verbose: int,
    prepare_optimizer_kwargs: Callable[[str, Any], dict[str, Any]],
    profiler: Any | None = None,
    record_history: bool = False,
    trajectory_out: list[Atoms] | None = None,
    image_index: int | None = None,
) -> tuple[Atoms, dict[str, Any], int, dict[str, Any]]:
    """Refine a structure until its imaginary-mode count matches ``target``."""
    cleanup_optimizer, max_attempts, cleanup_steps = _resolve_cleanup_settings(
        explorer, target, atoms=atoms
    )
    if target == "minima":
        _validate_minima_optimizer(cleanup_optimizer, context="minima frequency cleanup")
    else:
        backend = getattr(explorer, "backend", "")
        _validate_ts_optimization_setup(
            backend if isinstance(backend, str) else "", cleanup_optimizer
        )
    desired_count = target_imaginary_count(target)

    calc = atoms.calc
    has_calc = calc is not None
    already_force_converged = False
    if has_calc:
        init_forces = np.asarray(atoms.get_forces(), dtype=float).copy()
        frozen = linear_frozen_mask(atoms)
        if np.any(frozen):
            init_forces[frozen] = 0.0
        already_force_converged = max_atomic_force(init_forces) < fmax

    direct_freq_only = (
        calc is not None
        and has_calculator_property(calc, "frequencies")
        and not has_calculator_property(calc, "hessian")
    )
    want_initial_hessian = (
        supports_initial_hessian(cleanup_optimizer)
        and not direct_freq_only
        and not already_force_converged
    )

    freq_kwargs: dict[str, Any] = {
        "atoms": atoms,
        "temperature": temperature,
        "save_hessian": want_initial_hessian,
    }

    frequency_result = cast(dict[str, Any], explorer.calculate_frequencies(**freq_kwargs))
    total_cleanup_steps = 0
    attempts: list[dict[str, Any]] = []
    rng = np.random.default_rng(0)

    if stationary_point_is_clean(frequency_result, target) and (
        already_force_converged or not has_calc
    ):
        logger.info(
            "Frequency cleanup skipped: structure already has %d relevant imaginary mode(s)",
            relevant_imaginary_count(frequency_result, target),
        )
        return atoms, frequency_result, 0, {"attempts": attempts, "skipped": True}

    logger.info(
        "Starting frequency cleanup with %s (found %d relevant imaginary mode(s), target %d)",
        cleanup_optimizer,
        relevant_imaginary_count(frequency_result, target),
        desired_count,
    )

    best_positions = atoms.positions.copy()
    best_freq_result = frequency_result
    best_distance = abs(relevant_imaginary_count(frequency_result, target) - desired_count)
    best_converged: bool | None = True if already_force_converged else None
    current_converged: bool | None = best_converged

    for attempt_idx in range(1, max_attempts + 1):
        if attempt_idx > 1 and best_freq_result is not frequency_result:
            atoms.set_positions(best_positions)
            frequency_result = best_freq_result

        n_imag_before = relevant_imaginary_count(frequency_result, target)
        perturbation = None
        if already_force_converged or attempt_idx > 1:
            scale_idx = attempt_idx if already_force_converged else (attempt_idx - 1)
            amplitude = _BASE_PERTURBATION_AMPLITUDE * scale_idx
            perturbation = _apply_perturbation(atoms, frequency_result, target, amplitude, rng)
            sym = molecular_symmetry_from_calculator(atoms.calc)
            if sym is not None and not sym.policy.point_group:
                atoms.calc = unwrap_symmetry_calculator(atoms.calc)
            logger.info(
                "Frequency cleanup: applied %s perturbation (%.3f Å) before attempt %d",
                perturbation,
                amplitude,
                attempt_idx,
            )

        opt_class = _get_local_optimizer_class(cleanup_optimizer)
        opt_kwargs = prepare_optimizer_kwargs(cleanup_optimizer, explorer)
        if attempt_idx > 1 or perturbation is not None:
            opt_kwargs.pop("initial_hessian", None)
        if (
            attempt_idx == 1
            and perturbation is None
            and supports_initial_hessian(cleanup_optimizer)
        ):
            _attach_initial_hessian_kwarg(opt_kwargs, atoms, frequency_result)
        opt_kwargs.setdefault("verbose", verbose)
        if profiler is not None:
            opt_kwargs["profiler"] = profiler

        positions_before_opt = atoms.positions.copy()
        opt = opt_class(atoms, **opt_kwargs)
        if record_history and trajectory_out is not None:
            attach_step_recorder(opt, atoms, trajectory_out, image=image_index)
        with optimizer_context(opt):
            opt.run(fmax=fmax, steps=cleanup_steps)

        steps_taken = StrategyUtils.get_step_count(opt) or 0
        attempt_converged = StrategyUtils.get_convergence_status(opt, atoms)
        current_converged = attempt_converged
        total_cleanup_steps += steps_taken
        if profiler is not None and steps_taken:
            profiler.increment_call("optimizer_steps", steps_taken)

        unchanged_attempt_1 = (
            attempt_idx == 1
            and perturbation is None
            and steps_taken == 0
            and np.allclose(atoms.positions, positions_before_opt, atol=ZERO_NORM_TOL, rtol=0.0)
        )
        if not unchanged_attempt_1:
            freq_kwargs["atoms"] = atoms
            freq_kwargs["save_hessian"] = False
            frequency_result = cast(dict[str, Any], explorer.calculate_frequencies(**freq_kwargs))

        n_imag_after = relevant_imaginary_count(frequency_result, target)
        is_clean = stationary_point_is_clean(frequency_result, target) and bool(attempt_converged)
        attempts.append(
            {
                "attempt": attempt_idx,
                "optimizer": cleanup_optimizer,
                "perturbation": perturbation,
                "steps": steps_taken,
                "converged": attempt_converged,
                "n_imaginary_before": n_imag_before,
                "n_imaginary_after": n_imag_after,
                "is_clean": is_clean,
            }
        )

        attempt_distance = abs(n_imag_after - desired_count)
        can_replace = bool(attempt_converged) or best_converged is not True
        beats_unconverged = bool(attempt_converged) and best_converged is not True
        if is_clean or (
            can_replace
            and (
                beats_unconverged
                or attempt_distance < best_distance
                or (
                    attempt_distance == best_distance
                    and best_converged is None
                    and unchanged_attempt_1
                )
            )
        ):
            best_positions = atoms.positions.copy()
            best_freq_result = frequency_result
            best_distance = attempt_distance
            best_converged = attempt_converged

        logger.info(
            "Frequency cleanup attempt %d/%d: %d -> %d relevant imaginary mode(s)",
            attempt_idx,
            max_attempts,
            n_imag_before,
            n_imag_after,
        )
        if is_clean:
            logger.info("Frequency cleanup succeeded after %d attempt(s)", attempt_idx)
            break

    is_final_clean = stationary_point_is_clean(frequency_result, target) and bool(current_converged)
    if not is_final_clean:
        if best_freq_result is not frequency_result:
            atoms.set_positions(best_positions)
            frequency_result = best_freq_result
            is_final_clean = stationary_point_is_clean(frequency_result, target) and bool(
                best_converged
            )
        final_imag = relevant_imaginary_count(frequency_result, target)
        logger.warning(
            "Frequency cleanup finished without reaching target (%d relevant imaginary mode(s), wanted %d)",
            final_imag,
            desired_count,
        )
    else:
        final_imag = relevant_imaginary_count(frequency_result, target)

    cleanup_summary: dict[str, Any] = {
        "attempts": attempts,
        "skipped": False,
        "optimizer": cleanup_optimizer,
        "max_attempts": max_attempts,
        "target_imaginary_count": desired_count,
        "final_imaginary_count": final_imag,
        "is_clean": is_final_clean,
    }
    if best_converged is not None:
        cleanup_summary["converged"] = best_converged
    return atoms, frequency_result, total_cleanup_steps, cleanup_summary

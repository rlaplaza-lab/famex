"""Post-optimization frequency cleanup using Hessian-based optimizers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    SMALL_NEGATIVE_FREQ_CUTOFF_CM,
)
from famex.analysis.symmetry import (
    molecular_symmetry_from_calculator,
    unwrap_symmetry_calculator,
)
from famex.analysis.utils import embed_sub_hessian, has_calculator_property
from famex.constraints import (
    apply_holonomic_force_constraints,
    free_atom_indices,
    has_nonlinear_holonomic_constraints,
)
from famex.optimizers.constants import (
    DEFAULT_CLEANUP_MAX_ATTEMPTS,
    DEFAULT_STRATEGY_STEPS,
    HESSIAN_OPTIMIZERS,
    canonicalize_optimizer_name,
    max_atomic_force,
)
from famex.strategies.helpers import (
    StationaryPointTarget,
    attach_step_recorder,
    create_local_optimizer,
    get_convergence_status,
    get_step_count,
    optimizer_context,
    resolve_and_validate_minima_optimizer,
    run_frequency_analysis_for_atoms,
    validate_ts_optimization_setup,
)
from famex.utils.hessian_ops import mode_atom_indices
from famex.utils.logging import get_famex_logger
from famex.utils.validation import ZERO_NORM_TOL, require_positive_int

__all__ = [
    "default_cleanup_optimizer_name",
    "relevant_imaginary_count",
    "run_frequency_cleanup",
    "stationary_point_is_clean",
]

logger = get_famex_logger(__name__)
_CLEANUP_RNG_SEED = 0
_BASE_PERTURBATION_AMPLITUDE = 0.1
_MAX_PERTURBATION_AMPLITUDE = 0.5


def _attach_initial_hessian_kwarg(
    opt_kwargs: dict[str, Any],
    atoms: Atoms,
    frequency_result: dict[str, Any],
    *,
    drop: bool = False,
    supports_hessian: bool = True,
) -> None:
    """Populate or strip ``opt_kwargs['initial_hessian']`` for a cleanup attempt."""
    if drop:
        opt_kwargs.pop("initial_hessian", None)
        return
    if not supports_hessian:
        return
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
    if atoms is not None and has_nonlinear_holonomic_constraints(atoms):
        return "sella"
    return "rfo" if target == "ts" else "trust-krylov"


def relevant_imaginary_count(
    frequency_result: dict[str, Any], target: StationaryPointTarget
) -> int:
    if target == "minima":
        minima_analysis = frequency_result.get("minima_analysis")
        return (
            int(minima_analysis.get("n_significant_imaginary_frequencies", 0))
            if isinstance(minima_analysis, dict)
            else 0
        )
    ts_analysis = frequency_result.get("ts_analysis")
    return (
        int(ts_analysis.get("n_imaginary_frequencies", 0)) if isinstance(ts_analysis, dict) else 0
    )


def _cleanup_candidate_rank(
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
    *,
    is_clean: bool,
    converged: bool,
    desired_count: int,
) -> tuple[bool, bool, int, int]:
    n_imag = relevant_imaginary_count(frequency_result, target)
    ts_analysis = frequency_result.get("ts_analysis")
    n_mod = (
        int(ts_analysis.get("n_moderate_negative_frequencies", 0))
        if target == "ts" and isinstance(ts_analysis, dict)
        else 0
    )
    return (is_clean, converged, -abs(n_imag - desired_count), -n_mod)


def stationary_point_is_clean(
    frequency_result: dict[str, Any], target: StationaryPointTarget
) -> bool:
    if target == "minima":
        return bool(frequency_result.get("is_minimum", False))
    ts_analysis = frequency_result.get("ts_analysis")
    n_moderate = (
        int(ts_analysis.get("n_moderate_negative_frequencies", 0))
        if isinstance(ts_analysis, dict)
        else 0
    )
    return bool(frequency_result.get("is_ts", False)) and n_moderate == 0


def _resolve_cleanup_settings(
    explorer: Any, target: StationaryPointTarget, *, atoms: Atoms | None = None
) -> tuple[str, int, int]:
    ts_kwargs = getattr(explorer, "ts_kwargs", {}) or {}
    opt_kwargs = getattr(explorer, "optimizer_kwargs", {}) or {}
    primary = opt_kwargs if target == "minima" else ts_kwargs
    sources = (opt_kwargs, ts_kwargs) if target == "minima" else (ts_kwargs, opt_kwargs)

    def _get(key: str, default: Any = None) -> Any:
        for src in sources:
            if key in src:
                return src[key]
        return default

    default_opt = default_cleanup_optimizer_name(target, atoms=atoms)
    raw_opt = primary.get("cleanup_frequency_optimizer")
    cleanup_opt = (
        resolve_and_validate_minima_optimizer(
            raw_opt,
            context="minima frequency cleanup",
            default=default_opt,
        )
        if target == "minima"
        else canonicalize_optimizer_name(
            None if raw_opt is None else str(raw_opt),
            target=target,
            default=default_opt,
        )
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
    """Project onto holonomic tangent space, normalize to ``amplitude``, and displace ``atoms``."""
    disp = np.asarray(raw_direction, dtype=float).copy()
    if disp.shape != atoms.positions.shape:
        raise ValueError(
            f"Displacement shape {disp.shape} does not match atomic positions {atoms.positions.shape}"
        )
    if atoms.constraints:
        apply_holonomic_force_constraints(atoms, disp)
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
    neg_idx = [int(i) for i in np.where(frequencies <= SMALL_NEGATIVE_FREQ_CUTOFF_CM)[0]]
    if len(neg_idx) >= 2:
        reaction_global = neg_idx[int(frequencies[neg_idx].argmin())]
        return [idx for idx in neg_idx if idx != reaction_global]
    if len(neg_idx) == 1 and not imaginary_idx:
        # Single shallow moderate-negative mode (-50..-10 cm^-1): follow it toward a clean saddle.
        return neg_idx
    if len(neg_idx) == 0:
        real_idx = np.where(frequencies > abs(SMALL_NEGATIVE_FREQ_CUTOFF_CM))[0]
        if not real_idx.size:
            real_idx = np.where(frequencies > 0.0)[0]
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
        free_candidates = free_atom_indices(atoms)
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
        if norm >= ZERO_NORM_TOL:
            displacement[atom_indices] += (1.0 if rng.random() < 0.5 else -1.0) * (mode_vec / norm)

    return _apply_normalized_displacement(atoms, displacement, amplitude)


def _perturb_for_cleanup_attempt(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
    attempt_idx: int,
    already_force_converged: bool,
    rng: np.random.Generator,
) -> str | None:
    amplitude = min(
        _BASE_PERTURBATION_AMPLITUDE
        * (attempt_idx if already_force_converged else attempt_idx - 1),
        _MAX_PERTURBATION_AMPLITUDE,
    )
    if _perturb_along_modes(atoms, frequency_result, target, amplitude, rng):
        perturbation = "mode"
    elif _apply_normalized_displacement(atoms, rng.normal(size=atoms.positions.shape), amplitude):
        perturbation = "random"
    else:
        logger.warning(
            "Frequency cleanup: unable to perturb structure on attempt %d (all DOFs constrained); stopping",
            attempt_idx,
        )
        return None
    sym = molecular_symmetry_from_calculator(atoms.calc)
    if sym is not None and not sym.policy.point_group:
        atoms.calc = unwrap_symmetry_calculator(atoms.calc)
    logger.info(
        "Frequency cleanup: applied %s perturbation (%.3f Å) before attempt %d",
        perturbation,
        amplitude,
        attempt_idx,
    )
    return perturbation


def _initial_cleanup_state(
    atoms: Atoms, fmax: float, supports_hessian: bool
) -> tuple[bool | None, bool]:
    if atoms.calc is None:
        return None, supports_hessian
    init_forces = np.asarray(atoms.get_forces(), dtype=float).copy()
    if atoms.constraints:
        apply_holonomic_force_constraints(atoms, init_forces)
    converged = max_atomic_force(init_forces) < fmax
    direct_freq_only = has_calculator_property(
        atoms.calc, "frequencies"
    ) and not has_calculator_property(atoms.calc, "hessian")
    return converged, supports_hessian and not converged and not direct_freq_only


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
    if target != "minima":
        backend = getattr(explorer, "backend", "")
        validate_ts_optimization_setup(
            backend if isinstance(backend, str) else "", cleanup_optimizer
        )
    desired_count = 1 if target == "ts" else 0
    supports_hessian = cleanup_optimizer in HESSIAN_OPTIMIZERS
    init_converged, want_initial_hessian = _initial_cleanup_state(atoms, fmax, supports_hessian)
    already_force_converged = init_converged is True

    frequency_result = (
        run_frequency_analysis_for_atoms(
            atoms, explorer, temperature=temperature, save_hessian=want_initial_hessian
        )
        or {}
    )
    total_cleanup_steps = 0
    attempts: list[dict[str, Any]] = []
    rng = np.random.default_rng(_CLEANUP_RNG_SEED)
    init_imag = relevant_imaginary_count(frequency_result, target)
    summary: dict[str, Any] = {
        "attempts": attempts,
        "skipped": False,
        "optimizer": cleanup_optimizer,
        "max_attempts": max_attempts,
        "target_imaginary_count": desired_count,
        "final_imaginary_count": init_imag,
        "is_clean": True,
    }
    if init_converged is not None:
        summary["converged"] = init_converged

    if stationary_point_is_clean(frequency_result, target) and init_converged is not False:
        logger.info(
            "Frequency cleanup skipped: structure already has %d relevant imaginary mode(s)",
            init_imag,
        )
        summary["skipped"] = True
        return atoms, frequency_result, 0, summary

    logger.info(
        "Starting frequency cleanup with %s (found %d relevant imaginary mode(s), target %d)",
        cleanup_optimizer,
        init_imag,
        desired_count,
    )

    best_positions = atoms.positions.copy()
    best_calc = atoms.calc
    best_freq_result = frequency_result
    best_converged: bool | None = init_converged
    best_key = _cleanup_candidate_rank(
        frequency_result,
        target,
        is_clean=False,
        converged=already_force_converged,
        desired_count=desired_count,
    )
    found_clean = False

    for attempt_idx in range(1, max_attempts + 1):
        if attempt_idx > 1 and best_freq_result is not frequency_result:
            atoms.set_positions(best_positions)
            atoms.calc = best_calc
            frequency_result = best_freq_result

        n_imag_before = relevant_imaginary_count(frequency_result, target)
        perturbation: str | None = None
        if already_force_converged or attempt_idx > 1:
            perturbation = _perturb_for_cleanup_attempt(
                atoms, frequency_result, target, attempt_idx, already_force_converged, rng
            )
            if perturbation is None:
                break

        opt_kwargs = prepare_optimizer_kwargs(cleanup_optimizer, explorer)
        _attach_initial_hessian_kwarg(
            opt_kwargs,
            atoms,
            frequency_result,
            drop=(attempt_idx > 1 or perturbation is not None),
            supports_hessian=supports_hessian,
        )
        opt_verbose = opt_kwargs.pop("verbose", verbose)
        kw_profiler = opt_kwargs.pop("profiler", None)
        opt_profiler = profiler if profiler is not None else kw_profiler

        positions_before_opt = atoms.positions.copy()
        opt = create_local_optimizer(
            cleanup_optimizer,
            atoms,
            target=target,
            verbose=opt_verbose,
            profiler=opt_profiler,
            **opt_kwargs,
        )
        if record_history and trajectory_out is not None:
            attach_step_recorder(opt, atoms, trajectory_out, image=image_index)
        with optimizer_context(opt):
            opt.run(fmax=fmax, steps=cleanup_steps)

        steps_taken = get_step_count(opt) or 0
        current_converged = get_convergence_status(opt)
        total_cleanup_steps += steps_taken

        if (
            attempt_idx > 1
            or perturbation is not None
            or steps_taken > 0
            or not np.allclose(atoms.positions, positions_before_opt, atol=ZERO_NORM_TOL, rtol=0.0)
        ):
            frequency_result = (
                run_frequency_analysis_for_atoms(
                    atoms, explorer, temperature=temperature, save_hessian=False
                )
                or {}
            )

        n_imag_after = relevant_imaginary_count(frequency_result, target)
        is_clean = stationary_point_is_clean(frequency_result, target) and bool(current_converged)
        attempts.append(
            {
                "attempt": attempt_idx,
                "optimizer": cleanup_optimizer,
                "perturbation": perturbation,
                "steps": steps_taken,
                "converged": current_converged,
                "n_imaginary_before": n_imag_before,
                "n_imaginary_after": n_imag_after,
                "is_clean": is_clean,
            }
        )

        if (
            cand_key := _cleanup_candidate_rank(
                frequency_result,
                target,
                is_clean=is_clean,
                converged=bool(current_converged),
                desired_count=desired_count,
            )
        ) > best_key:
            best_key, best_positions, best_calc = cand_key, atoms.positions.copy(), atoms.calc
            best_freq_result, best_converged = frequency_result, current_converged

        logger.info(
            "Frequency cleanup attempt %d/%d: %d -> %d relevant imaginary mode(s)",
            attempt_idx,
            max_attempts,
            n_imag_before,
            n_imag_after,
        )
        if is_clean:
            found_clean = True
            logger.info("Frequency cleanup succeeded after %d attempt(s)", attempt_idx)
            break

    if profiler is not None and total_cleanup_steps:
        profiler.increment_call("optimizer_steps", total_cleanup_steps)
    if not found_clean and best_freq_result is not frequency_result:
        atoms.set_positions(best_positions)
        atoms.calc = best_calc
        frequency_result = best_freq_result
    final_imag = relevant_imaginary_count(frequency_result, target)
    if not found_clean:
        logger.warning(
            "Frequency cleanup finished without reaching target (%d relevant imaginary mode(s), wanted %d)",
            final_imag,
            desired_count,
        )
    summary["final_imaginary_count"] = final_imag
    summary["is_clean"] = found_clean
    if best_converged is not None:
        summary["converged"] = best_converged
    return atoms, frequency_result, total_cleanup_steps, summary

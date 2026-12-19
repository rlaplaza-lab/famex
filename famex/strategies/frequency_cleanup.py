"""Post-optimization frequency cleanup using Hessian-based optimizers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM
from famex.analysis.utils import has_calculator_property
from famex.optimizers.constants import (
    DEFAULT_STRATEGY_STEPS,
    TRUST_RADIUS_BY_MODE,
    max_atomic_force,
)
from famex.optimizers.sella_utils import is_sella_optimizer
from famex.strategies.helpers import (
    INITIAL_HESSIAN_OPTIMIZER_ALIASES,
    TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES,
    TRUST_OPTIMIZER_ALIASES,
    StationaryPointTarget,
    _get_local_optimizer_class,
    _validate_minima_optimizer,
    optimizer_context,
    strip_cleanup_frequency_kwargs,
    supports_initial_hessian,
)
from famex.strategies.kwargs_policy import inject_initial_hessian
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger
from famex.utils.normal_mode_atoms import fixed_atom_indices, mode_atom_indices

logger = get_famex_logger(__name__)

# Base geometric perturbation amplitude (Å) applied before a retry. The amplitude
# grows with each subsequent attempt to escape stubborn stationary points.
_BASE_PERTURBATION_AMPLITUDE = 0.1


def default_cleanup_optimizer_name(target: StationaryPointTarget) -> str:
    if target == "ts":
        return "rfo"
    return "trust-krylov"


def relevant_imaginary_count(
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
) -> int:
    if target == "minima":
        analysis = frequency_result.get("minima_analysis") or {}
        return int(analysis.get("n_significant_imaginary_frequencies", 0))
    analysis = frequency_result.get("ts_analysis") or {}
    return int(analysis.get("n_imaginary_frequencies", 0))


def stationary_point_is_clean(
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
) -> bool:
    if target == "minima":
        return bool(frequency_result.get("is_minimum", False))
    return bool(frequency_result.get("is_ts", False))


def target_imaginary_count(target: StationaryPointTarget) -> int:
    return 1 if target == "ts" else 0


def prepare_minima_hessian_optimizer_kwargs(optimizer_name: str, explorer: Any) -> dict[str, Any]:
    opt_kwargs = dict(getattr(explorer, "optimizer_kwargs", {}) or {})
    strip_cleanup_frequency_kwargs(opt_kwargs)
    normalized_name = optimizer_name.lower()

    if is_sella_optimizer(normalized_name):
        opt_kwargs.setdefault("internal", True)
        opt_kwargs.setdefault("order", 0)
    elif normalized_name in TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES:
        opt_kwargs.setdefault("hessian_method", "auto")
        opt_kwargs.setdefault("hessian_update_freq", 1)
        opt_kwargs.setdefault("use_bfgs_update", False)
        if normalized_name in TRUST_OPTIMIZER_ALIASES:
            mode = "trust-krylov-minima" if "krylov" in normalized_name else "trust-ncg-exact"
            trust, max_trust = TRUST_RADIUS_BY_MODE[mode]
            opt_kwargs.setdefault("trust_radius", trust)
            opt_kwargs.setdefault("max_trust_radius", max_trust)

    if getattr(explorer, "force_finite_diff_hessian", False):
        if normalized_name in TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES:
            opt_kwargs["hessian_method"] = "finite_differences"

    inject_initial_hessian(
        opt_kwargs,
        explorer,
        optimizer_name=normalized_name,
        allowed_optimizers=INITIAL_HESSIAN_OPTIMIZER_ALIASES,
    )
    return opt_kwargs


def _resolve_cleanup_settings(
    explorer: Any,
    target: StationaryPointTarget,
) -> tuple[str, int, int]:
    ts_kwargs = getattr(explorer, "ts_kwargs", {}) or {}
    optimizer_kwargs = getattr(explorer, "optimizer_kwargs", {}) or {}
    sources = (optimizer_kwargs, ts_kwargs) if target == "minima" else (ts_kwargs,)

    def _cleanup_value(key: str, default: Any = None) -> Any:
        for src in sources:
            if key in src:
                return src[key]
        return default

    cleanup_optimizer = _cleanup_value("cleanup_frequency_optimizer")
    if cleanup_optimizer is None:
        cleanup_optimizer = default_cleanup_optimizer_name(target)

    max_attempts = int(_cleanup_value("cleanup_frequency_max_attempts", 3))
    cleanup_steps = int(_cleanup_value("cleanup_frequency_steps", DEFAULT_STRATEGY_STEPS))
    return str(cleanup_optimizer), max(1, max_attempts), max(1, cleanup_steps)


def _zero_fixed_displacements(displacement: np.ndarray, fixed_indices: np.ndarray) -> None:
    if fixed_indices.size:
        displacement[fixed_indices] = 0.0


def _apply_constrained_displacement(atoms: Atoms, displacement: np.ndarray) -> None:
    """Apply a Cartesian displacement while honoring all ASE position constraints."""
    displacement = np.asarray(displacement, dtype=float).copy()
    if displacement.shape != atoms.positions.shape:
        msg = (
            f"Displacement shape {displacement.shape} does not match "
            f"atomic positions {atoms.positions.shape}"
        )
        raise ValueError(msg)

    _zero_fixed_displacements(displacement, fixed_atom_indices(atoms))

    new_positions = atoms.positions + displacement
    atoms.set_positions(new_positions)


def _select_modes_to_follow(
    frequencies: np.ndarray,
    target: StationaryPointTarget,
) -> list[int]:
    """Return column indices of normal modes to displace along for the given target."""
    imaginary_idx = [int(i) for i in np.where(frequencies < -IMAGINARY_MODE_THRESHOLD_CM)[0]]

    if target == "minima":
        # Every imaginary mode is spurious; displacing along it slides off the saddle.
        return imaginary_idx

    if len(imaginary_idx) >= 2:
        # Keep the most negative mode (reaction coordinate); remove the extras.
        reaction_global = imaginary_idx[int(frequencies[imaginary_idx].argmin())]
        return [idx for idx in imaginary_idx if idx != reaction_global]

    if len(imaginary_idx) == 0:
        # Collapsed to a minimum: follow the softest real mode to regain curvature.
        real_idx = np.where(frequencies > IMAGINARY_MODE_THRESHOLD_CM)[0]
        if real_idx.size == 0:
            return []
        return [int(real_idx[int(frequencies[real_idx].argmin())])]

    # Exactly one imaginary mode means the TS is already clean.
    return []


def _perturb_along_modes(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
    amplitude: float,
    rng: np.random.Generator,
) -> bool:
    """Displace along selected normal modes. Returns True if a displacement was applied."""
    frequencies = np.asarray(frequency_result.get("frequencies", []), dtype=float)
    normal_modes = np.asarray(frequency_result.get("normal_modes", []), dtype=float)

    if frequencies.ndim != 1 or frequencies.size == 0 or normal_modes.ndim != 2:
        return False
    if normal_modes.shape[1] != frequencies.shape[0]:
        return False

    atom_indices = mode_atom_indices(len(atoms), normal_modes, frequency_result)
    if atom_indices is None:
        fixed_set = {int(i) for i in fixed_atom_indices(atoms)}
        free_candidates = [i for i in range(len(atoms)) if i not in fixed_set]
        if normal_modes.shape[0] == 3 * len(free_candidates):
            atom_indices = free_candidates
        else:
            return False

    modes_to_follow = _select_modes_to_follow(frequencies, target)
    if not modes_to_follow:
        return False

    n_mode_atoms = len(atom_indices)
    displacement = np.zeros((len(atoms), 3))
    for col in modes_to_follow:
        mode_vec = normal_modes[:, col].reshape(n_mode_atoms, 3)
        norm = float(np.linalg.norm(mode_vec))
        if norm < 1e-12:
            continue
        sign = 1.0 if rng.random() < 0.5 else -1.0
        unit_mode = sign * (mode_vec / norm)
        for local_index, atom_index in enumerate(atom_indices):
            displacement[atom_index] += unit_mode[local_index]

    _zero_fixed_displacements(displacement, fixed_atom_indices(atoms))
    total_norm = float(np.linalg.norm(displacement))
    if total_norm < 1e-12:
        return False
    displacement = float(amplitude) * (displacement / total_norm)

    before_positions = atoms.positions.copy()
    _apply_constrained_displacement(atoms, displacement)
    return not bool(np.allclose(atoms.positions, before_positions, atol=1e-12, rtol=0.0))


def _perturb_random(atoms: Atoms, amplitude: float, rng: np.random.Generator) -> None:
    """Apply a bounded random Cartesian kick (total 3N norm = ``amplitude``)."""
    raw = rng.normal(scale=1.0, size=atoms.positions.shape)
    _zero_fixed_displacements(raw, fixed_atom_indices(atoms))
    norm = float(np.linalg.norm(raw))
    displacement = (float(amplitude) * raw / norm) if norm > 1e-12 else np.zeros_like(raw)
    _apply_constrained_displacement(atoms, displacement)


def _apply_perturbation(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    target: StationaryPointTarget,
    amplitude: float,
    rng: np.random.Generator,
) -> str:
    """Perturb the geometry, preferring mode-following with a random fallback."""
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
    prepare_frequency_kwargs: Callable[[Atoms], dict[str, Any]] | None,
    profiler: Any | None = None,
) -> tuple[Atoms, dict[str, Any], int, dict[str, Any]]:
    """Refine a structure in place until imaginary-mode count matches the target.

    The first attempt optimizes from the post-optimization geometry. Because a
    Hessian-aware optimizer sitting on a stationary point will not move, each
    subsequent attempt first perturbs the geometry: it displaces along the
    spurious imaginary mode(s) when they can be identified, otherwise it applies
    a random Cartesian kick. The perturbation amplitude grows with each attempt.
    """
    cleanup_optimizer, max_attempts, cleanup_steps = _resolve_cleanup_settings(explorer, target)
    if target == "minima":
        _validate_minima_optimizer(cleanup_optimizer, context="minima frequency cleanup")
    desired_count = target_imaginary_count(target)

    calc = getattr(atoms, "calc", None)
    direct_freq_only = (
        calc is not None
        and has_calculator_property(calc, "frequencies")
        and not has_calculator_property(calc, "hessian")
    )
    want_initial_hessian = supports_initial_hessian(cleanup_optimizer) and not direct_freq_only

    freq_kwargs: dict[str, Any] = {
        "atoms": atoms,
        "temperature": temperature,
        "save_hessian": want_initial_hessian,
    }
    if prepare_frequency_kwargs is not None:
        freq_kwargs.update(prepare_frequency_kwargs(atoms))

    frequency_result = cast(dict[str, Any], explorer.calculate_frequencies(**freq_kwargs))
    total_cleanup_steps = 0
    attempts: list[dict[str, Any]] = []
    rng = np.random.default_rng(0)

    if stationary_point_is_clean(frequency_result, target):
        logger.info(
            "Frequency cleanup skipped: structure already has %d relevant imaginary mode(s)",
            relevant_imaginary_count(frequency_result, target),
        )
        return atoms, frequency_result, 0, {"attempts": attempts, "skipped": True}

    logger.info(
        "Starting frequency cleanup from current geometry with %s "
        "(found %d relevant imaginary mode(s), target %d)",
        cleanup_optimizer,
        relevant_imaginary_count(frequency_result, target),
        desired_count,
    )

    already_force_converged = False
    if getattr(atoms, "calc", None) is not None:
        init_forces = np.asarray(atoms.get_forces(), dtype=float).copy()
        fixed_idx = fixed_atom_indices(atoms)
        if fixed_idx.size:
            init_forces[fixed_idx] = 0.0
        already_force_converged = max_atomic_force(init_forces) <= fmax

    best_positions = atoms.positions.copy()
    best_freq_result = frequency_result
    best_distance = abs(relevant_imaginary_count(frequency_result, target) - desired_count)
    best_converged: bool | None = True if already_force_converged else None

    for attempt_idx in range(1, max_attempts + 1):
        # When a previous attempt worsened the stationary-point classification,
        # restart the next perturbation from the best geometry seen so far.
        if attempt_idx > 1 and best_freq_result is not frequency_result:
            atoms.set_positions(best_positions)
            frequency_result = best_freq_result

        n_imaginary_before = relevant_imaginary_count(frequency_result, target)

        # An optimizer exits immediately in 0 steps when forces are already <= fmax,
        # so perturb on attempt 1 whenever the input geometry is already force-converged.
        perturbation = None
        should_perturb = already_force_converged or attempt_idx > 1
        if should_perturb:
            scale_idx = attempt_idx if already_force_converged else (attempt_idx - 1)
            amplitude = _BASE_PERTURBATION_AMPLITUDE * scale_idx
            perturbation = _apply_perturbation(atoms, frequency_result, target, amplitude, rng)
            logger.info(
                "Frequency cleanup: applied %s perturbation (amplitude %.3f Å) before attempt %d",
                perturbation,
                amplitude,
                attempt_idx,
            )

        opt_class = _get_local_optimizer_class(cleanup_optimizer)
        opt_kwargs = prepare_optimizer_kwargs(cleanup_optimizer, explorer)
        if (
            attempt_idx == 1
            and perturbation is None
            and supports_initial_hessian(cleanup_optimizer)
        ):
            init_h = frequency_result.get("hessian")
            if init_h is not None and "initial_hessian" not in opt_kwargs:
                init_h_arr = np.asarray(init_h, dtype=float)
                expected_h_shape = (3 * len(atoms), 3 * len(atoms))
                if init_h_arr.shape == expected_h_shape:
                    opt_kwargs["initial_hessian"] = init_h_arr
        else:
            opt_kwargs.pop("initial_hessian", None)
        opt_kwargs.setdefault("verbose", verbose)
        if profiler is not None:
            opt_kwargs["profiler"] = profiler

        positions_before_opt = atoms.positions.copy()
        opt = opt_class(atoms, **opt_kwargs)
        with optimizer_context(opt):
            opt.run(fmax=fmax, steps=cleanup_steps)

        steps_taken = StrategyUtils.get_step_count(opt) or 0
        attempt_converged = StrategyUtils.get_convergence_status(opt, atoms)
        total_cleanup_steps += steps_taken

        unchanged_attempt_1 = (
            attempt_idx == 1
            and perturbation is None
            and steps_taken == 0
            and np.allclose(atoms.positions, positions_before_opt, atol=1e-12, rtol=0.0)
        )
        if unchanged_attempt_1:
            logger.debug(
                "Frequency cleanup attempt 1 took 0 steps with unchanged geometry; "
                "reusing initial frequency analysis"
            )
        else:
            freq_kwargs["atoms"] = atoms
            freq_kwargs["save_hessian"] = False
            frequency_result = cast(dict[str, Any], explorer.calculate_frequencies(**freq_kwargs))

        n_imaginary_after = relevant_imaginary_count(frequency_result, target)
        is_clean = stationary_point_is_clean(frequency_result, target) and bool(attempt_converged)
        attempts.append(
            {
                "attempt": attempt_idx,
                "optimizer": cleanup_optimizer,
                "perturbation": perturbation,
                "steps": steps_taken,
                "converged": attempt_converged,
                "n_imaginary_before": n_imaginary_before,
                "n_imaginary_after": n_imaginary_after,
                "is_clean": is_clean,
            }
        )

        attempt_distance = abs(n_imaginary_after - desired_count)
        # Never allow an unconverged mid-hill structure to overwrite a force-converged stationary point.
        can_replace_converged = bool(attempt_converged) or best_converged is not True
        if is_clean or (
            can_replace_converged
            and (
                attempt_distance < best_distance
                or (
                    attempt_distance == best_distance
                    and (
                        (best_converged is None and (unchanged_attempt_1 or attempt_converged))
                        or (best_converged is False and attempt_converged)
                    )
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
            n_imaginary_before,
            n_imaginary_after,
        )

        if is_clean:
            logger.info("Frequency cleanup succeeded after %d attempt(s)", attempt_idx)
            break

    is_final_clean = stationary_point_is_clean(frequency_result, target) and bool(best_converged)
    if not is_final_clean:
        if best_freq_result is not frequency_result:
            atoms.set_positions(best_positions)
            frequency_result = best_freq_result
            is_final_clean = stationary_point_is_clean(frequency_result, target) and bool(
                best_converged
            )
        final_imaginary_count = relevant_imaginary_count(frequency_result, target)
        logger.warning(
            "Frequency cleanup finished without reaching target "
            "(%d relevant imaginary mode(s), wanted %d)",
            final_imaginary_count,
            desired_count,
        )
    else:
        final_imaginary_count = relevant_imaginary_count(frequency_result, target)

    cleanup_summary: dict[str, Any] = {
        "attempts": attempts,
        "skipped": False,
        "optimizer": cleanup_optimizer,
        "max_attempts": max_attempts,
        "target_imaginary_count": desired_count,
        "final_imaginary_count": final_imaginary_count,
        "is_clean": is_final_clean,
    }
    if best_converged is not None:
        cleanup_summary["converged"] = best_converged
    return atoms, frequency_result, total_cleanup_steps, cleanup_summary

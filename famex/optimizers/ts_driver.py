"""Shared transition-state optimization loop for Hessian-based optimizers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from famex.optimizers._exceptions import ConvergedError
from famex.optimizers.messages import (
    MSG_OPTIMIZATION_CONVERGED,
    log_converged,
    log_final_max_force,
    log_optimization_stopped,
    log_rejected_poor_ts_step,
    log_step_size_zero,
    max_atomic_force,
)
from famex.optimizers.ts_step import TSStepResult, adjust_trust_radius, compute_step_quality

if TYPE_CHECKING:
    from ase import Atoms
    from ase.optimize.optimize import Optimizer

__all__ = ["TSDriverOptions", "run_ts_optimization_loop"]

DEFAULT_MAX_CONSECUTIVE_REJECTIONS = 10


@dataclass(frozen=True)
class TSDriverOptions:
    """Flags for RFO vs SciPy TS logging differences."""

    converged_error_message: str = MSG_OPTIMIZATION_CONVERGED
    log_converged_after_loop: bool = False
    log_stopped_without_converging: bool = False


def _eval_optimizer_forces(optimizer: Optimizer, atoms: Atoms) -> np.ndarray:
    """Return constrained forces from ``optimizer._constrained_forces()`` when available."""
    constrained_fn = getattr(optimizer, "_constrained_forces", None)
    if callable(constrained_fn):
        return np.asarray(constrained_fn(), dtype=float)
    return np.asarray(atoms.get_forces(), dtype=float)


def run_ts_optimization_loop(
    optimizer: Optimizer,
    x: np.ndarray,
    *,
    compute_step: Callable[[np.ndarray], TSStepResult],
    x_to_positions: Callable[[np.ndarray], np.ndarray],
    atoms: Atoms,
    options: TSDriverOptions,
    max_steps: int,
    trust_radius: float,
    min_trust_radius: float,
    max_trust_radius: float,
    previous_energy: float | None,
    update_rfo_alpha: Callable[[float], None] | None = None,
    accept_transition_mode: Callable[[np.ndarray], None] | None = None,
    stop_message_steps: int | None = None,
    max_consecutive_rejections: int = DEFAULT_MAX_CONSECUTIVE_REJECTIONS,
) -> tuple[bool, np.ndarray, float, float | None]:
    """Run the TS trust-region loop; returns (converged, x, trust_radius, previous_energy)."""
    prev_energy = previous_energy
    current_trust = float(trust_radius)
    cast(Any, optimizer).trust_radius = current_trust
    forces: np.ndarray | None = None
    consecutive_rejections = 0

    try:
        while optimizer.nsteps < max_steps:
            step_result = compute_step(x)

            step = step_result.step
            step_norm = float(np.linalg.norm(step))
            if not np.isfinite(step_norm) or step_norm < 1e-12:
                log_step_size_zero()
                break

            x_new = x + step
            atoms.set_positions(x_to_positions(x_new))
            x_actual = np.asarray(atoms.get_positions(), dtype=float).ravel()
            new_energy = float(atoms.get_potential_energy())

            if not np.isfinite(new_energy):
                quality = float("nan")
            else:
                baseline = prev_energy if prev_energy is not None else new_energy
                energy_change = new_energy - baseline
                quality = compute_step_quality(energy_change, step_result.predicted_energy_change)

            actual_step_norm = float(np.linalg.norm(x_actual - x))
            effective_step_norm = actual_step_norm if actual_step_norm > 0.0 else step_norm
            current_trust = adjust_trust_radius(
                current_trust,
                quality,
                effective_step_norm,
                min_trust_radius,
                max_trust_radius,
            )
            cast(Any, optimizer).trust_radius = current_trust

            reject = (not np.isfinite(quality)) or (quality < -1.0)
            if reject:
                atoms.set_positions(x_to_positions(x))
                log_rejected_poor_ts_step(quality)
                consecutive_rejections += 1
                if consecutive_rejections >= max_consecutive_rejections:
                    break
                continue

            consecutive_rejections = 0
            x = x_actual.copy()
            prev_energy = new_energy
            if update_rfo_alpha is not None:
                update_rfo_alpha(step_result.alpha)
            if accept_transition_mode is not None:
                accept_transition_mode(step_result.transition_mode)

            optimizer.nsteps += 1
            forces = _eval_optimizer_forces(optimizer, atoms)
            optimizer.log(forces)
            optimizer.call_observers()

            if optimizer.converged(forces.ravel()):
                raise ConvergedError

    except ConvergedError:
        log_converged(options.converged_error_message)
        return True, x, current_trust, prev_energy

    if forces is None:
        forces = _eval_optimizer_forces(optimizer, atoms)
    converged = bool(optimizer.converged(forces.ravel()))

    if converged:
        if options.log_converged_after_loop:
            log_converged(options.converged_error_message)
        return True, x, current_trust, prev_energy

    if options.log_stopped_without_converging:
        reported_steps = stop_message_steps if stop_message_steps is not None else max_steps
        log_optimization_stopped(reported_steps)
        log_final_max_force(max_atomic_force(forces))

    return converged, x, current_trust, prev_energy

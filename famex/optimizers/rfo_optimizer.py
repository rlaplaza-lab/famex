"""RFO-based transition state optimizer for FAMEX.

Uses Restricted-Step Partitioned Rational Function Optimization (RS-P-RFO)
with trans/rot projection and mode-following via the shared ``ts_step`` module.
"""

from __future__ import annotations

from typing import IO, Any

import numpy as np
from ase import Atoms
from ase.optimize.optimize import Optimizer

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import DEFAULT_FD_HESSIAN_DELTA
from famex.optimizers._exceptions import ConvergedError
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    resolve_trust_radii,
    validate_optimizer_path,
)
from famex.optimizers.hessian_optimizer_base import (
    ProjectedHessianOptimizerMixin,
    normalize_hessian_update_freq,
)
from famex.optimizers.messages import (
    MSG_CONVERGENCE_CRITERION_FMAX,
    MSG_INITIALIZED_RFO,
    MSG_OPTIMIZATION_CONVERGED,
    MSG_STARTING_RFO,
    log_converged,
)
from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop
from famex.optimizers.ts_step import TSStepResult, compute_restricted_prfo_step
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

__all__ = ["ConvergedError", "RFOTransitionState"]


class RFOTransitionState(ProjectedHessianOptimizerMixin, Optimizer):
    """Restricted-Step Partitioned RFO transition state optimizer.

    Default trust radii (0.02 / 0.06 Å) tuned on full BH28 with uma-s-1p2.
    ``hessian_update_freq=1`` recomputes the projected Hessian each step.
    """

    def __init__(
        self,
        atoms: Atoms,
        logfile: IO | str | None = "-",
        trajectory: str | None = None,
        hessian_update_freq: int | None = 1,
        hessian_method: str = "auto",
        hessian_delta: float = DEFAULT_FD_HESSIAN_DELTA,
        initial_hessian: np.ndarray | None = None,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        min_trust_radius: float = 0.001,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        if atoms.calc is None:
            raise ValueError("Atoms object must have a calculator attached")

        validate_optimizer_path(logfile, "logfile")
        validate_optimizer_path(trajectory, "trajectory")

        self.verbose = verbose
        if verbose == 0:
            logfile = None

        profiler = kwargs.pop("profiler", None)
        self.profiler = profiler
        Optimizer.__init__(self, atoms, None, logfile, trajectory, **kwargs)
        wrap_calculator_with_profiler(self.atoms, self.profiler)

        trust_radius, max_trust_radius = resolve_trust_radii("rfo", trust_radius, max_trust_radius)
        self.hessian_update_freq = normalize_hessian_update_freq(hessian_update_freq)
        self.hessian_method = hessian_method
        self.trust_radius = trust_radius
        self.max_trust_radius = max_trust_radius
        self.min_trust_radius = min_trust_radius

        self.freq_analysis = FrequencyAnalysis(
            atoms=atoms,
            calculator=atoms.calc,
            delta=hessian_delta,
            verbose=verbose,
        )

        self.hessian = (
            np.asarray(initial_hessian, dtype=float).copy() if initial_hessian is not None else None
        )
        self.hessian_calls = 0
        self._last_full_hessian_step = 0 if initial_hessian is not None else -1
        self._hessian_is_projected = False
        self._transition_mode: np.ndarray | None = None
        self._rfo_alpha = 1.0
        self._previous_energy: float | None = None
        existing_fmax = getattr(self, "fmax", None)
        self.fmax: float = DEFAULT_FMAX if existing_fmax is None else float(existing_fmax)  # type: ignore[assignment]
        self.max_steps: int = 0

        logger.debug(MSG_INITIALIZED_RFO)
        if self.hessian_update_freq is None:
            logger.debug("Periodic Hessian updates disabled (compute once and reuse)")
        else:
            logger.debug(
                "Hessian update frequency: every %s step(s)",
                self.hessian_update_freq,
            )
        logger.debug("Initial trust radius: %.4f Å", trust_radius)

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = 100) -> bool:
        """Run the RFO optimization."""
        self.fmax = float(fmax)
        self.max_steps = int(steps + self.nsteps)
        x = self._positions_to_x()
        self._previous_energy = float(self.atoms.get_potential_energy())

        if self.nsteps == 0:
            forces = self.atoms.get_forces()
            self.log(forces)
            self.call_observers()
            if self.converged(forces.ravel()):
                log_converged(MSG_OPTIMIZATION_CONVERGED)
                return True

        logger.debug(MSG_STARTING_RFO)
        logger.debug(MSG_CONVERGENCE_CRITERION_FMAX, fmax)

        def compute_step(pos: np.ndarray) -> TSStepResult:
            step_result = compute_restricted_prfo_step(
                gradient=self._get_ts_gradient(pos),
                hessian=self._refresh_projected_hessian(pos, log_reuse=True),
                trust_radius=self.trust_radius,
                previous_mode=self._transition_mode,
                alpha=self._rfo_alpha,
            )
            self._transition_mode = step_result.transition_mode
            return step_result

        converged, x, self.trust_radius, self._previous_energy = run_ts_optimization_loop(
            self,
            x,
            compute_step=compute_step,
            x_to_positions=self._x_to_positions,
            atoms=self.atoms,
            options=TSDriverOptions(
                converged_error_message=MSG_OPTIMIZATION_CONVERGED,
                log_converged_after_loop=True,
                log_stopped_without_converging=True,
            ),
            max_steps=self.max_steps,
            trust_radius=self.trust_radius,
            min_trust_radius=self.min_trust_radius,
            max_trust_radius=self.max_trust_radius,
            previous_energy=self._previous_energy,
            update_rfo_alpha=lambda alpha: setattr(self, "_rfo_alpha", alpha),
            stop_message_steps=steps,
        )
        self.atoms.set_positions(self._x_to_positions(x))
        return converged

"""RFO-based transition state optimizer for FAMEX.

Uses Restricted-Step Partitioned Rational Function Optimization (RS-P-RFO)
with trans/rot projection and mode-following via the shared ``ts_step`` module.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import numpy as np
from ase import Atoms
from ase.optimize.optimize import Optimizer

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.optimizers._exceptions import ConvergedError
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_MIN_TRUST_RADIUS,
    resolve_trust_radii,
    validate_optimizer_path,
)
from famex.optimizers.hessian_optimizer_base import (
    ProjectedHessianOptimizerMixin,
    extract_linear_frozen_dofs,
    normalize_hessian_update_freq,
    validate_initial_hessian_shape,
)
from famex.optimizers.messages import (
    MSG_CONVERGENCE_CRITERION_FMAX,
    MSG_INITIALIZED_RFO,
    MSG_OPTIMIZATION_CONVERGED,
    MSG_STARTING_RFO,
    log_converged,
)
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
        logfile: IO[Any] | str | Path | None = "-",
        trajectory: str | Path | None = None,
        hessian_update_freq: int | None = 1,
        hessian_method: str = "auto",
        hessian_delta: float = DEFAULT_FD_HESSIAN_DELTA,
        initial_hessian: np.ndarray | None = None,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        min_trust_radius: float = DEFAULT_MIN_TRUST_RADIUS,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        if atoms.calc is None:
            raise ValueError("Atoms object must have a calculator attached")

        extract_linear_frozen_dofs(atoms, optimizer_name="RFOTransitionState")
        validated_initial_hessian = validate_initial_hessian_shape(initial_hessian, len(atoms))
        trust_radius, max_trust_radius = resolve_trust_radii(
            "rfo",
            trust_radius,
            max_trust_radius,
            min_trust_radius=min_trust_radius,
        )

        validate_optimizer_path(logfile, "logfile")
        validate_optimizer_path(trajectory, "trajectory")
        logfile_arg: Any = str(logfile) if isinstance(logfile, Path) else logfile
        trajectory_arg: Any = str(trajectory) if isinstance(trajectory, Path) else trajectory

        self.verbose = verbose
        if verbose == 0:
            logfile_arg = None

        restart = kwargs.pop("restart", None)
        profiler = kwargs.pop("profiler", None)
        self.profiler = profiler
        Optimizer.__init__(self, atoms, restart, logfile_arg, trajectory_arg, **kwargs)
        wrap_calculator_with_profiler(self.atoms, self.profiler)

        self.hessian_update_freq = normalize_hessian_update_freq(hessian_update_freq)
        self.hessian_method = hessian_method
        self.trust_radius = trust_radius
        self.max_trust_radius = max_trust_radius
        self.min_trust_radius = float(min_trust_radius)

        self.freq_analysis = FrequencyAnalysis(
            atoms=atoms,
            calculator=atoms.calc,
            delta=hessian_delta,
            indices=list(range(len(atoms))),
            verbose=verbose,
            include_soft_constraints=False,
        )

        self.hessian = validated_initial_hessian
        self._raw_hessian = (
            validated_initial_hessian.copy() if validated_initial_hessian is not None else None
        )
        self.hessian_calls = 0
        self._last_full_hessian_step = 0 if validated_initial_hessian is not None else -1
        self._hessian_is_projected = False
        self._transition_mode: np.ndarray | None = None
        self._rfo_alpha = 1.0
        self._previous_energy: float | None = None
        existing_fmax = getattr(self, "fmax", None)
        resolved_fmax = DEFAULT_FMAX if existing_fmax is None else float(existing_fmax)
        self.fmax = resolved_fmax  # type: ignore[assignment]
        self.max_steps: int = 0
        self._init_ts_step_cache()

        logger.debug(MSG_INITIALIZED_RFO)
        if self.hessian_update_freq is None:
            logger.debug("Periodic Hessian updates disabled (compute once and reuse)")
        else:
            logger.debug(
                "Hessian update frequency: every %s step(s)",
                self.hessian_update_freq,
            )
        logger.debug("Initial trust radius: %.4f Å", trust_radius)

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = 100) -> bool:  # type: ignore[override]
        """Run the RFO optimization."""
        self.fmax = float(fmax)  # type: ignore[assignment]
        self.max_steps = int(steps + self.nsteps)
        x = self._positions_to_x()
        self._previous_energy = float(self.atoms.get_potential_energy())

        if self.nsteps == 0:
            forces = self._constrained_forces()
            self.log(forces)
            self.call_observers()
            if self.converged(forces.ravel()):
                log_converged(MSG_OPTIMIZATION_CONVERGED)
                return True

        logger.debug(MSG_STARTING_RFO)
        logger.debug(MSG_CONVERGENCE_CRITERION_FMAX, fmax)

        def compute_step(pos: np.ndarray) -> TSStepResult:
            return self._compute_cached_dense_ts_step(
                pos,
                log_reuse=True,
                prfo_fn=compute_restricted_prfo_step,
            )

        return self._run_projected_ts_loop(
            x0=x,
            compute_step=compute_step,
            converged_message=MSG_OPTIMIZATION_CONVERGED,
            steps=steps,
            update_alpha=True,
        )

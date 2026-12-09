"""Shared Hessian optimizer infrastructure for SciPy and TS optimizers."""

from __future__ import annotations

from typing import IO, Any, cast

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
from famex.optimizers.messages import (
    MSG_CONVERGENCE_CRITERION_FMAX,
    MSG_INITIALIZED_SCIPY_HESSIAN,
    MSG_MAXIMUM_STEPS,
    MSG_OPTIMIZATION_CONVERGED,
    MSG_STARTING_NAMED_OPTIMIZATION,
    MSG_TS_OPTIMIZATION_CONVERGED,
    log_converged,
    log_optimization_converged,
    log_scipy_trust_region_not_converged,
    max_atomic_force,
)
from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop
from famex.optimizers.ts_step import (
    TSStepResult,
    compute_matrix_free_ts_step,
    compute_restricted_prfo_step,
    make_atoms_hessp,
    prepare_ts_hessian,
)
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import (
    build_translation_rotation_basis,
    project_gradient,
)
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

__all__ = [
    "HessianOptimizerBase",
    "ProjectedHessianOptimizerMixin",
    "normalize_hessian_update_freq",
]


def normalize_hessian_update_freq(freq: int | None) -> int | None:
    """Clamp ``hessian_update_freq``: ``<= 0`` disables periodic updates (``None``)."""
    if freq is not None and freq <= 0:
        logger.warning("hessian_update_freq <= 0 provided; disabling periodic Hessian updates")
        return None
    return freq


class ProjectedHessianOptimizerMixin:
    """Position, projected-gradient, and projected-Hessian helpers."""

    atoms: Atoms
    verbose: int
    hessian_update_freq: int | None
    hessian_method: str
    freq_analysis: FrequencyAnalysis
    hessian: np.ndarray | None
    hessian_calls: int
    _last_full_hessian_step: int
    _hessian_is_projected: bool
    nsteps: int

    def _positions_to_x(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        return cast(np.ndarray, target.get_positions().ravel())

    def _x_to_positions(self, x: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, x.reshape(-1, 3))

    def _get_ts_basis(self) -> np.ndarray:
        """Build TR projection basis, skipping rigid-body projection when constrained."""
        if self.atoms.constraints:
            return np.zeros((3 * len(self.atoms), 0), dtype=float)
        return build_translation_rotation_basis(
            self.atoms.get_positions(),
            self.atoms.get_masses(),
        )

    def _get_ts_gradient(self, x: np.ndarray) -> np.ndarray:
        self.atoms.set_positions(self._x_to_positions(x))
        gradient = -self.atoms.get_forces().ravel()
        basis = self._get_ts_basis()
        return project_gradient(gradient, basis)

    def _refresh_projected_hessian(self, x: np.ndarray, *, log_reuse: bool) -> np.ndarray:
        steps_since_full = self.nsteps - self._last_full_hessian_step
        need_full = self.hessian is None or (
            self.hessian_update_freq is not None and steps_since_full >= self.hessian_update_freq
        )
        if need_full:
            self.atoms.set_positions(self._x_to_positions(x))
            self.hessian_calls += 1
            self._last_full_hessian_step = self.nsteps
            logger.info(
                "Computing full Hessian at step %s (call #%s)",
                self.nsteps,
                self.hessian_calls,
            )
            self.freq_analysis.atoms = self.atoms
            hessian = self.freq_analysis.require_hessian(method=self.hessian_method)
            basis = self._get_ts_basis()
            self.hessian = prepare_ts_hessian(hessian, basis)
            self._hessian_is_projected = True
        else:
            if self.hessian is not None and not self._hessian_is_projected:
                self.atoms.set_positions(self._x_to_positions(x))
                basis = self._get_ts_basis()
                self.hessian = prepare_ts_hessian(self.hessian, basis)
                self._hessian_is_projected = True
            if log_reuse:
                logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)

        if self.hessian is None:
            raise RuntimeError("Hessian is None after update logic")
        return self.hessian

    def get_number_of_steps(self) -> int:
        return self.nsteps

    def dump(self, data: Any) -> None:
        return None

    def load(self) -> None:
        return None


class HessianOptimizerBase(ProjectedHessianOptimizerMixin, Optimizer):
    """Base class for SciPy optimizers that use Hessian information."""

    def __init__(
        self,
        atoms: Atoms,
        method: str = "trust-krylov",
        logfile: IO | str | None = "-",
        trajectory: str | None = None,
        hessian_update_freq: int | None = None,
        hessian_method: str = "auto",
        hessian_delta: float = DEFAULT_FD_HESSIAN_DELTA,
        initial_hessian: np.ndarray | None = None,
        alpha: float = 1.0,
        use_bfgs_update: bool = True,
        adaptive_hessian: bool = False,
        force_threshold_ratio: float = 2.0,
        verbose: int = 1,
        ts_search: bool = False,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        min_trust_radius: float = 0.001,
        **kwargs: Any,
    ) -> None:
        """Initialize SciPy Hessian-based optimizer."""
        if atoms.calc is None:
            raise ValueError("Atoms object must have a calculator attached")

        valid_methods = ["trust-krylov", "trust-ncg", "trust-exact", "Newton-CG"]
        if method not in valid_methods:
            msg = f"Invalid method '{method}'. Valid methods: {valid_methods}"
            raise ValueError(msg)

        if ts_search and method == "Newton-CG":
            msg = (
                "Newton-CG is not supported for transition-state searches. "
                "Use 'trust-krylov', 'trust-ncg', 'trust-exact', 'rfo', or 'sella' instead."
            )
            raise ValueError(msg)

        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError(f"alpha must be a positive finite number, got {alpha!r}")

        validate_optimizer_path(logfile, "logfile")
        validate_optimizer_path(trajectory, "trajectory")

        if adaptive_hessian:
            try:
                _ = max_atomic_force(atoms.get_forces())
            except CALCULATION_ERRORS as exc:
                raise ValueError(
                    "adaptive_hessian requires a calculator that can evaluate forces at init"
                ) from exc

        trust_radius, max_trust_radius = resolve_trust_radii(
            "default", trust_radius, max_trust_radius
        )
        self.verbose = verbose
        self.ts_search = ts_search
        self.hessian_delta = hessian_delta

        if verbose == 0:
            logfile = None

        restart = None
        profiler = kwargs.pop("profiler", None)
        self.profiler = profiler
        Optimizer.__init__(self, atoms, restart, logfile, trajectory, **kwargs)
        wrap_calculator_with_profiler(self.atoms, self.profiler)

        self.method = method
        self.hessian_update_freq = normalize_hessian_update_freq(hessian_update_freq)
        self.hessian_method = hessian_method
        self.alpha = float(alpha)
        self.use_bfgs_update = use_bfgs_update
        self.adaptive_hessian = adaptive_hessian
        self.force_threshold_ratio = force_threshold_ratio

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
        self.bfgs_updates = 0
        self._last_positions: np.ndarray | None = None
        self._last_gradient: np.ndarray | None = None
        self._previous_fmax: float | None = None
        self.max_steps: int = 0
        self._scipy_result: Any = None
        self.trust_radius = trust_radius
        self.max_trust_radius = max_trust_radius
        self.min_trust_radius = min_trust_radius
        existing_fmax = getattr(self, "fmax", None)
        self.fmax: float = DEFAULT_FMAX if existing_fmax is None else float(existing_fmax)  # type: ignore[assignment]

        if ts_search:
            self._transition_mode: np.ndarray | None = None
            self._rfo_alpha = 1.0
            self._previous_energy: float | None = None
            if hessian_update_freq is None:
                self.hessian_update_freq = 1
            if method == "trust-exact":
                self._ts_step_mode = "dense"
                self._ts_subproblem = "exact"
            else:
                self._ts_step_mode = "matrix_free"
                self._ts_subproblem = "krylov" if method == "trust-krylov" else "ncg"

        logger.debug(MSG_INITIALIZED_SCIPY_HESSIAN, method)
        if adaptive_hessian:
            if self.hessian_update_freq is None:
                logger.debug(
                    "Adaptive Hessian updates enabled (force-triggered; no periodic updates)",
                )
            else:
                logger.debug(
                    "Adaptive Hessian updates enabled (base frequency: every %s step(s))",
                    self.hessian_update_freq,
                )
        elif self.hessian_update_freq is None:
            logger.debug("Periodic Hessian updates disabled (compute once and reuse)")
        else:
            logger.debug(
                "Fixed Hessian update frequency: every %s step(s)",
                self.hessian_update_freq,
            )
        if use_bfgs_update:
            logger.debug("BFGS approximate updates enabled between full Hessians")
        logger.debug("Hessian calculation method: %s", hessian_method)

    def _cartesian_gradient(self, x: np.ndarray) -> np.ndarray:
        """Unscaled Cartesian gradient, ``-forces``."""
        self.atoms.set_positions(self._x_to_positions(x))
        forces = self.atoms.get_forces()
        return cast(np.ndarray, -forces.ravel())

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Gradient of objective function (negative forces)."""
        return self._cartesian_gradient(x) / self.alpha

    def hessian_func(self, x: np.ndarray) -> np.ndarray:
        """Compute Hessian matrix with adaptive updates and BFGS approximation."""
        current_positions = x.copy()
        steps_since_full = self.nsteps - self._last_full_hessian_step

        need_full_update = False
        reason = "unknown"

        if self.hessian is None:
            need_full_update = True
            reason = "initial"
        elif self.adaptive_hessian:
            self.atoms.set_positions(self._x_to_positions(x))
            current_fmax = self._get_current_fmax()

            if (
                self._previous_fmax is not None
                and self.force_threshold_ratio is not None
                and current_fmax > self._previous_fmax * self.force_threshold_ratio
            ):
                need_full_update = True
                reason = f"force increase ({current_fmax:.4f} > {self._previous_fmax:.4f} × {self.force_threshold_ratio})"

            if (
                not need_full_update
                and self.hessian_update_freq is not None
                and steps_since_full >= self.hessian_update_freq
            ):
                need_full_update = True
                reason = f"periodic (every {self.hessian_update_freq} steps)"
        elif self.hessian_update_freq is not None and steps_since_full >= self.hessian_update_freq:
            need_full_update = True
            reason = f"fixed frequency ({self.hessian_update_freq} steps)"

        if need_full_update:
            self.atoms.set_positions(self._x_to_positions(x))
            self.hessian_calls += 1
            self._last_full_hessian_step = self.nsteps

            logger.info(
                "Computing full Hessian at step %s (call #%s, reason: %s)",
                self.nsteps,
                self.hessian_calls,
                reason,
            )

            self.freq_analysis.atoms = self.atoms
            hessian = self.freq_analysis.require_hessian(method=self.hessian_method)

            self.hessian = hessian
            if self.hessian is None:
                raise RuntimeError("Hessian is None after update logic")
            logger.debug("Full Hessian computed (shape: %s)", self.hessian.shape)

            self._last_positions = current_positions.copy()
            self._last_gradient = (
                self._cartesian_gradient(x).copy() if self.use_bfgs_update else None
            )
            self.bfgs_updates = 0

        elif (
            self.use_bfgs_update
            and self._last_positions is not None
            and self._last_gradient is not None
        ):
            current_gradient = self._cartesian_gradient(x)
            s = current_positions - self._last_positions
            y = current_gradient - self._last_gradient

            sy = np.dot(s, y)

            if sy > 1e-10:
                if self.hessian is None:
                    raise RuntimeError("Hessian unavailable during BFGS update")
                Hs = np.dot(self.hessian, s)
                sHs = np.dot(s, Hs)

                if sHs > 1e-10:
                    self.hessian = self.hessian + np.outer(y, y) / sy - np.outer(Hs, Hs) / sHs

                    self.bfgs_updates += 1
                    logger.debug(
                        "BFGS Hessian update at step %s (#%s since last full, %s steps since full Hessian)",
                        self.nsteps,
                        self.bfgs_updates,
                        steps_since_full,
                    )
                else:
                    logger.debug("Skipping BFGS update (sHs = %.2e too small)", sHs)
            else:
                logger.debug("Skipping BFGS update (sy = %.2e too small)", sy)

            self._last_positions = current_positions.copy()
            self._last_gradient = current_gradient.copy()
        else:
            if self.use_bfgs_update:
                self._last_positions = current_positions.copy()
                self._last_gradient = self._cartesian_gradient(x).copy()
            logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)

        if self.hessian is None:
            raise RuntimeError("Hessian is None after update logic")
        return self.hessian / self.alpha

    def _get_current_fmax(self) -> float:
        return max_atomic_force(self.atoms.get_forces())

    def objective(self, x: np.ndarray) -> float:
        self.atoms.set_positions(self._x_to_positions(x))
        return float(self.atoms.get_potential_energy() / self.alpha)

    def callback(self, x: np.ndarray, **kwargs: Any) -> None:
        self.atoms.set_positions(self._x_to_positions(x))

        if self.nsteps < self.max_steps:
            self.nsteps += 1

        forces = self.atoms.get_forces()
        self._previous_fmax = max_atomic_force(forces)
        self.log(forces)
        self.call_observers()

        if self.converged(forces.ravel()):
            raise ConvergedError

    def _compute_ts_step(self, x: np.ndarray) -> TSStepResult:
        gradient = self._get_ts_gradient(x)

        if self._ts_step_mode == "dense":
            step_result = compute_restricted_prfo_step(
                gradient=gradient,
                hessian=self._refresh_projected_hessian(x, log_reuse=False),
                trust_radius=self.trust_radius,
                previous_mode=self._transition_mode,
                alpha=self._rfo_alpha,
            )
        else:
            basis = self._get_ts_basis()
            hessp = make_atoms_hessp(
                self.atoms,
                x,
                self._x_to_positions,
                delta=self.hessian_delta,
                basis=basis,
            )
            step_result = compute_matrix_free_ts_step(
                gradient=gradient,
                hessp=hessp,
                trust_radius=self.trust_radius,
                previous_mode=self._transition_mode,
                subproblem=self._ts_subproblem,
            )

        self._transition_mode = step_result.transition_mode
        return step_result

    def _run_ts_search(self, steps: int | None = None) -> bool:
        x = self._positions_to_x()
        self._previous_energy = float(self.atoms.get_potential_energy())

        logger.debug("Starting %s transition-state search (%s)", self.method, self._ts_step_mode)

        update_alpha = (
            (lambda alpha: setattr(self, "_rfo_alpha", alpha))
            if self._ts_step_mode == "dense"
            else None
        )

        converged, x, self.trust_radius, self._previous_energy = run_ts_optimization_loop(
            self,
            x,
            compute_step=self._compute_ts_step,
            x_to_positions=self._x_to_positions,
            atoms=self.atoms,
            options=TSDriverOptions(
                converged_error_message=MSG_TS_OPTIMIZATION_CONVERGED,
                log_converged_after_loop=True,
                log_stopped_without_converging=True,
            ),
            max_steps=self.max_steps,
            trust_radius=self.trust_radius,
            min_trust_radius=self.min_trust_radius,
            max_trust_radius=self.max_trust_radius,
            previous_energy=self._previous_energy,
            update_rfo_alpha=update_alpha,
            stop_message_steps=steps,
        )
        self.atoms.set_positions(self._x_to_positions(x))
        return converged

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = 100) -> bool:  # type: ignore[override]
        self.fmax = float(fmax)
        self.max_steps = int(steps + self.nsteps)

        x0 = self._positions_to_x()

        if self.nsteps == 0:
            forces = self.atoms.get_forces()
            self._previous_fmax = max_atomic_force(forces)
            self.log(forces)
            self.call_observers()
            if self.converged(forces.ravel()):
                log_converged(
                    MSG_TS_OPTIMIZATION_CONVERGED if self.ts_search else MSG_OPTIMIZATION_CONVERGED
                )
                return True

        if self.ts_search:
            return self._run_ts_search(steps)

        logger.debug(MSG_STARTING_NAMED_OPTIMIZATION, self.method)
        logger.debug(MSG_CONVERGENCE_CRITERION_FMAX, fmax)
        logger.debug(MSG_MAXIMUM_STEPS, steps)

        try:
            options: dict[str, Any] = {"maxiter": steps, "disp": False}
            if self.method in ("trust-krylov", "trust-ncg", "trust-exact"):
                options["gtol"] = 1e-8
                options["initial_trust_radius"] = self.trust_radius
                options["max_trust_radius"] = self.max_trust_radius
                if self.method == "trust-krylov":
                    options["inexact"] = True

            # Tests patch ``famex.optimizers.scipy_optimizers.minimize``.
            from famex.optimizers import scipy_optimizers as _scipy_optimizers

            self._scipy_result = _scipy_optimizers.minimize(  # type: ignore[call-overload,unused-ignore]
                fun=self.objective,
                x0=x0,
                method=self.method,
                jac=self.gradient,
                hess=self.hessian_func,
                callback=self.callback,
                options=options,
            )

            if self._scipy_result is not None:
                self.atoms.set_positions(self._x_to_positions(self._scipy_result.x))
        except ConvergedError:
            log_optimization_converged()
            return True

        forces = self.atoms.get_forces()
        converged = bool(self.converged(forces.ravel()))

        if converged:
            log_optimization_converged()
        else:
            actual_steps = self._scipy_result.nit if self._scipy_result is not None else self.nsteps
            scipy_message = (
                str(getattr(self._scipy_result, "message", "unknown reason"))
                if self._scipy_result is not None
                else "unknown reason"
            )
            log_scipy_trust_region_not_converged(
                method=self.method,
                actual_steps=actual_steps,
                steps=steps,
                scipy_message=scipy_message,
                forces=forces,
            )

        return converged

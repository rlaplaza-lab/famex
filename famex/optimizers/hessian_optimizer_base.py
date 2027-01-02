"""Shared Hessian optimizer infrastructure for SciPy and TS optimizers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from ase.optimize.optimize import Optimizer
from scipy.optimize import minimize

from famex.analysis import utils as _analysis_utils
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.constraints import (
    has_external_lab_tether,
    is_external_lab_tether,
    is_nonlinear_holonomic_constraint,
    linear_frozen_mask,
)
from famex.optimizers.ase_wrappers import LoggingFile, wrap_calculator_with_profiler
from famex.optimizers.constants import (
    BFGS_CURVATURE_TOL,
    DEFAULT_FMAX,
    DEFAULT_FORCE_THRESHOLD_RATIO,
    DEFAULT_HESSIAN_OPT_STEPS,
    DEFAULT_MIN_TRUST_RADIUS,
    HESSIAN_OPTIMIZERS,
    SCIPY_GTOL_CAP,
    SCIPY_NEWTON_XTOL,
    canonicalize_optimizer_name,
    max_atomic_force,
    prepare_optimizer_io_args,
    resolve_trust_mode,
    resolve_trust_radii,
)
from famex.optimizers.ts_step import (
    HessianVectorProduct,
    TSStepResult,
    adjust_trust_radius,
    compute_matrix_free_ts_step,
    compute_restricted_prfo_step,
    compute_step_quality,
    lowest_eigenpair,
    make_atoms_hessp,
    select_transition_mode,
)
from famex.potentials.torchsim_batch import check_calculator_batch_support
from famex.utils.hessian_ops import (
    build_residual_tr_basis,
    build_translation_rotation_basis,
    coerce_square_hessian_shape,
    is_residual_tr_symmetry_preserved,
    project_gradient,
    project_hessian,
    symmetrize_hessian,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    ZERO_NORM_TOL,
    require_int_at_least,
    require_non_periodic,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)

__all__ = ["HessianOptimizerBase"]

_UNSET: Any = object()
_VALID_METHODS = tuple("Newton-CG" if m == "newton-cg" else m for m in sorted(HESSIAN_OPTIMIZERS))
_ROT_FORCE_ZERO_TOL = 1e-8
_ROT_TORQUE_REL_TOL = 1e-4
_ROT_STATIONARY_CURVATURE_TOL = 1e-3
_ROT_NONSTATIONARY_CURVATURE_TOL = 0.25
_SCIPY_GTOL_FMAX_RATIO = 0.1
_INIT_TRUST_FALLBACK_RATIO = 0.5
_DEFAULT_MAX_CONSECUTIVE_REJECTIONS = 10
_DEFAULT_MIN_STEP_QUALITY = -1.0
_TRIAL_BUDGET_MULTIPLIER = 3
_TRIAL_BUDGET_MIN_EXTRA = 20


class ConvergedError(Exception):
    """Exception raised when an optimizer has converged."""


def extract_linear_frozen_dofs(
    atoms: Atoms,
    *,
    optimizer_name: str = "Hessian optimizer",
    ts_search: bool = False,
) -> tuple[np.ndarray, bool]:
    """Return ``(sorted_frozen_cartesian_dofs, preserves_tr_invariance)``."""
    if not atoms.constraints:
        return np.empty(0, dtype=int), True
    preserves_tr = True
    for constraint in atoms.constraints:
        if is_nonlinear_holonomic_constraint(constraint):
            alternatives = (
                "'sella', 'sella-analytical', or harmonic restraints"
                if (ts_search or optimizer_name == "rfo")
                else "'sella', 'sella-analytical', 'lbfgs', 'bfgs', 'fire', or harmonic restraints"
            )
            raise ValueError(
                f"Nonlinear holonomic constraint '{type(constraint).__name__}' is not "
                f"supported by {optimizer_name}. Use {alternatives} instead."
            )
        if isinstance(constraint, (FixAtoms, FixCartesian)) or is_external_lab_tether(constraint):
            preserves_tr = False
    frozen = np.flatnonzero(linear_frozen_mask(atoms).ravel())
    return np.asarray(frozen, dtype=int), (preserves_tr and frozen.size == 0)


@dataclass
class _TSStepCache:
    step: int
    x: np.ndarray
    grad: np.ndarray
    basis: np.ndarray
    hessian: np.ndarray | None = None
    eigendecomp: tuple[np.ndarray, np.ndarray] | None = None
    hessp: HessianVectorProduct | None = None
    mf_eigenpair: tuple[float, np.ndarray, np.ndarray | None] | None = None


@dataclass
class _SciPyHessianState:
    positions: np.ndarray
    hessian: np.ndarray
    gradient: np.ndarray | None
    full_step: int | None
    did_bfgs: bool


class HessianOptimizerBase(Optimizer):
    """Base class for Hessian-based SciPy and RFO optimizers."""

    def __init__(
        self,
        atoms: Atoms,
        method: str = "trust-krylov",
        logfile: IO[Any] | str | Path | None = "-",
        trajectory: str | Path | None = None,
        hessian_update_freq: int | None = _UNSET,
        hessian_method: str = "auto",
        hessian_delta: float = DEFAULT_FD_HESSIAN_DELTA,
        initial_hessian: np.ndarray | None = None,
        use_bfgs_update: bool = True,
        adaptive_hessian: bool = False,
        force_threshold_ratio: float | None = DEFAULT_FORCE_THRESHOLD_RATIO,
        verbose: int = 1,
        ts_search: bool | None = None,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        min_trust_radius: float = DEFAULT_MIN_TRUST_RADIUS,
        **kwargs: Any,
    ) -> None:
        if atoms.calc is None:
            raise ValueError("Atoms object must have a calculator attached")
        canonical = canonicalize_optimizer_name(method) if isinstance(method, str) else ""
        resolved_method = "Newton-CG" if canonical == "newton-cg" else canonical
        if resolved_method not in _VALID_METHODS:
            raise ValueError(f"Invalid method '{method}'. Valid methods: {list(_VALID_METHODS)}")
        method = resolved_method
        resolved_ts = (method == "rfo") if ts_search is None else bool(ts_search)
        if method == "rfo" and not resolved_ts:
            raise ValueError("RFO is a transition-state optimizer and requires ts_search=True")
        if resolved_ts and method == "Newton-CG":
            raise ValueError(
                "Newton-CG is not supported for transition-state searches. "
                "Use 'trust-krylov', 'trust-ncg', 'trust-exact', 'rfo', or 'sella' instead."
            )
        if force_threshold_ratio is not None:
            force_threshold_ratio = require_positive_float(
                "force_threshold_ratio", force_threshold_ratio
            )
        if kwargs.pop("restart", None) is not None:
            raise NotImplementedError("Restart files are not supported by FAMEX Hessian optimizers")

        require_non_periodic(atoms, method)
        extract_linear_frozen_dofs(atoms, optimizer_name=method, ts_search=resolved_ts)

        validated_initial_hessian: np.ndarray | None = None
        if initial_hessian is not None:
            arr = coerce_square_hessian_shape(np.asarray(initial_hessian, dtype=float), len(atoms))
            if not np.all(np.isfinite(arr)):
                raise ValueError("initial_hessian contains non-finite values")
            validated_initial_hessian = symmetrize_hessian(arr.copy())

        effective_freq: int | None = (
            (1 if resolved_ts else None) if hessian_update_freq is _UNSET else hessian_update_freq
        )
        normalized_freq = (
            None
            if effective_freq is None
            else require_positive_int("hessian_update_freq", effective_freq)
        )
        hessian_delta = require_positive_float("hessian_delta", hessian_delta)
        resolved_trust, resolved_max_trust = resolve_trust_radii(
            resolve_trust_mode(method, resolved_ts),
            trust_radius,
            max_trust_radius,
            min_trust_radius=min_trust_radius,
        )

        self.verbose = verbose
        self._logging_file: LoggingFile | None = None
        logfile_arg, trajectory_arg = prepare_optimizer_io_args(
            logfile, trajectory, verbose=verbose
        )
        if verbose >= 1 and logfile_arg == "-":
            self._logging_file = LoggingFile()
            logfile_arg = self._logging_file

        self.profiler = kwargs.pop("profiler", None)
        wrap_calculator_with_profiler(atoms, self.profiler)

        Optimizer.__init__(self, atoms, None, logfile_arg, trajectory_arg, **kwargs)

        self.ts_search = resolved_ts
        self.method = method
        self.hessian_delta = float(hessian_delta)
        self.hessian_update_freq = normalized_freq
        self.hessian_method = hessian_method
        self.trust_radius = resolved_trust
        self._initial_trust_radius = resolved_trust
        self.max_trust_radius = resolved_max_trust
        self.min_trust_radius = float(min_trust_radius)
        self.use_bfgs_update = False if resolved_ts else use_bfgs_update
        self.adaptive_hessian = False if resolved_ts else adaptive_hessian
        self.force_threshold_ratio = force_threshold_ratio

        self.freq_analysis = self._build_freq_analysis()

        self.hessian: np.ndarray | None = validated_initial_hessian
        self._raw_hessian: np.ndarray | None = (
            validated_initial_hessian.copy() if validated_initial_hessian is not None else None
        )
        self.hessian_calls = 0
        self.bfgs_updates = 0
        self._last_full_hessian_step = 0 if validated_initial_hessian is not None else -1
        self._transition_mode: np.ndarray | None = None
        self._rfo_alpha = 1.0
        self._last_positions: np.ndarray | None = None
        self._last_gradient: np.ndarray | None = None
        self._cached_cart_grad_x: np.ndarray | None = None
        self._cached_cart_grad: np.ndarray | None = None
        self._last_callback_x: np.ndarray | None = None
        self._last_run_x: np.ndarray | None = None
        self._last_run_calc: Any = self.atoms.calc
        self._last_run_numbers: np.ndarray = np.asarray(
            self.atoms.get_atomic_numbers(), dtype=int
        ).copy()
        self._previous_fmax: float | None = None
        self._prev_step_fmax: float | None = None
        self._pending_trial_hessian: _SciPyHessianState | None = None
        self._in_scipy_minimize = False
        self._scipy_maxiter_reached = False
        self._scipy_callbacks = 0
        self._scipy_maxiter = 0
        self._scipy_result: Any = None
        cast(Any, self).fmax = DEFAULT_FMAX
        self.max_steps: int = 0
        self._ts_cache: _TSStepCache | None = None
        self._ts_step_mode = "dense" if method in {"trust-exact", "rfo"} else "matrix_free"
        logger.debug("Initialized %s optimizer with Hessian support", method)

    def close(self) -> None:
        try:
            super().close()
        finally:
            if self._logging_file is not None:
                self._logging_file.close()

    def _get_frozen_dofs(self, optimizer_name: str) -> tuple[np.ndarray, bool]:
        return extract_linear_frozen_dofs(
            self.atoms, optimizer_name=optimizer_name, ts_search=self.ts_search
        )

    def _needs_full_hessian(self) -> bool:
        if self.hessian is None:
            return True
        if self.hessian_update_freq is None:
            return False
        return (self.nsteps - self._last_full_hessian_step) >= self.hessian_update_freq

    def _constrained_forces(self) -> np.ndarray:
        forces = np.asarray(self.atoms.get_forces(), dtype=float).copy()
        frozen_dofs, _ = self._get_frozen_dofs(self.method)
        if frozen_dofs.size > 0:
            forces.ravel()[frozen_dofs] = 0.0
        return forces

    def converged(self, forces: np.ndarray | None = None) -> bool:  # type: ignore[override]
        resolved = (
            self._constrained_forces().ravel() if forces is None else np.asarray(forces).ravel()
        )
        return bool(Optimizer.converged(self, resolved))

    def get_number_of_steps(self) -> int:
        return self.nsteps

    def _get_ts_basis(self, *, forces_flat: np.ndarray | None = None) -> np.ndarray:
        n_coords = 3 * len(self.atoms)
        frozen_dofs, preserves_tr = self._get_frozen_dofs(self.method)
        if frozen_dofs.size > 0:
            basis_frozen = np.zeros((n_coords, frozen_dofs.size), dtype=float)
            basis_frozen[frozen_dofs, np.arange(frozen_dofs.size)] = 1.0
            if not has_external_lab_tether(self.atoms.constraints) and n_coords > frozen_dofs.size:
                q_rot = build_residual_tr_basis(
                    self.atoms.get_positions(), self.atoms.get_masses(), frozen_dofs
                )
                if q_rot.size > 0 and self._is_rotational_symmetry_preserved(
                    q_rot, forces_flat=forces_flat
                ):
                    return np.asarray(np.column_stack([basis_frozen, q_rot]), dtype=np.float64)
            return basis_frozen
        if not preserves_tr:
            return np.zeros((n_coords, 0), dtype=float)
        q_tr = build_translation_rotation_basis(self.atoms.get_positions(), self.atoms.get_masses())
        if q_tr.size > 0 and self._is_rotational_symmetry_preserved(
            q_tr, forces_flat=forces_flat, default_on_unverifiable=True
        ):
            return q_tr
        return np.zeros((n_coords, 0), dtype=float)

    def _is_rotational_symmetry_preserved(
        self,
        q_rot: np.ndarray,
        *,
        forces_flat: np.ndarray | None = None,
        default_on_unverifiable: bool = False,
    ) -> bool:
        if forces_flat is None:
            forces_flat = self._constrained_forces().ravel()
        f_norm = float(np.linalg.norm(forces_flat))
        hessian_for_check = self._raw_hessian if isinstance(self._raw_hessian, np.ndarray) else None
        if f_norm <= _ROT_FORCE_ZERO_TOL and hessian_for_check is None:
            return default_on_unverifiable
        return is_residual_tr_symmetry_preserved(
            q_rot,
            forces=forces_flat if f_norm > _ROT_FORCE_ZERO_TOL else None,
            hessian=hessian_for_check,
            torque_rel_tol=_ROT_TORQUE_REL_TOL,
            curvature_tol=(
                _ROT_STATIONARY_CURVATURE_TOL
                if f_norm <= _ROT_FORCE_ZERO_TOL
                else _ROT_NONSTATIONARY_CURVATURE_TOL
            ),
            force_scale=min(float(self.fmax or 1.0), 1.0),
        )

    def _resolve_optimizer_hessian_method(self) -> str:
        if self.hessian_method not in {"auto", "autoselect"}:
            return self.hessian_method
        if _analysis_utils.has_calculator_property(self.atoms.calc, "hessian"):
            return "direct"
        if self.hessian_method == "autoselect":
            return "autoselect"
        if check_calculator_batch_support(unwrap_symmetry_calculator(self.atoms.calc)):
            return "batch"
        return "finite_differences"

    def _compute_full_raw_hessian(self) -> np.ndarray:
        """Compute ``(3N, 3N)`` PES Hessian, restricting FD displacements to active atoms."""
        self.freq_analysis.atoms = _analysis_utils.unconstrained_atoms_copy(self.atoms)
        self.freq_analysis.calculator = self.atoms.calc
        n_atoms = len(self.atoms)
        frozen_dofs, _ = self._get_frozen_dofs(self.method)
        resolved_method = self._resolve_optimizer_hessian_method()
        if frozen_dofs.size > 0 and resolved_method in {
            "finite_differences",
            "batch",
            "autoselect",
        }:
            frozen_set = {int(d) for d in frozen_dofs}
            free_atoms = [
                a for a in range(n_atoms) if any((3 * a + c) not in frozen_set for c in range(3))
            ]
            if not free_atoms:
                return np.zeros((3 * n_atoms, 3 * n_atoms), dtype=np.float64)
            if len(free_atoms) < n_atoms:
                saved_indices, saved_nfree = self.freq_analysis.indices, self.freq_analysis.nfree
                try:
                    self.freq_analysis.indices = free_atoms
                    self.freq_analysis.nfree = 0
                    sub_h = self.freq_analysis.require_hessian(method=resolved_method)
                finally:
                    self.freq_analysis.indices = saved_indices
                    self.freq_analysis.nfree = saved_nfree
                return _analysis_utils.embed_sub_hessian(sub_h, free_atoms, n_atoms)
        return self.freq_analysis.require_hessian(method=resolved_method)

    def _compute_and_store_raw_hessian(
        self, x: np.ndarray, *, reason: str | None = None, store_raw: bool = True
    ) -> np.ndarray:
        self.atoms.set_positions(x.reshape(-1, 3))
        self.hessian_calls += 1
        self._last_full_hessian_step = self.nsteps
        suffix = f", reason: {reason}" if reason is not None else ""
        logger.info(
            "Computing full Hessian at step %s (call #%s%s)",
            self.nsteps,
            self.hessian_calls,
            suffix,
        )
        sym_raw = _analysis_utils.assemble_hessian_with_soft_constraints(
            self.atoms, self._compute_full_raw_hessian()
        )
        if store_raw:
            self._raw_hessian = sym_raw.copy()
        return sym_raw

    def _prepare_dense_ts_model(
        self,
        x: np.ndarray,
        forces_flat: np.ndarray,
        *,
        log_reuse: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
        steps_since_full = self.nsteps - self._last_full_hessian_step
        if self._needs_full_hessian():
            raw_hessian = self._compute_and_store_raw_hessian(x)
            basis = self._get_ts_basis(forces_flat=forces_flat)
            self.hessian = project_hessian(raw_hessian, basis)
        else:
            self.atoms.set_positions(x.reshape(-1, 3))
            basis = self._get_ts_basis(forces_flat=forces_flat)
            if self._raw_hessian is not None:
                self.hessian = project_hessian(self._raw_hessian, basis)
            elif self.hessian is not None and basis.size > 0:
                self.hessian = project_hessian(self.hessian, basis)
            if log_reuse:
                logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)

        sym_h = symmetrize_hessian(cast(np.ndarray, self.hessian))
        self.hessian = sym_h
        grad = project_gradient(-forces_flat, basis)
        eigvals, eigvecs = np.linalg.eigh(sym_h)
        return grad, sym_h, basis, (eigvals, eigvecs)

    def _compute_ts_step(
        self, x: np.ndarray, *, forces_flat: np.ndarray | None = None
    ) -> TSStepResult:
        is_dense = self._ts_step_mode == "dense"
        cached = self._ts_cache
        cache = (
            cached
            if cached is not None and cached.step == self.nsteps and np.array_equal(cached.x, x)
            else None
        )
        if not is_dense:
            self.atoms.set_positions(x.reshape(-1, 3))
        if cache is None or (
            (cache.hessian is None or cache.eigendecomp is None)
            if is_dense
            else cache.mf_eigenpair is None
        ):
            if forces_flat is None:
                self.atoms.set_positions(x.reshape(-1, 3))
                forces_flat = self._constrained_forces().ravel()
            if is_dense:
                grad, hessian, basis, eigendecomp = self._prepare_dense_ts_model(
                    x, forces_flat, log_reuse=(self.method == "rfo")
                )
                cache = _TSStepCache(
                    step=self.nsteps,
                    x=x.copy(),
                    grad=grad,
                    basis=basis,
                    hessian=hessian,
                    eigendecomp=eigendecomp,
                )
            else:
                has_reusable = self._last_full_hessian_step >= 0 and not self._needs_full_hessian()
                use_analytical = self._resolve_optimizer_hessian_method() == "direct"
                hessp: HessianVectorProduct | None = None
                if has_reusable or use_analytical:
                    grad, projected_h, basis, (eigenvalues, eigenvectors) = (
                        self._prepare_dense_ts_model(x, forces_flat, log_reuse=False)
                    )
                    _, mode, eigval = select_transition_mode(
                        eigenvalues, eigenvectors, self._transition_mode
                    )
                    cached_eigenpair: tuple[float, np.ndarray, np.ndarray | None] = (
                        eigval,
                        mode,
                        projected_h,
                    )
                else:
                    self._raw_hessian = None
                    basis = self._get_ts_basis(forces_flat=forces_flat)
                    grad = project_gradient(-forces_flat, basis)
                    hessp = make_atoms_hessp(self.atoms, x, delta=self.hessian_delta)
                    cached_eigenpair = lowest_eigenpair(
                        hessp,
                        len(grad),
                        previous_mode=self._transition_mode,
                        null_basis=basis,
                    )
                    if cached_eigenpair[2] is not None:
                        self.hessian_calls += 1
                        self.hessian = cached_eigenpair[2].copy()
                        self._last_full_hessian_step = self.nsteps
                        if basis.size == 0:
                            self._raw_hessian = cached_eigenpair[2].copy()
                cache = _TSStepCache(
                    step=self.nsteps,
                    x=x.copy(),
                    grad=grad,
                    basis=basis,
                    hessp=hessp,
                    mf_eigenpair=cached_eigenpair,
                )
            self._ts_cache = cache

        if is_dense:
            return compute_restricted_prfo_step(
                gradient=cache.grad,
                hessian=cast(np.ndarray, cache.hessian),
                trust_radius=self.trust_radius,
                previous_mode=self._transition_mode,
                alpha=self._rfo_alpha,
                eigendecomp=cache.eigendecomp,
            )
        return compute_matrix_free_ts_step(
            gradient=cache.grad,
            hessp=cache.hessp,
            trust_radius=self.trust_radius,
            previous_mode=self._transition_mode,
            subproblem="krylov" if self.method == "trust-krylov" else "ncg",
            null_basis=cache.basis,
            cached_eigenpair=cache.mf_eigenpair,
        )

    def _get_or_eval_cartesian_gradient(self, x: np.ndarray) -> np.ndarray:
        if (
            self._cached_cart_grad_x is not None
            and self._cached_cart_grad is not None
            and np.array_equal(self._cached_cart_grad_x, x)
        ):
            return self._cached_cart_grad.copy()
        self.atoms.set_positions(x.reshape(-1, 3))
        grad = cast(np.ndarray, -self._constrained_forces().ravel())
        self._cached_cart_grad_x = x.copy()
        self._cached_cart_grad = grad.copy()
        return grad.copy()

    def _scaled_effective_hessian(self, hessian: np.ndarray) -> np.ndarray:
        frozen_dofs, _ = self._get_frozen_dofs(self.method)
        if frozen_dofs.size > 0:
            effective = hessian.copy()
            effective[frozen_dofs, :] = 0.0
            effective[:, frozen_dofs] = 0.0
            effective[frozen_dofs, frozen_dofs] = 1.0
            return np.asarray(effective, dtype=np.float64)
        return np.asarray(hessian, dtype=np.float64)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._get_or_eval_cartesian_gradient(x), dtype=np.float64)

    def _apply_hessian_state(
        self,
        state: _SciPyHessianState,
        *,
        store_raw: bool,
        preserve_gradient_if_none: bool = False,
    ) -> None:
        self.hessian = state.hessian
        if store_raw or state.did_bfgs:
            self._raw_hessian = state.hessian.copy()
        if state.full_step is not None:
            self._last_full_hessian_step = state.full_step
            self.bfgs_updates = 0
        elif state.did_bfgs:
            self.bfgs_updates += 1
        self._last_positions = state.positions.copy()
        if state.gradient is not None:
            self._last_gradient = state.gradient.copy()
        elif not preserve_gradient_if_none:
            self._last_gradient = None

    def _commit_or_defer_hessian(
        self, state: _SciPyHessianState, *, commit_now: bool
    ) -> np.ndarray:
        if commit_now:
            self._apply_hessian_state(state, store_raw=False)
            self._pending_trial_hessian = None
        else:
            self._pending_trial_hessian = state
        return self._scaled_effective_hessian(state.hessian)

    def hessian_func(self, x: np.ndarray) -> np.ndarray:
        """Compute Hessian matrix with adaptive updates and optional BFGS approximation."""
        if (
            self._scipy_maxiter_reached or (self.max_steps > 0 and self.nsteps >= self.max_steps)
        ) and self.hessian is not None:
            return self._scaled_effective_hessian(self.hessian)

        current_positions = x.copy()
        is_accepted_point = self._last_callback_x is not None and np.array_equal(
            current_positions, self._last_callback_x
        )
        defer_trial = self._in_scipy_minimize and not is_accepted_point
        effective_step = (self.nsteps + 1) if defer_trial else self.nsteps
        steps_since_full = effective_step - self._last_full_hessian_step
        periodic_due = (
            self.hessian_update_freq is not None and steps_since_full >= self.hessian_update_freq
        )
        need_full_update, reason = False, "unknown"

        if self.hessian is None:
            need_full_update, reason = True, "initial"
        elif self.adaptive_hessian:
            current_fmax = max_atomic_force(self._get_or_eval_cartesian_gradient(x))
            ref_fmax = self._prev_step_fmax if is_accepted_point else self._previous_fmax
            if (
                ref_fmax is not None
                and self.force_threshold_ratio is not None
                and current_fmax > ref_fmax * self.force_threshold_ratio
            ):
                need_full_update = True
                reason = f"force increase ({current_fmax:.4f} > {ref_fmax:.4f} × {self.force_threshold_ratio})"
            elif periodic_due:
                need_full_update = True
                reason = f"periodic (every {self.hessian_update_freq} steps)"
        elif periodic_due:
            need_full_update = True
            reason = f"fixed frequency ({self.hessian_update_freq} steps)"

        if need_full_update:
            saved_last_step = self._last_full_hessian_step
            commit_now = not defer_trial or self.hessian is None
            new_h = self._compute_and_store_raw_hessian(x, reason=reason, store_raw=commit_now)
            new_grad = self._get_or_eval_cartesian_gradient(x) if self.use_bfgs_update else None
            if not commit_now:
                self._last_full_hessian_step = saved_last_step
            return self._commit_or_defer_hessian(
                _SciPyHessianState(
                    positions=current_positions,
                    hessian=new_h,
                    gradient=None if new_grad is None else new_grad.copy(),
                    full_step=effective_step,
                    did_bfgs=False,
                ),
                commit_now=commit_now,
            )

        current_h = cast(np.ndarray, self.hessian)
        if (
            self.use_bfgs_update
            and self._last_positions is not None
            and self._last_gradient is not None
        ):
            current_gradient = self._get_or_eval_cartesian_gradient(x)
            s, y = current_positions - self._last_positions, current_gradient - self._last_gradient
            sy = float(np.dot(s, y))
            updated_h, did_bfgs = current_h, False
            if sy > BFGS_CURVATURE_TOL:
                hs = updated_h @ s
                shs = float(np.dot(s, hs))
                if shs > BFGS_CURVATURE_TOL:
                    updated_h = updated_h + np.outer(y, y) / sy - np.outer(hs, hs) / shs
                    did_bfgs = True
                    logger.debug(
                        "BFGS Hessian update at step %s (#%s since last full, %s steps since full Hessian)",
                        effective_step,
                        self.bfgs_updates + 1,
                        steps_since_full,
                    )
            return self._commit_or_defer_hessian(
                _SciPyHessianState(
                    positions=current_positions,
                    hessian=updated_h,
                    gradient=current_gradient.copy(),
                    full_step=None,
                    did_bfgs=did_bfgs,
                ),
                commit_now=not defer_trial,
            )

        if self.use_bfgs_update and not defer_trial:
            self._last_positions = current_positions.copy()
            self._last_gradient = self._get_or_eval_cartesian_gradient(x)
        logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)
        return self._scaled_effective_hessian(current_h)

    def objective(self, x: np.ndarray) -> float:
        self.atoms.set_positions(x.reshape(-1, 3))
        return float(self.atoms.get_potential_energy())

    def callback(self, x: np.ndarray, **kwargs: Any) -> None:
        _ = kwargs
        self._scipy_callbacks += 1
        if self._scipy_maxiter > 0 and self._scipy_callbacks >= self._scipy_maxiter:
            self._scipy_maxiter_reached = True
        if self._last_callback_x is not None and np.array_equal(x, self._last_callback_x):
            self._pending_trial_hessian = None
            self.atoms.set_positions(x.reshape(-1, 3))
            return
        self._last_callback_x = x.copy()
        self.atoms.set_positions(x.reshape(-1, 3))
        if self.nsteps < self.max_steps:
            self.nsteps += 1
        pending = self._pending_trial_hessian
        self._pending_trial_hessian = None
        if pending is not None and np.array_equal(x, pending.positions):
            pending.full_step = self.nsteps if pending.full_step is not None else None
            self._apply_hessian_state(pending, store_raw=True, preserve_gradient_if_none=True)
        forces = self._constrained_forces()
        self._cached_cart_grad_x = x.copy()
        self._cached_cart_grad = -forces.ravel().copy()
        self._prev_step_fmax = self._previous_fmax
        self._previous_fmax = max_atomic_force(forces)
        self.log(forces)
        self.call_observers()
        if self.converged(forces.ravel()):
            raise ConvergedError("Optimization converged")
        if self.nsteps >= self.max_steps:
            self._scipy_maxiter_reached = True

    def _run_ts_search(self, *, initial_forces: np.ndarray | None = None) -> bool:
        x = cast(np.ndarray, self.atoms.get_positions().ravel())
        step_limit = int(self.max_steps)
        current_trust = float(self.trust_radius)
        min_tr, max_tr = float(self.min_trust_radius), float(self.max_trust_radius)
        prev_energy: float | None = float(self.atoms.get_potential_energy())
        logger.debug("Starting %s transition-state search (%s)", self.method, self._ts_step_mode)
        self._ts_cache = None

        forces: np.ndarray | None = initial_forces
        consecutive_rejections = 0
        last_rejected_step: np.ndarray | None = None
        total_trials = 0
        remaining_budget = max(step_limit - self.nsteps, 0)
        trial_cap = max(
            _TRIAL_BUDGET_MULTIPLIER * remaining_budget,
            remaining_budget + _TRIAL_BUDGET_MIN_EXTRA,
        )

        converged = False
        try:
            while self.nsteps < step_limit and total_trials < trial_cap:
                total_trials += 1
                step_result = self._compute_ts_step(
                    x, forces_flat=(forces.ravel() if forces is not None else None)
                )
                step = step_result.step
                step_norm = float(np.linalg.norm(step))
                if not np.isfinite(step_norm) or step_norm < ZERO_NORM_TOL:
                    logger.warning("Step size is zero, stopping optimization")
                    break

                self.atoms.set_positions((x + step).reshape(-1, 3))
                x_actual = np.asarray(self.atoms.get_positions(), dtype=float).ravel()
                new_energy = float(self.atoms.get_potential_energy())
                quality = (
                    float("nan")
                    if (not np.isfinite(new_energy) or prev_energy is None)
                    else compute_step_quality(
                        new_energy - prev_energy, step_result.predicted_energy_change
                    )
                )

                actual_step_norm = float(np.linalg.norm(x_actual - x))
                prev_trust = current_trust
                current_trust = adjust_trust_radius(
                    current_trust,
                    quality,
                    actual_step_norm if actual_step_norm > 0.0 else step_norm,
                    min_tr,
                    max_tr,
                )
                self.trust_radius = current_trust

                if (not np.isfinite(quality)) or (quality < _DEFAULT_MIN_STEP_QUALITY):
                    self.atoms.set_positions(x.reshape(-1, 3))
                    logger.warning("Rejected poor TS step (Q=%.4f)", quality)
                    consecutive_rejections += 1
                    if (
                        current_trust == prev_trust
                        and last_rejected_step is not None
                        and np.array_equal(step, last_rejected_step)
                    ) or consecutive_rejections >= _DEFAULT_MAX_CONSECUTIVE_REJECTIONS:
                        break
                    last_rejected_step = step.copy()
                    continue

                consecutive_rejections = 0
                last_rejected_step = None
                x = x_actual.copy()
                prev_energy = new_energy
                if self._ts_step_mode == "dense":
                    self._rfo_alpha = step_result.alpha
                self._transition_mode = step_result.transition_mode

                self.nsteps += 1
                forces = self._constrained_forces()
                self.log(forces)
                self.call_observers()
                if self.converged(forces.ravel()):
                    raise ConvergedError("Optimization converged")
        except ConvergedError:
            converged = True
        else:
            if forces is None:
                forces = self._constrained_forces()
            converged = bool(self.converged(forces.ravel()))

        self.trust_radius = current_trust
        self.atoms.set_positions(x.reshape(-1, 3))

        if converged:
            logger.info(
                "%s",
                "Transition-state optimization converged!"
                if (self.ts_search and self.method != "rfo")
                else "Optimization converged!",
            )
            return True

        logger.warning("Optimization stopped after %s steps without converging", self.nsteps)
        logger.warning("Final max force: %.6f eV/Å", max_atomic_force(cast(np.ndarray, forces)))
        return False

    def _build_freq_analysis(self) -> FrequencyAnalysis:
        return FrequencyAnalysis(
            atoms=self.atoms,
            calculator=self.atoms.calc,
            delta=self.hessian_delta,
            indices=list(range(len(self.atoms))),
            verbose=self.verbose,
            include_soft_constraints=False,
            validate_conditioning=False,
        )

    def _reset_geometry_state(self) -> None:
        self.hessian = None
        self._raw_hessian = None
        self.hessian_calls = 0
        self.bfgs_updates = 0
        self.trust_radius = self._initial_trust_radius
        self._last_full_hessian_step = -1
        self._last_positions = None
        self._last_gradient = None
        self._previous_fmax = None
        self._prev_step_fmax = None
        self._transition_mode = None
        self._rfo_alpha = 1.0
        self._ts_cache = None

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = DEFAULT_HESSIAN_OPT_STEPS) -> bool:  # type: ignore[override]
        fmax = require_positive_float("fmax", fmax)
        steps = require_int_at_least("steps", steps, 0)
        if self.atoms.calc is None:
            raise ValueError(f"{type(self).__name__} requires a calculator attached to atoms")
        calc_changed = self.atoms.calc is not self._last_run_calc
        if calc_changed and self.profiler is not None:
            wrap_calculator_with_profiler(self.atoms, self.profiler)
        cast(Any, self).fmax = fmax
        self.max_steps = int(steps + self.nsteps)
        self._last_callback_x = None
        self._pending_trial_hessian = None
        self._cached_cart_grad_x = None
        self._cached_cart_grad = None
        self._scipy_maxiter_reached = False
        self._scipy_callbacks = 0
        self._scipy_maxiter = int(steps)
        x0 = cast(np.ndarray, self.atoms.get_positions().ravel())
        numbers = np.asarray(self.atoms.get_atomic_numbers(), dtype=int)
        positions_changed = self._last_run_x is not None and (
            x0.shape != self._last_run_x.shape or not np.allclose(x0, self._last_run_x)
        )
        numbers_changed = numbers.shape != self._last_run_numbers.shape or not np.array_equal(
            numbers, self._last_run_numbers
        )
        if calc_changed or positions_changed or numbers_changed:
            self._reset_geometry_state()
            if calc_changed or numbers_changed:
                self.freq_analysis = self._build_freq_analysis()

        try:
            forces = self._constrained_forces()
            if self.nsteps == 0:
                self._previous_fmax = max_atomic_force(forces)
                self._prev_step_fmax = self._previous_fmax
                self.log(forces)
                self.call_observers()
            if self.converged(forces.ravel()):
                logger.info(
                    "%s",
                    "Transition-state optimization converged!"
                    if (self.ts_search and self.method != "rfo")
                    else "Optimization converged!",
                )
                return True
            if steps <= 0:
                return False

            if self.ts_search:
                return self._run_ts_search(initial_forces=forces)

            self._last_callback_x = x0.copy()
            logger.debug(
                "Starting %s optimization (fmax=%s eV/Å, steps=%s)", self.method, fmax, steps
            )
            try:
                options: dict[str, Any] = {"maxiter": steps, "disp": False}
                if self.method in ("trust-krylov", "trust-ncg", "trust-exact"):
                    options["gtol"] = min(SCIPY_GTOL_CAP, _SCIPY_GTOL_FMAX_RATIO * float(fmax))
                    eff_max_trust = float(self.max_trust_radius)
                    eff_init_trust = float(self.trust_radius)
                    if eff_init_trust >= eff_max_trust:
                        eff_init_trust = _INIT_TRUST_FALLBACK_RATIO * eff_max_trust
                    options["initial_trust_radius"] = eff_init_trust
                    options["max_trust_radius"] = eff_max_trust
                    if self.method == "trust-krylov":
                        options["inexact"] = True
                elif self.method == "Newton-CG":
                    options["xtol"] = SCIPY_NEWTON_XTOL

                self._in_scipy_minimize = True
                try:
                    self._scipy_result = minimize(  # type: ignore[call-overload,unused-ignore]
                        fun=self.objective,
                        x0=x0,
                        method=self.method,
                        jac=self.gradient,
                        hess=self.hessian_func,
                        callback=self.callback,
                        options=options,
                    )
                finally:
                    self._in_scipy_minimize = False
                self.atoms.set_positions(self._scipy_result.x.reshape(-1, 3))
            except ConvergedError:
                logger.info("Optimization converged!")
                return True

            forces = self._constrained_forces()
            if bool(self.converged(forces.ravel())):
                logger.info("Optimization converged!")
                return True

            if logger.isEnabledFor(logging.WARNING):
                scipy_msg = str(getattr(self._scipy_result, "message", "unknown reason"))
                step_label = "Newton-CG" if self.method == "Newton-CG" else "trust-region"
                if (
                    "Maximum number of iterations" in scipy_msg
                    or "max iterations" in scipy_msg.lower()
                ):
                    logger.warning(
                        "Optimization stopped after %s %s steps (reached max outer iterations: %s)",
                        self._scipy_result.nit,
                        step_label,
                        steps,
                    )
                else:
                    logger.warning(
                        "Optimization stopped after %s %s steps without converging",
                        self._scipy_result.nit,
                        step_label,
                    )
                    logger.warning("  SciPy reason: %s", scipy_msg)
                    if "trust-krylov" in self.method:
                        logger.warning(
                            "  Note: Each trust-region step uses inner Krylov iterations to solve the subproblem. "
                            "Failure may indicate inner Krylov solver struggling with the subproblem "
                            "(each step may perform up to ~1000 inner Krylov iterations)."
                        )
                logger.warning("Final max force: %.6f eV/Å", max_atomic_force(forces))
            return False
        finally:
            self._last_run_x = cast(np.ndarray, self.atoms.get_positions().ravel()).copy()
            self._last_run_calc = self.atoms.calc
            self._last_run_numbers = np.asarray(self.atoms.get_atomic_numbers(), dtype=int).copy()
            if self._logging_file is not None:
                self._logging_file.flush()

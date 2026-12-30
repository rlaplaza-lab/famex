"""Shared Hessian optimizer infrastructure for SciPy and TS optimizers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths, FixCartesian, FixInternals
from ase.optimize.optimize import Optimizer
from scipy.optimize import minimize

from famex.analysis import utils as _analysis_utils
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.constraints import (
    SOFT_CONSTRAINT_TYPES,
    has_external_lab_tether,
    is_external_lab_tether,
    linear_frozen_mask,
)
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    BFGS_CURVATURE_TOL,
    DEFAULT_FMAX,
    DEFAULT_FORCE_THRESHOLD_RATIO,
    DEFAULT_HESSIAN_OPT_STEPS,
    DEFAULT_MIN_TRUST_RADIUS,
    HESSIAN_OPTIMIZERS,
    SCIPY_GTOL_CAP,
    SCIPY_NEWTON_XTOL,
    TS_ZERO_STEP_TOL,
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
    is_residual_tr_symmetry_preserved,
    project_gradient,
    project_hessian,
    symmetrize_hessian,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_non_periodic, require_positive_float

logger = get_famex_logger(__name__)

__all__ = [
    "ConvergedError",
    "HessianOptimizerBase",
    "NewtonCG",
    "RFOTransitionState",
    "TrustExact",
    "TrustKrylov",
    "TrustNCG",
    "extract_linear_frozen_dofs",
    "log_scipy_trust_region_not_converged",
    "normalize_hessian_update_freq",
    "run_ts_optimization_loop",
    "validate_initial_hessian_shape",
]

_UNSET: Any = object()
_CONSTRAINT_FREEZE_PROBE_STEP = 1e-3  # Å probe step for nonlinear constraint freeze checks
_VALID_METHODS = tuple("Newton-CG" if m == "newton-cg" else m for m in sorted(HESSIAN_OPTIMIZERS))
_ROT_FORCE_ZERO_TOL = 1e-8
_ROT_TORQUE_REL_TOL = 1e-4
_ROT_STATIONARY_CURVATURE_TOL = 1e-3
_ROT_NONSTATIONARY_CURVATURE_TOL = 0.25
_SCIPY_GTOL_FMAX_RATIO = 0.1
_INIT_TRUST_FALLBACK_RATIO = 0.5
DEFAULT_MAX_CONSECUTIVE_REJECTIONS = 10
DEFAULT_MIN_STEP_QUALITY = -1.0
_TRIAL_BUDGET_MULTIPLIER = 3
_TRIAL_BUDGET_MIN_EXTRA = 20


class ConvergedError(Exception):
    """Exception raised when an optimizer has converged."""


def _eval_optimizer_forces(optimizer: Any, atoms: Atoms) -> np.ndarray:
    constrained_fn = getattr(optimizer, "_constrained_forces", None)
    if callable(constrained_fn):
        return np.asarray(constrained_fn(), dtype=float)
    return np.asarray(atoms.get_forces(), dtype=float)


def run_ts_optimization_loop(
    optimizer: Any,
    x: np.ndarray,
    *,
    compute_step: Callable[[np.ndarray], TSStepResult],
    x_to_positions: Callable[[np.ndarray], np.ndarray] | None = None,
    atoms: Atoms | None = None,
    max_steps: int | None = None,
    trust_radius: float | None = None,
    min_trust_radius: float | None = None,
    max_trust_radius: float | None = None,
    previous_energy: float | None = None,
    converged_message: str = "Optimization converged!",
    update_rfo_alpha: Callable[[float], None] | None = None,
    accept_transition_mode: Callable[[np.ndarray], None] | None = None,
    max_consecutive_rejections: int = DEFAULT_MAX_CONSECUTIVE_REJECTIONS,
) -> tuple[bool, np.ndarray, float, float | None]:
    """Run the TS trust-region loop; returns ``(converged, x, trust_radius, previous_energy)``."""
    target_atoms = optimizer.atoms if atoms is None else atoms
    to_pos = optimizer._x_to_positions if x_to_positions is None else x_to_positions
    step_limit = int(optimizer.max_steps if max_steps is None else max_steps)
    current_trust = float(optimizer.trust_radius if trust_radius is None else trust_radius)
    min_tr = float(optimizer.min_trust_radius if min_trust_radius is None else min_trust_radius)
    max_tr = float(optimizer.max_trust_radius if max_trust_radius is None else max_trust_radius)

    prev_energy = previous_energy
    if prev_energy is None and optimizer.nsteps < step_limit:
        target_atoms.set_positions(to_pos(x))
        prev_energy = float(target_atoms.get_potential_energy())
    optimizer.trust_radius = current_trust
    forces: np.ndarray | None = None
    consecutive_rejections = 0
    last_rejected_step: np.ndarray | None = None
    total_trials = 0
    remaining_budget = max(step_limit - optimizer.nsteps, 0)
    trial_cap = max(
        _TRIAL_BUDGET_MULTIPLIER * remaining_budget,
        remaining_budget + _TRIAL_BUDGET_MIN_EXTRA,
    )

    try:
        while optimizer.nsteps < step_limit and total_trials < trial_cap:
            total_trials += 1
            step_result = compute_step(x)

            step = step_result.step
            step_norm = float(np.linalg.norm(step))
            if not np.isfinite(step_norm) or step_norm < TS_ZERO_STEP_TOL:
                logger.warning("Step size is zero, stopping optimization")
                break

            target_atoms.set_positions(to_pos(x + step))
            x_actual = np.asarray(target_atoms.get_positions(), dtype=float).ravel()
            new_energy = float(target_atoms.get_potential_energy())

            if not np.isfinite(new_energy) or prev_energy is None:
                quality = float("nan")
            else:
                quality = compute_step_quality(
                    new_energy - prev_energy, step_result.predicted_energy_change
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
            optimizer.trust_radius = current_trust

            if (not np.isfinite(quality)) or (quality < DEFAULT_MIN_STEP_QUALITY):
                target_atoms.set_positions(to_pos(x))
                logger.warning("Rejected poor TS step (Q=%.4f)", quality)
                consecutive_rejections += 1
                if (
                    current_trust == prev_trust
                    and last_rejected_step is not None
                    and np.array_equal(step, last_rejected_step)
                ):
                    break
                last_rejected_step = step.copy()
                if consecutive_rejections >= max_consecutive_rejections:
                    break
                continue

            consecutive_rejections = 0
            last_rejected_step = None
            x = x_actual.copy()
            prev_energy = new_energy
            if update_rfo_alpha is not None:
                update_rfo_alpha(step_result.alpha)
            if accept_transition_mode is not None:
                accept_transition_mode(step_result.transition_mode)

            optimizer.nsteps += 1
            forces = _eval_optimizer_forces(optimizer, target_atoms)
            optimizer.log(forces)
            optimizer.call_observers()

            if optimizer.converged(forces.ravel()):
                raise ConvergedError("Optimization converged")

    except ConvergedError:
        logger.info("%s", converged_message)
        return True, x, current_trust, prev_energy

    if forces is None:
        forces = _eval_optimizer_forces(optimizer, target_atoms)
    converged = bool(optimizer.converged(forces.ravel()))

    if converged:
        logger.info("%s", converged_message)
        return True, x, current_trust, prev_energy

    logger.warning("Optimization stopped after %s steps without converging", optimizer.nsteps)
    logger.warning("Final max force: %.6f eV/Å", max_atomic_force(forces))
    return False, x, current_trust, prev_energy


def normalize_hessian_update_freq(freq: int | None) -> int | None:
    """Validate ``hessian_update_freq``: ``None`` disables periodic updates; ``<= 0`` raises."""
    if freq is None:
        return None
    if (
        isinstance(freq, (bool, np.bool_))
        or not isinstance(freq, (int, np.integer))
        or int(freq) <= 0
    ):
        raise ValueError(f"hessian_update_freq must be a positive integer or None, got {freq!r}")
    return int(freq)


def validate_initial_hessian_shape(
    initial_hessian: np.ndarray | None,
    n_atoms: int,
) -> np.ndarray | None:
    """Validate and copy ``initial_hessian`` before opening optimizer files."""
    if initial_hessian is None:
        return None
    arr = np.asarray(initial_hessian, dtype=float)
    expected = (3 * n_atoms, 3 * n_atoms)
    if arr.shape != expected:
        raise ValueError(f"initial_hessian shape {arr.shape} does not match expected {expected}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("initial_hessian contains non-finite values")
    return arr.copy()


def _constraint_cache_fingerprint(constraint: Any) -> tuple[Any, ...]:
    if isinstance(constraint, FixCartesian):
        return (
            id(constraint),
            tuple(np.asarray(constraint.index).ravel().tolist()),
            tuple(np.asarray(constraint.mask, dtype=bool).ravel().tolist()),
        )
    if isinstance(constraint, FixAtoms):
        return (
            id(constraint),
            tuple(np.asarray(constraint.index).ravel().tolist()),
        )
    return (id(constraint),)


def _frozen_dofs_cache_key(
    atoms: Atoms,
) -> tuple[int, tuple[tuple[Any, ...], ...], tuple[Any, ...]]:
    constraints = tuple(atoms.constraints)
    # Keep strong references to `constraints` as the 3rd element so Python cannot
    # GC a removed constraint and recycle its `id()` into a stale cache hit.
    return (len(atoms), tuple(_constraint_cache_fingerprint(c) for c in constraints), constraints)


def extract_linear_frozen_dofs(
    atoms: Atoms,
    *,
    optimizer_name: str = "Hessian optimizer",
    ts_search: bool = False,
) -> tuple[np.ndarray, bool]:
    """Return ``(sorted_frozen_cartesian_dofs, preserves_tr_invariance)``."""
    if not atoms.constraints:
        return np.empty(0, dtype=int), True

    pos = np.asarray(atoms.get_positions(), dtype=float)
    preserves_tr = True

    def _reject_nonlinear(constraint: Any) -> None:
        alternatives = (
            "'sella', 'sella-analytical', or harmonic restraints"
            if (ts_search or optimizer_name == "RFOTransitionState")
            else "'sella', 'sella-analytical', 'lbfgs', 'bfgs', 'fire', or harmonic restraints"
        )
        raise ValueError(
            f"Nonlinear holonomic constraint '{type(constraint).__name__}' is not "
            f"supported by {optimizer_name}. Use {alternatives} instead."
        )

    for constraint in atoms.constraints:
        if isinstance(constraint, (FixAtoms, FixCartesian)):
            preserves_tr = False
        elif isinstance(constraint, SOFT_CONSTRAINT_TYPES):
            if is_external_lab_tether(constraint):
                preserves_tr = False
        elif isinstance(constraint, (FixInternals, FixBondLengths)):
            _reject_nonlinear(constraint)
        else:
            adjust_pos = getattr(constraint, "adjust_positions", None)
            if callable(adjust_pos):
                offsets = np.arange(1, len(pos) + 1, dtype=float)[:, None] * (
                    _CONSTRAINT_FREEZE_PROBE_STEP * np.array([1.0, -0.7, 0.5], dtype=float)
                )
                expected_probe = pos + offsets
                probe = expected_probe.copy()
                try:
                    adjust_pos(atoms, probe)
                except NotImplementedError:
                    preserves_tr = False
                    continue
                if np.allclose(probe, expected_probe, rtol=0.0, atol=TS_ZERO_STEP_TOL):
                    preserves_tr = False
                    continue
            _reject_nonlinear(constraint)

    frozen = np.flatnonzero(linear_frozen_mask(atoms).ravel())
    return (
        (np.asarray(frozen, dtype=int), False)
        if frozen.size > 0
        else (np.empty(0, dtype=int), preserves_tr)
    )


def log_scipy_trust_region_not_converged(
    *,
    method: str,
    actual_steps: int,
    steps: int,
    scipy_message: str,
    forces: np.ndarray,
) -> None:
    """Log diagnostic details when a SciPy Hessian optimizer stops unconverged."""
    if not logger.isEnabledFor(logging.WARNING):
        return
    step_label = "Newton-CG" if method == "Newton-CG" else "trust-region"
    if "Maximum number of iterations" in scipy_message or "max iterations" in scipy_message.lower():
        logger.warning(
            "Optimization stopped after %s %s steps (reached max outer iterations: %s)",
            actual_steps,
            step_label,
            steps,
        )
    else:
        logger.warning(
            "Optimization stopped after %s %s steps without converging", actual_steps, step_label
        )
        logger.warning("  SciPy reason: %s", scipy_message)
        if "trust-krylov" in method:
            logger.warning(
                "  Note: Each trust-region step uses inner Krylov iterations to solve the subproblem. "
                "Failure may indicate inner Krylov solver struggling with the subproblem "
                "(each step may perform up to ~1000 inner Krylov iterations)."
            )
    logger.warning("Final max force: %.6f eV/Å", max_atomic_force(forces))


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
        ts_search: bool = False,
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
        if method == "rfo" and not ts_search:
            raise ValueError("RFO is a transition-state optimizer and requires ts_search=True")
        if ts_search and method == "Newton-CG":
            raise ValueError(
                "Newton-CG is not supported for transition-state searches. "
                "Use 'trust-krylov', 'trust-ncg', 'trust-exact', 'rfo', or 'sella' instead."
            )
        if force_threshold_ratio is not None:
            force_threshold_ratio = require_positive_float(
                "force_threshold_ratio", force_threshold_ratio
            )

        restart = kwargs.pop("restart", None)
        if restart is not None:
            raise NotImplementedError("Restart files are not supported by FAMEX Hessian optimizers")

        optimizer_label = "RFOTransitionState" if method == "rfo" else method
        require_non_periodic(atoms, optimizer_label)
        initial_frozen_dofs = extract_linear_frozen_dofs(
            atoms, optimizer_name=optimizer_label, ts_search=ts_search
        )
        validated_initial_hessian = validate_initial_hessian_shape(initial_hessian, len(atoms))
        effective_freq: int | None = (
            (1 if ts_search else None) if hessian_update_freq is _UNSET else hessian_update_freq
        )
        normalized_freq = normalize_hessian_update_freq(effective_freq)
        hessian_delta = require_positive_float("hessian_delta", hessian_delta)
        trust_mode = resolve_trust_mode(method, ts_search)
        resolved_trust, resolved_max_trust = resolve_trust_radii(
            trust_mode, trust_radius, max_trust_radius, min_trust_radius=min_trust_radius
        )

        self.verbose = verbose
        logfile_arg, trajectory_arg = prepare_optimizer_io_args(
            logfile, trajectory, verbose=verbose
        )

        self.profiler = kwargs.pop("profiler", None)
        wrap_calculator_with_profiler(atoms, self.profiler)

        Optimizer.__init__(self, atoms, None, logfile_arg, trajectory_arg, **kwargs)

        self.ts_search = ts_search
        self.method = method
        self.hessian_delta = float(hessian_delta)
        self.hessian_update_freq = normalized_freq
        self.hessian_method = hessian_method
        self.trust_radius = resolved_trust
        self.max_trust_radius = resolved_max_trust
        self.min_trust_radius = float(min_trust_radius)
        self.use_bfgs_update = False if ts_search else use_bfgs_update
        self.adaptive_hessian = False if ts_search else adaptive_hessian
        self.force_threshold_ratio = force_threshold_ratio

        self.freq_analysis = FrequencyAnalysis(
            atoms=atoms,
            calculator=atoms.calc,
            delta=hessian_delta,
            indices=list(range(len(atoms))),
            verbose=verbose,
            include_soft_constraints=False,
            validate_conditioning=False,
        )

        if validated_initial_hessian is not None:
            validated_initial_hessian = symmetrize_hessian(validated_initial_hessian)
        self.hessian: np.ndarray | None = validated_initial_hessian
        self._raw_hessian: np.ndarray | None = (
            validated_initial_hessian.copy() if validated_initial_hessian is not None else None
        )
        self.hessian_calls = 0
        self.bfgs_updates = 0
        self._last_full_hessian_step = 0 if validated_initial_hessian is not None else -1
        self._transition_mode: np.ndarray | None = None
        self._rfo_alpha = 1.0
        self._previous_energy: float | None = None
        self._last_positions: np.ndarray | None = None
        self._last_gradient: np.ndarray | None = None
        self._cached_cart_grad_x: np.ndarray | None = None
        self._cached_cart_grad: np.ndarray | None = None
        self._last_callback_x: np.ndarray | None = None
        self._last_run_x: np.ndarray | None = None
        self._previous_fmax: float | None = None
        self._prev_step_fmax: float | None = None
        self._pending_trial_hessian_state: (
            tuple[np.ndarray, np.ndarray, np.ndarray | None, int | None, bool] | None
        ) = None
        self._in_scipy_minimize = False
        self._scipy_maxiter_reached = False
        self._scipy_callbacks = 0
        self._scipy_maxiter = 0
        self._scipy_result: Any = None
        cast(Any, self).fmax = DEFAULT_FMAX
        self.max_steps: int = 0
        self._ts_cache: _TSStepCache | None = None
        self._frozen_dofs_cache: (
            tuple[
                tuple[int, tuple[tuple[Any, ...], ...], tuple[Any, ...]],
                tuple[np.ndarray, bool],
            ]
            | None
        ) = (_frozen_dofs_cache_key(atoms), initial_frozen_dofs)

        self._ts_step_mode = "dense" if method in {"trust-exact", "rfo"} else "matrix_free"
        self._ts_subproblem: str | None = (
            None
            if not ts_search
            else (
                "exact"
                if method in {"trust-exact", "rfo"}
                else ("krylov" if method == "trust-krylov" else "ncg")
            )
        )
        logger.debug("Initialized %s optimizer with Hessian support", optimizer_label)

    def _get_frozen_dofs(self, optimizer_name: str) -> tuple[np.ndarray, bool]:
        key = _frozen_dofs_cache_key(self.atoms)
        if self._frozen_dofs_cache is not None and self._frozen_dofs_cache[0][:2] == key[:2]:
            return self._frozen_dofs_cache[1]
        result = extract_linear_frozen_dofs(
            self.atoms, optimizer_name=optimizer_name, ts_search=self.ts_search
        )
        self._frozen_dofs_cache = (key, result)
        return result

    def _needs_full_hessian(self) -> bool:
        if self.hessian is None:
            return True
        if self.hessian_update_freq is None:
            return False
        return (self.nsteps - self._last_full_hessian_step) >= self.hessian_update_freq

    def _positions_to_x(self, atoms: Atoms | None = None) -> np.ndarray:
        return cast(np.ndarray, (self.atoms if atoms is None else atoms).get_positions().ravel())

    def _x_to_positions(self, x: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, x.reshape(-1, 3))

    def _constrained_forces(self) -> np.ndarray:
        forces = np.asarray(self.atoms.get_forces(), dtype=float).copy()
        frozen_dofs, _ = self._get_frozen_dofs(self.method)
        if frozen_dofs.size > 0:
            forces.ravel()[frozen_dofs] = 0.0
        return forces

    def converged(
        self, forces: np.ndarray | None = None, *, gradient: np.ndarray | None = None
    ) -> bool:
        vec = forces if forces is not None else gradient
        resolved = self._constrained_forces().ravel() if vec is None else np.asarray(vec).ravel()
        return bool(Optimizer.converged(self, resolved))

    def get_number_of_steps(self) -> int:
        return self.nsteps

    def _get_ts_basis(self, *, forces_flat: np.ndarray | None = None) -> np.ndarray:
        n_coords = 3 * len(self.atoms)
        frozen_dofs, preserves_tr = self._get_frozen_dofs(type(self).__name__)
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
            # Matrix-free stationary point: neither forces nor a dense Hessian can verify
            # lab-frame rotational invariance.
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
        full_dim = 3 * n_atoms
        frozen_dofs, _ = self._get_frozen_dofs(self.method)
        resolved_method = self._resolve_optimizer_hessian_method()
        uses_fd = resolved_method in {"finite_differences", "batch", "autoselect"}
        if frozen_dofs.size > 0 and uses_fd:
            frozen_set = {int(d) for d in frozen_dofs}
            free_atoms = [
                a for a in range(n_atoms) if any((3 * a + c) not in frozen_set for c in range(3))
            ]
            if not free_atoms:
                return np.zeros((full_dim, full_dim), dtype=np.float64)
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
        self.atoms.set_positions(self._x_to_positions(x))
        self.hessian_calls += 1
        self._last_full_hessian_step = self.nsteps
        if reason is not None:
            logger.info(
                "Computing full Hessian at step %s (call #%s, reason: %s)",
                self.nsteps,
                self.hessian_calls,
                reason,
            )
        else:
            logger.info(
                "Computing full Hessian at step %s (call #%s)", self.nsteps, self.hessian_calls
            )
        raw_hessian = self._compute_full_raw_hessian()
        sym_raw = _analysis_utils.assemble_hessian_with_soft_constraints(self.atoms, raw_hessian)
        if store_raw:
            self._raw_hessian = sym_raw.copy()
        return sym_raw

    def _refresh_projected_hessian_with_basis(
        self,
        x: np.ndarray,
        *,
        log_reuse: bool,
        forces_flat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        steps_since_full = self.nsteps - self._last_full_hessian_step
        if self._needs_full_hessian():
            raw_hessian = self._compute_and_store_raw_hessian(x)
            basis = self._get_ts_basis(forces_flat=forces_flat)
            self.hessian = project_hessian(raw_hessian, basis)
        else:
            self.atoms.set_positions(self._x_to_positions(x))
            basis = self._get_ts_basis(forces_flat=forces_flat)
            if self._raw_hessian is not None:
                self.hessian = project_hessian(self._raw_hessian, basis)
            if log_reuse:
                logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)

        self.hessian = symmetrize_hessian(cast(np.ndarray, self.hessian))
        return self.hessian, basis

    def _prepare_dense_ts_model(
        self,
        x: np.ndarray,
        forces_flat: np.ndarray,
        *,
        log_reuse: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
        sym_h, basis = self._refresh_projected_hessian_with_basis(
            x, log_reuse=log_reuse, forces_flat=forces_flat
        )
        grad = project_gradient(-forces_flat, basis)
        eigvals, eigvecs = np.linalg.eigh(sym_h)
        return grad, sym_h, basis, (eigvals, eigvecs)

    def _compute_ts_step(self, x: np.ndarray) -> TSStepResult:
        cached = self._ts_cache
        cache = (
            cached
            if cached is not None and cached.step == self.nsteps and np.array_equal(cached.x, x)
            else None
        )
        if self._ts_step_mode == "dense":
            if cache is None or cache.hessian is None or cache.eigendecomp is None:
                self.atoms.set_positions(self._x_to_positions(x))
                forces_flat = self._constrained_forces().ravel()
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
                self._ts_cache = cache

            return compute_restricted_prfo_step(
                gradient=cache.grad,
                hessian=cast(np.ndarray, cache.hessian),
                trust_radius=self.trust_radius,
                previous_mode=self._transition_mode,
                alpha=self._rfo_alpha,
                eigendecomp=cache.eigendecomp,
            )

        self.atoms.set_positions(self._x_to_positions(x))
        if cache is None or cache.mf_eigenpair is None:
            forces_flat = self._constrained_forces().ravel()
            has_reusable = self._last_full_hessian_step >= 0 and not self._needs_full_hessian()
            use_analytical = self._resolve_optimizer_hessian_method() == "direct"
            hessp: HessianVectorProduct | None = None
            if has_reusable or use_analytical:
                gradient, projected_h, basis, (eigenvalues, eigenvectors) = (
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
                gradient = project_gradient(-forces_flat, basis)
                # _make_null_shifted_hessp already projects input/output by ``basis``.
                hessp = make_atoms_hessp(
                    self.atoms, x, self._x_to_positions, delta=self.hessian_delta, basis=None
                )
                cached_eigenpair = lowest_eigenpair(
                    hessp,
                    len(gradient),
                    previous_mode=self._transition_mode,
                    null_basis=basis,
                    return_dense=True,
                )
                if cached_eigenpair[2] is not None:
                    self.hessian = cached_eigenpair[2].copy()
                    if basis.size == 0:
                        self._raw_hessian = cached_eigenpair[2].copy()
                        self._last_full_hessian_step = self.nsteps
            cache = _TSStepCache(
                step=self.nsteps,
                x=x.copy(),
                grad=gradient,
                basis=basis,
                hessp=hessp,
                mf_eigenpair=cached_eigenpair,
            )
            self._ts_cache = cache

        return compute_matrix_free_ts_step(
            gradient=cache.grad,
            hessp=cache.hessp,
            trust_radius=self.trust_radius,
            previous_mode=self._transition_mode,
            subproblem=cast(str, self._ts_subproblem),
            null_basis=cache.basis,
            cached_eigenpair=cache.mf_eigenpair,
        )

    def _cartesian_gradient(self, x: np.ndarray) -> np.ndarray:
        self.atoms.set_positions(self._x_to_positions(x))
        grad = cast(np.ndarray, -self._constrained_forces().ravel())
        self._cached_cart_grad_x = x.copy()
        self._cached_cart_grad = grad.copy()
        return grad

    def _get_or_eval_cartesian_gradient(self, x: np.ndarray) -> np.ndarray:
        if (
            self._cached_cart_grad_x is not None
            and self._cached_cart_grad is not None
            and np.array_equal(self._cached_cart_grad_x, x)
        ):
            return self._cached_cart_grad.copy()
        return self._cartesian_gradient(x).copy()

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

    def _commit_hessian_state(
        self,
        *,
        positions: np.ndarray,
        hessian: np.ndarray,
        gradient: np.ndarray | None,
        full_step: int | None,
        did_bfgs: bool,
        store_raw: bool,
        preserve_gradient_if_none: bool = False,
    ) -> None:
        self.hessian = hessian
        if store_raw or did_bfgs:
            self._raw_hessian = hessian.copy()
        if full_step is not None:
            self._last_full_hessian_step = full_step
            self.bfgs_updates = 0
        elif did_bfgs:
            self.bfgs_updates += 1
        self._last_positions = positions.copy()
        if gradient is not None:
            self._last_gradient = gradient.copy()
        elif not preserve_gradient_if_none:
            self._last_gradient = None

    def _commit_or_defer_hessian(
        self,
        *,
        current_positions: np.ndarray,
        hessian: np.ndarray,
        gradient: np.ndarray | None,
        commit_now: bool,
        full_step: int | None,
        did_bfgs: bool,
    ) -> np.ndarray:
        if commit_now:
            self._commit_hessian_state(
                positions=current_positions,
                hessian=hessian,
                gradient=gradient,
                full_step=full_step,
                did_bfgs=did_bfgs,
                store_raw=False,
            )
            self._pending_trial_hessian_state = None
        else:
            self._pending_trial_hessian_state = (
                current_positions.copy(),
                hessian,
                None if gradient is None else gradient.copy(),
                full_step,
                did_bfgs,
            )
        return self._scaled_effective_hessian(hessian)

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
        need_full_update = False
        reason = "unknown"

        if self.hessian is None:
            need_full_update, reason = True, "initial"
        elif self.adaptive_hessian:
            current_fmax = self._get_current_fmax(x)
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
                current_positions=current_positions,
                hessian=new_h,
                gradient=new_grad,
                commit_now=commit_now,
                full_step=effective_step,
                did_bfgs=False,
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
            updated_h = current_h
            did_bfgs = False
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
                current_positions=current_positions,
                hessian=updated_h,
                gradient=current_gradient,
                commit_now=not defer_trial,
                full_step=None,
                did_bfgs=did_bfgs,
            )

        if self.use_bfgs_update and not defer_trial:
            self._last_positions = current_positions.copy()
            self._last_gradient = self._get_or_eval_cartesian_gradient(x)
        logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)

        return self._scaled_effective_hessian(current_h)

    def _get_current_fmax(self, x: np.ndarray | None = None) -> float:
        pos_x = self._positions_to_x() if x is None else x
        return max_atomic_force(self._get_or_eval_cartesian_gradient(pos_x))

    def objective(self, x: np.ndarray) -> float:
        self.atoms.set_positions(self._x_to_positions(x))
        return float(self.atoms.get_potential_energy())

    def callback(self, x: np.ndarray, **kwargs: Any) -> None:
        _ = kwargs
        self._scipy_callbacks += 1
        if self._scipy_maxiter > 0 and self._scipy_callbacks >= self._scipy_maxiter:
            self._scipy_maxiter_reached = True
        if self._last_callback_x is not None and np.array_equal(x, self._last_callback_x):
            self._pending_trial_hessian_state = None
            return
        self._last_callback_x = x.copy()
        self.atoms.set_positions(self._x_to_positions(x))
        if self.nsteps < self.max_steps:
            self.nsteps += 1
        if self._pending_trial_hessian_state is not None:
            px, ph, pgrad, pfull_step, pdid_bfgs = self._pending_trial_hessian_state
            self._pending_trial_hessian_state = None
            if np.array_equal(x, px):
                self._commit_hessian_state(
                    positions=px,
                    hessian=ph,
                    gradient=pgrad,
                    full_step=(self.nsteps if pfull_step is not None else None),
                    did_bfgs=pdid_bfgs,
                    store_raw=True,
                    preserve_gradient_if_none=True,
                )
        forces = self._constrained_forces()
        self._prev_step_fmax = self._previous_fmax
        self._previous_fmax = max_atomic_force(forces)
        self.log(forces)
        self.call_observers()
        if self.converged(forces.ravel()):
            raise ConvergedError("Optimization converged")
        if self.nsteps >= self.max_steps:
            self._scipy_maxiter_reached = True

    def _converged_log_message(self) -> str:
        return (
            "Transition-state optimization converged!"
            if (self.ts_search and self.method != "rfo")
            else "Optimization converged!"
        )

    def _run_ts_search(self, steps: int | None = None) -> bool:
        x = self._positions_to_x()
        self._previous_energy = float(self.atoms.get_potential_energy())
        logger.debug("Starting %s transition-state search (%s)", self.method, self._ts_step_mode)
        self._ts_cache = None
        converged, x, self.trust_radius, self._previous_energy = run_ts_optimization_loop(
            self,
            x,
            compute_step=self._compute_ts_step,
            converged_message=self._converged_log_message(),
            previous_energy=self._previous_energy,
            update_rfo_alpha=(
                (lambda alpha: setattr(self, "_rfo_alpha", alpha))
                if self._ts_step_mode == "dense"
                else None
            ),
            accept_transition_mode=lambda mode: setattr(self, "_transition_mode", mode),
        )
        self.atoms.set_positions(self._x_to_positions(x))
        return converged

    def _reset_geometry_state(self) -> None:
        self.hessian = None
        self._raw_hessian = None
        self._last_full_hessian_step = -1
        self._last_positions = None
        self._last_gradient = None
        self._previous_energy = None
        self._previous_fmax = None
        self._prev_step_fmax = None
        self._transition_mode = None
        self._rfo_alpha = 1.0
        self._ts_cache = None

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = DEFAULT_HESSIAN_OPT_STEPS) -> bool:  # type: ignore[override]
        cast(Any, self).fmax = float(fmax)
        self.max_steps = int(steps + self.nsteps)
        self._last_callback_x = None
        self._pending_trial_hessian_state = None
        self._cached_cart_grad_x = None
        self._cached_cart_grad = None
        self._scipy_maxiter_reached = False
        self._scipy_callbacks = 0
        self._scipy_maxiter = int(steps)
        x0 = self._positions_to_x()
        if self._last_run_x is not None and not np.allclose(x0, self._last_run_x):
            self._reset_geometry_state()

        try:
            if self.nsteps == 0:
                forces = self._constrained_forces()
                self._previous_fmax = max_atomic_force(forces)
                self._prev_step_fmax = self._previous_fmax
                self.log(forces)
                self.call_observers()
                if self.converged(forces.ravel()):
                    logger.info("%s", self._converged_log_message())
                    return True
                if steps <= 0:
                    return False

            if steps <= 0:
                return bool(self.converged(self._constrained_forces().ravel()))

            if self.ts_search:
                return self._run_ts_search(steps)

            self._last_callback_x = x0.copy()
            logger.debug(
                "Starting %s optimization (fmax=%s eV/Å, steps=%s)", self.method, fmax, steps
            )
            try:
                options: dict[str, Any] = {"maxiter": steps, "disp": False}
                if self.method in ("trust-krylov", "trust-ncg", "trust-exact"):
                    # SCIPY_GTOL_CAP is an upper cap; 0.1 * fmax prevents premature SciPy
                    # termination before callback() checks per-atom fmax on ultra-tight runs.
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
                self.atoms.set_positions(self._x_to_positions(self._scipy_result.x))
            except ConvergedError:
                logger.info("Optimization converged!")
                return True

            forces = self._constrained_forces()
            if bool(self.converged(forces.ravel())):
                logger.info("Optimization converged!")
                return True

            log_scipy_trust_region_not_converged(
                method=self.method,
                actual_steps=self._scipy_result.nit,
                steps=steps,
                scipy_message=str(getattr(self._scipy_result, "message", "unknown reason")),
                forces=forces,
            )
            return False
        finally:
            self._last_run_x = self._positions_to_x().copy()


class _NamedSciPyHessianOptimizer(HessianOptimizerBase):
    """Boilerplate subclass selecting a fixed SciPy ``method``."""

    method_name: str = "trust-krylov"

    def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
        method = kwargs.pop("method", self.method_name)
        if canonicalize_optimizer_name(str(method)) != canonicalize_optimizer_name(
            self.method_name
        ):
            raise ValueError(
                f"{type(self).__name__} requires method={self.method_name!r}, got {method!r}"
            )
        super().__init__(atoms=atoms, method=self.method_name, **kwargs)


class RFOTransitionState(_NamedSciPyHessianOptimizer):
    """Restricted-Step Partitioned RFO transition state optimizer."""

    method_name = "rfo"

    def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
        ts_search = kwargs.pop("ts_search", True)
        if not ts_search:
            raise ValueError("RFOTransitionState only supports ts_search=True")
        super().__init__(atoms=atoms, ts_search=True, **kwargs)


class TrustKrylov(_NamedSciPyHessianOptimizer):
    """Trust-Krylov optimizer for ASE."""

    method_name = "trust-krylov"


class TrustNCG(_NamedSciPyHessianOptimizer):
    """Trust-NCG optimizer for ASE."""

    method_name = "trust-ncg"


class TrustExact(_NamedSciPyHessianOptimizer):
    """Trust-Exact optimizer for ASE."""

    method_name = "trust-exact"


class NewtonCG(_NamedSciPyHessianOptimizer):
    """Newton-CG optimizer for ASE."""

    method_name = "Newton-CG"

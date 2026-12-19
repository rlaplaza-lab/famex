"""Shared Hessian optimizer infrastructure for SciPy and TS optimizers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from ase.optimize.optimize import Optimizer

from famex.analysis import utils as _analysis_utils
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.constraints import (
    SOFT_CONSTRAINT_TYPES,
    has_external_lab_tether,
    is_external_lab_tether,
    linear_frozen_mask,
)
from famex.optimizers._exceptions import ConvergedError
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_MIN_TRUST_RADIUS,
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
    HessianVectorProduct,
    TSStepResult,
    _lowest_eigenpair_with_optional_dense,
    compute_matrix_free_ts_step,
    compute_restricted_prfo_step,
    make_atoms_hessp,
    prepare_ts_hessian,
    select_transition_mode,
)
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import (
    build_residual_tr_basis,
    build_translation_rotation_basis,
    project_gradient,
    symmetrize_hessian,
)
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

__all__ = [
    "HessianOptimizerBase",
    "ProjectedHessianOptimizerMixin",
    "extract_linear_frozen_dofs",
    "normalize_hessian_update_freq",
    "validate_initial_hessian_shape",
]


def normalize_hessian_update_freq(freq: int | None) -> int | None:
    """Clamp ``hessian_update_freq``: ``<= 0`` disables periodic updates (``None``)."""
    if freq is not None and freq <= 0:
        logger.warning("hessian_update_freq <= 0 provided; disabling periodic Hessian updates")
        return None
    return freq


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


def extract_linear_frozen_dofs(
    atoms: Atoms,
    *,
    optimizer_name: str = "Hessian optimizer",
) -> tuple[np.ndarray, bool]:
    """Return ``(sorted_frozen_cartesian_dofs, preserves_tr_invariance)``.

    Supports ``FixAtoms``, ``FixCartesian``, and soft force/energy restraints
    (``HarmonicBondConstraint``, ``HarmonicAngleConstraint``, ``Hookean``, etc.).
    Raises ``ValueError`` on nonlinear holonomic constraints (such as
    ``FixInternals`` or ``FixBondLengths``) that second-order Cartesian solvers
    cannot enforce directly.
    """
    if not atoms.constraints:
        return np.empty(0, dtype=int), True

    pos = np.asarray(atoms.get_positions(), dtype=float)
    preserves_tr = True

    for constraint in atoms.constraints:
        if isinstance(constraint, (FixAtoms, FixCartesian)):
            preserves_tr = False
        elif isinstance(constraint, SOFT_CONSTRAINT_TYPES):
            if is_external_lab_tether(constraint):
                preserves_tr = False
            continue
        else:
            adjust_pos = getattr(constraint, "adjust_positions", None)
            if callable(adjust_pos):
                probe = pos + 1e-3
                try:
                    adjust_pos(atoms, probe)
                except NotImplementedError:
                    preserves_tr = False
                    continue
                if np.allclose(probe, pos + 1e-3, atol=1e-12):
                    preserves_tr = False
                    continue
            raise ValueError(
                f"Nonlinear holonomic constraint '{type(constraint).__name__}' is not "
                f"supported by {optimizer_name}. Use 'sella', 'sella-analytical', "
                "'lbfgs', 'bfgs', 'fire', or harmonic restraints instead."
            )

    frozen = np.flatnonzero(linear_frozen_mask(atoms).ravel())
    if frozen.size == 0:
        return np.empty(0, dtype=int), preserves_tr
    return np.asarray(frozen, dtype=int), False


def _coerce_path_arg(path: Any) -> Any:
    return str(path) if isinstance(path, Path) else path


def compute_soft_constraint_hessian(
    atoms: Atoms,
    delta: float = 1e-4,
) -> np.ndarray | None:
    """Return finite-difference Hessian of soft spring constraints on ``atoms``, or ``None``.

    ``FrequencyAnalysis`` evaluates calculator Hessians/forces without ASE
    constraints, so second-order optimizers add this pure-Python restraint
    Hessian (zero calculator calls) to match ``atoms.get_potential_energy()``
    and ``atoms.get_forces()``.
    """
    return _analysis_utils.compute_soft_constraint_hessian(atoms, delta=delta)


class ProjectedHessianOptimizerMixin:
    """Position, projected-gradient, projected-Hessian, and TS loop helpers."""

    atoms: Atoms
    verbose: int
    hessian_update_freq: int | None
    hessian_method: str
    freq_analysis: FrequencyAnalysis
    hessian: np.ndarray | None
    _raw_hessian: np.ndarray | None
    hessian_calls: int
    _last_full_hessian_step: int
    _hessian_is_projected: bool
    _transition_mode: np.ndarray | None
    _rfo_alpha: float
    _previous_energy: float | None
    trust_radius: float
    min_trust_radius: float
    max_trust_radius: float
    max_steps: int
    nsteps: int

    def _init_ts_step_cache(self) -> None:
        self._ts_cache_step: int = -1
        self._ts_cache_x: np.ndarray | None = None
        self._ts_cache_grad: np.ndarray | None = None
        self._ts_cache_hessian: np.ndarray | None = None
        self._ts_cache_eigendecomp: tuple[np.ndarray, np.ndarray] | None = None
        self._ts_cache_hessp: HessianVectorProduct | None = None
        self._ts_cache_mf_eigenpair: tuple[float, np.ndarray, np.ndarray | None] | None = None

    def _positions_to_x(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        return cast(np.ndarray, target.get_positions().ravel())

    def _x_to_positions(self, x: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, x.reshape(-1, 3))

    def _constrained_forces(self) -> np.ndarray:
        """Return forces with frozen Cartesian DOFs zeroed regardless of constraint order."""
        forces = np.asarray(self.atoms.get_forces(), dtype=float).copy()
        opt_label = str(getattr(self, "method", type(self).__name__))
        frozen_dofs, _preserves_tr = extract_linear_frozen_dofs(
            self.atoms, optimizer_name=opt_label
        )
        if frozen_dofs.size > 0:
            flat = forces.ravel()
            flat[frozen_dofs] = 0.0
        return forces

    def converged(self, gradient: np.ndarray | None = None) -> bool:
        """Check convergence using ``_constrained_forces()`` when ``gradient`` is omitted."""
        if gradient is None:
            gradient = self._constrained_forces().ravel()
        return bool(Optimizer.converged(cast(Optimizer, self), gradient))

    def _get_ts_basis(self) -> np.ndarray:
        """Build orthonormal null-space basis (frozen DOFs plus true residual rigid rotations)."""
        n_coords = 3 * len(self.atoms)
        frozen_dofs, preserves_tr = extract_linear_frozen_dofs(
            self.atoms, optimizer_name=type(self).__name__
        )
        is_periodic = bool(np.any(self.atoms.pbc))
        if frozen_dofs.size > 0:
            basis_frozen = np.zeros((n_coords, frozen_dofs.size), dtype=float)
            basis_frozen[frozen_dofs, np.arange(frozen_dofs.size)] = 1.0
            if (
                not is_periodic
                and not has_external_lab_tether(self.atoms.constraints)
                and n_coords > frozen_dofs.size
            ):
                q_rot = build_residual_tr_basis(
                    self.atoms.get_positions(),
                    self.atoms.get_masses(),
                    frozen_dofs,
                )
                if q_rot.size > 0 and self._is_rotational_symmetry_preserved(q_rot):
                    combined = np.column_stack([basis_frozen, q_rot])
                    q, r = np.linalg.qr(combined)
                    return np.asarray(q[:, np.abs(np.diag(r)) > 1e-10], dtype=np.float64)
            return basis_frozen
        if not preserves_tr:
            return np.zeros((n_coords, 0), dtype=float)
        return build_translation_rotation_basis(
            self.atoms.get_positions(),
            self.atoms.get_masses(),
            include_rotations=not is_periodic,
        )

    def _is_rotational_symmetry_preserved(self, q_rot: np.ndarray) -> bool:
        """Return True when candidate rigid rotations around fixed atoms preserve PES energy."""
        if getattr(self.atoms, "calc", None) is None:
            return True
        raw_h = getattr(self, "_raw_hessian", None)
        forces_flat = self._constrained_forces().ravel()
        f_norm = float(np.linalg.norm(forces_flat))
        if f_norm > 1e-8:
            torque_norm = float(np.linalg.norm(q_rot.T @ forces_flat))
            if torque_norm > 1e-4 * max(f_norm, 1.0):
                return False
        if isinstance(raw_h, np.ndarray) and raw_h.shape == (q_rot.shape[0], q_rot.shape[0]):
            if f_norm <= 1e-8 and float(np.linalg.norm(q_rot.T @ (raw_h @ q_rot))) > 1e-3:
                return False
            if f_norm > 1e-8 and float(np.linalg.norm(q_rot.T @ (raw_h @ q_rot))) > max(
                0.25, 2.0 * f_norm
            ):
                return False
        return True

    def _get_ts_gradient(self, x: np.ndarray) -> np.ndarray:
        self.atoms.set_positions(self._x_to_positions(x))
        gradient = -self._constrained_forces().ravel()
        basis = self._get_ts_basis()
        return project_gradient(gradient, basis)

    def _sync_freq_analysis_atoms(self) -> None:
        atoms_copy = self.atoms.copy()
        atoms_copy.calc = self.atoms.calc
        self.freq_analysis.atoms = atoms_copy
        self.freq_analysis.calculator = self.atoms.calc

    def _compute_full_raw_hessian(self) -> np.ndarray:
        """Compute ``(3N, 3N)`` PES Hessian, restricting FD displacements to active atoms."""
        self._sync_freq_analysis_atoms()
        n_atoms = len(self.atoms)
        full_dim = 3 * n_atoms
        opt_label = str(getattr(self, "method", type(self).__name__))
        frozen_dofs, _preserves_tr = extract_linear_frozen_dofs(
            self.atoms, optimizer_name=opt_label
        )
        uses_fd = self.hessian_method in {"finite_differences", "batch"} or (
            self.hessian_method in {"auto", "autoselect"}
            and not _analysis_utils.has_calculator_property(self.atoms.calc, "hessian")
            and not _analysis_utils.has_calculator_property(self.atoms.calc, "frequencies")
        )
        if frozen_dofs.size > 0 and uses_fd:
            frozen_set = {int(d) for d in frozen_dofs}
            free_atoms = [
                atom_i
                for atom_i in range(n_atoms)
                if any((3 * atom_i + c) not in frozen_set for c in range(3))
            ]
            if len(free_atoms) == 0:
                return np.zeros((full_dim, full_dim), dtype=np.float64)
            if len(free_atoms) < n_atoms:
                saved_indices = self.freq_analysis.indices
                saved_nfree = self.freq_analysis.nfree
                try:
                    self.freq_analysis.indices = free_atoms
                    self.freq_analysis.nfree = 0
                    sub_h = self.freq_analysis.require_hessian(method=self.hessian_method)
                finally:
                    self.freq_analysis.indices = saved_indices
                    self.freq_analysis.nfree = saved_nfree
                full_h = np.zeros((full_dim, full_dim), dtype=np.float64)
                active_dofs = [3 * atom_i + c for atom_i in free_atoms for c in range(3)]
                full_h[np.ix_(active_dofs, active_dofs)] = sub_h
                return full_h

        return self.freq_analysis.require_hessian(method=self.hessian_method)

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
            raw_hessian = self._compute_full_raw_hessian()
            soft_hessian = compute_soft_constraint_hessian(self.atoms)
            if soft_hessian is not None:
                raw_hessian = raw_hessian + soft_hessian
            self._raw_hessian = raw_hessian.copy()
            basis = self._get_ts_basis()
            self.hessian = prepare_ts_hessian(raw_hessian, basis)
            self._hessian_is_projected = True
        else:
            self.atoms.set_positions(self._x_to_positions(x))
            source = getattr(self, "_raw_hessian", None)
            if source is not None:
                basis = self._get_ts_basis()
                self.hessian = prepare_ts_hessian(source, basis)
                self._hessian_is_projected = True
            elif self.hessian is not None and not self._hessian_is_projected:
                basis = self._get_ts_basis()
                self.hessian = prepare_ts_hessian(self.hessian, basis)
                self._hessian_is_projected = True
            if log_reuse:
                logger.info("Reusing Hessian (computed %s steps ago)", steps_since_full)

        if self.hessian is None:
            raise RuntimeError("Hessian is None after update logic")
        return self.hessian

    def _compute_cached_dense_ts_step(
        self,
        pos: np.ndarray,
        *,
        log_reuse: bool,
        prfo_fn: Callable[..., TSStepResult] = compute_restricted_prfo_step,
    ) -> TSStepResult:
        cache_hit = (
            getattr(self, "_ts_cache_x", None) is not None
            and self._ts_cache_step == self.nsteps
            and np.array_equal(cast(np.ndarray, self._ts_cache_x), pos)
            and self._ts_cache_grad is not None
            and self._ts_cache_hessian is not None
            and self._ts_cache_eigendecomp is not None
        )
        if cache_hit:
            grad = cast(np.ndarray, self._ts_cache_grad)
            hessian = cast(np.ndarray, self._ts_cache_hessian)
            eigendecomp = self._ts_cache_eigendecomp
        else:
            hessian = self._refresh_projected_hessian(pos, log_reuse=log_reuse)
            grad = self._get_ts_gradient(pos)
            sym_h = symmetrize_hessian(hessian)
            eigendecomp = np.linalg.eigh(sym_h)
            self._ts_cache_step = self.nsteps
            self._ts_cache_x = pos.copy()
            self._ts_cache_grad = grad
            self._ts_cache_hessian = sym_h
            self._ts_cache_eigendecomp = eigendecomp

        if prfo_fn is compute_restricted_prfo_step:
            return prfo_fn(
                gradient=grad,
                hessian=hessian,
                trust_radius=self.trust_radius,
                previous_mode=self._transition_mode,
                alpha=self._rfo_alpha,
                eigendecomp=eigendecomp,
            )
        return prfo_fn(
            gradient=grad,
            hessian=hessian,
            trust_radius=self.trust_radius,
            previous_mode=self._transition_mode,
            alpha=self._rfo_alpha,
        )

    def _run_projected_ts_loop(
        self,
        *,
        x0: np.ndarray,
        compute_step: Callable[[np.ndarray], TSStepResult],
        converged_message: str,
        steps: int | None,
        update_alpha: bool,
    ) -> bool:
        self._init_ts_step_cache()
        converged, x, self.trust_radius, self._previous_energy = run_ts_optimization_loop(
            cast(Optimizer, self),
            x0,
            compute_step=compute_step,
            x_to_positions=self._x_to_positions,
            atoms=self.atoms,
            options=TSDriverOptions(
                converged_error_message=converged_message,
                log_converged_after_loop=True,
                log_stopped_without_converging=True,
            ),
            max_steps=self.max_steps,
            trust_radius=self.trust_radius,
            min_trust_radius=self.min_trust_radius,
            max_trust_radius=self.max_trust_radius,
            previous_energy=self._previous_energy,
            update_rfo_alpha=(
                (lambda alpha: setattr(self, "_rfo_alpha", alpha)) if update_alpha else None
            ),
            accept_transition_mode=lambda mode: setattr(self, "_transition_mode", mode),
            stop_message_steps=steps,
        )
        self.atoms.set_positions(self._x_to_positions(x))
        return converged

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
        logfile: IO[Any] | str | Path | None = "-",
        trajectory: str | Path | None = None,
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
        min_trust_radius: float = DEFAULT_MIN_TRUST_RADIUS,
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

        extract_linear_frozen_dofs(atoms, optimizer_name=method)
        validated_initial_hessian = validate_initial_hessian_shape(initial_hessian, len(atoms))

        validate_optimizer_path(logfile, "logfile")
        validate_optimizer_path(trajectory, "trajectory")
        logfile_arg = _coerce_path_arg(logfile)
        trajectory_arg = _coerce_path_arg(trajectory)

        trust_radius, max_trust_radius = resolve_trust_radii(
            "default",
            trust_radius,
            max_trust_radius,
            min_trust_radius=min_trust_radius,
        )

        if adaptive_hessian:
            try:
                _ = max_atomic_force(atoms.get_forces())
            except CALCULATION_ERRORS as exc:
                raise ValueError(
                    "adaptive_hessian requires a calculator that can evaluate forces at init"
                ) from exc

        self.verbose = verbose
        self.ts_search = ts_search
        self.hessian_delta = hessian_delta

        if verbose == 0:
            logfile_arg = None

        restart = kwargs.pop("restart", None)
        profiler = kwargs.pop("profiler", None)
        self.profiler = profiler
        Optimizer.__init__(self, atoms, restart, logfile_arg, trajectory_arg, **kwargs)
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
        self.bfgs_updates = 0
        self._last_positions: np.ndarray | None = None
        self._last_gradient: np.ndarray | None = None
        self._last_callback_x: np.ndarray | None = None
        self._previous_fmax: float | None = None
        self.max_steps: int = 0
        self._scipy_maxiter_reached: bool = False
        self._scipy_result: Any = None
        self.trust_radius = trust_radius
        self.max_trust_radius = max_trust_radius
        self.min_trust_radius = float(min_trust_radius)
        existing_fmax = getattr(self, "fmax", None)
        resolved_fmax = DEFAULT_FMAX if existing_fmax is None else float(existing_fmax)
        self.fmax = resolved_fmax  # type: ignore[assignment]
        self._init_ts_step_cache()

        if ts_search:
            self._transition_mode = None
            self._rfo_alpha = 1.0
            self._previous_energy = None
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
        forces = self._constrained_forces()
        return cast(np.ndarray, -forces.ravel())

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Gradient of objective function (negative forces)."""
        return np.asarray(self._cartesian_gradient(x) / self.alpha, dtype=np.float64)

    def hessian_func(self, x: np.ndarray) -> np.ndarray:
        """Compute Hessian matrix with adaptive updates and BFGS approximation."""
        if self._scipy_maxiter_reached and self.hessian is not None:
            frozen_dofs, _preserves_tr = extract_linear_frozen_dofs(
                self.atoms, optimizer_name=self.method
            )
            if frozen_dofs.size > 0:
                effective = self.hessian.copy()
                effective[frozen_dofs, :] = 0.0
                effective[:, frozen_dofs] = 0.0
                effective[frozen_dofs, frozen_dofs] = 1.0
                return np.asarray(effective / self.alpha, dtype=np.float64)
            return np.asarray(self.hessian / self.alpha, dtype=np.float64)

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

            hessian = self._compute_full_raw_hessian()
            soft_hessian = compute_soft_constraint_hessian(self.atoms)
            if soft_hessian is not None:
                hessian = hessian + soft_hessian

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

        frozen_dofs, _preserves_tr = extract_linear_frozen_dofs(
            self.atoms, optimizer_name=self.method
        )
        if frozen_dofs.size > 0:
            effective = self.hessian.copy()
            effective[frozen_dofs, :] = 0.0
            effective[:, frozen_dofs] = 0.0
            effective[frozen_dofs, frozen_dofs] = 1.0
            return np.asarray(effective / self.alpha, dtype=np.float64)
        return np.asarray(self.hessian / self.alpha, dtype=np.float64)

    def _get_current_fmax(self) -> float:
        return max_atomic_force(self._constrained_forces())

    def objective(self, x: np.ndarray) -> float:
        self.atoms.set_positions(self._x_to_positions(x))
        return float(self.atoms.get_potential_energy() / self.alpha)

    def callback(self, x: np.ndarray, **kwargs: Any) -> None:
        _ = kwargs
        if self._last_callback_x is not None and np.array_equal(x, self._last_callback_x):
            return
        self._last_callback_x = x.copy()
        self.atoms.set_positions(self._x_to_positions(x))

        if self.nsteps < self.max_steps:
            self.nsteps += 1

        forces = self._constrained_forces()
        self._previous_fmax = max_atomic_force(forces)
        self.log(forces)
        self.call_observers()

        if self.converged(forces.ravel()):
            raise ConvergedError
        if self.nsteps >= self.max_steps:
            self._scipy_maxiter_reached = True

    def _compute_ts_step(self, x: np.ndarray) -> TSStepResult:
        if self._ts_step_mode == "dense":
            return self._compute_cached_dense_ts_step(x, log_reuse=False)

        cache_hit = (
            self._ts_cache_x is not None
            and self._ts_cache_step == self.nsteps
            and np.array_equal(self._ts_cache_x, x)
            and self._ts_cache_grad is not None
            and self._ts_cache_hessp is not None
            and self._ts_cache_mf_eigenpair is not None
        )
        basis = self._get_ts_basis()
        if cache_hit:
            gradient = cast(np.ndarray, self._ts_cache_grad)
            hessp = cast(HessianVectorProduct, self._ts_cache_hessp)
            cached_eigenpair = self._ts_cache_mf_eigenpair
        else:
            gradient = self._get_ts_gradient(x)
            steps_since_full = self.nsteps - self._last_full_hessian_step
            has_reusable_hessian = (
                self.hessian is not None
                and self._last_full_hessian_step >= 0
                and (
                    self.hessian_update_freq is None or steps_since_full < self.hessian_update_freq
                )
            )
            use_analytical_hessian = self.hessian_method == "direct" or (
                self.hessian_method in ("auto", "autoselect")
                and _analysis_utils.has_calculator_property(self.atoms.calc, "hessian")
                and not self.freq_analysis.richardson
            )
            if has_reusable_hessian or use_analytical_hessian:
                projected_hessian = symmetrize_hessian(
                    self._refresh_projected_hessian(x, log_reuse=False)
                )

                def _dense_hessp(
                    vec: np.ndarray,
                    _h: np.ndarray = projected_hessian,
                ) -> np.ndarray:
                    return np.asarray(_h @ vec, dtype=float)

                hessp = _dense_hessp
                eigenvalues, eigenvectors = np.linalg.eigh(projected_hessian)
                _tv_idx, mode, eigval = select_transition_mode(
                    eigenvalues,
                    eigenvectors,
                    self._transition_mode,
                )
                cached_eigenpair = (eigval, mode, projected_hessian)
            else:
                hessp = make_atoms_hessp(
                    self.atoms,
                    x,
                    self._x_to_positions,
                    delta=self.hessian_delta,
                    basis=basis,
                )
                cached_eigenpair = _lowest_eigenpair_with_optional_dense(
                    hessp,
                    len(gradient),
                    previous_mode=self._transition_mode,
                    null_basis=basis,
                )
            self._ts_cache_step = self.nsteps
            self._ts_cache_x = x.copy()
            self._ts_cache_grad = gradient
            self._ts_cache_hessp = hessp
            self._ts_cache_mf_eigenpair = cached_eigenpair

        return compute_matrix_free_ts_step(
            gradient=gradient,
            hessp=hessp,
            trust_radius=self.trust_radius,
            previous_mode=self._transition_mode,
            subproblem=self._ts_subproblem,
            null_basis=basis,
            cached_eigenpair=cached_eigenpair,
        )

    def _run_ts_search(self, steps: int | None = None) -> bool:
        x = self._positions_to_x()
        self._previous_energy = float(self.atoms.get_potential_energy())

        logger.debug("Starting %s transition-state search (%s)", self.method, self._ts_step_mode)

        return self._run_projected_ts_loop(
            x0=x,
            compute_step=self._compute_ts_step,
            converged_message=MSG_TS_OPTIMIZATION_CONVERGED,
            steps=steps,
            update_alpha=(self._ts_step_mode == "dense"),
        )

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = 100) -> bool:  # type: ignore[override]
        self.fmax = float(fmax)  # type: ignore[assignment]
        self.max_steps = int(steps + self.nsteps)
        self._last_callback_x = None
        self._scipy_maxiter_reached = False

        x0 = self._positions_to_x()

        if self.nsteps == 0:
            forces = self._constrained_forces()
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

        self._last_callback_x = x0.copy()
        logger.debug(MSG_STARTING_NAMED_OPTIMIZATION, self.method)
        logger.debug(MSG_CONVERGENCE_CRITERION_FMAX, fmax)
        logger.debug(MSG_MAXIMUM_STEPS, steps)

        try:
            options: dict[str, Any] = {"maxiter": steps, "disp": False}
            if self.method in ("trust-krylov", "trust-ncg", "trust-exact"):
                options["gtol"] = 1e-8 / self.alpha
                eff_max_trust = float(self.max_trust_radius)
                eff_init_trust = float(self.trust_radius)
                if eff_init_trust >= eff_max_trust:
                    eff_init_trust = 0.5 * eff_max_trust
                options["initial_trust_radius"] = eff_init_trust
                options["max_trust_radius"] = eff_max_trust
                if self.method == "trust-krylov":
                    options["inexact"] = True
            elif self.method == "Newton-CG":
                options["xtol"] = 1e-12 / self.alpha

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

        forces = self._constrained_forces()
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

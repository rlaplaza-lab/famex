"""Shared batched MLIP evaluation and active-subset FIRE optimization primitives.

Used by MLIP-driven 2D->3D embedding, global conformer search, and differentiable
SE(3) rigid docking. Works across TorchSim-batched, natively batched (AIMNet2),
and serial FAMEX backends.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms

from famex.core.exceptions import CALCULATION_ERRORS, FAMEXError
from famex.optimizers.constants import (
    DEFAULT_BATCH_FIRE_MAX_STEPS,
    DEFAULT_FMAX,
    DEFAULT_UNRESTRAINED_MAX_STEPS,
    FIRE_DEFAULTS,
    max_atomic_force,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    ZERO_NORM_TOL,
    require_int_at_least,
    require_non_negative_float,
    require_non_periodic,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)

_FIRE_NORM_FLOOR = 1e-16
_MAX_CONSECUTIVE_BATCH_FAILURES = 3

BatchEvalFn = Callable[
    [np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]
RetractFn = Callable[[int, np.ndarray, np.ndarray], Any]
RollbackFn = Callable[[int, Any], None]


@dataclass(frozen=True)
class BatchedOptResult:
    """Outcome of a batched multi-trajectory optimization."""

    coords: list[np.ndarray]
    energies: np.ndarray
    max_forces: np.ndarray
    converged: np.ndarray
    steps: np.ndarray
    valid: np.ndarray


def atoms_batch_from_coords(
    template: Atoms,
    coords_batch: Sequence[np.ndarray],
) -> list[Atoms]:
    """Build ``len(coords_batch)`` copies of ``template`` with updated positions."""
    n = len(template)
    out: list[Atoms] = []
    for coords in coords_batch:
        work = template.copy()
        work.set_positions(
            np.asarray(coords, dtype=np.float64).reshape(n, 3), apply_constraint=False
        )
        out.append(work)
    return out


def is_valid_trial(valid: bool, energy: float, pos: np.ndarray) -> bool:
    """Return True when a relaxed trial has valid flag, finite energy, and finite coords."""
    return bool(valid) and math.isfinite(float(energy)) and bool(np.all(np.isfinite(pos)))


def _unpack_eval_entry(
    n_atoms: int,
    raw_energy: Any,
    raw_forces: Any,
    *,
    want_energy: bool,
    want_forces: bool,
) -> tuple[float, np.ndarray, bool]:
    """Validate scalar energy and ``(N, 3)`` forces from a single evaluation."""
    energy = np.nan
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    ok = True
    if want_energy:
        try:
            e_val = float(raw_energy)
            ok = math.isfinite(e_val)
            energy = e_val if ok else np.nan
        except (TypeError, ValueError):
            ok = False
    if want_forces:
        f_arr = np.asarray(raw_forces, dtype=np.float64)
        if f_arr.shape == (n_atoms, 3) and np.all(np.isfinite(f_arr)):
            forces = f_arr.copy()
        else:
            ok = False
    return energy, forces, ok


class BatchedMLIPEvaluator:
    """Backend-agnostic batched energy/force evaluator with automatic serial fallback."""

    def __init__(
        self,
        calculator: Any,
        *,
        allow_batch: bool | None = None,
        chunk_size: int | None = None,
        profiler: Any | None = None,
        shared_calculator: bool = True,
    ) -> None:
        self.chunk_size: int | None = (
            None if chunk_size is None else require_positive_int("chunk_size", chunk_size)
        )
        self.profiler = profiler
        self._shared_calculator = shared_calculator
        if profiler is not None and calculator is not None:
            from famex.optimizers.ase_wrappers import wrap_calc_with_profiler

            calculator = wrap_calc_with_profiler(calculator, profiler)
        self.calculator = calculator
        if calculator is None or allow_batch is False:
            self.supports_batch = False
        else:
            from famex.potentials.torchsim_batch import check_calculator_batch_support

            self.supports_batch = check_calculator_batch_support(calculator)
        self._consecutive_batch_failures = 0

    @classmethod
    def for_images(
        cls,
        images: Sequence[Atoms],
        *,
        enabled: bool | None = None,
        chunk_size: int | None = None,
        profiler: Any | None = None,
    ) -> BatchedMLIPEvaluator:
        """Build a ``BatchedMLIPEvaluator`` sharing one calculator across ``images``."""
        if not images:
            raise ValueError("images must be non-empty")

        from famex.analysis.symmetry import (
            molecular_symmetry_from_calculator,
            unwrap_symmetry_calculator,
        )
        from famex.optimizers.ase_wrappers import (
            profiler_from_calculator,
            unwrap_profiler_calculator,
            wrap_calculator_with_profiler,
        )

        if profiler is not None:
            for img in images:
                wrap_calculator_with_profiler(img, profiler)

        raw_calcs = [unwrap_profiler_calculator(img.calc) for img in images if img.calc is not None]
        calc = raw_calcs[0] if raw_calcs else None
        base_key = (
            (unwrap_symmetry_calculator(calc), molecular_symmetry_from_calculator(calc))
            if calc is not None
            else None
        )
        shared = (
            base_key is not None
            and len(raw_calcs) == len(images)
            and all(
                (unwrap_symmetry_calculator(c), molecular_symmetry_from_calculator(c)) == base_key
                for c in raw_calcs
            )
        )
        effective_profiler = profiler
        if shared and profiler is None:
            if all(img.calc is images[0].calc for img in images):
                calc = images[0].calc
            else:
                first_prof = profiler_from_calculator(images[0].calc)
                if first_prof is not None and all(
                    profiler_from_calculator(img.calc) is first_prof for img in images
                ):
                    effective_profiler = first_prof
        return cls(
            calc,
            allow_batch=(False if not shared else enabled),
            chunk_size=chunk_size,
            profiler=(effective_profiler if shared else profiler),
            shared_calculator=shared,
        )

    def _evaluate_batch_chunks(
        self,
        items: list[Atoms],
        props: list[str],
    ) -> list[dict[str, Any]] | None:
        from famex.potentials.torchsim_batch import evaluate_atoms_batch_properties

        if self.chunk_size is None or len(items) <= self.chunk_size:
            return evaluate_atoms_batch_properties(
                items, self.calculator, properties=props, supports_batch=True
            )
        entries: list[dict[str, Any]] = []
        for start in range(0, len(items), self.chunk_size):
            chunk_entries = evaluate_atoms_batch_properties(
                items[start : start + self.chunk_size],
                self.calculator,
                properties=props,
                supports_batch=True,
            )
            if chunk_entries is None:
                return None
            entries.extend(chunk_entries)
        return entries

    def _serial_target(
        self, atoms: Atoms, *, always_copy: bool, prefer_atoms_calc: bool = False
    ) -> Atoms:
        calc = (
            self.calculator
            if (
                self.calculator is not None
                and (atoms.calc is None or (not prefer_atoms_calc and self._shared_calculator))
            )
            else atoms.calc
        )
        if self.profiler is not None and calc is not None:
            from famex.optimizers.ase_wrappers import wrap_calc_with_profiler

            calc = wrap_calc_with_profiler(calc, self.profiler)
        if always_copy or calc is not atoms.calc:
            target: Atoms = atoms.copy()
            target.calc = calc
            return target
        return atoms

    def _evaluate_serial_one(
        self,
        atoms: Atoms,
        *,
        want_energy: bool,
        want_forces: bool,
    ) -> tuple[float, np.ndarray, bool]:
        work = self._serial_target(atoms, always_copy=True)
        try:
            raw_f = work.get_forces() if want_forces else None
            raw_e = work.get_potential_energy() if want_energy else None
        except FAMEXError:
            raise
        except CALCULATION_ERRORS as exc:
            logger.debug("Serial MLIP evaluation failed: %s", exc)
            return np.nan, np.zeros((len(work), 3), dtype=np.float64), False
        return _unpack_eval_entry(
            len(work), raw_e, raw_f, want_energy=want_energy, want_forces=want_forces
        )

    def evaluate(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: Sequence[str] = ("energy", "forces"),
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        """Return ``(energies, forces_list, valid_mask)`` isolating per-trial failures."""
        items = list(atoms_list)
        n = len(items)
        if n == 0:
            return np.empty(0, dtype=np.float64), [], np.empty(0, dtype=bool)
        for atoms in items:
            require_non_periodic(atoms, context="BatchedMLIPEvaluator")

        props = list(properties)
        want_e, want_f = "energy" in props, "forces" in props
        energies = np.full(n, np.nan, dtype=np.float64)
        forces_list = [np.zeros((len(a), 3), dtype=np.float64) for a in items]
        valid = np.zeros(n, dtype=bool)

        batch_failed = False
        if self.supports_batch:
            entries = self._evaluate_batch_chunks(items, props)
            if entries is not None:
                self._consecutive_batch_failures = 0
                for idx, (atoms, entry) in enumerate(zip(items, entries, strict=True)):
                    e_i, f_i, ok_i = _unpack_eval_entry(
                        len(atoms),
                        entry.get("energy"),
                        entry.get("forces"),
                        want_energy=want_e,
                        want_forces=want_f,
                    )
                    energies[idx], forces_list[idx], valid[idx] = e_i, f_i, ok_i
                return energies, forces_list, valid
            batch_failed = True

        for idx, atoms in enumerate(items):
            e_i, f_i, ok_i = self._evaluate_serial_one(
                atoms, want_energy=want_e, want_forces=want_f
            )
            energies[idx], forces_list[idx], valid[idx] = e_i, f_i, ok_i
        if batch_failed and bool(np.any(valid)):
            self._consecutive_batch_failures += 1
            if n == 1 or self._consecutive_batch_failures >= _MAX_CONSECUTIVE_BATCH_FAILURES:
                self.supports_batch = False
        return energies, forces_list, valid

    def evaluate_strict(
        self,
        atoms_list: Sequence[Atoms],
        *,
        properties: Sequence[str] = ("energy", "forces"),
        allow_batch: bool = True,
    ) -> tuple[list[float], list[np.ndarray]]:
        """Evaluate ``atoms_list`` strictly, latching serial fallback and raising on invalid data."""
        items = list(atoms_list)
        if not items:
            return [], []
        for atoms in items:
            require_non_periodic(atoms, context="BatchedMLIPEvaluator")

        props = list(properties)
        want_e, want_f = "energy" in props, "forces" in props
        use_batch = self.supports_batch and allow_batch

        if use_batch:
            entries = self._evaluate_batch_chunks(items, props)
            if entries is not None:
                energies_out: list[float] = []
                forces_out: list[np.ndarray] = []
                for idx, (atoms, entry) in enumerate(zip(items, entries, strict=True)):
                    e_i, f_i, ok_i = _unpack_eval_entry(
                        len(atoms),
                        entry.get("energy"),
                        entry.get("forces"),
                        want_energy=want_e,
                        want_forces=want_f,
                    )
                    if not ok_i:
                        raise RuntimeError(
                            f"Batch evaluation returned invalid or non-finite results at index {idx}"
                        )
                    energies_out.append(e_i)
                    forces_out.append(f_i)
                return energies_out, forces_out
            self.supports_batch = False

        energies_serial: list[float] = []
        forces_serial: list[np.ndarray] = []
        for idx, atoms in enumerate(items):
            target = self._serial_target(atoms, always_copy=False, prefer_atoms_calc=True)
            raw_f = target.get_forces() if want_f else None
            raw_e = target.get_potential_energy() if want_e else None
            e_i, f_i, ok_i = _unpack_eval_entry(
                len(target), raw_e, raw_f, want_energy=want_e, want_forces=want_f
            )
            if not ok_i:
                raise RuntimeError(
                    f"Calculator returned invalid or non-finite results at index {idx}"
                )
            energies_serial.append(e_i)
            forces_serial.append(f_i)
        return energies_serial, forces_serial

    def evaluate_forces(
        self,
        atoms_list: Sequence[Atoms],
        *,
        allow_batch: bool = True,
    ) -> list[np.ndarray]:
        """Strictly evaluate forces for ``atoms_list``, raising on invalid or non-finite results."""
        _, forces_list = self.evaluate_strict(
            atoms_list, properties=("forces",), allow_batch=allow_batch
        )
        return forces_list


def validate_fire_params(
    *,
    dt: float,
    max_step: float,
    dtmax: float,
    dtmin: float,
    nmin: int,
    finc: float,
    fdec: float,
    astart: float,
    fa: float,
) -> tuple[float, float, float, float, int, float, float, float, float]:
    """Validate and return canonical FIRE hyperparameters."""
    dt_v = require_positive_float("dt", dt)
    max_step_v = require_positive_float("maxstep", max_step)
    dtmax_v = require_positive_float("dtmax", dtmax)
    if dt_v > dtmax_v:
        raise ValueError(f"dt ({dt_v}) must not exceed dtmax ({dtmax_v})")
    dtmin_v = require_positive_float("dtmin", dtmin)
    if dtmin_v > dt_v:
        raise ValueError(f"dtmin ({dtmin_v}) must not exceed dt ({dt_v})")
    nmin_v = require_int_at_least("nmin", nmin, 0)
    finc_v = require_positive_float("finc", finc)
    fdec_v = require_positive_float("fdec", fdec)
    if fdec_v > 1.0 or finc_v < 1.0:
        raise ValueError(
            f"FIRE step factors must satisfy fdec <= 1 <= finc, got fdec={fdec_v}, finc={finc_v}"
        )
    astart_v = require_non_negative_float("astart", astart)
    fa_v = require_non_negative_float("fa", fa)
    if astart_v > 1.0 or fa_v > 1.0:
        raise ValueError(
            f"FIRE mixing parameters must satisfy <= 1.0, got astart={astart_v}, fa={fa_v}"
        )
    return dt_v, max_step_v, dtmax_v, dtmin_v, nmin_v, finc_v, fdec_v, astart_v, fa_v


def _row_max_norm(arr: np.ndarray, *, atom_ndim: int | None) -> np.ndarray:
    """Per-trajectory max norm: per-atom Euclidean norm if ``atom_ndim`` else L-inf."""
    if arr.shape[1] == 0:
        return np.zeros(arr.shape[0], dtype=np.float64)
    if atom_ndim is not None:
        return np.asarray(
            np.max(np.linalg.norm(arr.reshape(arr.shape[0], -1, atom_ndim), axis=2), axis=1),
            dtype=np.float64,
        )
    return np.asarray(np.max(np.abs(arr), axis=1), dtype=np.float64)


def fire_step_batch(
    f_cur: np.ndarray,
    v_cur: np.ndarray,
    v_initialized: np.ndarray,
    dt_cur: np.ndarray,
    alpha_cur: np.ndarray,
    npos_cur: np.ndarray,
    *,
    max_step: float,
    dtmax: float,
    dtmin: float,
    nmin: int,
    finc: float,
    fdec: float,
    astart: float,
    fa: float,
    atom_ndim: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one vectorized FIRE velocity update and capped displacement.

    Uses size-consistent per-atom maxstep capping (``max_i ||dr_i|| <= max_step``
    for 3D atoms when ``atom_ndim`` is set, or ``L_inf`` for non-3D DOFs,
    matching LBFGS/BFGS/RFO rather than ASE FIRE's global 2-norm) and rescales
    velocity by the same factor on clip.
    """
    init_mask = v_initialized
    vf = np.einsum("ij,ij->i", f_cur, v_cur)
    pos_mask = init_mask & (vf > 0.0)
    neg_mask = init_mask & ~pos_mask
    if np.any(pos_mask):
        f_pos, v_pos = f_cur[pos_mask], v_cur[pos_mask]
        f_norm = np.linalg.norm(f_pos, axis=1, keepdims=True)
        v_norm = np.linalg.norm(v_pos, axis=1, keepdims=True)
        can_mix = (f_norm > _FIRE_NORM_FLOOR) & (v_norm > _FIRE_NORM_FLOOR)
        f_hat = np.where(can_mix, f_pos / np.maximum(f_norm, _FIRE_NORM_FLOOR), 0.0)
        a_pos = alpha_cur[pos_mask][:, None]
        v_cur[pos_mask] = np.where(can_mix, (1.0 - a_pos) * v_pos + a_pos * v_norm * f_hat, v_pos)
        accel = pos_mask & (npos_cur > nmin)
        dt_cur[accel] = np.minimum(dt_cur[accel] * finc, dtmax)
        alpha_cur[accel] *= fa
        npos_cur[pos_mask] += 1
    if np.any(neg_mask):
        v_cur[neg_mask] = 0.0
        dt_cur[neg_mask] = np.maximum(dt_cur[neg_mask] * fdec, dtmin)
        alpha_cur[neg_mask] = astart
        npos_cur[neg_mask] = 0
    v_initialized[:] = True

    v_next = v_cur + dt_cur[:, None] * f_cur
    disp = dt_cur[:, None] * v_next
    row_max = _row_max_norm(disp, atom_ndim=atom_ndim)
    scale = np.where(row_max > max_step, max_step / np.maximum(row_max, ZERO_NORM_TOL), 1.0)
    disp = np.asarray(disp * scale[:, None], dtype=np.float64)
    v_next = np.asarray(v_next * scale[:, None], dtype=np.float64)
    return v_next, disp


def run_batched_fire(
    initial_coords: Sequence[np.ndarray],
    evaluate_fn: BatchEvalFn,
    *,
    fmax: float = DEFAULT_FMAX,
    max_steps: int = DEFAULT_BATCH_FIRE_MAX_STEPS,
    max_step: float = float(FIRE_DEFAULTS["maxstep"]),
    dt: float = float(FIRE_DEFAULTS["dt"]),
    dtmax: float = float(FIRE_DEFAULTS["dtmax"]),
    dtmin: float = float(FIRE_DEFAULTS["dtmin"]),
    nmin: int = int(FIRE_DEFAULTS["nmin"]),
    finc: float = float(FIRE_DEFAULTS["finc"]),
    fdec: float = float(FIRE_DEFAULTS["fdec"]),
    astart: float = float(FIRE_DEFAULTS["astart"]),
    fa: float = float(FIRE_DEFAULTS["fa"]),
    per_atom_3d: bool = True,
    atom_ndim: int | None = None,
    retract_fn: RetractFn | None = None,
    rollback_fn: RollbackFn | None = None,
    on_step: Callable[[int], None] | None = None,
    max_step_retries: int = 3,
) -> BatchedOptResult:
    """Minimize ``B`` independent trajectories with active-subset-compressed FIRE."""
    fmax = require_positive_float("fmax", fmax)
    max_steps = require_int_at_least("max_steps", max_steps, 0)
    max_step_retries = require_int_at_least("max_step_retries", max_step_retries, 0)
    dt, max_step, dtmax, dtmin, nmin, finc, fdec, astart, fa = validate_fire_params(
        dt=dt,
        max_step=max_step,
        dtmax=dtmax,
        dtmin=dtmin,
        nmin=nmin,
        finc=finc,
        fdec=fdec,
        astart=astart,
        fa=fa,
    )

    n_traj = len(initial_coords)
    if n_traj == 0:
        return BatchedOptResult(
            coords=[],
            energies=np.empty(0, dtype=np.float64),
            max_forces=np.empty(0, dtype=np.float64),
            converged=np.empty(0, dtype=bool),
            steps=np.empty(0, dtype=np.int64),
            valid=np.empty(0, dtype=bool),
        )

    orig_shape = tuple(np.asarray(initial_coords[0], dtype=np.float64).shape)
    resolved_atom_ndim: int | None
    if atom_ndim is not None:
        ndim_int = require_int_at_least("atom_ndim", atom_ndim, 1)
        total_dof = int(np.prod(orig_shape))
        if total_dof % ndim_int != 0:
            raise ValueError(
                f"Coordinate size {total_dof} is not divisible by atom_ndim={ndim_int}"
            )
        resolved_atom_ndim = ndim_int
    elif per_atom_3d:
        if len(orig_shape) < 2 or orig_shape[-1] != 3:
            raise ValueError(
                f"per_atom_3d=True requires coordinate shape (..., 3), got {orig_shape}"
            )
        resolved_atom_ndim = 3
    else:
        resolved_atom_ndim = None

    x = np.stack([np.asarray(c, dtype=np.float64).reshape(-1) for c in initial_coords], axis=0)
    v = np.zeros_like(x)
    v_init = np.zeros(n_traj, dtype=bool)
    forces_all = np.zeros_like(x)
    dt_arr = np.full(n_traj, dt, dtype=np.float64)
    alpha_arr = np.full(n_traj, astart, dtype=np.float64)
    n_pos_arr = np.zeros(n_traj, dtype=np.int64)
    energies = np.full(n_traj, np.nan, dtype=np.float64)
    max_forces = np.full(n_traj, np.inf, dtype=np.float64)
    converged = np.zeros(n_traj, dtype=bool)
    steps_taken = np.zeros(n_traj, dtype=np.int64)
    consecutive_failures = np.zeros(n_traj, dtype=np.int64)
    valid = np.all(np.isfinite(x), axis=1)

    def _eval_and_record(
        act: np.ndarray,
        *,
        x_prev: np.ndarray | None = None,
        retract_snapshots: dict[int, Any] | None = None,
    ) -> np.ndarray:
        e_act, f_act, ok_act = evaluate_fn(act, x[act])
        e_act = np.asarray(e_act, dtype=np.float64).reshape(act.size)
        f_act = np.asarray(f_act, dtype=np.float64).reshape(act.size, x.shape[1])
        ok_act = (
            np.asarray(ok_act, dtype=bool).reshape(act.size)
            & np.isfinite(e_act)
            & np.all(np.isfinite(f_act), axis=1)
        )
        good = act[ok_act]
        if good.size > 0:
            consecutive_failures[good] = 0
            if x_prev is not None:
                steps_taken[good] += 1
            energies[good], forces_all[good] = e_act[ok_act], f_act[ok_act]
            f_norms = _row_max_norm(forces_all[good], atom_ndim=resolved_atom_ndim)
            max_forces[good], converged[good] = f_norms, f_norms < fmax

        bad_local = np.flatnonzero(~ok_act)
        if x_prev is None:
            valid[act[bad_local]] = False
        else:
            for local_i in bad_local:
                t_idx = int(act[local_i])
                x[t_idx] = x_prev[local_i]
                if rollback_fn is not None and retract_snapshots and t_idx in retract_snapshots:
                    rollback_fn(t_idx, retract_snapshots[t_idx])
                if max_step_retries > 0 and consecutive_failures[t_idx] < max_step_retries:
                    consecutive_failures[t_idx] += 1
                    v[t_idx], v_init[t_idx] = 0.0, False
                    dt_arr[t_idx] = max(dt_arr[t_idx] * fdec, dtmin)
                    alpha_arr[t_idx], n_pos_arr[t_idx] = astart, 0
                else:
                    valid[t_idx] = False
        return np.flatnonzero(valid & ~converged)

    active = np.flatnonzero(valid)
    if active.size > 0:
        active = _eval_and_record(active)

    for _step in range(max_steps):
        if active.size == 0:
            break
        v_cur, v_init_cur = v[active], v_init[active]
        dt_cur, alpha_cur, npos_cur = dt_arr[active], alpha_arr[active], n_pos_arr[active]
        v_next, disp = fire_step_batch(
            forces_all[active],
            v_cur,
            v_init_cur,
            dt_cur,
            alpha_cur,
            npos_cur,
            max_step=max_step,
            dtmax=dtmax,
            dtmin=dtmin,
            nmin=nmin,
            finc=finc,
            fdec=fdec,
            astart=astart,
            fa=fa,
            atom_ndim=resolved_atom_ndim,
        )
        x_prev = x[active].copy()
        x_next = x_prev + disp
        retract_snapshots: dict[int, Any] | None = (
            {
                int(t): s
                for i, t in enumerate(active)
                if (s := retract_fn(int(t), x_next[i], v_next[i])) is not None
            }
            if retract_fn is not None
            else None
        )

        v[active], v_init[active] = v_next, v_init_cur
        dt_arr[active], alpha_arr[active], n_pos_arr[active] = dt_cur, alpha_cur, npos_cur
        x[active] = x_next
        active = _eval_and_record(active, x_prev=x_prev, retract_snapshots=retract_snapshots)
        if on_step is not None:
            on_step(_step + 1)

    return BatchedOptResult(
        coords=[x[i].reshape(orig_shape).copy() for i in range(n_traj)],
        energies=energies,
        max_forces=max_forces,
        converged=converged,
        steps=steps_taken,
        valid=valid,
    )


def relax_batch_unrestrained(
    atoms_list: Sequence[Atoms],
    calculator: Any,
    *,
    fmax: float = DEFAULT_FMAX,
    max_steps: int = DEFAULT_UNRESTRAINED_MAX_STEPS,
    max_step: float = float(FIRE_DEFAULTS["maxstep"]),
    evaluator: BatchedMLIPEvaluator | None = None,
    steps_out: list[int] | None = None,
) -> tuple[list[Atoms], np.ndarray, np.ndarray, np.ndarray]:
    """Relax independent ``Atoms`` structures using TorchSim L-BFGS or BatchedFIRE."""
    items = [a.copy() for a in atoms_list]
    if not items:
        return [], np.empty(0, dtype=np.float64), np.empty(0, dtype=bool), np.empty(0, dtype=bool)

    fmax = require_positive_float("fmax", fmax)
    max_steps = require_int_at_least("max_steps", max_steps, 0)
    max_step = require_positive_float("max_step", max_step)
    ev = evaluator if evaluator is not None else BatchedMLIPEvaluator(calculator)

    if ev.supports_batch and not any(a.constraints for a in items):
        from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

        lbfgs_results: list[dict[str, Any]] = []
        batched = try_optimize_independent_lbfgs(
            ev.calculator,
            items,
            fmax=fmax,
            max_steps=max_steps,
            max_step=max_step,
            out_results=lbfgs_results,
        )
        if batched is not None:
            opt_atoms, _conv_flags, lbfgs_steps = batched
            if len(lbfgs_results) == len(opt_atoms):
                unpacked = [
                    _unpack_eval_entry(
                        len(a), r.get("energy"), r.get("forces"), want_energy=True, want_forces=True
                    )
                    for a, r in zip(opt_atoms, lbfgs_results, strict=True)
                ]
                energies = np.asarray([u[0] for u in unpacked], dtype=np.float64)
                forces_list = [u[1] for u in unpacked]
                valid = np.asarray([u[2] for u in unpacked], dtype=bool)
            else:
                energies, forces_list, valid = ev.evaluate(
                    opt_atoms, properties=("energy", "forces")
                )
            conv_arr = np.array(
                [
                    bool(valid[idx]) and max_atomic_force(f_arr) < fmax
                    for idx, f_arr in enumerate(forces_list)
                ],
                dtype=bool,
            )
            if steps_out is not None:
                steps_out.extend(int(s) for s in lbfgs_steps)
            return list(opt_atoms), energies, conv_arr, valid

    from famex.constraints import apply_holonomic_force_constraints

    has_constraints = any(bool(a.constraints) for a in items)
    if has_constraints:
        for atoms_i in items:
            if atoms_i.constraints:
                atoms_i.set_positions(atoms_i.get_positions(), apply_constraint=True)
    init_coords = [np.asarray(a.get_positions(), dtype=np.float64) for a in items]

    def _eval(
        active_idx: np.ndarray, x_active: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch_atoms: list[Atoms] = []
        for row_i, traj_i in enumerate(active_idx):
            work = items[int(traj_i)]
            work.set_positions(x_active[row_i].reshape(-1, 3), apply_constraint=False)
            batch_atoms.append(work)
        e_arr, f_list, ok_arr = ev.evaluate(batch_atoms, properties=("energy", "forces"))
        if has_constraints:
            for row_i, work in enumerate(batch_atoms):
                if ok_arr[row_i] and len(work.constraints) > 1:
                    apply_holonomic_force_constraints(work, f_list[row_i])
        return e_arr, np.stack([f.reshape(-1) for f in f_list], axis=0), ok_arr

    def _retract(traj_i: int, x_row: np.ndarray, _v_row: np.ndarray) -> None:
        work = items[traj_i]
        if work.constraints:
            work.set_positions(x_row.reshape(-1, 3))
            x_row[:] = work.get_positions().reshape(-1)

    res = run_batched_fire(
        init_coords,
        _eval,
        fmax=fmax,
        max_steps=max_steps,
        max_step=max_step,
        per_atom_3d=True,
        retract_fn=_retract if has_constraints else None,
    )
    for idx, atoms_i in enumerate(items):
        atoms_i.set_positions(res.coords[idx])
    if steps_out is not None:
        steps_out.extend(int(s) for s in res.steps)
    return items, res.energies, res.converged, res.valid


__all__ = [
    "BatchEvalFn",
    "BatchedMLIPEvaluator",
    "atoms_batch_from_coords",
    "fire_step_batch",
    "is_valid_trial",
    "relax_batch_unrestrained",
    "run_batched_fire",
    "validate_fire_params",
]

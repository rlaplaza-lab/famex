"""Numerical Hessian calculation via force- and energy-based finite differences."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from typing import Any, cast

import numpy as np
from ase import Atoms
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from famex.analysis.physics_constants import (
    ADAPTIVE_FD_DELTA_RANGE,
    DEFAULT_ADAPTIVE_FD_MAX_ITER,
    DEFAULT_FD_HESSIAN_DELTA,
    DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
    DEFAULT_TARGET_FORCE_NOISE,
    ENERGY_FD_MAX_ATOMS,
    RICHARDSON_DELTA_RTOL,
)
from famex.analysis.symmetry import (
    build_symmetry_displacement_set,
    evaluate_symmetry_reduced_hessian,
    finalize_assembled_hessian,
    unwrap_symmetry_calculator,
)
from famex.analysis.utils import (
    COORD_NAMES,
    CalculatorProtocol,
    CopyableCalculator,
    displaced_atoms,
    unconstrained_atoms_copy,
    validate_adaptive_delta_params,
    validate_indices,
)
from famex.core.exceptions import CALCULATION_ERRORS
from famex.optimizers.batched_opt import BatchedMLIPEvaluator
from famex.potentials.torchsim_batch import check_calculator_batch_support
from famex.utils.hessian_ops import max_hessian_asymmetry
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_finite_positions,
    require_non_empty_molecular_atoms,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)

# Stencil table mapping method name to (order, ((step_mult, weight), ...), denominator).
_FD_STENCILS: dict[str, tuple[int, tuple[tuple[int, float], ...], float]] = {
    "forward": (1, ((1, 1.0), (0, -1.0)), 1.0),
    "central": (2, ((1, 1.0), (-1, -1.0)), 2.0),
    "5point": (4, ((-2, 1.0), (-1, -8.0), (1, 8.0), (2, -1.0)), 12.0),
    "7point": (6, ((-3, -1.0), (-2, 9.0), (-1, -45.0), (1, 45.0), (2, -9.0), (3, 1.0)), 60.0),
}

RICHARDSON_ORDERS: dict[str, int] = {name: spec[0] for name, spec in _FD_STENCILS.items()}


class _DeterministicForceError(RuntimeError):
    """Non-transient force failure (NaN/Inf or ValueError) that must not be retried."""


def richardson_error(
    coarse: NDArray[np.float64],
    fine: NDArray[np.float64],
    ratio: float,
    order: int,
) -> NDArray[np.float64]:
    """Return Richardson error estimate ``(coarse - fine) / (r^p - 1)``."""
    return np.asarray((coarse - fine) / (float(ratio) ** int(order) - 1.0), dtype=np.float64)


def rms_error(err: NDArray[np.float64]) -> float:
    """Return root-mean-square magnitude of ``err``."""
    return float(np.sqrt(np.mean(err * err)))


def _richardson_extrapolate(
    coarse: NDArray[np.float64],
    fine: NDArray[np.float64],
    ratio: float,
    order: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(extrapolated, err)`` where ``err = (coarse - fine) / (r^p - 1)``."""
    err = richardson_error(coarse, fine, ratio, order)
    return np.asarray(fine - err, dtype=np.float64), err


_LARGE_DELTA_DIST_RATIO = 0.1
_SMALL_DELTA_WARN_THRESHOLD = 1e-5
_ENERGY_FD_PROGRESS_INTERVAL = 10
_DEFAULT_FD_MAX_RETRIES = 3


def is_valid_richardson_delta2(delta: float, delta2: float) -> bool:
    """Return True when ``0 < delta2 < delta`` outside ``RICHARDSON_DELTA_RTOL``."""
    return 0.0 < delta2 < delta and not bool(
        np.isclose(delta2, delta, rtol=RICHARDSON_DELTA_RTOL, atol=0.0)
    )


def validate_richardson_delta2(delta: float, delta2: float) -> float:
    """Validate and return Richardson ``delta2`` satisfying ``0 < delta2 < delta``."""
    validated = require_positive_float("delta2", delta2)
    if not is_valid_richardson_delta2(delta, validated):
        raise ValueError(
            f"Richardson requires 0 < delta2 < delta; got delta={delta}, delta2={validated}"
        )
    return validated


class HessianCalculator:
    """Numerical Hessian calculation using force finite differences.

    Supports ``forward`` (2-point), ``central`` (3-point), ``5point`` (4th order),
    and ``7point`` (6th order) stencils, optional Richardson extrapolation,
    adaptive delta selection, batch FD, and symmetry-reduced FD.
    """

    def __init__(
        self,
        atoms: Atoms,
        calculator: CalculatorProtocol,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        method: str = "central",
        richardson: bool = False,
        delta2: float | None = None,
        indices: list[int] | None = None,
        verbose: int = 1,
        adaptive_delta: bool = False,
        delta_range: tuple[float, float] = ADAPTIVE_FD_DELTA_RANGE,
        target_noise: float = DEFAULT_TARGET_FORCE_NOISE,
        max_iterations: int = DEFAULT_ADAPTIVE_FD_MAX_ITER,
        n_workers: int | None = None,
        _skip_delta_check: bool = False,
        _finalize: bool = True,
    ) -> None:
        require_non_empty_molecular_atoms(atoms, "HessianCalculator")
        delta = require_positive_float("delta", delta)
        if adaptive_delta:
            validate_adaptive_delta_params(delta_range, target_noise, max_iterations)

        self.indices = validate_indices(atoms, indices)
        self.atoms = atoms.copy()
        self.calculator = calculator
        self.atoms.calc = calculator

        self.delta = float(delta)
        self.richardson = richardson
        self.delta2 = delta2
        self.verbose = verbose
        self.adaptive_delta = adaptive_delta
        self.delta_range = delta_range
        self.target_noise = target_noise
        self.max_iterations = max_iterations

        self.n_workers = (
            require_positive_int("n_workers", n_workers) if n_workers is not None else None
        )
        self._in_parallel_execution: bool | None = None
        self._worker_local: threading.local | None = None
        self._raw_calculator: Any | None = None
        self.last_raw_asymmetry: float | None = None
        self.last_estimated_noise: float | None = None
        self._reference_forces: np.ndarray | None = None
        self.max_retries = _DEFAULT_FD_MAX_RETRIES
        self._finalize = bool(_finalize)

        if not adaptive_delta and not _skip_delta_check:
            if len(self.indices) >= 1 and len(atoms) > 1:
                all_pos = np.asarray(atoms.positions, dtype=np.float64)
                require_finite_positions(all_pos, "HessianCalculator positions")
                dists, _ = cKDTree(all_pos).query(all_pos[self.indices], k=2)
                min_distance = float(np.min(np.asarray(dists, dtype=float)[:, 1]))
                if delta > _LARGE_DELTA_DIST_RATIO * min_distance:
                    logger.warning(
                        "delta (%.4f Å) is large compared to minimum interatomic distance (%.4f Å). "
                        "Consider using delta < %.4f Å",
                        delta,
                        min_distance,
                        _LARGE_DELTA_DIST_RATIO * min_distance,
                    )
            if delta < _SMALL_DELTA_WARN_THRESHOLD:
                logger.warning(
                    "delta (%.4f Å) is very small. Numerical precision may be limited.", delta
                )

        if method not in _FD_STENCILS:
            raise ValueError(
                f"Unknown finite difference method: {method}. "
                "Use 'forward', 'central', '5point', or '7point'."
            )
        self.method = method
        self._stencil_order, self._stencil_terms, self._stencil_denom = _FD_STENCILS[method]

        if self.richardson:
            if method == "forward":
                raise ValueError(
                    "Richardson extrapolation currently supported only for 'central', '5point', or '7point' methods."
                )
            self.delta2 = validate_richardson_delta2(
                self.delta, self.delta / 2.0 if self.delta2 is None else self.delta2
            )
        elif delta2 is not None:
            logger.warning("delta2 provided but richardson=False. delta2 will be ignored.")

    def _finalize_raw_hessian(
        self,
        raw_h: NDArray[np.float64],
        *,
        fine_h: NDArray[np.float64] | None = None,
        ratio: float | None = None,
        estimated_noise: float | None = None,
    ) -> NDArray[np.float64]:
        if fine_h is not None:
            if ratio is None:
                raise ValueError("ratio is required when fine_h is provided")
            raw_h, err = _richardson_extrapolate(raw_h, fine_h, ratio, self._stencil_order)
            self.last_estimated_noise = rms_error(err)
        elif estimated_noise is not None:
            self.last_estimated_noise = estimated_noise
        self.last_raw_asymmetry = max_hessian_asymmetry(raw_h)
        if not self._finalize:
            return raw_h
        return finalize_assembled_hessian(
            self.atoms, raw_h, calculator=self.calculator, indices=self.indices
        )

    def calculate_numerical_hessian(self, *, allow_batch: bool = True) -> np.ndarray:
        """Calculate the symmetrized Cartesian Hessian matrix using finite differences."""
        self.last_raw_asymmetry = None
        self.last_estimated_noise = None
        if not self.adaptive_delta:
            if allow_batch and check_calculator_batch_support(
                unwrap_symmetry_calculator(self.calculator)
            ):
                return self.calculate_batch_hessian()
            if self.method == "central":
                symmetry_hessian = self._try_symmetry_reduced_hessian(
                    batch=False, richardson=self.richardson
                )
                if symmetry_hessian is not None:
                    return symmetry_hessian

        self._reference_forces = None
        if self.adaptive_delta:
            return self._calculate_hessian_adaptive(allow_batch=allow_batch)
        return self._calculate_hessian_fixed()

    def _batch_stencil_raw_hessians(
        self,
        deltas: Sequence[float],
        raw_calculator: Any,
        *,
        precomputed_ref: NDArray[np.float64] | None = None,
    ) -> list[NDArray[np.float64]]:
        """Evaluate raw FD Hessians at one or more ``deltas`` in one deduplicated batch pass."""
        nonzero_terms = [(mult, weight) for mult, weight in self._stencil_terms if mult != 0]
        zero_weight = sum(weight for mult, weight in self._stencil_terms if mult == 0)

        offset_map = {
            f"{float(mult * delta):.12g}": float(mult * delta)
            for delta in deltas
            for mult, _ in nonzero_terms
        }
        slot_of = {key: idx for idx, key in enumerate(offset_map)}
        unique_offsets = list(offset_map.values())
        delta_term_slots = [
            [slot_of[f"{float(mult * delta):.12g}"] for mult, _ in nonzero_terms]
            for delta in deltas
        ]

        displaced = [
            displaced_atoms(self.atoms, atom_idx, direction, disp)
            for atom_idx in self.indices
            for direction in range(3)
            for disp in unique_offsets
        ]
        need_ref_eval = zero_weight != 0.0 and precomputed_ref is None
        batch_inputs = (
            [unconstrained_atoms_copy(self.atoms), *displaced] if need_ref_eval else displaced
        )
        forces_all = BatchedMLIPEvaluator(
            raw_calculator,
            allow_batch=True,
            chunk_size=DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
        ).evaluate_forces(batch_inputs)
        selected = np.asarray(self.indices, dtype=np.intp)
        if need_ref_eval:
            forces_ref: NDArray[np.float64] | None = forces_all[0][selected].ravel()
            disp_forces = forces_all[1:]
        elif zero_weight != 0.0:
            forces_ref, disp_forces = precomputed_ref, forces_all
        else:
            forces_ref, disp_forces = None, forces_all

        n_coords = 3 * len(self.indices)
        weights = np.asarray([w for _, w in nonzero_terms], dtype=np.float64)
        stacked = np.stack([f[selected] for f in disp_forces], axis=0).reshape(
            n_coords, len(unique_offsets), n_coords
        )
        return [
            np.asarray(
                (
                    -(
                        np.tensordot(stacked[:, slots, :], weights, axes=([1], [0]))
                        + (
                            zero_weight * forces_ref[np.newaxis, :]
                            if forces_ref is not None
                            else 0.0
                        )
                    )
                    / (self._stencil_denom * delta)
                ).T.copy(),
                dtype=np.float64,
            )
            for delta, slots in zip(deltas, delta_term_slots, strict=True)
        ]

    def _symmetry_reduced_pair(
        self, fine_delta: float, *, batch: bool, log_label: str | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        disp_coarse = build_symmetry_displacement_set(
            self.atoms, delta=self.delta, calculator=self.calculator, indices=list(self.indices)
        )
        if disp_coarse is None or (disp_fine := disp_coarse.at_step(fine_delta)) is None:
            return None
        pair = []
        for disp in (disp_coarse, disp_fine):
            if log_label:
                logger.info("%s: %d unique ± displacements", log_label, int(disp.n))
            pair.append(
                evaluate_symmetry_reduced_hessian(
                    self.atoms, disp, calculator=self.calculator, batch=batch, finalize=False
                )
            )
        return pair[0], pair[1]

    def calculate_richardson_pair(
        self,
        fine_delta: float,
        *,
        allow_batch: bool = True,
        forces_ref: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute raw ``(coarse, fine)`` Hessians sharing overlapping FD displacements."""
        raw_calculator = unwrap_symmetry_calculator(self.calculator)
        use_batch = allow_batch and check_calculator_batch_support(raw_calculator)
        if self.method == "central":
            sym_pair = self._symmetry_reduced_pair(fine_delta, batch=use_batch)
            if sym_pair is not None:
                return sym_pair
        if use_batch:
            coarse_h, fine_h = self._batch_stencil_raw_hessians(
                (self.delta, fine_delta), raw_calculator, precomputed_ref=forces_ref
            )
            return coarse_h, fine_h

        if self.method == "forward":
            self._reference_forces = forces_ref
            ref = self._get_reference_forces()
        else:
            ref = None

        n_coords = 3 * len(self.indices)
        coarse_h = np.zeros((n_coords, n_coords), dtype=np.float64)
        fine_h = np.zeros((n_coords, n_coords), dtype=np.float64)
        prev_parallel = self._in_parallel_execution
        self._in_parallel_execution = False
        try:
            for idx_pos, atom_idx in enumerate(self.indices):
                for direction in range(3):
                    col = 3 * idx_pos + direction
                    col_cache: dict[tuple[int, int, str], np.ndarray] = {}
                    coarse_h[:, col] = self._compute_derivative_at_delta(
                        atom_idx, direction, self.delta, ref, cache=col_cache
                    )
                    fine_h[:, col] = self._compute_derivative_at_delta(
                        atom_idx, direction, fine_delta, ref, cache=col_cache
                    )
        finally:
            self._in_parallel_execution = prev_parallel
        return coarse_h, fine_h

    def calculate_batch_hessian(self) -> np.ndarray:
        """Calculate a finite-difference Hessian using batch force evaluation."""
        raw_calculator = unwrap_symmetry_calculator(self.calculator)
        if not check_calculator_batch_support(raw_calculator):
            raise RuntimeError("Calculator does not support batch evaluation")
        if self.adaptive_delta:
            logger.warning(
                "calculate_batch_hessian() uses fixed-delta %s differences "
                "(ignoring adaptive_delta=True).",
                self.method,
            )

        self.last_raw_asymmetry = None
        self.last_estimated_noise = None
        logger.info("Using batch evaluation for Hessian calculation...")

        if self.method == "central":
            sym_hessian = self._try_symmetry_reduced_hessian(
                batch=True,
                richardson=self.richardson,
                label="Symmetry-reduced batch FD Hessian",
            )
            if sym_hessian is not None:
                return sym_hessian

        if self.richardson:
            d2 = float(cast(float, self.delta2))
            coarse, fine = self._batch_stencil_raw_hessians((self.delta, d2), raw_calculator)
            return self._finalize_raw_hessian(coarse, fine_h=fine, ratio=self.delta / d2)
        (coarse,) = self._batch_stencil_raw_hessians((self.delta,), raw_calculator)
        return self._finalize_raw_hessian(coarse)

    def _compute_derivative_at_delta(
        self,
        atom_index: int,
        direction: int,
        delta: float,
        forces_ref: np.ndarray | None = None,
        *,
        cache: dict[tuple[int, int, str], np.ndarray] | None = None,
    ) -> NDArray[np.float64]:
        """Compute one Hessian column ``-dF/dx`` using the configured FD stencil."""
        acc = np.zeros(3 * len(self.indices), dtype=np.float64)
        for mult, weight in self._stencil_terms:
            if mult == 0:
                if forces_ref is None:
                    raise ValueError("Forward difference requires reference forces")
                term_forces = forces_ref
            else:
                term_forces = self._get_forces_displaced_with_retry(
                    atom_index, direction, mult * delta, cache=cache
                )
            acc += weight * term_forces
        return np.asarray(-acc / (self._stencil_denom * delta), dtype=np.float64)

    def _compute_richardson_extrapolated_derivative(
        self,
        atom_index: int,
        direction: int,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute a Richardson-extrapolated Hessian column and its squared error estimate."""
        d2 = float(cast(float, self.delta2))
        col_cache: dict[tuple[int, int, str], np.ndarray] = {}
        coarse = self._compute_derivative_at_delta(
            atom_index, direction, self.delta, cache=col_cache
        )
        fine = self._compute_derivative_at_delta(atom_index, direction, d2, cache=col_cache)
        extrapolated, err = _richardson_extrapolate(
            coarse, fine, self.delta / d2, self._stencil_order
        )
        return extrapolated, float(np.dot(err, err))

    def _get_reference_forces(self) -> np.ndarray:
        if self._reference_forces is not None:
            return self._reference_forces
        atoms_ref = unconstrained_atoms_copy(
            self.atoms, calc=unwrap_symmetry_calculator(self.calculator)
        )
        forces = np.asarray(atoms_ref.get_forces(), dtype=np.float64)
        if not np.all(np.isfinite(forces)):
            raise RuntimeError("Calculator returned non-finite reference forces.")
        self._reference_forces = cast(NDArray[np.float64], forces[self.indices].flatten())
        return self._reference_forces

    def _get_forces_displaced_with_retry(
        self,
        atom_index: int,
        direction: int,
        displacement: float,
        *,
        cache: dict[tuple[int, int, str], np.ndarray] | None = None,
    ) -> np.ndarray:
        cache_key = (atom_index, direction, f"{float(displacement):.12g}")
        if cache is not None and cache_key in cache:
            return cache[cache_key]

        for attempt in range(self.max_retries):
            try:
                forces = self._get_forces_displaced(atom_index, direction, displacement)
                if cache is not None:
                    cache[cache_key] = forces
                return forces
            except _DeterministicForceError as exc:
                raise RuntimeError(str(exc)) from (exc.__cause__ or exc)
            except (RuntimeError, OSError) as exc:
                if attempt + 1 >= self.max_retries:
                    raise RuntimeError(
                        f"Force calculation failed after {self.max_retries} attempts "
                        f"for atom {atom_index}, {COORD_NAMES[direction]}-displacement "
                        f"{displacement:+.4f} Å: {exc}"
                    ) from exc
                logger.debug(
                    "Retry %s/%s for atom %s, %s-displacement %s Å: %s",
                    attempt + 1,
                    self.max_retries,
                    atom_index,
                    COORD_NAMES[direction],
                    displacement,
                    exc,
                )
        raise RuntimeError("Force calculation failed with no attempts executed")

    def _try_symmetry_reduced_hessian(
        self,
        *,
        batch: bool,
        richardson: bool = False,
        label: str = "Symmetry-reduced FD Hessian via libmolsymm",
    ) -> np.ndarray | None:
        if richardson:
            d2 = float(cast(float, self.delta2))
            sym_pair = self._symmetry_reduced_pair(d2, batch=batch, log_label=label)
            if sym_pair is None:
                return None
            return self._finalize_raw_hessian(
                sym_pair[0], fine_h=sym_pair[1], ratio=self.delta / d2
            )
        disp_coarse = build_symmetry_displacement_set(
            self.atoms, delta=self.delta, calculator=self.calculator, indices=list(self.indices)
        )
        if disp_coarse is None:
            return None
        logger.info("%s: %d unique ± displacements", label, int(disp_coarse.n))
        h_coarse_raw = evaluate_symmetry_reduced_hessian(
            self.atoms, disp_coarse, calculator=self.calculator, batch=batch, finalize=False
        )
        return self._finalize_raw_hessian(h_coarse_raw)

    def _resolved_raw_calculator(self) -> Any:
        return (
            self._raw_calculator
            if self._raw_calculator is not None
            else unwrap_symmetry_calculator(self.calculator)
        )

    def _calculator_for_displacement(self) -> CalculatorProtocol:
        raw_calculator = self._resolved_raw_calculator()
        clone = (
            self._in_parallel_execution
            if self._in_parallel_execution is not None
            else (self.n_workers is not None and self.n_workers > 1)
        )
        if clone and isinstance(raw_calculator, CopyableCalculator):
            from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper

            profiler = (
                raw_calculator.profiler
                if isinstance(raw_calculator, ProfilerCalculatorWrapper)
                else None
            )

            def _clone_and_wrap() -> CalculatorProtocol:
                copied: Any = raw_calculator.copy()
                if profiler is not None and not isinstance(copied, ProfilerCalculatorWrapper):
                    copied = ProfilerCalculatorWrapper(copied, profiler)
                return cast(CalculatorProtocol, copied)

            if self._worker_local is not None:
                cached = getattr(self._worker_local, "calc", None)
                if cached is None:
                    cached = _clone_and_wrap()
                    self._worker_local.calc = cached
                return cast(CalculatorProtocol, cached)
            return _clone_and_wrap()
        return cast(CalculatorProtocol, raw_calculator)

    def _get_forces_displaced(
        self,
        atom_index: int,
        direction: int,
        displacement: float,
    ) -> np.ndarray:
        coord_name = COORD_NAMES[direction]
        atoms_displaced = displaced_atoms(self.atoms, atom_index, direction, displacement)
        atoms_displaced.calc = self._calculator_for_displacement()

        try:
            forces = np.asarray(atoms_displaced.get_forces(), dtype=np.float64)
        except ValueError as exc:
            raise _DeterministicForceError(
                f"Force calculation failed for atom {atom_index}, "
                f"{coord_name}-displacement {displacement:+.4f} Å: {exc}"
            ) from exc

        if not np.all(np.isfinite(forces)):
            raise _DeterministicForceError(
                f"Calculator returned invalid forces for atom {atom_index}, "
                f"{coord_name}-displacement {displacement:+.4f} Å: "
                f"{int(np.sum(np.isnan(forces)))} NaN, {int(np.sum(np.isinf(forces)))} Inf values"
            )

        return np.asarray(forces[self.indices].flatten(), dtype=np.float64)

    def _calculate_hessian_adaptive(self, *, allow_batch: bool = True) -> np.ndarray:
        from famex.analysis.noise_estimation import search_optimal_delta

        res = search_optimal_delta(
            self.atoms,
            self.calculator,
            delta_range=self.delta_range,
            method=self.method,
            target_noise=self.target_noise,
            max_iterations=self.max_iterations,
            indices=self.indices,
            n_workers=self.n_workers,
            verbose=self.verbose,
            allow_batch=allow_batch,
        )
        if self.richardson:
            self.delta = float(res.delta)
            self.delta2 = float(res.half_delta)
            logger.info(
                "Adaptive Richardson deltas selected: %.4f / %.4f Å (noise %.2e eV/Å²)",
                self.delta,
                self.delta2,
                res.noise,
            )
            return self._finalize_raw_hessian(
                res.raw_hessian,
                fine_h=res.raw_hessian_half,
                ratio=res.delta / res.half_delta,
            )
        self.delta = float(res.half_delta)
        logger.info("Adaptive delta selected: %.4f Å (noise %.2e eV/Å²)", self.delta, res.noise)
        return self._finalize_raw_hessian(res.raw_hessian_half, estimated_noise=float(res.noise))

    def _compute_hessian_column(
        self, j: int, forces_ref: np.ndarray | None
    ) -> tuple[np.ndarray, float | None]:
        atom_j = self.indices[j // 3]
        coord_j = j % 3
        if self.richardson:
            return self._compute_richardson_extrapolated_derivative(atom_j, coord_j)
        return self._compute_derivative_at_delta(atom_j, coord_j, self.delta, forces_ref), None

    def _collect_hessian_columns(
        self,
        hessian: NDArray[np.float64],
        entries: Iterable[tuple[int, Callable[[], tuple[np.ndarray, float | None]]]],
        start_time: float,
    ) -> float:
        n_coords = hessian.shape[1]
        richardson_sq_sum = 0.0
        for completed, (j, get_col) in enumerate(entries, start=1):
            try:
                col, err_sq = get_col()
                hessian[:, j] = col
                if err_sq is not None:
                    richardson_sq_sum += err_sq
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Failed to compute Hessian column for atom {self.indices[j // 3]}, "
                    f"coordinate {COORD_NAMES[j % 3]} (index {j}/{n_coords - 1}): {exc}"
                ) from exc
            elapsed = time.perf_counter() - start_time
            rate = completed / elapsed if elapsed > 0 else 0.0
            eta = (n_coords - completed) / rate if rate > 0 else 0.0
            logger.debug(
                "Completed %s/%s columns (%.2f cols/s, ETA: %.1fs)", completed, n_coords, rate, eta
            )
        return richardson_sq_sum

    def _calculate_hessian_fixed(self) -> np.ndarray:
        n_coords = 3 * len(self.indices)
        hessian = np.zeros((n_coords, n_coords), dtype=np.float64)
        logger.debug("Calculating Hessian for %s atoms using %s FD", len(self.indices), self.method)

        forces_ref = self._get_reference_forces() if self.method == "forward" else None
        want_parallel = self.n_workers is not None and self.n_workers > 1
        use_parallel = want_parallel and isinstance(
            self._resolved_raw_calculator(), CopyableCalculator
        )
        if use_parallel:
            logger.debug("Using %s parallel workers", self.n_workers)
        elif want_parallel:
            logger.warning("Calculator has no copy() method; computing Hessian serially")

        start_time = time.perf_counter()
        self._raw_calculator = unwrap_symmetry_calculator(self.calculator)
        self._in_parallel_execution = use_parallel
        self._worker_local = threading.local() if use_parallel else None
        try:
            if use_parallel and self.n_workers is not None:
                effective_workers = max(1, min(self.n_workers, n_coords))
                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    futures = {
                        executor.submit(self._compute_hessian_column, j, forces_ref): j
                        for j in range(n_coords)
                    }
                    logger.info("Computing %s columns in parallel...", n_coords)
                    try:
                        richardson_sq_sum = self._collect_hessian_columns(
                            hessian,
                            ((futures[f], f.result) for f in as_completed(futures)),
                            start_time,
                        )
                    except BaseException:
                        for pending in futures:
                            pending.cancel()
                        raise
            else:
                richardson_sq_sum = self._collect_hessian_columns(
                    hessian,
                    (
                        (j, partial(self._compute_hessian_column, j, forces_ref))
                        for j in range(n_coords)
                    ),
                    start_time,
                )
        finally:
            self._raw_calculator = None
            self._in_parallel_execution = None
            self._worker_local = None

        est_noise = (
            float(np.sqrt(richardson_sq_sum / (n_coords * n_coords)))
            if (self.richardson and n_coords > 0)
            else None
        )
        symmetrized = self._finalize_raw_hessian(hessian, estimated_noise=est_noise)
        logger.info(
            "Hessian calculation completed in %.2f seconds", time.perf_counter() - start_time
        )
        return symmetrized


class EnergyBasedHessianCalculator:
    """Hessian calculation using energy-based finite differences (2n² + 1 evaluations)."""

    def __init__(
        self,
        atoms: Atoms,
        calculator: CalculatorProtocol,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        indices: list[int] | None = None,
        verbose: int = 1,
    ) -> None:
        require_non_empty_molecular_atoms(atoms, "EnergyBasedHessianCalculator")
        self.delta = require_positive_float("delta", delta)
        self.indices = validate_indices(atoms, indices)
        self.atoms = atoms.copy()
        self.calculator = calculator
        self.atoms.calc = calculator
        self.verbose = verbose
        self._reference_energy = 0.0
        self._scratch_atoms: Atoms | None = None
        self._base_positions: np.ndarray | None = None

    def calculate_energy_hessian(self) -> np.ndarray:
        """Compute the symmetrized Hessian using a 4-point cross-derivative energy stencil."""
        n_atoms = len(self.indices)
        n_coords = 3 * n_atoms
        hessian = np.zeros((n_coords, n_coords), dtype=np.float64)
        expected_evals = 2 * n_coords * n_coords + 1

        scratch = unconstrained_atoms_copy(
            self.atoms, calc=unwrap_symmetry_calculator(self.calculator)
        )
        self._scratch_atoms = scratch
        self._base_positions = np.asarray(self.atoms.positions, dtype=np.float64).copy()
        try:
            self._reference_energy = self._eval_scratch_energy()
            if n_atoms > ENERGY_FD_MAX_ATOMS:
                logger.warning(
                    "Energy-based Hessian for %s atoms will require ~%.0f energy evaluations. This may be slow.",
                    n_atoms,
                    expected_evals,
                )
            if self.verbose >= 1:
                logger.info(
                    "Calculating energy-based Hessian for %s atoms (%s energy evaluations)",
                    n_atoms,
                    expected_evals,
                )

            total_elements = n_coords * (n_coords + 1) // 2
            completed = 0
            for i in range(n_coords):
                for j in range(i, n_coords):
                    try:
                        val = self._compute_cross_derivative(i, j)
                        hessian[i, j] = val
                        hessian[j, i] = val
                        completed += 1
                        if self.verbose >= 2 and completed % _ENERGY_FD_PROGRESS_INTERVAL == 0:
                            logger.debug("Completed %s/%s elements", completed, total_elements)
                    except CALCULATION_ERRORS as exc:
                        raise RuntimeError(
                            f"Failed to compute Hessian element H[{i},{j}] "
                            f"(atom {self.indices[i // 3]}, coord {i % 3} <-> "
                            f"atom {self.indices[j // 3]}, coord {j % 3}): {exc}"
                        ) from exc
        finally:
            self._scratch_atoms = None
            self._base_positions = None

        symmetrized = finalize_assembled_hessian(
            self.atoms, hessian, calculator=self.calculator, indices=self.indices
        )
        if self.verbose >= 1:
            logger.info("Energy-based Hessian calculation completed")
        return symmetrized

    def _eval_scratch_energy(self, *displacements: tuple[int, int, int]) -> float:
        if self._scratch_atoms is None or self._base_positions is None:
            raise RuntimeError("Scratch atoms not initialized for energy-based Hessian")
        atoms_eval = self._scratch_atoms
        atoms_eval.positions[:] = self._base_positions
        for atom_idx, coord_idx, step in displacements:
            atoms_eval.positions[atom_idx, coord_idx] += step * self.delta
        energy = float(atoms_eval.get_potential_energy())
        if not np.isfinite(energy):
            label = "at displacement" if displacements else "reference"
            raise RuntimeError(f"Calculator returned non-finite {label} energy")
        return energy

    def _compute_cross_derivative(self, i: int, j: int) -> float:
        atom_i, coord_i = self.indices[i // 3], i % 3
        if i == j:
            e_p = self._eval_scratch_energy((atom_i, coord_i, +1))
            e_m = self._eval_scratch_energy((atom_i, coord_i, -1))
            return (e_p - 2.0 * self._reference_energy + e_m) / (self.delta * self.delta)

        atom_j, coord_j = self.indices[j // 3], j % 3
        e_pp = self._eval_scratch_energy((atom_i, coord_i, +1), (atom_j, coord_j, +1))
        e_mm = self._eval_scratch_energy((atom_i, coord_i, -1), (atom_j, coord_j, -1))
        e_pm = self._eval_scratch_energy((atom_i, coord_i, +1), (atom_j, coord_j, -1))
        e_mp = self._eval_scratch_energy((atom_i, coord_i, -1), (atom_j, coord_j, +1))
        return (e_pp - e_pm - e_mp + e_mm) / (4.0 * self.delta * self.delta)


__all__ = [
    "RICHARDSON_ORDERS",
    "EnergyBasedHessianCalculator",
    "HessianCalculator",
    "is_valid_richardson_delta2",
    "richardson_error",
    "rms_error",
    "validate_richardson_delta2",
]

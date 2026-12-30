"""Interpolation strategies for reaction pathway generation (linear, geodesic, IDPP)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Literal, overload

import numpy as np
from scipy.spatial.distance import cdist

from famex.interpolation.band_fire import (
    FIREBandStepper,
    compute_neb_forces,
    flatten_band_positions,
    normalize_flat_tangent,
    run_interior_fire_relaxation,
    unflatten_band_positions,
)
from famex.optimizers.constants import (
    DEFAULT_IDPP_FMAX,
    DEFAULT_IDPP_SPRING_CONSTANT,
    DEFAULT_IDPP_STEPS,
    ZERO_NORM_TOL,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
)

logger = get_famex_logger(__name__)

_MIN_IDPP_DIST = 1e-6
_IDPP_DIST_FLOOR = 0.05
_DIST_ZERO_TOL = 1e-8
_COLLINEAR_COMPRESSION_RATIO = 0.85
_COLLINEAR_PERTURB_SEED = 1000
_COLLINEAR_PERTURB_SCALE = 0.025
_GEODESIC_MAX_ITER = 35
_GEODESIC_MAX_ATOM_STEP = 0.25
_GEODESIC_REF_DIST_FLOOR = 0.4
_GEODESIC_STEP_DAMPING = 0.5
_GEODESIC_CONVERGENCE_TOL = 1e-5
_OVERLAP_JITTER_SCALE = 1e-3
_IDPP_SEED_OFFSET = 1000
_IDPP_RELAX_SEED_OFFSET = 10_000


def _pairwise_diffs_and_dists(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diffs = coords[np.newaxis, :, :] - coords[:, np.newaxis, :]
    return diffs, np.linalg.norm(diffs, axis=2)


def _require_npoints(npoints: int, method_name: str) -> None:
    if npoints < 2:
        raise ValueError(f"{method_name} interpolation requires at least 2 points")


def _validate_endpoints(
    start_coords: np.ndarray,
    end_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    start = np.asarray(start_coords, dtype=float)
    end = np.asarray(end_coords, dtype=float)
    if start.ndim != 2 or end.ndim != 2 or start.shape != end.shape:
        raise ValueError(
            "start_coords and end_coords must be 2D arrays with matching shapes, "
            f"got {start.shape} and {end.shape}"
        )
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(end))):
        raise ValueError("start_coords and end_coords must contain finite numbers")
    return start, end


def _validate_frozen_mask(
    frozen_mask: np.ndarray | None,
    shape: tuple[int, ...],
) -> np.ndarray | None:
    if frozen_mask is None:
        return None
    mask = np.asarray(frozen_mask)
    if mask.dtype != bool or mask.shape not in ((shape[0],), shape):
        raise ValueError(
            f"frozen_mask must be a boolean array of shape {(shape[0],)} or {shape}, "
            f"got dtype={mask.dtype}, shape={mask.shape}"
        )
    return mask


def _break_collinear_symmetry(
    path: list[np.ndarray],
    targets: list[np.ndarray],
    *,
    compression_ratio: float = _COLLINEAR_COMPRESSION_RATIO,
    frozen_mask: np.ndarray | None = None,
) -> bool:
    """Apply a coherent half-sine arc perturbation when linear interpolation compresses distances."""
    npoints = len(path)
    if npoints <= 2 or path[0].shape[0] < 2:
        return False

    if not any(
        bool(
            np.any(
                cdist(path[idx], path[idx], metric="euclidean")[mask]
                < compression_ratio * targets[idx][mask]
            )
        )
        for idx in range(1, npoints - 1)
        if np.any(mask := targets[idx] > _DIST_ZERO_TOL)
    ):
        return False

    template = np.random.default_rng(_COLLINEAR_PERTURB_SEED).normal(
        scale=_COLLINEAR_PERTURB_SCALE, size=path[0].shape
    )
    if frozen_mask is not None and np.any(frozen_mask):
        template[frozen_mask] = 0.0
    else:
        template -= template.mean(axis=0, keepdims=True)
    for idx in range(1, npoints - 1):
        path[idx] = path[idx] + math.sin(math.pi * (idx / (npoints - 1))) * template
    return True


def _linear_path(start: np.ndarray, end: np.ndarray, npoints: int) -> list[np.ndarray]:
    return [
        np.asarray((1.0 - i / (npoints - 1)) * start + (i / (npoints - 1)) * end, dtype=float)
        for i in range(npoints)
    ]


def _init_distance_interpolation(
    start_coords: np.ndarray,
    end_coords: np.ndarray,
    npoints: int,
    method_name: str,
    frozen_mask: np.ndarray | None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, np.ndarray, np.ndarray | None]:
    """Build initial linear path and pairwise target distance matrices (None if trivial)."""
    _require_npoints(npoints, method_name)
    start, end = _validate_endpoints(start_coords, end_coords)
    validated_mask = _validate_frozen_mask(frozen_mask, start.shape)
    path = _linear_path(start, end, npoints)
    if (
        npoints == 2
        or start.shape[0] < 2
        or (validated_mask is not None and bool(np.all(validated_mask)))
    ):
        return path, None, end, validated_mask
    d1 = cdist(start, start, metric="euclidean")
    d2 = cdist(end, end, metric="euclidean")
    targets = [(1.0 - (i / (npoints - 1))) * d1 + (i / (npoints - 1)) * d2 for i in range(npoints)]
    return path, targets, end, validated_mask


class InterpolationStrategy(ABC):
    """Base class for interpolation strategies."""

    @abstractmethod
    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Interpolate between start and end coordinates."""


class LinearInterpolation(InterpolationStrategy):
    """Simple linear interpolation between coordinates."""

    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        _require_npoints(npoints, "Linear")
        start, end = _validate_endpoints(start_coords, end_coords)
        _validate_frozen_mask(frozen_mask, start.shape)
        return _linear_path(start, end, npoints)


class GeodesicInterpolation(InterpolationStrategy):
    """Geodesic-like short-range distance-preserving coordinate interpolation.

    Attributes
    ----------
    last_converged : bool or None
        ``True`` if all interior images converged during the last
        :meth:`interpolate` call, ``False`` if any image hit the iteration
        limit, or ``None`` before the first call.
    """

    def __init__(self) -> None:
        self.last_converged: bool | None = None

    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        self.last_converged = None
        path, targets, end, mask = _init_distance_interpolation(
            start_coords, end_coords, npoints, "Geodesic", frozen_mask
        )
        if targets is None:
            self.last_converged = True
            return path
        seeded_path = [c.copy() for c in path]
        perturbed = _break_collinear_symmetry(seeded_path, targets, frozen_mask=mask)

        all_converged = True
        for i in range(1, npoints - 1):
            step_frac = 1.0 / (npoints - i)
            continuation_seed = (1.0 - step_frac) * path[i - 1] + step_frac * end
            if perturbed:
                sym_delta = seeded_path[i] - (
                    (1.0 - step_frac) * seeded_path[i - 1] + step_frac * end
                )
                continuation_seed = continuation_seed + sym_delta
            refined, image_converged = self._refine_coordinates(
                _separate_overlapping_atoms(continuation_seed, seed=i, frozen_mask=mask),
                targets[i],
                frozen_mask=mask,
                return_converged=True,
            )
            path[i] = refined
            if not image_converged:
                all_converged = False
        self.last_converged = all_converged
        if not all_converged:
            logger.warning(
                "Geodesic interpolation did not converge within %d iterations for one or more images.",
                _GEODESIC_MAX_ITER,
            )
        return path

    @overload
    def _refine_coordinates(
        self,
        coords: np.ndarray,
        target_dists: np.ndarray,
        max_iter: int = _GEODESIC_MAX_ITER,
        *,
        frozen_mask: np.ndarray | None = None,
        return_converged: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def _refine_coordinates(
        self,
        coords: np.ndarray,
        target_dists: np.ndarray,
        max_iter: int = _GEODESIC_MAX_ITER,
        *,
        frozen_mask: np.ndarray | None = None,
        return_converged: Literal[True],
    ) -> tuple[np.ndarray, bool]: ...

    def _refine_coordinates(
        self,
        coords: np.ndarray,
        target_dists: np.ndarray,
        max_iter: int = _GEODESIC_MAX_ITER,
        *,
        frozen_mask: np.ndarray | None = None,
        return_converged: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, bool]:
        coords = np.asarray(coords, dtype=float).copy()
        mask = _validate_frozen_mask(frozen_mask, coords.shape)
        if coords.shape[0] < 2 or (mask is not None and bool(np.all(mask))):
            return (coords, True) if return_converged else coords

        converged = False
        for _ in range(max_iter):
            diffs, current_dists = _pairwise_diffs_and_dists(coords)
            with np.errstate(divide="ignore", invalid="ignore"):
                direction = np.divide(
                    diffs,
                    current_dists[..., np.newaxis],
                    out=np.zeros_like(diffs),
                    where=current_dists[..., np.newaxis] > _DIST_ZERO_TOL,
                )
            ref_dist = np.maximum(np.minimum(current_dists, target_dists), _GEODESIC_REF_DIST_FLOOR)
            weights = 1.0 / (ref_dist**4)
            np.fill_diagonal(weights, 0.0)
            err = target_dists - current_dists
            np.fill_diagonal(err, 0.0)

            step = _GEODESIC_STEP_DAMPING * (
                ((weights * err)[..., np.newaxis] * direction).sum(axis=0)
                / np.maximum(weights.sum(axis=0)[:, np.newaxis], _DIST_ZERO_TOL)
            )
            if mask is not None:
                step[mask] = 0.0
            step_norms = np.linalg.norm(step, axis=1, keepdims=True)
            scale = np.minimum(1.0, _GEODESIC_MAX_ATOM_STEP / np.maximum(step_norms, ZERO_NORM_TOL))
            coords += step * scale
            if float(np.max(step_norms * scale)) < _GEODESIC_CONVERGENCE_TOL:
                converged = True
                break
        return (coords, converged) if return_converged else coords


def _separate_overlapping_atoms(
    coords: np.ndarray,
    *,
    seed: int,
    frozen_mask: np.ndarray | None = None,
    dists: np.ndarray | None = None,
) -> np.ndarray:
    """Apply small deterministic symmetry-breaking jitter to overlapping atom pairs."""
    if coords.shape[0] < 2:
        return coords
    dmat = cdist(coords, coords, metric="euclidean") if dists is None else dists.copy()
    np.fill_diagonal(dmat, np.inf)
    if frozen_mask is not None and np.any(frozen_mask):
        frozen_atoms = (
            np.all(frozen_mask, axis=1)
            if frozen_mask.ndim == 2
            else np.asarray(frozen_mask, dtype=bool)
        )
        dmat[np.outer(frozen_atoms, frozen_atoms)] = np.inf
    overlapping = np.any(dmat < _MIN_IDPP_DIST, axis=1)
    if not bool(np.any(overlapping)):
        return coords
    jitter = np.zeros_like(coords, dtype=float)
    jitter[overlapping] = np.random.default_rng(seed).normal(
        scale=_OVERLAP_JITTER_SCALE, size=(int(np.sum(overlapping)), coords.shape[1])
    )
    if frozen_mask is not None:
        jitter[frozen_mask] = 0.0
    return np.asarray(coords + jitter, dtype=float)


def idpp_energy_and_forces(
    positions: np.ndarray,
    target: np.ndarray,
    *,
    diffs_and_dists: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, np.ndarray]:
    """IDPP energy and forces matching ASE ``ase.mep.neb.IDPP`` for ``d >= 0.05`` Å."""
    target = np.asarray(target, dtype=float)
    diffs, dists = (
        diffs_and_dists
        if diffs_and_dists is not None
        else _pairwise_diffs_and_dists(np.asarray(positions, dtype=float))
    )
    dd = dists - target
    np.fill_diagonal(dd, 0.0)
    dists_safe = np.maximum(dists, _IDPP_DIST_FLOOR)
    np.fill_diagonal(dists_safe, 1.0)
    energy = 0.5 * float((dd**2 / dists_safe**4).sum())
    above_floor = dists >= _IDPP_DIST_FLOOR
    coeff = np.where(
        above_floor,
        dd * (1.0 - 2.0 * dd / dists_safe) / dists_safe**5,
        np.where(dists > 0.0, dd / (dists_safe**4 * np.maximum(dists, ZERO_NORM_TOL)), 0.0),
    )
    forces = -2.0 * (coeff[..., np.newaxis] * diffs).sum(axis=0)
    return energy, np.asarray(forces, dtype=float)


class IDPPInterpolation(InterpolationStrategy):
    """Image-Dependent Pair Potential (Smidstrup / ASE IDPP).

    Sets ``last_converged`` after each ``interpolate()`` call (``None`` before
    running or if an error interrupts interpolation).
    """

    def __init__(
        self,
        *,
        fmax: float = DEFAULT_IDPP_FMAX,
        steps: int = DEFAULT_IDPP_STEPS,
        spring_constant: float = DEFAULT_IDPP_SPRING_CONSTANT,
    ) -> None:
        self.fmax = require_positive_float("fmax", fmax)
        self.steps = require_int_at_least("steps", steps, 0)
        self.spring_constant = require_non_negative_float("spring_constant", spring_constant)
        self.last_converged: bool | None = None

    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        self.last_converged = None
        path, targets, _end, mask = _init_distance_interpolation(
            start_coords, end_coords, npoints, "IDPP", frozen_mask
        )
        if targets is None:
            self.last_converged = True
            return path

        _break_collinear_symmetry(path, targets, frozen_mask=mask)
        for idx in range(1, npoints - 1):
            path[idx] = _separate_overlapping_atoms(
                path[idx], seed=_IDPP_SEED_OFFSET + idx, frozen_mask=mask
            )
        self.last_converged = self._relax_path(path, targets, frozen_mask=mask)
        return path

    def _relax_path(
        self,
        path: list[np.ndarray],
        targets: list[np.ndarray],
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> bool:
        npoints = len(path)
        natoms, ndim = path[0].shape
        fire = FIREBandStepper(ndim=ndim)
        zero_forces = np.zeros((natoms, ndim), dtype=float)

        def _project_idpp_tangent(_idx: int, tau: np.ndarray) -> np.ndarray:
            if frozen_mask is None:
                return tau
            active = tau.reshape(natoms, ndim).copy()
            active[frozen_mask] = 0.0
            return normalize_flat_tangent(active)

        step_counter = [0]

        def _interior_forces() -> list[np.ndarray]:
            energies: list[float] = [0.0]
            true_forces: list[np.ndarray] = [zero_forces]
            for idx in range(1, npoints - 1):
                diffs, dists = _pairwise_diffs_and_dists(path[idx])
                separated = _separate_overlapping_atoms(
                    path[idx],
                    seed=_IDPP_RELAX_SEED_OFFSET + step_counter[0] * npoints + (idx - 1),
                    frozen_mask=frozen_mask,
                    dists=dists,
                )
                if separated is not path[idx]:
                    path[idx] = separated
                    diffs, dists = _pairwise_diffs_and_dists(separated)
                energy, forces = idpp_energy_and_forces(
                    path[idx], targets[idx], diffs_and_dists=(diffs, dists)
                )
                if frozen_mask is not None:
                    forces[frozen_mask] = 0.0
                energies.append(energy)
                true_forces.append(forces)
            energies.append(0.0)
            true_forces.append(zero_forces)
            neb_forces, _ = compute_neb_forces(
                path,
                energies,
                true_forces,
                k=self.spring_constant,
                climb=False,
                tangent_projector=_project_idpp_tangent if frozen_mask is not None else None,
            )
            return list(neb_forces[1:-1])

        def _apply_interior(new_flat: np.ndarray) -> None:
            step_counter[0] += 1
            path[1:-1] = unflatten_band_positions(new_flat, npoints - 2, (natoms, ndim))

        converged = run_interior_fire_relaxation(
            fire,
            fmax=self.fmax,
            max_steps=self.steps,
            interior_forces=_interior_forces,
            interior_positions_flat=lambda: flatten_band_positions(path[1:-1]),
            apply_interior_positions_flat=_apply_interior,
        )
        if not converged and self.steps > 0:
            logger.warning(
                "IDPP path relaxation did not converge to fmax=%.4g within %d steps",
                self.fmax,
                self.steps,
            )
        return bool(converged)


INTERPOLATION_REGISTRY: dict[str, type[InterpolationStrategy]] = {
    "linear": LinearInterpolation,
    "geodesic": GeodesicInterpolation,
    "idpp": IDPPInterpolation,
}


def get_interpolation_strategy(method: str, **kwargs: Any) -> InterpolationStrategy:
    """Get interpolation strategy by name."""
    method_lower = method.lower().strip()
    if method_lower not in INTERPOLATION_REGISTRY:
        available = ", ".join(INTERPOLATION_REGISTRY.keys())
        raise ValueError(
            f"Unknown interpolation method: '{method}'. Available methods: {available}"
        )
    return INTERPOLATION_REGISTRY[method_lower](**kwargs)

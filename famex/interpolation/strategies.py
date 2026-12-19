"""Interpolation strategies for reaction pathway generation.

This module provides pluggable interpolation strategies for generating
reaction pathways between molecular structures. Each strategy implements
a different approach to interpolating between start and end coordinates.

Available strategies:

- ``linear``: Simple linear interpolation between coordinates
- ``geodesic``: Distance-preserving interpolation with bond length refinement
- ``idpp``: Image-Dependent Pair Potential interpolation
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.distance import cdist

from famex.interpolation.band_fire import (
    _FIREBandStepper,
    compute_neb_forces,
    run_interior_fire_relaxation,
)


def _require_npoints(npoints: int, method_name: str) -> None:
    if npoints < 2:
        msg = f"{method_name} interpolation requires at least 2 points"
        raise ValueError(msg)


def _validate_endpoints(
    start_coords: np.ndarray,
    end_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    start = np.asarray(start_coords, dtype=float)
    end = np.asarray(end_coords, dtype=float)
    if start.ndim != 2 or end.ndim != 2 or start.shape != end.shape:
        msg = (
            "start_coords and end_coords must be 2D arrays with matching shapes, "
            f"got {start.shape} and {end.shape}"
        )
        raise ValueError(msg)
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(end))):
        raise ValueError("start_coords and end_coords must contain finite numbers")
    return start, end


def _break_collinear_symmetry(
    path: list[np.ndarray],
    targets: list[np.ndarray],
    *,
    compression_ratio: float = 0.85,
    frozen_mask: np.ndarray | None = None,
) -> None:
    """Apply a coherent half-sine arc perturbation when linear interpolation compresses distances.

    Collinear or coplanar 180-degree rotations keep all force vectors trapped
    inside the lower-dimensional linear subspace even for even ``npoints`` where
    interatomic distances remain above ``1e-6``. Applying one consistent smooth
    ``sin(pi * alpha)`` transverse profile nudges all interior images onto the
    same side of the rotation arc while leaving rigid translations untouched.
    """
    npoints = len(path)
    if npoints <= 2 or path[0].shape[0] < 2:
        return

    compressed = False
    for idx in range(1, npoints - 1):
        dmat = cdist(path[idx], path[idx], metric="euclidean")
        target = targets[idx]
        off_diag = target > 1e-8
        if np.any(dmat[off_diag] < compression_ratio * target[off_diag]):
            compressed = True
            break

    if not compressed:
        return

    rng = np.random.default_rng(1000)
    template = rng.normal(scale=0.025, size=path[0].shape)
    if frozen_mask is not None and np.any(frozen_mask):
        template[frozen_mask] = 0.0
    else:
        template -= template.mean(axis=0, keepdims=True)
    for idx in range(1, npoints - 1):
        alpha = idx / (npoints - 1)
        path[idx] = path[idx] + math.sin(math.pi * alpha) * template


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
        """Interpolate between start and end coordinates.

        Parameters
        ----------
        start_coords : np.ndarray
            Starting coordinates (N, 3)
        end_coords : np.ndarray
            Ending coordinates (N, 3)
        npoints : int
            Number of interpolation points (including endpoints)

        Returns
        -------
        list[np.ndarray]
            List of interpolated coordinate arrays

        """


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
        """Perform linear interpolation between start and end coordinates."""
        _ = frozen_mask
        _require_npoints(npoints, "Linear")
        start, end = _validate_endpoints(start_coords, end_coords)
        n_atoms, n_dims = start.shape
        path_coords_array = np.empty((npoints, n_atoms, n_dims), dtype=float)

        for i in range(npoints):
            alpha = i / (npoints - 1)
            path_coords_array[i] = (1.0 - alpha) * start + alpha * end

        return [path_coords_array[i] for i in range(npoints)]


class GeodesicInterpolation(InterpolationStrategy):
    """Geodesic-like short-range distance-preserving coordinate interpolation."""

    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Perform distance-weighted coordinate interpolation preserving covalent distances."""
        _require_npoints(npoints, "Geodesic")
        start, end = _validate_endpoints(start_coords, end_coords)
        n_atoms, _n_dims = start.shape
        path = [
            np.asarray(c, dtype=float).copy()
            for c in LinearInterpolation().interpolate(start, end, npoints)
        ]
        if npoints == 2 or n_atoms < 2:
            return path

        start_dists = self._get_distance_matrix(start)
        end_dists = self._get_distance_matrix(end)
        targets = [
            (1.0 - (i / (npoints - 1))) * start_dists + (i / (npoints - 1)) * end_dists
            for i in range(npoints)
        ]
        seeded_path = [np.asarray(c, dtype=float).copy() for c in path]
        _break_collinear_symmetry(seeded_path, targets, frozen_mask=frozen_mask)

        for i in range(1, npoints - 1):
            step_frac = 1.0 / (npoints - i)
            continuation_seed: np.ndarray = (1.0 - step_frac) * path[i - 1] + step_frac * end
            sym_delta: np.ndarray = seeded_path[i] - (
                (1.0 - step_frac) * seeded_path[i - 1] + step_frac * end
            )
            path[i] = self._refine_coordinates(
                continuation_seed + sym_delta,
                targets[i],
                frozen_mask=frozen_mask,
            )

        return path

    def _get_distance_matrix(self, coords: np.ndarray) -> np.ndarray:
        """Get pairwise distance matrix using vectorized operations."""
        return cdist(coords, coords, metric="euclidean")

    def _refine_coordinates(
        self,
        coords: np.ndarray,
        target_dists: np.ndarray,
        max_iter: int = 35,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Refine coordinates to match target pairwise distances with short-range weighting."""
        coords = np.asarray(coords, dtype=float).copy()
        n_atoms = coords.shape[0]
        if n_atoms < 2:
            return coords
        if frozen_mask is not None and bool(np.all(frozen_mask)):
            return coords
        max_atom_step = 0.25

        for _iteration in range(max_iter):
            # diffs[i, j] = coords[j] - coords[i]
            diffs = coords[np.newaxis, :, :] - coords[:, np.newaxis, :]
            current_dists = np.linalg.norm(diffs, axis=2)
            with np.errstate(divide="ignore", invalid="ignore"):
                direction = np.divide(
                    diffs,
                    current_dists[..., np.newaxis],
                    out=np.zeros_like(diffs),
                    where=current_dists[..., np.newaxis] > 1e-8,
                )
            ref_dist = np.maximum(np.minimum(current_dists, target_dists), 0.4)
            weights = 1.0 / (ref_dist**4)
            np.fill_diagonal(weights, 0.0)
            err = target_dists - current_dists
            np.fill_diagonal(err, 0.0)

            weighted_forces = ((weights * err)[..., np.newaxis] * direction).sum(axis=0)
            weight_norm = np.maximum(weights.sum(axis=0)[:, np.newaxis], 1e-8)
            step = 0.5 * (weighted_forces / weight_norm)
            if frozen_mask is not None:
                step[frozen_mask] = 0.0
            step_norms = np.linalg.norm(step, axis=1, keepdims=True)
            clip = np.minimum(1.0, max_atom_step / np.maximum(step_norms, 1e-12))
            delta = step * clip
            coords += delta
            if float(np.max(np.linalg.norm(delta, axis=1))) < 1e-5:
                break

        return coords


_MIN_IDPP_DIST = 1e-6


def idpp_energy_and_forces(
    positions: np.ndarray,
    target: np.ndarray,
) -> tuple[float, np.ndarray]:
    """IDPP energy and forces matching ASE ``ase.mep.neb.IDPP``."""
    positions = np.asarray(positions, dtype=float)
    target = np.asarray(target, dtype=float)

    diffs = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    dists = np.linalg.norm(diffs, axis=2)
    dd = dists - target
    np.fill_diagonal(dd, 0.0)
    dists_safe = np.maximum(dists, _MIN_IDPP_DIST)
    np.fill_diagonal(dists_safe, 1.0)
    energy = 0.5 * float((dd**2 / dists_safe**4).sum())
    # ASE sums over the first pair index: force_j ∝ Σ_i coeff[i,j] * (r_j - r_i)
    coeff = dd * (1.0 - 2.0 * dd / dists_safe) / dists_safe**5
    forces = -2.0 * (coeff[..., np.newaxis] * diffs).sum(axis=0)
    return energy, np.asarray(forces, dtype=float)


class IDPPInterpolation(InterpolationStrategy):
    """Image-Dependent Pair Potential (Smidstrup / ASE IDPP).

    Parameters
    ----------
    fmax : float, default 0.1
        Force convergence threshold for the IDPP relaxation, in eV/Å.
    steps : int, default 100
        Maximum number of relaxation steps.
    spring_constant : float, default 0.1
        Spring constant between images, in eV/Å².

    """

    def __init__(
        self,
        *,
        fmax: float = 0.1,
        steps: int = 100,
        spring_constant: float = 0.1,
    ) -> None:
        self.fmax = fmax
        self.steps = steps
        self.spring_constant = spring_constant

    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        _require_npoints(npoints, "IDPP")
        start, end = _validate_endpoints(start_coords, end_coords)

        path = [
            np.asarray(c, dtype=float).copy()
            for c in LinearInterpolation().interpolate(start, end, npoints)
        ]
        natoms = start.shape[0]
        if npoints == 2 or natoms < 2:
            return path
        if frozen_mask is not None and bool(np.all(frozen_mask)):
            return path

        d1 = cdist(start, start, metric="euclidean")
        d2 = cdist(end, end, metric="euclidean")
        d_step = (d2 - d1) / (npoints - 1)
        targets = [d1 + i * d_step for i in range(npoints)]

        _break_collinear_symmetry(path, targets, frozen_mask=frozen_mask)
        for idx in range(1, npoints - 1):
            dmat = cdist(path[idx], path[idx], metric="euclidean")
            np.fill_diagonal(dmat, np.inf)
            if float(dmat.min()) < _MIN_IDPP_DIST:
                rng = np.random.default_rng(1000 + idx)
                jitter = rng.normal(scale=1e-3, size=path[idx].shape)
                if frozen_mask is not None:
                    jitter[frozen_mask] = 0.0
                path[idx] = path[idx] + jitter

        self._relax_path(path, targets, frozen_mask=frozen_mask)
        return path

    def _relax_path(
        self,
        path: list[np.ndarray],
        targets: list[np.ndarray],
        *,
        frozen_mask: np.ndarray | None = None,
    ) -> None:
        npoints = len(path)
        natoms, ndim = path[0].shape
        fire = _FIREBandStepper(ndim=ndim)
        ncoords = natoms * ndim
        zero_forces = np.zeros((natoms, ndim), dtype=float)

        def _project_idpp_tangent(_idx: int, tau: np.ndarray) -> np.ndarray:
            if frozen_mask is None:
                return tau
            active = tau.reshape(natoms, ndim).copy()
            active[frozen_mask] = 0.0
            norm = float(np.linalg.norm(active))
            return active.ravel() / norm if norm > 1e-10 else np.zeros_like(tau)

        def _interior_forces() -> list[np.ndarray]:
            energies: list[float] = [0.0]
            true_forces: list[np.ndarray] = [zero_forces]
            for idx in range(1, npoints - 1):
                energy, forces = idpp_energy_and_forces(path[idx], targets[idx])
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
            if frozen_mask is not None:
                for idx in range(1, npoints - 1):
                    neb_forces[idx][frozen_mask] = 0.0
            return list(neb_forces[1:-1])

        def _interior_positions_flat() -> np.ndarray:
            return np.concatenate([c.ravel() for c in path[1:-1]])

        def _apply_interior_positions_flat(new_flat: np.ndarray) -> None:
            for idx in range(npoints - 2):
                start = idx * ncoords
                path[idx + 1] = new_flat[start : start + ncoords].reshape(natoms, ndim)

        run_interior_fire_relaxation(
            fire,
            fmax=self.fmax,
            max_steps=self.steps,
            interior_forces=_interior_forces,
            interior_positions_flat=_interior_positions_flat,
            apply_interior_positions_flat=_apply_interior_positions_flat,
        )


# Registry of available interpolation strategies
INTERPOLATION_REGISTRY: dict[str, type[InterpolationStrategy]] = {
    "linear": LinearInterpolation,
    "geodesic": GeodesicInterpolation,
    "idpp": IDPPInterpolation,
}


def get_interpolation_strategy(method: str) -> InterpolationStrategy:
    """Get interpolation strategy by name.

    Parameters
    ----------
    method : str
        Name of the interpolation method

    Returns
    -------
    InterpolationStrategy
        Interpolation strategy instance

    Raises
    ------
    ValueError
        If method is not recognized

    """
    method_lower = method.lower().strip()

    if method_lower not in INTERPOLATION_REGISTRY:
        available = ", ".join(INTERPOLATION_REGISTRY.keys())
        msg = f"Unknown interpolation method: '{method}'. Available methods: {available}"
        raise ValueError(msg)

    strategy_class = INTERPOLATION_REGISTRY[method_lower]
    return strategy_class()

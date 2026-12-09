"""Interpolation strategies for reaction pathway generation.

This module provides pluggable interpolation strategies for generating
reaction pathways between molecular structures. Each strategy implements
a different approach to interpolating between start and end coordinates.

Available strategies:

- ``linear``: Simple linear interpolation between coordinates
- ``geodesic``: Distance-preserving interpolation with bond length refinement
- ``idpp``: Image-Dependent Pair Potential interpolation
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.distance import cdist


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
    return start, end


class InterpolationStrategy(ABC):
    """Base class for interpolation strategies."""

    @abstractmethod
    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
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
    ) -> list[np.ndarray]:
        """Perform linear interpolation between start and end coordinates."""
        _require_npoints(npoints, "Linear")
        start, end = _validate_endpoints(start_coords, end_coords)
        n_atoms, n_dims = start.shape
        path_coords_array = np.empty((npoints, n_atoms, n_dims))

        for i in range(npoints):
            alpha = i / (npoints - 1)
            path_coords_array[i] = (1 - alpha) * start + alpha * end

        return [path_coords_array[i] for i in range(npoints)]


class GeodesicInterpolation(InterpolationStrategy):
    """Geodesic interpolation with better bond length preservation.

    Uses distance geometry principles to create more chemically reasonable
    intermediate structures, similar to approaches in NEB methods.
    """

    def interpolate(
        self,
        start_coords: np.ndarray,
        end_coords: np.ndarray,
        npoints: int,
    ) -> list[np.ndarray]:
        """Perform geodesic interpolation with bond length preservation."""
        _require_npoints(npoints, "Geodesic")
        start, end = _validate_endpoints(start_coords, end_coords)
        n_atoms, n_dims = start.shape
        if npoints == 2 or n_atoms < 2:
            return LinearInterpolation().interpolate(start, end, npoints)

        path_coords_array = np.empty((npoints, n_atoms, n_dims))
        path_coords_array[0] = start
        path_coords_array[npoints - 1] = end

        # Get all pairwise distances at start and end
        start_dists = self._get_distance_matrix(start)
        end_dists = self._get_distance_matrix(end)

        for i in range(1, npoints - 1):
            alpha = i / (npoints - 1)

            # Interpolate distances rather than coordinates
            target_dists = (1 - alpha) * start_dists + alpha * end_dists

            # Use linear interpolation as starting guess
            linear_coords = (1 - alpha) * start + alpha * end

            # Refine coordinates to better match target distances
            refined_coords = self._refine_coordinates(linear_coords, target_dists)
            path_coords_array[i] = refined_coords

        return [path_coords_array[i] for i in range(npoints)]

    def _get_distance_matrix(self, coords: np.ndarray) -> np.ndarray:
        """Get pairwise distance matrix using vectorized operations."""
        return cdist(coords, coords, metric="euclidean")

    def _refine_coordinates(
        self,
        coords: np.ndarray,
        target_dists: np.ndarray,
        max_iter: int = 10,
    ) -> np.ndarray:
        """Refine coordinates to better match target distance matrix.

        Uses simple iterative coordinate adjustment to improve bond lengths.
        """
        coords = np.asarray(coords, dtype=float).copy()
        n_atoms = coords.shape[0]
        if n_atoms < 2:
            return coords
        step_scale = 1.0 / max(n_atoms, 1)
        max_atom_step = 0.2

        for _iteration in range(max_iter):
            diffs = coords[np.newaxis, :, :] - coords[:, np.newaxis, :]
            current_dists = np.linalg.norm(diffs, axis=2)
            with np.errstate(divide="ignore", invalid="ignore"):
                direction = np.divide(
                    diffs,
                    current_dists[..., np.newaxis],
                    out=np.zeros_like(diffs),
                    where=current_dists[..., np.newaxis] > 1e-6,
                )
            force_mag = (target_dists - current_dists) * 0.1
            np.fill_diagonal(force_mag, 0.0)
            pair_forces = force_mag[..., np.newaxis] * direction
            forces = 0.5 * (pair_forces.sum(axis=0) - pair_forces.sum(axis=1))
            step = forces * step_scale
            step_norms = np.linalg.norm(step, axis=1, keepdims=True)
            clip = np.minimum(1.0, max_atom_step / np.maximum(step_norms, 1e-12))
            coords += step * clip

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

        for idx in range(1, npoints - 1):
            dmat = cdist(path[idx], path[idx], metric="euclidean")
            np.fill_diagonal(dmat, np.inf)
            if float(dmat.min()) < _MIN_IDPP_DIST:
                rng = np.random.default_rng(1000 + idx)
                path[idx] = path[idx] + rng.normal(scale=1e-3, size=path[idx].shape)

        d1 = cdist(start, start, metric="euclidean")
        d2 = cdist(end, end, metric="euclidean")
        d_step = (d2 - d1) / (npoints - 1)
        targets = [d1 + i * d_step for i in range(npoints)]
        self._relax_path(path, targets)
        return path

    def _relax_path(self, path: list[np.ndarray], targets: list[np.ndarray]) -> None:
        # Deferred import: PathManager (used by strategies) imports this module.
        from famex.strategies.neb_optimizer import (
            _FIREBandStepper,
            compute_neb_forces,
            run_interior_fire_relaxation,
        )

        fire = _FIREBandStepper()
        npoints = len(path)
        natoms = path[0].shape[0]
        ncoords = 3 * natoms
        zero_forces = np.zeros((natoms, 3), dtype=float)

        def _interior_forces() -> list[np.ndarray]:
            energies: list[float] = [0.0]
            true_forces: list[np.ndarray] = [zero_forces]
            for idx in range(1, npoints - 1):
                energy, forces = idpp_energy_and_forces(path[idx], targets[idx])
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
            )
            return list(neb_forces[1:-1])

        def _interior_positions_flat() -> np.ndarray:
            return np.concatenate([c.ravel() for c in path[1:-1]])

        def _apply_interior_positions_flat(new_flat: np.ndarray) -> None:
            for idx in range(npoints - 2):
                start = idx * ncoords
                path[idx + 1] = new_flat[start : start + ncoords].reshape(natoms, 3)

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

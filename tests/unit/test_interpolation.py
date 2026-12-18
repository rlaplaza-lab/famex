from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.mep.neb import IDPP
from scipy.spatial.distance import cdist

from famex.interpolation.strategies import (
    GeodesicInterpolation,
    IDPPInterpolation,
    LinearInterpolation,
    get_interpolation_strategy,
    idpp_energy_and_forces,
)

INTERP_EXACT_TOL = 1e-6
INTERP_ITERATIVE_TOL = 1e-3


def _bent_triatomic_endpoints() -> tuple[np.ndarray, np.ndarray]:
    """Bent triatomic geometry undergoing large internal rotation + bond stretch."""
    start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    end = np.array([[0.0, 0.0, 0.0], [-1.0, 0.4, 0.0], [-0.4, -1.1, 0.0]])
    return start, end


def _interior_distance_rms_error(
    path: list[np.ndarray],
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    d_start = cdist(start, start, metric="euclidean")
    d_end = cdist(end, end, metric="euclidean")
    npoints = len(path)
    sq_errors: list[float] = []
    tri = np.triu_indices(start.shape[0], k=1)
    for idx in range(1, npoints - 1):
        alpha = idx / (npoints - 1)
        target = (1.0 - alpha) * d_start + alpha * d_end
        actual = cdist(path[idx], path[idx], metric="euclidean")
        diff = actual[tri] - target[tri]
        sq_errors.append(float(np.mean(diff * diff)))
    return float(np.sqrt(np.mean(sq_errors)))


class TestLinearInterpolation:
    def test_linear_interpolation_basic(self):
        interp = LinearInterpolation()
        start, end = _bent_triatomic_endpoints()

        path = interp.interpolate(start, end, npoints=3)

        assert len(path) == 3
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)
        assert np.allclose(path[1], 0.5 * (start + end))

    def test_linear_interpolation_continuity(self):
        interp = LinearInterpolation()
        start, end = _bent_triatomic_endpoints()

        path = interp.interpolate(start, end, npoints=10)

        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)
        for idx, frame in enumerate(path):
            alpha = idx / (len(path) - 1)
            assert np.allclose(frame, (1.0 - alpha) * start + alpha * end)


class TestGeodesicInterpolation:
    def test_geodesic_improves_internal_distances_over_linear(self):
        start, end = _bent_triatomic_endpoints()
        lin_path = LinearInterpolation().interpolate(start, end, npoints=5)
        geo_path = GeodesicInterpolation().interpolate(start, end, npoints=5)

        assert len(geo_path) == 5
        assert np.allclose(geo_path[0], start, atol=INTERP_EXACT_TOL)
        assert np.allclose(geo_path[-1], end, atol=INTERP_EXACT_TOL)

        lin_err = _interior_distance_rms_error(lin_path, start, end)
        geo_err = _interior_distance_rms_error(geo_path, start, end)
        assert geo_err < 0.25 * lin_err
        for frame in geo_path[1:-1]:
            dmat = cdist(frame, frame, metric="euclidean")
            np.fill_diagonal(dmat, np.inf)
            assert float(dmat.min()) > 0.7

    def test_geodesic_distance_matrix(self):
        interp = GeodesicInterpolation()
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        dist_matrix = interp._get_distance_matrix(coords)

        assert dist_matrix.shape == (3, 3)
        assert np.allclose(dist_matrix[0, 1], 1.0)
        assert np.allclose(dist_matrix[0, 2], 1.0)
        assert np.allclose(dist_matrix[1, 2], np.sqrt(2.0))

    def test_refine_coordinates(self):
        interp = GeodesicInterpolation()
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        target_dists = np.array([[0.0, 2.0], [2.0, 0.0]])

        refined = interp._refine_coordinates(coords.copy(), target_dists, max_iter=5)

        assert refined.shape == coords.shape
        refined_dist = np.linalg.norm(refined[1] - refined[0])
        assert abs(refined_dist - 2.0) < abs(np.linalg.norm(coords[1] - coords[0]) - 2.0)


class TestIDPPInterpolation:
    def test_idpp_improves_internal_distances_over_linear(self):
        start, end = _bent_triatomic_endpoints()
        lin_path = LinearInterpolation().interpolate(start, end, npoints=5)
        idpp_path = IDPPInterpolation().interpolate(start, end, npoints=5)

        assert len(idpp_path) == 5
        assert np.allclose(idpp_path[0], start, atol=INTERP_EXACT_TOL)
        assert np.allclose(idpp_path[-1], end, atol=INTERP_EXACT_TOL)

        lin_obj = sum(
            idpp_energy_and_forces(
                lin_path[i],
                (1.0 - i / 4.0) * cdist(start, start) + (i / 4.0) * cdist(end, end),
            )[0]
            for i in range(1, 4)
        )
        idpp_obj = sum(
            idpp_energy_and_forces(
                idpp_path[i],
                (1.0 - i / 4.0) * cdist(start, start) + (i / 4.0) * cdist(end, end),
            )[0]
            for i in range(1, 4)
        )
        assert idpp_obj < 0.05 * lin_obj
        for frame in idpp_path[1:-1]:
            dmat = cdist(frame, frame, metric="euclidean")
            np.fill_diagonal(dmat, np.inf)
            assert float(dmat.min()) > 0.7

    def test_idpp_preserves_exact_endpoints_under_bond_stretch_and_bend(self):
        interp = IDPPInterpolation()
        start, end = _bent_triatomic_endpoints()

        path = interp.interpolate(start, end, npoints=7)

        assert len(path) == 7
        np.testing.assert_allclose(path[0], start, atol=1e-12)
        np.testing.assert_allclose(path[-1], end, atol=1e-12)


class TestInterpolationRegistry:
    def test_get_interpolation_strategy_linear(self):
        strategy = get_interpolation_strategy("linear")
        assert isinstance(strategy, LinearInterpolation)

    def test_get_interpolation_strategy_geodesic(self):
        strategy = get_interpolation_strategy("geodesic")
        assert isinstance(strategy, GeodesicInterpolation)

    def test_get_interpolation_strategy_idpp(self):
        strategy = get_interpolation_strategy("idpp")
        assert isinstance(strategy, IDPPInterpolation)

    def test_get_interpolation_strategy_case_insensitive(self):
        strategy1 = get_interpolation_strategy("LINEAR")
        strategy2 = get_interpolation_strategy("linear")
        strategy3 = get_interpolation_strategy("Linear")

        assert isinstance(strategy1, LinearInterpolation)
        assert isinstance(strategy2, LinearInterpolation)
        assert isinstance(strategy3, LinearInterpolation)

    def test_get_interpolation_strategy_unknown(self):
        with pytest.raises(ValueError, match="Unknown interpolation method"):
            get_interpolation_strategy("unknown_method")


class TestInterpolationPathQuality:
    @pytest.mark.parametrize(
        ("method", "tolerance"),
        [
            ("linear", INTERP_EXACT_TOL),
            ("geodesic", INTERP_ITERATIVE_TOL),  # Tightened from 1e-2
            ("idpp", INTERP_ITERATIVE_TOL),  # Tightened from 1e-2
        ],
    )
    def test_all_methods_preserve_endpoints(self, method, tolerance):
        strategy = get_interpolation_strategy(method)
        start, end = _bent_triatomic_endpoints()

        path = strategy.interpolate(start, end, npoints=7)

        assert np.allclose(path[0], start, atol=tolerance)
        assert np.allclose(path[-1], end, atol=tolerance)

    @pytest.mark.parametrize("method", ["linear", "geodesic", "idpp"])
    def test_all_methods_produce_correct_length(self, method):
        strategy = get_interpolation_strategy(method)
        start = np.array([[0.0, 0.0, 0.0]])
        end = np.array([[1.0, 0.0, 0.0]])

        for npoints in [3, 5, 10]:
            path = strategy.interpolate(start, end, npoints=npoints)
            assert len(path) == npoints

    def test_path_smoothness_linear(self):
        strategy = LinearInterpolation()
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

        path = strategy.interpolate(start, end, npoints=10)

        # Check that differences between consecutive points are similar
        # (indicating smoothness)
        for i in range(len(path) - 2):
            diff1 = np.linalg.norm(path[i + 1] - path[i])
            diff2 = np.linalg.norm(path[i + 2] - path[i + 1])

            # For linear interpolation, differences should be very similar
            assert abs(diff1 - diff2) < 1e-6

    def test_interpolation_with_different_system_sizes(self):
        strategy = LinearInterpolation()

        # Test with 1 atom
        start = np.array([[0.0, 0.0, 0.0]])
        end = np.array([[1.0, 0.0, 0.0]])
        path = strategy.interpolate(start, end, npoints=5)
        assert len(path) == 5
        assert path[0].shape == (1, 3)

        # Test with multiple atoms
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        path = strategy.interpolate(start, end, npoints=5)
        assert len(path) == 5
        assert path[0].shape == (3, 3)

    def test_idpp_180_degree_rotation_produces_finite_path(self):
        interp = IDPPInterpolation()
        start = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])

        path = interp.interpolate(start, end, npoints=5)
        assert len(path) == 5
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)
        for frame in path:
            assert np.isfinite(frame).all()
            assert float(np.linalg.norm(frame[1] - frame[0])) > 0.1

    @pytest.mark.parametrize("method", ["linear", "geodesic", "idpp"])
    def test_interpolation_validates_endpoint_shapes(self, method):
        strategy = get_interpolation_strategy(method)
        start = np.zeros((2, 3))
        end = np.zeros((3, 3))
        with pytest.raises(ValueError, match="matching shapes"):
            strategy.interpolate(start, end, npoints=4)

    def test_geodesic_large_system_stays_bounded_and_preserves_endpoints(self):
        rng = np.random.default_rng(42)
        start = rng.normal(scale=10.0, size=(300, 3))
        end = start + rng.normal(scale=0.3, size=(300, 3))
        interp = GeodesicInterpolation()

        path = interp.interpolate(start, end, npoints=4)
        assert len(path) == 4
        assert np.array_equal(path[0], start)
        assert np.array_equal(path[-1], end)
        for frame in path:
            assert np.isfinite(frame).all()
            assert float(np.max(np.abs(frame - start))) < 5.0

    def test_idpp_supports_2d_coordinates(self):
        start = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        end = np.array([[0.0, 0.0], [0.0, 1.0], [-1.0, 1.0]])
        interp = IDPPInterpolation(steps=20)
        path = interp.interpolate(start, end, npoints=5)
        assert len(path) == 5
        for frame in path:
            assert frame.shape == (3, 2)
            assert np.isfinite(frame).all()
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)

    def test_idpp_energy_and_forces_match_ase_and_reject_npoints_lt_2(self):
        rng = np.random.default_rng(42)
        positions = rng.normal(size=(5, 3))
        target = rng.uniform(0.8, 2.5, size=(5, 5))
        target = 0.5 * (target + target.T)
        np.fill_diagonal(target, 0.0)

        atoms = Atoms("H" * 5, positions=positions)
        atoms.calc = IDPP(target, mic=False)
        energy, forces = idpp_energy_and_forces(positions, target)
        assert energy == pytest.approx(atoms.get_potential_energy())
        np.testing.assert_allclose(forces, atoms.get_forces(), atol=1e-12)

        start = np.zeros((2, 3))
        end = np.ones((2, 3))
        for strategy in (LinearInterpolation(), GeodesicInterpolation(), IDPPInterpolation()):
            with pytest.raises(ValueError, match="at least 2 points"):
                strategy.interpolate(start, end, npoints=1)

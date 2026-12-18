from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.mep.neb import IDPP

from famex.interpolation.strategies import (
    GeodesicInterpolation,
    IDPPInterpolation,
    LinearInterpolation,
    get_interpolation_strategy,
    idpp_energy_and_forces,
)

INTERP_EXACT_TOL = 1e-6
INTERP_ITERATIVE_TOL = 1e-3


class TestLinearInterpolation:
    def test_linear_interpolation_basic(self):
        interp = LinearInterpolation()
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

        path = interp.interpolate(start, end, npoints=3)

        assert len(path) == 3
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)
        # Middle point should be average
        assert np.allclose(path[1], 0.5 * (start + end))

    def test_linear_interpolation_continuity(self):
        interp = LinearInterpolation()
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

        path = interp.interpolate(start, end, npoints=10)

        # Check endpoints
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)

        # Check that path is monotonic for each atom
        for atom_idx in range(len(start)):
            x_coords = [p[atom_idx, 0] for p in path]
            assert all(x_coords[i] <= x_coords[i + 1] for i in range(len(x_coords) - 1))


class TestGeodesicInterpolation:
    def test_geodesic_interpolation_basic(self):
        interp = GeodesicInterpolation()
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

        path = interp.interpolate(start, end, npoints=5)

        assert len(path) == 5
        # Tightened tolerance: geodesic interpolation should preserve endpoints more accurately
        assert np.allclose(path[0], start, atol=INTERP_ITERATIVE_TOL)
        assert np.allclose(path[-1], end, atol=INTERP_ITERATIVE_TOL)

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
        # Distance should be closer to target
        refined_dist = np.linalg.norm(refined[1] - refined[0])
        assert abs(refined_dist - 2.0) < abs(np.linalg.norm(coords[1] - coords[0]) - 2.0)


class TestIDPPInterpolation:
    def test_idpp_interpolation_basic(self):
        interp = IDPPInterpolation()
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

        path = interp.interpolate(start, end, npoints=5)

        assert len(path) == 5
        # Tightened tolerance: IDPP should preserve endpoints more accurately
        assert np.allclose(path[0], start, atol=INTERP_ITERATIVE_TOL)
        assert np.allclose(path[-1], end, atol=INTERP_ITERATIVE_TOL)

    def test_idpp_preserves_endpoints(self):
        interp = IDPPInterpolation()
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

        path = interp.interpolate(start, end, npoints=5)

        # First and last should be exact (not refined)
        assert np.allclose(path[0], start)
        assert np.allclose(path[-1], end)

    def test_get_distance_matrix(self):
        from scipy.spatial.distance import cdist

        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        dist_matrix = cdist(coords, coords, metric="euclidean")

        assert dist_matrix.shape == (2, 2)
        assert np.allclose(dist_matrix[0, 1], 1.0)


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
        start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        end = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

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

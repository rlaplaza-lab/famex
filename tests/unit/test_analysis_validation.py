"""Tests for analysis validation functions."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from famex.analysis.validation import validate_hessian
from famex.utils.hessian_ops import build_translation_rotation_basis, project_hessian


class TestValidateHessian:
    """Tests for validate_hessian function."""

    def test_validate_hessian_valid_symmetric(self):
        """Test validate_hessian with valid symmetric Hessian."""
        n = 9
        hessian = np.eye(n) * 2.0  # Identity matrix scaled

        results = validate_hessian(hessian)

        assert bool(results["is_valid"]) is True
        assert bool(results["is_symmetric"]) is True
        assert bool(results["has_nan"]) is False
        assert bool(results["has_inf"]) is False
        assert results["shape"] == (n, n)
        assert results["condition_number"] > 0

    def test_validate_hessian_non_square(self):
        """Test validate_hessian with non-square matrix."""
        rng = np.random.default_rng(0)
        hessian = rng.random((9, 6))

        results = validate_hessian(hessian, warn_on_issues=False)

        assert results["is_valid"] is False
        assert results["shape"] == (9, 6)

    def test_validate_hessian_with_nan(self):
        """Test validate_hessian with NaN values."""
        n = 9
        hessian = np.eye(n) * 2.0
        hessian[0, 0] = np.nan

        results = validate_hessian(hessian, warn_on_issues=False)
        assert results["is_valid"] is False
        assert results["has_nan"] is True
        assert results["has_inf"] is False

    def test_validate_hessian_with_inf(self):
        """Test validate_hessian with Inf values."""
        n = 9
        hessian = np.eye(n) * 2.0
        hessian[0, 0] = np.inf

        results = validate_hessian(hessian, warn_on_issues=False)
        assert results["is_valid"] is False
        assert results["has_nan"] is False
        assert results["has_inf"] is True

    def test_validate_hessian_asymmetric(self):
        """Test validate_hessian with asymmetric matrix."""
        n = 9
        hessian = np.eye(n) * 2.0
        hessian[0, 1] = 0.1  # Make asymmetric

        results = validate_hessian(hessian, tolerance_symmetry=1e-3, warn_on_issues=False)

        assert bool(results["is_symmetric"]) is False
        assert results["max_asymmetry"] > 0
        assert bool(results["is_valid"]) is False

    def test_validate_hessian_ill_conditioned(self):
        """Test validate_hessian with ill-conditioned matrix."""
        n = 9
        hessian = np.eye(n)
        hessian[0, 0] = 1e20
        hessian[1, 1] = 1e-20  # Very ill-conditioned

        results = validate_hessian(hessian, max_condition_number=1e18, warn_on_issues=False)

        assert results["condition_number"] > 1e18
        assert results["is_valid"] is True  # Still valid, just ill-conditioned

    def test_validate_hessian_no_finite_eigenvalues(self):
        """All-zero Hessian has no non-zero vibrational eigenvalues."""
        n = 9
        hessian = np.zeros((n, n))

        with patch("famex.analysis.validation.logger") as mock_logger:
            results = validate_hessian(hessian, warn_on_issues=True)
            assert mock_logger.warning.called
            msg = str(mock_logger.warning.call_args[0][0])
            assert "no non-zero vibrational eigenvalues" in msg
        assert results["is_valid"] is False
        assert results["has_nan"] is False
        assert results["has_inf"] is False
        assert results["condition_number"] == float("inf")

    def test_validate_hessian_non_2d_and_empty(self):
        """1D, 3D, and empty Hessians should be marked invalid without raising."""
        for bad in (np.zeros(9), np.zeros((3, 3, 3)), np.zeros((0, 0))):
            results = validate_hessian(bad, warn_on_issues=False)
            assert results["is_valid"] is False
            assert results["shape"] == bad.shape

    def test_validate_hessian_with_noise_estimates(self):
        """Test validate_hessian with noise estimates."""
        n = 9
        hessian = np.eye(n) * 2.0

        results = validate_hessian(
            hessian,
            estimated_noise=0.02,  # High noise
            force_noise_estimate=0.002,  # High force noise
            warn_on_issues=False,
        )

        assert bool(results["is_valid"]) is True
        assert results["estimated_noise"] == 0.02
        assert results["force_noise_estimate"] == 0.002

    def test_validate_hessian_warnings(self):
        """Test validate_hessian warning behavior."""
        n = 9
        hessian = np.eye(n)
        hessian[0, 1] = 0.1  # Asymmetric

        with patch("famex.analysis.validation.logger") as mock_logger:
            results = validate_hessian(hessian, tolerance_symmetry=1e-3, warn_on_issues=True)

            # Should have logged warnings for asymmetry
            assert mock_logger.warning.called
            assert bool(results["is_symmetric"]) is False

    def test_validate_hessian_no_warnings(self):
        """Test validate_hessian without warnings."""
        n = 9
        hessian = np.eye(n) * 2.0

        with patch("famex.analysis.validation.logger") as mock_logger:
            validate_hessian(hessian, warn_on_issues=False)

            # Should not have logged warnings
            mock_logger.warning.assert_not_called()

    def test_validate_hessian_high_noise_warning(self):
        """Test validate_hessian with high noise that triggers warning."""
        n = 9
        hessian = np.eye(n) * 2.0

        with patch("famex.analysis.validation.logger") as mock_logger:
            validate_hessian(
                hessian,
                estimated_noise=0.02,  # Above HIGH_NOISE_THRESHOLD (0.01)
                warn_on_issues=True,
            )

            # Should have logged warning about high noise
            assert mock_logger.warning.called

    def test_validate_hessian_high_force_noise_warning(self):
        """Test validate_hessian with high force noise that triggers warning."""
        n = 9
        hessian = np.eye(n) * 2.0

        with patch("famex.analysis.validation.logger") as mock_logger:
            validate_hessian(
                hessian,
                force_noise_estimate=0.002,  # Above HIGH_FORCE_NOISE_THRESHOLD (1e-3)
                warn_on_issues=True,
            )

            # Should have logged warning about high force noise
            assert mock_logger.warning.called

    def test_projected_condition_number_with_geometry(self):
        """Projected vibrational block is well-conditioned; raw Cartesian is not."""
        positions = np.array(
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            dtype=np.float64,
        )
        masses = np.array([16.0, 1.0, 1.0], dtype=np.float64)
        hessian = project_hessian(
            np.eye(9) * 2.0, build_translation_rotation_basis(positions, masses)
        )

        results_raw = validate_hessian(hessian, warn_on_issues=False)
        assert results_raw["condition_number"] > 1e10

        with patch("famex.analysis.validation.logger") as mock_logger:
            results_proj = validate_hessian(
                hessian, positions=positions, masses=masses, warn_on_issues=True
            )
            mock_logger.warning.assert_not_called()

        assert results_proj["condition_number"] < 10.0
        assert bool(results_proj["is_valid"]) is True

    def test_empty_vibrational_subspace_no_warning(self):
        """Single atom has only translations; empty vib block must not warn."""
        positions = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        masses = np.array([1.0], dtype=np.float64)

        with patch("famex.analysis.validation.logger") as mock_logger:
            results = validate_hessian(
                np.zeros((3, 3)),
                positions=positions,
                masses=masses,
                warn_on_issues=True,
            )
            mock_logger.warning.assert_not_called()

        assert results["condition_number"] == 0.0
        assert bool(results["is_valid"]) is True

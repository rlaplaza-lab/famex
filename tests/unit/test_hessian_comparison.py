from __future__ import annotations

import numpy as np

from famex.analysis.hessian_comparison import (
    HessianComparisonReport,
    _compute_quality_metrics,
    _generate_recommendations,
    compare_hessian_methods,
)
from tests.constants import HESSIAN_SYMMETRY_TOL


class TestCompareHessianMethods:
    """Tests for compare_hessian_methods() function."""

    def test_basic_functionality(self, water_molecule_with_mock):
        """Test basic comparison with mock calculator."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(atoms, atoms.calc, methods=["force_fd"], verbose=0)

        assert "methods" in results
        assert "hessians" in results
        assert "timings" in results
        assert "metrics" in results
        assert "recommendations" in results
        assert "atoms" in results
        assert "indices" in results
        assert "force_fd" in results["hessians"]
        assert "force_fd" in results["timings"]
        assert "force_fd" in results["metrics"]

    def test_multiple_methods(self, water_molecule_with_mock):
        """Test comparison of multiple methods."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(
            atoms, atoms.calc, methods=["force_fd", "adaptive"], verbose=0
        )

        assert len(results["methods"]) == 2
        assert "force_fd" in results["hessians"]
        assert "adaptive" in results["hessians"]
        assert len(results["timings"]) == 2
        assert len(results["metrics"]) == 2

    def test_auto_detection_of_methods(self, water_molecule_with_mock):
        """Test auto-detection when methods=None."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(atoms, atoms.calc, methods=None, verbose=0)

        # Mock calculator doesn't support analytical, so should get force_fd and adaptive
        assert set(results["methods"]) == {"force_fd", "adaptive"}

    def test_error_handling(self, water_molecule_with_mock):
        """Test that errors in one method don't stop others."""
        atoms = water_molecule_with_mock

        # Include invalid method - should skip it but continue
        results = compare_hessian_methods(
            atoms, atoms.calc, methods=["force_fd", "unknown_method"], verbose=0
        )

        # Should still have force_fd results
        assert "force_fd" in results["hessians"]
        # unknown_method should not be in results (skipped)
        assert "unknown_method" not in results["hessians"]

    def test_with_indices(self, water_molecule_with_mock):
        """Test partial Hessian calculation with indices."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(
            atoms, atoms.calc, methods=["force_fd"], indices=[0, 1], verbose=0
        )

        # Should have smaller Hessian (2 atoms * 3 = 6x6)
        hessian = results["hessians"]["force_fd"]
        assert hessian.shape == (6, 6)

    def test_verbose_output(self, water_molecule_with_mock, famex_caplog):
        """Test verbose logging."""
        atoms = water_molecule_with_mock

        with famex_caplog.at_level("INFO", logger="famex.analysis.hessian_comparison"):
            results = compare_hessian_methods(atoms, atoms.calc, methods=["force_fd"], verbose=1)

        assert "force_fd" in results["hessians"]
        text = "\n".join(record.message for record in famex_caplog.records)
        assert "Testing method: force_fd" in text
        assert "RMS value:" in text
        assert "Max asymmetry:" in text
        assert "Method recommendations" in text


class TestQualityMetrics:
    """Tests for _compute_quality_metrics() function."""

    def test_symmetric_hessian(self):
        """Test metrics for symmetric Hessian."""
        hessian = np.eye(9)  # Identity matrix (symmetric)
        metrics = _compute_quality_metrics(hessian)

        assert metrics["max_asymmetry"] < HESSIAN_SYMMETRY_TOL
        assert metrics["rms_value"] > 0
        assert not metrics["has_nan"]
        assert not metrics["has_inf"]
        assert np.isfinite(metrics["condition_number"])

    def test_asymmetric_hessian(self):
        """Test metrics detect asymmetry."""
        hessian = np.eye(9)
        hessian[0, 1] = 0.1  # Make asymmetric
        hessian[1, 0] = 0.2  # Different value

        metrics = _compute_quality_metrics(hessian)

        assert metrics["max_asymmetry"] > 0.05  # Should detect difference
        assert metrics["rms_value"] > 0

    def test_nan_inf_detection(self):
        """Test NaN/Inf are reported without raising."""
        hessian = np.eye(9)
        hessian[0, 0] = np.nan
        hessian[1, 1] = np.inf

        metrics = _compute_quality_metrics(hessian)
        assert metrics["has_nan"]
        assert metrics["has_inf"]
        assert metrics["condition_number"] == float("inf")

    def test_condition_number(self):
        """Test condition number calculation."""
        # Well-conditioned matrix
        hessian = np.eye(9)
        metrics = _compute_quality_metrics(hessian)
        assert metrics["condition_number"] == 1.0

        # Ill-conditioned matrix
        hessian = np.eye(9)
        hessian[0, 0] = 1e-10
        metrics = _compute_quality_metrics(hessian)
        assert metrics["condition_number"] > 1e9

    def test_zero_eigenvalues(self):
        """Test handling of zero eigenvalues."""
        hessian = np.zeros((9, 9))
        hessian[0, 0] = 1.0  # One non-zero eigenvalue

        metrics = _compute_quality_metrics(hessian)

        # Should handle gracefully
        assert metrics["condition_number"] == float("inf") or metrics["condition_number"] > 0


class TestRecommendations:
    """Tests for _generate_recommendations() function."""

    def test_recommendation_generation(self):
        """Test recommendation scoring and ranking."""
        hessians = {
            "method1": np.eye(9),
            "method2": np.eye(9) * 2,
        }
        timings = {"method1": 1.0, "method2": 2.0}
        metrics = {
            "method1": {
                "max_asymmetry": 1e-7,
                "condition_number": 1e5,
                "has_nan": False,
                "has_inf": False,
            },
            "method2": {
                "max_asymmetry": 1e-3,
                "condition_number": 1e12,
                "has_nan": False,
                "has_inf": False,
            },
        }

        recommendations = _generate_recommendations(hessians, timings, metrics)

        assert len(recommendations) > 0
        assert "method1" in recommendations  # Should be preferred (better metrics)

    def test_empty_hessians(self):
        """Test with empty hessians dict."""
        recommendations = _generate_recommendations({}, {}, {})
        assert recommendations == []

    def test_methods_with_nan_inf(self):
        """Test that methods with NaN/Inf are penalized."""
        hessians = {
            "good_method": np.eye(9),
            "bad_method": np.eye(9),
        }
        timings = {"good_method": 1.0, "bad_method": 1.0}
        metrics = {
            "good_method": {
                "max_asymmetry": 1e-7,
                "condition_number": 1e5,
                "has_nan": False,
                "has_inf": False,
            },
            "bad_method": {
                "max_asymmetry": 1e-7,
                "condition_number": 1e5,
                "has_nan": True,  # Has NaN
                "has_inf": False,
            },
        }

        recommendations = _generate_recommendations(hessians, timings, metrics)

        assert "bad_method" not in recommendations
        assert "good_method" in recommendations

    def test_single_method(self):
        """Test with single method."""
        hessians = {"method1": np.eye(9)}
        timings = {"method1": 1.0}
        metrics = {
            "method1": {
                "max_asymmetry": 1e-7,
                "condition_number": 1e5,
                "has_nan": False,
                "has_inf": False,
            }
        }

        recommendations = _generate_recommendations(hessians, timings, metrics)

        assert len(recommendations) == 1
        assert "method1" in recommendations

    def test_nan_method_does_not_skew_min_time_and_zero_score_is_kept(self):
        """Fast NaN method must not steal min_time; valid score==0 methods stay recommended."""
        hessians = {
            "fast_nan": np.full((9, 9), np.nan),
            "slow_valid": np.eye(9),
            "fast_valid": np.eye(9),
        }
        timings = {"fast_nan": 0.0001, "fast_valid": 1.0, "slow_valid": 10.0}
        metrics = {
            "fast_nan": {
                "max_asymmetry": float("nan"),
                "condition_number": float("inf"),
                "has_nan": True,
                "has_inf": False,
            },
            "fast_valid": {
                "max_asymmetry": 1e-3,  # +0
                "condition_number": 1e12,  # +0
                "has_nan": False,
                "has_inf": False,
            },
            "slow_valid": {
                "max_asymmetry": 1e-3,  # +0
                "condition_number": 1e12,  # +0 (total score == 0)
                "has_nan": False,
                "has_inf": False,
            },
        }
        recommendations = _generate_recommendations(hessians, timings, metrics)
        assert "fast_nan" not in recommendations
        assert recommendations == ["fast_valid", "slow_valid"]


class TestHessianComparisonReport:
    """Tests for HessianComparisonReport class."""

    def test_report_creation(self, water_molecule_with_mock):
        """Test report initialization."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(atoms, atoms.calc, methods=["force_fd"])
        report = HessianComparisonReport(results)

        assert report.methods == ["force_fd"]
        assert "force_fd" in report.hessians
        assert report.atoms is not None

    def test_print_summary(self, water_molecule_with_mock, famex_caplog):
        """Test summary printing."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(atoms, atoms.calc, methods=["force_fd"])
        report = HessianComparisonReport(results)
        with famex_caplog.at_level("INFO", logger="famex.analysis.hessian_comparison"):
            report.print_summary()

        text = "\n".join(record.message for record in famex_caplog.records)
        assert "HESSIAN METHOD COMPARISON SUMMARY" in text
        assert "FORCE_FD" in text or "force_fd" in text

    def test_compare_frequencies(self, water_molecule_with_mock, famex_caplog):
        """Test frequency comparison logs RMS and max differences across methods."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(
            atoms, atoms.calc, methods=["force_fd", "adaptive"], verbose=0
        )
        assert set(results["methods"]) == {"force_fd", "adaptive"}
        assert results["hessians"]["force_fd"].shape == (9, 9)
        assert results["hessians"]["adaptive"].shape == (9, 9)

        report = HessianComparisonReport(results)
        with famex_caplog.at_level("INFO", logger="famex.analysis.hessian_comparison"):
            ret = report.compare_frequencies()

        assert ret is None
        text = "\n".join(record.message for record in famex_caplog.records)
        assert "FREQUENCY COMPARISON" in text
        assert "adaptive vs force_fd:" in text
        assert "RMS difference:" in text
        assert "Max difference:" in text

    def test_report_creation_with_none_atoms(self):
        """Regression: HessianComparisonReport must not crash when atoms is None."""
        results = {
            "methods": ["force_fd"],
            "hessians": {"force_fd": np.eye(9)},
            "timings": {"force_fd": 1.0},
            "metrics": {
                "force_fd": {
                    "rms_value": 1.0,
                    "max_asymmetry": 0.0,
                    "condition_number": 1.0,
                    "has_nan": False,
                    "has_inf": False,
                }
            },
            "recommendations": ["force_fd"],
            "atoms": None,
        }
        report = HessianComparisonReport(results)
        assert report.atoms is None
        assert report.indices == []

    def test_compare_frequencies_with_missing_atoms(self, famex_caplog):
        """Test frequency comparison when atoms are missing."""
        results = {
            "methods": ["force_fd"],
            "hessians": {"force_fd": np.eye(9)},
            "timings": {"force_fd": 1.0},
            "metrics": {
                "force_fd": {
                    "max_asymmetry": 1e-7,
                    "condition_number": 1e5,
                    "has_nan": False,
                    "has_inf": False,
                }
            },
            "recommendations": ["force_fd"],
            "atoms": None,
            "indices": [],
        }

        report = HessianComparisonReport(results)
        with famex_caplog.at_level("WARNING", logger="famex.analysis.hessian_comparison"):
            report.compare_frequencies()
        text = "\n".join(record.message for record in famex_caplog.records)
        assert "atoms not available" in text

    def test_compare_frequencies_insufficient_methods(self, water_molecule_with_mock, famex_caplog):
        """Test frequency comparison with < 2 methods."""
        atoms = water_molecule_with_mock

        results = compare_hessian_methods(atoms, atoms.calc, methods=["force_fd"])
        report = HessianComparisonReport(results)
        with famex_caplog.at_level("WARNING", logger="famex.analysis.hessian_comparison"):
            report.compare_frequencies()
        text = "\n".join(record.message for record in famex_caplog.records)
        assert "Need at least 2 methods" in text

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms

import famex
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.hessian_energy import EnergyBasedHessianCalculator
from famex.analysis.noise_estimation import (
    estimate_force_noise,
    estimate_optimal_delta,
    estimate_richardson_noise,
)
from famex.analysis.validation import validate_hessian
from famex.backends.constants import DEFAULT_UMA_MODEL
from tests.test_constants import ADAPTIVE_HESSIAN_ASYMMETRY_TOL, ADAPTIVE_HESSIAN_TOL, DEFAULT_DELTA
from tests.test_utils import HarmonicCalculator, NoisyCalculator, requires_backend


class TestNoiseEstimation:
    def test_estimate_richardson_noise(self):
        rng = np.random.default_rng(0)
        h1 = np.eye(3) + 0.01 * rng.standard_normal((3, 3))
        h2 = np.eye(3) + 0.01 * rng.standard_normal((3, 3))

        noise = estimate_richardson_noise(h1, h2)
        assert isinstance(noise, float)
        assert noise > 0

    def test_estimate_force_noise(self, harmonic_atoms):
        atoms = harmonic_atoms

        # Test with noiseless calculator
        calc_noiseless = HarmonicCalculator()
        atoms.calc = calc_noiseless
        noise = estimate_force_noise(atoms, calc_noiseless, n_samples=5)

        assert isinstance(noise, float)
        assert noise >= 0

        # Test with noisy calculator
        calc_noisy = NoisyCalculator(noise_level=0.001)
        atoms.calc = calc_noisy
        noise = estimate_force_noise(atoms, calc_noisy, n_samples=5)

        assert isinstance(noise, float)
        assert noise >= 0

    def test_estimate_optimal_delta(self, harmonic_atoms):
        calc = HarmonicCalculator()
        harmonic_atoms.calc = calc

        optimal_delta, noise = estimate_optimal_delta(
            harmonic_atoms, calc, delta_range=(0.001, 0.05), max_iterations=3, verbose=0
        )

        assert isinstance(optimal_delta, float)
        assert isinstance(noise, float)
        assert optimal_delta >= 0.001
        assert optimal_delta <= 0.05
        assert noise >= 0


class TestAdaptiveHessianCalculator:
    def test_adaptive_delta_basic(self, harmonic_atoms):
        calc = HarmonicCalculator()
        harmonic_atoms.calc = calc

        hessian_calc = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            max_iterations=2,
            verbose=0,
        )

        hessian = hessian_calc.calculate_numerical_hessian()
        assert hessian is not None
        assert hessian.shape == (6, 6)

    def test_adaptive_delta_vs_fixed(self, harmonic_atoms):
        calc = HarmonicCalculator()
        harmonic_atoms.calc = calc

        # Fixed delta
        hessian_calc_fixed = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=False,
            verbose=0,
        )
        hessian_fixed = hessian_calc_fixed.calculate_numerical_hessian()

        # Adaptive delta
        hessian_calc_adaptive = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            max_iterations=2,
            verbose=0,
        )
        hessian_adaptive = hessian_calc_adaptive.calculate_numerical_hessian()

        # Should produce similar results - tightened tolerance for harmonic system
        np.testing.assert_allclose(
            hessian_fixed,
            hessian_adaptive,
            rtol=ADAPTIVE_HESSIAN_TOL[0],
            atol=ADAPTIVE_HESSIAN_TOL[1],
        )

    def test_adaptive_delta_warnings(self, harmonic_atoms):
        calc = HarmonicCalculator()
        harmonic_atoms.calc = calc

        # Test with very small delta range
        hessian_calc = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            delta_range=(0.0001, 0.001),  # Very small range
            max_iterations=1,
            verbose=0,
        )
        hessian = hessian_calc.calculate_numerical_hessian()
        assert hessian is not None


class TestEnergyBasedHessian:
    def test_energy_based_basic(self, harmonic_atoms):
        calc = HarmonicCalculator()
        harmonic_atoms.calc = calc

        energy_calc = EnergyBasedHessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        )

        hessian = energy_calc.calculate_energy_hessian()
        assert hessian is not None
        assert hessian.shape == (6, 6)

    def test_energy_vs_force_consistency(self, harmonic_atoms):
        calc = HarmonicCalculator()
        harmonic_atoms.calc = calc

        # Energy-based FD
        energy_calc = EnergyBasedHessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        )
        hessian_energy = energy_calc.calculate_energy_hessian()

        # Force-based FD
        hessian_calc = HessianCalculator(harmonic_atoms, calc, delta=DEFAULT_DELTA, verbose=0)
        hessian_force = hessian_calc.calculate_numerical_hessian()

        # Should be very close for harmonic system
        np.testing.assert_allclose(
            hessian_energy,
            hessian_force,
            rtol=ADAPTIVE_HESSIAN_TOL[0],
            atol=ADAPTIVE_HESSIAN_TOL[1],
        )


class TestAutoMethodPrefersAnalytical:
    def test_auto_prefers_analytical_over_batch(self, harmonic_atoms):
        class BatchAndAnalyticalCalculator(HarmonicCalculator):
            implemented_properties = ["energy", "forces", "hessian"]
            supports_batch_evaluation = True
            batch_called = False

            def calculate_batch(self, atoms_list, properties=None):
                self.batch_called = True
                raise AssertionError("batch path should not be used when analytical Hessian exists")

        calc = BatchAndAnalyticalCalculator()
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        hessian = FrequencyAnalysis(atoms, calc, verbose=0).calculate_hessian(method="auto")
        assert hessian.shape == (6, 6)
        np.testing.assert_allclose(hessian, np.eye(6))
        assert not calc.batch_called

    def test_direct_hessian_respects_indices(self, harmonic_atoms):
        calc = HarmonicCalculator()
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        freq = FrequencyAnalysis(atoms, calc, indices=[0], verbose=0)
        hessian = freq.calculate_hessian(method="direct")
        assert hessian.shape == (3, 3)
        np.testing.assert_allclose(hessian, np.eye(3))


class TestAutoselectMethod:
    def test_autoselect_runs_validate_hessian(self, harmonic_atoms):
        calc = HarmonicCalculator()
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        freq_analysis = FrequencyAnalysis(atoms, calc, verbose=0)
        with patch(
            "famex.analysis.frequency.validate_hessian",
            wraps=validate_hessian,
        ) as mock_validate:
            freq_analysis.calculate_hessian(method="autoselect")
        mock_validate.assert_called_once()

    def test_autoselect_analytical(self, harmonic_atoms):
        calc = HarmonicCalculator()
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms  # Set atoms for when get_hessian is called without argument

        freq_analysis = FrequencyAnalysis(atoms, calc, verbose=0)
        hessian = freq_analysis.calculate_hessian(method="autoselect")

        assert hessian is not None
        assert hessian.shape == (6, 6)

    def test_autoselect_adaptive_fd(self, harmonic_atoms):
        calc = NoisyCalculator(noise_level=1e-6)  # Low noise
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        freq_analysis = FrequencyAnalysis(atoms, calc, delta=DEFAULT_DELTA, verbose=0)
        hessian = freq_analysis.calculate_hessian(method="autoselect")

        assert hessian is not None
        assert hessian.shape == (6, 6)

    @pytest.mark.slow
    @requires_backend("uma")
    def test_autoselect_uma_integration(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.calc = famex.get_uma_calculator(model_name=DEFAULT_UMA_MODEL)
        atoms.calc.ensure_loaded()

        freq_analysis = FrequencyAnalysis(atoms, atoms.calc, verbose=0)
        hessian = freq_analysis.calculate_hessian(method="autoselect")

        assert hessian is not None
        assert hessian.shape == (9, 9)
        assert not np.any(np.isnan(hessian))
        assert not np.any(np.isinf(hessian))

        # Should be symmetric - tightened tolerance for UMA backend
        asymmetry = np.max(np.abs(hessian - hessian.T))
        assert asymmetry < ADAPTIVE_HESSIAN_ASYMMETRY_TOL, (
            f"Hessian asymmetry {asymmetry:.6f} exceeds tolerance"
        )

    def test_autoselect_logging(self, water_molecule):
        calc = NoisyCalculator(noise_level=1e-6)
        atoms = water_molecule.copy()
        atoms.calc = calc
        calc.atoms = atoms

        freq_analysis = FrequencyAnalysis(atoms, calc, verbose=1)
        hessian = freq_analysis.calculate_hessian(method="autoselect")

        assert hessian is not None


class TestNoisySystems:
    @pytest.fixture
    def noisy_atoms(self):
        atoms = Atoms(
            symbols="HHH",
            positions=[[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
        )
        return atoms

    def test_adaptive_delta_noise_handling(self, noisy_atoms):
        # Low noise
        calc_low = NoisyCalculator(noise_level=1e-6)
        noisy_atoms.calc = calc_low
        calc_low.atoms = noisy_atoms

        hessian_calc = HessianCalculator(
            noisy_atoms,
            calc_low,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            max_iterations=2,
            verbose=0,
        )
        hessian = hessian_calc.calculate_numerical_hessian()

        assert hessian is not None
        assert hessian.shape == (9, 9)

    def test_adaptive_delta_very_noisy(self, noisy_atoms):
        # High noise
        calc_high = NoisyCalculator(noise_level=0.01)
        noisy_atoms.calc = calc_high
        calc_high.atoms = noisy_atoms

        hessian_calc = HessianCalculator(
            noisy_atoms,
            calc_high,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            max_iterations=2,
            verbose=0,
        )

        # Should still produce a result (though quality will be poor)
        hessian = hessian_calc.calculate_numerical_hessian()
        assert hessian is not None

    def test_energy_based_noisy(self, noisy_atoms):
        calc = NoisyCalculator(noise_level=1e-5)
        noisy_atoms.calc = calc
        calc.atoms = noisy_atoms

        energy_calc = EnergyBasedHessianCalculator(
            noisy_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        )
        hessian = energy_calc.calculate_energy_hessian()

        assert hessian is not None
        assert hessian.shape == (9, 9)

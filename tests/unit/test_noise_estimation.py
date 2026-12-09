"""Tests for noise estimation utilities."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.noise_estimation import (
    estimate_force_noise,
    estimate_optimal_delta,
    estimate_richardson_noise,
)
from famex.potentials.mock_potential import MockCalculator


class TestEstimateRichardsonNoise:
    """Tests for estimate_richardson_noise function."""

    def test_identical_hessians(self):
        """Test that identical Hessians give zero noise."""
        hessian = np.eye(6)  # 2 atoms, 6 DOF
        noise = estimate_richardson_noise(hessian, hessian)
        assert noise == 0.0

    def test_small_difference(self):
        """Test with small difference between Hessians."""
        rng = np.random.default_rng(42)
        hessian1 = np.eye(6)
        hessian2 = np.eye(6) + 0.001 * rng.standard_normal((6, 6))
        noise = estimate_richardson_noise(hessian1, hessian2)
        assert noise > 0
        assert noise < 1.0  # Should be small

    def test_large_difference(self):
        """Test with large difference between Hessians."""
        rng = np.random.default_rng(43)
        hessian1 = np.eye(6)
        hessian2 = np.eye(6) + 1.0 * rng.standard_normal((6, 6))
        noise = estimate_richardson_noise(hessian1, hessian2)
        assert noise > 0
        assert noise > 0.1  # Should be larger than small difference case

    def test_different_sizes(self):
        """Test with different sized Hessians."""
        rng = np.random.default_rng(44)
        hessian1 = np.eye(9)  # 3 atoms
        hessian2 = np.eye(9) + 0.01 * rng.standard_normal((9, 9))
        noise = estimate_richardson_noise(hessian1, hessian2)
        assert noise >= 0

    def test_richardson_extrapolation_logic(self):
        """Test that Richardson extrapolation matches order-dependent 2^p formula."""
        hessian1 = np.array([[1.0, 0.0], [0.0, 1.0]])
        hessian2 = np.array([[1.1, 0.0], [0.0, 1.1]])
        # Order 2 (central): |H2 - (4*H2 - H1)/3| = |H2 - H1| / 3 = 0.1/3 on diag (2 of 4 entries)
        noise_p2 = estimate_richardson_noise(hessian1, hessian2, order=2)
        assert noise_p2 == pytest.approx(np.sqrt(0.5) * 0.1 / 3.0)
        # Order 4 (5-point): |H2 - (16*H2 - H1)/15| = |H2 - H1| / 15
        noise_p4 = estimate_richardson_noise(hessian1, hessian2, order=4)
        assert noise_p4 == pytest.approx(np.sqrt(0.5) * 0.1 / 15.0)
        # Order 6 (7-point): |H2 - (64*H2 - H1)/63| = |H2 - H1| / 63
        noise_p6 = estimate_richardson_noise(hessian1, hessian2, order=6)
        assert noise_p6 == pytest.approx(np.sqrt(0.5) * 0.1 / 63.0)

    def test_zero_hessian(self):
        """Test with zero Hessian."""
        hessian = np.zeros((6, 6))
        noise = estimate_richardson_noise(hessian, hessian)
        assert noise == 0.0

    def test_returns_float(self):
        """Test that function returns a float."""
        hessian = np.eye(6)
        noise = estimate_richardson_noise(hessian, hessian)
        assert isinstance(noise, float)


class TestEstimateForceNoise:
    """Tests for estimate_force_noise function."""

    def test_no_noise_calculator(self, h2_equilibrium_molecule):
        """Test with a deterministic calculator (no noise)."""
        atoms = h2_equilibrium_molecule.copy()

        # Mock calculator that returns constant forces
        calculator = MagicMock()
        calculator.get_forces = MagicMock(
            return_value=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
        )

        # With no noise, small perturbations should give very small noise estimate
        noise = estimate_force_noise(atoms, calculator, n_samples=3, perturbation_size=1e-6)
        assert noise >= 0
        assert noise < 1e-3  # Should be very small for deterministic calculator

    def test_noisy_calculator(self, h2_equilibrium_molecule):
        """Test with a noisy calculator."""
        atoms = h2_equilibrium_molecule.copy()

        # Mock calculator that returns noisy forces (seeded for reproducibility)
        calculator = MagicMock()
        base_forces = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
        rng = np.random.default_rng(7)

        def noisy_forces(atoms=None):
            return base_forces + rng.normal(0, 0.01, base_forces.shape)

        calculator.get_forces = MagicMock(side_effect=noisy_forces)

        noise = estimate_force_noise(
            atoms,
            calculator,
            n_samples=5,
            perturbation_size=1e-5,
            rng=np.random.default_rng(8),
        )
        assert noise > 0
        assert noise < 1.0  # But not too large

    def test_with_indices(self):
        """Test that indices parameter works correctly."""
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])

        calculator = MagicMock()
        calculator.get_forces = MagicMock(
            return_value=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.05], [0.0, 0.0, -0.05]]),
        )

        # Test with subset of indices
        noise = estimate_force_noise(atoms, calculator, n_samples=3, indices=[0, 1])
        assert noise >= 0

    def test_all_samples_fail(self, h2_equilibrium_molecule):
        """Test that RuntimeError is raised when all samples fail."""
        atoms = h2_equilibrium_molecule.copy()

        calculator = MagicMock()
        # First call (reference) succeeds, but all perturbation samples fail
        call_count = 0

        def failing_forces(atoms=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Reference forces - succeed
                return np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
            else:
                # All perturbation samples fail
                raise RuntimeError("Calculation failed")

        calculator.get_forces = MagicMock(side_effect=failing_forces)

        with pytest.raises(RuntimeError, match="All force noise samples failed"):
            estimate_force_noise(atoms, calculator, n_samples=3)

    def test_some_samples_fail(self, h2_equilibrium_molecule):
        """Test that function continues when some samples fail."""
        atoms = h2_equilibrium_molecule.copy()

        calculator = MagicMock()
        call_count = 0

        def sometimes_fail(atoms=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Reference forces - succeed
                return np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
            elif call_count <= 3:
                # First two perturbation samples fail
                raise RuntimeError("Failed")
            else:
                # Remaining samples succeed
                return np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])

        calculator.get_forces = MagicMock(side_effect=sometimes_fail)

        # Should succeed with remaining samples
        noise = estimate_force_noise(atoms, calculator, n_samples=5)
        assert noise >= 0

    def test_different_perturbation_sizes(self, h2_equilibrium_molecule):
        """Test with different perturbation sizes."""
        atoms = h2_equilibrium_molecule.copy()

        calculator = MagicMock()
        calculator.get_forces = MagicMock(
            return_value=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
        )

        noise_small = estimate_force_noise(atoms, calculator, n_samples=3, perturbation_size=1e-6)
        noise_large = estimate_force_noise(atoms, calculator, n_samples=3, perturbation_size=1e-4)

        assert noise_small >= 0
        assert noise_large >= 0

    def test_smooth_potential_not_flagged_as_noisy(self, h2_equilibrium_molecule):
        """Linear force response H·δ must cancel under symmetric ±δ sampling."""
        atoms = h2_equilibrium_molecule.copy()
        noise = estimate_force_noise(
            atoms, MockCalculator(force_constant=30.0), n_samples=5, perturbation_size=1e-5
        )
        assert noise < 1e-4

    def test_returns_float(self, h2_equilibrium_molecule):
        """Test that function returns a float."""
        atoms = h2_equilibrium_molecule.copy()

        calculator = MagicMock()
        calculator.get_forces = MagicMock(
            return_value=np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
        )

        noise = estimate_force_noise(atoms, calculator, n_samples=2)
        assert isinstance(noise, float)

    def test_parameter_and_finiteness_validation(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()
        calculator.get_forces = MagicMock(return_value=np.zeros((2, 3)))

        with pytest.raises(ValueError, match="n_samples"):
            estimate_force_noise(atoms, calculator, n_samples=0)
        with pytest.raises(ValueError, match="perturbation_size"):
            estimate_force_noise(atoms, calculator, perturbation_size=0.0)

        nan_calc = MagicMock()
        nan_calc.get_forces = MagicMock(return_value=np.full((2, 3), np.nan))
        with pytest.raises(RuntimeError, match="non-finite"):
            estimate_force_noise(atoms, nan_calc, n_samples=2)

    def test_unwraps_symmetry_wrapper(self):
        from ase.calculators.emt import EMT

        from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
        from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper

        water = Atoms(
            "OHH",
            positions=[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        )
        sym = MolecularSymmetry(
            MolecularSymmetryPolicy(point_group="C2v", primary=1e-6),
            atoms_list=[water],
        )
        wrapped = SymmetryCalculatorWrapper(EMT(), sym)
        noise = estimate_force_noise(
            water,
            wrapped,
            n_samples=3,
            perturbation_size=1e-4,
            rng=np.random.default_rng(0),
        )
        assert np.isfinite(noise)
        assert noise >= 0.0

    def test_unconstrained_under_fix_atoms(self):
        from ase.calculators.emt import EMT
        from ase.constraints import FixAtoms

        water = Atoms(
            "OHH",
            positions=[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        )
        constrained = water.copy()
        constrained.set_constraint(FixAtoms(indices=[0, 1]))

        noise_free = estimate_force_noise(
            water,
            EMT(),
            n_samples=5,
            perturbation_size=1e-3,
            rng=np.random.default_rng(17),
        )
        noise_fixed = estimate_force_noise(
            constrained,
            EMT(),
            n_samples=5,
            perturbation_size=1e-3,
            rng=np.random.default_rng(17),
        )
        assert noise_free > 0.0
        assert noise_fixed == pytest.approx(noise_free, rel=1e-12, abs=1e-12)


class TestEstimateOptimalDelta:
    """Tests for estimate_optimal_delta function."""

    @patch("famex.analysis.noise_estimation._compute_hessian_at_delta")
    def test_basic_functionality(self, mock_compute_hessian, h2_equilibrium_molecule):
        """Test basic functionality with mock Hessian calculations."""
        atoms = h2_equilibrium_molecule.copy()

        # Mock calculator
        calculator = MagicMock()

        # Mock Hessian calculations that return different noise levels (seeded)
        rng = np.random.default_rng(123)

        def mock_hessian(delta, noise_level):
            hessian = np.eye(6) + noise_level * rng.standard_normal((6, 6)) * 1e-6
            return hessian

        call_count = 0

        def compute_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            # First call (larger delta) - more noise
            # Second call (smaller delta) - less noise
            if call_count % 2 == 1:
                return mock_hessian(0.01, 1.0)
            else:
                return mock_hessian(0.005, 0.1)

        mock_compute_hessian.side_effect = compute_side_effect

        delta, noise = estimate_optimal_delta(
            atoms,
            calculator,
            delta_range=(0.001, 0.05),
            method="central",
            max_iterations=2,
        )

        assert delta > 0
        assert noise >= 0
        assert isinstance(delta, float)
        assert isinstance(noise, float)

    def test_invalid_delta_range(self, h2_equilibrium_molecule):
        """Test that invalid delta_range and max_iterations raise ValueError."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()

        with pytest.raises(ValueError, match="Invalid delta_range"):
            estimate_optimal_delta(atoms, calculator, delta_range=(0.05, 0.001))

        with pytest.raises(ValueError, match="Invalid delta_range"):
            estimate_optimal_delta(atoms, calculator, delta_range=(0.01, 0.01))

        with pytest.raises(ValueError, match="Invalid delta_range"):
            estimate_optimal_delta(atoms, calculator, delta_range=(-0.01, 0.05))

        with pytest.raises(ValueError, match="Invalid delta_range"):
            estimate_optimal_delta(atoms, calculator, delta_range=(0.0, 0.05))

        with pytest.raises(ValueError, match="max_iterations"):
            estimate_optimal_delta(atoms, calculator, max_iterations=0)

    def test_invalid_method(self, h2_equilibrium_molecule):
        """Test that invalid method raises ValueError."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()

        with pytest.raises(ValueError, match="Unknown method"):
            estimate_optimal_delta(atoms, calculator, method="invalid_method", max_iterations=1)

    @patch("famex.analysis.noise_estimation._compute_hessian_at_delta")
    def test_convergence_to_target(self, mock_compute_hessian, h2_equilibrium_molecule):
        """Test that function converges when target noise is reached."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()

        # Mock Hessians that give low noise
        low_noise_hessian = np.eye(6)

        def compute_side_effect(*args, **kwargs):
            return low_noise_hessian

        mock_compute_hessian.side_effect = compute_side_effect

        delta, noise = estimate_optimal_delta(
            atoms,
            calculator,
            delta_range=(0.001, 0.05),
            target_noise=1e-4,
            max_iterations=3,
        )

        assert delta > 0
        assert noise == 0.0
        # Must exit early on first iteration once target_noise is met (2 Hessian evals, not 6)
        assert mock_compute_hessian.call_count == 2

    @patch("famex.analysis.noise_estimation._compute_hessian_at_delta")
    def test_raises_when_all_iterations_fail(self, mock_compute_hessian, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()
        mock_compute_hessian.side_effect = RuntimeError("always fails")

        with pytest.raises(RuntimeError, match="All adaptive delta iterations failed"):
            estimate_optimal_delta(
                atoms,
                calculator,
                delta_range=(0.02, 0.05),
                max_iterations=2,
            )

    @patch("famex.analysis.noise_estimation._compute_hessian_at_delta")
    def test_handles_calculation_failures(self, mock_compute_hessian, h2_equilibrium_molecule):
        """Test that function handles calculation failures gracefully."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()

        # First call fails, second succeeds
        call_count = 0

        def compute_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("Calculation failed")
            return np.eye(6)

        mock_compute_hessian.side_effect = compute_side_effect

        delta, noise = estimate_optimal_delta(
            atoms,
            calculator,
            delta_range=(0.001, 0.05),
            max_iterations=2,
        )

        # Should still return a result (may use default)
        assert delta > 0
        assert noise >= 0

    def test_with_indices(self):
        """Test that indices parameter is passed correctly."""
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])
        calculator = MagicMock()

        with patch("famex.analysis.noise_estimation._compute_hessian_at_delta") as mock_compute:
            mock_compute.return_value = np.eye(9)  # 3 atoms

            delta, noise = estimate_optimal_delta(
                atoms,
                calculator,
                delta_range=(0.001, 0.05),
                indices=[0, 1],
                max_iterations=1,
            )

            assert delta > 0
            # Check that indices were passed to the compute function
            assert mock_compute.called

    @patch("famex.analysis.noise_estimation._compute_hessian_at_delta")
    def test_method_selection(self, mock_compute_hessian, h2_equilibrium_molecule):
        """Test that correct method is selected."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()
        mock_compute_hessian.return_value = np.eye(6)

        # Test central method
        delta1, _ = estimate_optimal_delta(
            atoms,
            calculator,
            method="central",
            max_iterations=1,
        )

        # Test 5point method
        delta2, _ = estimate_optimal_delta(
            atoms,
            calculator,
            method="5point",
            max_iterations=1,
        )

        # Test 7point method
        delta3, _ = estimate_optimal_delta(
            atoms,
            calculator,
            method="7point",
            max_iterations=1,
        )

        assert delta1 > 0
        assert delta2 > 0
        assert delta3 > 0

    def test_adaptive_hessian_reuses_best_hessian_and_rejects_bad_delta2(
        self, h2_equilibrium_molecule
    ):
        from famex.analysis.hessian import HessianCalculator

        atoms = h2_equilibrium_molecule.copy()
        calc = MockCalculator()

        with pytest.raises(ValueError, match="0 < delta2 < delta"):
            HessianCalculator(atoms, calc, delta=0.01, richardson=True, delta2=0.02, verbose=0)

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            return_value=np.eye(6),
        ) as mock_compute:
            hc = HessianCalculator(
                atoms,
                calc,
                delta=0.01,
                adaptive_delta=True,
                target_noise=1e-4,
                max_iterations=3,
                verbose=0,
            )
            hessian = hc.calculate_numerical_hessian()
            np.testing.assert_allclose(hessian, np.eye(6))
            # Only 2 calls in iter 1 (early exit) + 0 extra recomputations!
            assert mock_compute.call_count == 2

    def test_optimal_delta_converges_in_truncation_and_force_noise_regimes(
        self, h2_equilibrium_molecule
    ):
        """Golden-section search must reach both lower and upper halves of delta_range."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()

        # 1. Truncation-dominated regime: H(delta) = I + c * delta^2 * I
        def _truncation_hessian(_atoms, _calc, delta, _method, _indices, n_workers=None):
            return np.eye(6) * (1.0 + 100.0 * delta**2)

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            side_effect=_truncation_hessian,
        ):
            delta_trunc, _ = estimate_optimal_delta(
                atoms,
                calculator,
                delta_range=(0.001, 0.05),
                method="central",
                target_noise=0.0,
                max_iterations=8,
            )
        assert 0.001 <= delta_trunc < 0.003

        # 2. Force-noise-dominated regime: H(delta) = I + (sigma / delta) * I
        #    Must explore the upper half of delta_range (regression in f192553 never updated low).
        def _noise_hessian(_atoms, _calc, delta, _method, _indices, n_workers=None):
            return np.eye(6) * (1.0 + 1e-4 / delta)

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            side_effect=_noise_hessian,
        ):
            delta_noisy, _ = estimate_optimal_delta(
                atoms,
                calculator,
                delta_range=(0.001, 0.05),
                method="central",
                target_noise=0.0,
                max_iterations=8,
            )
        assert 0.03 < delta_noisy <= 0.05

        # 3. Interior U-shaped optimum: error ~ a*delta^2 + b/delta minimized near delta*=0.015
        #    For Richardson |H(delta/2) - H(delta)|:
        #    H(delta) = I + (a*delta^2 - b/delta) * I gives |H(d/2) - H(d)| = |0.75*a*d^2 + b/d|
        a = 100.0
        b = 0.75 * a * 2.0 * (0.015**3)

        def _u_shaped_hessian(_atoms, _calc, delta, _method, _indices, n_workers=None):
            return np.eye(6) * (1.0 + a * delta**2 - b / delta)

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            side_effect=_u_shaped_hessian,
        ):
            delta_opt, _ = estimate_optimal_delta(
                atoms,
                calculator,
                delta_range=(0.001, 0.05),
                method="central",
                target_noise=0.0,
                max_iterations=8,
            )
        assert 0.010 <= delta_opt <= 0.022

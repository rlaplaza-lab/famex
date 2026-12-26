"""Tests for noise estimation utilities."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from famex.analysis.hessian import HessianCalculator
from famex.analysis.noise_estimation import (
    estimate_force_noise,
    estimate_optimal_delta,
    estimate_richardson_noise,
    search_optimal_delta,
)
from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.potentials.mock_potential import MockCalculator


class TestEstimateRichardsonNoise:
    """Tests for estimate_richardson_noise function."""

    def test_identical_zero_and_invalid_ratio(self):
        for h in (np.eye(6), np.zeros((6, 6))):
            noise = estimate_richardson_noise(h, h)
            assert isinstance(noise, float) and noise == 0.0
        for bad_ratio in ("bad", True, 1.0, float("nan")):
            with pytest.raises(ValueError, match="ratio"):
                estimate_richardson_noise(np.eye(6), np.eye(6), ratio=bad_ratio)  # type: ignore[arg-type]

    def test_perturbation_scaling_and_order_extrapolation(self):
        rng = np.random.default_rng(42)
        h_eye = np.eye(6)
        small = estimate_richardson_noise(h_eye, h_eye + 0.001 * rng.standard_normal((6, 6)))
        large = estimate_richardson_noise(h_eye, h_eye + 1.0 * rng.standard_normal((6, 6)))
        assert 1e-5 < small < 1e-2 and large > 0.1 and small < large

        h1, h2 = np.eye(2), np.eye(2) * 1.1
        for order, denom in ((2, 3.0), (4, 15.0), (6, 63.0)):
            assert estimate_richardson_noise(h1, h2, order=order) == pytest.approx(
                np.sqrt(0.5) * 0.1 / denom
            )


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

        noise = estimate_force_noise(atoms, calculator, n_samples=3, perturbation_size=1e-6)
        assert noise == pytest.approx(0.0, abs=1e-15)

    def test_noisy_calculator(self, h2_equilibrium_molecule):
        """Test with a noisy calculator."""
        atoms = h2_equilibrium_molecule.copy()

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
        assert 0.003 < noise < 0.025

    def test_with_indices(self):
        """Test that indices restricts both perturbations and noise evaluation."""
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])
        rng = np.random.default_rng(9)

        def noisy_atom2_only(a=None):
            f = np.zeros((3, 3))
            f[2] = rng.normal(0.0, 0.05, size=3)
            return f

        calculator = MagicMock()
        calculator.get_forces = MagicMock(side_effect=noisy_atom2_only)

        noise_sub = estimate_force_noise(
            atoms, calculator, n_samples=3, indices=[0, 1], rng=np.random.default_rng(1)
        )
        noise_all = estimate_force_noise(
            atoms, calculator, n_samples=3, indices=[0, 1, 2], rng=np.random.default_rng(1)
        )
        assert noise_sub == pytest.approx(0.0, abs=1e-15)
        assert noise_all > 1e-3

    def test_all_and_partial_sample_failures(self, h2_equilibrium_molecule):
        ref = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])

        def _make_calc(fail_until: int) -> MagicMock:
            calls = 0

            def _forces(_atoms=None):
                nonlocal calls
                calls += 1
                if 1 < calls <= fail_until:
                    raise RuntimeError("Calculation failed")
                return ref

            calc = MagicMock()
            calc.get_forces = MagicMock(side_effect=_forces)
            return calc

        with pytest.raises(RuntimeError, match="All force noise samples failed"):
            estimate_force_noise(h2_equilibrium_molecule.copy(), _make_calc(100), n_samples=3)
        assert estimate_force_noise(
            h2_equilibrium_molecule.copy(), _make_calc(3), n_samples=5
        ) == pytest.approx(0.0, abs=1e-15)

    def test_different_perturbation_sizes(self, h2_equilibrium_molecule):
        """Test that perturbation_size scales actual atomic displacements."""
        atoms = h2_equilibrium_molecule.copy()
        base_pos = atoms.get_positions().copy()

        def _measure_max_disp(pert_size: float) -> float:
            seen: list[float] = []

            def _get_forces(a=None):
                seen.append(float(np.max(np.abs(a.get_positions() - base_pos))))
                return np.zeros((2, 3))

            calc = MagicMock()
            calc.get_forces = MagicMock(side_effect=_get_forces)
            noise = estimate_force_noise(
                atoms, calc, n_samples=3, perturbation_size=pert_size, rng=np.random.default_rng(0)
            )
            assert noise == pytest.approx(0.0, abs=1e-15)
            return max(seen[1:])

        disp_small = _measure_max_disp(1e-6)
        disp_large = _measure_max_disp(1e-4)
        assert disp_large == pytest.approx(100.0 * disp_small, rel=1e-9)

    def test_smooth_potential_not_flagged_as_noisy(self, h2_equilibrium_molecule):
        """Linear force response H·δ must cancel under symmetric ±δ sampling."""
        atoms = h2_equilibrium_molecule.copy()
        noise = estimate_force_noise(
            atoms,
            MockCalculator(force_constant=30.0),
            n_samples=5,
            perturbation_size=1e-5,
            rng=np.random.default_rng(0),
        )
        assert isinstance(noise, float)
        assert noise < 1e-6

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

    def test_unwraps_symmetry_wrapper(self, water_c2v):
        water = water_c2v.copy()
        sym = MolecularSymmetry(
            MolecularSymmetryPolicy(point_group="C2v", primary=1e-6),
            atoms_list=[water],
        )
        wrapped = SymmetryCalculatorWrapper(EMT(), sym)
        with patch.object(sym, "project_forces") as mock_proj:
            noise_wrapped = estimate_force_noise(
                water, wrapped, n_samples=3, perturbation_size=1e-4, rng=np.random.default_rng(0)
            )
            mock_proj.assert_not_called()
        noise_raw = estimate_force_noise(
            water, EMT(), n_samples=3, perturbation_size=1e-4, rng=np.random.default_rng(0)
        )
        assert noise_wrapped == pytest.approx(noise_raw, rel=1e-12, abs=1e-12)

    def test_unconstrained_under_fix_atoms(self, water_c2v):
        water = water_c2v.copy()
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

    def test_batch_force_noise_matches_serial(self, water_c2v):
        from tests.helpers import BatchEMTCalculator

        noise_batch = estimate_force_noise(
            water_c2v.copy(),
            BatchEMTCalculator(),
            n_samples=3,
            perturbation_size=1e-3,
            rng=np.random.default_rng(11),
        )
        noise_serial = estimate_force_noise(
            water_c2v.copy(),
            EMT(),
            n_samples=3,
            perturbation_size=1e-3,
            rng=np.random.default_rng(11),
        )
        assert noise_batch == pytest.approx(noise_serial, rel=1e-12, abs=1e-12)


class TestEstimateOptimalDelta:
    """Tests for estimate_optimal_delta function."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"delta_range": (0.05, 0.001)}, "Invalid delta_range"),
            ({"delta_range": (0.01, 0.01)}, "Invalid delta_range"),
            ({"delta_range": (-0.01, 0.05)}, "Invalid delta_range"),
            ({"delta_range": (0.0, 0.05)}, "Invalid delta_range"),
            ({"max_iterations": 0}, "max_iterations"),
            ({"method": "invalid_method", "max_iterations": 1}, "Unknown method"),
            ({"n_workers": 0}, "n_workers"),
            ({"n_workers": -1}, "n_workers"),
            ({"n_workers": True}, "n_workers"),
        ],
    )
    def test_invalid_search_parameters_raise_value_error(
        self, h2_equilibrium_molecule, kwargs, match
    ):
        with pytest.raises(ValueError, match=match):
            estimate_optimal_delta(h2_equilibrium_molecule.copy(), MagicMock(), **kwargs)

    def test_search_optimal_delta_rejects_empty_and_periodic_upfront(self, h2_equilibrium_molecule):
        with pytest.raises(ValueError, match="at least one atom"):
            search_optimal_delta(Atoms(), MagicMock())
        periodic = h2_equilibrium_molecule.copy()
        periodic.set_cell([10.0, 10.0, 10.0])
        periodic.set_pbc(True)
        with pytest.raises(ValueError, match="non-periodic"):
            search_optimal_delta(periodic, MagicMock())

    @patch("famex.analysis.noise_estimation._compute_hessian_at_delta")
    def test_convergence_failures_indices_and_methods(
        self, mock_compute_hessian, h2_equilibrium_molecule
    ):
        """Early exit on target_noise, transient/total failure handling, indices & method forwarding."""
        atoms = h2_equilibrium_molecule.copy()
        calc = MagicMock()

        mock_compute_hessian.return_value = (np.eye(6), 0.0)
        delta, noise = estimate_optimal_delta(
            atoms, calc, delta_range=(0.001, 0.05), target_noise=1e-4, max_iterations=3
        )
        assert 0.001 <= delta <= 0.025 and noise == 0.0 and mock_compute_hessian.call_count == 2

        for method in ("central", "5point", "7point"):
            mock_compute_hessian.reset_mock()
            d_m, _ = estimate_optimal_delta(atoms, calc, method=method, max_iterations=1)
            assert d_m > 0 and mock_compute_hessian.call_count == 2
            assert all(call.args[3] == method for call in mock_compute_hessian.call_args_list)

        water = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])
        mock_compute_hessian.reset_mock()
        d_idx, _ = estimate_optimal_delta(
            water, calc, delta_range=(0.001, 0.05), indices=[0, 1], max_iterations=1
        )
        assert d_idx > 0 and mock_compute_hessian.call_count == 2
        assert all(call.args[4] == [0, 1] for call in mock_compute_hessian.call_args_list)

        calls = {"n": 0}

        def _flaky(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Calculation failed")
            return np.eye(6), 0.0

        mock_compute_hessian.side_effect = _flaky
        d_rec, n_rec = estimate_optimal_delta(
            atoms, calc, delta_range=(0.001, 0.05), max_iterations=2
        )
        assert 0.001 <= d_rec <= 0.05 and n_rec == pytest.approx(0.0, abs=1e-15)

        mock_compute_hessian.side_effect = RuntimeError("always fails")
        with pytest.raises(RuntimeError, match="All adaptive delta iterations failed"):
            estimate_optimal_delta(atoms, calc, delta_range=(0.02, 0.05), max_iterations=2)

    def test_adaptive_hessian_reuses_best_hessian_and_rejects_bad_delta2(
        self, h2_equilibrium_molecule
    ):
        atoms = h2_equilibrium_molecule.copy()
        calc = MockCalculator()

        with pytest.raises(ValueError, match="0 < delta2 < delta"):
            HessianCalculator(atoms, calc, delta=0.01, richardson=True, delta2=0.02, verbose=0)

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            return_value=(np.eye(6), 1.5e-5),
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
            assert hc.last_raw_asymmetry == pytest.approx(1.5e-5)
            # Only 2 calls in iter 1 (early exit) + 0 extra recomputations!
            assert mock_compute.call_count == 2

    def test_richardson_noise_uses_actual_step_ratio_and_adaptive_returns_matching_hessian(
        self, h2_equilibrium_molecule
    ):
        # Exact ratio scaling: for H(delta) = I + c * delta^2 * I with ratio r = 1.5,
        # H(d) - H(d/r) = c * d^2 * (1 - 1/r^2), so dividing by (r^2 - 1) recovers c * (d/r)^2.
        d = 0.02
        r = 1.5
        c = 10.0
        h_d = np.eye(6) * (1.0 + c * d**2)
        h_small = np.eye(6) * (1.0 + c * (d / r) ** 2)
        noise = estimate_richardson_noise(h_d, h_small, order=2, ratio=r)
        expected_rms = np.sqrt(np.mean(((c * (d / r) ** 2) * np.eye(6)) ** 2))
        assert noise == pytest.approx(expected_rms, rel=1e-12)

        # Adaptive mode (richardson=False) and estimate_optimal_delta must agree on (delta, noise)
        # and return H(reported_delta) with matching last_raw_asymmetry.
        atoms = h2_equilibrium_molecule.copy()
        calc = MockCalculator()

        def _delta_tagged(_atoms, _calc, delta, *_args, **_kw):
            return np.eye(6) * float(delta), float(delta) * 1e-3

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            side_effect=_delta_tagged,
        ):
            opt_delta, opt_noise = estimate_optimal_delta(
                atoms,
                calc,
                delta_range=(0.005, 0.05),
                target_noise=10.0,
                max_iterations=2,
            )
            hc = HessianCalculator(
                atoms,
                calc,
                delta=0.01,
                adaptive_delta=True,
                richardson=False,
                delta_range=(0.005, 0.05),
                target_noise=10.0,
                max_iterations=2,
                verbose=0,
            )
            hessian = hc.calculate_numerical_hessian()
            assert hc.delta == pytest.approx(opt_delta)
            assert hc.last_estimated_noise == pytest.approx(opt_noise)
            np.testing.assert_allclose(hessian, np.eye(6) * hc.delta)
            assert hc.last_raw_asymmetry == pytest.approx(hc.delta * 1e-3)

    def test_optimal_delta_converges_in_truncation_and_force_noise_regimes(
        self, h2_equilibrium_molecule
    ):
        """Golden-section search reaches truncation, noise, and interior optima within delta_range."""
        atoms = h2_equilibrium_molecule.copy()
        calculator = MagicMock()

        # 1. Truncation-dominated regime: H(delta) = I + c * delta^2 * I -> half_delta near min_delta
        def _truncation_hessian(_atoms, _calc, delta, *_args, **_kw):
            return np.eye(6) * (1.0 + 100.0 * delta**2), 0.0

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
        #    half_delta approaches max_delta / 2 = 0.025 while all FD steps stay <= max_delta.
        def _noise_hessian(_atoms, _calc, delta, *_args, **_kw):
            return np.eye(6) * (1.0 + 1e-4 / delta), 0.0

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
        assert 0.015 < delta_noisy <= 0.025

        # 3. Interior U-shaped optimum: for H(delta) = I + (a*delta^2 - b/delta)*I,
        #    |H(2h) - H(h)| = 3*a*h^2 + b/(2h), minimized at h* = (b / (12*a))^(1/3) = 0.015.
        a = 100.0
        b = 12.0 * a * (0.015**3)

        def _u_shaped_hessian(_atoms, _calc, delta, *_args, **_kw):
            return np.eye(6) * (1.0 + a * delta**2 - b / delta), 0.0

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

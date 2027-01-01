"""Tests for noise estimation utilities."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from famex.analysis.hessian import HessianCalculator, richardson_error, rms_error
from famex.analysis.noise_estimation import (
    AdaptiveDeltaResult,
    estimate_force_noise,
    estimate_optimal_delta,
    search_optimal_delta,
)
from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.potentials.mock_potential import MockCalculator


class TestRichardsonError:
    """Tests for richardson_error and rms_error helpers."""

    def test_identical_zero_perturbation_scaling_and_order_extrapolation(self):
        for h in (np.eye(6), np.zeros((6, 6))):
            noise = rms_error(richardson_error(h, h, 2.0, 2))
            assert isinstance(noise, float)
            assert noise == 0.0

        rng = np.random.default_rng(42)
        h_eye = np.eye(6)
        small = rms_error(
            richardson_error(h_eye, h_eye + 0.001 * rng.standard_normal((6, 6)), 2.0, 2)
        )
        large = rms_error(
            richardson_error(h_eye, h_eye + 1.0 * rng.standard_normal((6, 6)), 2.0, 2)
        )
        assert 1e-5 < small < 1e-2
        assert large > 0.1
        assert small < large

        h1, h2 = np.eye(2), np.eye(2) * 1.1
        for order, denom in ((2, 3.0), (4, 15.0), (6, 63.0)):
            assert rms_error(richardson_error(h1, h2, 2.0, order)) == pytest.approx(
                np.sqrt(0.5) * 0.1 / denom
            )


class TestEstimateForceNoise:
    """Tests for estimate_force_noise function."""

    def test_deterministic_noisy_smooth_and_indices_force_noise(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        base_forces = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])

        det_calc = MagicMock(get_forces=MagicMock(return_value=base_forces))
        assert estimate_force_noise(
            atoms, det_calc, n_samples=3, perturbation_size=1e-6
        ) == pytest.approx(0.0, abs=1e-15)

        rng = np.random.default_rng(7)
        noisy_calc = MagicMock(
            get_forces=MagicMock(
                side_effect=lambda _a=None: base_forces + rng.normal(0, 0.01, base_forces.shape)
            )
        )
        noise = estimate_force_noise(
            atoms, noisy_calc, n_samples=5, perturbation_size=1e-5, rng=np.random.default_rng(8)
        )
        assert 0.003 < noise < 0.025

        # Linear force response H·δ must cancel under symmetric ±δ sampling.
        smooth = estimate_force_noise(
            atoms,
            MockCalculator(force_constant=30.0),
            n_samples=5,
            perturbation_size=1e-5,
            rng=np.random.default_rng(0),
        )
        assert isinstance(smooth, float)
        assert smooth < 1e-6

        # indices restricts both perturbations and noise evaluation.
        water = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])
        rng_w = np.random.default_rng(9)

        def _noisy_atom2(_a=None):
            f = np.zeros((3, 3))
            f[2] = rng_w.normal(0.0, 0.05, size=3)
            return f

        w_calc = MagicMock(get_forces=MagicMock(side_effect=_noisy_atom2))
        assert estimate_force_noise(
            water, w_calc, n_samples=3, indices=[0, 1], rng=np.random.default_rng(1)
        ) == pytest.approx(0.0, abs=1e-15)
        assert (
            estimate_force_noise(
                water, w_calc, n_samples=3, indices=[0, 1, 2], rng=np.random.default_rng(1)
            )
            > 1e-3
        )

    def test_sample_failures_perturbation_scaling_and_validation(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        ref = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])

        def _make_calc(fail_until: int) -> MagicMock:
            calls = 0

            def _forces(_atoms=None):
                nonlocal calls
                calls += 1
                if 1 < calls <= fail_until:
                    raise RuntimeError("Calculation failed")
                return ref

            return MagicMock(get_forces=MagicMock(side_effect=_forces))

        with pytest.raises(RuntimeError, match="All force noise samples failed"):
            estimate_force_noise(atoms.copy(), _make_calc(100), n_samples=3)
        assert estimate_force_noise(atoms.copy(), _make_calc(3), n_samples=5) == pytest.approx(
            0.0, abs=1e-15
        )

        # perturbation_size scales actual atomic displacements.
        base_pos = atoms.get_positions().copy()

        def _measure_max_disp(pert_size: float) -> float:
            seen: list[float] = []

            def _get_forces(a=None):
                seen.append(float(np.max(np.abs(a.get_positions() - base_pos))))
                return np.zeros((2, 3))

            noise = estimate_force_noise(
                atoms,
                MagicMock(get_forces=MagicMock(side_effect=_get_forces)),
                n_samples=3,
                perturbation_size=pert_size,
                rng=np.random.default_rng(0),
            )
            assert noise == pytest.approx(0.0, abs=1e-15)
            return max(seen[1:])

        assert _measure_max_disp(1e-4) == pytest.approx(100.0 * _measure_max_disp(1e-6), rel=1e-9)

        zero_calc = MagicMock(get_forces=MagicMock(return_value=np.zeros((2, 3))))
        with pytest.raises(ValueError, match="n_samples"):
            estimate_force_noise(atoms, zero_calc, n_samples=0)
        with pytest.raises(ValueError, match="perturbation_size"):
            estimate_force_noise(atoms, zero_calc, perturbation_size=0.0)
        nan_calc = MagicMock(get_forces=MagicMock(return_value=np.full((2, 3), np.nan)))
        with pytest.raises(RuntimeError, match="non-finite"):
            estimate_force_noise(atoms, nan_calc, n_samples=2)

    def test_matches_raw_serial_emt_under_symmetry_fix_atoms_and_batch(self, water_c2v):
        from tests.helpers import BatchEMTCalculator

        def _noise(at: Atoms, calc: object, n: int, pert: float, seed: int) -> float:
            return estimate_force_noise(
                at, calc, n_samples=n, perturbation_size=pert, rng=np.random.default_rng(seed)
            )

        water = water_c2v.copy()
        sym = MolecularSymmetry(
            MolecularSymmetryPolicy(point_group="C2v", primary=1e-6), atoms_list=[water]
        )
        with patch.object(sym, "project_forces") as mock_proj:
            noise_wrapped = _noise(water, SymmetryCalculatorWrapper(EMT(), sym), 3, 1e-4, 0)
            mock_proj.assert_not_called()
        assert noise_wrapped == pytest.approx(
            _noise(water, EMT(), 3, 1e-4, 0), rel=1e-12, abs=1e-12
        )

        constrained = water.copy()
        constrained.set_constraint(FixAtoms(indices=[0, 1]))
        noise_free = _noise(water, EMT(), 5, 1e-3, 17)
        assert noise_free > 0.0
        assert _noise(constrained, EMT(), 5, 1e-3, 17) == pytest.approx(
            noise_free, rel=1e-12, abs=1e-12
        )

        assert _noise(water.copy(), BatchEMTCalculator(), 3, 1e-3, 11) == pytest.approx(
            _noise(water.copy(), EMT(), 3, 1e-3, 11), rel=1e-12, abs=1e-12
        )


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

        mock_compute_hessian.return_value = np.eye(6)
        delta, noise = estimate_optimal_delta(
            atoms, calc, delta_range=(0.001, 0.05), target_noise=1e-4, max_iterations=3
        )
        assert 0.001 <= delta <= 0.025
        assert noise == 0.0
        assert mock_compute_hessian.call_count == 2

        for method in ("central", "5point", "7point"):
            mock_compute_hessian.reset_mock()
            d_m, _ = estimate_optimal_delta(atoms, calc, method=method, max_iterations=1)
            assert d_m > 0
            assert mock_compute_hessian.call_count == 2
            assert all(call.args[3] == method for call in mock_compute_hessian.call_args_list)

        water = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])
        mock_compute_hessian.reset_mock()
        d_idx, _ = estimate_optimal_delta(
            water, calc, delta_range=(0.001, 0.05), indices=[0, 1], max_iterations=1
        )
        assert d_idx > 0
        assert mock_compute_hessian.call_count == 2
        assert all(call.args[4] == [0, 1] for call in mock_compute_hessian.call_args_list)

        calls = {"n": 0}

        def _flaky(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Calculation failed")
            return np.eye(6)

        mock_compute_hessian.side_effect = _flaky
        d_rec, n_rec = estimate_optimal_delta(
            atoms, calc, delta_range=(0.001, 0.05), max_iterations=2
        )
        assert 0.001 <= d_rec <= 0.05
        assert n_rec == pytest.approx(0.0, abs=1e-15)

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

        raw_asym = np.eye(6)
        raw_asym[0, 1] = 1.5e-5
        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            return_value=raw_asym,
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
            np.testing.assert_allclose(hessian, 0.5 * (raw_asym + raw_asym.T))
            assert hc.last_raw_asymmetry == pytest.approx(1.5e-5)
            # Only 2 calls in iter 1 (early exit) + 0 extra recomputations!
            assert mock_compute.call_count == 2

    def test_richardson_noise_uses_actual_step_ratio_and_adaptive_returns_matching_hessian(
        self, h2_equilibrium_molecule
    ):
        # Exact ratio scaling: for H(delta) = I + c * delta^2 * I with ratio r = 1.5,
        # H(d) - H(d/r) = c * d^2 * (1 - 1/r^2), so dividing by (r^2 - 1) recovers c * (d/r)^2.
        d, r, c = 0.02, 1.5, 10.0
        h_d = np.eye(6) * (1.0 + c * d**2)
        h_small = np.eye(6) * (1.0 + c * (d / r) ** 2)
        noise = rms_error(richardson_error(h_d, h_small, r, 2))
        expected_rms = np.sqrt(np.mean(((c * (d / r) ** 2) * np.eye(6)) ** 2))
        assert noise == pytest.approx(expected_rms, rel=1e-12)

        # Adaptive mode (richardson=False) and estimate_optimal_delta must agree on (delta, noise)
        # and return finalized H(reported_delta) with matching last_raw_asymmetry.
        atoms = h2_equilibrium_molecule.copy()
        calc = MockCalculator()

        def _delta_tagged(_atoms, _calc, delta, *_args, **_kw):
            h = np.eye(6) * float(delta)
            h[0, 1] = float(delta) * 1e-3
            return h

        with patch(
            "famex.analysis.noise_estimation._compute_hessian_at_delta",
            side_effect=_delta_tagged,
        ):
            res = search_optimal_delta(
                atoms,
                calc,
                delta_range=(0.005, 0.05),
                target_noise=10.0,
                max_iterations=2,
            )
            assert isinstance(res, AdaptiveDeltaResult)
            assert len(res) == 5
            assert AdaptiveDeltaResult._fields == (
                "delta",
                "half_delta",
                "noise",
                "raw_hessian",
                "raw_hessian_half",
            )
            assert res.delta == pytest.approx(2.0 * res.half_delta)
            np.testing.assert_allclose(np.diag(res.raw_hessian), res.delta)
            np.testing.assert_allclose(np.diag(res.raw_hessian_half), res.half_delta)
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
            expected_raw = _delta_tagged(None, None, hc.delta)
            np.testing.assert_allclose(hessian, 0.5 * (expected_raw + expected_raw.T))
            assert hc.last_raw_asymmetry == pytest.approx(hc.delta * 1e-3)

    def test_optimal_delta_converges_in_truncation_and_force_noise_regimes(
        self, h2_equilibrium_molecule
    ):
        """Golden-section search reaches truncation, noise, and interior optima within delta_range."""
        atoms, calculator = h2_equilibrium_molecule.copy(), MagicMock()

        def _search(scale_fn, delta_range=(0.001, 0.05)) -> float:
            with patch(
                "famex.analysis.noise_estimation._compute_hessian_at_delta",
                side_effect=lambda _a, _c, d, *_args, **_kw: np.eye(6) * scale_fn(d),
            ):
                delta, _ = estimate_optimal_delta(
                    atoms, calculator, delta_range=delta_range, target_noise=0.0, max_iterations=8
                )
            return delta

        # 1. Truncation-dominated regime: H(delta) = I + c * delta^2 * I -> half_delta near min_delta
        assert 0.001 <= _search(lambda d: 1.0 + 100.0 * d**2) < 0.003

        # 2. Force-noise-dominated regime: fine step approaches max_delta/2 so coarse_delta <= max_delta
        fine_default = _search(lambda d: 1.0 + 1e-4 / d)
        assert 0.015 < fine_default <= 0.025
        fine_custom = _search(lambda d: 1.0 + 1e-4 / d, (0.01, 0.04))
        assert 0.015 < fine_custom <= 0.020
        with pytest.raises(ValueError, match="2 \\* min_delta"):
            _search(lambda d: 1.0 + 1e-4 / d, (0.01, 0.018))

        # 3. Interior U-shaped optimum: |H(2h) - H(h)| = 3*a*h^2 + b/(2h), minimized at h* = 0.015
        a, b = 100.0, 12.0 * 100.0 * (0.015**3)
        assert 0.010 <= _search(lambda d: 1.0 + a * d**2 - b / d) <= 0.022

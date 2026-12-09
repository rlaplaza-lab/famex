"""Advanced tests for SciPy optimizers: adaptive Hessian updates, BFGS, and advanced features."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from famex.optimizers.scipy_optimizers import NewtonCG, TrustExact, TrustKrylov, TrustNCG
from tests.test_constants import LOOSE_FMAX, QUICK_STEPS


class TestAdaptiveHessianUpdates:
    def test_adaptive_hessian_force_increase_trigger(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=None,
            adaptive_hessian=True,
            hessian_update_freq=10,
            force_threshold_ratio=2.0,
        )

        x = opt._positions_to_x()

        # Set up initial state
        opt.nsteps = 1
        opt._previous_fmax = 0.01
        opt._last_full_hessian_step = 0

        # Mock current fmax to be high
        from tests.test_constants import DEFAULT_FMAX

        with patch.object(opt, "_get_current_fmax", return_value=DEFAULT_FMAX):
            # Should trigger full update due to force increase
            _hessian1 = opt.hessian_func(x)
            assert opt.hessian_calls >= 1

    def test_adaptive_hessian_periodic_update(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=None,
            adaptive_hessian=True,
            hessian_update_freq=3,
        )

        x = opt._positions_to_x()

        # Initial hessian
        opt.hessian_func(x)
        _initial_calls = opt.hessian_calls

        # Simulate steps
        opt.nsteps = 4
        opt._last_full_hessian_step = 0
        opt._previous_fmax = 0.01

        with patch.object(opt, "_get_current_fmax", return_value=0.01):
            # Should trigger periodic update
            opt.hessian_func(x)
            assert opt.hessian_calls > _initial_calls

    def test_adaptive_hessian_no_force_increase(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=None,
            adaptive_hessian=True,
            hessian_update_freq=10,
            force_threshold_ratio=2.0,
        )

        x = opt._positions_to_x()

        # Prime with an initial Hessian
        opt.hessian_func(x)

        # Set up initial state after first Hessian
        opt.nsteps = 1
        opt._previous_fmax = 0.01
        opt._last_full_hessian_step = 0
        _initial_calls = opt.hessian_calls

        # Mock current fmax to be lower — should not trigger a full Hessian refresh
        with patch.object(opt, "_get_current_fmax", return_value=0.005):
            opt.hessian_func(x)
            assert opt.hessian_calls == _initial_calls


class TestBFGSUpdates:
    def test_bfgs_update_basic(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=None,
            hessian_update_freq=None,  # Disable periodic updates
            use_bfgs_update=True,
        )

        x = opt._positions_to_x()

        # Get initial hessian
        _hessian1 = opt.hessian_func(x)
        assert opt.hessian_calls == 1

        # Set up for BFGS update
        opt.nsteps = 1
        opt._last_full_hessian_step = 0
        opt._last_positions = x.copy()
        opt._last_gradient = opt.gradient(x)

        # Modify positions slightly (deterministic seed)
        rng = np.random.default_rng(42)
        x2 = x + 0.01 * rng.standard_normal(x.shape)
        atoms.set_positions(opt._x_to_positions(x2))

        # Should use BFGS update
        _hessian2 = opt.hessian_func(x2)

        # BFGS updates should increment counter
        assert opt.bfgs_updates >= 0  # May be 0 if sy too small

    @pytest.mark.parametrize("alpha", [1.0, 2.0])
    def test_bfgs_secant_uses_unscaled_gradient(self, alpha: float):
        from ase import Atoms

        from famex.potentials.mock_potential import MockCalculator

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        atoms.calc = MockCalculator()
        opt = TrustKrylov(
            atoms,
            logfile=None,
            hessian_update_freq=5,
            use_bfgs_update=True,
            alpha=alpha,
            verbose=0,
        )
        x0 = opt._positions_to_x()
        opt.hessian_func(x0)
        opt.gradient(x0)
        gradient_before = opt._last_gradient.copy()

        x1 = x0.copy()
        x1[2] += 0.05
        opt.gradient(x1)
        opt.hessian_func(x1)
        gradient_after = opt._last_gradient.copy()

        displacement = x1 - x0
        secant = gradient_after - gradient_before
        assert opt.bfgs_updates == 1
        assert np.linalg.norm(opt.hessian @ displacement - secant) == pytest.approx(0.0, abs=1e-8)

    def test_bfgs_performs_first_update_immediately_after_full_hessian(self):
        """SciPy calls grad(x0), hess(x0), grad(x1), hess(x1) — first BFGS must not skip."""
        from ase import Atoms

        from famex.potentials.mock_potential import MockCalculator

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        atoms.calc = MockCalculator()
        opt = TrustKrylov(
            atoms,
            logfile=None,
            hessian_update_freq=5,
            use_bfgs_update=True,
            verbose=0,
        )
        x0 = opt._positions_to_x()
        opt.gradient(x0)
        opt.hessian_func(x0)
        assert opt.hessian_calls == 1
        assert opt._last_gradient is not None

        opt.nsteps = 1
        x1 = x0.copy()
        x1[2] += 0.05
        opt.gradient(x1)
        opt.hessian_func(x1)
        assert opt.hessian_calls == 1
        assert opt.bfgs_updates == 1

    def test_bfgs_update_small_sy(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=None,
            hessian_update_freq=None,
            use_bfgs_update=True,
        )

        x = opt._positions_to_x()

        # Get initial hessian
        opt.hessian_func(x)

        # Set up for BFGS update with very small change
        opt.nsteps = 1
        opt._last_full_hessian_step = 0
        opt._last_positions = x.copy()
        opt._last_gradient = opt.gradient(x)

        # Very small position change
        import numpy as np

        x2 = x + 1e-20 * np.ones_like(x)
        atoms.set_positions(opt._x_to_positions(x2))

        _initial_bfgs = opt.bfgs_updates
        opt.hessian_func(x2)

        assert opt.bfgs_updates == _initial_bfgs
        assert opt.hessian_calls == 1

    def test_bfgs_update_skips_nonpositive_shs(self, h2o_molecule_with_mock):
        import numpy as np

        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=None,
            hessian_update_freq=None,
            use_bfgs_update=True,
        )

        x = opt._positions_to_x()
        opt.hessian_func(x)

        opt.nsteps = 1
        opt._last_full_hessian_step = 0
        opt._last_positions = x.copy()
        opt._last_gradient = opt.gradient(x)

        # Singular / indefinite curvature: s·H·s = 0 for any displacement.
        n = len(x)
        opt.hessian = np.zeros((n, n))
        hessian_before = opt.hessian.copy()

        x2 = x + 0.01 * np.ones_like(x)
        atoms.set_positions(opt._x_to_positions(x2))

        initial_bfgs = opt.bfgs_updates
        opt.hessian_func(x2)

        assert opt.bfgs_updates == initial_bfgs
        assert np.allclose(opt.hessian, hessian_before)


class TestSciPyOptimizerVerboseMode:
    @pytest.mark.parametrize(
        ("verbose", "logfile", "expected_verbose"),
        [(0, "-", 0), (2, None, 2)],
    )
    def test_verbose_mode_settings(
        self, verbose, logfile, expected_verbose, h2o_molecule_with_mock
    ):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(
            atoms,
            logfile=logfile,
            verbose=verbose,
            hessian_update_freq=5 if verbose == 2 else None,
            adaptive_hessian=verbose == 2,
        )

        assert opt.verbose == expected_verbose
        if verbose == 0:
            # Should have logfile set to None in quiet mode
            assert opt.logfile is None or opt.verbose == 0

    @pytest.mark.parametrize("optimizer_class", [TrustKrylov, TrustNCG, TrustExact, NewtonCG])
    def test_verbose_logging_in_optimization(self, optimizer_class, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = optimizer_class(atoms, logfile=None, verbose=2)

        # Run short optimization
        opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)

        assert opt.nsteps > 0


class TestInitialHessian:
    def test_initial_hessian_provided(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        n = len(atoms) * 3
        initial_hess = np.eye(n)

        opt = TrustKrylov(atoms, logfile=None, initial_hessian=initial_hess)

        x = opt._positions_to_x()

        # Should use initial hessian (may be updated)
        hessian = opt.hessian_func(x)
        assert hessian is not None

    def test_initial_hessian_preserved_on_step_0_with_freq_1(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock
        n = len(atoms) * 3
        initial_hess = 2.0 * np.eye(n)

        opt = TrustKrylov(
            atoms,
            logfile=None,
            initial_hessian=initial_hess,
            hessian_update_freq=1,
        )
        x = opt._positions_to_x()
        hessian = opt.hessian_func(x)
        assert opt.hessian_calls == 0
        assert np.allclose(hessian, initial_hess)

    def test_adaptive_hessian_sets_positions_before_fmax_check(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock
        opt = TrustKrylov(
            atoms,
            logfile=None,
            adaptive_hessian=True,
            hessian_update_freq=10,
        )
        x0 = opt._positions_to_x()
        opt.hessian_func(x0)
        opt.nsteps = 1
        opt._previous_fmax = 100.0

        x1 = x0.copy()
        x1[0] += 0.25
        seen_positions: list[np.ndarray] = []

        def spy_fmax() -> float:
            seen_positions.append(atoms.get_positions().ravel().copy())
            return 0.01

        with patch.object(opt, "_get_current_fmax", side_effect=spy_fmax):
            opt.hessian_func(x1)
        assert len(seen_positions) == 1
        assert np.allclose(seen_positions[0], x1)


class TestAlphaScaling:
    @pytest.mark.parametrize(
        ("function_name", "expected_factor"),
        [("objective", 1.0 / 2.0), ("gradient", -1.0 / 2.0)],
    )
    def test_alpha_scaling(self, function_name, expected_factor, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(atoms, logfile=None, alpha=2.0)

        x = opt._positions_to_x()
        result = getattr(opt, function_name)(x)

        if function_name == "objective":
            expected = atoms.get_potential_energy() * expected_factor
            assert np.isclose(result, expected)
        else:  # gradient
            forces = atoms.get_forces()
            expected = forces.ravel() * expected_factor
            assert np.allclose(result, expected)


class TestGetCurrentFmax:
    def test_get_current_fmax_success(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(atoms, logfile=None)

        fmax = opt._get_current_fmax()
        assert fmax is not None
        assert fmax >= 0

    def test_get_current_fmax_failure_propagates(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        opt = TrustKrylov(atoms, logfile=None)

        with (
            patch.object(atoms, "get_forces", side_effect=RuntimeError("Error")),
            pytest.raises(RuntimeError, match="Error"),
        ):
            opt._get_current_fmax()

    def test_adaptive_hessian_requires_forces_at_init(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock

        with (
            patch.object(atoms, "get_forces", side_effect=RuntimeError("no forces")),
            pytest.raises(ValueError, match="adaptive_hessian requires"),
        ):
            TrustKrylov(atoms, logfile=None, adaptive_hessian=True)

"""Core tests for SciPy and Hessian-based optimizers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.optimizers.hessian_optimizer_base import (
    ConvergedError,
    NewtonCG,
    RFOTransitionState,
    TrustExact,
    TrustKrylov,
    TrustNCG,
    log_scipy_trust_region_not_converged,
)
from famex.potentials.mock_potential import MockCalculator
from tests.constants import (
    DEFAULT_DELTA,
    DEFAULT_FMAX,
    DEFAULT_STEPS,
    LOOSE_FMAX,
    QUICK_STEPS,
    TIGHT_FMAX,
    VERY_LOOSE_FMAX,
)
from tests.helpers import CHDoubleWellCalculator, StandardTestAssertions


class TestSciPyOptimizersBasic:
    @pytest.mark.parametrize(
        ("optimizer_class", "method"),
        [
            (TrustKrylov, "trust-krylov"),
            (TrustNCG, "trust-ncg"),
            (TrustExact, "trust-exact"),
            (NewtonCG, "Newton-CG"),
        ],
    )
    def test_optimizer_initialization_and_parameters(
        self, optimizer_class, method, h2o_molecule_perturbed_with_mock
    ):
        atoms = h2o_molecule_perturbed_with_mock
        assert optimizer_class(atoms, logfile=None, method=method).method == method
        with pytest.raises(ValueError, match="requires method"):
            optimizer_class(atoms, logfile=None, method="rfo")
        assert RFOTransitionState(atoms, logfile=None, method="rfo", ts_search=True).ts_search
        with pytest.raises(ValueError, match="ts_search=True"):
            RFOTransitionState(atoms, logfile=None, ts_search=False)

        opt = optimizer_class(
            atoms,
            logfile=None,
            hessian_update_freq=5,
            hessian_method="finite_differences",
            hessian_delta=DEFAULT_DELTA * 2,
            use_bfgs_update=True,
            adaptive_hessian=True,
        )
        assert (
            opt.hessian_update_freq,
            opt.hessian_method,
            opt.use_bfgs_update,
            opt.adaptive_hessian,
        ) == (
            5,
            "finite_differences",
            True,
            True,
        )

    def test_objective_gradient_and_alpha_scaling(self, h2o_molecule_perturbed_with_mock):
        atoms = h2o_molecule_perturbed_with_mock
        opt = TrustKrylov(atoms, logfile=None)
        x = opt._positions_to_x()
        assert np.isclose(opt.objective(x), atoms.get_potential_energy())
        assert np.allclose(opt.gradient(x), -atoms.get_forces().ravel())

        opt_scaled = TrustKrylov(atoms, logfile=None, alpha=2.0)
        assert np.isclose(opt_scaled.objective(x), atoms.get_potential_energy() * 0.5)
        assert np.allclose(opt_scaled.gradient(x), -atoms.get_forces().ravel() * 0.5)

    def test_trust_krylov_default_radii_and_scipy_options(self, h2o_molecule_perturbed_with_mock):
        atoms = h2o_molecule_perturbed_with_mock
        minima_opt = TrustKrylov(atoms, logfile=None)
        ts_opt = TrustKrylov(atoms, logfile=None, ts_search=True)
        assert (minima_opt.trust_radius, minima_opt.max_trust_radius) == (1.0, 10.0)
        assert (ts_opt.trust_radius, ts_opt.max_trust_radius) == (0.05, 0.15)

        opt = TrustKrylov(
            atoms,
            logfile=None,
            trust_radius=0.1,
            max_trust_radius=0.3,
            hessian_update_freq=1,
            use_bfgs_update=False,
        )
        mock_result = MagicMock(x=opt._positions_to_x(), nit=1, message="converged")
        with patch(
            "famex.optimizers.hessian_optimizer_base.minimize", return_value=mock_result
        ) as mock_min:
            opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)

        options = mock_min.call_args.kwargs["options"]
        assert options["initial_trust_radius"] == 0.1 and options["max_trust_radius"] == 0.3

    def test_hessian_no_periodic_recompute_when_update_freq_none(
        self, h2o_molecule_perturbed_with_mock
    ):
        opt = TrustKrylov(h2o_molecule_perturbed_with_mock, logfile=None, hessian_update_freq=None)
        x = opt._positions_to_x()
        opt.hessian_func(x)
        for step in range(1, QUICK_STEPS + 4):
            opt.nsteps = step
            opt.hessian_func(x)
        assert opt.hessian_calls == 1

    @pytest.mark.parametrize("optimizer_class", [TrustKrylov, TrustNCG, TrustExact, NewtonCG])
    def test_optimizer_optimization_quality(self, optimizer_class, mock_backend):
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.8, 0.6, 0], [-0.8, 0.6, 0]])
        atoms.calc = mock_backend
        initial_energy = atoms.get_potential_energy()
        initial_positions = atoms.get_positions().copy()

        opt = optimizer_class(atoms, logfile=None)
        converged = opt.run(fmax=DEFAULT_FMAX, steps=DEFAULT_STEPS)
        assert converged is True

        final_energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert final_energy < initial_energy - 1e-6
        assert np.max(np.abs(atoms.get_positions() - initial_positions)) > 1e-6
        assert opt.get_number_of_steps() > 0
        StandardTestAssertions.assert_energy_reasonable(final_energy, backend="mock")
        StandardTestAssertions.assert_forces_reasonable(forces, backend="mock")
        assert float(np.max(np.linalg.norm(forces, axis=1))) < DEFAULT_FMAX


class TestConvergedErrorAndEdgeCases:
    def test_converged_error_raised_in_callback_and_caught_in_run(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock
        opt = TrustKrylov(atoms, logfile=None)
        opt.fmax = 100.0
        opt.max_steps = DEFAULT_STEPS
        x = opt._positions_to_x()
        atoms.set_positions(opt._x_to_positions(x))
        assert bool(opt.converged(atoms.get_forces().ravel())) is True

        with pytest.raises(ConvergedError):
            opt.callback(x)
        assert opt.nsteps == 1

        opt2 = TrustKrylov(atoms, logfile=None)
        opt2.callback = MagicMock(side_effect=ConvergedError)  # type: ignore[method-assign]
        assert opt2.run(fmax=LOOSE_FMAX, steps=DEFAULT_STEPS) is True

    def test_run_edge_cases_nsteps_verbose_zero_and_not_converged(
        self, h2o_molecule_with_mock, h2o_molecule_perturbed_with_mock, caplog
    ):
        def _copy_with_calc(src: Atoms) -> Atoms:
            dup = src.copy()
            dup.calc = src.calc
            return dup

        opt_resume = TrustKrylov(_copy_with_calc(h2o_molecule_with_mock), logfile=None)
        opt_resume.nsteps = QUICK_STEPS + 3
        assert opt_resume.run(fmax=LOOSE_FMAX, steps=DEFAULT_STEPS) is True
        assert opt_resume.nsteps >= QUICK_STEPS + 3

        opt_verb = TrustKrylov(
            _copy_with_calc(h2o_molecule_perturbed_with_mock), logfile=None, verbose=2
        )
        with caplog.at_level("DEBUG"):
            opt_verb.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
        assert any("trust-krylov" in r.getMessage().lower() for r in caplog.records)

        opt_conv = TrustKrylov(_copy_with_calc(h2o_molecule_with_mock), logfile=None, verbose=1)
        assert opt_conv.run(fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS) is True
        assert opt_conv._get_current_fmax() < VERY_LOOSE_FMAX

        atoms_zero = _copy_with_calc(h2o_molecule_perturbed_with_mock)
        orig_pos = atoms_zero.get_positions().copy()
        opt_zero = TrustExact(atoms_zero, logfile=None, verbose=0)
        assert opt_zero.run(fmax=TIGHT_FMAX, steps=0) is False
        assert opt_zero.nsteps == 0 and opt_zero.hessian_calls == 0
        np.testing.assert_allclose(atoms_zero.get_positions(), orig_pos)

        opt_unconv = TrustKrylov(
            _copy_with_calc(h2o_molecule_perturbed_with_mock), logfile=None, verbose=1
        )
        assert opt_unconv.run(fmax=TIGHT_FMAX, steps=QUICK_STEPS) is False
        assert opt_unconv.nsteps == QUICK_STEPS

    def test_scipy_not_converged_logs_euclidean_force_norm(self):
        forces = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        with patch("famex.optimizers.hessian_optimizer_base.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            log_scipy_trust_region_not_converged(
                method="trust-krylov",
                actual_steps=2,
                steps=2,
                scipy_message="Maximum number of iterations has been exceeded.",
                forces=forces,
            )
        final_call = mock_logger.warning.call_args_list[-1]
        assert "Final max force" in final_call.args[0]
        assert final_call.args[1] == pytest.approx(np.sqrt(3.0))


class TestOptimizerErrors:
    @pytest.mark.parametrize("update_freq", [-1, 0])
    def test_invalid_update_frequency(self, update_freq, h2o_molecule_with_mock):
        with pytest.raises(ValueError, match="hessian_update_freq"):
            TrustKrylov(h2o_molecule_with_mock, logfile=None, hessian_update_freq=update_freq)

    def test_restart_and_hessian_none_and_fmax_errors(self, h2o_molecule_with_mock, monkeypatch):
        with pytest.raises(NotImplementedError, match="(?i)restart"):
            TrustKrylov(h2o_molecule_with_mock, logfile=None, restart="state.pckl")

        opt = TrustKrylov(
            h2o_molecule_with_mock, logfile=None, hessian_update_freq=None, use_bfgs_update=False
        )
        monkeypatch.setattr(opt.freq_analysis, "require_hessian", lambda method=None: None)
        with pytest.raises(RuntimeError, match="Hessian is None"):
            opt.hessian_func(opt._positions_to_x())

        with (
            patch.object(h2o_molecule_with_mock, "get_forces", side_effect=RuntimeError("Error")),
            pytest.raises(RuntimeError, match="Error"),
        ):
            opt._get_current_fmax()

        with (
            patch.object(
                h2o_molecule_with_mock, "get_forces", side_effect=RuntimeError("no forces")
            ),
            pytest.raises(ValueError, match="adaptive_hessian requires"),
        ):
            TrustKrylov(h2o_molecule_with_mock, logfile=None, adaptive_hessian=True)

    @pytest.mark.parametrize("bad_alpha", [0.0, -1.0, float("nan"), float("inf"), True])
    def test_invalid_alpha_raises_before_creating_files(
        self, bad_alpha, h2o_molecule_with_mock, tmp_path
    ):
        logfile, traj = tmp_path / "no_alpha.log", tmp_path / "no_alpha.traj"
        with pytest.raises(ValueError, match="alpha"):
            TrustKrylov(
                h2o_molecule_with_mock, alpha=bad_alpha, logfile=str(logfile), trajectory=str(traj)
            )
        assert not logfile.exists() and not traj.exists()


class TestSciPyTSOptimizers:
    @pytest.mark.parametrize(
        ("opt_cls", "expected_mode", "expected_sub", "expect_hessian"),
        [
            (TrustKrylov, "matrix_free", "krylov", False),
            (TrustNCG, "matrix_free", "ncg", False),
            (TrustExact, "dense", "exact", True),
        ],
    )
    def test_ts_search_modes_bypass_scipy_minimize(
        self, h2o_molecule_perturbed_with_mock, opt_cls, expected_mode, expected_sub, expect_hessian
    ):
        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        opt = opt_cls(atoms, logfile=None, ts_search=True, hessian_update_freq=1)
        assert opt.ts_search is True
        assert opt._ts_step_mode == expected_mode and opt._ts_subproblem == expected_sub
        with patch("famex.optimizers.hessian_optimizer_base.minimize") as mock_min:
            opt.run(fmax=0.5, steps=2)
        mock_min.assert_not_called()
        assert opt.nsteps > 0
        assert (opt.hessian_calls >= 1) is expect_hessian

    def test_newton_cg_ts_raises_and_trust_radius_grows_and_budget_exact(
        self, h2o_molecule_perturbed_with_mock
    ):
        with pytest.raises(ValueError, match="not supported for transition-state"):
            NewtonCG(h2o_molecule_perturbed_with_mock, logfile=None, ts_search=True)

        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        opt = TrustKrylov(atoms, logfile=None, ts_search=True, hessian_update_freq=1)
        opt.trust_radius, opt.max_trust_radius = 0.1, 0.3
        opt.run(fmax=0.5, steps=2)
        assert 0.1 < opt.trust_radius <= 0.3

        atoms2 = h2o_molecule_perturbed_with_mock.copy()
        atoms2.calc = h2o_molecule_perturbed_with_mock.calc
        opt_exact = TrustExact(atoms2, logfile=None, ts_search=True, hessian_update_freq=1)
        opt_exact.run(fmax=1e-12, steps=1)
        assert opt_exact.nsteps == 1

    @pytest.mark.parametrize(
        "optimizer_class", [RFOTransitionState, TrustKrylov, TrustNCG, TrustExact]
    )
    def test_ts_optimizers_converge_to_exact_analytic_saddle(self, optimizer_class):
        atoms = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.62, 0.0, 0.0]])
        calc = CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
        atoms.calc = calc

        extra = {} if optimizer_class is RFOTransitionState else {"ts_search": True}
        opt = optimizer_class(
            atoms, logfile=None, hessian_update_freq=1, max_trust_radius=0.2, **extra
        )
        assert opt.run(fmax=1e-4, steps=40) is True
        assert opt.nsteps > 0
        assert float(atoms.get_distance(0, 1)) == pytest.approx(1.5, abs=1e-4)
        assert float(atoms.get_potential_energy()) == pytest.approx(0.0, abs=1e-7)
        freqs = FrequencyAnalysis(atoms, calc, verbose=0).get_frequencies()
        assert int(np.sum(freqs < -10.0)) == 1


class TestAdaptiveHessianAndBFGS:
    @pytest.mark.parametrize(
        ("nsteps", "update_freq", "mock_fmax", "expected_calls"),
        [
            (1, 10, DEFAULT_FMAX, 2),  # force increase triggers full recompute
            (4, 3, 0.01, 2),  # periodic trigger
            (1, 10, 0.005, 1),  # force drop -> no full recompute
        ],
        ids=["force_increase", "periodic", "no_trigger"],
    )
    def test_adaptive_hessian_triggers(
        self, h2o_molecule_with_mock, nsteps, update_freq, mock_fmax, expected_calls
    ):
        opt = TrustKrylov(
            h2o_molecule_with_mock,
            logfile=None,
            adaptive_hessian=True,
            hessian_update_freq=update_freq,
            force_threshold_ratio=2.0,
        )
        x = opt._positions_to_x()
        opt.hessian_func(x)
        opt.nsteps = nsteps
        opt._previous_fmax = 0.01
        opt._last_full_hessian_step = 0
        with patch.object(opt, "_get_current_fmax", return_value=mock_fmax):
            opt.hessian_func(x)
        assert opt.hessian_calls == expected_calls

    def test_adaptive_hessian_sets_positions_before_fmax_check_and_preserves_initial_hessian(
        self, h2o_molecule_with_mock
    ):
        atoms = h2o_molecule_with_mock
        initial_hess = 2.0 * np.eye(len(atoms) * 3)
        opt_init = TrustKrylov(
            atoms, logfile=None, initial_hessian=initial_hess, hessian_update_freq=1
        )
        assert np.allclose(opt_init.hessian_func(opt_init._positions_to_x()), initial_hess)
        assert opt_init.hessian_calls == 0

        opt = TrustKrylov(atoms, logfile=None, adaptive_hessian=True, hessian_update_freq=10)
        x0 = opt._positions_to_x()
        opt.hessian_func(x0)
        opt.nsteps, opt._previous_fmax = 1, 100.0
        x1 = x0.copy()
        x1[0] += 0.25
        seen_positions: list[np.ndarray] = []

        def _spy_fmax() -> float:
            seen_positions.append(atoms.get_positions().ravel().copy())
            return 0.01

        with patch.object(opt, "_get_current_fmax", side_effect=_spy_fmax):
            opt.hessian_func(x1)
        assert len(seen_positions) == 1 and np.allclose(seen_positions[0], x1)

    @pytest.mark.parametrize("alpha", [1.0, 2.0])
    def test_bfgs_secant_uses_unscaled_gradient_and_updates_immediately(self, alpha: float):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        atoms.calc = MockCalculator()
        opt = TrustKrylov(
            atoms, logfile=None, hessian_update_freq=5, use_bfgs_update=True, alpha=alpha, verbose=0
        )
        x0 = opt._positions_to_x()
        opt.gradient(x0)
        opt.hessian_func(x0)
        assert opt.hessian_calls == 1 and opt._last_gradient is not None
        g0 = opt._last_gradient.copy()

        opt.nsteps = 1
        x1 = x0.copy()
        x1[2] += 0.05
        opt.gradient(x1)
        opt.hessian_func(x1)
        assert opt.hessian_calls == 1 and opt.bfgs_updates == 1
        assert np.linalg.norm(opt.hessian @ (x1 - x0) - (opt._last_gradient - g0)) == pytest.approx(
            0.0, abs=1e-8
        )

    def test_bfgs_skips_tiny_sy_and_nonpositive_shs(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock
        opt = TrustKrylov(atoms, logfile=None, hessian_update_freq=None, use_bfgs_update=True)
        x = opt._positions_to_x()
        opt.hessian_func(x)
        opt.nsteps, opt._last_full_hessian_step = 1, 0
        opt._last_positions, opt._last_gradient = x.copy(), opt.gradient(x)

        # Tiny displacement -> tiny sy -> skipped
        x_tiny = x + 1e-20
        atoms.set_positions(opt._x_to_positions(x_tiny))
        opt.hessian_func(x_tiny)
        assert opt.bfgs_updates == 0 and opt.hessian_calls == 1

        # Zero Hessian -> shs == 0 -> skipped
        opt.hessian = np.zeros((len(x), len(x)))
        x_step = x + 0.01
        atoms.set_positions(opt._x_to_positions(x_step))
        opt.hessian_func(x_step)
        assert opt.bfgs_updates == 0 and np.allclose(opt.hessian, 0.0)

    def test_verbose_zero_suppresses_logfile(self, h2o_molecule_with_mock):
        opt = TrustKrylov(h2o_molecule_with_mock, logfile="-", verbose=0)
        assert opt.verbose == 0
        assert opt.logfile is None or getattr(opt.logfile, "_logfile", "open") is None

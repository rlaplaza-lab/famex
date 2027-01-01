"""Core tests for SciPy and Hessian-based optimizers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.optimizers.constants import max_atomic_force
from famex.optimizers.hessian_optimizer_base import ConvergedError, HessianOptimizerBase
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
from tests.helpers import CHDoubleWellCalculator, h2_atoms

SCIPY_METHODS = ("trust-krylov", "trust-ncg", "trust-exact", "Newton-CG")


def _opt(atoms: Atoms, method: str = "trust-krylov", **kw: object) -> HessianOptimizerBase:
    kw.setdefault("logfile", None)
    return HessianOptimizerBase(atoms, method=method, **kw)


def _dup(src: Atoms) -> Atoms:
    dup = src.copy()
    dup.calc = src.calc
    return dup


class TestSciPyOptimizersBasic:
    @pytest.mark.parametrize("method", SCIPY_METHODS)
    def test_optimizer_initialization_and_parameters(
        self, method, h2o_molecule_perturbed_with_mock
    ):
        atoms = h2o_molecule_perturbed_with_mock
        assert _opt(atoms, method).method == method
        assert _opt(atoms, "rfo", ts_search=True).ts_search

        opt = _opt(
            atoms,
            method,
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
        ) == (5, "finite_differences", True, True)

    def test_objective_gradient_radii_and_scipy_options(self, h2o_molecule_perturbed_with_mock):
        atoms = h2o_molecule_perturbed_with_mock
        minima_opt, ts_opt = _opt(atoms), _opt(atoms, ts_search=True)
        x = atoms.get_positions().ravel()
        assert np.isclose(minima_opt.objective(x), atoms.get_potential_energy())
        assert np.allclose(minima_opt.gradient(x), -atoms.get_forces().ravel())
        assert (minima_opt.trust_radius, minima_opt.max_trust_radius) == (0.1, 0.3)
        assert (ts_opt.trust_radius, ts_opt.max_trust_radius) == (0.05, 0.15)

        opt = _opt(
            atoms,
            trust_radius=0.1,
            max_trust_radius=0.3,
            hessian_update_freq=1,
            use_bfgs_update=False,
        )
        mock_result = MagicMock(x=x, nit=1, message="converged")
        with patch(
            "famex.optimizers.hessian_optimizer_base.minimize", return_value=mock_result
        ) as mock_min:
            opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)

        options = mock_min.call_args.kwargs["options"]
        assert options["initial_trust_radius"] == 0.1
        assert options["max_trust_radius"] == 0.3

    def test_hessian_no_periodic_recompute_when_update_freq_none(
        self, h2o_molecule_perturbed_with_mock
    ):
        opt = _opt(h2o_molecule_perturbed_with_mock, hessian_update_freq=None)
        x = h2o_molecule_perturbed_with_mock.get_positions().ravel()
        opt.hessian_func(x)
        for step in range(1, QUICK_STEPS + 4):
            opt.nsteps = step
            opt.hessian_func(x)
        assert opt.hessian_calls == 1

    @pytest.mark.parametrize("method", SCIPY_METHODS)
    def test_optimizer_optimization_quality(self, method, mock_backend):
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.8, 0.6, 0], [-0.8, 0.6, 0]])
        atoms.calc = mock_backend
        initial_energy = atoms.get_potential_energy()
        initial_positions = atoms.get_positions().copy()

        opt = _opt(atoms, method)
        assert opt.run(fmax=DEFAULT_FMAX, steps=DEFAULT_STEPS) is True
        assert atoms.get_potential_energy() < initial_energy - 1e-6
        assert np.max(np.abs(atoms.get_positions() - initial_positions)) > 1e-6
        assert opt.get_number_of_steps() > 0
        assert float(np.max(np.linalg.norm(atoms.get_forces(), axis=1))) < DEFAULT_FMAX


class TestConvergedErrorAndEdgeCases:
    def test_converged_error_raised_in_callback_and_caught_in_run(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock
        opt = _opt(atoms)
        opt.fmax, opt.max_steps = 100.0, DEFAULT_STEPS
        x = atoms.get_positions().ravel()
        atoms.set_positions(x.reshape(-1, 3))
        assert bool(opt.converged(atoms.get_forces().ravel())) is True

        with pytest.raises(ConvergedError, match="converged"):
            opt.callback(x)
        assert opt.nsteps == 1

        opt2 = _opt(atoms)
        opt2.callback = MagicMock(side_effect=ConvergedError)  # type: ignore[method-assign]
        assert opt2.run(fmax=LOOSE_FMAX, steps=DEFAULT_STEPS) is True

    def test_run_edge_cases_nsteps_verbose_zero_and_not_converged(
        self, h2o_molecule_with_mock, h2o_molecule_perturbed_with_mock, caplog
    ):
        opt_quiet = _opt(_dup(h2o_molecule_with_mock), logfile="-", verbose=0)
        assert opt_quiet.verbose == 0
        assert getattr(opt_quiet.logfile, "_logfile", opt_quiet.logfile) is None

        opt_resume = _opt(_dup(h2o_molecule_with_mock))
        opt_resume.nsteps = QUICK_STEPS + 3
        assert opt_resume.run(fmax=LOOSE_FMAX, steps=DEFAULT_STEPS) is True
        assert opt_resume.nsteps >= QUICK_STEPS + 3

        with caplog.at_level("DEBUG"):
            _opt(_dup(h2o_molecule_perturbed_with_mock), verbose=2).run(
                fmax=LOOSE_FMAX, steps=QUICK_STEPS
            )
        assert any("trust-krylov" in r.getMessage().lower() for r in caplog.records)

        opt_conv = _opt(_dup(h2o_molecule_with_mock), verbose=1)
        assert opt_conv.run(fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS) is True
        assert max_atomic_force(opt_conv._constrained_forces()) < VERY_LOOSE_FMAX

        atoms_zero = _dup(h2o_molecule_perturbed_with_mock)
        orig_pos = atoms_zero.get_positions().copy()
        opt_zero = _opt(atoms_zero, "trust-exact", verbose=0)
        assert opt_zero.run(fmax=TIGHT_FMAX, steps=0) is False
        assert opt_zero.nsteps == 0
        assert opt_zero.hessian_calls == 0
        np.testing.assert_allclose(atoms_zero.get_positions(), orig_pos)

        opt_unconv = _opt(_dup(h2o_molecule_perturbed_with_mock), verbose=1)
        assert opt_unconv.run(fmax=TIGHT_FMAX, steps=QUICK_STEPS) is False
        assert opt_unconv.nsteps == QUICK_STEPS


class TestOptimizerErrors:
    def test_invalid_update_freq_restart_unknown_kwarg_and_force_errors(
        self, h2o_molecule_with_mock, monkeypatch
    ):
        for bad_freq in (-1, 0):
            with pytest.raises(ValueError, match="hessian_update_freq"):
                _opt(h2o_molecule_with_mock, hessian_update_freq=bad_freq)
        with pytest.raises(NotImplementedError, match="(?i)restart"):
            _opt(h2o_molecule_with_mock, restart="state.pckl")
        with pytest.raises(TypeError, match="alpha"):
            _opt(h2o_molecule_with_mock, alpha=2.0)

        opt = _opt(h2o_molecule_with_mock, hessian_update_freq=None, use_bfgs_update=False)
        monkeypatch.setattr(opt.freq_analysis, "require_hessian", lambda method=None: None)
        with pytest.raises(ValueError, match="Expected square 2D Hessian"):
            opt.hessian_func(h2o_molecule_with_mock.get_positions().ravel())

        with (
            patch.object(h2o_molecule_with_mock, "get_forces", side_effect=RuntimeError("Error")),
            pytest.raises(RuntimeError, match="Error"),
        ):
            opt.converged()
        with (
            patch.object(
                h2o_molecule_with_mock, "get_forces", side_effect=RuntimeError("no forces")
            ),
            pytest.raises(RuntimeError, match="no forces"),
        ):
            _opt(h2o_molecule_with_mock, adaptive_hessian=True).run(steps=1)


class TestSciPyTSOptimizers:
    @pytest.mark.parametrize(
        ("method", "expected_mode", "expect_full_raw"),
        [
            ("trust-krylov", "matrix_free", False),
            ("trust-ncg", "matrix_free", False),
            ("trust-exact", "dense", True),
        ],
    )
    def test_ts_search_modes_bypass_scipy_minimize(
        self, h2o_molecule_perturbed_with_mock, method, expected_mode, expect_full_raw
    ):
        opt = _opt(
            _dup(h2o_molecule_perturbed_with_mock), method, ts_search=True, hessian_update_freq=1
        )
        assert opt.ts_search is True
        assert opt._ts_step_mode == expected_mode
        with (
            patch("famex.optimizers.hessian_optimizer_base.minimize") as mock_min,
            patch.object(
                opt, "_compute_full_raw_hessian", wraps=opt._compute_full_raw_hessian
            ) as mock_full_raw,
        ):
            opt.run(fmax=0.5, steps=2)
        mock_min.assert_not_called()
        assert opt.nsteps > 0
        assert mock_full_raw.called is expect_full_raw
        assert (opt._raw_hessian is not None) is expect_full_raw

    def test_newton_cg_ts_raises_and_trust_radius_grows_and_budget_exact(
        self, h2o_molecule_perturbed_with_mock
    ):
        with pytest.raises(ValueError, match="not supported for transition-state"):
            _opt(h2o_molecule_perturbed_with_mock, "Newton-CG", ts_search=True)

        opt = _opt(_dup(h2o_molecule_perturbed_with_mock), ts_search=True, hessian_update_freq=1)
        opt.trust_radius, opt.max_trust_radius = 0.1, 0.3
        opt.run(fmax=0.5, steps=2)
        assert 0.1 < opt.trust_radius <= 0.3

        opt_exact = _opt(
            _dup(h2o_molecule_perturbed_with_mock),
            "trust-exact",
            ts_search=True,
            hessian_update_freq=1,
        )
        opt_exact.run(fmax=1e-12, steps=1)
        assert opt_exact.nsteps == 1

    @pytest.mark.parametrize("method", ["rfo", "trust-krylov", "trust-ncg", "trust-exact"])
    def test_ts_optimizers_converge_to_exact_analytic_saddle(self, method):
        atoms = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.62, 0.0, 0.0]])
        calc = CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
        atoms.calc = calc
        opt = _opt(atoms, method, ts_search=True, hessian_update_freq=1, max_trust_radius=0.2)
        assert opt.run(fmax=1e-4, steps=40) is True
        assert opt.nsteps > 0
        assert float(atoms.get_distance(0, 1)) == pytest.approx(1.5, abs=1e-4)
        assert float(atoms.get_potential_energy()) == pytest.approx(0.0, abs=1e-7)
        assert int(np.sum(FrequencyAnalysis(atoms, calc, verbose=0).get_frequencies() < -10.0)) == 1


class TestAdaptiveHessianAndBFGS:
    @pytest.mark.parametrize(
        ("nsteps", "update_freq", "mock_fmax", "expected_calls"),
        [
            (1, 10, DEFAULT_FMAX, 2),
            (4, 3, 0.01, 2),
            (1, 10, 0.005, 1),
        ],
        ids=["force_increase", "periodic", "no_trigger"],
    )
    def test_adaptive_hessian_triggers(
        self, h2o_molecule_with_mock, nsteps, update_freq, mock_fmax, expected_calls
    ):
        opt = _opt(
            h2o_molecule_with_mock,
            adaptive_hessian=True,
            hessian_update_freq=update_freq,
            force_threshold_ratio=2.0,
        )
        x = h2o_molecule_with_mock.get_positions().ravel()
        opt.hessian_func(x)
        opt.nsteps, opt._previous_fmax, opt._last_full_hessian_step = nsteps, 0.01, 0
        grad = np.zeros_like(x)
        grad[0] = mock_fmax
        with patch.object(opt, "_get_or_eval_cartesian_gradient", return_value=grad):
            opt.hessian_func(x)
        assert opt.hessian_calls == expected_calls

    def test_adaptive_hessian_sets_positions_before_fmax_check_and_preserves_initial_hessian(
        self, h2o_molecule_with_mock
    ):
        atoms = h2o_molecule_with_mock
        initial_hess = 2.0 * np.eye(len(atoms) * 3)
        opt_init = _opt(atoms, initial_hessian=initial_hess, hessian_update_freq=1)
        assert np.allclose(opt_init.hessian_func(atoms.get_positions().ravel()), initial_hess)
        assert opt_init.hessian_calls == 0

        opt = _opt(atoms, adaptive_hessian=True, hessian_update_freq=10)
        x0 = atoms.get_positions().ravel()
        opt.hessian_func(x0)
        opt.nsteps, opt._previous_fmax = 1, 100.0
        x1 = x0.copy()
        x1[0] += 0.25
        seen_positions: list[np.ndarray] = []
        orig_get_forces = atoms.get_forces

        def _spy_forces(*args, **kwargs):
            seen_positions.append(atoms.get_positions().ravel().copy())
            return orig_get_forces(*args, **kwargs)

        with patch.object(atoms, "get_forces", side_effect=_spy_forces):
            opt.hessian_func(x1)
        assert len(seen_positions) == 1
        assert np.allclose(seen_positions[0], x1)

    def test_bfgs_secant_uses_cartesian_gradient_and_updates_immediately(self):
        atoms = h2_atoms(axis="z")
        atoms.calc = MockCalculator()
        opt = _opt(atoms, hessian_update_freq=5, use_bfgs_update=True, verbose=0)
        x0 = atoms.get_positions().ravel()
        opt.gradient(x0)
        opt.hessian_func(x0)
        assert opt.hessian_calls == 1
        assert opt._last_gradient is not None
        g0 = opt._last_gradient.copy()

        opt.nsteps = 1
        x1 = x0.copy()
        x1[2] += 0.05
        opt.gradient(x1)
        opt.hessian_func(x1)
        assert opt.hessian_calls == 1
        assert opt.bfgs_updates == 1
        assert np.linalg.norm(opt.hessian @ (x1 - x0) - (opt._last_gradient - g0)) == pytest.approx(
            0.0, abs=1e-8
        )

    def test_bfgs_skips_tiny_sy_and_nonpositive_shs(self, h2o_molecule_with_mock):
        atoms = h2o_molecule_with_mock
        opt = _opt(atoms, hessian_update_freq=None, use_bfgs_update=True)
        x = atoms.get_positions().ravel()
        opt.hessian_func(x)
        opt.nsteps, opt._last_full_hessian_step = 1, 0
        opt._last_positions, opt._last_gradient = x.copy(), opt.gradient(x)

        for x_next, zero_h in ((x + 1e-20, False), (x + 0.01, True)):
            if zero_h:
                opt.hessian = np.zeros((len(x), len(x)))
            atoms.set_positions(x_next.reshape(-1, 3))
            opt.hessian_func(x_next)
            assert opt.bfgs_updates == 0
            assert opt.hessian_calls == 1
            if zero_h:
                assert np.allclose(opt.hessian, 0.0)

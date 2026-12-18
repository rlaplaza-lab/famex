"""Tests for RFO (Rational Function Optimization) transition state optimizer."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from famex.optimizers.rfo_optimizer import ConvergedError, RFOTransitionState
from famex.optimizers.ts_step import TSStepResult
from tests.constants import DEFAULT_STEPS, LOOSE_FMAX, QUICK_STEPS, QUICK_STEPS_EXTENDED
from tests.helpers import StandardTestAssertions


class TestRFOTransitionState:
    def test_rfo_initialization(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock

        opt = RFOTransitionState(
            atoms,
            logfile=None,
            hessian_update_freq=10,
            trust_radius=0.02,
            max_trust_radius=0.06,
        )

        assert opt.hessian_update_freq == 10
        assert opt.trust_radius == 0.02
        assert opt.max_trust_radius == 0.06

    def test_rfo_default_trust_radii(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None)
        assert opt.trust_radius == 0.02
        assert opt.max_trust_radius == 0.06
        assert opt.hessian_update_freq == 1

    def test_rfo_gradient_function(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None)
        x = opt._positions_to_x()
        grad = opt._get_ts_gradient(x)

        assert grad.shape == (9,)
        forces = atoms.get_forces()
        raw_grad = -forces.ravel()
        assert np.linalg.norm(grad) <= np.linalg.norm(raw_grad) + 1e-10

    def test_rfo_optimization_quality(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock

        initial_energy = atoms.get_potential_energy()
        initial_positions = atoms.get_positions().copy()

        opt = RFOTransitionState(atoms, logfile=None, hessian_update_freq=5, trust_radius=0.02)
        opt.run(fmax=LOOSE_FMAX * 2, steps=DEFAULT_STEPS)

        final_energy = atoms.get_potential_energy()
        final_positions = atoms.get_positions()
        forces = atoms.get_forces()

        assert abs(final_energy - initial_energy) > 1e-6, "RFO should change energy"
        assert np.max(np.abs(final_positions - initial_positions)) > 1e-6, (
            "RFO should change positions"
        )
        assert opt.get_number_of_steps() > 0, "RFO should report steps"
        StandardTestAssertions.assert_energy_reasonable(final_energy, backend="mock")
        StandardTestAssertions.assert_forces_reasonable(forces, backend="mock")

    def test_converged_error_handling(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None, hessian_update_freq=5)
        original_converged = opt.converged

        def mock_converged(forces):
            if opt.nsteps > 0:
                raise ConvergedError
            return original_converged(forces)

        opt.converged = mock_converged
        result = opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS_EXTENDED)
        assert result is True
        assert opt.nsteps > 0

    def test_zero_step_exits_without_crash(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None, hessian_update_freq=5)
        n = 3 * len(atoms)
        zero_result = TSStepResult(
            step=np.zeros(n),
            predicted_energy_change=0.0,
            transition_mode=np.zeros(n),
            alpha=1.0,
        )
        with patch(
            "famex.optimizers.rfo_optimizer.compute_restricted_prfo_step",
            return_value=zero_result,
        ):
            result = opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
        assert result is False
        assert opt.nsteps == 0

    def test_rfo_preserves_and_projects_initial_hessian_on_step_1(
        self, water_dissociation_ts_with_mock
    ):
        atoms = water_dissociation_ts_with_mock
        n = len(atoms) * 3
        initial_hess = np.eye(n)
        initial_hess[0, 0] = -1.0

        opt = RFOTransitionState(
            atoms,
            logfile=None,
            initial_hessian=initial_hess,
            hessian_update_freq=1,
        )
        assert opt._last_full_hessian_step == 0
        x = opt._positions_to_x()
        projected = opt._refresh_projected_hessian(x, log_reuse=False)
        assert opt.hessian_calls == 0
        # Must be TR-projected (translation vector in null space)
        tx = np.zeros(n)
        tx[0::3] = 1.0
        assert np.linalg.norm(projected @ tx) < 1e-10

    def test_ts_driver_syncs_trust_radius_skips_alpha_and_hessian_on_rejection(
        self, water_dissociation_ts_with_mock
    ):
        from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop

        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(
            atoms,
            logfile=None,
            trust_radius=0.08,
            min_trust_radius=0.01,
            max_trust_radius=0.2,
            hessian_update_freq=1,
        )
        seen_trust_radii: list[float] = []
        observed_frames: list[int] = []
        opt.attach(lambda: observed_frames.append(opt.nsteps))
        opt._rfo_alpha = 2.0
        x0 = opt._positions_to_x()
        n = len(x0)

        def compute_step(pos: np.ndarray) -> TSStepResult:
            seen_trust_radii.append(opt.trust_radius)
            # First call triggers full Hessian at step 0; retries at unchanged x must reuse it.
            opt._refresh_projected_hessian(pos, log_reuse=False)
            step = np.zeros(n)
            step[0] = opt.trust_radius
            return TSStepResult(
                step=step,
                predicted_energy_change=-0.01,
                transition_mode=np.eye(n)[0],
                alpha=99.0,
            )

        with patch.object(atoms, "get_potential_energy", return_value=10.0):
            converged, x_final, final_trust, _energy = run_ts_optimization_loop(
                opt,
                x0,
                compute_step=compute_step,
                x_to_positions=opt._x_to_positions,
                atoms=atoms,
                options=TSDriverOptions(),
                max_steps=5,
                trust_radius=0.08,
                min_trust_radius=0.01,
                max_trust_radius=0.2,
                previous_energy=0.0,
                update_rfo_alpha=lambda a: setattr(opt, "_rfo_alpha", a),
            )

        assert converged is False
        assert np.allclose(x_final, x0)
        # Trust radius must shrink strictly across retries and match optimizer.trust_radius
        assert len(seen_trust_radii) >= 2
        assert seen_trust_radii[1] < seen_trust_radii[0]
        assert final_trust == pytest.approx(0.01)
        assert opt.trust_radius == pytest.approx(final_trust)
        # Rejected steps must not mutate _rfo_alpha, emit duplicate frames, or recompute Hessian
        assert opt._rfo_alpha == pytest.approx(2.0)
        assert observed_frames == []
        assert opt.hessian_calls == 1

    @pytest.mark.parametrize("bad_energy", [float("nan"), float("inf"), float("-inf")])
    def test_ts_driver_rejects_non_finite_energy(self, water_dissociation_ts_with_mock, bad_energy):
        from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop

        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None, trust_radius=0.04, min_trust_radius=0.02)
        x0 = opt._positions_to_x()
        n = len(x0)

        with patch.object(atoms, "get_potential_energy", return_value=bad_energy):
            converged, x_final, _trust, _energy = run_ts_optimization_loop(
                opt,
                x0,
                compute_step=lambda _x: TSStepResult(
                    step=np.eye(n)[0] * opt.trust_radius,
                    predicted_energy_change=-0.01,
                    transition_mode=np.eye(n)[0],
                ),
                x_to_positions=opt._x_to_positions,
                atoms=atoms,
                options=TSDriverOptions(),
                max_steps=3,
                trust_radius=0.04,
                min_trust_radius=0.02,
                max_trust_radius=0.1,
                previous_energy=0.0,
            )

        assert converged is False
        assert np.allclose(x_final, x0)
        assert np.allclose(atoms.get_positions().ravel(), x0)

    def test_ts_driver_constrained_atoms_no_x_drift_and_zero_fixed_gradient(
        self, water_dissociation_ts_with_mock
    ):
        from ase.constraints import FixAtoms

        from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop

        atoms = water_dissociation_ts_with_mock
        atoms.set_constraint(FixAtoms(indices=[0]))
        opt = RFOTransitionState(atoms, logfile=None, trust_radius=0.05)

        x0 = opt._positions_to_x()
        grad = opt._get_ts_gradient(x0)
        # Fixed atom 0 must have strictly zero gradient (TR projection must not re-introduce it).
        assert np.allclose(grad[:3], 0.0, atol=1e-12)

        n = len(x0)
        proposed = np.zeros(n)
        proposed[0] = 0.05  # Attempt to move fixed atom 0
        proposed[3] = 0.01  # Move free atom 1

        with patch.object(atoms, "get_potential_energy", return_value=0.0):
            _conv, x_final, _trust, _energy = run_ts_optimization_loop(
                opt,
                x0,
                compute_step=lambda _x: TSStepResult(
                    step=proposed,
                    predicted_energy_change=0.0,
                    transition_mode=np.eye(n)[3],
                ),
                x_to_positions=opt._x_to_positions,
                atoms=atoms,
                options=TSDriverOptions(),
                max_steps=1,
                trust_radius=0.05,
                min_trust_radius=0.001,
                max_trust_radius=0.1,
                previous_energy=0.0,
            )
        # x_final must read back constrained positions (atom 0 unchanged!)
        assert np.allclose(x_final[:3], x0[:3])
        assert x_final[3] == pytest.approx(x0[3] + 0.01)

    def test_rfo_refreshes_previous_energy_on_subsequent_run(self, water_dissociation_ts_with_mock):
        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None)
        opt.nsteps = 2
        opt._previous_energy = -9999.0

        expected_energy = float(atoms.get_potential_energy())
        # Immediately stop with zero step so we inspect _previous_energy refreshed at run start
        n = len(atoms) * 3
        zero_result = TSStepResult(
            step=np.zeros(n),
            predicted_energy_change=0.0,
            transition_mode=np.zeros(n),
            alpha=1.0,
        )
        with patch(
            "famex.optimizers.rfo_optimizer.compute_restricted_prfo_step",
            return_value=zero_result,
        ):
            opt.run(fmax=1e-12, steps=1)
        assert opt._previous_energy == pytest.approx(expected_energy)

    def test_ts_driver_logs_euclidean_final_max_force(self, water_dissociation_ts_with_mock):
        from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop

        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(atoms, logfile=None)
        opt.fmax = 1e-6
        x0 = opt._positions_to_x()
        n = len(x0)

        with (
            patch.object(
                atoms,
                "get_forces",
                return_value=np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            ),
            patch("famex.optimizers.ts_driver.log_final_max_force") as mock_fmax,
        ):
            run_ts_optimization_loop(
                opt,
                x0,
                compute_step=lambda _x: TSStepResult(
                    step=np.zeros(n),
                    predicted_energy_change=0.0,
                    transition_mode=np.zeros(n),
                ),
                x_to_positions=opt._x_to_positions,
                atoms=atoms,
                options=TSDriverOptions(log_stopped_without_converging=True),
                max_steps=1,
                trust_radius=0.02,
                min_trust_radius=0.001,
                max_trust_radius=0.06,
                previous_energy=0.0,
            )
        mock_fmax.assert_called_once()
        assert mock_fmax.call_args.args[0] == pytest.approx(np.sqrt(3.0))

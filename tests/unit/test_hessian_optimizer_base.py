"""Parametrized unit tests for HessianOptimizerBase across SciPy and RFO subclasses."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths, FixInternals

from famex.constraints import HarmonicBondASEConstraint
from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper
from famex.optimizers.hessian_optimizer_base import (
    ConvergedError,
    HessianOptimizerBase,
    RFOTransitionState,
    TrustExact,
    TrustKrylov,
    extract_linear_frozen_dofs,
    run_ts_optimization_loop,
)
from famex.optimizers.ts_step import TSStepResult
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import project_gradient
from famex.utils.path_security import PathSecurityError
from famex.utils.profiler import PerformanceProfiler
from tests.constants import DEFAULT_FMAX, LOOSE_FMAX, QUICK_STEPS, QUICK_STEPS_EXTENDED
from tests.helpers import QuadraticCalculator, StandardTestAssertions, h2_atoms, water_c2v_atoms

HESSIAN_OPTIMIZER_CLASSES = (TrustKrylov, TrustExact, RFOTransitionState)


def _eval_hessian(opt: HessianOptimizerBase, x: np.ndarray) -> np.ndarray:
    if isinstance(opt, RFOTransitionState):
        hessian, _basis = opt._refresh_projected_hessian_with_basis(x, log_reuse=True)
        return hessian
    return opt.hessian_func(x)


@pytest.mark.parametrize("opt_cls", HESSIAN_OPTIMIZER_CLASSES)
class TestHessianOptimizerBaseShared:
    def test_positions_conversion_and_convergence_check(
        self, opt_cls, h2o_molecule_perturbed_with_mock
    ) -> None:
        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        opt = opt_cls(atoms, logfile=None)

        x = opt._positions_to_x()
        assert x.shape == (9,)
        positions_back = opt._x_to_positions(x)
        assert positions_back.shape == (3, 3)
        np.testing.assert_allclose(positions_back, atoms.positions)

        opt.fmax = DEFAULT_FMAX
        assert opt.converged(np.array([0.001, 0.001, 0.001]))
        assert not opt.converged(np.array([0.1, 0.1, 0.1]))

    def test_hessian_computation_caching_and_update_frequency(
        self, opt_cls, h2o_molecule_perturbed_with_mock
    ) -> None:
        opt = opt_cls(h2o_molecule_perturbed_with_mock, logfile=None, hessian_update_freq=3)
        x = opt._positions_to_x()

        hessian = _eval_hessian(opt, x)
        StandardTestAssertions.assert_hessian_valid(hessian, expected_shape=(9, 9))
        assert opt.hessian_calls == 1

        opt.nsteps = 1
        opt._last_full_hessian_step = 0
        _eval_hessian(opt, x)
        assert opt.hessian_calls == 1

        opt.nsteps = 3
        opt._last_full_hessian_step = 0
        _eval_hessian(opt, x)
        assert opt.hessian_calls == 2

    def test_basic_run_step_counting_and_step_zero_convergence(
        self, opt_cls, h2o_molecule_perturbed_with_mock
    ) -> None:
        atoms_run = h2o_molecule_perturbed_with_mock.copy()
        atoms_run.calc = h2o_molecule_perturbed_with_mock.calc
        init_pos = atoms_run.get_positions().copy()

        opt_zero = opt_cls(h2o_molecule_perturbed_with_mock, logfile=None)
        assert opt_zero.run(fmax=1e6, steps=5) is True
        assert opt_zero.nsteps == 0 and opt_zero.hessian_calls == 0

        opt = opt_cls(atoms_run, logfile=None, hessian_update_freq=5)
        opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS_EXTENDED)
        assert 0 < opt.nsteps <= QUICK_STEPS_EXTENDED and opt.get_number_of_steps() == opt.nsteps
        assert not np.allclose(atoms_run.get_positions(), init_pos)

    def test_validates_calculator_and_paths_before_creating_files(
        self, opt_cls, h2o_molecule, h2o_molecule_with_mock, tmp_path
    ) -> None:
        logfile, traj = tmp_path / "no_calc.log", tmp_path / "no_calc.traj"
        with pytest.raises(ValueError, match="calculator"):
            opt_cls(h2o_molecule.copy(), logfile=str(logfile), trajectory=str(traj))
        assert not logfile.exists() and not traj.exists()

        with pytest.raises(PathSecurityError, match="Unsafe logfile path"):
            opt_cls(h2o_molecule_with_mock, logfile="../bad.log")
        with pytest.raises(PathSecurityError, match="Unsafe trajectory path"):
            opt_cls(h2o_molecule_with_mock, trajectory="../bad.traj")

    def test_wraps_calculator_with_profiler_and_uses_euclidean_fmax(
        self, opt_cls, h2o_molecule_perturbed_with_mock
    ) -> None:
        profiler = PerformanceProfiler()
        opt = opt_cls(h2o_molecule_perturbed_with_mock, logfile=None, profiler=profiler)
        assert isinstance(opt.atoms.calc, ProfilerCalculatorWrapper)

        sample_forces = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        with patch.object(opt.atoms, "get_forces", return_value=sample_forces):
            assert opt._get_current_fmax() == pytest.approx(np.sqrt(3.0))

        opt.run(fmax=0.5, steps=QUICK_STEPS)
        assert profiler.get_summary()["calculator_calls"]["forces"] >= 1


class TestHessianOptimizerBaseValidationAndConstraints:
    def test_invalid_base_method_raises(self, h2o_molecule_with_mock) -> None:
        with pytest.raises(ValueError, match="Invalid method"):
            HessianOptimizerBase(h2o_molecule_with_mock, method="invalid-method", logfile=None)

    def test_canonicalized_methods_and_rfo_requires_ts_search(self, h2o_molecule_with_mock) -> None:
        opt_ncg = HessianOptimizerBase(h2o_molecule_with_mock, method="newton-cg", logfile=None)
        assert opt_ncg.method == "Newton-CG"

        opt_tk = HessianOptimizerBase(h2o_molecule_with_mock, method="trust_krylov", logfile=None)
        assert opt_tk.method == "trust-krylov"

        with pytest.raises(ValueError, match="ts_search=True"):
            HessianOptimizerBase(
                h2o_molecule_with_mock, method="rfo", ts_search=False, logfile=None
            )

    def test_unconstrained_anisotropic_pes_keeps_rotational_dofs_in_ts_basis(self) -> None:
        from ase.constraints import Hookean

        aniso, tethered = water_c2v_atoms(), water_c2v_atoms()
        aniso.calc = QuadraticCalculator(np.tile([1.0, 2.0, 3.0], len(aniso)))
        tethered.calc = MockCalculator()
        tethered.set_constraint(Hookean(a1=0, a2=(0.0, 0.0, 0.0), k=5.0, rt=0.0))
        for atoms in (aniso, tethered):
            assert HessianOptimizerBase(
                atoms, method="trust-exact", ts_search=True, verbose=0
            )._get_ts_basis().shape == (9, 0)

    def test_rfo_and_trust_exact_respect_fix_atoms_and_soft_harmonic_springs(self) -> None:
        curvatures = np.array([2.0, 2.0, 2.0, -1.5, 2.5, 3.0])
        atoms_ts = Atoms("H2", positions=[[0.4, -0.3, 0.2], [0.25, -0.2, 0.15]])
        atoms_ts.calc = QuadraticCalculator(curvatures)
        atoms_ts.set_constraint(FixAtoms(indices=[0]))
        frozen_pos0 = atoms_ts.positions[0].copy()

        rfo = RFOTransitionState(atoms_ts, hessian_method="direct", verbose=0)
        assert rfo.run(fmax=1e-4, steps=30) is True
        np.testing.assert_allclose(atoms_ts.positions[0], frozen_pos0, atol=1e-12)
        np.testing.assert_allclose(atoms_ts.positions[1], np.zeros(3), atol=1e-4)

        atoms_min = h2_atoms(0.5)
        atoms_min.calc = QuadraticCalculator(k=2.0)
        atoms_min.set_constraint(
            [FixAtoms(indices=[0]), HarmonicBondASEConstraint([0, 1], r0=1.5, k=8.0)]
        )
        opt = TrustExact(atoms_min, hessian_method="direct", verbose=0)
        assert opt.run(fmax=1e-4, steps=40) is True
        assert atoms_min.get_distance(0, 1) == pytest.approx(1.2, abs=1e-4)
        np.testing.assert_allclose(atoms_min.positions[0], np.zeros(3), atol=1e-12)


def test_extract_linear_frozen_dofs_rejects_nonlinear_constraints() -> None:
    atoms = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]])
    for constraint in (FixBondLengths([(0, 1)]), FixInternals(bonds=[[0.96, [0, 1]]])):
        atoms.set_constraint(constraint)
        with pytest.raises(ValueError, match="Nonlinear holonomic constraint"):
            extract_linear_frozen_dofs(atoms)

    atoms.set_constraint(FixAtoms(indices=[-1]))
    frozen_dofs, preserves_tr = extract_linear_frozen_dofs(atoms)
    assert frozen_dofs.tolist() == [6, 7, 8] and preserves_tr is False


def test_hessian_optimizer_base_syncs_raw_hessian_on_scipy_path() -> None:
    h2 = h2_atoms()
    h2.calc = MockCalculator()
    opt = TrustKrylov(h2, logfile=None, verbose=0)
    hess = opt.hessian_func(opt._positions_to_x())
    assert opt._raw_hessian is not None
    np.testing.assert_allclose(opt._raw_hessian, hess, atol=1e-12)


def test_partial_fixatoms_ts_basis_and_constrained_forces() -> None:
    """Project residual rigid rotations on invariant PES, keep lab DOFs on external fields."""
    water_inv_one = water_c2v_atoms()
    water_inv_one.positions[1, 1] += 0.08
    water_inv_one.calc = MockCalculator()
    water_inv_one.set_constraint(
        [FixAtoms(indices=[0]), HarmonicBondASEConstraint(indices=[0, 1], r0=1.5, k=10.0)]
    )
    opt_inv_one = HessianOptimizerBase(
        water_inv_one, method="trust-exact", ts_search=True, verbose=0
    )
    basis_inv_one = opt_inv_one._get_ts_basis()
    assert basis_inv_one.shape == (9, 6)
    np.testing.assert_allclose(basis_inv_one.T @ basis_inv_one, np.eye(6), atol=1e-12)
    rel_to_o = water_inv_one.get_positions() - water_inv_one.positions[0]
    for axis in np.eye(3):
        assert (
            np.linalg.norm(project_gradient(np.cross(axis, rel_to_o).ravel(), basis_inv_one))
            < 1e-12
        )

    cf_one = opt_inv_one._constrained_forces()
    np.testing.assert_allclose(cf_one[0], 0.0, atol=1e-14)
    assert np.linalg.norm(cf_one[1]) > 0.1

    water_inv_two = water_c2v_atoms()
    water_inv_two.positions[2, 2] -= 0.08
    water_inv_two.calc = MockCalculator()
    water_inv_two.set_constraint(FixAtoms(indices=[0, 1]))
    basis_inv_two = HessianOptimizerBase(
        water_inv_two, method="trust-exact", ts_search=True, verbose=0
    )._get_ts_basis()
    assert basis_inv_two.shape == (9, 7)
    np.testing.assert_allclose(basis_inv_two.T @ basis_inv_two, np.eye(7), atol=1e-12)

    water_ext = water_c2v_atoms()
    water_ext.calc = QuadraticCalculator(np.arange(1.0, 10.0, dtype=np.float64))
    water_ext.set_constraint(FixAtoms(indices=[0]))
    assert HessianOptimizerBase(
        water_ext, method="trust-exact", ts_search=True, verbose=0
    )._get_ts_basis().shape == (9, 3)


def test_ts_driver_survives_single_rejection_at_min_trust_radius() -> None:
    """Continue past a single rejected step at min_trust_radius when max rejections is 3."""
    atoms = h2_atoms(0.1)
    atoms.calc = QuadraticCalculator(k=2.0)
    opt = HessianOptimizerBase(atoms, method="trust-exact", ts_search=True, verbose=0)
    opt.fmax = 1e-3

    x0 = atoms.get_positions().ravel().copy()
    init_energy = float(atoms.get_potential_energy())
    calls = 0

    def _compute_step(x: np.ndarray) -> TSStepResult:
        nonlocal calls
        calls += 1
        mode = np.zeros_like(x)
        mode[3] = 1.0
        if calls == 1:
            bad_step = np.zeros_like(x)
            bad_step[3] = 0.5
            return TSStepResult(step=bad_step, predicted_energy_change=-0.1, transition_mode=mode)
        return TSStepResult(step=-x, predicted_energy_change=-init_energy, transition_mode=mode)

    converged, x_final, final_trust, _ = run_ts_optimization_loop(
        opt,
        x0,
        compute_step=_compute_step,
        max_steps=5,
        trust_radius=1e-3,
        min_trust_radius=1e-3,
        max_trust_radius=0.2,
        previous_energy=init_energy,
        max_consecutive_rejections=3,
    )
    assert calls == 2 and converged is True and opt.nsteps == 1 and final_trust >= 1e-3
    np.testing.assert_allclose(x_final, 0.0, atol=1e-12)


def test_scipy_trust_krylov_small_max_trust_radius_and_partial_fd_hessian() -> None:
    """Support max_trust_radius < 1.0 in trust-krylov and partial FD Hessian under FixAtoms."""
    water = water_c2v_atoms()
    water.positions[1, 0] += 0.18
    water.calc = QuadraticCalculator(k=4.0)
    opt = HessianOptimizerBase(
        water, method="trust-krylov", ts_search=False, max_trust_radius=0.5, verbose=0
    )
    opt.fmax = 1e-12
    opt.run(fmax=1e-12, steps=1)
    assert opt.hessian_calls <= 2

    methane = Atoms(
        "CH4",
        positions=[
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ],
    )
    fd_calc = QuadraticCalculator(k=2.0, include_hessian=False)
    methane.calc = fd_calc
    methane.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))

    raw_h = HessianOptimizerBase(
        methane, method="trust-exact", ts_search=False, verbose=0
    )._compute_full_raw_hessian()
    assert raw_h.shape == (15, 15) and fd_calc.call_counts["forces"] == 6
    np.testing.assert_allclose(raw_h[12:, 12:], 2.0 * np.eye(3), atol=1e-5)

    # Matrix-free stationary point under FixAtoms must NOT blindly project residual rotations.
    water_stat = water_c2v_atoms()
    water_stat.calc = QuadraticCalculator(
        np.arange(1.0, 10.0, dtype=np.float64), include_hessian=False
    )
    water_stat.set_constraint(FixAtoms(indices=[0]))
    opt_mf = HessianOptimizerBase(water_stat, method="trust-krylov", ts_search=True, verbose=0)
    assert opt_mf._get_ts_basis(forces_flat=np.zeros(9)).shape == (9, 3)


class TestRFOTransitionState:
    def test_rfo_init_initial_hessian_and_zero_step_handling(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        default_opt = RFOTransitionState(atoms, logfile=None)
        assert (
            default_opt.trust_radius,
            default_opt.max_trust_radius,
            default_opt.hessian_update_freq,
        ) == (0.02, 0.06, 1)

        n = len(atoms) * 3
        initial_hess = np.eye(n)
        initial_hess[0, 0] = -1.0
        opt = RFOTransitionState(
            atoms,
            logfile=None,
            initial_hessian=initial_hess,
            hessian_update_freq=10,
            trust_radius=0.03,
            max_trust_radius=0.09,
        )
        basis = opt._get_ts_basis()
        grad = project_gradient(-opt._constrained_forces().ravel(), basis)
        np.testing.assert_allclose(basis.T @ grad, 0.0, atol=1e-12)
        projected, _ = opt._refresh_projected_hessian_with_basis(
            opt._positions_to_x(), log_reuse=False
        )
        assert opt.hessian_calls == 0
        tx = np.zeros(n)
        tx[0::3] = 1.0
        assert np.linalg.norm(projected @ tx) < 1e-10

        opt_conv = RFOTransitionState(atoms, logfile=None, hessian_update_freq=5)
        orig_conv = opt_conv.converged

        def _raise_conv(forces: np.ndarray | None = None) -> bool:
            if opt_conv.nsteps > 0:
                raise ConvergedError
            return orig_conv(forces)

        opt_conv.converged = _raise_conv  # type: ignore[method-assign]
        assert (
            opt_conv.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS_EXTENDED) is True
            and opt_conv.nsteps > 0
        )

        opt_zero = RFOTransitionState(atoms, logfile=None, hessian_update_freq=5)
        opt_zero.nsteps = 2
        opt_zero._previous_energy = -9999.0
        expected_e = float(atoms.get_potential_energy())
        zero_res = TSStepResult(
            step=np.zeros(n), predicted_energy_change=0.0, transition_mode=np.zeros(n), alpha=1.0
        )
        with patch(
            "famex.optimizers.hessian_optimizer_base.compute_restricted_prfo_step",
            return_value=zero_res,
        ):
            assert opt_zero.run(fmax=1e-12, steps=QUICK_STEPS) is False
        assert opt_zero.nsteps == 2 and opt_zero._previous_energy == pytest.approx(expected_e)

    def test_ts_driver_rejection_sync_and_non_finite_energy(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        opt = RFOTransitionState(
            atoms, logfile=None, trust_radius=0.08, min_trust_radius=0.01, max_trust_radius=0.2
        )
        seen_radii: list[float] = []
        observed: list[int] = []
        opt.attach(lambda: observed.append(opt.nsteps))
        opt._rfo_alpha = 2.0
        x0 = opt._positions_to_x()
        n = len(x0)

        def _step(pos: np.ndarray) -> TSStepResult:
            seen_radii.append(opt.trust_radius)
            opt._refresh_projected_hessian_with_basis(pos, log_reuse=False)
            return TSStepResult(
                step=np.eye(n)[0] * opt.trust_radius,
                predicted_energy_change=-0.01,
                transition_mode=np.eye(n)[0],
                alpha=99.0,
            )

        def _step_res(step: np.ndarray, mode: np.ndarray, de: float = 0.0) -> TSStepResult:
            return TSStepResult(step=step, predicted_energy_change=de, transition_mode=mode)

        with patch.object(atoms, "get_potential_energy", return_value=10.0):
            conv, x_final, final_trust, _ = run_ts_optimization_loop(
                opt,
                x0,
                compute_step=_step,
                max_steps=5,
                previous_energy=0.0,
                update_rfo_alpha=lambda a: setattr(opt, "_rfo_alpha", a),
            )
        assert conv is False and np.allclose(x_final, x0)
        assert len(seen_radii) >= 2 and seen_radii[1] < seen_radii[0]
        assert final_trust == pytest.approx(0.01) and opt._rfo_alpha == pytest.approx(2.0)
        assert observed == [] and opt.hessian_calls == 1

        for bad_e in (float("nan"), float("inf"), float("-inf")):
            opt_bad = RFOTransitionState(
                atoms, logfile=None, trust_radius=0.04, min_trust_radius=0.02
            )
            with patch.object(atoms, "get_potential_energy", return_value=bad_e):
                c_bad, xf_bad, _, _ = run_ts_optimization_loop(
                    opt_bad,
                    x0,
                    compute_step=lambda _x, _o=opt_bad: _step_res(
                        np.eye(n)[0] * _o.trust_radius, np.eye(n)[0], -0.01
                    ),
                    max_steps=3,
                    max_trust_radius=0.1,
                    previous_energy=0.0,
                )
            assert c_bad is False and np.allclose(xf_bad, x0)

    def test_ts_driver_constrained_no_drift_and_logs_euclidean_force(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        atoms.set_constraint(FixAtoms(indices=[0]))
        opt = RFOTransitionState(atoms, logfile=None, trust_radius=0.05)
        x0 = opt._positions_to_x()
        n = len(x0)
        assert np.allclose(
            project_gradient(-opt._constrained_forces().ravel(), opt._get_ts_basis())[:3],
            0.0,
            atol=1e-12,
        )
        proposed = np.zeros(n)
        proposed[0], proposed[3] = 0.05, 0.01
        with patch.object(atoms, "get_potential_energy", return_value=0.0):
            _, x_final, _, _ = run_ts_optimization_loop(
                opt,
                x0,
                compute_step=lambda _x: TSStepResult(
                    step=proposed, predicted_energy_change=0.0, transition_mode=np.eye(n)[3]
                ),
                max_steps=1,
                max_trust_radius=0.1,
                previous_energy=0.0,
            )
        assert np.allclose(x_final[:3], x0[:3]) and x_final[3] == pytest.approx(x0[3] + 0.01)

        opt2 = RFOTransitionState(atoms, logfile=None)
        opt2.fmax = 1e-6
        with (
            patch.object(
                atoms,
                "get_forces",
                return_value=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]),
            ),
            patch("famex.optimizers.hessian_optimizer_base.logger") as mock_logger,
        ):
            run_ts_optimization_loop(
                opt2,
                opt2._positions_to_x(),
                compute_step=lambda _x: TSStepResult(
                    step=np.zeros(n), predicted_energy_change=0.0, transition_mode=np.zeros(n)
                ),
                max_steps=1,
                previous_energy=0.0,
            )
        final_call = mock_logger.warning.call_args_list[-1]
        assert "Final max force" in final_call.args[0]
        assert final_call.args[1] == pytest.approx(np.sqrt(3.0))

    def test_inplace_constraint_mutation_invalidates_frozen_dof_cache(
        self, h2o_molecule_perturbed_with_mock
    ) -> None:
        from ase.constraints import FixCartesian

        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        fc = FixCartesian(0, mask=[True, True, True])
        atoms.set_constraint(fc)
        opt = TrustKrylov(atoms, logfile=None)
        dofs_before, _ = opt._get_frozen_dofs("trust-krylov")
        assert dofs_before.tolist() == [0, 1, 2]

        fc.mask[2] = False
        dofs_after, _ = opt._get_frozen_dofs("trust-krylov")
        assert dofs_after.tolist() == [0, 1]

    def test_run_resets_hessian_state_after_external_atom_movement(
        self, h2o_molecule_perturbed_with_mock
    ) -> None:
        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        opt = TrustKrylov(atoms, logfile=None, hessian_update_freq=None)
        opt.run(fmax=0.05, steps=1)
        assert opt._last_run_x is not None
        opt.hessian = np.eye(len(atoms) * 3) * 42.0
        opt._last_positions = atoms.get_positions().ravel().copy()

        atoms.positions[0, 0] += 0.3
        opt.run(fmax=0.05, steps=0)
        assert opt.hessian is None and opt._last_positions is None

    def test_matrix_free_ts_does_not_cache_projected_hessian_as_raw(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        opt = TrustKrylov(atoms, logfile=None, ts_search=True, hessian_update_freq=5)
        x0 = opt._positions_to_x()
        opt._compute_ts_step(x0)
        assert opt._raw_hessian is None and opt._last_full_hessian_step == -1

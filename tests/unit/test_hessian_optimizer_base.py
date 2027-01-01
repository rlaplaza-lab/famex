"""Parametrized unit tests for HessianOptimizerBase across SciPy and RFO methods."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths, FixInternals

from famex.constraints import HarmonicBondASEConstraint
from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper
from famex.optimizers.constants import max_atomic_force
from famex.optimizers.hessian_optimizer_base import (
    ConvergedError,
    HessianOptimizerBase,
    extract_linear_frozen_dofs,
)
from famex.optimizers.ts_step import TSStepResult
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import project_gradient
from famex.utils.path_security import PathSecurityError
from famex.utils.profiler import PerformanceProfiler
from tests.constants import DEFAULT_FMAX, LOOSE_FMAX, QUICK_STEPS, QUICK_STEPS_EXTENDED
from tests.helpers import QuadraticCalculator, StandardTestAssertions, h2_atoms, water_c2v_atoms

HESSIAN_OPTIMIZER_METHODS = ("trust-krylov", "trust-exact", "rfo")


def _opt(atoms: Atoms, method: str = "trust-krylov", **kw: object) -> HessianOptimizerBase:
    kw.setdefault("logfile", None)
    return HessianOptimizerBase(atoms, method=method, **kw)


def _eval_hessian(opt: HessianOptimizerBase, x: np.ndarray) -> np.ndarray:
    if opt.method == "rfo":
        return opt._prepare_dense_ts_model(x, opt._constrained_forces().ravel(), log_reuse=True)[1]
    return opt.hessian_func(x)


def _run_stub_ts_step(
    atoms: Atoms,
    step: np.ndarray,
    *,
    mode: np.ndarray | None = None,
    de: float = 0.0,
    max_steps: int = 1,
    fmax: float = 1e-12,
    **opt_kw: object,
) -> tuple[HessianOptimizerBase, bool]:
    opt = _opt(atoms, "rfo", **opt_kw)
    opt.fmax, opt.max_steps = fmax, max_steps
    tv_mode = np.zeros_like(step) if mode is None else mode
    opt._compute_ts_step = lambda _x: TSStepResult(  # type: ignore[method-assign]
        step=step, predicted_energy_change=de, transition_mode=tv_mode
    )
    return opt, opt._run_ts_search()


def _run_bad_energy_ts(atoms: Atoms, x0: np.ndarray, bad_e: float) -> bool:
    n = len(x0)
    opt = _opt(atoms, "rfo", trust_radius=0.04, min_trust_radius=0.02, max_trust_radius=0.1)
    opt.fmax, opt.max_steps = 1e-12, 3
    opt._compute_ts_step = lambda _x: TSStepResult(  # type: ignore[method-assign]
        step=np.eye(n)[0] * opt.trust_radius,
        predicted_energy_change=-0.01,
        transition_mode=np.eye(n)[0],
    )
    with patch.object(
        atoms,
        "get_potential_energy",
        side_effect=lambda: 0.0 if np.allclose(atoms.get_positions().ravel(), x0) else bad_e,
    ):
        return opt._run_ts_search()


@pytest.mark.parametrize("method", HESSIAN_OPTIMIZER_METHODS)
class TestHessianOptimizerBaseShared:
    def test_hessian_computation_caching_and_update_frequency(
        self, method, h2o_molecule_perturbed_with_mock
    ) -> None:
        opt = _opt(h2o_molecule_perturbed_with_mock, method, hessian_update_freq=3)
        x = h2o_molecule_perturbed_with_mock.get_positions().ravel()
        StandardTestAssertions.assert_hessian_valid(_eval_hessian(opt, x), expected_shape=(9, 9))
        assert opt.hessian_calls == 1

        for nsteps, expected_calls in ((1, 1), (3, 2)):
            opt.nsteps, opt._last_full_hessian_step = nsteps, 0
            _eval_hessian(opt, x)
            assert opt.hessian_calls == expected_calls

    def test_basic_run_step_counting_and_step_zero_convergence(
        self, method, h2o_molecule_perturbed_with_mock
    ) -> None:
        atoms_run = h2o_molecule_perturbed_with_mock.copy()
        atoms_run.calc = h2o_molecule_perturbed_with_mock.calc
        init_pos = atoms_run.get_positions().copy()

        opt_zero = _opt(h2o_molecule_perturbed_with_mock, method)
        assert opt_zero.run(fmax=1e6, steps=5) is True
        assert opt_zero.nsteps == 0
        assert opt_zero.hessian_calls == 0

        opt = _opt(atoms_run, method, hessian_update_freq=5)
        opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS_EXTENDED)
        assert 0 < opt.nsteps <= QUICK_STEPS_EXTENDED
        assert opt.get_number_of_steps() == opt.nsteps
        assert not np.allclose(atoms_run.get_positions(), init_pos)

    def test_validates_calculator_and_paths_before_creating_files(
        self, method, h2o_molecule, h2o_molecule_with_mock, tmp_path
    ) -> None:
        logfile, traj = tmp_path / "no_calc.log", tmp_path / "no_calc.traj"
        with pytest.raises(ValueError, match="calculator"):
            _opt(h2o_molecule.copy(), method, logfile=str(logfile), trajectory=str(traj))
        assert not logfile.exists()
        assert not traj.exists()

        with pytest.raises(PathSecurityError, match="Unsafe logfile path"):
            _opt(h2o_molecule_with_mock, method, logfile="../bad.log")
        with pytest.raises(PathSecurityError, match="Unsafe trajectory path"):
            _opt(h2o_molecule_with_mock, method, trajectory="../bad.traj")

    def test_wraps_calculator_with_profiler_and_uses_euclidean_fmax(
        self, method, h2o_molecule_perturbed_with_mock
    ) -> None:
        profiler = PerformanceProfiler()
        opt = _opt(h2o_molecule_perturbed_with_mock, method, profiler=profiler)
        assert isinstance(opt.atoms.calc, ProfilerCalculatorWrapper)
        opt.fmax = DEFAULT_FMAX
        assert opt.converged(np.array([0.001, 0.001, 0.001]))
        assert not opt.converged(np.array([0.1, 0.1, 0.1]))

        sample_forces = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        with patch.object(opt.atoms, "get_forces", return_value=sample_forces):
            assert max_atomic_force(opt._constrained_forces()) == pytest.approx(np.sqrt(3.0))
            opt.fmax = 1.5
            assert not opt.converged()
            opt.fmax = 2.0
            assert opt.converged()

        opt.run(fmax=0.5, steps=QUICK_STEPS)
        assert profiler.get_summary()["calculator_calls"]["forces"] >= 1


class TestHessianOptimizerBaseValidationAndConstraints:
    def test_canonicalized_methods_and_rfo_requires_ts_search(self, h2o_molecule_with_mock) -> None:
        assert _opt(h2o_molecule_with_mock, "newton-cg").method == "Newton-CG"
        assert _opt(h2o_molecule_with_mock, "TRUST-KRYLOV").method == "trust-krylov"
        for bad_method in ("invalid-method", "trust_krylov"):
            with pytest.raises(ValueError, match="Invalid method"):
                _opt(h2o_molecule_with_mock, bad_method)
        with pytest.raises(ValueError, match="ts_search=True"):
            _opt(h2o_molecule_with_mock, "rfo", ts_search=False)

    def test_unconstrained_anisotropic_pes_keeps_rotational_dofs_in_ts_basis(self) -> None:
        from ase.constraints import Hookean

        aniso, tethered = water_c2v_atoms(), water_c2v_atoms()
        aniso.calc = QuadraticCalculator(np.tile([1.0, 2.0, 3.0], len(aniso)))
        tethered.calc = MockCalculator()
        tethered.set_constraint(Hookean(a1=0, a2=(0.0, 0.0, 0.0), k=5.0, rt=0.0))
        for atoms in (aniso, tethered):
            assert _opt(atoms, "trust-exact", ts_search=True, verbose=0)._get_ts_basis().shape == (
                9,
                0,
            )

    def test_rfo_and_trust_exact_respect_fix_atoms_and_soft_harmonic_springs(self) -> None:
        curvatures = np.array([2.0, 2.0, 2.0, -1.5, 2.5, 3.0])
        atoms_ts = Atoms("H2", positions=[[0.4, -0.3, 0.2], [0.25, -0.2, 0.15]])
        atoms_ts.calc = QuadraticCalculator(curvatures)
        atoms_ts.set_constraint(FixAtoms(indices=[0]))
        frozen_pos0 = atoms_ts.positions[0].copy()

        assert _opt(atoms_ts, "rfo", hessian_method="direct", verbose=0).run(fmax=1e-4, steps=30)
        np.testing.assert_allclose(atoms_ts.positions[0], frozen_pos0, atol=1e-12)
        np.testing.assert_allclose(atoms_ts.positions[1], np.zeros(3), atol=1e-4)

        atoms_min = h2_atoms(0.5)
        atoms_min.calc = QuadraticCalculator(k=2.0)
        atoms_min.set_constraint(
            [FixAtoms(indices=[0]), HarmonicBondASEConstraint([0, 1], r0=1.5, k=8.0)]
        )
        assert _opt(atoms_min, "trust-exact", hessian_method="direct", verbose=0).run(
            fmax=1e-4, steps=40
        )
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
    assert frozen_dofs.tolist() == [6, 7, 8]
    assert preserves_tr is False


def test_hessian_optimizer_base_syncs_raw_hessian_on_scipy_path() -> None:
    h2 = h2_atoms()
    h2.calc = MockCalculator()
    opt = _opt(h2, verbose=0)
    hess = opt.hessian_func(h2.get_positions().ravel())
    assert opt._raw_hessian is not None
    np.testing.assert_allclose(opt._raw_hessian, hess, atol=1e-12)

    # Regression: run() checks convergence on step 0 even when nsteps > 0 on a restarted optimizer.
    zero_f = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    zero_f.calc = QuadraticCalculator(k=1.0)
    opt_re = _opt(zero_f, "rfo", verbose=0)
    opt_re.nsteps = 3
    assert opt_re.run(fmax=0.05, steps=5) is True
    assert opt_re.nsteps == 3


def test_partial_fixatoms_ts_basis_and_constrained_forces() -> None:
    """Project residual rigid rotations on invariant PES, keep lab DOFs on external fields."""
    water_inv_one = water_c2v_atoms()
    water_inv_one.positions[1, 1] += 0.08
    water_inv_one.calc = MockCalculator()
    water_inv_one.set_constraint(
        [FixAtoms(indices=[0]), HarmonicBondASEConstraint(indices=[0, 1], r0=1.5, k=10.0)]
    )
    opt_inv_one = _opt(water_inv_one, "trust-exact", ts_search=True, verbose=0)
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
    basis_inv_two = _opt(water_inv_two, "trust-exact", ts_search=True, verbose=0)._get_ts_basis()
    assert basis_inv_two.shape == (9, 7)
    np.testing.assert_allclose(basis_inv_two.T @ basis_inv_two, np.eye(7), atol=1e-12)

    water_ext = water_c2v_atoms()
    water_ext.calc = QuadraticCalculator(np.arange(1.0, 10.0, dtype=np.float64))
    water_ext.set_constraint(FixAtoms(indices=[0]))
    assert _opt(water_ext, "trust-exact", ts_search=True, verbose=0)._get_ts_basis().shape == (9, 3)


def test_ts_driver_survives_single_rejection_at_min_trust_radius() -> None:
    """Continue past a single rejected step at min_trust_radius when a new step is proposed."""
    atoms = h2_atoms(0.1)
    atoms.calc = QuadraticCalculator(k=2.0)
    opt = _opt(
        atoms,
        "trust-exact",
        ts_search=True,
        trust_radius=1e-3,
        min_trust_radius=1e-3,
        max_trust_radius=0.2,
        verbose=0,
    )
    init_energy, calls = float(atoms.get_potential_energy()), 0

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

    opt._compute_ts_step = _compute_step  # type: ignore[method-assign]
    assert opt.run(fmax=1e-3, steps=5) is True
    assert calls == 2
    assert opt.nsteps == 1
    assert opt.trust_radius == pytest.approx(1e-3 * np.sqrt(2.0))
    np.testing.assert_allclose(atoms.get_positions().ravel(), 0.0, atol=1e-12)


def test_scipy_trust_krylov_small_max_trust_radius_and_partial_fd_hessian() -> None:
    """Support max_trust_radius < 1.0 in trust-krylov and partial FD Hessian under FixAtoms."""
    water = water_c2v_atoms()
    water.positions[1, 0] += 0.18
    water.calc = QuadraticCalculator(k=4.0)
    opt = _opt(water, "trust-krylov", ts_search=False, max_trust_radius=0.5, verbose=0)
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

    raw_h = _opt(methane, "trust-exact", ts_search=False, verbose=0)._compute_full_raw_hessian()
    assert raw_h.shape == (15, 15)
    assert fd_calc.call_counts["forces"] == 6
    np.testing.assert_allclose(raw_h[12:, 12:], 2.0 * np.eye(3), atol=1e-5)

    # Matrix-free stationary point under FixAtoms must NOT blindly project residual rotations.
    water_stat = water_c2v_atoms()
    water_stat.calc = QuadraticCalculator(
        np.arange(1.0, 10.0, dtype=np.float64), include_hessian=False
    )
    water_stat.set_constraint(FixAtoms(indices=[0]))
    opt_mf = _opt(water_stat, "trust-krylov", ts_search=True, verbose=0)
    assert opt_mf._get_ts_basis(forces_flat=np.zeros(9)).shape == (9, 3)


class TestRFOTransitionState:
    def test_rfo_init_initial_hessian_and_zero_step_handling(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        default_opt = _opt(atoms, "rfo")
        assert (
            default_opt.trust_radius,
            default_opt.max_trust_radius,
            default_opt.hessian_update_freq,
        ) == (0.02, 0.06, 1)

        n = len(atoms) * 3
        initial_hess = np.eye(n)
        initial_hess[0, 0] = -1.0
        opt = _opt(
            atoms,
            "rfo",
            initial_hessian=initial_hess,
            hessian_update_freq=10,
            trust_radius=0.03,
            max_trust_radius=0.09,
        )
        basis = opt._get_ts_basis()
        np.testing.assert_allclose(
            basis.T @ project_gradient(-opt._constrained_forces().ravel(), basis), 0.0, atol=1e-12
        )
        _, projected, _, _ = opt._prepare_dense_ts_model(
            atoms.get_positions().ravel(), opt._constrained_forces().ravel(), log_reuse=False
        )
        tx = np.zeros(n)
        tx[0::3] = 1.0
        assert opt.hessian_calls == 0
        assert np.linalg.norm(projected @ tx) < 1e-10

        opt_conv = _opt(atoms, "rfo", hessian_update_freq=5)
        orig_conv = opt_conv.converged
        opt_conv.converged = lambda f=None: (  # type: ignore[method-assign]
            (_ for _ in ()).throw(ConvergedError) if opt_conv.nsteps > 0 else orig_conv(f)
        )
        assert opt_conv.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS_EXTENDED)
        assert opt_conv.nsteps > 0

        opt_zero = _opt(atoms, "rfo", hessian_update_freq=5)
        opt_zero.nsteps = 2
        zero_res = TSStepResult(np.zeros(n), 0.0, np.zeros(n), 1.0)
        with patch(
            "famex.optimizers.hessian_optimizer_base.compute_restricted_prfo_step",
            return_value=zero_res,
        ):
            assert opt_zero.run(fmax=1e-12, steps=QUICK_STEPS) is False
        assert opt_zero.nsteps == 2
        assert not hasattr(opt_zero, "_previous_energy")

    def test_ts_driver_rejection_sync_and_non_finite_energy(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        opt = _opt(atoms, "rfo", trust_radius=0.08, min_trust_radius=0.01, max_trust_radius=0.2)
        seen_radii: list[float] = []
        observed: list[int] = []
        opt.attach(lambda: observed.append(opt.nsteps))
        opt._rfo_alpha, opt.fmax, opt.max_steps = 2.0, 1e-12, 5
        x0 = atoms.get_positions().ravel()
        n = len(x0)

        def _step(pos: np.ndarray) -> TSStepResult:
            seen_radii.append(opt.trust_radius)
            opt._prepare_dense_ts_model(pos, opt._constrained_forces().ravel(), log_reuse=False)
            return TSStepResult(
                step=np.eye(n)[0] * opt.trust_radius,
                predicted_energy_change=-0.01,
                transition_mode=np.eye(n)[0],
                alpha=99.0,
            )

        opt._compute_ts_step = _step  # type: ignore[method-assign]
        with patch.object(
            atoms,
            "get_potential_energy",
            side_effect=lambda: 0.0 if np.allclose(atoms.get_positions().ravel(), x0) else 10.0,
        ):
            conv = opt._run_ts_search()
        assert conv is False
        assert np.allclose(atoms.get_positions().ravel(), x0)
        assert len(seen_radii) >= 2
        assert seen_radii[1] < seen_radii[0]
        assert opt.trust_radius == pytest.approx(0.01)
        assert opt._rfo_alpha == pytest.approx(2.0)
        assert observed == []
        assert opt.hessian_calls == 1

        for bad_e in (float("nan"), float("inf"), float("-inf")):
            assert _run_bad_energy_ts(atoms, x0, bad_e) is False
            assert np.allclose(atoms.get_positions().ravel(), x0)

    def test_ts_driver_constrained_no_drift_and_logs_euclidean_force(
        self, water_dissociation_ts_with_mock
    ) -> None:
        atoms = water_dissociation_ts_with_mock
        atoms.set_constraint(FixAtoms(indices=[0]))
        x0, n = atoms.get_positions().ravel(), 3 * len(atoms)
        proposed = np.zeros(n)
        proposed[0], proposed[3] = 0.05, 0.01
        with patch.object(atoms, "get_potential_energy", return_value=0.0):
            opt, _ = _run_stub_ts_step(
                atoms, proposed, mode=np.eye(n)[3], trust_radius=0.05, max_trust_radius=0.1
            )
        assert np.allclose(
            project_gradient(-opt._constrained_forces().ravel(), opt._get_ts_basis())[:3],
            0.0,
            atol=1e-12,
        )
        x_final = atoms.get_positions().ravel()
        assert np.allclose(x_final[:3], x0[:3])
        assert x_final[3] == pytest.approx(x0[3] + 0.01)

        with (
            patch.object(
                atoms,
                "get_forces",
                return_value=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]),
            ),
            patch("famex.optimizers.hessian_optimizer_base.logger") as mock_logger,
        ):
            _run_stub_ts_step(atoms, np.zeros(n), fmax=1e-6)
        final_call = mock_logger.warning.call_args_list[-1]
        assert "Final max force" in final_call.args[0]
        assert final_call.args[1] == pytest.approx(np.sqrt(3.0))

    def test_inplace_constraint_mutation_updates_frozen_dofs_and_resets_state(
        self, h2o_molecule_perturbed_with_mock
    ) -> None:
        from ase.constraints import FixCartesian

        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        fc = FixCartesian(0, mask=[True, True, True])
        atoms.set_constraint(fc)
        opt = _opt(atoms)
        assert opt._get_frozen_dofs("trust-krylov")[0].tolist() == [0, 1, 2]
        fc.mask[2] = False
        assert opt._get_frozen_dofs("trust-krylov")[0].tolist() == [0, 1]

        atoms2 = h2o_molecule_perturbed_with_mock.copy()
        atoms2.calc = h2o_molecule_perturbed_with_mock.calc
        opt2 = _opt(atoms2, hessian_update_freq=None)
        opt2.run(fmax=0.05, steps=1)
        assert opt2._last_run_x is not None
        opt2.hessian = np.eye(len(atoms2) * 3) * 42.0
        opt2._last_positions = atoms2.get_positions().ravel().copy()
        atoms2.positions[0, 0] += 0.3
        opt2.run(fmax=0.05, steps=0)
        assert opt2.hessian is None
        assert opt2._last_positions is None

    def test_matrix_free_ts_does_not_cache_projected_hessian_as_raw(
        self, water_dissociation_ts_with_mock
    ) -> None:
        opt = _opt(water_dissociation_ts_with_mock, ts_search=True, hessian_update_freq=5)
        opt._compute_ts_step(water_dissociation_ts_with_mock.get_positions().ravel())
        assert opt._raw_hessian is None
        assert opt._last_full_hessian_step == -1

    def test_reset_geometry_state_restores_initial_trust_radius_and_counters(self) -> None:
        atoms = h2_atoms(0.8)
        atoms.calc = QuadraticCalculator(k=2.0)
        opt = _opt(atoms, "rfo", trust_radius=0.04, min_trust_radius=0.005, max_trust_radius=0.1)
        opt.trust_radius = 0.01
        opt.hessian_calls = 5
        opt.bfgs_updates = 3
        opt.hessian = np.eye(6)
        opt._raw_hessian = np.eye(6)
        opt._last_positions = atoms.get_positions().ravel().copy()
        opt._last_gradient = np.ones(6)

        opt._reset_geometry_state()
        assert opt.trust_radius == pytest.approx(0.04)
        assert opt.hessian_calls == 0
        assert opt.bfgs_updates == 0
        assert opt.hessian is None
        assert opt._raw_hessian is None
        assert opt._last_positions is None
        assert opt._last_gradient is None

    def test_swapping_calc_or_atomic_numbers_invalidates_state_and_refreshes_freq_analysis(
        self,
    ) -> None:
        # Swapping atoms.calc at fixed positions resets cached state and rebuilds freq_analysis.
        atoms_c = h2_atoms(0.8)
        atoms_c.calc = QuadraticCalculator(k=2.0)
        opt_c = _opt(
            atoms_c,
            "trust-exact",
            hessian_update_freq=None,
            trust_radius=0.05,
            max_trust_radius=0.2,
        )
        opt_c.run(fmax=1e-6, steps=1)
        assert opt_c.hessian is not None
        assert opt_c.hessian_calls >= 1
        old_freq_c = opt_c.freq_analysis
        opt_c.trust_radius = 0.01
        opt_c.bfgs_updates = 2

        new_calc = QuadraticCalculator(k=5.0)
        atoms_c.calc = new_calc
        opt_c.run(fmax=1e-6, steps=0)
        assert opt_c.hessian is None
        assert opt_c._raw_hessian is None
        assert opt_c._last_positions is None
        assert opt_c._last_gradient is None
        assert opt_c.hessian_calls == 0
        assert opt_c.bfgs_updates == 0
        assert opt_c.trust_radius == pytest.approx(0.05)
        assert opt_c.freq_analysis is not old_freq_c
        assert opt_c.freq_analysis.calculator is new_calc

        # Mutating atoms.numbers at fixed positions also resets cached state and rebuilds freq_analysis.
        atoms_n = h2_atoms(0.8)
        atoms_n.calc = QuadraticCalculator(k=2.0)
        opt_n = _opt(
            atoms_n,
            "trust-exact",
            hessian_update_freq=None,
            trust_radius=0.05,
            max_trust_radius=0.2,
        )
        opt_n.run(fmax=1e-6, steps=1)
        assert opt_n.hessian is not None
        assert opt_n.hessian_calls >= 1
        old_freq_n = opt_n.freq_analysis
        opt_n.trust_radius = 0.01
        opt_n.bfgs_updates = 2

        atoms_n.numbers = [6, 6]
        opt_n.run(fmax=1e-6, steps=0)
        assert opt_n.hessian is None
        assert opt_n._raw_hessian is None
        assert opt_n._last_positions is None
        assert opt_n._last_gradient is None
        assert opt_n.hessian_calls == 0
        assert opt_n.bfgs_updates == 0
        assert opt_n.trust_radius == pytest.approx(0.05)
        assert opt_n.freq_analysis is not old_freq_n
        np.testing.assert_array_equal(opt_n.freq_analysis.atoms.get_atomic_numbers(), [6, 6])

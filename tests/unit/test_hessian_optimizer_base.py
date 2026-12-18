"""Parametrized unit tests for HessianOptimizerBase across SciPy and RFO subclasses."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from famex.constraints.constraints import HarmonicBondASEConstraint
from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper
from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase
from famex.optimizers.rfo_optimizer import RFOTransitionState
from famex.optimizers.scipy_optimizers import TrustExact, TrustKrylov
from famex.utils.path_security import PathSecurityError
from famex.utils.profiler import PerformanceProfiler
from tests.constants import DEFAULT_FMAX, LOOSE_FMAX, QUICK_STEPS, QUICK_STEPS_EXTENDED
from tests.helpers import QuadraticCalculator, StandardTestAssertions

HESSIAN_OPTIMIZER_CLASSES = (TrustKrylov, TrustExact, RFOTransitionState)


def _eval_hessian(opt: HessianOptimizerBase, x: np.ndarray) -> np.ndarray:
    if isinstance(opt, RFOTransitionState):
        return opt._refresh_projected_hessian(x, log_reuse=True)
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
        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        opt = opt_cls(atoms, logfile=None, hessian_update_freq=3)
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
        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        opt_zero = opt_cls(atoms, logfile=None)
        assert opt_zero.run(fmax=1e6, steps=5) is True
        assert opt_zero.nsteps == 0
        assert opt_zero.hessian_calls == 0

        atoms_run = h2o_molecule_perturbed_with_mock.copy()
        atoms_run.calc = h2o_molecule_perturbed_with_mock.calc
        opt = opt_cls(atoms_run, logfile=None, hessian_update_freq=5)
        opt.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS_EXTENDED)
        assert opt.nsteps > 0
        assert opt.get_number_of_steps() == opt.nsteps

    def test_validates_calculator_and_paths_before_creating_files(
        self, opt_cls, h2o_molecule, h2o_molecule_with_mock, tmp_path
    ) -> None:
        logfile = tmp_path / "no_calc.log"
        traj = tmp_path / "no_calc.traj"
        with pytest.raises(ValueError, match="calculator"):
            opt_cls(h2o_molecule.copy(), logfile=str(logfile), trajectory=str(traj))
        assert not logfile.exists() and not traj.exists()

        with pytest.raises(PathSecurityError):
            opt_cls(h2o_molecule_with_mock, logfile="../bad.log")
        with pytest.raises(PathSecurityError):
            opt_cls(h2o_molecule_with_mock, trajectory="../bad.traj")

    def test_wraps_calculator_with_profiler_and_uses_euclidean_fmax(
        self, opt_cls, h2o_molecule_perturbed_with_mock
    ) -> None:
        atoms = h2o_molecule_perturbed_with_mock.copy()
        atoms.calc = h2o_molecule_perturbed_with_mock.calc
        profiler = PerformanceProfiler()
        opt = opt_cls(atoms, logfile=None, profiler=profiler)
        assert isinstance(opt.atoms.calc, ProfilerCalculatorWrapper)

        sample_forces = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        if hasattr(opt, "_get_current_fmax"):
            with patch.object(opt.atoms, "get_forces", return_value=sample_forces):
                assert opt._get_current_fmax() == pytest.approx(np.sqrt(3.0))
        else:
            opt.fmax = float(np.sqrt(3.0)) + 1e-6
            assert opt.converged(sample_forces)
            opt.fmax = float(np.sqrt(3.0)) - 1e-6
            assert not opt.converged(sample_forces)

        opt.run(fmax=0.5, steps=QUICK_STEPS)
        summary = profiler.get_summary()
        assert summary["calculator_calls"]["forces"] >= 1


class TestHessianOptimizerBaseValidationAndConstraints:
    def test_invalid_base_method_raises(self, h2o_molecule_with_mock) -> None:
        with pytest.raises(ValueError, match="Invalid method"):
            HessianOptimizerBase(h2o_molecule_with_mock, method="invalid-method", logfile=None)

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

        atoms_min = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        atoms_min.calc = QuadraticCalculator(k=2.0)
        atoms_min.set_constraint(
            [
                FixAtoms(indices=[0]),
                HarmonicBondASEConstraint([0, 1], r0=1.5, k=8.0),
            ]
        )
        opt = TrustExact(atoms_min, hessian_method="direct", verbose=0)
        assert opt.run(fmax=1e-4, steps=40) is True
        assert atoms_min.get_distance(0, 1) == pytest.approx(1.2, abs=1e-4)
        np.testing.assert_allclose(atoms_min.positions[0], np.zeros(3), atol=1e-12)

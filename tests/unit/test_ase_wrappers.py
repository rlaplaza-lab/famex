"""Tests for famex.optimizers.ase_wrappers module."""

from __future__ import annotations

import logging
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.optimize import BFGS

from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.analysis.utils import has_calculator_property
from famex.constraints import HarmonicBondASEConstraint
from famex.optimizers.ase_wrappers import (
    LoggingFile,
    ProfilerCalculatorWrapper,
    SymmetryCalculatorWrapper,
    VerboseOptimizerWrapper,
    VerboseSella,
    VerboseSellaAnalytical,
    make_analytical_hessian_function,
    validate_calculator_supports_hessian,
    wrap_calculator_with_profiler,
)
from famex.optimizers.constants import is_sella_analytical_optimizer, is_sella_optimizer
from famex.potentials.mock_potential import MockCalculator
from famex.utils.path_security import PathSecurityError
from famex.utils.profiler import PerformanceProfiler
from tests.constants import LOOSE_FMAX, QUICK_STEPS
from tests.helpers import QuadraticCalculator, water_c2v_atoms


class TestLoggingFile:
    @pytest.mark.parametrize(
        ("text", "enabled", "expected_buf", "expected_calls"),
        [
            ("line1\nline2\nline3", True, "line3", ["line1", "line2"]),
            ("line1\nline2\n", True, "", ["line1", "line2"]),
            ("partial line", True, "partial line", []),
            ("\n\n\n", True, "", []),
            ("line1\nline2\n", False, "", []),
        ],
        ids=["trailing_partial", "complete_lines", "partial_only", "blank_lines", "quiet"],
    )
    def test_write_modes(self, text, enabled, expected_buf, expected_calls):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = enabled
            lf = LoggingFile()
            assert lf.write(text) == len(text)
            assert lf.buffer == expected_buf
            assert [c.args for c in mock_logger.info.call_args_list] == [
                ("%s", line) for line in expected_calls
            ]

    def test_flush_and_dynamic_log_level(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            lf = LoggingFile()
            lf.write("partial")
            lf.flush()
            assert lf.buffer == ""
            mock_logger.info.assert_called_once_with("%s", "partial")

            mock_logger.info.reset_mock()
            lf.write("   \t  ")
            lf.flush()
            lf.write("buffered")
            mock_logger.isEnabledFor.return_value = False
            lf.flush()
            lf.write("hidden\n")
            assert lf.buffer == ""
            mock_logger.info.assert_not_called()

            mock_logger.isEnabledFor.return_value = True
            lf.write("visible\n")
            mock_logger.info.assert_called_once_with("%s", "visible")


class TestProfilerCalculatorWrapper:
    @pytest.mark.parametrize(
        ("properties", "expected_calls"),
        [
            (["energy"], ["energy"]),
            (["forces"], ["forces"]),
            (["hessian"], ["hessian"]),
            (["energy", "forces"], ["energy", "forces"]),
            (None, ["energy"]),
        ],
    )
    def test_calculate_tracks_requested_properties(
        self, mock_backend, water_molecule, properties, expected_calls
    ):
        mock_profiler = MagicMock()
        payload = {"energy": 0.0, "forces": np.zeros((3, 3)), "hessian": np.eye(9)}
        mock_backend.calculate = MagicMock(return_value=payload)
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        result = wrapper.calculate(water_molecule, properties=properties)
        assert [c.args for c in mock_profiler.increment_call.call_args_list] == [
            (p,) for p in expected_calls
        ]
        assert mock_backend.calculate.call_args.args[1] == expected_calls
        assert all(prop in result for prop in expected_calls)

    def test_failed_property_probe_and_allow_calculation_false(self, mock_backend, water_molecule):
        mock_profiler = MagicMock()
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        assert wrapper.get_property("energy", water_molecule, allow_calculation=False) is None
        mock_profiler.increment_call.assert_not_called()

        mock_backend.get_property = MagicMock(
            side_effect=PropertyNotImplementedError("free_energy not supported")
        )
        with pytest.raises(PropertyNotImplementedError):
            wrapper.get_property("free_energy", water_molecule)
        mock_profiler.increment_call.assert_not_called()

    def test_get_hessian_exposed_dynamically_only_when_supported(
        self, mock_backend, h2_equilibrium_molecule
    ):
        mock_profiler = MagicMock()
        no_hess_wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        assert not hasattr(no_hess_wrapper, "get_hessian")
        assert not has_calculator_property(no_hess_wrapper, "hessian")

        hess_wrapper = ProfilerCalculatorWrapper(QuadraticCalculator(), mock_profiler)
        assert hasattr(hess_wrapper, "get_hessian")
        assert has_calculator_property(hess_wrapper, "hessian")
        assert hess_wrapper.get_hessian(h2_equilibrium_molecule).shape == (6, 6)
        mock_profiler.increment_call.assert_called_with("hessian")

    def test_ase_contract_reset_calculation_required_and_sync(self, mock_backend, water_molecule):
        wrapper = ProfilerCalculatorWrapper(mock_backend, MagicMock())
        water_molecule.calc = wrapper

        assert wrapper.calculation_required(water_molecule, ["energy"]) is True
        assert isinstance(wrapper.check_state(water_molecule), list)

        _ = wrapper.get_potential_energy(water_molecule)
        assert "energy" in wrapper.results and wrapper.atoms is not None

        wrapper.reset()
        assert wrapper.results == {} and mock_backend.results == {}


class TestSymmetryCalculatorWrapper:
    def test_allow_calculation_false_and_hessian_projection(self):
        water = water_c2v_atoms()
        sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water])

        class _CountingHessCalc(Calculator):
            implemented_properties = ["energy", "forces", "hessian"]

            def __init__(self) -> None:
                super().__init__()
                self.calls = 0
                self.last_system_changes: list[str] | None = None

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                self.calls += 1
                self.last_system_changes = list(system_changes)
                assert atoms is not None
                asym = np.zeros((len(atoms) * 3, len(atoms) * 3), dtype=float)
                asym[3, 3], asym[6, 6] = 2.0, 4.0
                self.results = {
                    "energy": 0.0,
                    "forces": np.array([[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]]),
                    "hessian": asym,
                }

        calc = _CountingHessCalc()
        wrapper = SymmetryCalculatorWrapper(calc, sym)
        water.calc = wrapper

        assert wrapper.get_property("forces", water, allow_calculation=False) is None
        assert wrapper.get_property("hessian", water, allow_calculation=False) is None
        assert calc.calls == 0

        hessian = wrapper.get_property("hessian", water, allow_calculation=True)
        assert calc.calls == 1 and hessian.shape == (9, 9)
        assert hessian[3, 3] == pytest.approx(hessian[6, 6], abs=1e-8)

        cached_forces = wrapper.get_property("forces", water, allow_calculation=False)
        assert cached_forces is not None
        assert abs(float(cached_forces[1, 0] + cached_forces[2, 0])) < 1e-8
        assert calc.calls == 1

        wrapper.calculate(water, properties=None, system_changes=None)
        assert calc.last_system_changes
        assert isinstance(wrapper.check_state(water), list)
        wrapper.reset()
        assert wrapper.results == {} and calc.results == {}

    def test_init_no_atoms_safe_and_no_double_or_stale_projection(self):
        water = water_c2v_atoms()
        sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water])
        assert sym.should_project

        force_proj_calls = 0
        hess_proj_calls = 0
        orig_project_forces, orig_project_hessian = sym.project_forces, sym.project_hessian

        def _spy_forces(atoms, forces):
            nonlocal force_proj_calls
            force_proj_calls += 1
            return orig_project_forces(atoms, forces)

        def _spy_hessian(atoms, hessian):
            nonlocal hess_proj_calls
            hess_proj_calls += 1
            return orig_project_hessian(atoms, hessian)

        sym.project_forces = _spy_forces  # type: ignore[method-assign]
        sym.project_hessian = _spy_hessian  # type: ignore[method-assign]

        class _PrepopulatedCalc(Calculator):
            implemented_properties = ["energy", "forces", "hessian"]

            def __init__(self) -> None:
                super().__init__()
                self.atoms = None
                self.results = {"energy": -1.0, "forces": np.zeros((3, 3)), "hessian": np.eye(9)}

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                self.results = {
                    "energy": -1.0,
                    "forces": np.array([[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]]),
                    "hessian": np.eye(9),
                }

            def get_hessian(self, atoms=None):
                self.calculate(atoms, ["hessian"], all_changes)
                return self.results["hessian"]

        wrapper = SymmetryCalculatorWrapper(_PrepopulatedCalc(), sym)
        assert (force_proj_calls, hess_proj_calls) == (0, 0)
        _ = wrapper.get_potential_energy(water)
        assert (force_proj_calls, hess_proj_calls) == (0, 0)
        _ = wrapper.get_forces(water)
        assert (force_proj_calls, hess_proj_calls) == (1, 0)
        _ = wrapper.get_hessian(water)
        assert (force_proj_calls, hess_proj_calls) == (1, 1)


class TestVerboseOptimizerWrapper:
    @pytest.mark.parametrize(
        ("logfile_mode", "expect_logging_file"),
        [(None, False), ("-", True), ("file", False)],
        ids=["none", "dash", "path"],
    )
    def test_init_logfile_modes(
        self, water_molecule, mock_backend, tmp_path, logfile_mode, expect_logging_file
    ):
        water_molecule.calc = mock_backend
        logfile = str(tmp_path / "test.log") if logfile_mode == "file" else logfile_mode
        wrapper = VerboseOptimizerWrapper(water_molecule, BFGS, logfile=logfile, verbose=1)
        assert wrapper.verbose == 1
        assert (wrapper._logging_file is not None) is expect_logging_file
        assert wrapper.converged(gradient=np.zeros(9)) is True
        assert wrapper.converged(forces=np.zeros(9)) is True
        if logfile_mode == "file":
            wrapper.run(fmax=0.5, steps=1)
            assert (tmp_path / "test.log").exists()

    def test_init_with_verbose_0_and_none_calc(self, water_molecule, mock_backend):
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0)
        assert wrapper.verbose == 0
        assert wrapper._logging_file is None
        raw_log = wrapper.wrapped_optimizer.logfile
        assert getattr(raw_log, "_logfile", raw_log) is None

        water_molecule.calc = None
        w_no_calc = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=1)
        assert w_no_calc.atoms.calc is None

    def test_verbose_2_logs_debug_messages(self, water_molecule, mock_backend):
        water_molecule.calc = mock_backend
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.getEffectiveLevel = MagicMock(return_value=logging.DEBUG)
            wrapper = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=2)
            assert any("Initialized" in str(c.args[0]) for c in mock_logger.debug.call_args_list)
            mock_logger.debug.reset_mock()
            wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            debug_msgs = [str(c.args[0]) for c in mock_logger.debug.call_args_list]
            assert any("Starting" in msg for msg in debug_msgs)
            assert any("Convergence criterion" in msg for msg in debug_msgs)

    def test_run_non_converged_logs_euclidean_max_force(self, water_molecule, mock_backend):
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=1)
        wrapper.wrapped_optimizer.run = MagicMock(return_value=False)
        wrapper.wrapped_optimizer.get_number_of_steps = MagicMock(return_value=5)
        wrapper.atoms.get_forces = MagicMock(
            return_value=np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        )

        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            final_call = mock_logger.warning.call_args_list[-1]
            assert "Final max force" in final_call.args[0]
            assert final_call.args[1] == pytest.approx(np.sqrt(3.0))

    def test_forwards_context_manager_attach_close_and_dynamic_properties(
        self, water_molecule, mock_backend
    ):
        water_molecule.calc = mock_backend
        observed: list[int] = []

        with VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0) as wrapper:
            wrapper.attach(lambda: observed.append(wrapper.nsteps))
            assert wrapper.nsteps == 0
            wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            assert wrapper.nsteps == wrapper.wrapped_optimizer.nsteps > 0
            assert wrapper.fmax == pytest.approx(LOOSE_FMAX)
            assert wrapper.max_steps == wrapper.wrapped_optimizer.max_steps
            assert len(observed) >= 1

    def test_profiler_not_double_wrapped(self, water_molecule, mock_backend):
        water_molecule.calc = mock_backend
        profiler = PerformanceProfiler()
        w1 = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0, profiler=profiler)
        w2 = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0, profiler=profiler)
        assert isinstance(w2.atoms.calc, ProfilerCalculatorWrapper)
        assert not isinstance(w2.atoms.calc.calculator, ProfilerCalculatorWrapper)
        assert w1.atoms.calc is w2.atoms.calc

    @pytest.mark.parametrize("bad_path", ["../escape.log", "$HOME/escape.log", "~/escape.log"])
    def test_rejects_unsafe_logfile_and_trajectory_paths(
        self, water_molecule, mock_backend, bad_path
    ):
        water_molecule.calc = mock_backend
        with pytest.raises(PathSecurityError):
            VerboseOptimizerWrapper(water_molecule, BFGS, logfile=bad_path, verbose=1)
        with pytest.raises(PathSecurityError):
            VerboseOptimizerWrapper(water_molecule, BFGS, trajectory=bad_path, verbose=0)


class TestSellaAnalytical:
    def test_sella_optimizer_predicates(self):
        assert is_sella_optimizer("sella")
        assert is_sella_optimizer("sella-analytical")
        assert is_sella_optimizer("sella_analytical")
        assert not is_sella_optimizer("rfo")
        assert is_sella_analytical_optimizer("sella-analytical")
        assert is_sella_analytical_optimizer("sella_analytical")
        assert not is_sella_analytical_optimizer("sella")

    def test_make_analytical_hessian_function_and_4d_coercion(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator()
        hessian_fn = make_analytical_hessian_function()
        np.testing.assert_allclose(hessian_fn(atoms), np.eye(6), atol=1e-12)

        calc = MagicMock()
        calc.implemented_properties = ["hessian"]
        calc.get_property.return_value = np.eye(6).reshape(2, 3, 2, 3)
        atoms.calc = calc
        hess4d = hessian_fn(atoms)
        assert hess4d.shape == (6, 6) and np.allclose(hess4d, np.eye(6))

    def test_validate_calculator_supports_hessian_errors(self, mock_backend):
        with pytest.raises(ValueError, match="Attach a calculator"):
            validate_calculator_supports_hessian(None)
        with pytest.raises(ValueError, match="does not provide an analytical Hessian"):
            validate_calculator_supports_hessian(mock_backend)

    def test_verbose_sella_analytical_sets_hessian_function(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator()
        optimizer = VerboseSellaAnalytical(atoms, verbose=0)
        hessian_fn = optimizer.wrapped_optimizer.pes.hessian_function
        assert callable(hessian_fn)
        np.testing.assert_allclose(hessian_fn(atoms), np.eye(6))


def test_verbose_sella_path_security_error_not_masked() -> None:
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2.calc = MockCalculator()
    fake_sella_mod = types.ModuleType("sella")
    fake_sella_mod.Sella = MagicMock()  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"sella": fake_sella_mod}), pytest.raises(PathSecurityError):
        VerboseSella(h2, logfile="../escape.log")


def test_sella_analytical_hessian_includes_soft_constraints_and_profiler_replaces_nested() -> None:
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2.calc = QuadraticCalculator(k=2.0)
    hess_fn = make_analytical_hessian_function()

    h_bare = hess_fn(h2).copy()
    h2.set_constraint(HarmonicBondASEConstraint(indices=[0, 1], r0=0.74, k=9.5))
    h_with_restraint = hess_fn(h2)
    np.testing.assert_allclose(h_with_restraint, h_with_restraint.T, atol=1e-14)
    assert h_with_restraint[0, 0] - h_bare[0, 0] == pytest.approx(9.5, rel=1e-6)
    assert h_with_restraint[0, 3] - h_bare[0, 3] == pytest.approx(-9.5, rel=1e-6)

    calc = MockCalculator()
    prof1, prof2 = MagicMock(), MagicMock()
    h2_wrap = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    sym_off = MolecularSymmetry(MolecularSymmetryPolicy(enabled=False), atoms_list=[h2_wrap])
    h2_wrap.calc = SymmetryCalculatorWrapper(ProfilerCalculatorWrapper(calc, prof1), sym_off)
    wrap_calculator_with_profiler(h2_wrap, prof2)
    assert isinstance(h2_wrap.calc, SymmetryCalculatorWrapper)
    assert isinstance(h2_wrap.calc.calculator, ProfilerCalculatorWrapper)
    assert h2_wrap.calc.calculator.profiler is prof2 and h2_wrap.calc.calculator.calculator is calc

    # Regression: SymmetryCalculatorWrapper invalidates projected forces when charge changes at fixed geometry.
    class _ChargeScaledCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def check_state(self, atoms, tol=1e-15):
            changes = super().check_state(atoms, tol=tol)
            if self.atoms is None or self.atoms.info.get("charge") != atoms.info.get("charge"):
                changes.append("info")
            return changes

        def calculate(
            self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
        ):
            super().calculate(atoms, list(properties), system_changes)
            scale = 10.0 if int(self.atoms.info.get("charge", 0)) else 1.0
            self.results = {
                "energy": -scale,
                "forces": np.array([[0.0, 0.0, scale], [0.0, 0.0, scale], [0.0, 0.0, scale]]),
            }

    from tests.helpers import water_c2v_atoms

    w = water_c2v_atoms()
    sym_on = MolecularSymmetry(MolecularSymmetryPolicy(enabled=True), atoms_list=[w])
    w.calc = SymmetryCalculatorWrapper(_ChargeScaledCalc(), sym_on)
    w.info["charge"] = 0
    f0 = w.get_forces()
    assert f0[0, 2] == pytest.approx(1.0)
    w.info["charge"] = 1
    assert w.get_potential_energy() == pytest.approx(-10.0)
    f1 = w.get_forces()
    assert f1[0, 2] == pytest.approx(10.0)

    # Regression: symmetric images sharing (base_calc, sym) still enable BatchBandEvaluator.
    from famex.strategies.helpers import BatchBandEvaluator
    from tests.helpers import CountingBatchCalculator

    batch_base = CountingBatchCalculator()
    imgs = [w.copy(), w.copy()]
    for img in imgs:
        img.calc = SymmetryCalculatorWrapper(batch_base, sym_on)
    prof_batch = PerformanceProfiler()
    ev = BatchBandEvaluator.for_images(imgs, profiler=prof_batch)
    assert ev.supports_batch is True
    energies, forces = ev.evaluate(imgs)
    assert len(energies) == 2 and len(forces) == 2 and batch_base.batch_calls == 1
    calls = prof_batch.get_summary()["calculator_calls"]
    assert calls["energy"] == 2 and calls["forces"] == 2

"""Tests for famex.optimizers.ase_wrappers module."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest
from ase.optimize import BFGS

from famex.optimizers.ase_wrappers import (
    LoggingFile,
    ProfilerCalculatorWrapper,
    SymmetryCalculatorWrapper,
    VerboseOptimizerWrapper,
    VerboseSellaAnalytical,
)
from famex.optimizers.sella_utils import (
    is_sella_analytical_optimizer,
    is_sella_optimizer,
    make_analytical_hessian_function,
    validate_calculator_supports_hessian,
)
from famex.utils.path_security import PathSecurityError
from tests.test_constants import LOOSE_FMAX, QUICK_STEPS
from tests.test_utils import HarmonicCalculator


class TestLoggingFile:
    """Test LoggingFile class."""

    def test_write_with_newlines(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            logging_file = LoggingFile()
            result = logging_file.write("line1\nline2\nline3")
            assert result == len("line1\nline2\nline3")
            assert logging_file.buffer == "line3"
            mock_logger.info.assert_any_call("%s", "line1")
            mock_logger.info.assert_any_call("%s", "line2")

    def test_write_multiple_lines(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            logging_file = LoggingFile()
            logging_file.write("line1\nline2\n")
            assert logging_file.buffer == ""
            assert mock_logger.info.call_count == 2

    def test_write_partial_line(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            logging_file = LoggingFile()
            logging_file.write("partial line")
            assert logging_file.buffer == "partial line"
            mock_logger.info.assert_not_called()

    def test_write_empty_lines(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            logging_file = LoggingFile()
            logging_file.write("\n\n\n")
            assert logging_file.buffer == ""
            mock_logger.info.assert_not_called()

    def test_flush(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            logging_file = LoggingFile()
            logging_file.write("partial")
            logging_file.flush()
            assert logging_file.buffer == ""
            mock_logger.info.assert_called_once_with("%s", "partial")

    def test_flush_clears_whitespace_and_quiet_buffer(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            logging_file = LoggingFile()
            logging_file.write("   \t  ")
            logging_file.flush()
            assert logging_file.buffer == ""
            mock_logger.info.assert_not_called()

            logging_file.write("buffered")
            mock_logger.isEnabledFor.return_value = False
            logging_file.flush()
            assert logging_file.buffer == ""
            mock_logger.info.assert_not_called()

    def test_write_suppressed_when_quiet(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = False
            logging_file = LoggingFile()
            logging_file.write("line1\nline2\n")
            assert logging_file.buffer == ""
            mock_logger.info.assert_not_called()

    def test_dynamic_log_level_change(self):
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = False
            logging_file = LoggingFile()
            logging_file.write("hidden\n")
            mock_logger.info.assert_not_called()

            mock_logger.isEnabledFor.return_value = True
            logging_file.write("visible\n")
            mock_logger.info.assert_called_once_with("%s", "visible")


class TestProfilerCalculatorWrapper:
    """Test ProfilerCalculatorWrapper class."""

    def test_calculate_with_energy(self, mock_backend, water_molecule):
        """Test calculate() method with energy property (lines 131-147)."""
        mock_profiler = MagicMock()
        # Ensure mock_backend has calculate method
        mock_backend.calculate = MagicMock(return_value={"energy": 0.0})
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        result = wrapper.calculate(water_molecule, properties=["energy"])
        assert "energy" in result
        # Profiler should track energy call
        mock_profiler.increment_call.assert_any_call("energy")

    def test_calculate_with_forces(self, mock_backend, water_molecule):
        """Test calculate() method with forces property."""
        mock_profiler = MagicMock()
        mock_backend.calculate = MagicMock(
            return_value={"forces": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]}
        )
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        result = wrapper.calculate(water_molecule, properties=["forces"])
        assert "forces" in result
        # Profiler should track forces call
        mock_profiler.increment_call.assert_any_call("forces")

    def test_calculate_with_hessian(self, mock_backend, water_molecule):
        """Test calculate() method with hessian property."""
        import numpy as np

        mock_profiler = MagicMock()
        mock_backend.calculate = MagicMock(return_value={"hessian": np.eye(9)})
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        result = wrapper.calculate(water_molecule, properties=["hessian"])
        assert "hessian" in result
        # Profiler should track hessian call
        mock_profiler.increment_call.assert_any_call("hessian")

    def test_calculate_with_multiple_properties(self, mock_backend, water_molecule):
        """Test calculate() method with multiple properties."""
        import numpy as np

        mock_profiler = MagicMock()
        mock_backend.calculate = MagicMock(return_value={"energy": 0.0, "forces": np.zeros((3, 3))})
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        result = wrapper.calculate(water_molecule, properties=["energy", "forces"])
        assert "energy" in result
        assert "forces" in result
        # Profiler should track both calls
        mock_profiler.increment_call.assert_any_call("energy")
        mock_profiler.increment_call.assert_any_call("forces")

    def test_calculate_with_none_properties(self, mock_backend, water_molecule):
        """Test calculate() method with None properties (defaults to energy)."""
        mock_profiler = MagicMock()
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        wrapper.calculate(water_molecule, properties=None)
        # Should default to energy
        mock_profiler.increment_call.assert_called_with("energy")

    def test_get_hessian_exposed_dynamically_only_when_supported(
        self, mock_backend, h2_equilibrium_molecule
    ):
        from famex.analysis.utils import has_calculator_property

        mock_profiler = MagicMock()
        no_hess_wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        assert not hasattr(no_hess_wrapper, "get_hessian")
        assert not has_calculator_property(no_hess_wrapper, "hessian")

        hess_calc = HarmonicCalculator()
        hess_wrapper = ProfilerCalculatorWrapper(hess_calc, mock_profiler)
        assert hasattr(hess_wrapper, "get_hessian")
        assert has_calculator_property(hess_wrapper, "hessian")
        hessian = hess_wrapper.get_hessian(h2_equilibrium_molecule)
        assert hessian.shape == (6, 6)
        mock_profiler.increment_call.assert_called_with("hessian")

    def test_get_property_allow_calculation_false_skips_calc_and_profiler(
        self, mock_backend, water_molecule
    ):
        mock_profiler = MagicMock()
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        assert wrapper.get_property("energy", water_molecule, allow_calculation=False) is None
        mock_profiler.increment_call.assert_not_called()

    def test_ase_contract_reset_calculation_required_and_sync(self, mock_backend, water_molecule):
        mock_profiler = MagicMock()
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        assert wrapper.calculation_required(water_molecule, ["energy"]) is True
        changes = wrapper.check_state(water_molecule)
        assert isinstance(changes, list)

        _ = wrapper.get_potential_energy(water_molecule)
        assert "energy" in wrapper.results
        assert wrapper.atoms is not None

        wrapper.reset()
        assert wrapper.results == {}
        assert mock_backend.results == {}


class TestSymmetryCalculatorWrapper:
    """Test ASE contract for SymmetryCalculatorWrapper."""

    def test_allow_calculation_false_does_not_trigger_calculation(self):
        import numpy as np
        from ase import Atoms
        from ase.calculators.calculator import Calculator, all_changes

        from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy

        water = Atoms(
            "OHH",
            positions=[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        )
        sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water])

        class CountingHessCalc(Calculator):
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
                n = len(atoms) * 3
                asym = np.zeros((n, n), dtype=float)
                asym[3, 3] = 2.0
                asym[6, 6] = 4.0
                self.results = {
                    "energy": 0.0,
                    "forces": np.array([[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]]),
                    "hessian": asym,
                }

        calc = CountingHessCalc()
        wrapper = SymmetryCalculatorWrapper(calc, sym)
        water.calc = wrapper

        assert wrapper.get_property("forces", water, allow_calculation=False) is None
        assert wrapper.get_property("hessian", water, allow_calculation=False) is None
        assert calc.calls == 0

        # Project hessian returned via get_property("hessian") even without get_hessian() method
        hessian = wrapper.get_property("hessian", water, allow_calculation=True)
        assert calc.calls == 1
        assert hessian.shape == (9, 9)
        assert hessian[3, 3] == pytest.approx(hessian[6, 6], abs=1e-8)

        # Cached read with allow_calculation=False returns projected value without recomputing
        cached_forces = wrapper.get_property("forces", water, allow_calculation=False)
        assert cached_forces is not None
        assert abs(float(cached_forces[1, 0] + cached_forces[2, 0])) < 1e-8
        assert calc.calls == 1

        # Default properties/system_changes and reset/check_state
        wrapper.calculate(water, properties=None, system_changes=None)
        assert calc.last_system_changes is not None
        assert len(calc.last_system_changes) > 0
        assert isinstance(wrapper.check_state(water), list)
        wrapper.reset()
        assert wrapper.results == {}
        assert calc.results == {}

    def test_init_no_atoms_safe_and_no_double_or_stale_projection(self):
        import numpy as np
        from ase import Atoms
        from ase.calculators.calculator import Calculator, all_changes

        from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy

        water = Atoms(
            "OHH",
            positions=[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        )
        sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water])
        assert sym.should_project

        force_proj_calls = 0
        hess_proj_calls = 0
        orig_project_forces = sym.project_forces
        orig_project_hessian = sym.project_hessian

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
                self.results = {
                    "energy": -1.0,
                    "forces": np.zeros((3, 3)),
                    "hessian": np.eye(9),
                }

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

        calc = _PrepopulatedCalc()
        # Wrapping a calculator with cached results and atoms=None must not crash or project.
        wrapper = SymmetryCalculatorWrapper(calc, sym)
        assert force_proj_calls == 0
        assert hess_proj_calls == 0

        # Energy call must not project stale forces or hessian.
        _ = wrapper.get_potential_energy(water)
        assert force_proj_calls == 0
        assert hess_proj_calls == 0

        # Force call projects forces exactly once and does not project stale hessian.
        _ = wrapper.get_forces(water)
        assert force_proj_calls == 1
        assert hess_proj_calls == 0

        # Hessian call projects hessian exactly once and does not project forces.
        _ = wrapper.get_hessian(water)
        assert force_proj_calls == 1
        assert hess_proj_calls == 1


class TestVerboseOptimizerWrapper:
    """Test VerboseOptimizerWrapper class."""

    def test_init_with_logfile_none(self, water_molecule, mock_backend):
        """Test initialization with logfile=None (lines 261-275)."""
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            logfile=None,
            verbose=1,
        )
        assert wrapper.verbose == 1
        assert wrapper._logging_file is not None

    def test_init_with_logfile_dash(self, water_molecule, mock_backend):
        """Test initialization with logfile='-'."""
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            logfile="-",
            verbose=1,
        )
        assert wrapper.verbose == 1
        assert wrapper._logging_file is not None

    def test_init_with_logfile_path(self, water_molecule, mock_backend, tmp_path):
        """Test initialization with logfile as file path."""
        logfile_path = tmp_path / "test.log"
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            logfile=str(logfile_path),
            verbose=1,
        )
        assert wrapper.verbose == 1

    def test_init_with_verbose_0(self, water_molecule, mock_backend):
        """Test initialization with verbose=0 (quiet mode)."""
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            verbose=0,
        )
        assert wrapper.verbose == 0
        # logfile should be None in quiet mode, or /dev/null, or a Log object
        # Different ASE versions handle logfile=None differently:
        # - Some versions set logfile=None or create TextIOWrapper pointing to /dev/null
        # - Some versions (e.g., Python 3.10) create a Log object without a .name attribute
        logfile = wrapper.wrapped_optimizer.logfile
        assert (
            logfile is None
            or (hasattr(logfile, "name") and logfile.name == "/dev/null")
            or (
                hasattr(logfile, "__class__")
                and logfile.__class__.__module__ == "ase.optimize.optimize"
                and logfile.__class__.__name__ == "Log"
            )
        )  # Accept ASE Log objects created in some versions

    def test_init_atoms_calc_none_but_hasattr(self, water_molecule):
        """Test initialization when atoms.calc is None but hasattr returns True (lines 299-305)."""
        # Create atoms object where hasattr(atoms, "calc") is True but atoms.calc is None
        water_molecule.calc = None
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            verbose=1,
        )
        # Should handle gracefully without error
        assert wrapper.verbose == 1

    def test_init_with_profiler(self, water_molecule, mock_backend):
        """Test initialization with profiler."""
        from famex.utils.profiler import PerformanceProfiler

        water_molecule.calc = mock_backend
        profiler = PerformanceProfiler()
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            verbose=1,
            profiler=profiler,
        )
        # Calculator should be wrapped with ProfilerCalculatorWrapper
        assert isinstance(wrapper.atoms.calc, ProfilerCalculatorWrapper)

    def test_init_with_verbose_2(self, water_molecule, mock_backend):
        """Test initialization logs detail at DEBUG (verbosity >= 2)."""
        water_molecule.calc = mock_backend
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            mock_logger.debug = MagicMock()
            mock_logger.getEffectiveLevel = MagicMock(return_value=logging.DEBUG)
            VerboseOptimizerWrapper(
                water_molecule,
                BFGS,
                verbose=2,
            )
            assert mock_logger.debug.called

    def test_run_with_verbose_2(self, water_molecule, mock_backend):
        """Test run() logs start details at DEBUG."""
        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            verbose=2,
        )
        with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
            wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            mock_logger.debug.assert_called()

    def test_run_non_converged_logs_euclidean_max_force(self, water_molecule, mock_backend):
        """Non-converged run warns with Euclidean per-atom max force norm."""
        import numpy as np

        water_molecule.calc = mock_backend
        wrapper = VerboseOptimizerWrapper(
            water_molecule,
            BFGS,
            verbose=1,
        )
        wrapper.wrapped_optimizer.run = MagicMock(return_value=False)
        wrapper.wrapped_optimizer.get_number_of_steps = MagicMock(return_value=5)
        wrapper.atoms.get_forces = MagicMock(
            return_value=np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        )

        with (
            patch("famex.optimizers.ase_wrappers.logger") as mock_logger,
            patch("famex.optimizers.ase_wrappers.log_final_max_force") as mock_fmax_log,
        ):
            wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            mock_logger.warning.assert_called()
            mock_fmax_log.assert_called_once()
            assert mock_fmax_log.call_args.args[0] == pytest.approx(np.sqrt(3.0))

    def test_forwards_context_manager_attach_close_and_dynamic_properties(
        self, water_molecule, mock_backend
    ):
        water_molecule.calc = mock_backend
        observed: list[int] = []

        with VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0) as wrapper:
            wrapper.attach(lambda: observed.append(wrapper.nsteps))
            assert wrapper.nsteps == 0
            wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            assert wrapper.nsteps == wrapper.wrapped_optimizer.nsteps
            assert wrapper.nsteps > 0
            assert wrapper.fmax == pytest.approx(LOOSE_FMAX)
            assert wrapper.max_steps == wrapper.wrapped_optimizer.max_steps
            assert len(observed) >= 1

    def test_profiler_not_double_wrapped(self, water_molecule, mock_backend):
        from famex.utils.profiler import PerformanceProfiler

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
    """Tests for analytical-Hessian Sella integration."""

    def test_is_sella_optimizer_names(self):
        assert is_sella_optimizer("sella")
        assert is_sella_optimizer("sella-analytical")
        assert is_sella_optimizer("sella_analytical")
        assert not is_sella_optimizer("rfo")

    def test_is_sella_analytical_optimizer_names(self):
        assert is_sella_analytical_optimizer("sella-analytical")
        assert is_sella_analytical_optimizer("sella_analytical")
        assert not is_sella_analytical_optimizer("sella")

    def test_make_analytical_hessian_function(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        hessian_fn = make_analytical_hessian_function()
        hessian = hessian_fn(atoms)
        assert hessian.shape == (6, 6)

    def test_make_analytical_hessian_function_coerces_4d_hessian(self, h2_equilibrium_molecule):
        import numpy as np

        atoms = h2_equilibrium_molecule.copy()
        calc = MagicMock()
        calc.implemented_properties = ["hessian"]
        calc.get_property.return_value = np.eye(6).reshape(2, 3, 2, 3)
        atoms.calc = calc

        hessian_fn = make_analytical_hessian_function()
        hessian = hessian_fn(atoms)
        assert hessian.shape == (6, 6)
        assert np.allclose(hessian, np.eye(6))

    def test_validate_calculator_supports_hessian_missing(self):
        with pytest.raises(ValueError, match="Attach a calculator"):
            validate_calculator_supports_hessian(None)

    def test_validate_calculator_supports_hessian_unsupported(self, mock_backend):
        with pytest.raises(ValueError, match="does not provide an analytical Hessian"):
            validate_calculator_supports_hessian(mock_backend)

    def test_verbose_sella_analytical_sets_hessian_function(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        optimizer = VerboseSellaAnalytical(atoms, verbose=0)
        assert optimizer.wrapped_optimizer.pes.hessian_function is not None

"""Tests for famex.optimizers.ase_wrappers module."""

from __future__ import annotations

import io
import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.constraints import Hookean
from ase.optimize import BFGS

from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.analysis.utils import has_calculator_property
from famex.constraints import HarmonicBondASEConstraint
from famex.optimizers.ase_wrappers import (
    LoggingFile,
    ProfilerCalculatorWrapper,
    SymmetryCalculatorWrapper,
    VerboseOptimizerWrapper,
    create_ase_optimizer,
    make_analytical_hessian_function,
    profiler_from_calculator,
    unwrap_profiler_calculator,
    validate_calculator_supports_hessian,
    wrap_calculator_with_profiler,
)
from famex.optimizers.constants import (
    is_sella_analytical_optimizer,
    is_sella_optimizer,
    validate_optimizer_path,
)
from famex.potentials.mock_potential import MockCalculator
from famex.utils.path_security import PathSecurityError
from famex.utils.profiler import PerformanceProfiler
from tests.constants import LOOSE_FMAX, QUICK_STEPS
from tests.helpers import (
    CountingBatchCalculator,
    QuadraticCalculator,
    h2_atoms,
    water_c2v_atoms,
)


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
            (["free_energy"], ["energy"]),
            (None, ["energy"]),
        ],
    )
    def test_calculate_tracks_requested_properties(
        self, mock_backend, water_molecule, properties, expected_calls
    ):
        mock_profiler = MagicMock()
        payload = {
            "energy": 0.0,
            "free_energy": -1.5,
            "forces": np.zeros((3, 3)),
            "hessian": np.eye(9),
        }
        mock_backend.calculate = MagicMock(return_value=payload)
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        result = wrapper.calculate(water_molecule, properties=properties)
        assert [c.args for c in mock_profiler.increment_call.call_args_list] == [
            (p, 1) for p in expected_calls
        ]
        assert mock_backend.calculate.call_args.args[1] == (properties or ["energy"])
        assert all(prop in result for prop in (properties or ["energy"]))
        if properties == ["free_energy"]:
            mock_backend.get_property = MagicMock(return_value=-1.5)
            mock_backend.get_potential_energy = MagicMock(return_value=-1.5)
            wrapper.get_property("free_energy", water_molecule)
            wrapper.get_potential_energy(water_molecule, force_consistent=True)
            assert [c.args for c in mock_profiler.increment_call.call_args_list[1:]] == [
                ("energy",),
                ("energy",),
            ]

    def test_failed_property_probe_and_allow_calculation_false(self, mock_backend, water_molecule):
        mock_profiler = MagicMock()
        wrapper = ProfilerCalculatorWrapper(mock_backend, mock_profiler)
        water_molecule.calc = wrapper

        assert wrapper.get_property("energy", water_molecule, allow_calculation=False) is None
        mock_profiler.increment_call.assert_not_called()

        mock_backend.get_property = MagicMock(
            side_effect=PropertyNotImplementedError("free_energy not supported")
        )
        with pytest.raises(PropertyNotImplementedError, match="free_energy not supported"):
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
        assert "energy" in wrapper.results
        assert wrapper.atoms is not None

        wrapper.reset()
        assert wrapper.results == {}
        assert mock_backend.results == {}

        # Wrapped calculation_required exception falls back to True cleanly.
        bad_calc = types.SimpleNamespace(
            calculation_required=lambda _a, _q: (_ for _ in ()).throw(TypeError("bad sig"))
        )
        assert (
            ProfilerCalculatorWrapper(bad_calc, profiler=None).calculation_required(
                h2_atoms(), ["forces"]
            )
            is True
        )


class _HessianStubCalc(Calculator):
    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(self, *, prepopulated: bool = False) -> None:
        super().__init__()
        self.calls = 0
        self.last_system_changes: list[str] | None = None
        if prepopulated:
            self.atoms = None
            self.results = {"energy": -1.0, "forces": np.zeros((3, 3)), "hessian": np.eye(9)}

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        self.last_system_changes = list(system_changes)
        assert atoms is not None
        asym = np.zeros((len(atoms) * 3, len(atoms) * 3), dtype=float)
        asym[3, 3], asym[6, 6] = 2.0, 4.0
        self.results = {
            "energy": -1.0,
            "forces": np.array([[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]]),
            "hessian": asym,
        }

    def get_hessian(self, atoms=None):
        self.calculate(atoms, ["hessian"], all_changes)
        return self.results["hessian"]


class TestSymmetryCalculatorWrapper:
    def test_allow_calculation_false_and_hessian_projection(self):
        water = water_c2v_atoms()
        sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water])
        calc = _HessianStubCalc()
        wrapper = SymmetryCalculatorWrapper(calc, sym)
        water.calc = wrapper

        assert wrapper.get_property("forces", water, allow_calculation=False) is None
        assert wrapper.get_property("hessian", water, allow_calculation=False) is None
        assert calc.calls == 0

        hessian = wrapper.get_property("hessian", water, allow_calculation=True)
        assert calc.calls == 1
        assert hessian.shape == (9, 9)
        assert hessian[3, 3] == pytest.approx(hessian[6, 6], abs=1e-8)

        cached_forces = wrapper.get_property("forces", water, allow_calculation=False)
        assert cached_forces is not None
        assert abs(float(cached_forces[1, 0] + cached_forces[2, 0])) < 1e-8
        assert calc.calls == 1

        wrapper.calculate(water, properties=None, system_changes=None)
        assert calc.last_system_changes
        assert isinstance(wrapper.check_state(water), list)
        wrapper.reset()
        assert wrapper.results == {}
        assert calc.results == {}

    def test_init_no_atoms_safe_and_no_double_or_stale_projection(self):
        water = water_c2v_atoms()
        sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water])
        assert sym.should_project

        with (
            patch.object(sym, "project_forces", wraps=sym.project_forces) as spy_f,
            patch.object(sym, "project_hessian", wraps=sym.project_hessian) as spy_h,
        ):
            wrapper = SymmetryCalculatorWrapper(_HessianStubCalc(prepopulated=True), sym)
            assert (spy_f.call_count, spy_h.call_count) == (0, 0)
            _ = wrapper.get_potential_energy(water)
            assert (spy_f.call_count, spy_h.call_count) == (0, 0)
            _ = wrapper.get_forces(water)
            assert (spy_f.call_count, spy_h.call_count) == (1, 0)
            _ = wrapper.get_hessian(water)
            assert (spy_f.call_count, spy_h.call_count) == (1, 1)


class TestVerboseOptimizerWrapper:
    def test_init_logfile_modes_verbose_zero_and_none_calc(
        self, water_molecule, mock_backend, tmp_path
    ):
        water_molecule.calc = mock_backend
        for logfile_mode, expect_lf in ((None, False), ("-", True), ("file", False)):
            logfile = str(tmp_path / "test.log") if logfile_mode == "file" else logfile_mode
            wrapper = VerboseOptimizerWrapper(water_molecule, BFGS, logfile=logfile, verbose=1)
            assert wrapper.verbose == 1
            assert (wrapper._logging_file is not None) is expect_lf
            assert wrapper.converged(forces=np.zeros(9)) is True
            if logfile_mode == "file":
                wrapper.run(fmax=0.5, steps=1)
                assert (tmp_path / "test.log").exists()

        w0 = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0)
        raw_log = w0.wrapped_optimizer.logfile
        assert w0.verbose == 0
        assert w0._logging_file is None
        assert getattr(raw_log, "_logfile", raw_log) is None

        water_molecule.calc = None
        assert VerboseOptimizerWrapper(water_molecule, BFGS, verbose=1).atoms.calc is None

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

    @pytest.mark.parametrize("path", ["ase_wrapper", "scipy_trust_region"])
    def test_non_converged_logs_euclidean_max_force(self, path, water_molecule, mock_backend):
        from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase

        forces = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        water_molecule.calc = mock_backend
        if path == "ase_wrapper":
            wrapper = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=1)
            wrapper.wrapped_optimizer.run = MagicMock(return_value=False)
            wrapper.wrapped_optimizer.get_number_of_steps = MagicMock(return_value=5)
            wrapper.atoms.get_forces = MagicMock(return_value=forces)
            with patch("famex.optimizers.ase_wrappers.logger") as mock_logger:
                mock_logger.isEnabledFor.return_value = True
                wrapper.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
                final_call = mock_logger.warning.call_args_list[-1]
        else:
            opt = HessianOptimizerBase(water_molecule, method="trust-krylov", logfile=None)
            mock_res = MagicMock(
                x=water_molecule.get_positions().ravel(),
                nit=2,
                message="Maximum number of iterations has been exceeded.",
            )
            with (
                patch("famex.optimizers.hessian_optimizer_base.minimize", return_value=mock_res),
                patch.object(water_molecule, "get_forces", return_value=forces),
                patch("famex.optimizers.hessian_optimizer_base.logger") as mock_logger,
            ):
                mock_logger.isEnabledFor.return_value = True
                opt.run(fmax=LOOSE_FMAX, steps=2)
                final_call = mock_logger.warning.call_args_list[-1]

        assert "Final max force" in final_call.args[0]
        assert final_call.args[1] == pytest.approx(np.sqrt(3.0))

    def test_forwards_context_manager_properties_and_no_profiler_double_wrap(
        self, water_molecule, mock_backend
    ):
        water_molecule.calc = mock_backend
        observed: list[int] = []
        profiler = PerformanceProfiler()
        with VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0, profiler=profiler) as w1:
            w1.attach(lambda: observed.append(w1.nsteps))
            assert w1.nsteps == 0
            w1.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)
            assert w1.nsteps == w1.wrapped_optimizer.nsteps > 0
            assert w1.fmax == pytest.approx(LOOSE_FMAX)
            assert w1.max_steps == w1.wrapped_optimizer.max_steps
            assert len(observed) >= 1
            w2 = VerboseOptimizerWrapper(water_molecule, BFGS, verbose=0, profiler=profiler)
            assert isinstance(w2.atoms.calc, ProfilerCalculatorWrapper)
            assert not isinstance(w2.atoms.calc.calculator, ProfilerCalculatorWrapper)
            assert w1.atoms.calc is w2.atoms.calc

    @pytest.mark.parametrize("bad_path", ["../escape.log", "$HOME/escape.log", "~/escape.log"])
    def test_rejects_unsafe_logfile_trajectory_and_restart_paths(
        self, water_molecule, mock_backend, bad_path
    ):
        water_molecule.calc = mock_backend
        for kw, label in (
            ({"logfile": bad_path, "verbose": 1}, "logfile"),
            ({"trajectory": bad_path, "verbose": 0}, "trajectory"),
            ({"restart": bad_path, "logfile": None, "verbose": 0}, "restart"),
        ):
            with pytest.raises(PathSecurityError, match=f"Unsafe {label} path"):
                VerboseOptimizerWrapper(water_molecule, BFGS, **kw)

    def test_validate_optimizer_path_safe_and_unsafe(self, tmp_path):
        for safe in (
            "opt.log",
            Path("nested/opt.log"),
            tmp_path / "abs.log",
            "-",
            None,
            io.StringIO(),
        ):
            validate_optimizer_path(safe, "logfile")

        target = tmp_path / "real.log"
        target.write_text("", encoding="utf-8")
        sym_file = tmp_path / "link.log"
        sym_file.symlink_to(target)
        target_dir = tmp_path / "real_dir"
        target_dir.mkdir()
        sym_dir = tmp_path / "link_dir"
        sym_dir.symlink_to(target_dir, target_is_directory=True)

        # fmt: off
        unsafe_cases = (
            ("../escape.log", "logfile"), (Path("../escape.traj"), "trajectory"),
            ("~/escape.pckl", "restart"), ("$HOME/escape.log", "logfile"),
            ("", "logfile"), ("   ", "logfile"), (".", "trajectory"), ("..", "restart"),
            ("bad\x00.log", "logfile"), (sym_file, "logfile"), (sym_dir / "out.traj", "trajectory"),
        )
        # fmt: on
        for unsafe, label in unsafe_cases:
            with pytest.raises(PathSecurityError, match=f"Unsafe {label} path"):
                validate_optimizer_path(unsafe, label)


class TestSellaAnalyticalAndFactory:
    def test_create_ase_optimizer_and_sella_analytical(self, h2_equilibrium_molecule, mock_backend):
        assert is_sella_optimizer("sella")
        assert not is_sella_optimizer("rfo")
        assert is_sella_optimizer("sella-analytical")
        assert is_sella_analytical_optimizer("sella-analytical")
        assert not is_sella_optimizer("sella_analytical")
        assert not is_sella_analytical_optimizer("sella")

        with pytest.raises(ValueError, match="Unknown ASE optimizer"):
            create_ase_optimizer("unknown_opt", h2_equilibrium_molecule.copy(), verbose=0)
        for opt_name, cls_name in (("lbfgs", "LBFGS"), ("bfgs", "BFGS"), ("fire", "FIRE")):
            a = h2_equilibrium_molecule.copy()
            a.calc = mock_backend
            w = create_ase_optimizer(opt_name, a, verbose=0)
            assert isinstance(w, VerboseOptimizerWrapper)
            assert type(w.wrapped_optimizer).__name__ == cls_name

        with pytest.raises(ValueError, match="Attach a calculator"):
            validate_calculator_supports_hessian(None)
        with pytest.raises(ValueError, match="does not provide an analytical Hessian"):
            validate_calculator_supports_hessian(mock_backend)

        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator()
        hessian_fn = make_analytical_hessian_function()
        np.testing.assert_allclose(hessian_fn(atoms), np.eye(6), atol=1e-12)

        optimizer = create_ase_optimizer("sella-analytical", atoms, verbose=0)
        wrapped_fn = optimizer.wrapped_optimizer.pes.hessian_function
        assert callable(wrapped_fn)
        np.testing.assert_allclose(wrapped_fn(atoms), np.eye(6))

        calc = MagicMock(implemented_properties=["hessian"])
        calc.get_property.return_value = np.eye(6).reshape(2, 3, 2, 3)
        atoms.calc = calc
        hess4d = hessian_fn(atoms)
        assert hess4d.shape == (6, 6)
        assert np.allclose(hess4d, np.eye(6))


def test_verbose_sella_path_security_and_soft_constraints() -> None:
    h2 = h2_atoms()
    h2.calc = MockCalculator()
    fake_sella_mod = types.ModuleType("sella")
    fake_sella_mod.Sella = MagicMock()  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"sella": fake_sella_mod}),
        pytest.raises(PathSecurityError, match="Unsafe logfile path"),
    ):
        create_ase_optimizer("sella", h2, logfile="../escape.log")

    # Regression: sella with soft constraints works with sella>=2.6 Constraints.copy().
    h2_soft = h2_atoms(1.0)
    h2_soft.calc = QuadraticCalculator(k=2.0)
    h2_soft.set_constraint(
        [Hookean(a1=0, a2=1, rt=0.74, k=4.0), HarmonicBondASEConstraint([0, 1], r0=0.74, k=2.0)]
    )
    opt = create_ase_optimizer("sella", h2_soft, order=0, verbose=0)
    assert opt.wrapped_optimizer.pes.cons.copy() is not None
    assert opt.run(fmax=0.05, steps=15) is True


def test_sella_analytical_hessian_includes_soft_constraints_and_profiler_replaces_nested() -> None:
    h2 = h2_atoms()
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
    h2_wrap = h2_atoms()
    sym_off = MolecularSymmetry(MolecularSymmetryPolicy(enabled=False), atoms_list=[h2_wrap])
    h2_wrap.calc = SymmetryCalculatorWrapper(
        ProfilerCalculatorWrapper(ProfilerCalculatorWrapper(calc, prof1), prof1), sym_off
    )
    wrap_calculator_with_profiler(h2_wrap, prof2)
    assert isinstance(h2_wrap.calc, SymmetryCalculatorWrapper)
    assert isinstance(h2_wrap.calc.calculator, ProfilerCalculatorWrapper)
    assert h2_wrap.calc.calculator.profiler is prof2
    assert h2_wrap.calc.calculator.calculator is calc

    # Nested ProfilerCalculatorWrapper layers directly and under rewrappable wrappers are stripped.
    h2_wrap.calc = ProfilerCalculatorWrapper(ProfilerCalculatorWrapper(calc, prof1), prof2)
    wrap_calculator_with_profiler(h2_wrap, prof2)
    assert isinstance(h2_wrap.calc, ProfilerCalculatorWrapper)
    assert h2_wrap.calc.profiler is prof2
    assert h2_wrap.calc.calculator is calc

    rewrappable = types.SimpleNamespace(
        calculator=ProfilerCalculatorWrapper(calc, prof1),
        rewrap=lambda inner: types.SimpleNamespace(calculator=inner),
    )
    h2_wrap.calc = rewrappable
    wrap_calculator_with_profiler(h2_wrap, prof2)
    assert isinstance(h2_wrap.calc, ProfilerCalculatorWrapper)
    assert h2_wrap.calc.profiler is prof2
    assert isinstance(h2_wrap.calc.calculator, types.SimpleNamespace)
    assert h2_wrap.calc.calculator.calculator is calc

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

    w = water_c2v_atoms()
    sym_on = MolecularSymmetry(MolecularSymmetryPolicy(enabled=True), atoms_list=[w])
    w.calc = SymmetryCalculatorWrapper(_ChargeScaledCalc(), sym_on)
    w.info["charge"] = 0
    assert w.get_forces()[0, 2] == pytest.approx(1.0)
    w.info["charge"] = 1
    assert w.get_potential_energy() == pytest.approx(-10.0)
    assert w.get_forces()[0, 2] == pytest.approx(10.0)

    # Regression: symmetric images sharing (base_calc, sym) still enable BatchedMLIPEvaluator.
    from famex.optimizers.batched_opt import BatchedMLIPEvaluator

    batch_base = CountingBatchCalculator()
    imgs = [w.copy(), w.copy()]
    for img in imgs:
        img.calc = SymmetryCalculatorWrapper(batch_base, sym_on)
    prof_batch = PerformanceProfiler()
    ev = BatchedMLIPEvaluator.for_images(imgs, profiler=prof_batch)
    assert ev.supports_batch is True
    energies, forces = ev.evaluate_strict(imgs)
    assert len(energies) == 2
    assert len(forces) == 2
    assert batch_base.batch_calls == 1
    calls = prof_batch.get_summary()["calculator_calls"]
    assert calls["energy"] == 2
    assert calls["forces"] == 2


def test_optimizer_constants_helpers() -> None:
    from famex.optimizers.constants import (
        canonicalize_optimizer_name,
        max_atomic_force,
        prepare_optimizer_io_args,
        resolve_trust_mode,
        resolve_trust_radii,
    )

    assert resolve_trust_radii(resolve_trust_mode("trust-krylov", ts_search=False)) == (0.1, 0.3)
    assert resolve_trust_radii("rfo", max_trust_radius=0.01) == (0.01, 0.01)
    for raw, kw, expected in (
        (None, {"target": "ts"}, "rfo"),
        ("default", {"target": "minima"}, "lbfgs"),
        ("  SELLA-ANALYTICAL  ", {}, "sella-analytical"),
        ("Newton-CG", {}, "newton-cg"),
        ("default", {}, "default"),
    ):
        assert canonicalize_optimizer_name(raw, **kw) == expected
    assert prepare_optimizer_io_args("-", None, verbose=0) == (None, None)
    assert prepare_optimizer_io_args("-", None, verbose=1) == ("-", None)
    assert max_atomic_force(np.empty((0, 3))) == 0.0
    assert max_atomic_force(np.array([3.0, 4.0, 0.0, 0.0, 0.0, 1.0])) == pytest.approx(5.0)
    assert max_atomic_force(np.array([1.0, -7.5])) == pytest.approx(7.5)


def test_unwrap_and_profiler_from_calculator_table() -> None:
    """Table-driven coverage for unwrap_profiler_calculator, rewrap, and profiler_from_calculator."""
    base, prof = MockCalculator(), PerformanceProfiler()
    sym = MolecularSymmetry(MolecularSymmetryPolicy(enabled=False), atoms_list=[water_c2v_atoms()])

    # None, bare calc, single and nested ProfilerCalculatorWrapper + profiler_from_calculator
    p_wrap = ProfilerCalculatorWrapper(base, prof)
    assert unwrap_profiler_calculator(None) is None
    assert profiler_from_calculator(None) is None
    assert unwrap_profiler_calculator(base) is base
    assert profiler_from_calculator(base) is None
    assert unwrap_profiler_calculator(p_wrap) is base
    assert profiler_from_calculator(p_wrap) is prof
    assert unwrap_profiler_calculator(ProfilerCalculatorWrapper(p_wrap, prof)) is base
    assert p_wrap.rewrap(base).profiler is prof
    assert p_wrap.rewrap(base).calculator is base

    # SymmetryCalculatorWrapper wrapping nested profilers returns fresh symmetry wrapper over base
    sym_wrapped = SymmetryCalculatorWrapper(p_wrap, sym)
    assert profiler_from_calculator(sym_wrapped) is prof
    unwrapped_sym = unwrap_profiler_calculator(sym_wrapped)
    assert isinstance(unwrapped_sym, SymmetryCalculatorWrapper)
    assert unwrapped_sym is not sym_wrapped
    assert unwrapped_sym.calculator is base
    assert unwrapped_sym.molecular_symmetry is sym

    # Self-referential and 2-node cycles terminate cleanly without RecursionError
    self_cycle = ProfilerCalculatorWrapper(base, prof)
    self_cycle.calculator = self_cycle
    assert unwrap_profiler_calculator(self_cycle) is self_cycle

    node_a = types.SimpleNamespace(calculator=None)
    node_b = types.SimpleNamespace(calculator=node_a)
    node_a.calculator = node_b
    assert unwrap_profiler_calculator(node_a) is node_a

    # Wrapper without .rewrap falls back cleanly to unwrapped base
    ro = types.SimpleNamespace(calculator=p_wrap)
    assert unwrap_profiler_calculator(ro) is base

    # Regression: BatchedMLIPEvaluator.for_images with distinct calculators keeps each image's calc & profiles.
    from famex.optimizers.batched_opt import BatchedMLIPEvaluator

    a1, a2 = h2_atoms(0.74), h2_atoms(0.90)
    a1.calc = QuadraticCalculator(k=1.0)
    a2.calc = QuadraticCalculator(k=2.0)
    ev = BatchedMLIPEvaluator.for_images([a1, a2], profiler=prof)
    e_arr, f_list, ok = ev.evaluate([a1, a2], properties=("energy", "forces"))
    assert ok.tolist() == [True, True]
    assert e_arr[0] == pytest.approx(a1.get_potential_energy())
    assert e_arr[1] == pytest.approx(a2.get_potential_energy())
    e_strict, _f_strict = ev.evaluate_strict([a1, a2], properties=("energy", "forces"))
    np.testing.assert_allclose(e_strict, e_arr)
    assert prof.get_summary()["calculator_calls"]["forces"] >= 2
    assert len(f_list) == 2

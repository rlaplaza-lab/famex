from __future__ import annotations

import pytest

from famex.analysis.frequency import FrequencyAnalysis
from famex.core.explorer import Explorer
from famex.strategies.helpers import (
    _get_local_optimizer_class,
    _validate_ts_optimization_setup,
    validate_ts_structure,
)


class TestValidateTSStructure:
    """Tests for validate_ts_structure function."""

    def test_validate_ts_structure_with_valid_ts(self):
        """Test validate_ts_structure with an analytical 1-imaginary-mode saddle."""
        from ase import Atoms

        from tests.helpers import QuadraticCalculator

        atoms = Atoms("H2", positions=[[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]])
        atoms.calc = QuadraticCalculator(k=-4.0)
        explorer = Explorer(atoms, backend="mock", target="ts", strategy="local")

        result = validate_ts_structure(atoms, explorer, threshold=50.0)

        assert isinstance(result, dict)
        assert result["is_transition_state"] is True
        assert result["n_imaginary_frequencies"] == 1
        assert len(result["imaginary_frequencies"]) == 1
        assert result["imaginary_frequencies"][0] < -50.0

    def test_validate_ts_structure_without_calculator(self, water_dissociation_ts_guess):
        """Test validate_ts_structure attaches calculator if missing."""
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", target="ts", strategy="local")

        result = validate_ts_structure(atoms, explorer, threshold=50.0)

        assert isinstance(result, dict)
        assert atoms.calc is not None

    def test_validate_ts_structure_requests_needs_hessian(self, water_dissociation_ts_guess):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", target="ts", strategy="local")
        atoms.calc = None
        original = explorer._create_and_attach_calculator
        calls: list[dict] = []

        def _tracking_attach(a, needs_hessian=False, **kwargs):
            calls.append({"needs_hessian": needs_hessian, **kwargs})
            return original(a, needs_hessian=needs_hessian, **kwargs)

        explorer._create_and_attach_calculator = _tracking_attach  # type: ignore[method-assign]
        validate_ts_structure(atoms, explorer, threshold=50.0)
        assert calls
        assert calls[0]["needs_hessian"] is True

    def test_validate_ts_structure_return_hessian_returns_frequency_analysis(
        self, mock_backend, water_dissociation_ts_guess
    ):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", target="ts", strategy="local")
        atoms.calc = mock_backend

        result, freq = validate_ts_structure(atoms, explorer, threshold=50.0, return_hessian=True)
        assert isinstance(result, dict)
        assert isinstance(freq, FrequencyAnalysis)
        assert freq._hessian is not None

    def test_validate_ts_structure_with_invalid_structure(self, h2_equilibrium_molecule, water_c2v):
        """Test validate_ts_structure rejects minima (0 imag) and higher-order saddles (3 imag)."""
        from tests.helpers import QuadraticCalculator

        minimum = h2_equilibrium_molecule.copy()
        minimum.calc = QuadraticCalculator(k=4.0)
        explorer_min = Explorer(minimum, backend="mock", target="ts", strategy="local")
        res_min = validate_ts_structure(minimum, explorer_min, threshold=50.0)
        assert res_min["is_transition_state"] is False
        assert res_min["n_imaginary_frequencies"] == 0

        multi_saddle = water_c2v.copy()
        multi_saddle.calc = QuadraticCalculator(k=-4.0)
        explorer_multi = Explorer(multi_saddle, backend="mock", target="ts", strategy="local")
        res_multi = validate_ts_structure(multi_saddle, explorer_multi, threshold=50.0)
        assert res_multi["is_transition_state"] is False
        assert res_multi["n_imaginary_frequencies"] == 3


class TestValidateTSOptimizationSetup:
    """Tests for _validate_ts_optimization_setup function."""

    @pytest.mark.parametrize(
        ("backend", "optimizer", "description"),
        [
            ("mock", "sella", "mock backend"),
            ("MOCK", "sella", "mock backend case-insensitive"),
            ("uma", "lbfgs", "lbfgs optimizer"),
            ("uma", "bfgs", "bfgs optimizer"),
            ("uma", "fire", "fire optimizer"),
            ("uma", "l-bfgs", "l-bfgs variant"),
            ("uma", "l_bfgs", "l_bfgs variant"),
            ("uma", "L-BFGS", "L-BFGS variant"),
            ("uma", "newton-cg", "newton-cg optimizer"),
            ("uma", "newtoncg", "newtoncg variant"),
        ],
        ids=[
            "forbidden_backend_mock",
            "forbidden_backend_case_insensitive",
            "forbidden_optimizer_lbfgs",
            "forbidden_optimizer_bfgs",
            "forbidden_optimizer_fire",
            "forbidden_optimizer_l-bfgs",
            "forbidden_optimizer_l_bfgs",
            "forbidden_optimizer_L-BFGS",
            "forbidden_optimizer_newton-cg",
            "forbidden_optimizer_newtoncg",
        ],
    )
    def test_validate_ts_setup_with_forbidden_combinations(self, backend, optimizer, description):
        """Test that forbidden backend/optimizer combinations are rejected."""
        with pytest.raises(ValueError, match="not suitable for transition state optimization"):
            _validate_ts_optimization_setup(backend, optimizer)

    def test_validate_ts_setup_with_allowed_setup(self):
        """Test that allowed backend/optimizer combinations pass validation."""
        # Should not raise
        _validate_ts_optimization_setup("uma", "sella")
        _validate_ts_optimization_setup("aimnet2", "rfo")
        _validate_ts_optimization_setup("mace", "sella")


class TestGetLocalOptimizerClass:
    """Tests for _get_local_optimizer_class function."""

    @pytest.mark.parametrize(
        ("optimizer_name", "expected_in_name"),
        [
            ("sella", "Sella"),
            ("sella-analytical", "SellaAnalytical"),
            ("sella_analytical", "SellaAnalytical"),
            ("trust-krylov", "TrustKrylov"),
            ("trustkrylov", "TrustKrylov"),
            ("trust_krylov", "TrustKrylov"),
            ("Trust-Krylov", "TrustKrylov"),
            ("rfo", "RFO"),
            ("rfo-ts", "RFO"),
            ("rational-function", "RFO"),
            ("rational_function", "RFO"),
            ("trust-ncg", "TrustNCG"),
            ("trustncg", "TrustNCG"),
            ("trust_ncg", "TrustNCG"),
            ("trust-exact", "TrustExact"),
            ("trustexact", "TrustExact"),
            ("trust_exact", "TrustExact"),
            ("newton-cg", "NewtonCG"),
            ("newtoncg", "NewtonCG"),
            ("newton_cg", "NewtonCG"),
            ("lbfgs", "LBFGS"),
            ("l-bfgs", "LBFGS"),
            ("l_bfgs", "LBFGS"),
            ("bfgs", "BFGS"),
            ("fire", "FIRE"),
        ],
        ids=[
            "sella",
            "sella-analytical",
            "sella_analytical",
            "trust-krylov",
            "trustkrylov",
            "trust_krylov",
            "Trust-Krylov",
            "rfo",
            "rfo-ts",
            "rational-function",
            "rational_function",
            "trust-ncg",
            "trustncg",
            "trust_ncg",
            "trust-exact",
            "trustexact",
            "trust_exact",
            "newton-cg",
            "newtoncg",
            "newton_cg",
            "lbfgs",
            "l-bfgs",
            "l_bfgs",
            "bfgs",
            "fire",
        ],
    )
    def test_get_optimizer_variants(self, optimizer_name, expected_in_name):
        """Test getting optimizer classes with various name variants."""
        opt_class = _get_local_optimizer_class(optimizer_name)
        assert opt_class is not None
        # For RFO, check both possible class names
        if expected_in_name == "RFO":
            assert "RFO" in opt_class.__name__ or "TransitionState" in opt_class.__name__
        else:
            assert expected_in_name in opt_class.__name__

    def test_get_unknown_optimizer(self):
        """Test that unknown optimizer name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown optimizer name"):
            _get_local_optimizer_class("unknown_optimizer")

    def test_get_optimizer_case_insensitive(self):
        """Test that optimizer names are case-insensitive."""
        # Test a few variants
        opt_class1 = _get_local_optimizer_class("SELLA")
        opt_class2 = _get_local_optimizer_class("sella")
        assert opt_class1 == opt_class2

    def test_get_optimizer_empty_string(self):
        """Test that empty string raises ValueError."""
        with pytest.raises(ValueError, match="Unknown optimizer name"):
            _get_local_optimizer_class("")

    def test_get_optimizer_none(self):
        """Test that None raises ValueError."""
        with pytest.raises(ValueError, match="Unknown optimizer name"):
            _get_local_optimizer_class(None)  # type: ignore[arg-type]


class TestOptimizerKwargsAndFinalization:
    def test_initial_hessian_only_injected_for_supported_optimizers(self):
        from unittest.mock import MagicMock

        import numpy as np

        from famex.strategies.frequency_cleanup import prepare_minima_hessian_optimizer_kwargs
        from famex.strategies.helpers import build_optimizer_kwargs, prepare_ts_optimizer_kwargs

        hess = np.eye(6)
        explorer = MagicMock()
        explorer.initial_hessian = hess
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {}
        explorer.force_finite_diff_hessian = False

        for unsupported in ("lbfgs", "bfgs", "fire", "sella", "sella-analytical"):
            assert "initial_hessian" not in build_optimizer_kwargs(
                unsupported, explorer, target="minima_local"
            )
            assert "initial_hessian" not in prepare_minima_hessian_optimizer_kwargs(
                unsupported, explorer
            )
            assert "initial_hessian" not in prepare_ts_optimizer_kwargs(unsupported, explorer)

        for supported in ("rfo", "trust-krylov", "trust-ncg", "trust-exact"):
            assert "initial_hessian" in prepare_ts_optimizer_kwargs(supported, explorer)
        for supported in ("trust-krylov", "trust-ncg", "trust-exact", "newton-cg"):
            assert "initial_hessian" in prepare_minima_hessian_optimizer_kwargs(supported, explorer)
            assert "initial_hessian" in build_optimizer_kwargs(
                supported, explorer, target="minima_local"
            )

    def test_cleanup_frequency_config_keys_stripped_from_all_builders(self):
        from unittest.mock import MagicMock

        from famex.strategies.frequency_cleanup import prepare_minima_hessian_optimizer_kwargs
        from famex.strategies.helpers import build_optimizer_kwargs, prepare_ts_optimizer_kwargs

        cfg = {
            "cleanup_frequency_optimizer": "rfo",
            "cleanup_frequency_max_attempts": 4,
            "cleanup_frequency_steps": 50,
            "maxstep": 0.1,
        }
        explorer = MagicMock()
        explorer.initial_hessian = None
        explorer.optimizer_kwargs = dict(cfg)
        explorer.ts_kwargs = dict(cfg)
        explorer.force_finite_diff_hessian = False

        for kwargs in (
            build_optimizer_kwargs("lbfgs", explorer, target="minima_local"),
            prepare_minima_hessian_optimizer_kwargs("trust-krylov", explorer),
            prepare_ts_optimizer_kwargs("rfo", explorer),
        ):
            assert "cleanup_frequency_optimizer" not in kwargs
            assert "cleanup_frequency_max_attempts" not in kwargs
            assert "cleanup_frequency_steps" not in kwargs
            assert kwargs["maxstep"] == 0.1

    def test_finalize_ts_frequency_result_does_not_publish_validation_stub(self):
        from ase import Atoms

        from famex.strategies.helpers import finalize_ts_frequency_result

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]])
        explorer = Explorer(atoms, backend="mock", target="ts", strategy="local")
        result: dict = {}
        returned = finalize_ts_frequency_result(
            result,
            atoms,
            explorer,
            validate_ts=True,
            require_ts=False,
            publish_frequency_fields=True,
        )
        assert returned is None
        assert "ts_validation" in result
        assert "frequency_analysis" not in result

    def test_validate_ts_structure_honors_force_finite_diff_hessian(
        self, mock_backend, water_dissociation_ts_guess, monkeypatch
    ):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(
            atoms,
            backend="mock",
            target="ts",
            strategy="local",
            force_finite_diff_hessian=True,
        )
        atoms.calc = mock_backend
        methods: list[str] = []
        orig_calc = FrequencyAnalysis.calculate_hessian

        def _spy_calc(self, method="auto", **kw):
            methods.append(method)
            return orig_calc(self, method=method, **kw)

        monkeypatch.setattr(FrequencyAnalysis, "calculate_hessian", _spy_calc)
        validate_ts_structure(atoms, explorer, threshold=50.0)
        assert methods == ["finite_differences"]

    def test_local_ts_multi_structure_finalizes_each_item(self):
        from unittest.mock import patch

        from ase import Atoms

        from famex.strategies.ts import LocalTSStrategy

        a1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]])
        a2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
        explorer = Explorer([a1, a2], backend="mock", target="ts", strategy="local")
        strategy = LocalTSStrategy(explorer)
        fake_common = {
            "optimized_atoms": [a1, a2],
            "converged": [True, True],
            "steps_taken": [1, 1],
            "strategy": "ts:local",
            "frequency_analysis": [
                {"is_ts": True, "n_imaginary_frequencies": 1},
                {"is_ts": False, "n_imaginary_frequencies": 0},
            ],
        }
        with (
            patch("famex.strategies.ts._validate_ts_optimization_setup"),
            patch("famex.strategies.ts._run_local_optimization_common", return_value=fake_common),
            pytest.raises(RuntimeError, match="require_ts=True"),
        ):
            strategy.run([a1, a2], require_ts=True)

    def test_common_optimization_runs_validation_after_cleanup_and_handles_none_steps(self):
        from unittest.mock import MagicMock, patch

        from ase import Atoms

        from famex.strategies.helpers import _run_local_optimization_common

        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]])
        explorer = Explorer(atoms, backend="mock")
        strategy = MagicMock()
        strategy.explorer = explorer
        strategy.profiler = MagicMock()
        strategy.prepare_result.side_effect = lambda opt_atoms, **kw: {
            "optimized_atoms": opt_atoms,
            **kw,
        }
        strategy._merge_profiler_results.side_effect = lambda r: r

        events: list[str] = []
        attach_needs_hessian: list[bool] = []
        orig_attach = explorer._create_and_attach_calculator

        def _track_attach(a, needs_hessian=False, **kw):
            attach_needs_hessian.append(bool(needs_hessian))
            return orig_attach(a, needs_hessian=needs_hessian, **kw)

        explorer._create_and_attach_calculator = _track_attach  # type: ignore[method-assign]

        def _fake_opt_cls(a, **_kw):
            opt = MagicMock(spec=["run", "converged"])
            opt.run.return_value = True
            opt.converged = False
            return opt

        def _fake_cleanup(a, *_args, **_kw):
            events.append("cleanup")
            return (
                a,
                {"is_ts": True, "n_imaginary_frequencies": 1},
                2,
                {"skipped": False, "is_clean": True, "converged": True},
            )

        def _val_hook(res):
            events.append("validate")
            return [{"is_transition_state": True, "n_imaginary_frequencies": 1} for _ in res]

        with (
            patch(
                "famex.strategies.helpers._get_local_optimizer_class", return_value=_fake_opt_cls
            ),
            patch(
                "famex.strategies.frequency_cleanup.run_frequency_cleanup",
                side_effect=_fake_cleanup,
            ),
        ):
            result = _run_local_optimization_common(
                strategy=strategy,
                atoms_list=[atoms],
                fmax=0.05,
                steps=5,
                local_optimizer_name="lbfgs",
                verbose=0,
                calculate_frequencies=False,
                temperature=298.15,
                prepare_optimizer_kwargs=lambda _n, _e: {},
                validation_hook=_val_hook,
                cleanup_frequencies=True,
                stationary_point_target="ts",
                prepare_cleanup_optimizer_kwargs=lambda _n, _e: {},
            )

        assert attach_needs_hessian == [True]
        assert events == ["cleanup", "validate"]
        assert result["converged"] is True
        strategy.profiler.increment_call.assert_not_called()

    def test_merge_ts_frequency_fields_preserves_frequency_cleanup(self):
        from famex.strategies.helpers import merge_ts_frequency_fields

        result: dict = {}
        cleanup_summary = {"skipped": False, "is_clean": True, "attempts": [{"attempt": 1}]}
        ts_result = {
            "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
            "is_ts": True,
            "free_energy_correction": 0.25,
            "frequency_cleanup": cleanup_summary,
        }
        merge_ts_frequency_fields(result, ts_result)
        assert result["frequency_cleanup"] is cleanup_summary
        assert result["is_ts"] is True
        assert result["free_energy_correction"] == 0.25

    def test_finalize_ts_frequency_result_sets_free_energy_correction_on_require_ts(self):
        from unittest.mock import MagicMock

        from ase import Atoms

        from famex.strategies.helpers import finalize_ts_frequency_result

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]])
        explorer = MagicMock()
        explorer.calculate_frequencies.return_value = {
            "is_ts": True,
            "n_imaginary_frequencies": 1,
            "thermodynamic_properties": {"free_energy_correction": 0.42},
        }
        result: dict = {}
        finalize_ts_frequency_result(
            result,
            atoms,
            explorer,
            require_ts=True,
        )
        assert result["is_ts"] is True
        assert result["free_energy_correction"] == pytest.approx(0.42)

    def test_refine_ts_guess_reuses_frequencies_without_extra_validation(self, monkeypatch):
        from unittest.mock import MagicMock

        from ase import Atoms

        from famex.strategies import helpers as helpers_mod
        from famex.strategies import ts as ts_mod
        from famex.strategies.helpers import refine_ts_guess_workflow

        ts_guess = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
        strategy = MagicMock()
        strategy.explorer = MagicMock()
        strategy.profiler = None
        strategy.prepare_result.side_effect = lambda atoms, **kw: {
            "optimized_atoms": atoms,
            **kw,
        }
        strategy._merge_profiler_results.side_effect = lambda res: res
        fake_ts = {
            "optimized_atoms": ts_guess,
            "steps_taken": 1,
            "converged": True,
            "frequency_analysis": {
                "is_ts": True,
                "n_imaginary_frequencies": 1,
                "ts_analysis": {"is_transition_state": True, "n_imaginary_frequencies": 1},
            },
        }

        class _FakeLocalTS:
            def __init__(self, explorer, profiler=None):
                self.explorer = explorer
                self.profiler = profiler

            def run(self, *_args, **_kwargs):
                return fake_ts

        monkeypatch.setattr(ts_mod, "LocalTSStrategy", _FakeLocalTS)
        monkeypatch.setattr(
            helpers_mod,
            "validate_ts_structure",
            lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError("validate_ts_structure should not run")
            ),
        )

        result = refine_ts_guess_workflow(
            strategy,
            ts_guess,
            fmax=0.05,
            steps=10,
            local_optimizer_name="rfo",
            calculate_frequencies=True,
            validate_ts=True,
            ts_run_kwargs={},
        )
        assert result["ts_validation"]["is_transition_state"] is True

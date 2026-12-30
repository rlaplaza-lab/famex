"""Unit tests for famex.strategies.helpers and kwargs_policy."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.core.exceptions import TSValidationError
from famex.core.explorer import Explorer
from famex.strategies import helpers as helpers_mod
from famex.strategies import local as local_mod
from famex.strategies.helpers import (
    LocalOptimizationConfig,
    StrategyUtils,
    build_optimizer_kwargs,
    finalize_ts_frequency_result,
    get_local_optimizer_class,
    merge_ts_frequency_fields,
    refine_ts_guess_workflow,
    resolve_local_optimizer_name,
    run_local_optimization_common,
    validate_ts_optimization_setup,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import (
    IRC_RUN_KEYS,
    NEB_FILTER_KEYS,
    pick_pass_through_kwargs,
    reject_unknown_kwargs,
    take_allowed_kwargs,
)
from famex.strategies.local import LocalTSStrategy
from tests.helpers import CountingBatchCalculator, QuadraticCalculator, h2_atoms


class TestValidateTSStructure:
    def test_validate_ts_structure_valid_minima_and_multi_saddle(
        self, h2_equilibrium_molecule, water_c2v
    ):
        ts_atoms = Atoms("H2", positions=[[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]])
        ts_atoms.calc = QuadraticCalculator(k=-4.0)
        res_ts = validate_ts_structure(
            ts_atoms,
            Explorer(ts_atoms, backend="mock", target="ts", strategy="local"),
            threshold=50.0,
        )
        assert res_ts["is_transition_state"] is True
        assert res_ts["n_imaginary_frequencies"] == 1
        assert res_ts["imaginary_frequencies"][0] < -50.0

        minimum = h2_equilibrium_molecule.copy()
        minimum.calc = QuadraticCalculator(k=4.0)
        res_min = validate_ts_structure(
            minimum,
            Explorer(minimum, backend="mock", target="ts", strategy="local"),
            threshold=50.0,
        )
        assert res_min["is_transition_state"] is False and res_min["n_imaginary_frequencies"] == 0

        multi_saddle = water_c2v.copy()
        multi_saddle.calc = QuadraticCalculator(k=-4.0)
        res_multi = validate_ts_structure(
            multi_saddle,
            Explorer(multi_saddle, backend="mock", target="ts", strategy="local"),
            threshold=50.0,
        )
        assert (
            res_multi["is_transition_state"] is False and res_multi["n_imaginary_frequencies"] == 3
        )

    def test_validate_ts_structure_attach_return_hessian_and_force_fd(
        self, mock_backend, water_dissociation_ts_guess, monkeypatch
    ):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", target="ts", strategy="local")
        atoms.calc = None
        original = explorer._create_and_attach_calculator
        calls: list[bool] = []
        explorer._create_and_attach_calculator = lambda a, needs_hessian=False, **kw: (  # type: ignore[method-assign]
            calls.append(bool(needs_hessian)),
            original(a, needs_hessian=needs_hessian, **kw),
        )[1]
        validate_ts_structure(atoms, explorer, threshold=50.0)
        assert calls and calls[0] is True and atoms.calc is not None

        result, freq = validate_ts_structure(atoms, explorer, threshold=50.0, return_hessian=True)
        assert isinstance(result, dict) and isinstance(freq, FrequencyAnalysis)
        assert freq._hessian is not None and freq._hessian.shape == (9, 9)

        # force_finite_diff_hessian is honored
        exp_fd = Explorer(
            atoms, backend="mock", target="ts", strategy="local", force_finite_diff_hessian=True
        )
        atoms.calc = mock_backend
        methods: list[str] = []
        orig_calc = FrequencyAnalysis.calculate_hessian
        monkeypatch.setattr(
            FrequencyAnalysis,
            "calculate_hessian",
            lambda self, method="auto", **kw: (
                methods.append(method),
                orig_calc(self, method=method, **kw),
            )[1],
        )
        validate_ts_structure(atoms, exp_fd, threshold=50.0)
        assert methods == ["finite_differences"]


class TestValidateTSOptimizationSetup:
    @pytest.mark.parametrize(
        ("backend", "optimizer", "allowed"),
        [
            ("mock", "sella", False),
            ("MOCK", "sella", False),
            ("uma", "lbfgs", False),
            ("uma", "bfgs", False),
            ("uma", "fire", False),
            ("uma", "l-bfgs", False),
            ("uma", "l_bfgs", False),
            ("uma", "L-BFGS", False),
            ("uma", "newton-cg", False),
            ("uma", "newtoncg", False),
            ("uma", "sella", True),
            ("uma", "sella-analytical", True),
            ("aimnet2", "rfo", True),
            ("mace", "sella", True),
            ("mace", "trust-krylov", True),
        ],
    )
    def test_combinations(self, backend, optimizer, allowed):
        if allowed:
            assert validate_ts_optimization_setup(backend, optimizer) is None
        else:
            with pytest.raises(ValueError, match="not suitable for transition state optimization"):
                validate_ts_optimization_setup(backend, optimizer)


class TestGetLocalOptimizerClass:
    @pytest.mark.parametrize(
        ("optimizer_name", "expected_class_name"),
        [
            ("sella", "VerboseSella"),
            ("SELLA", "VerboseSella"),
            ("sella-analytical", "VerboseSellaAnalytical"),
            ("sella_analytical", "VerboseSellaAnalytical"),
            ("trust-krylov", "TrustKrylov"),
            ("trustkrylov", "TrustKrylov"),
            ("trust_krylov", "TrustKrylov"),
            ("Trust-Krylov", "TrustKrylov"),
            ("rfo", "RFOTransitionState"),
            ("rfo-ts", "RFOTransitionState"),
            ("rational-function", "RFOTransitionState"),
            ("rational_function", "RFOTransitionState"),
            ("trust-ncg", "TrustNCG"),
            ("trustncg", "TrustNCG"),
            ("trust_ncg", "TrustNCG"),
            ("trust-exact", "TrustExact"),
            ("trustexact", "TrustExact"),
            ("trust_exact", "TrustExact"),
            ("newton-cg", "NewtonCG"),
            ("newtoncg", "NewtonCG"),
            ("newton_cg", "NewtonCG"),
            ("lbfgs", "VerboseLBFGS"),
            ("l-bfgs", "VerboseLBFGS"),
            ("l_bfgs", "VerboseLBFGS"),
            ("bfgs", "VerboseBFGS"),
            ("fire", "VerboseFIRE"),
        ],
    )
    def test_get_optimizer_variants(self, optimizer_name, expected_class_name):
        assert get_local_optimizer_class(optimizer_name).__name__ == expected_class_name

    @pytest.mark.parametrize("bad_name", ["unknown_optimizer", "", None])
    def test_unknown_optimizer_raises(self, bad_name):
        with pytest.raises(ValueError, match="Unknown optimizer name"):
            get_local_optimizer_class(bad_name)  # type: ignore[arg-type]

    def test_resolve_local_optimizer_name_whitespace_default(self):
        assert resolve_local_optimizer_name("   ", target="minima", default="trust-krylov") == (
            "trust-krylov"
        )


class TestOptimizerKwargsAndFinalization:
    def test_initial_hessian_and_cleanup_key_stripping(self):
        cfg = {
            "cleanup_frequency_optimizer": "rfo",
            "cleanup_frequency_max_attempts": 4,
            "cleanup_frequency_steps": 50,
            "initial_hessian": np.eye(6),
            "maxstep": 0.1,
        }
        explorer = MagicMock(
            initial_hessian=np.eye(6),
            optimizer_kwargs=dict(cfg),
            ts_kwargs=dict(cfg),
            force_finite_diff_hessian=False,
        )

        for unsupported in ("lbfgs", "bfgs", "fire", "sella", "sella-analytical"):
            for target in ("minima_local", "minima_hessian", "ts"):
                kw = build_optimizer_kwargs(unsupported, explorer, target=target)  # type: ignore[arg-type]
                assert "initial_hessian" not in kw
                assert "cleanup_frequency_optimizer" not in kw and kw["maxstep"] == 0.1

        explorer.ts_kwargs["ts_search"] = False
        explorer.optimizer_kwargs["ts_search"] = True
        for supported in ("rfo", "trust-krylov", "trust-ncg", "trust-exact"):
            kw_ts = build_optimizer_kwargs(supported, explorer, target="ts")
            assert "initial_hessian" in kw_ts
            assert (
                ("ts_search" not in kw_ts) if supported == "rfo" else (kw_ts["ts_search"] is True)
            )
        for supported in ("trust-krylov", "trust-ncg", "trust-exact", "newton-cg"):
            for target in ("minima_hessian", "minima_local"):
                kw_min = build_optimizer_kwargs(supported, explorer, target=target)  # type: ignore[arg-type]
                assert "initial_hessian" in kw_min and kw_min["ts_search"] is False

    def test_finalize_and_merge_ts_frequency_fields(self):
        atoms = h2_atoms(0.9, axis="z")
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
        assert returned is None and "ts_validation" in result and "frequency_analysis" not in result

        # require_ts sets free_energy_correction
        exp_mock = MagicMock()
        exp_mock.calculate_frequencies.return_value = {
            "is_ts": True,
            "n_imaginary_frequencies": 1,
            "thermodynamic_properties": {"free_energy_correction": 0.42},
        }
        res_req: dict = {}
        finalize_ts_frequency_result(res_req, atoms, exp_mock, require_ts=True)
        assert res_req["is_ts"] is True and res_req["free_energy_correction"] == pytest.approx(0.42)

        # merge preserves frequency_cleanup
        merged: dict = {}
        cleanup_summary = {"skipped": False, "is_clean": True, "attempts": [{"attempt": 1}]}
        merge_ts_frequency_fields(
            merged,
            {
                "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
                "is_ts": True,
                "free_energy_correction": 0.25,
                "frequency_cleanup": cleanup_summary,
            },
        )
        assert (
            merged["frequency_cleanup"] is cleanup_summary
            and merged["free_energy_correction"] == 0.25
        )

    def test_local_ts_multi_structure_finalizes_each_item(self):
        a1, a2 = h2_atoms(0.8, axis="z"), h2_atoms(1.0, axis="z")
        strategy = LocalTSStrategy(
            Explorer([a1, a2], backend="mock", target="ts", strategy="local")
        )
        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch(
                "famex.strategies.helpers.run_local_optimization_pass",
                return_value=([a1, a2], [1, 1], [True, True], []),
            ),
            patch(
                "famex.strategies.helpers._run_post_optimization_frequencies",
                return_value=(
                    [
                        {"is_ts": True, "n_imaginary_frequencies": 1},
                        {"is_ts": False, "n_imaginary_frequencies": 0},
                    ],
                    [None, None],
                ),
            ),
            pytest.raises(TSValidationError, match="require_ts=True"),
        ):
            strategy.run([a1, a2], require_ts=True)

    def test_common_optimization_runs_cleanup_and_handles_none_steps(self):
        atoms = h2_atoms(0.8, axis="z")
        explorer = Explorer(atoms, backend="mock")
        strategy = MagicMock(explorer=explorer, profiler=MagicMock())
        strategy.prepare_result.side_effect = lambda opt_atoms, **kw: {
            "optimized_atoms": opt_atoms,
            **kw,
        }
        strategy._merge_profiler_results.side_effect = lambda r: r

        events: list[str] = []
        attach_needs_hessian: list[bool] = []
        orig_attach = explorer._create_and_attach_calculator
        explorer._create_and_attach_calculator = lambda a, needs_hessian=False, **kw: (  # type: ignore[method-assign]
            attach_needs_hessian.append(bool(needs_hessian)),
            orig_attach(a, needs_hessian=needs_hessian, **kw),
        )[1]

        def _fake_opt_cls(_a, **_kw):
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

        with (
            patch("famex.strategies.helpers.get_local_optimizer_class", return_value=_fake_opt_cls),
            patch(
                "famex.strategies.frequency_cleanup.run_frequency_cleanup",
                side_effect=_fake_cleanup,
            ),
        ):
            result = run_local_optimization_common(
                strategy,
                [atoms],
                LocalOptimizationConfig(
                    fmax=0.05,
                    steps=5,
                    local_optimizer_name="lbfgs",
                    verbose=0,
                    calculate_frequencies=False,
                    temperature=298.15,
                    cleanup_frequencies=True,
                    stationary_point_target="ts",
                ),
            )

        assert (
            attach_needs_hessian == [True] and events == ["cleanup"] and result["converged"] is True
        )
        strategy.profiler.increment_call.assert_not_called()

    def test_refine_ts_guess_reuses_frequencies_without_extra_validation(self, monkeypatch):
        ts_guess = h2_atoms(0.9)
        strategy = MagicMock(explorer=MagicMock(), profiler=None)
        strategy.prepare_result.side_effect = lambda atoms, **kw: {"optimized_atoms": atoms, **kw}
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

        seen_explorer_h: list[bool] = []

        class _FakeLocalTS:
            def __init__(self, explorer, profiler=None):
                pass

            def run(self, *_args, **kwargs):
                seen_explorer_h.append(bool(kwargs.get("include_explorer_hessian", True)))
                return fake_ts

        monkeypatch.setattr(local_mod, "LocalTSStrategy", _FakeLocalTS)
        monkeypatch.setattr(
            helpers_mod,
            "validate_ts_structure",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not run")),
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
        fake_ts["frequency_analysis"]["n_imaginary_frequencies"] = 0
        fake_ts["frequency_analysis"]["is_ts"] = False
        refine_ts_guess_workflow(
            strategy,
            [ts_guess, ts_guess],
            fmax=0.05,
            steps=10,
            local_optimizer_name="rfo",
            calculate_frequencies=False,
            validate_ts=False,
            require_ts=False,
            max_candidates=2,
            ts_run_kwargs={},
        )
        assert seen_explorer_h == [True, True, False]


class TestStrategyUtils:
    def test_charge_spin_step_count_and_convergence_helpers(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.info = {}
        StrategyUtils.ensure_charge_spin_info(atoms, charge=0, spin=1)
        assert atoms.info == {"charge": 0, "spin": 1}
        atoms.info = {"charge": 2, "spin": 3}
        StrategyUtils.ensure_charge_spin_info(atoms, charge=0, spin=1)
        assert atoms.info == {"charge": 2, "spin": 3}
        delattr(atoms, "info")
        StrategyUtils.ensure_charge_spin_info(atoms, charge=0, spin=1)
        assert atoms.info == {"charge": 0, "spin": 1}

        assert StrategyUtils.get_step_count(MagicMock(spec=["nsteps"], nsteps=5)) == 5
        res_f = StrategyUtils.get_step_count(MagicMock(spec=["nsteps"], nsteps=5.0))
        assert res_f == 5 and type(res_f) is int
        assert (
            StrategyUtils.get_step_count(MagicMock(get_number_of_steps=MagicMock(return_value=10)))
            == 10
        )
        assert StrategyUtils.get_step_count(MagicMock(spec=[])) is None

        assert (
            StrategyUtils.get_convergence_status(MagicMock(converged=MagicMock(return_value=True)))
            is True
        )
        assert StrategyUtils.get_convergence_status(MagicMock(converged=True)) is True
        assert StrategyUtils.get_convergence_status(MagicMock(spec=[])) is False

    def test_calculate_batch_energies_forces_matches_serial_and_fallbacks(self, mock_backend):
        atoms1, atoms2 = h2_atoms(), h2_atoms(0.95)

        calc_batch = CountingBatchCalculator()
        calc_serial = CountingBatchCalculator(supports_batch=False)
        path_b = [atoms1.copy(), atoms2.copy()]
        path_s = [atoms1.copy(), atoms2.copy()]
        for a in path_b:
            a.calc = calc_batch
        for a in path_s:
            a.calc = calc_serial

        e_b, f_b, ok_b = StrategyUtils.calculate_batch_energies_forces(path_b, calc_batch, True)
        e_s, f_s, ok_s = StrategyUtils.calculate_batch_energies_forces(path_s, calc_serial, False)
        assert ok_b is True and ok_s is False
        assert (calc_batch.batch_calls, calc_batch.single_calls) == (1, 0)
        assert (calc_serial.batch_calls, calc_serial.single_calls) == (0, 2)
        assert e_b == pytest.approx(e_s, abs=1e-12, rel=0.0)
        for fb, fs in zip(f_b, f_s, strict=True):
            np.testing.assert_allclose(fb, fs, atol=1e-12, rtol=0.0)

        # Fallback scenarios match exact serial values
        atoms1.calc = mock_backend
        atoms2.calc = mock_backend
        expected_e = [float(atoms1.get_potential_energy()), float(atoms2.get_potential_energy())]
        expected_f = [atoms1.get_forces().copy(), atoms2.get_forces().copy()]

        class _PartialResults:
            def __iter__(self):
                yield {"energy": 999.0, "forces": np.full((2, 3), 999.0)}
                raise RuntimeError("mid-batch failure")

        for calc, use_batch in (
            (MagicMock(calculate_batch=MagicMock(side_effect=RuntimeError("boom"))), True),
            (MagicMock(calculate_batch=MagicMock(return_value=_PartialResults())), True),
            (
                MagicMock(
                    calculate_batch=MagicMock(
                        return_value=[{"energy": 999.0, "forces": np.zeros((2, 3))}]
                    )
                ),
                True,
            ),
            (MagicMock(), False),
        ):
            energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
                [atoms1, atoms2], calc, use_batch
            )
            assert batch_ok is False and energies == pytest.approx(expected_e, abs=1e-12)
            for got_f, exp_f in zip(forces_list, expected_f, strict=True):
                np.testing.assert_allclose(got_f, exp_f, atol=1e-12)

    def test_calculate_batch_energies_forces_serial_calls_forces_before_energy(self):
        call_order: list[str] = []

        class _OrderAtoms(Atoms):
            def get_forces(self, *args, **kwargs):
                call_order.append("forces")
                return np.zeros((len(self), 3))

            def get_potential_energy(self, *args, **kwargs):
                call_order.append("energy")
                return -1.0

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            [_OrderAtoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])], None, False
        )
        assert batch_ok is False and energies == [-1.0] and len(forces_list) == 1
        assert call_order == ["forces", "energy"]


def test_kwargs_policy_direct_unit_coverage() -> None:
    raw = {
        "verbose": 0,
        "imag_threshold": 35.0,
        "local_optimizer_name": "lbfgs",
        "calculate_frequencies": True,
        "record_history": False,
    }
    expected = {"verbose": 0, "imag_threshold": 35.0, "local_optimizer_name": "lbfgs"}
    assert pick_pass_through_kwargs({**raw, "extra_key": 99}, IRC_RUN_KEYS) == expected
    assert pick_pass_through_kwargs(
        {"filter_redundant": True, "calculate_frequencies": True, "extra_key": 99}, NEB_FILTER_KEYS
    ) == {"filter_redundant": True}
    reject_unknown_kwargs(raw, IRC_RUN_KEYS, context="path:irc")
    assert take_allowed_kwargs(raw, IRC_RUN_KEYS, context="path:irc") == expected
    with pytest.raises(TypeError, match="Unknown keyword arguments for path:irc"):
        take_allowed_kwargs({**raw, "unexpected_flag": True}, IRC_RUN_KEYS, context="path:irc")
    with pytest.raises(TypeError, match="calculate_frequencies"):
        reject_unknown_kwargs(raw, NEB_FILTER_KEYS, context="strict", ignore=frozenset())


def test_reject_unknown_kwargs_warns_on_nondefault_injected_keys(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropped Explorer-injected feature flags emit a warning; default verbose=1 does not (#3)."""
    import logging

    from famex.core.explorer import Explorer

    monkeypatch.setattr(logging.getLogger("famex"), "propagate", True)
    with caplog.at_level("WARNING", logger="famex.strategies.kwargs_policy"):
        reject_unknown_kwargs(
            {"calculate_frequencies": True, "record_history": False, "verbose": 1},
            NEB_FILTER_KEYS,
            context="path:interpolate",
        )
    assert "calculate_frequencies=True" in caplog.text
    assert "record_history" not in caplog.text
    assert "verbose" not in caplog.text

    # Default Explorer(verbose=1) on path:interpolate warns only on explicit non-default local_optimizer
    capsys.readouterr()
    Explorer(
        [h2_atoms(0.74), h2_atoms(1.2)],
        backend="mock",
        target="path",
        strategy="interpolate",
        local_optimizer="bfgs",
    ).run(npoints=3)
    err = capsys.readouterr().err
    assert "Ignoring unsupported option local_optimizer_name='bfgs'" in err
    assert "Ignoring unsupported option verbose=" not in err


def test_refine_ts_guess_multi_candidate_ranking_and_freq_stripping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-candidate refine_ts_guess_workflow ranks distinct candidates, forces freqs, and strips them (#57)."""
    c1, c2 = h2_atoms(0.8), h2_atoms(1.2)
    strategy = MagicMock(explorer=MagicMock(cleanup_frequencies=False, ts_kwargs={}), profiler=None)
    strategy.prepare_result.side_effect = lambda atoms, **kw: {"optimized_atoms": atoms, **kw}
    strategy._merge_profiler_results.side_effect = lambda res: res

    seen_calls: list[dict[str, object]] = []

    class _FakeLocalTS:
        def __init__(self, explorer, profiler=None):
            pass

        def run(self, atoms_list, **kwargs):
            seen_calls.append(dict(kwargs))
            atom = atoms_list[0]
            if len(seen_calls) == 1:
                return {
                    "optimized_atoms": atom,
                    "steps_taken": 3,
                    "converged": True,
                    "frequency_analysis": {"is_ts": False, "n_imaginary_frequencies": 0},
                    "is_ts": False,
                    "n_imaginary_frequencies": 0,
                }
            return {
                "optimized_atoms": atom,
                "steps_taken": 4,
                "converged": True,
                "frequency_analysis": {
                    "is_ts": True,
                    "n_imaginary_frequencies": 1,
                    "ts_analysis": {"is_transition_state": True, "n_imaginary_frequencies": 1},
                },
                "is_ts": True,
                "n_imaginary_frequencies": 1,
            }

    monkeypatch.setattr(local_mod, "LocalTSStrategy", _FakeLocalTS)
    res = refine_ts_guess_workflow(
        strategy,
        [c1, c2],
        fmax=0.05,
        steps=10,
        local_optimizer_name="rfo",
        calculate_frequencies=False,
        validate_ts=False,
        require_ts=False,
        max_candidates=2,
        ts_run_kwargs={},
    )
    assert len(seen_calls) == 2
    assert all(call["calculate_frequencies"] is True for call in seen_calls)
    assert res["optimized_atoms"] is c2
    assert res["steps_taken"] == 7
    assert "frequency_analysis" not in res and "is_ts" not in res

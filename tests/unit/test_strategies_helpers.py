"""Unit tests for famex.strategies.helpers and kwargs_policy."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.core.explorer import Explorer
from famex.optimizers.ase_wrappers import VerboseOptimizerWrapper
from famex.optimizers.batched_opt import BatchedMLIPEvaluator
from famex.optimizers.constants import canonicalize_optimizer_name
from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase
from famex.strategies import helpers as helpers_mod
from famex.strategies import local as local_mod
from famex.strategies.helpers import (
    TSRunSetup,
    create_local_optimizer,
    finalize_ts_frequency_result,
    get_convergence_status,
    get_step_count,
    run_ts_refinement,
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
from famex.strategies.local import (
    LocalOptimizationConfig,
    build_optimizer_kwargs,
    run_local_optimization_common,
)
from tests.helpers import CountingBatchCalculator, QuadraticCalculator, h2_atoms


def _ts_setup() -> TSRunSetup:
    return TSRunSetup(
        fmax=0.05,
        steps=10,
        refinement_steps=10,
        refinement_fmax=0.05,
        local_optimizer_name="rfo",
        record_history=False,
        run_extra={},
    )


def _install_fake_local_ts(monkeypatch: pytest.MonkeyPatch, run_fn) -> MagicMock:
    strategy = MagicMock(explorer=MagicMock(cleanup_frequencies=False, ts_kwargs={}), profiler=None)
    strategy.prepare_result.side_effect = lambda atoms, **kw: {"optimized_atoms": atoms, **kw}
    strategy._merge_profiler_results.side_effect = lambda res: res

    class _FakeLocalTS:
        def __init__(self, explorer, profiler=None):
            pass

        def run(self, atoms_list, **kwargs):
            return run_fn(atoms_list, kwargs)

    monkeypatch.setattr(local_mod, "LocalTSStrategy", _FakeLocalTS)
    return strategy


class TestValidateTSStructure:
    @pytest.mark.parametrize(
        ("kind", "k", "expect_ts", "expect_n_imag"),
        [("ts", -4.0, True, 1), ("min", 4.0, False, 0), ("multi", -4.0, False, 3)],
    )
    def test_validate_ts_structure_valid_minima_and_multi_saddle(
        self, h2_equilibrium_molecule, water_c2v, kind, k, expect_ts, expect_n_imag
    ):
        atoms = (
            Atoms("H2", positions=[[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]])
            if kind == "ts"
            else (h2_equilibrium_molecule if kind == "min" else water_c2v).copy()
        )
        atoms.calc = QuadraticCalculator(k=k)
        res = validate_ts_structure(
            atoms,
            Explorer(atoms, backend="mock", target="ts", strategy="local"),
            threshold=50.0,
        )
        assert res["is_transition_state"] is expect_ts
        assert res["n_imaginary_frequencies"] == expect_n_imag
        if expect_ts:
            assert res["imaginary_frequencies"][0] < -50.0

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
        assert calls
        assert calls[0] is True
        assert atoms.calc is None

        result, freq = validate_ts_structure(atoms, explorer, threshold=50.0, return_hessian=True)
        assert isinstance(result, dict)
        assert isinstance(freq, FrequencyAnalysis)
        assert freq._hessian is not None
        assert freq._hessian.shape == (9, 9)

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
            ("uma", "LBFGS", False),
            ("uma", "bfgs", False),
            ("uma", "fire", False),
            ("uma", "newton-cg", False),
            ("uma", "NEWTON-CG", False),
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


class TestCreateLocalOptimizer:
    @pytest.mark.parametrize(
        ("optimizer_name", "target", "expected_cls", "expected_detail"),
        [
            ("sella", "minima", VerboseOptimizerWrapper, "Sella"),
            ("SELLA", "minima", VerboseOptimizerWrapper, "Sella"),
            ("sella-analytical", "minima", VerboseOptimizerWrapper, "Sella"),
            ("lbfgs", "minima", VerboseOptimizerWrapper, "LBFGS"),
            ("LBFGS", "minima", VerboseOptimizerWrapper, "LBFGS"),
            ("bfgs", "minima", VerboseOptimizerWrapper, "BFGS"),
            ("fire", "minima", VerboseOptimizerWrapper, "FIRE"),
            ("", "minima", VerboseOptimizerWrapper, "LBFGS"),
            (None, "minima", VerboseOptimizerWrapper, "LBFGS"),
            ("trust-krylov", "minima", HessianOptimizerBase, "trust-krylov"),
            ("Trust-Krylov", "ts", HessianOptimizerBase, "trust-krylov"),
            ("rfo", "ts", HessianOptimizerBase, "rfo"),
            ("", "ts", HessianOptimizerBase, "rfo"),
            ("trust-ncg", "minima", HessianOptimizerBase, "trust-ncg"),
            ("trust-exact", "ts", HessianOptimizerBase, "trust-exact"),
            ("newton-cg", "minima", HessianOptimizerBase, "Newton-CG"),
        ],
    )
    def test_create_optimizer_variants(self, optimizer_name, target, expected_cls, expected_detail):
        atoms = h2_atoms()
        atoms.calc = QuadraticCalculator()
        opt = create_local_optimizer(optimizer_name, atoms, target=target, verbose=0)  # type: ignore[arg-type]
        assert isinstance(opt, expected_cls)
        if expected_cls is VerboseOptimizerWrapper:
            assert type(opt.wrapped_optimizer).__name__ == expected_detail
        else:
            assert opt.method == expected_detail
            assert opt.ts_search is (target == "ts")

    @pytest.mark.parametrize("bad_name", ["unknown_optimizer", "l-bfgs", "rfo-ts"])
    def test_unknown_optimizer_raises(self, bad_name):
        atoms = h2_atoms()
        atoms.calc = QuadraticCalculator()
        with pytest.raises(ValueError, match="Unknown optimizer name"):
            create_local_optimizer(bad_name, atoms, verbose=0)

    def test_canonicalize_optimizer_name_whitespace_default(self):
        assert (
            canonicalize_optimizer_name("   ", target="minima", default="trust-krylov")
            == "trust-krylov"
        )


class TestOptimizerKwargsAndFinalization:
    def test_initial_hessian_and_cleanup_key_stripping(self):
        cfg = {
            "cleanup_frequency_optimizer": "rfo",
            "cleanup_frequency_max_attempts": 4,
            "cleanup_frequency_steps": 50,
            "require_ts": True,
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
            for target in ("minima", "ts"):
                kw = build_optimizer_kwargs(unsupported, explorer, target=target)  # type: ignore[arg-type]
                assert "initial_hessian" not in kw
                assert "cleanup_frequency_optimizer" not in kw
                assert kw["maxstep"] == 0.1
                if target == "ts":
                    assert "require_ts" not in kw

        explorer.ts_kwargs["ts_search"] = False
        explorer.optimizer_kwargs["ts_search"] = True
        for supported in ("rfo", "trust-krylov", "trust-ncg", "trust-exact"):
            kw_ts = build_optimizer_kwargs(supported, explorer, target="ts")
            assert "initial_hessian" in kw_ts
            assert "require_ts" not in kw_ts
            assert (
                ("ts_search" not in kw_ts) if supported == "rfo" else (kw_ts["ts_search"] is True)
            )
        for supported in ("trust-krylov", "trust-ncg", "trust-exact", "newton-cg"):
            kw_min = build_optimizer_kwargs(supported, explorer, target="minima")
            assert "initial_hessian" in kw_min
            assert kw_min["ts_search"] is False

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
        assert returned is None
        assert "ts_validation" in result
        assert "frequency_analysis" not in result

        # require_ts sets free_energy_correction
        exp_mock = MagicMock()
        exp_mock.calculate_frequencies.return_value = {
            "is_ts": True,
            "n_imaginary_frequencies": 1,
            "thermodynamic_properties": {"free_energy_correction": 0.42},
        }
        res_req: dict = {}
        finalize_ts_frequency_result(res_req, atoms, exp_mock, require_ts=True)
        assert res_req["is_ts"] is True
        assert res_req["free_energy_correction"] == pytest.approx(0.42)

        # ts_result merging preserves frequency_cleanup and frequency fields
        merged: dict = {}
        cleanup_summary = {"skipped": False, "is_clean": True, "attempts": [{"attempt": 1}]}
        finalize_ts_frequency_result(
            merged,
            None,
            None,
            ts_result={
                "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
                "is_ts": True,
                "free_energy_correction": 0.25,
                "frequency_cleanup": cleanup_summary,
            },
        )
        assert merged["frequency_cleanup"] is cleanup_summary
        assert merged["free_energy_correction"] == 0.25
        assert merged["is_ts"] is True

        # Regression: build_optimizer_kwargs("default", target="ts") resolves TS defaults (rfo).
        from types import SimpleNamespace

        from famex.strategies.local import build_optimizer_kwargs

        ts_default_kw = build_optimizer_kwargs(
            "default", SimpleNamespace(ts_kwargs={"trust_radius": 0.15}), target="ts"
        )
        assert ts_default_kw["trust_radius"] == pytest.approx(0.15)
        assert ts_default_kw["hessian_method"] == "auto"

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

        def _fake_create_opt(_name, _a, **_kw):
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
            patch("famex.strategies.local.create_local_optimizer", side_effect=_fake_create_opt),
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

        assert attach_needs_hessian == [True]
        assert events == ["cleanup"]
        assert result["converged"] is True
        strategy.profiler.increment_call.assert_not_called()

    def test_run_ts_refinement_reuses_frequencies_without_extra_validation(self, monkeypatch):
        ts_guess = h2_atoms(0.9)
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
        strategy = _install_fake_local_ts(
            monkeypatch,
            lambda _a, kw: (
                seen_explorer_h.append(bool(kw.get("include_explorer_hessian", True))),
                fake_ts,
            )[1],
        )
        monkeypatch.setattr(
            helpers_mod,
            "validate_ts_structure",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not run")),
        )
        setup = _ts_setup()
        result = run_ts_refinement(
            strategy, setup, ts_guess, calculate_frequencies=True, validate_ts=True
        )
        assert result["ts_validation"]["is_transition_state"] is True
        fake_ts["frequency_analysis"]["ts_analysis"]["n_imaginary_frequencies"] = 0
        fake_ts["frequency_analysis"]["is_ts"] = False
        run_ts_refinement(
            strategy,
            setup,
            [ts_guess, ts_guess],
            calculate_frequencies=False,
            validate_ts=False,
            require_ts=False,
            max_candidates=2,
        )
        assert seen_explorer_h == [False, False, False]

    def test_run_ts_refinement_multi_candidate_ranking_and_freq_stripping(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Multi-candidate run_ts_refinement ranks distinct candidates, forces freqs, and strips them (#57)."""
        c1, c2 = h2_atoms(0.8), h2_atoms(1.2)
        seen_calls: list[dict[str, object]] = []

        def _run_cand(atoms_list, kw):
            seen_calls.append(dict(kw))
            is_ts = len(seen_calls) > 1
            freq: dict[str, object] = {"is_ts": is_ts, "n_imaginary_frequencies": int(is_ts)}
            if is_ts:
                freq["ts_analysis"] = {"is_transition_state": True, "n_imaginary_frequencies": 1}
            return {
                "optimized_atoms": atoms_list[0],
                "steps_taken": 3 if not is_ts else 4,
                "converged": True,
                "frequency_analysis": freq,
                "is_ts": is_ts,
                "n_imaginary_frequencies": int(is_ts),
            }

        strategy = _install_fake_local_ts(monkeypatch, _run_cand)
        res = run_ts_refinement(
            strategy,
            _ts_setup(),
            [c1, c2],
            calculate_frequencies=False,
            validate_ts=False,
            require_ts=False,
            max_candidates=2,
        )
        assert len(seen_calls) == 2
        assert all(call["calculate_frequencies"] is True for call in seen_calls)
        assert res["optimized_atoms"] is c2
        assert res["steps_taken"] == 7
        assert "frequency_analysis" not in res
        assert "is_ts" not in res


class TestStepConvergenceAndBatchEvaluator:
    def test_step_count_and_convergence_helpers(self):
        assert get_step_count(MagicMock(spec=["nsteps"], nsteps=5)) == 5
        res_f = get_step_count(MagicMock(spec=["nsteps"], nsteps=5.0))
        assert res_f == 5
        assert type(res_f) is int
        assert get_step_count(MagicMock(get_number_of_steps=MagicMock(return_value=10))) == 10
        assert get_step_count(MagicMock(spec=[])) is None

        assert get_convergence_status(MagicMock(converged=MagicMock(return_value=True))) is True
        assert get_convergence_status(MagicMock(converged=True)) is True
        assert get_convergence_status(MagicMock(spec=[])) is False

    def test_batched_evaluator_matches_serial_and_fallbacks(self, mock_backend):
        atoms1, atoms2 = h2_atoms(), h2_atoms(0.95)
        calc_batch, calc_serial = (
            CountingBatchCalculator(),
            CountingBatchCalculator(supports_batch=False),
        )
        path_b, path_s = [atoms1.copy(), atoms2.copy()], [atoms1.copy(), atoms2.copy()]
        for a in path_b:
            a.calc = calc_batch
        for a in path_s:
            a.calc = calc_serial

        ev_b = BatchedMLIPEvaluator(calc_batch, allow_batch=True)
        ev_s = BatchedMLIPEvaluator(calc_serial, allow_batch=False)
        e_b, f_b = ev_b.evaluate_strict(path_b)
        e_s, f_s = ev_s.evaluate_strict(path_s)
        assert ev_b.supports_batch is True
        assert ev_s.supports_batch is False
        assert (calc_batch.batch_calls, calc_batch.single_calls) == (1, 0)
        assert (calc_serial.batch_calls, calc_serial.single_calls) == (0, 2)
        assert e_b == pytest.approx(e_s, abs=1e-12, rel=0.0)
        for fb, fs in zip(f_b, f_s, strict=True):
            np.testing.assert_allclose(fb, fs, atol=1e-12, rtol=0.0)

        atoms1.calc = atoms2.calc = mock_backend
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
            ev = BatchedMLIPEvaluator(calc, allow_batch=use_batch)
            energies, forces_list = ev.evaluate_strict([atoms1, atoms2])
            assert ev.supports_batch is False
            assert energies == pytest.approx(expected_e, abs=1e-12)
            for got_f, exp_f in zip(forces_list, expected_f, strict=True):
                np.testing.assert_allclose(got_f, exp_f, atol=1e-12)

    def test_batched_evaluator_serial_calls_forces_before_energy(self):
        call_order: list[str] = []

        class _OrderAtoms(Atoms):
            def get_forces(self, *args, **kwargs):
                call_order.append("forces")
                return np.zeros((len(self), 3))

            def get_potential_energy(self, *args, **kwargs):
                call_order.append("energy")
                return -1.0

        ev = BatchedMLIPEvaluator(None, allow_batch=False)
        energies, forces_list = ev.evaluate_strict(
            [_OrderAtoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])]
        )
        assert ev.supports_batch is False
        assert energies == [-1.0]
        assert len(forces_list) == 1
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

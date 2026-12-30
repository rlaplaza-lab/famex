"""Tests for post-optimization frequency cleanup."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths

import famex.strategies.frequency_cleanup as fc_mod
from famex.core.explorer import Explorer
from famex.strategies.frequency_cleanup import (
    _apply_perturbation,
    _perturb_along_modes,
    _perturb_random,
    _resolve_cleanup_settings,
    _select_modes_to_follow,
    default_cleanup_optimizer_name,
    relevant_imaginary_count,
    run_frequency_cleanup,
    stationary_point_is_clean,
    target_imaginary_count,
)
from famex.strategies.helpers import attach_step_recorder, build_optimizer_kwargs
from tests.helpers import CHDoubleWellCalculator, QuadraticCalculator, h2_atoms


def _minima_freq(n_imag: int, *, mode: list[list[float]] | None = None) -> dict[str, Any]:
    res: dict[str, Any] = {
        "is_minimum": n_imag == 0,
        "minima_analysis": {"n_significant_imaginary_frequencies": n_imag},
    }
    if mode is not None:
        res["frequencies"] = [-250.0 if n_imag else 250.0]
        res["normal_modes"] = mode
    return res


def _run_mock_cleanup(
    atoms: Atoms,
    freq_results: list[dict[str, Any]],
    *,
    opt_factory: Callable[..., Any] | None = None,
    max_attempts: int = 2,
    cleanup_steps: int = 2,
    prepare_kwargs: Callable[[str, Any], dict[str, Any]] | None = None,
    record_history: bool = False,
    trajectory_out: list[Atoms] | None = None,
) -> tuple[Atoms, dict[str, Any], int, dict[str, Any], MagicMock]:
    explorer = MagicMock()
    explorer.optimizer_kwargs = {}
    explorer.ts_kwargs = {
        "cleanup_frequency_max_attempts": max_attempts,
        "cleanup_frequency_steps": cleanup_steps,
    }
    if len(freq_results) == 1:
        explorer.calculate_frequencies.return_value = freq_results[0]
    else:
        explorer.calculate_frequencies.side_effect = list(freq_results)

    if opt_factory is None:
        mock_opt_cls = MagicMock()
        mock_opt_cls.return_value.run.return_value = True
        mock_opt_cls.return_value.get_number_of_steps.return_value = cleanup_steps
        factory: Any = mock_opt_cls
    else:
        factory = opt_factory

    with patch(
        "famex.strategies.frequency_cleanup.get_local_optimizer_class",
        return_value=factory,
    ):
        res_atoms, freq_res, steps, summary = run_frequency_cleanup(
            atoms,
            explorer,
            target="minima",
            fmax=0.05,
            temperature=298.15,
            verbose=0,
            prepare_optimizer_kwargs=prepare_kwargs or (lambda _n, _e: {}),
            record_history=record_history,
            trajectory_out=trajectory_out,
        )
    return res_atoms, freq_res, steps, summary, explorer


class TestFrequencyCleanupHelpers:
    def test_defaults_predicates_and_kwargs(self):
        assert default_cleanup_optimizer_name("minima") == "trust-krylov"
        assert default_cleanup_optimizer_name("ts") == "rfo"
        assert target_imaginary_count("minima") == 0 and target_imaginary_count("ts") == 1
        assert stationary_point_is_clean({"is_minimum": True}, "minima")
        assert not stationary_point_is_clean({"is_minimum": False}, "minima")
        assert stationary_point_is_clean({"is_ts": True}, "ts")
        assert not stationary_point_is_clean({"is_ts": False}, "ts")
        assert relevant_imaginary_count(_minima_freq(2), "minima") == 2
        assert relevant_imaginary_count({"ts_analysis": {"n_imaginary_frequencies": 1}}, "ts") == 1

        exp = MagicMock(
            optimizer_kwargs={"cleanup_frequency_max_attempts": 5, "cleanup_frequency_steps": 50},
            ts_kwargs={
                "cleanup_frequency_max_attempts": 1,
                "cleanup_frequency_steps": 2,
                "cleanup_frequency_optimizer": "bfgs",
            },
            force_finite_diff_hessian=False,
        )
        assert _resolve_cleanup_settings(exp, "minima") == ("bfgs", 5, 50)
        exp.ts_kwargs = {}
        exp.optimizer_kwargs = {
            "cleanup_frequency_optimizer": "rfo",
            "cleanup_frequency_max_attempts": 5,
            "cleanup_frequency_steps": 42,
        }
        assert _resolve_cleanup_settings(exp, "ts") == ("rfo", 5, 42)

        exp.optimizer_kwargs = {}
        kwargs = build_optimizer_kwargs("trust-krylov", exp, target="minima")
        assert (
            kwargs["hessian_method"],
            kwargs["hessian_update_freq"],
            kwargs["use_bfgs_update"],
            kwargs["trust_radius"],
            kwargs["max_trust_radius"],
        ) == ("auto", 1, False, 0.1, 0.3)

    @pytest.mark.parametrize(
        ("frequencies", "target", "expected"),
        [
            ([-200.0, -120.0, 300.0, 450.0], "minima", [0, 1]),
            ([100.0, 200.0, 300.0], "minima", []),
            ([-500.0, -150.0, 300.0], "ts", [1]),
            ([-400.0, -30.0, 300.0], "ts", [1]),
            ([-30.0, 300.0, 400.0], "ts", [0]),
            ([5.0, 25.0, 200.0], "ts", [1]),
            ([3.0, 8.0], "ts", [0]),
            ([80.0, 400.0, 250.0], "ts", [0]),
            ([-300.0, 200.0, 400.0], "ts", []),
        ],
    )
    def test_select_modes_to_follow(self, frequencies, target, expected):
        assert _select_modes_to_follow(np.array(frequencies), target) == expected

    def test_ts_moderate_negative_prevents_clean_classification(self):
        """TS with [-400, -30] is not clean and counts both negative modes (#5)."""
        ts_dirty = {
            "is_ts": True,
            "ts_analysis": {"n_imaginary_frequencies": 1, "n_moderate_negative_frequencies": 1},
        }
        assert relevant_imaginary_count(ts_dirty, "ts") == 2
        assert stationary_point_is_clean(ts_dirty, "ts") is False
        ts_clean = {
            "is_ts": True,
            "ts_analysis": {"n_imaginary_frequencies": 1, "n_moderate_negative_frequencies": 0},
        }
        assert relevant_imaginary_count(ts_clean, "ts") == 1
        assert stationary_point_is_clean(ts_clean, "ts") is True


class TestPerturbations:
    def test_perturb_along_modes_full_subset_unmapped_and_clean_ts(self):
        atoms = h2_atoms(axis="z")
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0]).reshape(6, 1).tolist()
        start = atoms.positions.copy()
        assert _perturb_along_modes(
            atoms,
            {"frequencies": [-250.0], "normal_modes": mode},
            "minima",
            0.1,
            np.random.default_rng(0),
        )
        assert not np.allclose(atoms.positions, start)

        # Subset indices
        h3 = Atoms("H3", positions=[[0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
        start_h3 = h3.positions.copy()
        assert _perturb_along_modes(
            h3,
            {"frequencies": [-250.0], "normal_modes": [[0.0], [0.0], [1.0]], "indices": [1]},
            "minima",
            0.1,
            np.random.default_rng(0),
        )
        assert np.allclose(h3.positions[0], start_h3[0]) and not np.allclose(
            h3.positions[1], start_h3[1]
        )

        # Unmapped subset & clean TS return False
        assert not _perturb_along_modes(
            h2_atoms(axis="z"),
            {"frequencies": [-250.0], "normal_modes": [[0.0], [0.0], [1.0]], "indices": [0, 1]},
            "minima",
            0.1,
            np.random.default_rng(0),
        )
        assert not _perturb_along_modes(
            h2_atoms(axis="z"),
            {"frequencies": [-300.0], "normal_modes": np.eye(6)[:, :1].tolist()},
            "ts",
            0.1,
            np.random.default_rng(0),
        )

    def test_perturbations_respect_fixed_atoms_and_holonomic_bond_lengths(self):
        # FixAtoms: both random and mode perturbations freeze atom 0
        for kind in ("random", "mode"):
            atoms = h2_atoms(axis="z")
            atoms.set_constraint(FixAtoms(indices=[0]))
            start = atoms.positions.copy()
            if kind == "random":
                _perturb_random(atoms, amplitude=0.2, rng=np.random.default_rng(1))
            else:
                mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0]).reshape(6, 1).tolist()
                assert _perturb_along_modes(
                    atoms,
                    {"frequencies": [-250.0], "normal_modes": mode},
                    "minima",
                    0.1,
                    np.random.default_rng(0),
                )
            assert np.allclose(atoms.positions[0], start[0]) and not np.allclose(
                atoms.positions[1], start[1]
            )

        # Mode localized purely on fixed atom returns False and falls back to random kick on free atom
        atoms_fix = h2_atoms(axis="z")
        atoms_fix.set_constraint(FixAtoms(indices=[0]))
        fixed_mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).reshape(6, 1).tolist()
        freq_fixed = {"frequencies": [-250.0], "normal_modes": fixed_mode}
        assert not _perturb_along_modes(
            atoms_fix, freq_fixed, "minima", 0.1, np.random.default_rng(0)
        )
        start_fix = atoms_fix.positions.copy()
        assert (
            _apply_perturbation(atoms_fix, freq_fixed, "minima", 0.1, np.random.default_rng(0))
            == "random"
        )
        assert np.allclose(atoms_fix.positions[0], start_fix[0])
        assert not np.allclose(atoms_fix.positions[1], start_fix[1])

        # Real holonomic FixBondLengths constraint preserved exactly by ASE set_positions
        atoms_bond = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]])
        atoms_bond.set_constraint(FixBondLengths([(0, 1)]))
        initial_bond = float(atoms_bond.get_distance(0, 1))
        _perturb_random(atoms_bond, amplitude=0.25, rng=np.random.default_rng(2))
        assert float(atoms_bond.get_distance(0, 1)) == pytest.approx(initial_bond, abs=1e-12)

    def test_apply_perturbation_prefers_mode_then_random(self):
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0]).reshape(6, 1).tolist()
        assert (
            _apply_perturbation(
                h2_atoms(axis="z"),
                {"frequencies": [-250.0], "normal_modes": mode},
                "minima",
                0.1,
                np.random.default_rng(0),
            )
            == "mode"
        )
        assert (
            _apply_perturbation(
                h2_atoms(axis="z"),
                {"frequencies": [], "normal_modes": []},
                "minima",
                0.1,
                np.random.default_rng(0),
            )
            == "random"
        )


class TestRunFrequencyCleanup:
    def test_skips_when_already_clean(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator(k=0.01)
        _, freq_res, steps, summary, explorer = _run_mock_cleanup(atoms, [_minima_freq(0)])
        assert freq_res["is_minimum"] is True and steps == 0 and summary["skipped"] is True
        explorer.calculate_frequencies.assert_called_once()

    def test_runs_cleanup_and_perturbs_between_attempts(self, h2_equilibrium_molecule):
        # Single-attempt success
        atoms1 = h2_equilibrium_molecule.copy()
        atoms1.calc = QuadraticCalculator()
        res1, freq1, steps1, summary1, exp1 = _run_mock_cleanup(
            atoms1, [_minima_freq(1), _minima_freq(0)], max_attempts=1, cleanup_steps=2
        )
        assert res1 is atoms1 and steps1 == 2 and summary1["is_clean"] is True
        assert freq1["is_minimum"] is True and exp1.calculate_frequencies.call_count == 2

        # Multi-attempt with mode perturbation before attempt 2
        atoms2 = h2_equilibrium_molecule.copy()
        atoms2.calc = QuadraticCalculator()
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0]).reshape(6, 1).tolist()
        positions_before_2: list[np.ndarray] = []
        calls = {"n": 0}

        def _factory(target_atoms, **_kw):
            opt = MagicMock()
            opt.get_number_of_steps.return_value = 1

            def _run(*_a, **_k):
                calls["n"] += 1
                if calls["n"] == 2:
                    positions_before_2.append(target_atoms.positions.copy())
                return True

            opt.run.side_effect = _run
            return opt

        start = atoms2.positions.copy()
        _, _, _, summary2, _ = _run_mock_cleanup(
            atoms2,
            [_minima_freq(1, mode=mode), _minima_freq(1, mode=mode), _minima_freq(0, mode=mode)],
            opt_factory=_factory,
            max_attempts=2,
        )
        assert len(summary2["attempts"]) == 2
        assert summary2["attempts"][0]["perturbation"] is None
        assert summary2["attempts"][1]["perturbation"] == "mode"
        assert positions_before_2 and not np.allclose(positions_before_2[0], start)

    def test_skips_redundant_hessian_on_attempt_1_zero_steps_and_records_best_converged(
        self, h2_equilibrium_molecule
    ):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator()
        steps_seq = [0, 2]

        def _factory(_atoms, **_kw):
            opt = MagicMock()
            opt.run.return_value = True
            opt.get_number_of_steps.return_value = steps_seq.pop(0)
            opt.converged.return_value = True
            return opt

        _, freq_res, total_steps, summary, explorer = _run_mock_cleanup(
            atoms, [_minima_freq(1), _minima_freq(0)], opt_factory=_factory, max_attempts=2
        )
        assert explorer.calculate_frequencies.call_count == 2
        assert total_steps == 2 and freq_res["is_minimum"] is True and summary["is_clean"] is True

        # Single zero-step attempt keeps converged=True and is_clean=False
        atoms2 = h2_equilibrium_molecule.copy()
        atoms2.calc = QuadraticCalculator()
        steps_seq[:] = [0]
        _, _, _, summary_zero, _ = _run_mock_cleanup(
            atoms2, [_minima_freq(1)], opt_factory=_factory, max_attempts=1
        )
        assert summary_zero["is_clean"] is False and summary_zero["converged"] is True

    def test_keeps_best_attempt_drops_init_hessian_and_resets_before_retry(
        self, h2_equilibrium_molecule
    ):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator()
        seen_init_hess: list[bool] = []
        attempt1_pos: dict[str, np.ndarray] = {}
        call_idx = {"n": 0}

        def _factory(target_atoms, **kwargs):
            seen_init_hess.append("initial_hessian" in kwargs)
            opt = MagicMock()
            opt.get_number_of_steps.return_value = 1

            def _run(*_a, **_k):
                call_idx["n"] += 1
                pos = target_atoms.positions.copy()
                pos[1, 0] += 0.25 if call_idx["n"] == 1 else 0.75
                target_atoms.set_positions(pos)
                if call_idx["n"] == 1:
                    attempt1_pos["pos"] = pos.copy()
                return True

            opt.run.side_effect = _run
            return opt

        res_atoms, freq_res, _, summary, _ = _run_mock_cleanup(
            atoms,
            [_minima_freq(3), _minima_freq(1), _minima_freq(2)],
            opt_factory=_factory,
            max_attempts=2,
            prepare_kwargs=lambda _n, _e: {"initial_hessian": np.eye(6)},
        )
        assert res_atoms is atoms and seen_init_hess == [True, False]
        assert summary["final_imaginary_count"] == 1
        assert freq_res["minima_analysis"]["n_significant_imaginary_frequencies"] == 1
        np.testing.assert_allclose(atoms.positions, attempt1_pos["pos"])

        # Worsening attempt 1 resets to initial geometry before attempt 2 perturbation
        atoms2 = h2_equilibrium_molecule.copy()
        atoms2.calc = QuadraticCalculator(k=0.01)
        initial_pos = atoms2.positions.copy()
        retry_start: list[np.ndarray] = []
        call_idx2 = {"n": 0}

        def _factory2(target_atoms, **_kw):
            opt = MagicMock()
            opt.get_number_of_steps.return_value = 1
            opt.converged.return_value = True

            def _run(*_a, **_k):
                call_idx2["n"] += 1
                if call_idx2["n"] == 1:
                    target_atoms.set_positions(initial_pos + np.array([[0, 0, 0], [5.0, 0, 0]]))
                return True

            opt.run.side_effect = _run
            return opt

        with patch(
            "famex.strategies.frequency_cleanup._apply_perturbation",
            side_effect=lambda a, *_args: (retry_start.append(a.positions.copy()), "random")[1],
        ):
            _, _, _, summary2, _ = _run_mock_cleanup(
                atoms2,
                [_minima_freq(1), _minima_freq(3), _minima_freq(0)],
                opt_factory=_factory2,
                max_attempts=2,
            )
        assert summary2["is_clean"] is True and summary2["attempts"][1]["n_imaginary_before"] == 1
        np.testing.assert_allclose(retry_start[0], initial_pos)

    def test_step_recorder_monotonic_across_cleanup_attempts(self, h2_equilibrium_molecule):
        """Regression (Bug 1.4): step numbers in optimization_trajectory never reset across retries."""
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = QuadraticCalculator()
        traj: list[Atoms] = []

        class _ObservableOpt:
            def __init__(self, target_atoms: Atoms, **_kw: Any) -> None:
                self.atoms = target_atoms
                self._observers: list[Callable[[], None]] = []
                self.nsteps = 0

            def attach(self, fn: Callable[[], None]) -> None:
                self._observers.append(fn)

            def run(self, **_kw: Any) -> bool:
                for _ in range(2):
                    self.nsteps += 1
                    for obs in self._observers:
                        obs()
                return True

            def converged(self) -> bool:
                return True

        # Pre-seed 2 frames from initial optimization pass (steps 0, 1)
        init_opt = _ObservableOpt(atoms)
        attach_step_recorder(init_opt, atoms, traj)
        init_opt.run()

        _, _, _, summary, _ = _run_mock_cleanup(
            atoms,
            [_minima_freq(1), _minima_freq(1), _minima_freq(0)],
            opt_factory=_ObservableOpt,
            max_attempts=2,
            record_history=True,
            trajectory_out=traj,
        )
        assert summary["is_clean"] is True
        # 2 initial + 2 attempt1 + 2 attempt2 = 6 frames with strictly monotonic steps 0..5
        assert [frame.info["step"] for frame in traj] == [0, 1, 2, 3, 4, 5]


def test_frequency_cleanup_does_not_mark_unconverged_final_attempt_clean(monkeypatch) -> None:
    atoms = h2_atoms()
    calls = {"freq": 0}

    def _fake_calc_freq(**_kwargs):
        calls["freq"] += 1
        imag = calls["freq"] == 1
        return {
            "frequencies": np.array([-200.0 if imag else 400.0]),
            "normal_modes": np.array([[0.0], [0.0], [-0.5], [0.0], [0.0], [0.5]]),
            "is_minimum": not imag,
            "minima_analysis": {"n_significant_imaginary_frequencies": int(imag)},
        }

    class _UnconvergedOpt:
        def __init__(self, *_args, **_kwargs):
            self.nsteps = 5

        def run(self, fmax=0.05, steps=10):
            return False

        def converged(self):
            return False

    monkeypatch.setattr(fc_mod, "get_local_optimizer_class", lambda *_a, **_k: _UnconvergedOpt)
    explorer = SimpleNamespace(
        backend="mock",
        optimizer_kwargs={"cleanup_frequency_max_attempts": 1, "cleanup_frequency_steps": 5},
        ts_kwargs={},
        calculate_frequencies=_fake_calc_freq,
    )
    _, _, _, summary = run_frequency_cleanup(
        atoms,
        explorer,
        target="minima",
        fmax=0.05,
        temperature=298.15,
        verbose=0,
        prepare_optimizer_kwargs=lambda _n, _e: {},
    )
    assert summary["is_clean"] is False


def test_frequency_cleanup_perturbs_attempt_one_and_preserves_converged_candidate(
    monkeypatch: pytest.MonkeyPatch,
    h2_equilibrium_molecule: Atoms,
) -> None:
    """Perturb force-converged saddles on attempt 1, avoid stale Hessians, and preserve clean points."""
    saddle_atoms = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    calc = CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
    saddle_atoms.calc = calc

    explorer = Explorer(
        saddle_atoms,
        backend="mock",
        device="cpu",
        optimizer_kwargs={"cleanup_frequency_max_attempts": 1, "cleanup_frequency_steps": 40},
        symmetry=False,
        verbose=0,
    )
    monkeypatch.setattr(
        explorer,
        "_create_and_attach_calculator",
        lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
    )
    working = saddle_atoms.copy()
    working.calc = calc
    cleaned_atoms, freq_res, steps_taken, summary = run_frequency_cleanup(
        working,
        explorer,
        target="minima",
        fmax=0.01,
        temperature=298.15,
        verbose=0,
        prepare_optimizer_kwargs=lambda name, exp: build_optimizer_kwargs(
            name, exp, target="minima"
        ),
    )
    assert summary["skipped"] is False and len(summary["attempts"]) == 1
    assert summary["attempts"][0]["perturbation"] == "mode" and steps_taken > 0
    assert summary["is_clean"] is True and freq_res["is_minimum"] is True
    assert abs(float(cleaned_atoms.get_distance(0, 1)) - 1.5) == pytest.approx(0.5, abs=1e-2)

    # Unconverged 1-step attempt: no stale initial_hessian injected, input geometry preserved
    exp_short = Explorer(
        saddle_atoms,
        backend="mock",
        device="cpu",
        optimizer_kwargs={"cleanup_frequency_max_attempts": 1, "cleanup_frequency_steps": 1},
        symmetry=False,
        verbose=0,
    )
    exp_short.initial_hessian = 99.0 * np.eye(6, dtype=float)
    monkeypatch.setattr(
        exp_short,
        "_create_and_attach_calculator",
        lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
    )
    observed_kwargs: list[dict] = []
    orig_get_opt = fc_mod.get_local_optimizer_class

    def _spy_get_opt(opt_name: str):
        real_cls = orig_get_opt(opt_name)
        return lambda target_atoms, **kw: (
            observed_kwargs.append(dict(kw)),
            real_cls(target_atoms, **kw),
        )[1]

    monkeypatch.setattr(fc_mod, "get_local_optimizer_class", _spy_get_opt)
    w2 = saddle_atoms.copy()
    w2.calc = calc
    cleaned2, _, _, summary2 = run_frequency_cleanup(
        w2,
        exp_short,
        target="minima",
        fmax=1e-4,
        temperature=298.15,
        verbose=0,
        prepare_optimizer_kwargs=lambda name, exp: build_optimizer_kwargs(
            name, exp, target="minima"
        ),
    )
    assert len(observed_kwargs) == 1 and "initial_hessian" not in observed_kwargs[0]
    assert summary2["attempts"][0]["perturbation"] == "mode"
    np.testing.assert_allclose(cleaned2.get_positions(), saddle_atoms.get_positions(), atol=1e-12)

    # Default TS cleanup optimizer resolves to 'rfo' and skips when already clean
    duck = SimpleNamespace(
        optimizer_kwargs={"cleanup_frequency_optimizer": "default"},
        ts_kwargs={},
        calculate_frequencies=lambda **_kw: {
            "is_ts": True,
            "ts_analysis": {"n_imaginary_frequencies": 1},
            "frequencies": [-500.0, 1000.0],
        },
    )
    assert _resolve_cleanup_settings(duck, "ts")[0] == "rfo"
    from ase.constraints import FixInternals

    constrained_h2 = h2_equilibrium_molecule.copy()
    constrained_h2.set_constraint(FixInternals(bonds=[[0.74, [0, 1]]]))
    assert _resolve_cleanup_settings(duck, "ts", atoms=constrained_h2)[0] == "sella"
    assert _resolve_cleanup_settings(duck, "minima", atoms=constrained_h2)[0] == "sella"
    _, _, c_steps, c_summary = run_frequency_cleanup(
        h2_equilibrium_molecule.copy(),
        duck,
        target="ts",
        fmax=0.05,
        temperature=298.15,
        verbose=0,
        prepare_optimizer_kwargs=lambda _n, _e: {},
    )
    assert c_steps == 0 and c_summary["skipped"] is True

    # Regression: all-fixed atoms return False from _perturb_random and stop cleanup immediately.
    frozen = h2_equilibrium_molecule.copy()
    frozen.set_constraint(FixAtoms(indices=[0, 1]))
    assert _perturb_random(frozen, amplitude=0.1, rng=np.random.default_rng(0)) is False
    _, _, f_steps, f_summary, f_exp = _run_mock_cleanup(
        frozen, [_minima_freq(1), _minima_freq(1)], max_attempts=3, cleanup_steps=2
    )
    assert (
        f_steps == 2
        and len(f_summary["attempts"]) == 1
        and f_exp.calculate_frequencies.call_count == 2
    )

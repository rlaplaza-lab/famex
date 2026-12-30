"""Consolidated unit tests for local, path, NEB/CI-NEB, interpolation, and IRC strategies."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.core.explorer import Explorer
from famex.dock.rigid_dock import DockResult, RigidDockConfig
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper
from famex.strategies import local as local_mod
from famex.strategies.dock import DockMinimaStrategy
from famex.strategies.helpers import BatchBandEvaluator, can_use_batched_lbfgs
from famex.strategies.interpolate import (
    MultiStructureMinimaInterpolateStrategy,
    PathInterpolateStrategy,
)
from famex.strategies.irc import LocalIRCStrategy
from famex.strategies.local import LocalMinimaStrategy
from famex.strategies.neb import MultiStructureCINEBStrategy, MultiStructureNEBStrategy
from famex.utils.profiler import PerformanceProfiler
from tests.constants import (
    DEFAULT_STEPS,
    LOOSE_FMAX,
    QUICK_STEPS,
    QUICK_STEPS_EXTENDED,
    TIGHT_FMAX,
    VERY_LOOSE_FMAX,
)
from tests.helpers import (
    CHDoubleWellCalculator,
    CountingBatchCalculator,
    StandardTestAssertions,
    h2_atoms,
    probe_initial_energy,
    water_c2v_atoms,
)


def _stub_irc_transition_mode(monkeypatch, strategy: LocalIRCStrategy, n_atoms: int) -> None:
    mode = np.zeros(3 * n_atoms)
    mode[3] = 1.0
    hessian = np.eye(3 * n_atoms, dtype=np.float64)
    monkeypatch.setattr(
        strategy, "_get_transition_vector", lambda *_a, **_k: (mode, hessian, list(range(n_atoms)))
    )


class TestSingleStructureStrategies:
    def test_strategy_run_with_frequencies(self, water_molecule):
        explorer = Explorer(water_molecule, backend="mock")
        initial_energy = probe_initial_energy(explorer, water_molecule)
        result = LocalMinimaStrategy(explorer).run(
            [water_molecule],
            steps=15,
            fmax=LOOSE_FMAX,
            local_optimizer_name="BFGS",
            calculate_frequencies=True,
        )
        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=True, min_steps=1, initial_energy=initial_energy
        )
        assert {"frequency_analysis", "is_minimum", "free_energy_correction"} <= result.keys()
        StandardTestAssertions.assert_frequencies_valid(
            result["frequency_analysis"]["frequencies"], expected_count=3, expected_imaginary=0
        )
        assert np.isfinite(result["free_energy_correction"])


class TestMultiStructureStrategies:
    @pytest.mark.parametrize(
        ("strategy_class", "expected_name", "method"),
        [
            (MultiStructureNEBStrategy, "path:neb", "linear"),
            (MultiStructureNEBStrategy, "path:neb", "geodesic"),
            (MultiStructureNEBStrategy, "path:neb", "idpp"),
            (MultiStructureCINEBStrategy, "path:cineb", "geodesic"),
            (MultiStructureMinimaInterpolateStrategy, "minima:interpolate", "linear"),
            (PathInterpolateStrategy, "path:interpolate", "linear"),
            (PathInterpolateStrategy, "path:interpolate", "geodesic"),
            (PathInterpolateStrategy, "path:interpolate", "idpp"),
        ],
        ids=[
            "neb_linear",
            "neb_geodesic",
            "neb_idpp",
            "cineb_geodesic",
            "minima_interp_linear",
            "path_linear",
            "path_geodesic",
            "path_idpp",
        ],
    )
    def test_strategy_run_with_interpolation_methods(
        self, reactant_product_pair, strategy_class, expected_name, method
    ):
        reactant, product = reactant_product_pair
        strategy = strategy_class(Explorer([reactant, product], backend="mock"))
        kwargs = (
            {"npoints": 5, "method": method}
            if strategy_class is PathInterpolateStrategy
            else {"npoints": 5, "method": method, "steps": QUICK_STEPS, "fmax": LOOSE_FMAX}
        )
        result = strategy.run([reactant, product], **kwargs)
        StandardTestAssertions.assert_optimization_result(
            result,
            expect_converged=(strategy_class is PathInterpolateStrategy),
            min_steps=(0 if strategy_class is PathInterpolateStrategy else 1),
        )
        assert result["strategy"] == expected_name
        opt_atoms = result["optimized_atoms"]
        assert isinstance(opt_atoms, list) and len(opt_atoms) == 5
        assert all(np.all(np.isfinite(img.get_positions())) for img in opt_atoms)
        if strategy_class is not MultiStructureMinimaInterpolateStrategy:
            np.testing.assert_allclose(opt_atoms[0].positions, reactant.positions, atol=1e-6)
            np.testing.assert_allclose(opt_atoms[-1].positions, product.positions, atol=1e-6)
        assert not np.allclose(opt_atoms[1].positions, opt_atoms[3].positions)

    @pytest.mark.parametrize(
        "strategy_class",
        [MultiStructureNEBStrategy, MultiStructureCINEBStrategy],
        ids=["neb", "cineb"],
    )
    def test_path_strategy_validation_filtering_and_attach_failure(
        self, reactant_product_pair, strategy_class
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        with pytest.raises(ValueError, match="at least 3 images"):
            strategy.run([reactant, product], npoints=2, steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        dup_path = [
            reactant.copy(),
            reactant.copy(),
            reactant.copy(),
            product.copy(),
            product.copy(),
        ]
        dup_path[1].positions += 0.05
        dup_path[2].positions = dup_path[1].positions.copy()
        dup_path[3].positions -= 0.05
        for img in dup_path:
            img.calc = explorer.calculator_manager.create_and_attach_calculator(img)

        with (
            patch(
                "famex.strategies.neb_optimizer.NEBOptimizer.optimize",
                return_value=(dup_path, True),
            ),
            patch.object(
                PathManager,
                "filter_redundant_structures",
                wraps=PathManager.filter_redundant_structures,
            ) as spy_filter,
        ):
            result = strategy.run(
                [reactant, product],
                npoints=5,
                steps=QUICK_STEPS,
                fmax=LOOSE_FMAX,
                rmsd_threshold=0.1,
                energy_threshold=0.01,
            )
        optimized = result["optimized_atoms"]
        assert isinstance(optimized, list) and len(optimized) < len(dup_path)
        assert np.allclose(optimized[0].positions, dup_path[0].positions)
        assert np.allclose(optimized[-1].positions, dup_path[-1].positions)
        spy_filter.assert_called_once()

        with (
            patch(
                "famex.io.path_manager.PathManager.attach_calculators", side_effect=lambda *_: None
            ),
            pytest.raises(RuntimeError, match="Failed to attach calculators"),
        ):
            strategy.run([reactant, product], npoints=5, steps=QUICK_STEPS, fmax=VERY_LOOSE_FMAX)


class TestLocalMinimaAndTSStrategies:
    def test_local_minima_optimizers_multi_and_constraints(self, h2_molecule, water_molecule):
        explorer_h2 = Explorer(h2_molecule, backend="mock")
        strat_h2 = LocalMinimaStrategy(explorer_h2)
        for optimizer in ("LBFGS", "BFGS"):
            init_pos = h2_molecule.get_positions().copy()
            initial_energy = probe_initial_energy(explorer_h2, h2_molecule)
            result = strat_h2.run(
                [h2_molecule],
                steps=QUICK_STEPS_EXTENDED,
                fmax=LOOSE_FMAX,
                local_optimizer_name=optimizer,
            )
            StandardTestAssertions.assert_optimization_result(
                result, expect_converged=False, min_steps=1, initial_energy=initial_energy
            )
            assert len(result["optimized_atoms"]) == len(h2_molecule)
            assert not np.allclose(result["optimized_atoms"].get_positions(), init_pos)

        res_multi = LocalMinimaStrategy(
            Explorer([water_molecule, water_molecule.copy()], backend="mock")
        ).run([water_molecule, water_molecule.copy()], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)
        assert len(res_multi["optimized_atoms"]) == 2 and len(res_multi["converged"]) == 2

        atoms_c = water_molecule.copy()
        pos0, pos1 = atoms_c.positions[0].copy(), atoms_c.positions[1].copy()
        res_c = LocalMinimaStrategy(Explorer(atoms_c, backend="mock", constraints="fix 0")).run(
            [atoms_c], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX
        )
        assert np.allclose(res_c["optimized_atoms"].positions[0], pos0)
        assert not np.allclose(res_c["optimized_atoms"].positions[1], pos1)

        res_unconv = LocalMinimaStrategy(Explorer(water_molecule, backend="mock")).run(
            [water_molecule], steps=QUICK_STEPS, fmax=TIGHT_FMAX
        )
        assert res_unconv["converged"] is False and res_unconv["steps_taken"] == QUICK_STEPS

    def test_local_minima_initial_hessian_cleanup_override_and_kwarg_rejection(
        self, water_molecule, monkeypatch
    ):
        initial = np.eye(len(water_molecule) * 3) * 2.5
        explorer = Explorer(water_molecule, backend="mock", initial_hessian=initial)
        captured: dict[str, object] = {}
        real_build = local_mod.build_optimizer_kwargs
        monkeypatch.setattr(
            local_mod,
            "build_optimizer_kwargs",
            lambda name, exp, **kw: captured.setdefault(
                "kwargs", dict(real_build(name, exp, **kw))
            ),
        )
        initial_energy = probe_initial_energy(explorer, water_molecule)
        result = LocalMinimaStrategy(explorer).run(
            [water_molecule],
            steps=DEFAULT_STEPS,
            fmax=LOOSE_FMAX,
            local_optimizer_name="trust-krylov",
        )
        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=True, min_steps=1, initial_energy=initial_energy
        )
        assert np.allclose(captured["kwargs"]["initial_hessian"], initial)  # type: ignore[index]

        with pytest.raises(TypeError, match="Unknown keyword arguments for minima:local"):
            LocalMinimaStrategy(explorer).run([water_molecule], steps=1, require_ts=True)

        # cleanup_frequencies=False overrides explorer.cleanup_frequencies=True
        seen_cleanup: dict[str, object] = {}
        monkeypatch.setattr(
            local_mod,
            "run_local_optimization_common",
            lambda _s, _a, cfg: (
                seen_cleanup.setdefault("cleanup", cfg.cleanup_frequencies),
                {"optimized_atoms": Atoms("H")},
            )[1],
        )
        mock_exp = MagicMock(cleanup_frequencies=True)
        LocalMinimaStrategy(mock_exp).run([Atoms("H")], cleanup_frequencies=False)
        assert seen_cleanup["cleanup"] is False


class TestMultiStructureInterpolateAndNEBOptions:
    def test_minima_interpolate_errors_kwargs_and_frequency_lists(
        self, reactant_product_pair, water_molecule
    ):
        reactant, product = reactant_product_pair
        strategy = MultiStructureMinimaInterpolateStrategy(
            Explorer([reactant, product], backend="mock")
        )
        with (
            patch.object(LocalMinimaStrategy, "run", side_effect=ValueError("Error")),
            pytest.raises(ValueError, match="Error"),
        ):
            strategy.run([reactant, product], npoints=3, steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        with pytest.raises(ValueError, match="at least 2"):
            strategy.run([water_molecule], npoints=5, steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        with pytest.raises(ValueError, match="at least 2"):
            PathInterpolateStrategy(Explorer(water_molecule, backend="mock")).run(
                [water_molecule], npoints=5
            )

        with pytest.raises(TypeError, match="Unknown keyword arguments for minima:interpolate"):
            strategy.run(
                [reactant, product], npoints=3, steps=QUICK_STEPS, fmax=LOOSE_FMAX, bad_kwarg=99
            )

        res = strategy.run(
            [reactant, product],
            npoints=3,
            steps=QUICK_STEPS,
            fmax=LOOSE_FMAX,
            method="linear",
            cleanup_frequencies=False,
            verbose=0,
            local_optimizer_name="lbfgs",
            calculate_frequencies=True,
        )
        assert len(res["optimized_atoms"]) == 3
        assert len(res["is_minimum"]) == 3 and len(res["free_energy_correction"]) == 3

    @pytest.mark.parametrize(
        ("opt_name", "record_history", "cleanup", "init_h", "add_constraint", "expected"),
        [
            ("lbfgs", False, False, None, False, True),
            ("default", False, False, None, False, True),
            ("bfgs", False, False, None, False, False),
            ("lbfgs", True, False, None, False, False),
            ("lbfgs", False, True, None, False, False),
            ("lbfgs", False, False, np.eye(9), False, True),
            ("lbfgs", False, False, None, True, False),
        ],
        ids=["lbfgs", "default", "bfgs", "history", "cleanup", "hessian", "constraint"],
    )
    def test_minima_interpolate_gates_batched_lbfgs(
        self,
        reactant_product_pair,
        opt_name,
        record_history,
        cleanup,
        init_h,
        add_constraint,
        expected,
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock", symmetry=False)
        path = [reactant.copy(), product.copy()]
        if add_constraint:
            path[0].set_constraint(FixAtoms(indices=[0]))
        assert (
            can_use_batched_lbfgs(
                explorer,
                path,
                local_optimizer_name=opt_name,
                record_history=record_history,
                cleanup_frequencies=cleanup,
                initial_hessian=init_h,
            )
            is expected
        )

    def test_batched_lbfgs_disabled_under_symmetry_and_band_evaluator_profiler(self, water_c2v):
        sym_explorer = Explorer([water_c2v.copy(), water_c2v.copy()], backend="mock", symmetry=True)
        assert sym_explorer.molecular_symmetry is not None
        assert sym_explorer.molecular_symmetry.should_project is True
        assert not can_use_batched_lbfgs(sym_explorer, [water_c2v.copy(), water_c2v.copy()])

        # Regression: BatchBandEvaluator.for_images unwraps per-endpoint ProfilerCalculatorWrapper.
        shared_calc = CountingBatchCalculator()
        prof = PerformanceProfiler(device="cpu")
        imgs = [water_c2v.copy(), water_c2v.copy(), water_c2v.copy()]
        imgs[0].calc = ProfilerCalculatorWrapper(shared_calc, prof)
        imgs[1].calc = shared_calc
        imgs[2].calc = ProfilerCalculatorWrapper(shared_calc, prof)
        ev = BatchBandEvaluator.for_images(imgs, profiler=prof)
        assert ev.supports_batch is True and isinstance(ev.calculator, ProfilerCalculatorWrapper)

    def test_neb_and_cineb_options(self, reactant_product_pair, water_molecule):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")

        with pytest.raises(ValueError, match="No atoms provided"):
            MultiStructureNEBStrategy(explorer).run([])

        res_no_climb = MultiStructureCINEBStrategy(explorer).run(
            [reactant, product], npoints=5, climb=False, steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX
        )
        StandardTestAssertions.assert_optimization_result(
            res_no_climb, expect_converged=False, min_steps=1
        )
        assert res_no_climb["climb"] is False and len(res_no_climb["optimized_atoms"]) == 5

        for cls, npts in ((MultiStructureNEBStrategy, 3), (MultiStructureCINEBStrategy, 5)):
            prof = PerformanceProfiler(device="cpu")
            res = cls(explorer, profiler=prof).run(
                [reactant, product],
                npoints=npts,
                spring_constant=10.0,
                steps=QUICK_STEPS,
                fmax=LOOSE_FMAX,
                filter_redundant=False,
            )
            StandardTestAssertions.assert_optimization_result(
                res,
                expect_converged=False,
                min_steps=1,
            )
            assert len(res["optimized_atoms"]) == npts
            calls = prof.get_summary()["calculator_calls"]
            assert calls["energy"] > 0 and calls["forces"] > 0 and calls["optimizer_steps"] >= 1


class TestLocalIRCStrategy:
    @pytest.mark.parametrize("direction", ["forward", "backward", "both"])
    def test_irc_directions(self, water_dissociation_ts_guess, direction, monkeypatch):
        atoms = water_dissociation_ts_guess.copy()
        strategy = LocalIRCStrategy(Explorer(atoms, backend="mock"))
        _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))

        result = strategy.run(
            [atoms],
            steps=QUICK_STEPS,
            step_size=0.1,
            fmax=LOOSE_FMAX,
            direction=direction,
            validate_ts=False,
        )
        assert result["strategy"] == "path:irc" and result["hessian_computed"] is True
        assert result["hessian"].shape == (3 * len(atoms), 3 * len(atoms))
        assert len(result["trajectory"]) > 0
        if direction in ("forward", "both"):
            assert len(result["forward_path"]) > 0
        if direction in ("backward", "both"):
            assert len(result["backward_path"]) > 0

    def test_irc_validation_unconverged_and_constraints(
        self, water_dissociation_ts_guess, h2_equilibrium_molecule, monkeypatch
    ):
        atoms = water_dissociation_ts_guess.copy()
        with pytest.raises(ValueError, match="single structure"):
            LocalIRCStrategy(Explorer([atoms, atoms.copy()], backend="mock")).run(
                [atoms, atoms.copy()], steps=QUICK_STEPS, step_size=0.1, fmax=LOOSE_FMAX
            )

        with pytest.raises(RuntimeError, match="imaginary mode"):
            LocalIRCStrategy(Explorer(h2_equilibrium_molecule.copy(), backend="mock")).run(
                [h2_equilibrium_molecule.copy()],
                steps=QUICK_STEPS,
                step_size=0.1,
                fmax=LOOSE_FMAX,
                validate_ts=False,
            )

        explorer = Explorer(atoms, backend="mock", constraints="harmonic_bond 0,1 k=10.0")
        strategy = LocalIRCStrategy(explorer)
        _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))

        attach_calls: list[bool] = []
        orig_attach = explorer._create_and_attach_calculator
        monkeypatch.setattr(
            explorer,
            "_create_and_attach_calculator",
            lambda target, needs_hessian=False, **kw: (
                attach_calls.append(bool(needs_hessian)),
                orig_attach(target, needs_hessian=needs_hessian, **kw),
            )[1],
        )
        result = strategy.run(
            [atoms], steps=2, step_size=0.01, fmax=1e-12, direction="both", validate_ts=False
        )
        assert result["converged"] is False and attach_calls and attach_calls[0] is True
        assert all(len(frame.constraints) == 1 for frame in result["trajectory"])

    def test_irc_honors_force_fd_and_passes_imag_threshold_to_modes(
        self, water_dissociation_ts_guess, monkeypatch
    ):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", force_finite_diff_hessian=True)
        strategy = LocalIRCStrategy(explorer)

        methods_seen: list[str] = []
        mode_thresholds: list[float | None] = []

        def _fake_req(self, method="auto", **_kw):
            methods_seen.append(method)
            self._hessian = np.eye(3 * len(atoms), dtype=np.float64)
            return self._hessian

        monkeypatch.setattr(FrequencyAnalysis, "require_hessian", _fake_req)
        monkeypatch.setattr(FrequencyAnalysis, "diagonalize_hessian", lambda self: None)
        monkeypatch.setattr(
            FrequencyAnalysis,
            "get_frequencies",
            lambda self, **_kw: np.array([-300.0] + [200.0] * (3 * len(atoms) - 1)),
        )
        monkeypatch.setattr(
            FrequencyAnalysis,
            "get_normal_modes",
            lambda self, imag_threshold=None: (
                mode_thresholds.append(imag_threshold),
                np.eye(3 * len(atoms), dtype=np.float64),
            )[1],
        )

        explorer._create_and_attach_calculator(atoms, needs_hessian=True)
        vec, _hess, _indices = strategy._get_transition_vector(atoms, imag_threshold=35.0)
        assert methods_seen == ["finite_differences"] and mode_thresholds == [35.0]
        assert np.isclose(np.linalg.norm(vec), 1.0)


def test_irc_non_finite_point_preserves_valid_frames_and_opposite_branch() -> None:
    class _FailForwardStep2Calc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            assert atoms is not None
            x = float(atoms.positions[1, 0])
            if x > 1.2:
                self.results = {"energy": float("nan"), "forces": np.full((2, 3), np.nan)}
                return
            dx = x - 1.0
            self.results = {
                "energy": -0.5 * dx**2 + 0.25 * dx**4,
                "forces": np.array([[0.0, 0.0, 0.0], [dx - dx**3, 0.0, 0.0]]),
            }

    ts = h2_atoms(1.0)
    exp = Explorer(ts, backend="mock", target="path", strategy="irc")
    strat = LocalIRCStrategy(exp)

    with (
        patch.object(
            exp,
            "_create_and_attach_calculator",
            side_effect=lambda a, **_kw: setattr(a, "calc", _FailForwardStep2Calc()) or a.calc,
        ),
        patch.object(
            strat,
            "_get_transition_vector",
            return_value=(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), None, [0, 1]),
        ),
    ):
        result = strat.run(
            [ts], direction="both", step_size=0.15, steps=4, fmax=0.01, validate_ts=False
        )

    assert result["converged"] is False and len(result["trajectory"]) >= 3
    assert len(result["forward_path"]) >= 2 and len(result["backward_path"]) >= 2
    for frame in result["trajectory"]:
        assert np.all(np.isfinite(frame.positions)) and np.isfinite(frame.info["energy"])


def test_irc_mass_weighting_overshoot_constraints_and_rfo_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ts_atoms = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    calc = CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
    explorer = Explorer(
        ts_atoms,
        backend="mock",
        device="cpu",
        target="path",
        strategy="irc",
        symmetry=False,
        verbose=0,
    )
    monkeypatch.setattr(
        explorer,
        "_create_and_attach_calculator",
        lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
    )

    step_size = 0.38
    result = LocalIRCStrategy(explorer=explorer).run(
        [ts_atoms],
        fmax=0.01,
        steps=25,
        step_size=step_size,
        direction="both",
        validate_ts=True,
        verbose=0,
    )
    assert result["converged"] is True
    masses = ts_atoms.get_masses()
    disp = result["forward_path"][0].get_positions() - ts_atoms.get_positions()
    assert float(np.sum(masses[:, None] * disp**2)) == pytest.approx(
        step_size**2, rel=1e-10, abs=1e-12
    )
    np.testing.assert_allclose(masses @ disp, np.zeros(3), atol=1e-12)
    assert abs(float(disp[1, 0])) / abs(float(disp[0, 0])) == pytest.approx(
        float(masses[0] / masses[1]), rel=1e-10
    )
    assert max(calc.evaluated_energies) > 0.2
    for branch_key in ("forward_path", "backward_path"):
        energies = [0.0, *[float(frame.info["energy"]) for frame in result[branch_key]]]
        assert np.all(np.diff(energies) <= 1e-6) and energies[-1] == pytest.approx(-0.25, abs=1e-4)
    dists = sorted(
        float(result[k][-1].get_distance(0, 1)) for k in ("forward_path", "backward_path")
    )
    assert dists == pytest.approx([1.0, 2.0], abs=1e-3)

    ts_fixed = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    ts_fixed.set_constraint(FixAtoms(indices=[0]))
    res_fix = LocalIRCStrategy(explorer).run(
        [ts_fixed],
        steps=25,
        step_size=0.08,
        fmax=0.02,
        validate_ts=False,
        direction="forward",
        verbose=0,
    )
    assert res_fix["converged"] is True
    for frame in res_fix["forward_path"]:
        np.testing.assert_allclose(frame.positions[0], [0.0, 0.0, 0.0], atol=1e-14)
    res_short = LocalIRCStrategy(explorer).run(
        [ts_fixed],
        steps=1,
        step_size=0.02,
        fmax=1e-4,
        validate_ts=False,
        direction="forward",
        verbose=0,
    )
    assert res_short["converged"] is False

    water = water_c2v_atoms()
    exp_w = Explorer(water, backend="mock", device="cpu", symmetry=False, verbose=0)
    with pytest.raises(ValueError, match="saddle-point"):
        LocalIRCStrategy(explorer=exp_w).run([water], local_optimizer_name="rfo")
    with pytest.raises(ValueError, match="saddle-point"):
        LocalMinimaStrategy(explorer=exp_w).run([water], local_optimizer_name="rfo")


def test_global_minima_forwards_tight_knobs_seed_method_and_embed_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify minima:global exposes tight_fmax, tight_steps, max_step, seed_method, embed_config (#34, #56, #88)."""
    from famex.embed.conformers import ConformerConfig, ConformerEnsemble
    from famex.embed.mlip_embed import MLIPEmbedConfig
    from famex.strategies.global_minima import GlobalMinimaStrategy

    captured: dict[str, object] = {}
    water = water_c2v_atoms()

    def _fake_generate(atoms_or_smiles, *, calculator, config, embed_config=None, **_kw):
        captured["config"] = config
        captured["embed_config"] = embed_config
        return ConformerEnsemble(
            conformers=[water.copy()],
            energies=np.array([-1.0]),
            boltzmann_weights=np.array([1.0]),
            n_generated=1,
            n_pruned_duplicates=0,
            n_pruned_energy_window=0,
            n_rejected_topology=0,
            n_rejected_stereo=0,
            n_opt_steps=3,
            converged=True,
        )

    monkeypatch.setattr("famex.strategies.global_minima.generate_conformers", _fake_generate)
    exp = Explorer(water, backend="mock", target="minima", strategy="global", symmetry=False)
    embed_cfg = MLIPEmbedConfig(n_trials=3, homotopy_steps_stage1=10)
    res = GlobalMinimaStrategy(exp).run(
        [water],
        fmax=0.05,
        steps=50,
        tight_fmax=0.01,
        tight_steps=25,
        max_step=0.12,
        seed_method="mlip",
        embed_config=embed_cfg,
    )
    assert res["converged"] is True
    assert res["n_pruned_energy_window"] == 0
    cfg = captured["config"]
    assert isinstance(cfg, ConformerConfig)
    assert (cfg.tight_fmax, cfg.tight_steps, cfg.max_step, cfg.seed_method) == (
        0.01,
        25,
        0.12,
        "mlip",
    )
    assert captured["embed_config"] is embed_cfg


def test_dock_minima_honors_explorer_config_converged_and_bilateral_relax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DockMinimaStrategy honors Explorer.dock_config, propagates DockResult.converged, and relaxes both bilateral endpoints."""
    dimer = Atoms("H4", positions=[[0, 0, 0], [0.74, 0, 0], [4.0, 0, 0], [4.74, 0, 0]])
    dimer_p = dimer.copy()
    dimer_p.positions[2:, 0] += 0.5

    base_cfg = RigidDockConfig(n_poses=7, n_refine=3, max_steps=19, seed=42)
    seen_cfg: list[RigidDockConfig] = []

    def _fake_complex(atoms, *, calculator, reactive_pairs, config):
        seen_cfg.append(config)
        return DockResult(
            best_atoms=atoms.copy(),
            poses=[atoms.copy()],
            energies=np.array([-1.0]),
            interaction_energies=None,
            fragment_energies=None,
            n_screened=7,
            n_refined=3,
            n_opt_steps=4,
            converged=False,
        )

    monkeypatch.setattr("famex.strategies.dock.dock_complex_mlip", _fake_complex)
    exp_single = Explorer(
        dimer, backend="mock", target="minima", strategy="dock", dock_config=base_cfg
    )
    res_single = DockMinimaStrategy(exp_single).run([dimer], fmax=0.03)
    assert len(seen_cfg) == 1
    assert (
        seen_cfg[0].n_poses,
        seen_cfg[0].n_refine,
        seen_cfg[0].max_steps,
        seen_cfg[0].seed,
        seen_cfg[0].fmax,
    ) == (7, 3, 19, 42, pytest.approx(0.03))
    assert res_single["converged"] is False

    # Bilateral multi-fragment docking with relax_docked=True relaxes both endpoints.
    docked_r, docked_p = dimer.copy(), dimer_p.copy()
    relaxed_r, relaxed_p = dimer.copy(), dimer_p.copy()
    relaxed_r.positions[0, 1] = 0.25
    relaxed_p.positions[0, 1] = -0.25
    seen_relax_targets: list[list[Atoms]] = []

    def _fake_bilateral(atoms_seq, *, calculator, config, stats_out):
        stats_out.update({"n_screened": 4, "n_refined": 2, "n_opt_steps": 3, "converged": True})
        return [docked_r, docked_p]

    def _fake_local_run(self, atoms_list, **_kw):
        seen_relax_targets.append(list(atoms_list))
        return {
            "optimized_atoms": [relaxed_r, relaxed_p],
            "steps_taken": [5, 6],
            "converged": [True, False],
        }

    monkeypatch.setattr("famex.strategies.dock.dock_reaction_endpoints_mlip", _fake_bilateral)
    monkeypatch.setattr(LocalMinimaStrategy, "run", _fake_local_run)
    exp_bi = Explorer([dimer, dimer_p], backend="mock", target="minima", strategy="dock")
    res_bi = DockMinimaStrategy(exp_bi).run([dimer, dimer_p], relax_docked=True)
    assert len(seen_relax_targets) == 1 and len(seen_relax_targets[0]) == 2
    assert res_bi["converged"] is False and res_bi["steps_taken"] == 3 + 5 + 6
    np.testing.assert_allclose(res_bi["optimized_atoms"].positions, relaxed_r.positions)
    np.testing.assert_allclose(res_bi["docked_endpoints"][0].positions, relaxed_r.positions)
    np.testing.assert_allclose(res_bi["docked_endpoints"][1].positions, relaxed_p.positions)

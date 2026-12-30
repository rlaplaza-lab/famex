"""Unit tests for multi-structure TS strategies: ts:interpolate, ts:cineb, and ts:dhs."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, FixInternals

from famex.core.explorer import Explorer
from famex.strategies.interpolate import MultiStructureTSGuessStrategy
from famex.strategies.neb import MultiStructureTSCINEBStrategy
from famex.strategies.neb_optimizer import NEBOptimizer
from famex.strategies.ts_dhs import (
    MultiStructureTSDHSStrategy,
    _distance_constrained_minimize_with_steps,
    _euclidean_distance,
)
from famex.utils.profiler import PerformanceProfiler
from tests.constants import DEFAULT_STEPS, VERY_LOOSE_FMAX
from tests.helpers import (
    CHDoubleWellCalculator,
    ConstantForceCalculator,
    QuadraticCalculator,
    h2_atoms,
)


class TestMultiStructureTSGuessAndCINEB:
    def test_ts_interpolate_metadata_and_validation(self, reactant_product_pair, water_molecule):
        assert MultiStructureTSGuessStrategy.metadata.name == "ts:interpolate"
        assert MultiStructureTSGuessStrategy.metadata.requires_multiple_structures is True

        reactant, product = reactant_product_pair
        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="interpolate"
        )
        strategy = MultiStructureTSGuessStrategy(explorer)
        with pytest.raises(ValueError, match="not suitable for transition state optimization"):
            strategy.run([reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)
        with pytest.raises(ValueError, match="requires multiple structures"):
            strategy.run([water_molecule.copy()])
        with pytest.raises(RuntimeError, match="Failed to evaluate energy"):
            MultiStructureTSGuessStrategy(None).run(
                [reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS
            )

        captured_ts_kwargs: dict[str, object] = {}

        def _fake_ts_run(_self, atoms_list, **kwargs):
            captured_ts_kwargs.update(kwargs)
            return {"optimized_atoms": atoms_list[0].copy(), "steps_taken": 1, "converged": True}

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch("famex.strategies.local.LocalTSStrategy.run", _fake_ts_run),
        ):
            strategy.run(
                [reactant, product],
                npoints=5,
                fmax=0.2,
                steps=10,
                ts_refinement_steps=37,
                ts_refinement_fmax=0.012,
            )
        assert captured_ts_kwargs["steps"] == 37
        assert captured_ts_kwargs["fmax"] == pytest.approx(0.012)

    def test_ts_cineb_metadata_validation_and_history_routing(self, reactant_product_pair):
        assert MultiStructureTSCINEBStrategy.metadata.name == "ts:cineb"
        reactant, product = reactant_product_pair
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="cineb",
            local_optimizer="rfo",
        )
        assert explorer.explain_run()["strategy_key"] == "ts:cineb"

        strategy = MultiStructureTSCINEBStrategy(explorer)
        with pytest.raises(ValueError, match="not suitable for transition state optimization"):
            strategy.run([reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)
        with pytest.raises(ValueError, match="at least 3 images"):
            strategy.run([reactant, product], npoints=2, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)

        neb_record_flags: list[bool] = []
        ts_record_flags: list[bool] = []
        real_init = NEBOptimizer.__init__

        def _spy_init(self: NEBOptimizer, *args, **kwargs):
            neb_record_flags.append(bool(kwargs.get("record_history", False)))
            real_init(self, *args, **kwargs)

        def _fake_opt(self: NEBOptimizer) -> tuple[list[Atoms], bool]:
            self.climbing_image = len(self.images) // 2
            return self.images, True

        def _fake_ts_run(_self, atoms_list, **kwargs):
            ts_record_flags.append(bool(kwargs.get("record_history", False)))
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "steps_taken": 1,
                "converged": True,
                "optimization_trajectory": [atoms_list[0].copy()],
            }

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(NEBOptimizer, "__init__", _spy_init),
            patch.object(NEBOptimizer, "optimize", _fake_opt),
            patch("famex.strategies.local.LocalTSStrategy.run", _fake_ts_run),
        ):
            result = strategy.run(
                [reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=5, record_history=True
            )

        assert result.get("climb") is True and result.get("ts_guess_index") is not None
        assert neb_record_flags == [False] and ts_record_flags == [True]
        assert "search_path" in result and "optimization_trajectory" in result

    def test_ts_interpolate_counts_initial_steps_and_threads_profiler(self) -> None:
        reactant = h2_atoms(0.75)
        product = h2_atoms(1.25)

        def _fake_ts_run(_self, atoms_list, **kwargs):
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "converged": True,
                "steps_taken": kwargs.get("steps", 1),
                "strategy": "ts:local",
            }

        prof = PerformanceProfiler(device="cpu")
        interp_strat = MultiStructureTSGuessStrategy(
            Explorer([reactant, product], backend="mock", target="ts", strategy="interpolate"),
            profiler=prof,
        )
        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch("famex.strategies.local.LocalTSStrategy.run", _fake_ts_run),
        ):
            interp_res = interp_strat.run([reactant, product], npoints=5, steps=2)
        assert interp_res["steps_taken"] == 5 + 2
        assert "interpolation" in prof.get_summary()["timings"]
        assert "ts_guess_selection" in prof.get_summary()["timings"]


class TestMultiStructureTSDHSStrategy:
    def test_metadata_validation_and_charge_spin_order(
        self, water_molecule, monkeypatch: pytest.MonkeyPatch
    ):
        assert MultiStructureTSDHSStrategy.metadata.name == "ts:dhs"
        assert "dhs" in MultiStructureTSDHSStrategy.metadata.aliases

        explorer = Explorer(
            [water_molecule, water_molecule.copy()], backend="mock", target="ts", strategy="dhs"
        )
        with pytest.raises(ValueError, match="multiple structures"):
            MultiStructureTSDHSStrategy(explorer).run([water_molecule], steps=2)

        left, right = h2_atoms(), h2_atoms(1.2)
        seen_states: list[tuple[int, int]] = []

        class _Explorer:
            default_charge, default_spin = 2, 3

            def _create_and_attach_calculator(self, atoms: Atoms, **_kw) -> None:
                seen_states.append((int(atoms.info["charge"]), int(atoms.info["spin"])))

            def apply_constraints(self, _atoms: Atoms) -> None:
                pass

        monkeypatch.setattr(
            "famex.strategies.ts_dhs._euclidean_distance",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("stop-after-setup")),
        )
        with pytest.raises(RuntimeError, match="stop-after-setup"):
            MultiStructureTSDHSStrategy(_Explorer()).run([left, right], steps=1)
        assert seen_states == [(2, 3), (2, 3)]

    def test_distance_decreases_and_stiff_valley_converges_without_duplicate_evals(self):
        left, right = h2_atoms(), h2_atoms(1.5)
        left.calc = EMT()
        right.calc = EMT()
        dist0 = _euclidean_distance(left, right)
        moving, pivot = (
            (left, right)
            if left.get_potential_energy() <= right.get_potential_energy()
            else (right, left)
        )
        direction = pivot.positions - moving.positions
        moving.positions = moving.positions + 0.2 * direction / np.linalg.norm(direction)
        e_before = float(moving.get_potential_energy())
        ok, _steps, e_after, _forces = _distance_constrained_minimize_with_steps(
            moving, pivot, fmax=0.5, max_steps=10, trust_radius=0.1
        )
        assert ok is True
        assert _euclidean_distance(left, right) == pytest.approx(dist0 - 0.2, abs=1e-6)
        assert e_after <= e_before + 1e-12

        class _SteepValleyCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.seen_positions: list[np.ndarray] = []

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, list(properties), system_changes)
                assert self.atoms is not None
                pos = self.atoms.get_positions().copy()
                self.seen_positions.append(pos)
                y = pos[0, 1]
                self.results = {
                    "energy": 0.5 * 1e4 * y * y,
                    "forces": np.array([[0.0, -1e4 * y, 0.0], [0.0, 0.0, 0.0]]),
                }

        p_atom = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        m_atom = Atoms("H2", positions=[[1.0, 0.02, 0.0], [0.0, 0.0, 1.0]])
        calc = _SteepValleyCalc()
        m_atom.calc = calc
        ok, micro_steps, energy, _ = _distance_constrained_minimize_with_steps(
            m_atom, p_atom, fmax=0.1, max_steps=10, trust_radius=0.1
        )
        assert ok is True and micro_steps >= 1 and energy < 1e-4
        assert len({tuple(np.round(p.ravel(), 10)) for p in calc.seen_positions}) == len(
            calc.seen_positions
        )

    def test_rejects_unprojected_off_sphere_trial_steps(self):
        """Regression (Bug 1.5): off-sphere trial steps after projection failure must not be accepted."""

        class _OffSphereConstraint:
            def adjust_positions(self, atoms, newpositions):
                # Force atom 1 away from target sphere so sphere projection cannot converge
                newpositions[1, 0] = 5.0

            def adjust_forces(self, atoms, forces):
                pass

        pivot, moving = h2_atoms(0.0), h2_atoms(1.0)
        moving.calc = ConstantForceCalculator([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        moving.set_constraint(_OffSphereConstraint())

        ok, micro_steps, _e, _f = _distance_constrained_minimize_with_steps(
            moving, pivot, fmax=0.05, max_steps=3, trust_radius=0.1
        )
        assert ok is False and micro_steps == 0

    def test_dhs_step_validation_default_opt_and_cleanup_forwarding(self, water_molecule):
        reactant = water_molecule.copy()
        product = water_molecule.copy()
        product.positions[:, 0] += 2.0

        strategy = MultiStructureTSDHSStrategy(
            Explorer([reactant, product], backend="mock", target="ts", strategy="dhs")
        )
        with pytest.raises(ValueError, match="must be positive and finite"):
            strategy.run([reactant, product], large_step=0.0)
        with pytest.raises(ValueError, match="must be positive and finite"):
            strategy.run([reactant, product], small_step=-0.1)

        captured_ts_kwargs: dict = {}

        def _fake_ts_run(_self, atoms_list, **kwargs):
            captured_ts_kwargs.update(kwargs)
            return {"optimized_atoms": atoms_list[0].copy(), "converged": True, "steps_taken": 2}

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch("famex.strategies.local.LocalTSStrategy.run", _fake_ts_run),
            patch(
                "famex.strategies.ts_dhs.PathManager.attach_calculators",
                side_effect=lambda _e, imgs: [setattr(img, "calc", EMT()) for img in imgs],
            ),
        ):
            result = strategy.run(
                [reactant, product],
                fmax=0.05,
                steps=0,
                dist_tol=0.1,
                local_optimizer_name="default",
                cleanup_frequencies=True,
                ts_refinement_fmax=0.017,
            )

        assert isinstance(result["optimized_atoms"], Atoms)
        assert result["dhs_converged"] is False and result["converged"] is True
        assert captured_ts_kwargs["cleanup_frequencies"] is True
        assert captured_ts_kwargs["local_optimizer_name"] == "rfo"
        assert captured_ts_kwargs["fmax"] == pytest.approx(0.017)

        # constrain_fmax defaults to caller's fmax when omitted.
        seen_constrain_fmax: list[float] = []

        def _fake_constrain(moving, pivot, *, fmax, max_steps, trust_radius):
            _ = (pivot, max_steps, trust_radius)
            seen_constrain_fmax.append(fmax)
            return True, 1, float(moving.get_potential_energy()), moving.get_forces()

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch("famex.strategies.local.LocalTSStrategy.run", _fake_ts_run),
            patch(
                "famex.strategies.ts_dhs._distance_constrained_minimize_with_steps",
                side_effect=_fake_constrain,
            ),
            patch(
                "famex.strategies.ts_dhs.PathManager.attach_calculators",
                side_effect=lambda _e, imgs: [setattr(img, "calc", EMT()) for img in imgs],
            ),
        ):
            strategy.run([reactant, product], fmax=0.012, steps=1, dist_tol=0.01)
        assert seen_constrain_fmax == [pytest.approx(0.012)]

    def test_dhs_preserves_sphere_with_fixatoms_and_fixinternals(self):
        pivot = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        moving = Atoms("OHH", positions=[[0.3, 0.0, 0.0], [1.0, 0.6, 0.0], [0.0, -0.4, 0.3]])
        frozen_pos, init_free = moving.positions[0].copy(), moving.positions[1:].copy()
        moving.set_constraint(FixAtoms(indices=[0]))
        moving.calc = QuadraticCalculator(k=2.0)

        target_dist = _euclidean_distance(moving, pivot)
        ok, _, _, _ = _distance_constrained_minimize_with_steps(
            moving, pivot, fmax=1e-3, max_steps=80, trust_radius=0.1
        )
        assert ok is True and not np.allclose(moving.positions[1:], init_free)
        np.testing.assert_allclose(moving.positions[0], frozen_pos, atol=1e-14)
        assert _euclidean_distance(moving, pivot) == pytest.approx(target_dist, rel=1e-10)

        r_bond = 1.0
        pivot_fi = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [r_bond, 0.0, 0.0], [0.0, 0.0, 1.2]])
        moving_fi = Atoms(
            "OHH", positions=[[0.0, 0.0, 0.0], [0.0, r_bond, 0.0], [0.0, 0.0, 1.2 + 0.1 * np.pi]]
        )
        moving_fi.set_constraint([FixAtoms(indices=[0]), FixInternals(bonds=[[r_bond, [0, 1]]])])
        moving_fi.calc = QuadraticCalculator(k=2.0)
        target_sphere = _euclidean_distance(moving_fi, pivot_fi)
        ok_fi, _, _, _ = _distance_constrained_minimize_with_steps(
            moving_fi, pivot_fi, fmax=1e-3, max_steps=60, trust_radius=0.08
        )
        assert ok_fi is True
        assert float(moving_fi.get_distance(0, 1)) == pytest.approx(r_bond, abs=1e-6)
        assert _euclidean_distance(moving_fi, pivot_fi) == pytest.approx(target_sphere, rel=1e-6)

    def test_dhs_full_macro_bracket_and_edge_cases(self, monkeypatch: pytest.MonkeyPatch):
        left = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.05, 0.0, 0.0]])
        right = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.95, 0.0, 0.0]])
        calc = CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
        exp = Explorer(
            [left, right], backend="mock", device="cpu", target="ts", strategy="dhs", symmetry=False
        )
        exp.backend = "uma"
        monkeypatch.setattr(
            exp,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
        )
        strat = MultiStructureTSDHSStrategy(
            explorer=exp, profiler=PerformanceProfiler(device="cpu")
        )
        result = strat.run(
            [left, right],
            fmax=1e-3,
            steps=30,
            dist_tol=0.15,
            large_step=0.15,
            small_step=0.05,
            switch_thresh=0.4,
            constrain_steps=10,
            ts_refinement_steps=30,
            record_history=True,
            validate_ts=True,
        )
        assert result["dhs_converged"] is True and result["dhs_distance"] <= 0.15
        assert result["converged"] is True and result["steps_taken"] > 0
        assert float(result["optimized_atoms"].get_distance(0, 1)) == pytest.approx(1.5, abs=1e-3)
        assert len(result["search_path"]) >= 4 and "performance" in result

        # Edge cases: >2 structures, zero target distance, NaN initial/macro energy, all-frozen
        a1, a2 = h2_atoms(), h2_atoms(1.5)
        with pytest.raises(ValueError, match="exactly 2 structures"):
            strat.run([a1, a2, a2.copy()])

        same = a1.copy()
        same.calc = QuadraticCalculator(k=1.0)
        assert _distance_constrained_minimize_with_steps(same, a1.copy())[:2] == (True, 0)

        nan_calc = ConstantForceCalculator(np.zeros((2, 3)), energy=float("nan"))
        monkeypatch.setattr(
            exp,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", nan_calc) or nan_calc,
        )
        with pytest.raises(RuntimeError, match="non-finite energies"):
            strat.run([a1, a2], steps=2, ts_refinement_steps=0)

        class _NaNOnStepCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, list(properties), system_changes)
                self.calls += 1
                assert self.atoms is not None
                if self.calls <= 2:
                    self.results = {
                        "energy": -1.0 + 0.1 * self.calls,
                        "forces": np.zeros((len(self.atoms), 3)),
                    }
                else:
                    self.results = {
                        "energy": float("nan"),
                        "forces": np.full((len(self.atoms), 3), float("nan")),
                    }

        flaky = _NaNOnStepCalc()
        monkeypatch.setattr(
            exp,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", flaky) or flaky,
        )
        assert (
            strat.run([a1, a2], steps=3, ts_refinement_steps=0, local_optimizer_name="rfo")[
                "dhs_converged"
            ]
            is False
        )

        a1_f, a2_f = a1.copy(), a2.copy()
        a1_f.set_constraint(FixAtoms(indices=[0, 1]))
        a2_f.set_constraint(FixAtoms(indices=[0, 1]))
        qcalc = QuadraticCalculator(k=1.0)
        monkeypatch.setattr(
            exp,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", qcalc) or qcalc,
        )
        assert (
            strat.run([a1_f, a2_f], steps=3, dist_tol=0.05, ts_refinement_steps=0)["dhs_converged"]
            is False
        )

    def test_dhs_steps_fallback_interpolate_ts_guess_index_and_gsm_flags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify #4 (ts:dhs falls back to user steps), #78 (ts_guess_index), and #30 (GSM flags)."""
        from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
        from famex.strategies.interpolate import MultiStructureTSGuessStrategy

        r, p = h2_atoms(0.74), h2_atoms(1.5)
        captured_steps: list[int] = []

        def _fake_refine(strategy, setup, candidates, **kwargs):
            captured_steps.append(int(setup.refinement_steps))
            cand = candidates[0] if isinstance(candidates, list) else candidates
            return {
                "optimized_atoms": cand,
                "converged": True,
                "steps_taken": 1,
                **(kwargs.get("prepare_result_kwargs") or {}),
            }

        # #4: ts:dhs passes user steps (e.g. 17), not DEFAULT_TS_REFINEMENT_STEPS (500)
        exp_dhs = Explorer([r, p], backend="mock", target="ts", strategy="dhs", symmetry=False)
        monkeypatch.setattr(
            "famex.strategies.helpers.validate_ts_optimization_setup", lambda *a, **k: None
        )
        monkeypatch.setattr("famex.strategies.ts_dhs.run_ts_refinement", _fake_refine)
        monkeypatch.setattr("famex.strategies.interpolate.run_ts_refinement", _fake_refine)
        MultiStructureTSDHSStrategy(exp_dhs).run([r, p], steps=17)
        assert captured_steps == [17]

        # #78: ts:interpolate publishes ts_guess_index
        exp_interp = Explorer(
            [r, p], backend="mock", target="ts", strategy="interpolate", symmetry=False
        )
        res_interp = MultiStructureTSGuessStrategy(exp_interp).run([r, p], npoints=3, steps=5)
        assert "ts_guess_index" in res_interp and isinstance(res_interp["ts_guess_index"], int)

        # #30: ts:growing_string always publishes perp_converged and string_converged
        exp_gsm = Explorer(
            [r, p], backend="mock", target="ts", strategy="growing_string", symmetry=False
        )
        res_gsm = MultiStructureGrowingStringStrategy(exp_gsm).run(
            [r, p], npoints=4, steps=2, optimize_endpoints=False, refine_ts=False
        )
        assert "perp_converged" in res_gsm and isinstance(res_gsm["perp_converged"], bool)
        assert "string_converged" in res_gsm and isinstance(res_gsm["string_converged"], bool)

    def test_dhs_reverts_moving_positions_on_stall_within_tol(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DHS reverts moving positions when dist - tol <= dist_after <= dist."""
        from famex.utils.validation import ZERO_NORM_TOL

        left, right = h2_atoms(0.74), h2_atoms(1.50)
        orig_dist = _euclidean_distance(left, right)
        eq_calc = ConstantForceCalculator(np.zeros((2, 3)), energy=-1.0)
        exp = Explorer([left, right], backend="mock", target="ts", strategy="dhs", symmetry=False)
        monkeypatch.setattr(
            exp,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", eq_calc) or eq_calc,
        )
        monkeypatch.setattr(
            "famex.strategies.helpers.validate_ts_optimization_setup", lambda *a, **k: None
        )

        def _stall_minimize(moving, pivot, **_kw):
            # Displace sideways to a distinct point whose distance is in [dist - ZERO_NORM_TOL, dist].
            target_r = orig_dist - 0.5 * ZERO_NORM_TOL
            stalled_pos = pivot.positions.copy()
            stalled_pos[1, 1] += target_r
            moving.set_positions(stalled_pos)
            return True, 1, -1.0, np.zeros((2, 3))

        captured_guess: list[Atoms] = []

        def _capture_refine(strategy, setup, ts_guess, **kwargs):
            captured_guess.append(ts_guess.copy())
            return {
                "optimized_atoms": ts_guess.copy(),
                "converged": True,
                "steps_taken": 1,
                **(kwargs.get("prepare_result_kwargs") or {}),
            }

        monkeypatch.setattr(
            "famex.strategies.ts_dhs._distance_constrained_minimize_with_steps", _stall_minimize
        )
        monkeypatch.setattr("famex.strategies.ts_dhs.run_ts_refinement", _capture_refine)

        res = MultiStructureTSDHSStrategy(exp).run([left, right], steps=3, dist_tol=0.05)
        assert res["dhs_converged"] is False
        assert res["dhs_distance"] == pytest.approx(orig_dist, abs=1e-12)
        np.testing.assert_allclose(captured_guess[0].positions, left.positions, atol=1e-12)

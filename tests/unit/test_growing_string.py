from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from famex.core.explorer import Explorer
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
from tests.constants import (
    COMPREHENSIVE_STEPS,
    DEFAULT_STEPS,
    QUICK_STEPS_EXTENDED,
    VERY_LOOSE_FMAX,
)
from tests.helpers import QuadraticCalculator


class TestGrowingStringMethod:
    def test_growing_string_basic(self):
        # Create simple reactant and product structures (H2 molecule)
        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])

        # Create explorer with mock backend
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )

        # Run growing string method
        result = explorer.run(
            npoints=10,
            fmax=VERY_LOOSE_FMAX,
            steps=DEFAULT_STEPS,
            step_size=0.1,
            optimize_endpoints=False,  # Skip endpoint optimization for speed
            refine_ts=False,  # Skip TS refinement for speed
        )

        # Verify result structure
        assert isinstance(result, dict)
        assert "optimized_atoms" in result
        assert "trajectory" in result
        assert "converged" in result
        assert "strategy" in result
        assert "forward_string" in result
        assert "backward_string" in result

        # Verify strategy name
        assert result["strategy"] == "ts:growing_string"

        # Verify trajectory is a list
        assert isinstance(result["trajectory"], list)
        assert len(result["trajectory"]) >= 2

        # Verify forward and backward strings
        assert isinstance(result["forward_string"], list)
        assert isinstance(result["backward_string"], list)
        assert len(result["forward_string"]) >= 1
        assert len(result["backward_string"]) >= 1

        # Verify optimized_atoms is an Atoms object
        assert isinstance(result["optimized_atoms"], Atoms)

    def test_growing_string_requires_two_atoms(self):
        single_atoms = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        explorer = Explorer(single_atoms, backend="mock", target="ts", strategy="growing_string")

        # Should raise ValueError for single Atoms
        # BaseStrategy validates first, so error message is from BaseStrategy
        with pytest.raises(ValueError, match=r"requires multiple structures.*at least 2"):
            explorer.run()

        # Should raise ValueError for more than two Atoms
        # Growing string strategy validates for exactly 2 after BaseStrategy check passes
        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        intermediate = Atoms("H2", positions=[(0, 0, 0), (1.0, 0, 0)])

        explorer_multi = Explorer(
            [reactant, intermediate, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        # With 3 atoms, BaseStrategy check passes, so we get the specific growing_string error
        with pytest.raises(ValueError, match="exactly 2 Atoms objects"):
            explorer_multi.run()

    def test_growing_string_with_ts_refinement_fails(self):
        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])

        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )

        # Mock backend doesn't support TS optimization, so this should fail
        with pytest.raises(ValueError, match="not suitable for transition state"):
            explorer.run(
                npoints=8,
                fmax=VERY_LOOSE_FMAX,
                steps=QUICK_STEPS_EXTENDED,
                optimize_endpoints=False,
                refine_ts=True,  # This will fail with mock backend
            )

    def test_growing_string_strategy_registration(self):
        # Create reactant and product
        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])

        explorer = Explorer([reactant, product], backend="mock")

        # List all strategies and verify growing_string is present
        all_strategies = explorer.list_strategies()
        assert "ts:growing_string" in all_strategies
        assert "growing_string" in all_strategies
        assert "gsm" in all_strategies

        # Verify it's registered as multi-structure strategy for TS
        assert all_strategies["ts:growing_string"]["type"] == "multi-structure"
        assert "growing string" in all_strategies["ts:growing_string"]["description"].lower()

    def test_growing_string_limits_and_thresholds(self):
        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])

        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        result = explorer.run(
            npoints=10,
            fmax=VERY_LOOSE_FMAX,
            steps=COMPREHENSIVE_STEPS,
            optimize_endpoints=False,
            refine_ts=False,
        )

        # Total images should not exceed npoints
        total_images = len(result["forward_string"]) + len(result["backward_string"])
        assert total_images <= 10
        assert len(result["trajectory"]) >= 2


def _bare_string() -> MultiStructureGrowingStringStrategy:
    """Strategy object with string geometry only; no explorer or calculator."""
    gsm = MultiStructureGrowingStringStrategy.__new__(MultiStructureGrowingStringStrategy)
    gsm.explorer = None
    gsm.max_nodes = 9
    gsm.sk = 1.0 / (gsm.max_nodes - 1)
    gsm.all_energies = []
    gsm.all_forces = []
    return gsm


class TestGrowingStringGeometry:
    def test_rf_refreshed_after_left_insert_before_right_growth(self):
        """After left growth, right growth must use the updated rf index."""
        left = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        mid = Atoms("H", positions=[[5.0, 0.0, 0.0]])
        right = Atoms("H", positions=[[10.0, 0.0, 0.0]])
        gsm = _bare_string()
        gsm.left_string = [left]
        gsm.right_string = [right, mid]
        gsm._set_images_from_strings()
        # images: [left(0), mid(1), right(2)]; lf=0, rf=1

        stale_rf = gsm.rf_ind
        gsm.left_string.append(gsm.get_new_image(gsm.lf_ind))
        gsm._set_images_from_strings()
        refreshed_rf = gsm.rf_ind
        assert refreshed_rf == stale_rf + 1

        # Growing from stale rf would step from the new left frontier (wrong side).
        wrong = gsm.get_new_image(stale_rf)
        correct = gsm.get_new_image(refreshed_rf)
        assert float(wrong.positions[0, 0]) < float(correct.positions[0, 0])

    def test_right_frontier_advances_away_from_the_product(self):
        reactant = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.9, 0.2, 0.0], [1.6, 0.8, 0.1]])
        product = Atoms("H3", positions=[[0.2, 1.5, 0.0], [1.1, 1.6, 0.2], [2.0, 1.2, 0.4]])
        gsm = _bare_string()
        gsm.left_string = [reactant]
        gsm.right_string = [product]
        gsm._set_images_from_strings()

        gsm.left_string.append(gsm.get_new_image(gsm.lf_ind))
        gsm._set_images_from_strings()
        gsm.right_string.append(gsm.get_new_image(gsm.rf_ind))
        gsm._set_images_from_strings()
        first_right = gsm.right_string[-1]
        gsm.right_string.append(gsm.get_new_image(gsm.rf_ind))
        gsm._set_images_from_strings()
        newest = gsm.right_string[-1]
        product_node = gsm.right_string[0]

        newest_gap = float(np.linalg.norm(newest.positions - product_node.positions))
        first_gap = float(np.linalg.norm(first_right.positions - product_node.positions))
        assert newest_gap > first_gap

        assert gsm.images[gsm.rf_ind] is newest
        frontier_gap = float(
            np.linalg.norm(gsm.left_string[-1].positions - gsm.right_string[-1].positions)
        )
        product_gap = float(
            np.linalg.norm(gsm.left_string[-1].positions - gsm.right_string[0].positions)
        )
        neighbor_gap = float(
            np.linalg.norm(gsm.images[gsm.lf_ind].positions - gsm.images[gsm.rf_ind].positions)
        )
        assert frontier_gap == pytest.approx(neighbor_gap)
        assert frontier_gap < product_gap

    def test_interior_tangent_blends_both_chords_at_equal_energy_drops(self):
        gsm = _bare_string()
        reactant = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        left = Atoms("H", positions=[[1.0, 0.0, 0.0]])
        middle = Atoms("H", positions=[[1.0, 1.0, 0.0]])
        right = Atoms("H", positions=[[2.0, 1.0, 0.0]])
        product = Atoms("H", positions=[[3.0, 0.0, 0.0]])
        gsm.left_string = [reactant, left, middle]
        gsm.right_string = [product, right]
        gsm._set_images_from_strings()
        gsm.all_energies = [[0.0, 1.0, 0.0, 0.0, 0.0]]

        tangent = gsm.get_tangent(1)
        v_prev = (left.positions - reactant.positions).ravel()
        v_next = (middle.positions - left.positions).ravel()
        expected = v_prev + v_next
        expected = expected / np.linalg.norm(expected)
        assert tangent == pytest.approx(expected)
        crossed = v_next - v_prev
        crossed = crossed / np.linalg.norm(crossed)
        assert abs(float(np.dot(tangent, crossed))) < 0.2

    def test_reparametrization_anchors_the_product_end(self):
        gsm = _bare_string()
        gsm.max_nodes = 11
        gsm.sk = 1.0 / (gsm.max_nodes - 1)
        reactant = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        left = Atoms("H", positions=[[1.0, 0.0, 0.0]])
        right = Atoms("H", positions=[[8.0, 0.0, 0.0]])
        product = Atoms("H", positions=[[10.0, 0.0, 0.0]])
        gsm.left_string = [reactant, left]
        gsm.right_string = [product, right]
        gsm._set_images_from_strings()

        assert list(gsm.full_string_image_inds) == [0, 1, 9, 10]
        gsm.reparam_cart(gsm.sk * gsm.full_string_image_inds)

        assert float(left.positions[0, 0]) == pytest.approx(1.0, abs=1e-6)
        assert float(right.positions[0, 0]) == pytest.approx(9.0, abs=1e-6)
        assert float(product.positions[0, 0]) == pytest.approx(10.0)

    def test_none_numeric_kwargs_and_local_keys_preserved(self):
        from unittest.mock import patch

        from famex.strategies.ts import LocalTSStrategy

        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        strategy = MultiStructureGrowingStringStrategy(explorer)
        captured: list[dict] = []

        def _fake_ts_run(_self, atoms_list, **kwargs):
            captured.append(dict(kwargs))
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "converged": True,
                "steps_taken": 1,
                "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
            }

        init_hess = np.eye(6)
        with patch.object(LocalTSStrategy, "run", _fake_ts_run):
            result = strategy.run(
                [reactant, product],
                npoints=4,
                steps=2,
                fmax=None,
                distance_threshold=None,
                step_size=None,
                optimize_endpoints=False,
                refine_ts=True,
                verbose=0,
                initial_hessian=init_hess,
                cleanup_frequencies=True,
            )

        assert result["converged"] is True
        assert captured
        assert captured[0]["verbose"] == 0
        assert captured[0]["cleanup_frequencies"] is True
        np.testing.assert_array_equal(captured[0]["initial_hessian"], init_hess)

    def test_right_frontier_checks_pre_insertion_force_index(self):
        gsm = _bare_string()
        gsm.max_nodes = 8
        gsm.sk = 1.0 / (gsm.max_nodes - 1)
        gsm.perp_thresh_relaxed = 0.05
        gsm.reparam_check = "rms"
        gsm.reparam_in = 10
        gsm.perp_forces_list = []

        # 4 images: [left0(0), left_frontier(1), right_frontier(2), right0(3)]
        nodes = [Atoms("H", positions=[[float(x), 0.0, 0.0]]) for x in (0.0, 1.0, 4.0, 5.0)]
        gsm.left_string = [nodes[0], nodes[1]]
        gsm.right_string = [nodes[3], nodes[2]]
        gsm._set_images_from_strings()
        # Left frontier (idx 1) has tiny perp force (converged),
        # right frontier (idx 2) has HUGE perp force (NOT converged),
        # product (idx 3) has tiny perp force (would falsely trigger if post-insert rf=3 used!).
        gsm.all_forces = [
            [
                np.array([[0.0, 0.0, 0.0]]),
                np.array([[0.0, 0.001, 0.0]]),
                np.array([[0.0, 10.0, 0.0]]),
                np.array([[0.0, 0.0, 0.0]]),
            ]
        ]
        gsm.reparametrize(perp_thresh=0.05, reparam_every=10, reparam_every_full=10)
        assert gsm.left_size == 3
        assert gsm.right_size == 2  # Must NOT have grown right frontier!

    def test_perpendicular_deactivates_node_when_step_shrinks_below_min(self):
        from ase.calculators.calculator import Calculator, all_changes

        class _AlwaysIncreasingEnergyCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                self.calls += 1
                self.results = {
                    "energy": float(self.calls),
                    "forces": np.array([[0.0, 5.0, 0.0]]),
                }

        gsm = _bare_string()
        gsm.supports_batch = False
        gsm._endpoint_eval_cache = {}
        calc = _AlwaysIncreasingEnergyCalc()
        imgs = [Atoms("H", positions=[[float(x), 0.0, 0.0]]) for x in (0.0, 1.0, 2.0)]
        for img in imgs:
            img.calc = calc
        gsm.left_string = [imgs[0], imgs[1]]
        gsm.right_string = [imgs[2]]
        gsm._set_images_from_strings()

        # Starting step_size is 0.01; halving 7 times drops below 1e-4 -> deactivates early.
        gsm.optimize_perpendicular(fmax=0.01, max_steps=100)
        # Seed (1) + at most 7 halving trials + 2 endpoints << 100
        assert calc.calls < 20

    def test_initial_growth_respects_max_nodes_two(self):
        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        gsm = _bare_string()
        gsm.max_nodes = 2
        gsm.sk = 1.0
        gsm._initialize_growth_strings(reactant, product, reparam_every=2)
        assert len(gsm.images) == 2

    def test_validate_ts_and_calculate_frequencies_runs_full_frequencies(self):
        from unittest.mock import MagicMock

        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        full_freq = {
            "is_ts": False,
            "frequencies": [100.0],
            "thermochemistry": {"gibbs_free_energy": -1.0},
            "n_imaginary_frequencies": 0,
        }
        explorer.calculate_frequencies = MagicMock(return_value=full_freq)  # type: ignore[method-assign]
        strategy = MultiStructureGrowingStringStrategy(explorer)
        result = strategy.run(
            [reactant, product],
            npoints=4,
            steps=1,
            optimize_endpoints=False,
            refine_ts=False,
            validate_ts=True,
            calculate_frequencies=True,
        )
        explorer.calculate_frequencies.assert_called_once()
        assert result["frequency_analysis"] is full_freq
        assert "ts_validation" in result

    def test_post_growth_relaxes_full_string_and_uses_reparam_every_full(self):
        from unittest.mock import patch

        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        strategy = MultiStructureGrowingStringStrategy(explorer)
        perp_calls_when_full: list[bool] = []
        reparam_calls_when_full: list[bool] = []
        orig_opt_perp = strategy.optimize_perpendicular
        orig_reparam = strategy.reparam_cart

        def _spy_opt_perp(fmax, max_steps=20):
            perp_calls_when_full.append(strategy.fully_grown)
            return orig_opt_perp(fmax, max_steps=max_steps)

        def _spy_reparam(desired):
            reparam_calls_when_full.append(strategy.fully_grown)
            return orig_reparam(desired)

        with (
            patch.object(strategy, "optimize_perpendicular", side_effect=_spy_opt_perp),
            patch.object(strategy, "reparam_cart", side_effect=_spy_reparam),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=4,
                steps=4,
                fmax=1e-9,
                reparam_every=1,
                reparam_every_full=2,
                optimize_endpoints=False,
                refine_ts=False,
            )

        assert any(perp_calls_when_full)
        assert any(reparam_calls_when_full)
        assert result["steps_taken"] >= 1

    def test_refine_ts_preserves_sella_optimizer(self):
        from unittest.mock import patch

        from famex.strategies.ts import LocalTSStrategy

        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        strategy = MultiStructureGrowingStringStrategy(explorer)
        seen_optimizers: list[str] = []

        def _fake_ts_run(_self, atoms_list, **kwargs):
            seen_optimizers.append(str(kwargs.get("local_optimizer_name")))
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "converged": True,
                "steps_taken": 1,
                "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
            }

        with patch.object(LocalTSStrategy, "run", _fake_ts_run):
            strategy.run(
                [reactant, product],
                npoints=4,
                steps=2,
                local_optimizer_name="sella",
                optimize_endpoints=False,
                refine_ts=True,
            )

        assert seen_optimizers == ["sella"]

    def test_validate_ts_and_calculate_frequencies_avoids_double_hessian_and_sets_free_energy(self):
        from unittest.mock import MagicMock, patch

        reactant = Atoms("H2", positions=[(0, 0, 0), (0.7, 0, 0)])
        product = Atoms("H2", positions=[(0, 0, 0), (1.5, 0, 0)])
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
        )
        full_freq = {
            "is_ts": True,
            "frequencies": [-200.0, 100.0],
            "thermodynamic_properties": {"free_energy_correction": 0.123},
            "n_imaginary_frequencies": 1,
            "ts_analysis": {"is_transition_state": True, "n_imaginary_frequencies": 1},
        }
        explorer.calculate_frequencies = MagicMock(return_value=full_freq)  # type: ignore[method-assign]
        strategy = MultiStructureGrowingStringStrategy(explorer)
        with patch(
            "famex.strategies.helpers.validate_ts_structure",
            side_effect=AssertionError("validate_ts_structure must not run a second Hessian"),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=4,
                steps=1,
                optimize_endpoints=False,
                refine_ts=False,
                validate_ts=True,
                calculate_frequencies=True,
            )

        explorer.calculate_frequencies.assert_called_once()
        assert result["free_energy_correction"] == pytest.approx(0.123)
        assert result["ts_validation"]["is_transition_state"] is True

    def test_fully_grown_tangent_and_simultaneous_reparam_and_peak_ranking(self) -> None:
        gs = MultiStructureGrowingStringStrategy(explorer=None)
        gs.max_nodes = 5
        gs.sk = 1.0 / (gs.max_nodes - 1)
        imgs = [
            Atoms("H2", positions=[[0.0, 0.0, 0.0], [float(x), 0.0, 0.0]])
            for x in (0.0, 0.2, 0.9, 1.7, 2.0)
        ]
        for idx, e_val in enumerate((0.0, 0.4, 1.2, 0.5, 0.1)):
            imgs[idx].calc = QuadraticCalculator(k=e_val + 0.1)
        gs.left_string = [imgs[0], imgs[1], imgs[2]]
        gs.right_string = [imgs[4], imgs[3]]
        gs._set_images_from_strings()
        assert gs.fully_grown is True

        t2 = gs.get_tangent(2)
        assert np.linalg.norm(t2) == pytest.approx(1.0)
        assert abs(float(t2.reshape(-1, 3)[1, 0])) > 0.99

        gs.reparam_cart(np.linspace(0.0, 1.0, len(gs.images)))
        spacings = [
            float(np.linalg.norm(gs.images[i + 1].positions - gs.images[i].positions))
            for i in range(len(gs.images) - 1)
        ]
        np.testing.assert_allclose(spacings, [0.5, 0.5, 0.5, 0.5], atol=1e-12)

        ranked = gs._rank_ts_guess_candidates(gs.images, [0.0, 0.9, 0.4, 0.85, 0.1])
        assert ranked[0][0] == 1
        assert ranked[1][0] == 3

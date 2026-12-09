"""Tests for TS CI-NEB strategy."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from ase import Atoms

from famex.core.explorer import Explorer
from famex.strategies.neb_optimizer import NEBOptimizer
from famex.strategies.ts_cineb import MultiStructureTSCINEBStrategy
from tests.test_constants import DEFAULT_STEPS, VERY_LOOSE_FMAX


class TestMultiStructureTSCINEBStrategy:
    """Tests for MultiStructureTSCINEBStrategy."""

    def test_strategy_metadata(self):
        assert MultiStructureTSCINEBStrategy.metadata.name == "ts:cineb"
        assert MultiStructureTSCINEBStrategy.metadata.target == "ts"
        assert MultiStructureTSCINEBStrategy.metadata.strategy == "cineb"
        assert MultiStructureTSCINEBStrategy.metadata.requires_multiple_structures is True

    def test_run_basic(self, reactant_product_pair):
        reactant, product = reactant_product_pair

        explorer = Explorer([reactant, product], backend="mock", target="ts", strategy="cineb")
        strategy = MultiStructureTSCINEBStrategy(explorer)

        with pytest.raises(ValueError, match="not suitable for transition state optimization"):
            strategy.run([reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)

    def test_run_requires_three_images(self, reactant_product_pair):
        reactant, product = reactant_product_pair

        explorer = Explorer([reactant, product], backend="mock", target="ts", strategy="cineb")
        strategy = MultiStructureTSCINEBStrategy(explorer)

        with pytest.raises(ValueError, match="at least 3 images"):
            strategy.run([reactant, product], npoints=2, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)

    def test_explorer_explain_run(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock", target="ts", strategy="cineb")
        explanation = explorer.explain_run()
        assert explanation["strategy_key"] == "ts:cineb"
        assert explanation["valid"] is True

    def test_run_happy_path_with_rfo_local_optimizer(self, reactant_product_pair):
        reactant, product = reactant_product_pair

        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="cineb",
            local_optimizer="rfo",
        )
        strategy = MultiStructureTSCINEBStrategy(explorer)

        def fake_neb_optimize(self: NEBOptimizer) -> tuple[list[Atoms], bool]:
            self.climbing_image = len(self.images) // 2
            return self.images, True

        with (
            patch.object(NEBOptimizer, "optimize", fake_neb_optimize),
            patch("famex.strategies.ts._validate_ts_optimization_setup"),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=5,
                fmax=VERY_LOOSE_FMAX,
                steps=5,
                local_optimizer_name="rfo",
            )

        assert "optimized_atoms" in result
        assert result.get("climb") is True
        assert result.get("ts_guess_index") is not None
        assert "converged" in result

    def test_record_history_popped_from_neb_and_forwarded_to_ts(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="cineb",
            local_optimizer="rfo",
        )
        strategy = MultiStructureTSCINEBStrategy(explorer)
        neb_record_flags: list[bool] = []
        ts_record_flags: list[bool] = []

        real_init = NEBOptimizer.__init__

        def _spy_init(self: NEBOptimizer, *args, **kwargs):
            neb_record_flags.append(bool(kwargs.get("record_history", False)))
            real_init(self, *args, **kwargs)

        def _fake_neb_optimize(self: NEBOptimizer) -> tuple[list[Atoms], bool]:
            self.climbing_image = len(self.images) // 2
            return self.images, True

        def _fake_ts_run(self, atoms_list, **kwargs):
            ts_record_flags.append(bool(kwargs.get("record_history", False)))
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "steps_taken": 1,
                "converged": True,
                "optimization_trajectory": [atoms_list[0].copy()],
            }

        with (
            patch.object(NEBOptimizer, "__init__", _spy_init),
            patch.object(NEBOptimizer, "optimize", _fake_neb_optimize),
            patch("famex.strategies.ts.LocalTSStrategy.run", _fake_ts_run),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=5,
                fmax=VERY_LOOSE_FMAX,
                steps=5,
                record_history=True,
            )

        assert neb_record_flags == [False]
        assert ts_record_flags == [True]
        assert "search_path" in result
        assert "optimization_trajectory" in result

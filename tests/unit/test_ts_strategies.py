"""Unit tests for multi-structure TS strategies: ts:interpolate, ts:cineb, and ts:dhs."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from famex.core.explorer import Explorer
from famex.strategies.neb_optimizer import NEBOptimizer
from famex.strategies.ts_cineb import MultiStructureTSCINEBStrategy
from famex.strategies.ts_dhs import (
    MultiStructureTSDHSStrategy,
    _euclidean_distance,
    distance_constrained_minimize,
)
from famex.strategies.ts_interpolate import MultiStructureTSGuessStrategy
from tests.constants import DEFAULT_STEPS, VERY_LOOSE_FMAX


class TestMultiStructureTSGuessStrategy:
    """Tests for MultiStructureTSGuessStrategy (ts:interpolate)."""

    def test_strategy_metadata(self):
        assert MultiStructureTSGuessStrategy.metadata.name == "ts:interpolate"
        assert MultiStructureTSGuessStrategy.metadata.target == "ts"
        assert MultiStructureTSGuessStrategy.metadata.strategy == "interpolate"
        assert MultiStructureTSGuessStrategy.metadata.requires_multiple_structures is True

    def test_mock_backend_rejected_and_input_validation(
        self, reactant_product_pair, water_molecule
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="interpolate"
        )
        strategy = MultiStructureTSGuessStrategy(explorer)
        with pytest.raises(ValueError, match="not suitable for transition state optimization"):
            strategy.run([reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)

        single = water_molecule.copy()
        with pytest.raises(ValueError, match="requires multiple structures"):
            strategy.run([single])

        with pytest.raises(RuntimeError, match="Failed to evaluate energy"):
            MultiStructureTSGuessStrategy(None).run(
                [reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS
            )


class TestMultiStructureTSCINEBStrategy:
    """Tests for MultiStructureTSCINEBStrategy (ts:cineb)."""

    def test_metadata_validation_and_explain_run(self, reactant_product_pair):
        assert MultiStructureTSCINEBStrategy.metadata.name == "ts:cineb"
        assert MultiStructureTSCINEBStrategy.metadata.requires_multiple_structures is True

        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock", target="ts", strategy="cineb")
        assert explorer.explain_run()["strategy_key"] == "ts:cineb"

        strategy = MultiStructureTSCINEBStrategy(explorer)
        with pytest.raises(ValueError, match="not suitable for transition state optimization"):
            strategy.run([reactant, product], npoints=5, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)
        with pytest.raises(ValueError, match="at least 3 images"):
            strategy.run([reactant, product], npoints=2, fmax=VERY_LOOSE_FMAX, steps=DEFAULT_STEPS)

    def test_run_happy_path_and_record_history_routing(self, reactant_product_pair):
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

        assert result.get("climb") is True
        assert result.get("ts_guess_index") is not None
        assert neb_record_flags == [False]
        assert ts_record_flags == [True]
        assert "search_path" in result and "optimization_trajectory" in result


class TestMultiStructureTSDHSStrategy:
    """Tests for MultiStructureTSDHSStrategy (ts:dhs)."""

    def test_metadata_and_requires_two_structures(self, water_molecule):
        assert MultiStructureTSDHSStrategy.metadata.name == "ts:dhs"
        assert "dhs" in MultiStructureTSDHSStrategy.metadata.aliases

        explorer = Explorer(
            [water_molecule, water_molecule.copy()],
            backend="mock",
            target="ts",
            strategy="dhs",
        )
        with pytest.raises(ValueError, match="multiple structures"):
            MultiStructureTSDHSStrategy(explorer).run([water_molecule], steps=2)

    def test_dhs_attaches_before_ensure_charge_spin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        left = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        right = left.copy()
        right.positions[1, 0] = 1.2
        calls: list[str] = []

        class _Explorer:
            default_charge = 2
            default_spin = 3

        monkeypatch.setattr(
            "famex.strategies.ts_dhs.PathManager.attach_calculators",
            staticmethod(lambda explorer, structures: calls.append("attach")),
        )
        monkeypatch.setattr(
            "famex.strategies.ts_dhs.StrategyUtils.ensure_charge_spin_info",
            staticmethod(lambda atoms, charge=0, spin=1: calls.append("ensure")),
        )
        monkeypatch.setattr(
            "famex.strategies.ts_dhs._euclidean_distance",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("stop-after-setup")),
        )

        with pytest.raises(RuntimeError, match="stop-after-setup"):
            MultiStructureTSDHSStrategy(_Explorer()).run([left, right], steps=1)
        assert calls == ["attach", "ensure", "ensure"]

    def test_distance_decreases_and_stiff_valley_converges(self):
        left = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        right = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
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
        distance_constrained_minimize(moving, pivot, fmax=0.5, max_steps=10, trust_radius=0.1)
        assert _euclidean_distance(left, right) < dist0

        class _StiffValleyCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                assert atoms is not None
                y = atoms.positions[0, 1]
                forces = np.zeros_like(atoms.positions)
                forces[0, 1] = -200.0 * y
                self.results = {"energy": 0.5 * 200.0 * float(y**2), "forces": forces}

        p_atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        m_atom = Atoms("H", positions=[[1.0, 0.3, 0.0]])
        m_atom.calc = _StiffValleyCalc()
        assert distance_constrained_minimize(
            m_atom, p_atom, fmax=0.05, max_steps=40, trust_radius=0.1
        )
        assert abs(float(m_atom.positions[0, 1])) < 1e-3

    def test_dhs_run_step_validation_and_cleanup_forwarding(self, water_molecule):
        reactant = water_molecule.copy()
        product = water_molecule.copy()
        pos = product.get_positions()
        pos[:, 0] += 2.0
        product.set_positions(pos)

        explorer = Explorer([reactant, product], backend="mock", target="ts", strategy="dhs")
        strategy = MultiStructureTSDHSStrategy(explorer)

        with pytest.raises(ValueError, match="step sizes must be positive"):
            strategy.run([reactant, product], large_step=0.0)
        with pytest.raises(ValueError, match="step sizes must be positive"):
            strategy.run([reactant, product], small_step=-0.1)

        captured_ts_kwargs: dict = {}

        def _fake_ts_run(_self, atoms_list, **kwargs):
            captured_ts_kwargs.update(kwargs)
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "converged": True,
                "steps_taken": 2,
            }

        def _attach(_explorer, images):
            for img in images:
                img.calc = EMT()

        with (
            patch("famex.strategies.ts_dhs.LocalTSStrategy.run", _fake_ts_run),
            patch("famex.strategies.ts_dhs.PathManager.attach_calculators", side_effect=_attach),
        ):
            result = strategy.run(
                [reactant, product],
                fmax=0.05,
                steps=0,
                dist_tol=0.1,
                cleanup_frequencies=True,
            )

        assert isinstance(result["optimized_atoms"], Atoms)
        assert result["dhs_converged"] is False
        assert result["converged"] is True
        assert captured_ts_kwargs["cleanup_frequencies"] is True

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from tests.helpers import StandardTestAssertions, h2_atoms


class ConcreteTestStrategy(BaseStrategy):
    metadata = StrategyMetadata(
        name="test:concrete",
        target="test",
        strategy="concrete",
        description="Concrete test strategy",
        aliases=["test", "concrete"],
    )

    def run(self, atoms_list, **kwargs):
        self.validate_inputs(atoms_list)
        optimized = atoms_list[0].copy()
        result = self.prepare_result(optimized, converged=True, steps_taken=10)
        return self._merge_profiler_results(result)


class MultiStructureTestStrategy(ConcreteTestStrategy):
    metadata = StrategyMetadata(
        name="test:multi",
        target="path",
        strategy="multi",
        description="Multi-structure test strategy",
        aliases=["multi"],
        requires_multiple_structures=True,
    )


class TestBaseStrategy:
    def test_metadata_defaults_and_equality(self):
        m1 = StrategyMetadata("test:s", "test", "s", "Desc", ["a"])
        m2 = StrategyMetadata("test:s", "test", "s", "Desc", ["a"])
        assert m1 == m2
        assert m1.requires_multiple_structures is False
        assert MultiStructureTestStrategy.metadata.requires_multiple_structures is True

    def test_validate_inputs_errors_and_multi_structure(self):
        strategy = ConcreteTestStrategy(object())
        h2 = h2_atoms()
        strategy.validate_inputs([h2])

        with pytest.raises(ValueError, match="No atoms provided"):
            strategy.validate_inputs([])

        periodic = h2_atoms()
        periodic.set_cell([10, 10, 10])
        periodic.set_pbc(True)
        with pytest.raises(ValueError, match="non-periodic"):
            strategy.validate_inputs([periodic])

        multi = MultiStructureTestStrategy(object())
        with pytest.raises(ValueError, match="requires multiple structures"):
            multi.validate_inputs([h2])

        h2_b = h2_atoms(1.1)
        multi.validate_inputs([h2, h2_b])

        with pytest.raises(ValueError, match="Element mismatch"):
            multi.validate_inputs([h2, Atoms("He2", positions=[[0, 0, 0], [1.0, 0, 0]])])

        h2_c1 = h2.copy()
        h2_c2 = h2_b.copy()
        h2_c1.info["charge"] = 0
        h2_c2.info["charge"] = 1
        with pytest.raises(ValueError, match="Inconsistent explicit charges"):
            multi.validate_inputs([h2_c1, h2_c2])

    def test_prepare_result_standard_numpy_scalars_and_custom_types(self):
        strategy = ConcreteTestStrategy(object())
        atoms = Atoms("H2")
        atoms_list = [Atoms("H2"), Atoms("H2")]

        class _Custom:
            def __str__(self) -> str:
                return "custom-repr"

        arr = np.array([1.0, 2.0])
        res = strategy.prepare_result(
            atoms,
            converged=np.bool_(True),
            steps_taken=np.int64(5),
            energy=np.float32(-1.25),
            metadata={"key": "value"},
            pair=(1, 2),
            values=arr,
            custom=_Custom(),
        )
        assert res["optimized_atoms"] == atoms
        assert res["strategy"] == "test:concrete"
        assert res["converged"] is True
        assert type(res["converged"]) is bool
        assert res["steps_taken"] == 5
        assert type(res["steps_taken"]) is int
        assert res["energy"] == -1.25
        assert type(res["energy"]) is float
        assert res["metadata"] == {"key": "value"}
        assert res["pair"] == (1, 2)
        assert res["values"] is arr
        assert res["custom"] == "custom-repr"

        res_list = strategy.prepare_result(atoms_list, converged=True)
        assert res_list["optimized_atoms"] == atoms_list

    def test_merge_profiler_results_and_run(self):
        class MockProfiler:
            def get_summary(self):
                return {"time": 1.0, "memory": 100}

        bare = ConcreteTestStrategy(object())
        assert "performance" not in bare._merge_profiler_results({"x": 1})

        with_prof = ConcreteTestStrategy(object(), profiler=MockProfiler())  # type: ignore[arg-type]
        result = with_prof.run([Atoms("H2")])
        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=True, min_steps=10
        )
        assert result["strategy"] == "test:concrete"
        assert result["steps_taken"] == 10
        assert result["performance"] == {"time": 1.0, "memory": 100}

        with pytest.raises(ValueError, match="No atoms provided"):
            bare.run([])

"""Tests for require_ts resolution and enforcement across TS strategies."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ase import Atoms

from famex.core.exceptions import TSValidationError
from famex.core.explorer import Explorer
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
from famex.strategies.helpers import enforce_require_ts, ts_has_one_imaginary_mode
from famex.strategies.interpolate import MultiStructureTSGuessStrategy
from famex.strategies.local import LocalTSStrategy
from famex.strategies.neb import MultiStructureTSCINEBStrategy
from famex.strategies.ts_dhs import MultiStructureTSDHSStrategy
from tests.helpers import h2_atoms, water_c2v_atoms


def _run_local_ts_with_stubbed_freq(
    atoms: Atoms | list[Atoms],
    freq: dict[str, Any] | list[dict[str, Any]],
    *,
    ts_kwargs: dict[str, Any] | None = None,
    run_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    atoms_list = [atoms] if isinstance(atoms, Atoms) else list(atoms)
    freq_list = [freq] if isinstance(freq, dict) else list(freq)
    n = len(atoms_list)
    explorer = Explorer(
        atoms, backend="mock", target="ts", strategy="local", ts_kwargs=ts_kwargs or {}
    )
    strategy = LocalTSStrategy(explorer)
    with (
        patch("famex.strategies.helpers.validate_ts_optimization_setup"),
        patch(
            "famex.strategies.local.run_local_optimization_pass",
            return_value=(atoms_list, [1] * n, [True] * n, []),
        ),
        patch(
            "famex.strategies.local._run_post_optimization_frequencies",
            return_value=(freq_list, [None] * n),
        ),
    ):
        return strategy.run(atoms_list, **(run_kwargs or {}))


class TestRequireTsHelpers:
    @pytest.mark.parametrize(
        ("freq", "expected"),
        [
            (None, False),
            ({"is_ts": True}, True),
            ({"is_ts": False}, False),
            ({"ts_analysis": {"n_imaginary_frequencies": 1}}, True),
            ({"ts_analysis": {"n_imaginary_frequencies": 0}}, False),
            ({"ts_analysis": {"n_imaginary_frequencies": 2}}, False),
            ({"ts_analysis": {"is_transition_state": True}}, True),
            ({"is_ts": True, "ts_analysis": {"n_imaginary_frequencies": 0}}, False),
            ({"is_ts": True, "ts_analysis": {"n_imaginary_frequencies": 2}}, False),
        ],
    )
    def test_ts_has_one_imaginary_mode(self, freq, expected) -> None:
        assert ts_has_one_imaginary_mode(freq) is expected

    def test_enforce_require_ts_cases(self) -> None:
        with pytest.raises(TSValidationError, match="require_ts=True"):
            enforce_require_ts(
                require_ts=True,
                atoms=water_c2v_atoms(),
                explorer=MagicMock(),
                freq_analysis={"is_ts": False, "n_imaginary_frequencies": 0},
                check_converged=True,
            )

        with pytest.raises(TSValidationError, match="failed to converge"):
            enforce_require_ts(
                require_ts=True,
                atoms=water_c2v_atoms(),
                explorer=MagicMock(),
                freq_analysis={"is_ts": True},
                check_converged=False,
            )

        freq = {"is_ts": False}
        assert (
            enforce_require_ts(
                require_ts=False, atoms=water_c2v_atoms(), explorer=MagicMock(), freq_analysis=freq
            )
            is freq
        )

        explorer = MagicMock()
        explorer.calculate_frequencies.return_value = {"is_ts": True, "n_imaginary_frequencies": 1}
        result = enforce_require_ts(
            require_ts=True,
            atoms=water_c2v_atoms(),
            explorer=explorer,
            freq_analysis=None,
            check_converged=True,
        )
        explorer.calculate_frequencies.assert_called_once()
        assert result is not None
        assert result["is_ts"] is True


class TestLocalTSRequireTs:
    def test_raises_or_passes_based_on_require_ts_and_explorer_ts_kwargs(self) -> None:
        atoms = water_c2v_atoms()
        not_saddle = {"is_ts": False, "n_imaginary_frequencies": 0}

        with pytest.raises(TSValidationError, match="require_ts=True"):
            _run_local_ts_with_stubbed_freq(
                atoms, not_saddle, ts_kwargs={"require_ts": False}, run_kwargs={"require_ts": True}
            )

        res_ok = _run_local_ts_with_stubbed_freq(
            atoms, not_saddle, run_kwargs={"require_ts": False}
        )
        assert res_ok["optimized_atoms"] is atoms
        assert _run_local_ts_with_stubbed_freq(atoms, not_saddle)["optimized_atoms"] is atoms

        with pytest.raises(TSValidationError, match="require_ts=True"):
            _run_local_ts_with_stubbed_freq(
                atoms,
                {"is_ts": False, "ts_analysis": {"n_imaginary_frequencies": 2}},
                ts_kwargs={"require_ts": True},
            )

        a1, a2 = h2_atoms(0.8, axis="z"), h2_atoms(1.0, axis="z")
        with pytest.raises(TSValidationError, match="require_ts=True"):
            _run_local_ts_with_stubbed_freq(
                [a1, a2],
                [
                    {"is_ts": True, "n_imaginary_frequencies": 1},
                    {"is_ts": False, "n_imaginary_frequencies": 0},
                ],
                run_kwargs={"require_ts": True},
            )


class TestMultiStructureRequireTs:
    @pytest.mark.parametrize(
        ("strategy_cls", "strategy_name", "run_kwargs"),
        [
            (MultiStructureTSGuessStrategy, "interpolate", {"npoints": 3, "steps": 1}),
            (
                MultiStructureGrowingStringStrategy,
                "growing_string",
                {
                    "npoints": 4,
                    "steps": 2,
                    "optimize_endpoints": False,
                    "refine_ts": True,
                    "require_ts": True,
                },
            ),
            (
                MultiStructureTSCINEBStrategy,
                "cineb",
                {"npoints": 3, "steps": 1, "require_ts": True},
            ),
            (MultiStructureTSDHSStrategy, "dhs", {"steps": 1, "require_ts": True}),
        ],
        ids=["interpolate", "growing_string", "cineb", "dhs"],
    )
    def test_multi_structure_strategies_enforce_require_ts(
        self, strategy_cls: type[Any], strategy_name: str, run_kwargs: dict[str, Any]
    ) -> None:
        r, p = h2_atoms(0.74), h2_atoms(1.5)
        explorer = Explorer(
            [r, p],
            backend="mock",
            target="ts",
            strategy=strategy_name,
            ts_kwargs={"require_ts": True},
        )
        non_ts = {
            "optimized_atoms": r,
            "converged": True,
            "strategy": "ts:local",
            "steps_taken": 1,
            "frequency_analysis": {"is_ts": False, "ts_analysis": {"n_imaginary_frequencies": 0}},
        }
        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(LocalTSStrategy, "run", return_value=non_ts),
            pytest.raises(TSValidationError, match="require_ts=True"),
        ):
            strategy_cls(explorer).run([r, p], **run_kwargs)

    def test_growing_string_passes_require_ts_false_to_local_refinement(self) -> None:
        r, p = h2_atoms(0.7), h2_atoms(1.5)
        explorer = Explorer(
            [r, p],
            backend="mock",
            target="ts",
            strategy="growing_string",
            ts_kwargs={"require_ts": True},
        )
        captured_kwargs: list[dict[str, Any]] = []

        def _fake_local_ok(*_a: Any, **kw: Any) -> dict[str, Any]:
            captured_kwargs.append(dict(kw))
            return {
                "optimized_atoms": r,
                "converged": True,
                "strategy": "ts:local",
                "steps_taken": 1,
                "frequency_analysis": {
                    "is_ts": True,
                    "ts_analysis": {"n_imaginary_frequencies": 1},
                },
            }

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(LocalTSStrategy, "run", side_effect=_fake_local_ok),
        ):
            result = MultiStructureGrowingStringStrategy(explorer).run(
                [r, p],
                npoints=4,
                steps=2,
                optimize_endpoints=False,
                refine_ts=True,
                require_ts=True,
            )
        assert captured_kwargs
        assert all(kw.get("require_ts") is False for kw in captured_kwargs)
        assert result.get("is_ts") is True

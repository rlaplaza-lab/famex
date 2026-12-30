"""Tests for require_ts resolution and enforcement across TS strategies."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ase import Atoms

from famex.core.exceptions import TSValidationError
from famex.core.explorer import Explorer
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
from famex.strategies.helpers import (
    build_optimizer_kwargs,
    enforce_require_ts,
    resolve_require_ts,
    ts_has_one_imaginary_mode,
)
from famex.strategies.interpolate import MultiStructureTSGuessStrategy
from famex.strategies.local import LocalTSStrategy
from tests.helpers import h2_atoms, water_c2v_atoms


def _run_local_ts_with_stubbed_freq(
    atoms: Atoms,
    freq: dict[str, Any],
    *,
    ts_kwargs: dict[str, Any] | None = None,
    run_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    explorer = Explorer(
        atoms, backend="mock", target="ts", strategy="local", ts_kwargs=ts_kwargs or {}
    )
    strategy = LocalTSStrategy(explorer)
    with (
        patch("famex.strategies.helpers.validate_ts_optimization_setup"),
        patch(
            "famex.strategies.helpers.run_local_optimization_pass",
            return_value=([atoms], [1], [True], []),
        ),
        patch(
            "famex.strategies.helpers._run_post_optimization_frequencies",
            return_value=([freq], [None]),
        ),
    ):
        return strategy.run([atoms], **(run_kwargs or {}))


class TestRequireTsHelpers:
    def test_resolve_require_ts(self) -> None:
        explorer = MagicMock(ts_kwargs={"require_ts": False})
        assert resolve_require_ts(True, explorer) is True
        explorer.ts_kwargs = {"require_ts": True}
        assert resolve_require_ts(None, explorer) is True
        explorer.ts_kwargs = {}
        assert resolve_require_ts(None, explorer) is False

    @pytest.mark.parametrize(
        ("freq", "expected"),
        [
            (None, False),
            ({"is_ts": True}, True),
            ({"n_imaginary_frequencies": 1}, True),
            ({"n_imaginary_frequencies": 0}, False),
            ({"n_imaginary_frequencies": 2}, False),
            ({"is_ts": True, "n_imaginary_frequencies": 0}, False),
            ({"is_ts": True, "n_imaginary_frequencies": 2}, False),
            ({"ts_analysis": {"is_transition_state": True}}, True),
            ({"is_ts": True, "ts_analysis": {"n_imaginary_frequencies": 0}}, False),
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
        assert result is not None and result["is_ts"] is True


class TestLocalTSRequireTs:
    def test_raises_or_passes_based_on_require_ts_and_explorer_ts_kwargs(self) -> None:
        atoms = water_c2v_atoms()
        not_saddle = {"is_ts": False, "n_imaginary_frequencies": 0}

        with pytest.raises(TSValidationError, match="require_ts=True"):
            _run_local_ts_with_stubbed_freq(atoms, not_saddle, run_kwargs={"require_ts": True})

        res_ok = _run_local_ts_with_stubbed_freq(
            atoms, not_saddle, run_kwargs={"require_ts": False}
        )
        assert res_ok["optimized_atoms"] is atoms

        with pytest.raises(TSValidationError, match="require_ts=True"):
            _run_local_ts_with_stubbed_freq(
                atoms,
                {"is_ts": False, "n_imaginary_frequencies": 2},
                ts_kwargs={"require_ts": True},
            )

    def test_require_ts_stripped_from_optimizer_kwargs(self) -> None:
        explorer = Explorer(
            water_c2v_atoms(),
            backend="mock",
            target="ts",
            strategy="local",
            ts_kwargs={"require_ts": True, "trust_radius": 0.02},
        )
        opt_kwargs = build_optimizer_kwargs("rfo", explorer, target="ts")
        assert "require_ts" not in opt_kwargs and opt_kwargs["trust_radius"] == 0.02


class TestMultiStructureRequireTs:
    def test_interpolate_inherits_require_ts(self) -> None:
        reactant = water_c2v_atoms()
        product = reactant.copy()
        product.positions[0, 0] += 0.1
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="interpolate",
            ts_kwargs={"require_ts": True},
        )
        with (
            patch(
                "famex.strategies.interpolate.interpolate_and_preflight",
                return_value=[reactant, product],
            ),
            patch("famex.strategies.interpolate.PathManager") as mock_pm,
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch(
                "famex.strategies.helpers.run_local_optimization_pass",
                return_value=([reactant], [1], [True], []),
            ),
            patch(
                "famex.strategies.helpers._run_post_optimization_frequencies",
                return_value=([{"is_ts": False, "n_imaginary_frequencies": 0}], [None]),
            ),
            pytest.raises(TSValidationError, match="require_ts=True"),
        ):
            mock_pm.find_ts_guess.return_value = (reactant, 0)
            MultiStructureTSGuessStrategy(explorer).run([reactant, product], npoints=3, steps=1)

    def test_growing_string_passes_require_ts_false_and_enforces_after_refinement(self) -> None:
        reactant, product = h2_atoms(0.7), h2_atoms(1.5)
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
            ts_kwargs={"require_ts": True},
        )
        captured_kwargs: list[dict[str, Any]] = []

        def _fake_local_ok(*_a: Any, **kw: Any) -> dict[str, Any]:
            captured_kwargs.append(dict(kw))
            return {
                "optimized_atoms": reactant,
                "converged": True,
                "strategy": "ts:local",
                "steps_taken": 1,
                "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
            }

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(LocalTSStrategy, "run", side_effect=_fake_local_ok),
        ):
            result = MultiStructureGrowingStringStrategy(explorer).run(
                [reactant, product],
                npoints=4,
                steps=2,
                optimize_endpoints=False,
                refine_ts=True,
                require_ts=True,
            )
        assert captured_kwargs and all(kw.get("require_ts") is False for kw in captured_kwargs)
        assert result.get("is_ts") is True

        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(
                LocalTSStrategy,
                "run",
                return_value={
                    "optimized_atoms": reactant,
                    "converged": True,
                    "strategy": "ts:local",
                    "steps_taken": 1,
                    "frequency_analysis": {"is_ts": False, "n_imaginary_frequencies": 0},
                },
            ),
            pytest.raises(TSValidationError, match="require_ts=True"),
        ):
            MultiStructureGrowingStringStrategy(explorer).run(
                [reactant, product],
                npoints=4,
                steps=2,
                optimize_endpoints=False,
                refine_ts=True,
                require_ts=True,
            )

    def test_cineb_and_dhs_enforce_require_ts(self) -> None:
        """Exercise require_ts=True on ts:cineb and ts:dhs (#62)."""
        from famex.strategies.neb import MultiStructureTSCINEBStrategy
        from famex.strategies.ts_dhs import MultiStructureTSDHSStrategy

        r, p = h2_atoms(0.74), h2_atoms(1.5)
        non_ts = {
            "optimized_atoms": r,
            "converged": True,
            "strategy": "ts:local",
            "steps_taken": 1,
            "frequency_analysis": {"is_ts": False, "n_imaginary_frequencies": 0},
        }
        exp_cineb = Explorer(
            [r, p], backend="mock", target="ts", strategy="cineb", ts_kwargs={"require_ts": True}
        )
        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(LocalTSStrategy, "run", return_value=non_ts),
            pytest.raises(TSValidationError, match="require_ts=True"),
        ):
            MultiStructureTSCINEBStrategy(exp_cineb).run(
                [r, p], npoints=3, steps=1, require_ts=True
            )

        exp_dhs = Explorer(
            [r, p], backend="mock", target="ts", strategy="dhs", ts_kwargs={"require_ts": True}
        )
        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(LocalTSStrategy, "run", return_value=non_ts),
            pytest.raises(TSValidationError, match="require_ts=True"),
        ):
            MultiStructureTSDHSStrategy(exp_dhs).run([r, p], steps=1, require_ts=True)

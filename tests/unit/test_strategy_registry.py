"""Unit tests for StrategyRegistry and the global REGISTRY instance."""

from __future__ import annotations

import pytest

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.exceptions import StrategyError, StrategyNotFoundError
from famex.core.registry import REGISTRY, StrategyRegistry


def _make_strategy(
    name: str = "test:strategy",
    *,
    target: str = "test",
    strategy: str = "strategy",
    description: str = "Test",
    aliases: list[str] | None = None,
) -> type[BaseStrategy]:
    resolved_aliases = ["test"] if aliases is None else aliases

    class _Strategy(BaseStrategy):
        metadata = StrategyMetadata(
            name=name,
            target=target,
            strategy=strategy,
            description=description,
            aliases=resolved_aliases,
        )

        def run(self, atoms_list, **kwargs):
            return {"optimized_atoms": atoms_list[0]}

    return _Strategy


@pytest.fixture
def strategy_registry() -> StrategyRegistry:
    return StrategyRegistry()


class TestStrategyRegistry:
    def test_registry_init_bool_contains_and_register(self, strategy_registry: StrategyRegistry):
        assert "__bool__" not in StrategyRegistry.__dict__
        assert bool(strategy_registry) is False
        assert len(strategy_registry) == 0
        assert "test:strategy" not in strategy_registry
        assert 123 not in strategy_registry

        strat = _make_strategy(aliases=["test", "alias1", "alias2"])
        strategy_registry.register(strat)

        assert bool(strategy_registry) is True
        for key in ("test:strategy", "test", "alias1", "alias2"):
            assert key in strategy_registry
            assert strategy_registry.get(key) is strat
        assert "unknown" not in strategy_registry

    def test_register_strategy_missing_metadata(self, strategy_registry: StrategyRegistry):
        class BadStrategy:
            pass

        with pytest.raises(StrategyError, match="missing metadata"):
            strategy_registry.register(BadStrategy)  # type: ignore[arg-type]

    def test_register_strategy_duplicate_alias_and_primary_name(
        self, strategy_registry: StrategyRegistry
    ):
        s1 = _make_strategy(name="test:strategy1", strategy="strategy1", aliases=["common"])
        s2 = _make_strategy(name="test:strategy2", strategy="strategy2", aliases=["common"])
        strategy_registry.register(s1)

        with pytest.raises(StrategyError, match="already registered"):
            strategy_registry.register(s2)
        assert "test:strategy2" not in strategy_registry

        s_dup = _make_strategy(name="test:strategy1", aliases=["a2"])
        with pytest.raises(StrategyError, match="already registered"):
            strategy_registry.register(s_dup)
        assert strategy_registry.get("test:strategy1") is s1
        assert "a2" not in strategy_registry

    def test_register_alias_equal_to_canonical_name(self, strategy_registry: StrategyRegistry):
        strat = _make_strategy(name="test:self", aliases=["test:self", "other"])
        strategy_registry.register(strat)
        assert strategy_registry.get("test:self") is strat
        assert strategy_registry.get("other") is strat

    def test_get_strategy_not_found_reports_canonical_only(
        self, strategy_registry: StrategyRegistry
    ):
        strategy_registry.register(_make_strategy(name="test:one", aliases=["a1", "a2"]))
        with pytest.raises(StrategyNotFoundError, match="No strategy found") as exc:
            strategy_registry.get("nonexistent")
        assert exc.value.available_strategies == ["test:one"]

    def test_list_strategies_returns_canonical_entries_without_alias_duplicates(
        self, strategy_registry: StrategyRegistry
    ):
        s1 = _make_strategy(
            name="test:strategy1", strategy="strategy1", aliases=["test1", "extra1"]
        )
        s2 = _make_strategy(
            name="other:strategy2", target="other", strategy="strategy2", aliases=["test2"]
        )
        strategy_registry.register(s1)
        strategy_registry.register(s2)

        all_strategies = strategy_registry.list_strategies()
        assert set(all_strategies) == {"test:strategy1", "other:strategy2"}
        assert all_strategies["test:strategy1"].name == "test:strategy1"
        assert set(strategy_registry.list_strategies(target="other")) == {"other:strategy2"}


class TestGlobalRegistry:
    def test_global_registry_has_registered_strategies(self):
        import famex.strategies  # noqa: F401

        assert isinstance(REGISTRY, StrategyRegistry)
        strategies = REGISTRY.list_strategies()
        assert set(strategies) == {
            "minima:dock",
            "minima:global",
            "minima:interpolate",
            "minima:local",
            "path:cineb",
            "path:interpolate",
            "path:irc",
            "path:neb",
            "ts:cineb",
            "ts:dhs",
            "ts:growing_string",
            "ts:interpolate",
            "ts:local",
        }
        for removed in (
            "local:minima",
            "local-minima",
            "local:ts",
            "local-ts",
            "minima:conformers",
            "local:irc",
            "local-irc",
        ):
            assert removed not in REGISTRY

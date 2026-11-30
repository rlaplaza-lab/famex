"""Strategy registry for FAMEX Explorer.

This module provides the StrategyRegistry class for managing strategy classes
and their registration.
"""

from __future__ import annotations

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.exceptions import StrategyError, StrategyNotFoundError
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class StrategyRegistry:
    """Registry for strategy classes.

    Manages registration and lookup of strategy classes by name or alias.
    """

    def __init__(self) -> None:
        """Initialize empty registry."""
        self._strategies: dict[str, type[BaseStrategy]] = {}

    def register(self, strategy_class: type[BaseStrategy]) -> None:
        """Register strategy by class.

        Parameters
        ----------
        strategy_class : type[BaseStrategy]
            Strategy class to register

        Raises
        ------
        StrategyError
            If strategy class is missing metadata or an alias collides

        """
        if not hasattr(strategy_class, "metadata"):
            msg = f"Strategy class {strategy_class.__name__} missing metadata"
            raise StrategyError(msg)

        meta = strategy_class.metadata
        logger.debug("Registering strategy: %s (aliases: %s)", meta.name, meta.aliases)

        keys = [meta.name, *(a for a in meta.aliases if a != meta.name)]
        for key in keys:
            if key in self._strategies:
                kind = "Strategy name" if key == meta.name else "Alias"
                msg = (
                    f"{kind} '{key}' already registered "
                    f"(existing strategy: {self._strategies[key].__name__})"
                )
                raise StrategyError(msg)
        for key in keys:
            self._strategies[key] = strategy_class

    def get(self, strategy_name: str) -> type[BaseStrategy]:
        """Get strategy by name or alias.

        Parameters
        ----------
        strategy_name : str
            Strategy name (e.g., "minima:local") or alias (e.g., "neb")

        Returns
        -------
        type[BaseStrategy]
            Strategy class

        Raises
        ------
        StrategyNotFoundError
            If strategy not found

        """
        if strategy_name not in self._strategies:
            available = sorted(
                {name for name, cls in self._strategies.items() if name == cls.metadata.name}
            )
            logger.error("Strategy '%s' not found. Available: %s", strategy_name, available)
            raise StrategyNotFoundError(strategy_name, available)
        logger.debug(
            "Retrieved strategy '%s': %s",
            strategy_name,
            self._strategies[strategy_name].__name__,
        )
        return self._strategies[strategy_name]

    def list_strategies(
        self,
        target: str | None = None,
        strategy: str | None = None,
    ) -> dict[str, StrategyMetadata]:
        """List all registered strategies, optionally filtered.

        Parameters
        ----------
        target : str, optional
            Filter by target type ("minima", "ts", "path")
        strategy : str, optional
            Filter by strategy type ("local", "neb", "cineb", etc.)

        Returns
        -------
        dict[str, StrategyMetadata]
            Dictionary mapping strategy names to metadata

        """
        seen = set()
        result = {}
        for cls in self._strategies.values():
            meta = cls.metadata
            if meta.name not in seen:
                # Apply filters if specified
                if target is not None and meta.target != target:
                    continue
                if strategy is not None and meta.strategy != strategy:
                    continue
                result[meta.name] = meta
                seen.add(meta.name)
        return result


# Global registry instance
REGISTRY = StrategyRegistry()

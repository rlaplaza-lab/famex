"""Custom exceptions for FAMEX."""

from __future__ import annotations

from typing import Any

CALCULATION_ERRORS = (RuntimeError, ValueError, OSError)


class FAMEXError(Exception):
    """General FAMEX error with an optional suggestion."""

    def __init__(self, message: str, suggestion: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion

    def __str__(self) -> str:
        if self.suggestion:
            return f"{self.message}\n\n💡 Suggestion: {self.suggestion}"
        return self.message

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.message, self.suggestion))


class BackendError(FAMEXError, ImportError):
    """Raised when a requested backend is unavailable (also an ``ImportError``)."""

    def __init__(self, backend: str, available: list[str], operation: str) -> None:
        if available:
            suggestion = f"Available backends: {', '.join(available)}"
        else:
            suggestion = (
                "No backends are currently available. "
                "Install at least one backend (e.g., pip install famex[aimnet])."
            )
        message = f"Backend '{backend}' is not available for {operation}."
        FAMEXError.__init__(self, message, suggestion=suggestion)
        self.backend = backend
        self.available_backends = available
        self.operation = operation

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.backend, self.available_backends, self.operation))


class DependencyError(FAMEXError, ImportError):
    """Raised when an optional dependency is missing (also an ``ImportError``)."""

    def __init__(self, dependency: str, purpose: str, install_command: str) -> None:
        message = f"Missing dependency '{dependency}' required for {purpose}."
        suggestion = f"Install with: {install_command}"
        FAMEXError.__init__(self, message, suggestion=suggestion)
        self.dependency = dependency
        self.purpose = purpose
        self.install_command = install_command

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.dependency, self.purpose, self.install_command))


class DownloadError(FAMEXError):
    """Raised when an HTTP download fails after retries."""


class ConfigurationError(FAMEXError, ValueError):
    """Raised when user-supplied configuration or CLI options are invalid."""


class StrategyError(FAMEXError):
    """Base exception for strategy-related errors."""


class TSValidationError(StrategyError, RuntimeError):
    """Raised when ``require_ts=True`` validation fails."""


class StrategyNotFoundError(StrategyError):
    """Raised when a requested strategy is not found in the registry."""

    def __init__(
        self,
        strategy_name: str,
        available_strategies: list[str] | None = None,
    ) -> None:
        self.strategy_name = strategy_name
        self.available_strategies = available_strategies or []
        msg = f"No strategy found for '{strategy_name}'"
        if self.available_strategies:
            msg += f". Available strategies: {sorted(self.available_strategies)}"
        super().__init__(msg)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.strategy_name, self.available_strategies))

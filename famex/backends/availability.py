"""Dependency-based backend availability checking for FAMEX."""

from __future__ import annotations

import threading

from famex.backends.constants import (
    ALL_BACKENDS,
    BACKEND_MOCK,
    BACKEND_PACKAGE_NAMES,
    BACKEND_REQUIREMENTS,
    ML_BACKENDS,
    format_install_command,
)
from famex.backends.dependencies import deps
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class BackendAvailabilityChecker:
    """Fast, dependency-based backend availability checker."""

    def __init__(self) -> None:
        self._reason_cache: dict[str, str | None] = {}
        self._generation = 0
        self._deps_env_generation: int = deps.env_generation
        self._lock = threading.RLock()

    def _check_import_compatibility(self, backend: str) -> str | None:
        from famex.backends.registry import calculator_registry

        load_err = calculator_registry.get_load_error(backend)
        return f"{type(load_err).__name__}: {load_err}" if load_err is not None else None

    def _unavailable_reason(self, backend: str) -> str | None:
        """Return an unavailability reason, or ``None`` when the backend is usable."""
        backend_key = backend.strip().lower()
        current_env_gen = deps.env_generation
        with self._lock:
            if current_env_gen != self._deps_env_generation:
                self._deps_env_generation = current_env_gen
                self._generation += 1
                self._reason_cache.clear()
            if backend_key in self._reason_cache:
                return self._reason_cache[backend_key]
            gen = self._generation

        reason: str | None = None
        if backend_key == BACKEND_MOCK:
            reason = None
        elif backend_key not in ALL_BACKENDS:
            from famex.backends.registry import calculator_registry

            if not calculator_registry.is_registered(backend_key):
                reason = f"Unknown backend: {backend_key}"
        else:
            required = BACKEND_REQUIREMENTS.get(backend_key, ())
            pkg_names = BACKEND_PACKAGE_NAMES.get(backend_key, required)
            missing = [
                pkg_name
                for req, pkg_name in zip(required, pkg_names, strict=True)
                if not deps.has(req)
            ]
            if missing:
                reason = f"Missing dependencies: {', '.join(missing)}"
            elif import_error := self._check_import_compatibility(backend_key):
                reason = f"Import issue: {import_error}"

        with self._lock:
            if self._generation == gen:
                self._reason_cache[backend_key] = reason
        return reason

    def is_backend_available(self, backend: str) -> bool:
        return self._unavailable_reason(backend) is None

    def get_availability_reason(self, backend: str) -> str:
        if backend.strip().lower() == BACKEND_MOCK:
            return "Always available"
        reason = self._unavailable_reason(backend)
        return "Available" if reason is None else reason

    def get_available_backends(self, include_mock: bool = True) -> list[str]:
        from famex.backends.registry import calculator_registry

        candidates = (
            list(ALL_BACKENDS) if include_mock else [b for b in ALL_BACKENDS if b != BACKEND_MOCK]
        )
        for custom in calculator_registry.registered_backends():
            if custom not in candidates and (include_mock or custom != BACKEND_MOCK):
                candidates.append(custom)
        return [b for b in candidates if self.is_backend_available(b)]

    def clear_cache(self) -> None:
        with self._lock:
            self._generation += 1
            self._deps_env_generation = deps.env_generation
            self._reason_cache.clear()


_checker = BackendAvailabilityChecker()


def is_backend_available(backend: str) -> bool:
    """Check whether a backend can be used in this environment."""
    return _checker.is_backend_available(backend)


def get_availability_reason(backend: str) -> str:
    """Explain why a backend is or isn't available."""
    return _checker.get_availability_reason(backend)


def get_available_backends(include_mock: bool = True) -> list[str]:
    """List the backends that can be used in this environment."""
    return _checker.get_available_backends(include_mock)


def _clear_reason_cache() -> None:
    """Invalidate only the backend availability reason cache (preserving deps/CUDA probes)."""
    _checker.clear_cache()


def clear_availability_cache(*, clear_load_errors: bool = True) -> None:
    """Clear the availability cache, dependency sentinel cache, and CUDA probe cache."""
    from famex.backends.registry import calculator_registry
    from famex.utils.device import is_cuda_available

    deps.clear_failed_cache()
    if clear_load_errors:
        calculator_registry.clear_load_errors()
    is_cuda_available.cache_clear()
    _checker.clear_cache()


def get_backend_error_message(backend: str) -> str:
    """Get a clear error message explaining backend availability."""
    backend_key = backend.strip().lower()
    if backend_key == BACKEND_MOCK:
        return f"Backend '{backend}': Always available"
    reason = _checker._unavailable_reason(backend_key)
    if reason is None:
        return f"Backend '{backend}': Available"
    if backend_key not in ALL_BACKENDS:
        return f"Backend '{backend}' is not available.\nReason: {reason}"
    return (
        f"Backend '{backend}' is not available.\nReason: {reason}\n"
        f"Install with: {format_install_command(backend_key)}"
    )


def get_available_ml_backends(verbose: bool = False) -> list[str]:
    """Get list of ML backends that are available (excludes mock, tblite, and pyscf)."""
    available = [b for b in ML_BACKENDS if is_backend_available(b)]
    if verbose:
        for backend in ML_BACKENDS:
            if backend in available:
                logger.info("  %s", backend)
            else:
                logger.info("  %s (%s)", backend, get_availability_reason(backend))
    return available


def filter_available_backends(requested_backends: list[str], verbose: bool = False) -> list[str]:
    """Filter a list of requested backends to only include those that are available."""
    available = [b for b in requested_backends if is_backend_available(b)]
    unavailable = [b for b in requested_backends if b not in available]
    if verbose and unavailable:
        logger.info("Unavailable backends (skipped): %s", unavailable)
    if verbose and available:
        logger.info("Available backends: %s", available)
    return available

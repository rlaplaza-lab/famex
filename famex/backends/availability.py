"""Dependency-based backend availability checking for FAMEX."""

from __future__ import annotations

import threading

from famex.backends.constants import (
    ALL_BACKENDS,
    BACKEND_MOCK,
    BACKEND_PACKAGE_NAMES,
    BACKEND_REQUIREMENTS,
    normalize_backend_name,
)
from famex.backends.dependencies import deps


class BackendAvailabilityChecker:
    """Fast, dependency-based backend availability checker."""

    def __init__(self) -> None:
        self._reason_cache: dict[str, str | None] = {}
        self._generation = 0
        self._deps_env_generation: int = deps.env_generation
        self._lock = threading.RLock()

    def _unavailable_reason(self, backend: str) -> str | None:
        """Return an unavailability reason, or ``None`` when the backend is usable."""
        backend_key = normalize_backend_name(backend)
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
        if backend_key != BACKEND_MOCK:
            from famex.backends.registry import calculator_registry

            if calculator_registry.is_custom_registered(backend_key):
                reason = None
            elif backend_key not in ALL_BACKENDS:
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
                elif (load_err := calculator_registry.get_load_error(backend_key)) is not None:
                    reason = f"Import issue: {type(load_err).__name__}: {load_err}"

        with self._lock:
            if self._generation == gen:
                self._reason_cache[backend_key] = reason
        return reason

    def is_backend_available(self, backend: str) -> bool:
        """Check whether a backend can be used in this environment."""
        return self._unavailable_reason(backend) is None

    def get_availability_reason(self, backend: str) -> str:
        """Explain why a backend is or isn't available."""
        if normalize_backend_name(backend) == BACKEND_MOCK:
            return "Always available"
        reason = self._unavailable_reason(backend)
        return "Available" if reason is None else reason

    def get_available_backends(self, include_mock: bool = True) -> list[str]:
        """List the backends that can be used in this environment."""
        from famex.backends.registry import calculator_registry

        candidates = [b for b in ALL_BACKENDS if include_mock or b != BACKEND_MOCK]
        for custom in calculator_registry.registered_backends():
            if custom not in candidates and (include_mock or custom != BACKEND_MOCK):
                candidates.append(custom)
        return [b for b in candidates if self.is_backend_available(b)]

    def clear_cache(self) -> None:
        """Invalidate the backend availability reason cache."""
        with self._lock:
            self._generation += 1
            self._deps_env_generation = deps.env_generation
            self._reason_cache.clear()


_checker = BackendAvailabilityChecker()
is_backend_available = _checker.is_backend_available
get_availability_reason = _checker.get_availability_reason
get_available_backends = _checker.get_available_backends
clear_reason_cache = _checker.clear_cache


def clear_availability_cache() -> None:
    """Clear the availability cache, dependency sentinel cache, and CUDA probe cache."""
    from famex.backends.registry import calculator_registry
    from famex.utils.device import is_cuda_available

    deps.clear_failed_cache()
    calculator_registry.clear_load_errors()
    is_cuda_available.cache_clear()
    _checker.clear_cache()

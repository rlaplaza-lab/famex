"""In-memory bounded LRU calculator cache for FAMEX backends.

Note: SO3LR calculators are excluded from caching due to internal JAX vmap
state issues when reused across differing system sizes.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from famex.utils.device import is_cuda_device, normalize_device, release_cuda_cache
from famex.utils.validation import optional_int

DEFAULT_CALCULATOR_CACHE_SIZE = 3


def _release_cuda_memory_if_needed(evicted: list[Any]) -> None:
    """Drop strong references in ``evicted`` and release CUDA cache if any was on CUDA."""
    had_cuda = any(is_cuda_device(getattr(calc, "device", None)) for calc in evicted)
    evicted.clear()
    if had_cuda:
        release_cuda_cache(run_gc=True)


class CalculatorCache:
    """Thread-safe bounded LRU calculator cache with per-key single-flight creation."""

    def __init__(self, max_size: int | None = None) -> None:
        if max_size is None:
            raw = os.environ.get("FAMEX_CALCULATOR_CACHE_SIZE")
            parsed = optional_int(raw.strip()) if raw is not None else None
            self.max_size = (
                parsed if parsed is not None and parsed >= 0 else DEFAULT_CALCULATOR_CACHE_SIZE
            )
        else:
            self.max_size = max(0, int(max_size))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, Any] = OrderedDict()
        self._inflight_locks: dict[str, list[Any]] = {}
        self._generation = 0

    def _generate_key(
        self,
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> str:
        norm_device = device
        if isinstance(device, str) and device.strip():
            try:
                norm_device = normalize_device(device)
            except ValueError:
                norm_device = device.strip().lower()
        params = {
            "backend": backend.strip().lower(),
            "model_name": model_name,
            "device": norm_device,
            **kwargs,
        }
        param_str = json.dumps(params, sort_keys=True, default=repr)
        return hashlib.sha256(param_str.encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(
        self,
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> Any | None:
        key = self._generate_key(backend, model_name, device, **kwargs)
        with self._lock:
            calc = self._entries.get(key)
            if calc is not None:
                self._entries.move_to_end(key)
            return calc

    def _put_locked(self, key: str, calculator: Any) -> list[Any]:
        evicted: list[Any] = []
        if self.max_size <= 0:
            return evicted
        if key in self._entries:
            old = self._entries.pop(key)
            if old is not calculator:
                evicted.append(old)
        while len(self._entries) >= self.max_size:
            _, old_calc = self._entries.popitem(last=False)
            evicted.append(old_calc)
        self._entries[key] = calculator
        return evicted

    def put(
        self,
        calculator: Any,
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> str:
        key = self._generate_key(backend, model_name, device, **kwargs)
        if self.max_size <= 0:
            return key
        with self._lock:
            evicted = self._put_locked(key, calculator)
        if evicted:
            _release_cuda_memory_if_needed(evicted)
        return key

    def get_or_create(
        self,
        factory: Callable[[], Any],
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> Any:
        """Return cached calculator or create it once under a per-key lock."""
        if self.max_size <= 0:
            return factory()
        key = self._generate_key(backend, model_name, device, **kwargs)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
            entry = self._inflight_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._inflight_locks[key] = entry
            entry[1] += 1
            key_lock: threading.Lock = entry[0]

        evicted: list[Any] = []
        try:
            with key_lock:
                with self._lock:
                    cached = self._entries.get(key)
                    if cached is not None:
                        self._entries.move_to_end(key)
                        return cached
                    gen = self._generation
                created = factory()
                with self._lock:
                    if self.max_size > 0 and self._generation == gen:
                        evicted = self._put_locked(key, created)
        finally:
            with self._lock:
                entry[1] -= 1
                if entry[1] <= 0 and self._inflight_locks.get(key) is entry:
                    self._inflight_locks.pop(key, None)

        if evicted:
            _release_cuda_memory_if_needed(evicted)
        return created

    def evict_instance(self, calculator: Any, *, release_cuda: bool = False) -> int:
        """Remove all cache entries holding ``calculator``; optionally flush CUDA cache."""
        evicted: list[Any] = []
        with self._lock:
            matching = [k for k, v in self._entries.items() if v is calculator]
            evicted.extend(self._entries.pop(k) for k in matching)
        count = len(evicted)
        if evicted and release_cuda:
            _release_cuda_memory_if_needed(evicted)
        return count

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            evicted = list(self._entries.values())
            self._entries.clear()
        if evicted:
            _release_cuda_memory_if_needed(evicted)


_calculator_cache = CalculatorCache()


def get_calculator_cache() -> CalculatorCache:
    """Return the shared in-memory :class:`CalculatorCache`."""
    return _calculator_cache


def get_cached_calculator(
    backend: str,
    model_name: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> Any | None:
    """Return a cached calculator instance, or ``None`` if absent."""
    return _calculator_cache.get(backend, model_name, device, **kwargs)


def cache_calculator(
    calculator: Any,
    backend: str,
    model_name: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> str:
    """Store a calculator instance in the shared LRU cache."""
    return _calculator_cache.put(calculator, backend, model_name, device, **kwargs)


def get_or_create_cached_calculator(
    factory: Callable[[], Any],
    backend: str,
    model_name: str | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> Any:
    """Return a cached calculator or construct it once under a per-key lock."""
    return _calculator_cache.get_or_create(factory, backend, model_name, device, **kwargs)


def evict_cached_calculator(calculator: Any, *, release_cuda: bool = False) -> int:
    """Remove all cache entries holding ``calculator`` (pass ``release_cuda=True`` to flush VRAM)."""
    return _calculator_cache.evict_instance(calculator, release_cuda=release_cuda)


def clear_all_caches() -> None:
    """Clear the in-memory calculator cache."""
    _calculator_cache.clear()


__all__ = [
    "DEFAULT_CALCULATOR_CACHE_SIZE",
    "CalculatorCache",
    "cache_calculator",
    "clear_all_caches",
    "evict_cached_calculator",
    "get_cached_calculator",
    "get_calculator_cache",
    "get_or_create_cached_calculator",
]

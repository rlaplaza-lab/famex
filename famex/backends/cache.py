"""In-memory bounded LRU calculator cache for FAMEX backends.

Note: SO3LR calculators are excluded from caching due to internal JAX vmap
state issues when reused across differing system sizes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

from famex.backends.constants import normalize_backend_name
from famex.utils.device import is_cuda_device, normalize_device, release_cuda_cache
from famex.utils.logging import get_famex_logger
from famex.utils.validation import optional_int

logger = get_famex_logger(__name__)
# Keep up to 3 calculator instances resident (balances VRAM vs repeated reload cost).
DEFAULT_CALCULATOR_CACHE_SIZE = 3


def _release_cuda_memory_if_needed(evicted: list[Any]) -> None:
    """Drop strong references in ``evicted`` and release CUDA cache if any was on CUDA."""
    had_cuda = any(is_cuda_device(getattr(calc, "device", None)) for calc in evicted)
    evicted.clear()
    if had_cuda:
        release_cuda_cache(run_gc=True)


def _canonicalize_cache_value(value: Any) -> Any:
    """Convert nested values into type-tagged JSON-serializable structures without collisions."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return [type(value).__qualname__, value]
    if isinstance(value, os.PathLike):
        return [f"{type(value).__module__}.{type(value).__qualname__}", os.fspath(value)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields_data = [
            [f.name, _canonicalize_cache_value(getattr(value, f.name))]
            for f in dataclasses.fields(value)
        ]
        return [f"{type(value).__module__}.{type(value).__qualname__}", fields_data]
    if isinstance(value, Mapping):
        items = [
            [_canonicalize_cache_value(k), _canonicalize_cache_value(v)] for k, v in value.items()
        ]
        items.sort(key=lambda pair: json.dumps(pair[0], separators=(",", ":")))
        return ["mapping", items]
    if isinstance(value, (list, tuple)):
        return [type(value).__qualname__, [_canonicalize_cache_value(v) for v in value]]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_cache_value(v) for v in value]
        items.sort(key=lambda item: json.dumps(item, separators=(",", ":")))
        return [type(value).__qualname__, items]
    return [f"{type(value).__module__}.{type(value).__qualname__}", repr(value)]


class CalculatorCache:
    """Thread-safe bounded LRU calculator cache with per-key single-flight creation."""

    def __init__(self, max_size: int | None = None) -> None:
        if max_size is None:
            raw = os.environ.get("FAMEX_CALCULATOR_CACHE_SIZE")
            parsed = optional_int(raw.strip()) if raw is not None else None
            if raw is not None and (parsed is None or parsed < 0):
                logger.warning(
                    "Ignoring invalid FAMEX_CALCULATOR_CACHE_SIZE=%r; using default %d",
                    raw,
                    DEFAULT_CALCULATOR_CACHE_SIZE,
                )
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
        norm_device = (
            normalize_device(device) if isinstance(device, str) and device.strip() else device
        )
        params = {
            "backend": normalize_backend_name(backend),
            "model_name": model_name,
            "device": norm_device,
            **kwargs,
        }
        param_str = json.dumps(_canonicalize_cache_value(params), separators=(",", ":"))
        return hashlib.sha256(param_str.encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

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
        """Remove all cache entries holding ``calculator``; optionally flush CUDA cache.

        Note: callers must also drop their own strong reference to ``calculator``
        before GC can reclaim its GPU memory.
        """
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
    "clear_all_caches",
    "evict_cached_calculator",
    "get_or_create_cached_calculator",
]

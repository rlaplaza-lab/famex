"""Unit tests for the bounded LRU calculator cache."""

from __future__ import annotations

import gc
import threading
import weakref
from unittest.mock import MagicMock

from famex.backends import cache as cache_mod
from famex.backends.cache import (
    CalculatorCache,
    cache_calculator,
    clear_all_caches,
    get_cached_calculator,
    get_calculator_cache,
)


class _WeakCalc:
    pass


class TestCalculatorCache:
    def test_key_consistency_order_invariance_and_case_normalization(self) -> None:
        cache = CalculatorCache()
        key1 = cache._generate_key("test", None, None)
        assert key1 == cache._generate_key("test", None, None)
        assert key1 != cache._generate_key("test", None, None, extra=None)
        assert cache._generate_key(
            "test", "model", "cpu", charge=0, spin=1, kwargs={"nested": {"key": "value"}}
        ) == cache._generate_key(
            "test", "model", "cpu", spin=1, charge=0, kwargs={"nested": {"key": "value"}}
        )

        calc = _WeakCalc()
        cache.put(calc, "UMA", "model", "cpu")
        assert cache.get("uma", "model", "cpu") is calc

    def test_lru_eviction_overwrite_evict_instance_and_clear(self) -> None:
        cache = CalculatorCache(max_size=2)
        c1, c2, c3 = _WeakCalc(), _WeakCalc(), _WeakCalc()
        assert cache.put(c1, "mock", "m1", "cpu") == cache.put(c2, "mock", "m1", "cpu")
        assert cache.get("mock", "m1", "cpu") is c2
        assert cache.evict_instance(c2) == 1
        assert cache.get("mock", "m1", "cpu") is None

        cache.put(c1, "mock", "m1", "cpu")
        cache.put(c2, "mock", "m2", "cpu")
        assert cache.get("mock", "m1", "cpu") is c1
        cache.put(c3, "mock", "m3", "cpu")
        assert cache.get("mock", "m2", "cpu") is None
        assert cache.get("mock", "m1", "cpu") is c1
        assert cache.get("mock", "m3", "cpu") is c3

        cache.clear()
        assert len(cache) == 0

    def test_non_positive_max_size_clamped_to_zero(self) -> None:
        for size in (0, -5):
            cache = CalculatorCache(max_size=size)
            assert cache.max_size == 0
            assert isinstance(cache.put(_WeakCalc(), "test", "model", "cpu"), str)
            assert len(cache) == 0
            sentinel = _WeakCalc()
            assert cache.get_or_create(lambda s=sentinel: s, "test", "model", "cpu") is sentinel
            assert len(cache) == 0

    def test_get_or_create_single_flight_and_inflight_cleanup(self) -> None:
        cache = CalculatorCache(max_size=3)
        calls = 0
        call_lock = threading.Lock()
        barrier = threading.Barrier(4)
        entered = threading.Event()
        release = threading.Event()
        results: list[object] = []

        def _factory() -> object:
            nonlocal calls
            with call_lock:
                calls += 1
            entered.set()
            release.wait(timeout=2.0)
            return MagicMock(name="single_flight_calc")

        def _worker() -> None:
            barrier.wait()
            results.append(cache.get_or_create(_factory, "mock", "shared", "cpu"))

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        try:
            assert entered.wait(timeout=2.0)
            waiter = threading.Event()
            for _ in range(50):
                with cache._lock:
                    if any(count >= 4 for _, count in cache._inflight_locks.values()):
                        break
                waiter.wait(0.005)
        finally:
            release.set()
        for t in threads:
            t.join(timeout=5.0)

        assert all(not t.is_alive() for t in threads)
        assert calls == 1
        assert len(results) == 4 and all(r is results[0] for r in results)
        assert cache._inflight_locks == {}

    def test_get_or_create_does_not_reinsert_after_concurrent_clear(self) -> None:
        cache = CalculatorCache(max_size=2)
        entered = threading.Event()
        release = threading.Event()
        stale_calc = _WeakCalc()
        out: list[object] = []

        def _slow_factory() -> object:
            entered.set()
            release.wait(timeout=2.0)
            return stale_calc

        t = threading.Thread(
            target=lambda: out.append(cache.get_or_create(_slow_factory, "mock", "m1", "cpu"))
        )
        t.start()
        try:
            assert entered.wait(timeout=2.0)
            cache.clear()
        finally:
            release.set()
        t.join(timeout=5.0)

        assert out == [stale_calc]
        assert cache.get("mock", "m1", "cpu") is None
        assert len(cache) == 0


def test_global_cache_helpers_and_cuda_eviction_order(monkeypatch) -> None:
    calc = MagicMock()
    cache_calculator(calc, "mock", "m1", "cpu")
    assert get_cached_calculator("mock", "m1", "cpu") is calc
    assert len(get_calculator_cache()) == 1
    clear_all_caches()
    assert get_cached_calculator("mock", "m1", "cpu") is None
    assert len(get_calculator_cache()) == 0

    class _DummyCudaCalc:
        device = "cuda:0"

    cache = CalculatorCache(max_size=1)
    first = _DummyCudaCalc()
    first_ref = weakref.ref(first)
    cache.put(first, "mock", "m1", "cpu")
    del first

    alive_during_flush: list[bool] = []
    monkeypatch.setattr(
        cache_mod,
        "release_cuda_cache",
        lambda *, run_gc=False: (
            gc.collect() if run_gc else None,
            alive_during_flush.append(first_ref() is not None),
        ),
    )
    cache.put(_DummyCudaCalc(), "mock", "m2", "cpu")
    assert alive_during_flush == [False]

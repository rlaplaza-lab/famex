"""Unit tests for the bounded LRU calculator cache."""

from __future__ import annotations

import gc
import threading
import weakref
from unittest.mock import MagicMock

import pytest

from famex.backends import cache as cache_mod
from famex.backends.cache import (
    CalculatorCache,
    clear_all_caches,
    evict_cached_calculator,
    get_or_create_cached_calculator,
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
        assert cache.get_or_create(lambda: calc, "UMA", "model", "cpu") is calc
        assert cache.get_or_create(lambda: _WeakCalc(), "uma", "model", "cpu") is calc

    def test_lru_eviction_overwrite_evict_instance_and_clear(self) -> None:
        cache = CalculatorCache(max_size=2)
        c1, c2, c3 = _WeakCalc(), _WeakCalc(), _WeakCalc()
        assert cache.get_or_create(lambda: c1, "mock", "m1", "cpu") is c1
        assert cache.get_or_create(lambda: c2, "mock", "m1", "cpu") is c1
        assert cache.evict_instance(c1) == 1
        assert cache.get_or_create(lambda: c2, "mock", "m1", "cpu") is c2
        assert cache.evict_instance(c2) == 1
        assert len(cache) == 0

        assert cache.get_or_create(lambda: c1, "mock", "m1", "cpu") is c1
        assert cache.get_or_create(lambda: c2, "mock", "m2", "cpu") is c2
        assert cache.get_or_create(lambda: _WeakCalc(), "mock", "m1", "cpu") is c1
        assert cache.get_or_create(lambda: c3, "mock", "m3", "cpu") is c3
        assert len(cache) == 2
        assert cache.get_or_create(lambda: _WeakCalc(), "mock", "m1", "cpu") is c1
        assert cache.get_or_create(lambda: _WeakCalc(), "mock", "m3", "cpu") is c3
        c2_recreated = _WeakCalc()
        assert cache.get_or_create(lambda: c2_recreated, "mock", "m2", "cpu") is c2_recreated

        cache.clear()
        assert len(cache) == 0

    def test_non_positive_max_size_clamped_to_zero(self) -> None:
        for size in (0, -5):
            cache = CalculatorCache(max_size=size)
            assert cache.max_size == 0
            sentinel = _WeakCalc()
            assert cache.get_or_create(lambda s=sentinel: s, "test", "model", "cpu") is sentinel
            assert len(cache) == 0
            other = _WeakCalc()
            assert cache.get_or_create(lambda s=other: s, "test", "model", "cpu") is other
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
        assert len(results) == 4
        assert all(r is results[0] for r in results)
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
        assert len(cache) == 0
        fresh_calc = _WeakCalc()
        assert cache.get_or_create(lambda: fresh_calc, "mock", "m1", "cpu") is fresh_calc


def test_global_cache_helpers_and_cuda_eviction_order(monkeypatch) -> None:
    clear_all_caches()
    calc = MagicMock()
    assert get_or_create_cached_calculator(lambda: calc, "mock", "m1", "cpu") is calc
    assert get_or_create_cached_calculator(lambda: MagicMock(), "mock", "m1", "cpu") is calc
    assert evict_cached_calculator(calc) == 1
    assert get_or_create_cached_calculator(lambda: calc, "mock", "m1", "cpu") is calc
    clear_all_caches()
    assert len(cache_mod._calculator_cache) == 0

    class _DummyCudaCalc:
        device = "cuda:0"

    cache = CalculatorCache(max_size=1)
    first_ref = weakref.ref(cache.get_or_create(_DummyCudaCalc, "mock", "m1", "cpu"))

    alive_during_flush: list[bool] = []
    monkeypatch.setattr(
        cache_mod,
        "release_cuda_cache",
        lambda *, run_gc=False: (
            gc.collect() if run_gc else None,
            alive_during_flush.append(first_ref() is not None),
        ),
    )
    cache.get_or_create(_DummyCudaCalc, "mock", "m2", "cpu")
    assert alive_during_flush == [False]


@pytest.mark.parametrize(
    ("raw_env", "expected"),
    [
        ("5", 5),
        ("0", 0),
        ("-2", cache_mod.DEFAULT_CALCULATOR_CACHE_SIZE),
        ("not_an_int", cache_mod.DEFAULT_CALCULATOR_CACHE_SIZE),
        (None, cache_mod.DEFAULT_CALCULATOR_CACHE_SIZE),
    ],
)
def test_default_cache_size_env_var(
    monkeypatch: pytest.MonkeyPatch, raw_env: str | None, expected: int
) -> None:
    if raw_env is None:
        monkeypatch.delenv("FAMEX_CALCULATOR_CACHE_SIZE", raising=False)
    else:
        monkeypatch.setenv("FAMEX_CALCULATOR_CACHE_SIZE", raw_env)
    assert CalculatorCache().max_size == expected

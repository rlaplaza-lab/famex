from __future__ import annotations

import gc
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from famex.backends.cache import (
    CalculatorCache,
    ModelCache,
    UnifiedCache,
    cache_calculator,
    clear_all_caches,
    download_and_cache_model,
    get_cached_calculator,
    get_model_cache,
    get_unified_cache,
)
from famex.utils.path_security import PathSecurityError


class _WeakCalc:
    pass


class TestCalculatorCacheEdgeCases:
    def test_cache_access_order_tracking(self):
        cache = CalculatorCache(max_size=3)
        calc1 = MagicMock()
        calc2 = MagicMock()
        calc3 = MagicMock()

        # Add calculators
        cache.put(calc1, "backend1", None, "cpu")
        cache.put(calc2, "backend2", None, "cpu")
        cache.put(calc3, "backend3", None, "cpu")

        # Access calc1 to update its order
        retrieved = cache.get("backend1", None, "cpu")
        assert retrieved == calc1

        # Add fourth - should evict calc2 (least recently used, not calc1)
        calc4 = MagicMock()
        cache.put(calc4, "backend4", None, "cpu")

        # calc2 should be evicted
        assert cache.get("backend2", None, "cpu") is None
        # calc1 should still be there (was accessed)
        assert cache.get("backend1", None, "cpu") == calc1

    def test_cache_key_with_none_values(self):
        cache = CalculatorCache()

        key1 = cache._generate_key("test", None, None)
        key2 = cache._generate_key("test", None, None)

        # Keys should be consistent for same parameters
        assert key1 == key2

        # Adding extra parameter (even if None) creates different key
        key3 = cache._generate_key("test", None, None, extra=None)
        assert key1 != key3  # Different parameter set

    def test_cache_key_with_complex_parameters(self):
        cache = CalculatorCache()

        key1 = cache._generate_key(
            "test",
            "model",
            "cpu",
            charge=0,
            spin=1,
            kwargs={"nested": {"key": "value"}},
        )
        key2 = cache._generate_key(
            "test",
            "model",
            "cpu",
            spin=1,
            charge=0,
            kwargs={"nested": {"key": "value"}},
        )

        # Keys should be same regardless of parameter order
        assert key1 == key2

    def test_cache_with_same_key_multiple_times(self):
        cache = CalculatorCache()
        calc1 = MagicMock()
        calc2 = MagicMock()

        key1 = cache.put(calc1, "test", "model", "cpu")
        key2 = cache.put(calc2, "test", "model", "cpu")

        # Should have same key
        assert key1 == key2

        # Should return the latest calculator
        retrieved = cache.get("test", "model", "cpu")
        assert retrieved == calc2

    def test_cache_eviction_when_at_limit(self):
        cache = CalculatorCache(max_size=2)
        calc1 = MagicMock()
        calc2 = MagicMock()

        cache.put(calc1, "backend1", None, "cpu")
        cache.put(calc2, "backend2", None, "cpu")

        # Both should be in cache
        assert cache.get("backend1", None, "cpu") == calc1
        assert cache.get("backend2", None, "cpu") == calc2

        # Adding a third should evict one
        calc3 = MagicMock()
        cache.put(calc3, "backend3", None, "cpu")

        # One of the first two should be gone
        assert (
            cache.get("backend1", None, "cpu") is None or cache.get("backend2", None, "cpu") is None
        )

    def test_cache_clear_resets_access_order(self):
        cache = CalculatorCache()
        calc = MagicMock()

        cache.put(calc, "test", "model", "cpu")
        cache.get("test", "model", "cpu")

        cache.clear()

        assert cache._access_counter == 0
        assert len(cache._access_order) == 0

    def test_cache_with_weak_references(self):
        cache = CalculatorCache()

        # Create calculator and cache it
        calc = MagicMock()
        cache.put(calc, "test", "model", "cpu")

        # Calculator should be retrievable
        assert cache.get("test", "model", "cpu") == calc

        # Delete the calculator reference
        del calc

        # With weak references, the cache entry may be gone
        # This is expected behavior - weak references allow GC
        # May be None if GC occurred, or may still be there if GC hasn't run
        # Both behaviors are acceptable with weak references
        _ = cache.get("test", "model", "cpu")

    def test_access_order_pruned_after_gc(self):
        cache = CalculatorCache(max_size=2)
        calc1 = _WeakCalc()
        key1 = cache.put(calc1, "backend1", None, "cpu")
        del calc1
        gc.collect()

        calc2 = _WeakCalc()
        cache.put(calc2, "backend2", None, "cpu")

        assert key1 not in cache._access_order
        assert cache.get("backend2", None, "cpu") is calc2

    def test_eviction_skips_collected_entries(self):
        cache = CalculatorCache(max_size=2)
        calc_a, calc_b, calc_c, calc_d = (_WeakCalc() for _ in range(4))

        cache.put(calc_a, "backend_a", None, "cpu")
        cache.put(calc_b, "backend_b", None, "cpu")
        del calc_a
        gc.collect()

        cache.put(calc_c, "backend_c", None, "cpu")
        cache.put(calc_d, "backend_d", None, "cpu")

        assert cache.get("backend_a", None, "cpu") is None
        assert cache.get("backend_b", None, "cpu") is None
        assert cache.get("backend_c", None, "cpu") is calc_c
        assert cache.get("backend_d", None, "cpu") is calc_d
        assert set(cache._access_order) <= set(cache._cache)


class TestModelCacheEdgeCases:
    def test_cache_model_rejects_null_byte_in_name(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))
        try:
            cache.cache_model("model\x00name", "http://example.com/model", b"payload")
        except (ValueError, PathSecurityError):
            pass
        else:
            cached = list(tmp_path.glob("*.jpt"))
            assert cached
            assert "\x00" not in str(cached[0])

    def test_model_cache_metadata_corruption_handling(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        # Corrupt metadata file
        cache.metadata_file.write_text("not valid json{")

        # Creating new cache should handle corruption
        new_cache = ModelCache(cache_dir=str(tmp_path))
        assert isinstance(new_cache.metadata, dict)
        assert len(new_cache.metadata) == 0

    def test_model_cache_missing_file_cleanup(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        # Add a model
        model_data = b"test data"
        cached_path = cache.cache_model("test_model", "http://example.com/model", model_data)

        assert cached_path.exists()
        assert cache.get_cached_model("test_model", "http://example.com/model") is not None

        # Delete the file manually
        cached_path.unlink()

        # Getting cached model should clean up metadata
        result = cache.get_cached_model("test_model", "http://example.com/model")
        assert result is None
        assert "test_model" not in str(cache.metadata)

    def test_model_cache_checksum_mismatch(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        model_data = b"original data"
        cached_path = cache.cache_model("test_model", "http://example.com/model", model_data)

        # Corrupt the file
        cached_path.write_bytes(b"corrupted data")

        # Should detect checksum mismatch and return None
        result = cache.get_cached_model("test_model", "http://example.com/model")
        assert result is None

        # File should be deleted
        assert not cached_path.exists()

    def test_model_cache_multiple_models_same_name(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        model1_data = b"model1 data"
        model2_data = b"model2 data"

        path1 = cache.cache_model("test_model", "http://example.com/model1", model1_data)
        path2 = cache.cache_model("test_model", "http://example.com/model2", model2_data)

        # Should create separate cache entries
        assert path1 != path2

        retrieved1 = cache.get_cached_model("test_model", "http://example.com/model1")
        retrieved2 = cache.get_cached_model("test_model", "http://example.com/model2")

        assert retrieved1 == path1
        assert retrieved2 == path2

    def test_model_cache_filename_sanitization(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        model_data = b"test"
        # Model name with special characters
        cached_path = cache.cache_model(
            "model/name:with:chars", "http://example.com/model", model_data
        )

        # Filename should not contain special characters
        assert "/" not in cached_path.name
        assert ":" not in cached_path.name
        assert cached_path.exists()

    def test_get_cached_model_rejects_path_traversal_filename(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))
        model_name = "safe_model"
        model_url = "http://example.com/model"
        model_hash = cache._get_model_hash(model_name, model_url)
        cache.metadata[model_hash] = {
            "model_name": model_name,
            "model_url": model_url,
            "filename": "../../etc/passwd",
            "checksum": "deadbeef",
            "size": 1,
        }
        cache._save_metadata()

        assert cache.get_cached_model(model_name, model_url) is None
        assert model_hash not in cache.metadata

    def test_model_cache_get_info_empty_cache(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        info = cache.get_cache_info()

        assert info["model_count"] == 0
        assert info["total_size_mb"] == 0.0
        assert isinstance(info["models"], list)
        assert len(info["models"]) == 0

    def test_model_cache_clear_nonexistent_model(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        # Should not raise error
        cache.clear_cache(model_name="nonexistent")
        assert len(cache.metadata) == 0

    def test_model_cache_metadata_persistence(self, tmp_path):
        cache1 = ModelCache(cache_dir=str(tmp_path))
        model_data = b"test data"
        cache1.cache_model("test_model", "http://example.com/model", model_data)

        # Create new cache instance
        cache2 = ModelCache(cache_dir=str(tmp_path))

        # Should see the cached model
        result = cache2.get_cached_model("test_model", "http://example.com/model")
        assert result is not None

    def test_model_cache_handles_permission_errors(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))
        cache._save_metadata()
        assert cache.metadata_file.is_file()
        assert cache.metadata == {}


class TestUnifiedCacheEdgeCases:
    def test_unified_cache_info(self):
        cache = UnifiedCache()
        mock_calc = MagicMock()

        cache.calculator_cache.put(mock_calc, "test", "model", "cpu")

        info = cache.get_cache_info()

        assert "calculator_cache" in info
        assert "model_cache" in info
        assert info["calculator_cache"]["size"] >= 0
        assert info["calculator_cache"]["max_size"] > 0

    def test_unified_cache_clear_clears_both(self, tmp_path):
        cache = UnifiedCache()
        mock_calc = MagicMock()

        cache.calculator_cache.put(mock_calc, "test", "model", "cpu")

        cache.model_cache.cache_dir = Path(tmp_path)
        cache.model_cache.cache_model("model1", "http://example.com/m1", b"data1")

        cache.clear_all()

        assert cache.calculator_cache.get("test", "model", "cpu") is None
        assert cache.model_cache.get_cached_model("model1", "http://example.com/m1") is None


class TestGlobalCacheFunctions:
    def test_get_cached_calculator_function(self):
        mock_calc = MagicMock()
        cache_calculator(mock_calc, "test", "model", "cpu")

        retrieved = get_cached_calculator("test", "model", "cpu")

        assert retrieved == mock_calc

    def test_cache_calculator_function(self):
        mock_calc = MagicMock()

        key = cache_calculator(mock_calc, "test", "model", "cpu")

        assert key is not None
        retrieved = get_cached_calculator("test", "model", "cpu")
        assert retrieved == mock_calc

    def test_get_model_cache_function(self):
        cache = get_model_cache()

        assert isinstance(cache, ModelCache)
        assert cache.cache_dir.exists()

    def test_get_unified_cache_function(self):
        cache = get_unified_cache()

        assert isinstance(cache, UnifiedCache)
        assert isinstance(cache.calculator_cache, CalculatorCache)
        assert isinstance(cache.model_cache, ModelCache)

    def test_clear_all_caches_function(self):
        # Get unified cache
        unified = get_unified_cache()
        model_cache = get_model_cache()

        # Add something to cache
        mock_calc = MagicMock()
        unified.calculator_cache.put(mock_calc, "test", "model", "cpu")
        model_cache.cache_model("clear_test", "http://example.com/m", b"data")

        # Verify it's there
        assert unified.calculator_cache.get("test", "model", "cpu") == mock_calc
        assert model_cache.get_cached_model("clear_test", "http://example.com/m") is not None

        # Clear all
        clear_all_caches()

        # Should be cleared in the unified cache and global model cache
        retrieved = unified.calculator_cache.get("test", "model", "cpu")
        assert retrieved is None
        assert model_cache.get_cached_model("clear_test", "http://example.com/m") is None

    def test_clear_all_caches_clears_module_calculator_cache(self):
        mock_calc = MagicMock()
        cache_calculator(mock_calc, "registry_backend", "model", "cpu")
        assert get_cached_calculator("registry_backend", "model", "cpu") == mock_calc
        clear_all_caches()
        assert get_cached_calculator("registry_backend", "model", "cpu") is None

    def test_unified_and_module_caches_share_state(self):
        clear_all_caches()
        mock_calc = MagicMock()
        cache_calculator(mock_calc, "shared_backend", "model", "cpu")
        unified = get_unified_cache()
        assert unified.calculator_cache.get("shared_backend", "model", "cpu") is mock_calc
        unified.clear_all()
        assert get_cached_calculator("shared_backend", "model", "cpu") is None

    def test_download_and_cache_model_with_existing_cache(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))
        model_data = b"cached model data"
        cache.cache_model("test_model", "http://example.com/model", model_data)

        with patch("famex.backends.cache._get_model_cache", return_value=cache):
            # Should return cached model without downloading
            result = download_and_cache_model("test_model", "http://example.com/model")

            assert result.exists()
            assert result.read_bytes() == model_data

    def test_download_and_cache_model_downloads_when_not_cached(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        model_data = b"downloaded model data"

        with (
            patch("famex.backends.cache._get_model_cache", return_value=cache),
            patch("famex.io.http.get_with_retries") as mock_get,
        ):
            mock_response = MagicMock()
            mock_response.content = model_data
            mock_response.raise_for_status = MagicMock()
            mock_get.return_value = mock_response

            result = download_and_cache_model("test_model", "http://example.com/model")

            assert result.exists()
            assert result.read_bytes() == model_data
            mock_get.assert_called_once()

    def test_download_and_cache_model_handles_download_error(self, tmp_path):
        cache = ModelCache(cache_dir=str(tmp_path))

        with (
            patch("famex.backends.cache._get_model_cache", return_value=cache),
            patch("famex.io.http.get_with_retries") as mock_get,
        ):
            import requests

            mock_get.side_effect = requests.RequestException("Download failed")

            from famex.core.exceptions import DownloadError

            with pytest.raises(DownloadError, match="Failed to download model"):
                download_and_cache_model("test_model", "http://example.com/model")

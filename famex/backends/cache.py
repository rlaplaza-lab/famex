"""Unified caching utilities for FAMEX backends.

This module provides both calculator instance caching and model file caching
to avoid recreating calculators and re-downloading models on every run.

Note: SO3LR calculators are excluded from caching due to internal state
issues that cause "vmap got inconsistent sizes" errors when reused.
This is a known limitation of the SO3LR backend's internal implementation.

Thread safety: ``CalculatorCache``, ``ModelCache``, and the module-level
singletons are not safe for concurrent ``get``/``put`` from multiple threads.
Singleton creation is locked so only one instance is created. Parallel Hessian
evaluation copies calculators instead of sharing this cache.
"""

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from weakref import WeakValueDictionary

from famex.core.exceptions import DownloadError
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import PathSecurityError, sanitize_filename, validate_safe_path

logger = get_famex_logger(__name__)

_cache_init_lock = threading.RLock()
BYTES_PER_MB = 1024 * 1024
DEFAULT_MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_MAX_HTTPS_REDIRECTS = 5


class CalculatorCache:
    """Simple calculator cache using weak references.

    Important: This cache uses WeakValueDictionary, which means:
    - Calculators are stored with weak references
    - If no other references exist, calculators may be garbage collected
    - Cache entries will automatically disappear when calculators are GC'd
    - This prevents memory leaks but means cache may miss even if "cached"

    This design choice prioritizes memory safety over cache persistence.
    For guaranteed persistence, maintain a strong reference to your calculator.
    """

    def __init__(self, max_size: int = 10) -> None:
        """Initialize calculator cache.

        Parameters
        ----------
        max_size : int
            Maximum number of calculators to cache

        """
        self.max_size = max_size
        self._cache: WeakValueDictionary = WeakValueDictionary()
        self._access_order: dict[str, int] = {}
        self._access_counter = 0

    def _generate_key(
        self,
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> str:
        """Generate a cache key for calculator parameters."""
        params = {
            "backend": backend.lower(),
            "model_name": model_name,
            "device": device,
            **kwargs,
        }
        param_str = json.dumps(params, sort_keys=True, default=repr)
        return hashlib.sha256(param_str.encode("utf-8")).hexdigest()[:16]

    def _prune_access_order(self) -> None:
        """Drop access-order keys whose weak cache entries are gone."""
        stale = [key for key in self._access_order if key not in self._cache]
        for key in stale:
            del self._access_order[key]

    def get(
        self,
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> Any | None:
        """Get cached calculator if available.

        Parameters
        ----------
        backend : str
            Calculator backend
        model_name : str, optional
            Model name
        device : str, optional
            Device specification
        **kwargs
            Additional calculator parameters

        Returns
        -------
        Calculator or None
            Cached calculator if available, None otherwise

        """
        self._prune_access_order()
        key = self._generate_key(backend, model_name, device, **kwargs)

        calc = self._cache.get(key)
        if calc is not None:
            self._access_order[key] = self._access_counter
            self._access_counter += 1
            return calc

        return None

    def put(
        self,
        calculator: Any,
        backend: str,
        model_name: str | None,
        device: str | None,
        **kwargs: Any,
    ) -> str:
        """Cache a calculator.

        Parameters
        ----------
        calculator : Any
            Calculator instance to cache
        backend : str
            Calculator backend
        model_name : str, optional
            Model name
        device : str, optional
            Device specification
        **kwargs
            Additional calculator parameters

        Returns
        -------
        str
            Cache key for the calculator

        """
        self._prune_access_order()
        key = self._generate_key(backend, model_name, device, **kwargs)

        if self.max_size <= 0:
            return key

        while len(self._cache) >= self.max_size and key not in self._cache:
            if not self._evict_oldest():
                break

        self._cache[key] = calculator
        self._access_order[key] = self._access_counter
        self._access_counter += 1

        return key

    def _evict_oldest(self) -> bool:
        """Evict the least recently used live calculator. Return False if empty."""
        self._prune_access_order()
        while self._access_order:
            oldest_key = min(self._access_order, key=self._access_order.__getitem__)
            self._access_order.pop(oldest_key, None)
            if self._cache.pop(oldest_key, None) is not None:
                return True
        return False

    def evict_instance(self, calculator: Any) -> int:
        """Remove all cache entries referring to ``calculator``."""
        self._prune_access_order()
        matching_keys = [key for key, value in list(self._cache.items()) if value is calculator]
        for key in matching_keys:
            self._cache.pop(key, None)
            self._access_order.pop(key, None)
        return len(matching_keys)

    def clear(self) -> None:
        """Clear all cached calculators."""
        self._cache.clear()
        self._access_order.clear()
        self._access_counter = 0


class ModelCache:
    """Persistent model cache with version checking and integrity validation."""

    def __init__(self, cache_dir: str | None = None) -> None:
        """Initialize model cache.

        Parameters
        ----------
        cache_dir : str, optional
            Cache directory. Defaults to ~/.famex/cache/models

        """
        if cache_dir is None:
            cache_dir = str(Path.home() / ".famex" / "cache" / "models")

        self.cache_dir: Path = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Cache metadata file
        self.metadata_file = self.cache_dir / "metadata.json"
        self.metadata = self._load_metadata()

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        """Atomically write bytes to ``target`` via a sibling temp file."""
        if target.is_symlink():
            raise PathSecurityError(f"Refusing to write through symlink: {target}")

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.cache_dir,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(data)
                tmp_file.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _load_metadata(self) -> dict[str, Any]:
        """Load cache metadata from file."""
        if self.metadata_file.is_symlink():
            logger.warning("Refusing to load symlinked cache metadata: %s", self.metadata_file)
            return {}
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
                    return {}
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _save_metadata(self) -> None:
        """Save cache metadata to file atomically."""
        if self.metadata_file.is_symlink():
            logger.warning("Refusing to overwrite symlinked cache metadata: %s", self.metadata_file)
            return
        try:
            payload = json.dumps(self.metadata, indent=2, default=str).encode("utf-8")
            self._atomic_write_bytes(self.metadata_file, payload)
        except (OSError, PathSecurityError) as e:
            logger.warning("Could not save cache metadata: %s", e)

    def _get_model_hash(self, model_name: str, model_url: str) -> str:
        """Generate a hash for model identification."""
        content = f"{model_name}:{model_url}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _resolve_entry_path(self, raw_filename: Any) -> Path | None:
        """Validate a metadata filename strictly and return its path within ``cache_dir``."""
        if not isinstance(raw_filename, str) or not raw_filename:
            return None
        if Path(raw_filename).name != raw_filename or raw_filename == self.metadata_file.name:
            return None
        try:
            if sanitize_filename(raw_filename, allow_path_sep=False) != raw_filename:
                return None
            candidate = self.cache_dir / raw_filename
            if candidate.is_symlink():
                return None
            resolved = validate_safe_path(
                candidate,
                base_dir=self.cache_dir,
                must_exist=False,
                allow_absolute=False,
            )
        except PathSecurityError:
            return None
        if resolved.is_symlink() or resolved.parent != self.cache_dir.resolve():
            return None
        return resolved

    def _cached_path_from_entry(self, entry: Any) -> Path | None:
        if not isinstance(entry, dict):
            return None
        return self._resolve_entry_path(entry.get("filename"))

    def get_cached_model(self, model_name: str, model_url: str) -> Path | None:
        """Get cached model if available and valid.

        Parameters
        ----------
        model_name : str
            Name of the model
        model_url : str
            URL where the model can be downloaded

        Returns
        -------
        Path or None
            Path to cached model file, or None if not cached/valid

        """
        model_hash = self._get_model_hash(model_name, model_url)

        if model_hash not in self.metadata:
            return None

        cache_entry = self.metadata[model_hash]
        cached_path = self._cached_path_from_entry(cache_entry)
        if cached_path is None:
            logger.warning(
                "Cached model %s has unsafe filename in metadata; removing entry",
                model_name,
            )
            del self.metadata[model_hash]
            self._save_metadata()
            return None

        # Check if file exists and is valid
        if not cached_path.is_file():
            # Remove invalid entry
            del self.metadata[model_hash]
            self._save_metadata()
            return None

        # Verify file integrity (require a non-empty checksum string, matching verify_entries)
        checksum = cache_entry.get("checksum")
        if (
            not isinstance(checksum, str)
            or not checksum
            or not self._verify_checksum(cached_path, checksum)
        ):
            logger.warning(
                "Cached model %s missing or failed checksum verification; evicting entry",
                model_name,
            )
            if not cached_path.is_symlink():
                cached_path.unlink(missing_ok=True)
            del self.metadata[model_hash]
            self._save_metadata()
            return None

        logger.info("Using cached model: %s", cached_path)
        return cached_path

    def cache_model(self, model_name: str, model_url: str, model_data: bytes) -> Path:
        """Cache a downloaded model.

        Parameters
        ----------
        model_name : str
            Name of the model (UNTRUSTED - will be sanitized for security)
        model_url : str
            URL where the model was downloaded from
        model_data : bytes
            Model data to cache

        Returns
        -------
        Path
            Path to cached model file

        Raises
        ------
        ValueError
            If model_name contains unsafe characters or path traversal attempts

        """
        model_hash = self._get_model_hash(model_name, model_url)

        # SECURITY: Sanitize model_name to prevent path traversal
        # This removes ALL directory components and unsafe characters
        try:
            safe_name = sanitize_filename(model_name, allow_path_sep=False)
        except PathSecurityError as e:
            raise ValueError(f"Invalid model name: {e}") from e

        filename = f"{safe_name}_{model_hash}.jpt"

        # SECURITY: Validate final path is within cache directory
        cached_path = self._resolve_entry_path(filename)
        if cached_path is None:
            raise ValueError(f"Cannot create safe cache path for '{filename}'")

        # Save model data atomically
        try:
            self._atomic_write_bytes(cached_path, model_data)
        except PathSecurityError as e:
            raise ValueError(f"Cannot write safe cache path: {e}") from e

        # Calculate checksum for integrity verification
        checksum = hashlib.sha256(model_data).hexdigest()

        # Update metadata
        self.metadata[model_hash] = {
            "model_name": model_name,  # Store original for reference
            "model_url": model_url,
            "filename": filename,
            "checksum": checksum,
            "size": len(model_data),
        }
        self._save_metadata()

        logger.info("Cached model: %s", cached_path)
        return cached_path

    def verify_entries(self) -> list[dict[str, Any]]:
        """Verify all metadata entries safely and return structured results."""
        results: list[dict[str, Any]] = []
        for model_hash, entry in self.metadata.items():
            if not isinstance(entry, dict):
                results.append(
                    {
                        "model_hash": model_hash,
                        "model_name": str(model_hash),
                        "filename": None,
                        "valid": False,
                        "status": "invalid_metadata",
                        "reason": "invalid metadata entry",
                    }
                )
                continue

            model_name = str(entry.get("model_name") or model_hash)
            raw_filename = entry.get("filename")
            cached_path = self._cached_path_from_entry(entry)
            if cached_path is None:
                results.append(
                    {
                        "model_hash": model_hash,
                        "model_name": model_name,
                        "filename": raw_filename,
                        "valid": False,
                        "status": "unsafe",
                        "reason": "unsafe filename",
                    }
                )
                continue

            if not cached_path.is_file():
                results.append(
                    {
                        "model_hash": model_hash,
                        "model_name": model_name,
                        "filename": raw_filename,
                        "valid": False,
                        "status": "missing",
                        "reason": "missing file",
                    }
                )
                continue

            checksum = entry.get("checksum")
            if not isinstance(checksum, str) or not checksum:
                results.append(
                    {
                        "model_hash": model_hash,
                        "model_name": model_name,
                        "filename": raw_filename,
                        "valid": False,
                        "status": "invalid_metadata",
                        "reason": "missing checksum",
                    }
                )
                continue

            if not self._verify_checksum(cached_path, checksum):
                results.append(
                    {
                        "model_hash": model_hash,
                        "model_name": model_name,
                        "filename": raw_filename,
                        "valid": False,
                        "status": "corrupted",
                        "reason": "checksum mismatch",
                    }
                )
                continue

            results.append(
                {
                    "model_hash": model_hash,
                    "model_name": model_name,
                    "filename": raw_filename,
                    "valid": True,
                    "status": "ok",
                    "reason": None,
                }
            )
        return results

    def _verify_checksum(self, file_path: Path, expected_checksum: str) -> bool:
        """Verify file checksum."""
        try:
            digest = hashlib.sha256()
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(BYTES_PER_MB)
                    if not chunk:
                        break
                    digest.update(chunk)
            return digest.hexdigest() == expected_checksum
        except OSError:
            return False

    def clear_cache(self, model_name: str | None = None) -> int:
        """Clear cache, optionally for a specific model.

        Parameters
        ----------
        model_name : str, optional
            Specific model to clear. If None, clears all tracked cached files.

        Returns
        -------
        int
            Number of removed metadata entries.

        """
        if model_name is None:
            removed = len(self.metadata)
            for entry in self.metadata.values():
                cached_path = self._cached_path_from_entry(entry)
                if (
                    cached_path is not None
                    and cached_path.is_file()
                    and not cached_path.is_symlink()
                ):
                    cached_path.unlink(missing_ok=True)
            self.metadata = {}
            if self.metadata_file.exists() and not self.metadata_file.is_symlink():
                self.metadata_file.unlink(missing_ok=True)
            return removed

        to_remove = []
        for model_hash, entry in self.metadata.items():
            if isinstance(entry, dict) and entry.get("model_name") == model_name:
                cached_path = self._cached_path_from_entry(entry)
                if (
                    cached_path is not None
                    and cached_path.is_file()
                    and not cached_path.is_symlink()
                ):
                    cached_path.unlink(missing_ok=True)
                to_remove.append(model_hash)

        for model_hash in to_remove:
            del self.metadata[model_hash]
        if to_remove:
            self._save_metadata()
        return len(to_remove)

    def get_cache_info(self) -> dict[str, Any]:
        """Get information about cached models."""
        total_size = 0
        existing_models: list[dict[str, Any]] = []

        for entry in self.metadata.values():
            cached_path = self._cached_path_from_entry(entry)
            if cached_path is not None and cached_path.is_file():
                total_size += int(entry.get("size", 0))
                existing_models.append(entry)

        return {
            "cache_dir": str(self.cache_dir),
            "model_count": len(existing_models),
            "total_size_mb": total_size / BYTES_PER_MB,
            "models": existing_models,
        }


class UnifiedCache:
    """Facade over the shared module-level calculator and model caches."""

    def __init__(self) -> None:
        self.calculator_cache = _get_calculator_cache()
        self.model_cache = _get_model_cache()

    def clear_all(self) -> None:
        """Clear both calculator and model caches."""
        self.calculator_cache.clear()
        self.model_cache.clear_cache()

    def get_cache_info(self) -> dict:
        """Get information about all caches."""
        return {
            "calculator_cache": {
                "size": len(self.calculator_cache._cache),
                "max_size": self.calculator_cache.max_size,
            },
            "model_cache": self.model_cache.get_cache_info(),
        }


_calculator_cache = None
_model_cache = None
_unified_cache = None


def _get_calculator_cache() -> CalculatorCache:
    """Get the global calculator cache instance."""
    global _calculator_cache
    if _calculator_cache is None:
        with _cache_init_lock:
            if _calculator_cache is None:
                _calculator_cache = CalculatorCache()
    return _calculator_cache


def _get_model_cache() -> ModelCache:
    """Get the global model cache instance."""
    global _model_cache
    if _model_cache is None:
        with _cache_init_lock:
            if _model_cache is None:
                _model_cache = ModelCache()
    return _model_cache


def _get_unified_cache() -> UnifiedCache:
    """Get the global unified cache instance."""
    global _unified_cache
    if _unified_cache is None:
        with _cache_init_lock:
            if _unified_cache is None:
                _unified_cache = UnifiedCache()
    return _unified_cache


# Calculator cache functions
def get_cached_calculator(
    backend: str,
    model_name: str | None,
    device: str | None,
    **kwargs: Any,
) -> Any | None:
    """Get a cached calculator if available.

    Parameters
    ----------
    backend : str
        Calculator backend
    model_name : str, optional
        Model name
    device : str, optional
        Device specification
    **kwargs
        Additional calculator parameters

    Returns
    -------
    Calculator or None
        Cached calculator if available, None otherwise

    """
    cache = _get_calculator_cache()
    return cache.get(backend, model_name, device, **kwargs)


def cache_calculator(
    calculator: Any,
    backend: str,
    model_name: str | None,
    device: str | None,
    **kwargs: Any,
) -> str:
    """Cache a calculator.

    Parameters
    ----------
    calculator : Any
        Calculator instance to cache
    backend : str
        Calculator backend
    model_name : str, optional
        Model name
    device : str, optional
        Device specification
    **kwargs
        Additional calculator parameters

    Returns
    -------
    str
        Cache key for the calculator

    """
    cache = _get_calculator_cache()
    return cache.put(calculator, backend, model_name, device, **kwargs)


def evict_cached_calculator(calculator: Any) -> int:
    """Evict ``calculator`` from the global calculator cache if present."""
    if _calculator_cache is None:
        return 0
    return _calculator_cache.evict_instance(calculator)


# Model cache functions
def get_model_cache() -> ModelCache:
    """Get the global model cache instance."""
    return _get_model_cache()


def download_and_cache_model(
    model_name: str,
    model_url: str,
    *,
    expected_sha256: str | None = None,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
) -> Path:
    """Download and cache a model, using cache if available.

    Parameters
    ----------
    model_name : str
        Name of the model
    model_url : str
        HTTPS URL to download the model from
    expected_sha256 : str, optional
        Expected SHA-256 hex digest for download verification
    max_bytes : int, default DEFAULT_MAX_MODEL_BYTES
        Maximum allowed download size in bytes

    Returns
    -------
    Path
        Path to the model file (cached or newly downloaded)

    """
    parsed = urlparse(model_url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        msg = f"Refusing to download model '{model_name}' from non-HTTPS URL: {model_url}"
        raise DownloadError(msg)

    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    cache = _get_model_cache()
    expected_digest = expected_sha256.lower() if expected_sha256 is not None else None

    # Check if model is already cached
    cached_path = cache.get_cached_model(model_name, model_url)
    if cached_path is not None:
        if expected_digest is None or cache._verify_checksum(cached_path, expected_digest):
            return cached_path
        logger.warning(
            "Cached model %s did not match expected SHA-256; re-downloading.",
            model_name,
        )
        if not cached_path.is_symlink():
            cached_path.unlink(missing_ok=True)
        model_hash = cache._get_model_hash(model_name, model_url)
        cache.metadata.pop(model_hash, None)
        cache._save_metadata()

    import requests

    from famex.io.http import get_with_retries  # deferred: avoid loading famex.io at import time

    logger.info("Downloading model %s from %s", model_name, model_url)
    response: Any | None = None
    current_url = model_url
    try:
        for _hop in range(_MAX_HTTPS_REDIRECTS + 1):
            response = get_with_retries(current_url, max_bytes=max_bytes)
            status_code = getattr(response, "status_code", None)
            if isinstance(status_code, int) and status_code in _REDIRECT_STATUS_CODES:
                headers = getattr(response, "headers", None)
                location = None
                if headers is not None and hasattr(headers, "get"):
                    location = headers.get("Location") or headers.get("location")
                close = getattr(response, "close", None)
                if callable(close):
                    close()
                response = None
                if not isinstance(location, str) or not location:
                    raise DownloadError(
                        f"Redirect without Location header while downloading model {model_name}"
                    )
                next_url = urljoin(current_url, location)
                next_parsed = urlparse(next_url)
                if next_parsed.scheme.lower() != "https" or not next_parsed.netloc:
                    raise DownloadError(
                        f"Refusing non-HTTPS redirect while downloading model '{model_name}': "
                        f"{next_url}"
                    )
                current_url = next_url
                continue
            break
        else:
            raise DownloadError(f"Too many redirects while downloading model {model_name}")

        assert response is not None
        response.raise_for_status()
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int) and not (200 <= status_code < 300):
            raise DownloadError(
                f"Unexpected HTTP status {status_code} while downloading model {model_name}"
            )

        headers = getattr(response, "headers", None)
        if headers is not None and hasattr(headers, "get"):
            raw_len = headers.get("Content-Length") or headers.get("content-length")
            if isinstance(raw_len, (int, str)):
                try:
                    content_length = int(raw_len)
                except ValueError:
                    content_length = None
                if content_length is not None and content_length > max_bytes:
                    raise DownloadError(
                        f"Model {model_name} size ({content_length} bytes) exceeds limit "
                        f"({max_bytes} bytes)"
                    )

        chunks: list[bytes] = []
        total = 0
        streamed = False
        iter_content = getattr(response, "iter_content", None)
        if callable(iter_content):
            it = iter_content(chunk_size=BYTES_PER_MB)
            if hasattr(it, "__iter__"):
                for chunk in it:
                    if not isinstance(chunk, (bytes, bytearray)):
                        break
                    streamed = True
                    total += len(chunk)
                    if total > max_bytes:
                        raise DownloadError(
                            f"Downloaded model {model_name} exceeds maximum allowed size "
                            f"({max_bytes} bytes)"
                        )
                    chunks.append(bytes(chunk))

        if streamed:
            model_data = b"".join(chunks)
        else:
            raw_content = response.content
            if not isinstance(raw_content, (bytes, bytearray)):
                raise DownloadError(f"Failed to download model {model_name}: invalid payload")
            if len(raw_content) > max_bytes:
                raise DownloadError(
                    f"Downloaded model {model_name} exceeds maximum allowed size "
                    f"({max_bytes} bytes)"
                )
            model_data = bytes(raw_content)
        if not model_data:
            raise DownloadError(f"Downloaded empty payload for model {model_name}")
    except DownloadError:
        raise
    except requests.RequestException as e:
        logger.error("Failed to download model %s from %s: %s", model_name, model_url, e)
        msg = f"Failed to download model {model_name}: {e}"
        raise DownloadError(msg) from e
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()

    if expected_digest is not None:
        actual_digest = hashlib.sha256(model_data).hexdigest()
        if actual_digest != expected_digest:
            msg = (
                f"Checksum mismatch for model {model_name}: "
                f"expected {expected_digest}, got {actual_digest}"
            )
            raise DownloadError(msg)

    # Cache the downloaded model
    return cache.cache_model(model_name, model_url, model_data)


# Unified cache functions
def get_unified_cache() -> UnifiedCache:
    """Get the global unified cache instance."""
    return _get_unified_cache()


def clear_all_caches() -> None:
    """Clear the module-level calculator/model caches via the unified facade."""
    _get_unified_cache().clear_all()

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

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import os
import re
import tempfile
import threading
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse
from weakref import WeakValueDictionary

from famex.core.exceptions import DownloadError
from famex.utils.hessian_ops import optional_int
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import PathSecurityError, sanitize_filename, validate_safe_path

logger = get_famex_logger(__name__)

_cache_init_lock = threading.RLock()
BYTES_PER_MB = 1024 * 1024
DEFAULT_MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_MAX_HTTPS_REDIRECTS = 5
_MAX_SAFE_MODEL_NAME_LEN = 128
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}\Z")


def _redact_url_for_display(url: str) -> str:
    """Strip credentials, query parameters, and fragments before logging/storing."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return "<invalid-url>"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))


def _validate_https_download_url(url: str, *, model_name: str, is_redirect: bool = False) -> None:
    """Validate that ``url`` is an HTTPS URL without credentials or private/loopback IP literals."""
    kind = "redirect" if is_redirect else "URL"
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise DownloadError(f"Malformed {kind} while downloading model '{model_name}'") from exc

    if parsed.scheme.lower() != "https" or not parsed.hostname:
        prefix = "Refusing non-HTTPS redirect" if is_redirect else "Refusing to download model"
        if is_redirect:
            raise DownloadError(
                f"{prefix} while downloading model '{model_name}': {_redact_url_for_display(url)}"
            )
        raise DownloadError(
            f"{prefix} '{model_name}' from non-HTTPS URL: {_redact_url_for_display(url)}"
        )

    if parsed.username is not None or parsed.password is not None:
        raise DownloadError(f"Refusing {kind} with embedded credentials for model '{model_name}'")

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".localhost"):
        raise DownloadError(
            f"Refusing {kind} to loopback host '{hostname}' while downloading model '{model_name}'"
        )
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise DownloadError(
            f"Refusing {kind} to non-public IP '{hostname}' while downloading model '{model_name}'"
        )


def _open_readonly_nofollow(path: Path, *, binary: bool = True) -> Any:
    """Open ``path`` read-only without following symlinks when ``O_NOFOLLOW`` is supported."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    mode = "rb" if binary else "r"
    kwargs: dict[str, Any] = {} if binary else {"encoding": "utf-8"}
    try:
        return os.fdopen(fd, mode, **kwargs)
    except Exception:
        os.close(fd)
        raise


class CalculatorCache:
    """Simple calculator cache using weak references."""

    def __init__(self, max_size: int = 10) -> None:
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
        params = {
            "backend": backend.lower(),
            "model_name": model_name,
            "device": device,
            **kwargs,
        }
        param_str = json.dumps(params, sort_keys=True, default=repr)
        return hashlib.sha256(param_str.encode("utf-8")).hexdigest()[:16]

    def _prune_access_order(self) -> None:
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
        self._prune_access_order()
        while self._access_order:
            oldest_key = min(self._access_order, key=self._access_order.__getitem__)
            self._access_order.pop(oldest_key, None)
            if self._cache.pop(oldest_key, None) is not None:
                return True
        return False

    def evict_instance(self, calculator: Any) -> int:
        self._prune_access_order()
        matching_keys = [key for key, value in list(self._cache.items()) if value is calculator]
        for key in matching_keys:
            self._cache.pop(key, None)
            self._access_order.pop(key, None)
        return len(matching_keys)

    def clear(self) -> None:
        self._cache.clear()
        self._access_order.clear()
        self._access_counter = 0


class ModelCache:
    """Persistent model cache with version checking and integrity validation."""

    def __init__(self, cache_dir: str | None = None) -> None:
        if cache_dir is None:
            cache_dir = str(Path.home() / ".famex" / "cache" / "models")

        self.cache_dir: Path = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_file = self.cache_dir / "metadata.json"
        self._lock_file = self.cache_dir / ".metadata.lock"
        self.metadata = self._load_metadata()

    @contextlib.contextmanager
    def _metadata_lock(self) -> Generator[None, None, None]:
        """Acquire an advisory POSIX lock around metadata mutations when available."""
        lock_fd: int | None = None
        fcntl_mod: Any = None
        try:
            import fcntl as _fcntl

            fcntl_mod = _fcntl
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            lock_fd = os.open(self._lock_file, flags, 0o600)
            fcntl_mod.flock(lock_fd, fcntl_mod.LOCK_EX)
        except (ImportError, OSError):
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(lock_fd)
                lock_fd = None
        try:
            yield
        finally:
            if lock_fd is not None:
                if fcntl_mod is not None:
                    with contextlib.suppress(OSError):
                        fcntl_mod.flock(lock_fd, fcntl_mod.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        """Atomically write bytes to ``target`` via a sibling temp file."""
        if target.is_symlink():
            raise PathSecurityError(f"Refusing to write through symlink: {target}")

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.cache_dir,
                prefix=f".{target.name[:160]}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(data)
                tmp_file.flush()
            if target.is_symlink():
                raise PathSecurityError(f"Refusing to write through symlink: {target}")
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

    def _load_metadata(self) -> dict[str, Any]:
        """Load cache metadata from file safely without following symlinks."""
        if self.metadata_file.is_symlink():
            logger.warning("Refusing to load symlinked cache metadata: %s", self.metadata_file)
            return {}
        if self.metadata_file.exists():
            try:
                with _open_readonly_nofollow(self.metadata_file, binary=False) as f:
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

    def _resolve_entry_path(
        self, raw_filename: Any, *, resolved_cache_dir: Path | None = None
    ) -> Path | None:
        """Validate a metadata filename strictly and return its path within ``cache_dir``."""
        if not isinstance(raw_filename, str) or not raw_filename:
            return None
        if Path(raw_filename).name != raw_filename or raw_filename in {
            self.metadata_file.name,
            self._lock_file.name,
        }:
            return None
        try:
            if sanitize_filename(raw_filename, allow_path_sep=False) != raw_filename:
                return None
            candidate = self.cache_dir / raw_filename
            if candidate.is_symlink():
                return None
            base_resolved = (
                self.cache_dir.resolve() if resolved_cache_dir is None else resolved_cache_dir
            )
            resolved = validate_safe_path(
                raw_filename,
                base_dir=base_resolved,
                must_exist=False,
                allow_absolute=False,
            )
        except PathSecurityError:
            return None
        if resolved.parent != base_resolved:
            return None
        return resolved

    def _cached_path_from_entry(
        self, entry: Any, *, resolved_cache_dir: Path | None = None
    ) -> Path | None:
        if not isinstance(entry, dict):
            return None
        return self._resolve_entry_path(
            entry.get("filename"), resolved_cache_dir=resolved_cache_dir
        )

    def _prepare_target_filename(self, model_name: str, model_hash: str) -> tuple[str, Path]:
        try:
            safe_name = sanitize_filename(model_name, allow_path_sep=False)
        except PathSecurityError as e:
            raise ValueError(f"Invalid model name: {e}") from e
        safe_name = safe_name[:_MAX_SAFE_MODEL_NAME_LEN].rstrip("._ ")
        if not safe_name:
            raise ValueError(f"Invalid model name: {model_name!r}")
        filename = f"{safe_name}_{model_hash}.jpt"
        cached_path = self._resolve_entry_path(filename)
        if cached_path is None:
            raise ValueError(f"Cannot create safe cache path for '{filename}'")
        return filename, cached_path

    def _record_cached_entry(
        self,
        *,
        model_hash: str,
        model_name: str,
        model_url: str,
        filename: str,
        checksum: str,
        size: int,
    ) -> None:
        with self._metadata_lock():
            disk_meta = self._load_metadata()
            disk_meta.update(self.metadata)
            disk_meta[model_hash] = {
                "model_name": model_name,
                "model_url": _redact_url_for_display(model_url),
                "filename": filename,
                "checksum": checksum,
                "size": size,
            }
            self.metadata = disk_meta
            self._save_metadata()

    def get_cached_model(self, model_name: str, model_url: str) -> Path | None:
        """Get cached model if available and valid."""
        model_hash = self._get_model_hash(model_name, model_url)

        if model_hash not in self.metadata:
            disk_meta = self._load_metadata()
            if model_hash in disk_meta:
                self.metadata[model_hash] = disk_meta[model_hash]
            else:
                return None

        cache_entry = self.metadata[model_hash]
        cached_path = self._cached_path_from_entry(cache_entry)
        if cached_path is None:
            logger.warning(
                "Cached model %s has unsafe filename in metadata; removing entry",
                model_name,
            )
            with self._metadata_lock():
                self.metadata.pop(model_hash, None)
                self._save_metadata()
            return None

        if not cached_path.is_file():
            with self._metadata_lock():
                self.metadata.pop(model_hash, None)
                self._save_metadata()
            return None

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
            with self._metadata_lock():
                self.metadata.pop(model_hash, None)
                self._save_metadata()
            return None

        logger.info("Using cached model: %s", cached_path)
        return cached_path

    def cache_model(self, model_name: str, model_url: str, model_data: bytes) -> Path:
        """Cache a downloaded model payload atomically."""
        return self.cache_model_stream(
            model_name,
            model_url,
            (model_data,),
            max_bytes=max(len(model_data), 1),
            allow_empty=True,
        )

    def cache_model_stream(
        self,
        model_name: str,
        model_url: str,
        chunks: Iterable[bytes | bytearray],
        *,
        max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
        expected_sha256: str | None = None,
        allow_empty: bool = False,
    ) -> Path:
        """Stream chunks directly into a sibling temp file, verify SHA-256, and atomically commit."""
        model_hash = self._get_model_hash(model_name, model_url)
        filename, cached_path = self._prepare_target_filename(model_name, model_hash)

        if cached_path.is_symlink():
            raise ValueError(f"Cannot write safe cache path: symlink detected at {cached_path}")

        digest = hashlib.sha256()
        total = 0
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.cache_dir,
                prefix=f".{filename[:160]}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                for raw_chunk in chunks:
                    chunk_obj: Any = raw_chunk
                    if not isinstance(chunk_obj, (bytes, bytearray)):
                        break
                    chunk = bytes(chunk_obj)
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise DownloadError(
                            f"Downloaded model {model_name} exceeds maximum allowed size "
                            f"({max_bytes} bytes)"
                        )
                    digest.update(chunk)
                    tmp_file.write(chunk)
                tmp_file.flush()

            if total == 0 and not allow_empty:
                raise DownloadError(f"Downloaded empty payload for model {model_name}")

            checksum = digest.hexdigest()
            if expected_sha256 is not None and checksum != expected_sha256.lower():
                raise DownloadError(
                    f"Checksum mismatch for model {model_name}: "
                    f"expected {expected_sha256.lower()}, got {checksum}"
                )

            if cached_path.is_symlink():
                raise ValueError(f"Cannot write safe cache path: symlink detected at {cached_path}")
            os.replace(tmp_path, cached_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

        self._record_cached_entry(
            model_hash=model_hash,
            model_name=model_name,
            model_url=model_url,
            filename=filename,
            checksum=checksum,
            size=total,
        )
        logger.info("Cached model: %s", cached_path)
        return cached_path

    def verify_entries(self) -> list[dict[str, Any]]:
        """Verify all metadata entries safely and return structured results."""
        results: list[dict[str, Any]] = []
        base_resolved = self.cache_dir.resolve()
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
            cached_path = self._cached_path_from_entry(entry, resolved_cache_dir=base_resolved)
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
        """Verify file checksum safely without following symlinks."""
        if file_path.is_symlink():
            return False
        try:
            digest = hashlib.sha256()
            with _open_readonly_nofollow(file_path, binary=True) as f:
                while True:
                    chunk = f.read(BYTES_PER_MB)
                    if not chunk:
                        break
                    digest.update(chunk)
            return digest.hexdigest() == expected_checksum.lower()
        except OSError:
            return False

    def clear_cache(self, model_name: str | None = None) -> int:
        """Clear cache, optionally for a specific model."""
        base_resolved = self.cache_dir.resolve()
        if model_name is None:
            with self._metadata_lock():
                disk_meta = self._load_metadata()
                disk_meta.update(self.metadata)
                removed = len(disk_meta)
                for entry in disk_meta.values():
                    cached_path = self._cached_path_from_entry(
                        entry, resolved_cache_dir=base_resolved
                    )
                    if (
                        cached_path is not None
                        and cached_path.is_file()
                        and not cached_path.is_symlink()
                    ):
                        cached_path.unlink(missing_ok=True)
                # Also sweep orphaned .jpt / .tmp files directly inside cache_dir
                with contextlib.suppress(OSError):
                    for child in self.cache_dir.iterdir():
                        if (
                            not child.is_symlink()
                            and child.is_file()
                            and child.suffix in {".jpt", ".tmp"}
                        ):
                            child.unlink(missing_ok=True)
                self.metadata = {}
                if self.metadata_file.exists() and not self.metadata_file.is_symlink():
                    self.metadata_file.unlink(missing_ok=True)
                return removed

        with self._metadata_lock():
            to_remove = []
            for model_hash, entry in self.metadata.items():
                if isinstance(entry, dict) and entry.get("model_name") == model_name:
                    cached_path = self._cached_path_from_entry(
                        entry, resolved_cache_dir=base_resolved
                    )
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
        base_resolved = self.cache_dir.resolve()

        for entry in self.metadata.values():
            cached_path = self._cached_path_from_entry(entry, resolved_cache_dir=base_resolved)
            if cached_path is not None and cached_path.is_file() and isinstance(entry, dict):
                raw_size = optional_int(entry.get("size", 0))
                if raw_size is None or raw_size < 0:
                    try:
                        raw_size = int(cached_path.stat().st_size)
                    except OSError:
                        raw_size = 0
                total_size += raw_size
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
        self.calculator_cache.clear()
        self.model_cache.clear_cache()

    def get_cache_info(self) -> dict[str, Any]:
        return {
            "calculator_cache": {
                "size": len(self.calculator_cache._cache),
                "max_size": self.calculator_cache.max_size,
            },
            "model_cache": self.model_cache.get_cache_info(),
        }


_calculator_cache: CalculatorCache | None = None
_model_cache: ModelCache | None = None
_unified_cache: UnifiedCache | None = None


def _get_calculator_cache() -> CalculatorCache:
    global _calculator_cache
    if _calculator_cache is None:
        with _cache_init_lock:
            if _calculator_cache is None:
                _calculator_cache = CalculatorCache()
    return _calculator_cache


def _get_model_cache() -> ModelCache:
    global _model_cache
    if _model_cache is None:
        with _cache_init_lock:
            if _model_cache is None:
                _model_cache = ModelCache()
    return _model_cache


def _get_unified_cache() -> UnifiedCache:
    global _unified_cache
    if _unified_cache is None:
        with _cache_init_lock:
            if _unified_cache is None:
                _unified_cache = UnifiedCache()
    return _unified_cache


def get_cached_calculator(
    backend: str,
    model_name: str | None,
    device: str | None,
    **kwargs: Any,
) -> Any | None:
    """Get a cached calculator if available."""
    cache = _get_calculator_cache()
    return cache.get(backend, model_name, device, **kwargs)


def cache_calculator(
    calculator: Any,
    backend: str,
    model_name: str | None,
    device: str | None,
    **kwargs: Any,
) -> str:
    """Cache a calculator."""
    cache = _get_calculator_cache()
    return cache.put(calculator, backend, model_name, device, **kwargs)


def evict_cached_calculator(calculator: Any) -> int:
    """Evict ``calculator`` from the global calculator cache if present."""
    if _calculator_cache is None:
        return 0
    return _calculator_cache.evict_instance(calculator)


def get_model_cache() -> ModelCache:
    """Get the global model cache instance."""
    return _get_model_cache()


def _iter_response_chunks(response: Any, model_name: str, max_bytes: int) -> Iterable[bytes]:
    """Yield byte chunks from ``response`` without extra full-payload copies."""
    iter_content = getattr(response, "iter_content", None)
    if callable(iter_content):
        it = iter_content(chunk_size=BYTES_PER_MB)
        if hasattr(it, "__iter__"):
            streamed = False
            for chunk in it:
                if not isinstance(chunk, (bytes, bytearray)):
                    break
                streamed = True
                if chunk:
                    yield bytes(chunk)
            if streamed:
                return

    raw_content = getattr(response, "content", None)
    if not isinstance(raw_content, (bytes, bytearray)):
        raise DownloadError(f"Failed to download model {model_name}: invalid payload")
    if len(raw_content) > max_bytes:
        raise DownloadError(
            f"Downloaded model {model_name} exceeds maximum allowed size ({max_bytes} bytes)"
        )
    if raw_content:
        yield bytes(raw_content)


def download_and_cache_model(
    model_name: str,
    model_url: str,
    *,
    expected_sha256: str | None = None,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
) -> Path:
    """Download and cache a model, using cache if available."""
    _validate_https_download_url(model_url, model_name=model_name, is_redirect=False)

    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    expected_digest: str | None = None
    if expected_sha256 is not None:
        stripped_sha = expected_sha256.strip()
        if not _SHA256_RE.match(stripped_sha):
            raise ValueError(
                f"expected_sha256 must be a 64-character hex SHA-256 digest, got {expected_sha256!r}"
            )
        expected_digest = stripped_sha.lower()

    cache = _get_model_cache()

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
        with cache._metadata_lock():
            cache.metadata.pop(model_hash, None)
            cache._save_metadata()

    import requests

    from famex.io.http import get_with_retries  # deferred: avoid loading famex.io at import time

    redacted_url = _redact_url_for_display(model_url)
    logger.info("Downloading model %s from %s", model_name, redacted_url)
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
                _validate_https_download_url(next_url, model_name=model_name, is_redirect=True)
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

        return cache.cache_model_stream(
            model_name,
            model_url,
            _iter_response_chunks(response, model_name, max_bytes),
            max_bytes=max_bytes,
            expected_sha256=expected_digest,
            allow_empty=False,
        )
    except DownloadError:
        raise
    except requests.RequestException as e:
        logger.error("Failed to download model %s from %s: %s", model_name, redacted_url, e)
        msg = f"Failed to download model {model_name}: {e}"
        raise DownloadError(msg) from e
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()


def get_unified_cache() -> UnifiedCache:
    """Get the global unified cache instance."""
    return _get_unified_cache()


def clear_all_caches() -> None:
    """Clear the module-level calculator/model caches via the unified facade."""
    _get_unified_cache().clear_all()

"""Centralized lazy dependency management for FAMEX."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import threading
from pathlib import Path
from typing import Any

from famex.backends.constants import BACKEND_SPECS, format_install_command
from famex.core.exceptions import DependencyError

PACKAGE_NAME_MAP: dict[str, str] = {
    "pyscf_dispersion": "pyscf.dispersion.dftd3",
    **{
        key: spec.import_module
        for spec in BACKEND_SPECS
        if spec.import_module
        for key in (spec.name, *spec.requirements[:1])
    },
}

_MISSING = object()


def _find_sub_spec_via_meta_path(fullname: str, locations: Any) -> Any:
    """Query ``PathFinder`` first, then custom ``sys.meta_path`` finders (e.g. PEP 660)."""
    try:
        sub_spec = importlib.machinery.PathFinder.find_spec(fullname, locations)
    except KeyError:
        # Python 3.13+ constructs _NamespacePath eagerly for nested PEP 420 namespace
        # subpackages (e.g. orb_models.forcefield.inference), looking up the unimported
        # parent in sys.modules. Synthesize a namespace spec from matching directories
        # so lazy availability checks never need to import parent packages.
        leaf = fullname.rsplit(".", 1)[-1]
        if ns_dirs := [str(c) for loc in locations if (c := Path(loc) / leaf).is_dir()]:
            ns_spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
            ns_spec.submodule_search_locations = ns_dirs
            return ns_spec
        sub_spec = None
    if sub_spec is not None:
        return sub_spec
    for finder in sys.meta_path:
        if finder is not importlib.machinery.PathFinder and callable(
            find_spec := getattr(finder, "find_spec", None)
        ):
            try:
                if (spec := find_spec(fullname, locations)) is not None:
                    return spec
            except (ImportError, TypeError, ValueError, AttributeError, KeyError):
                continue
    return None


def _probe_module_available(package_name: str) -> bool:
    """Probe whether ``package_name`` (possibly dotted) can be located without importing it."""
    parts = package_name.split(".")
    if not package_name or any(not part for part in parts):
        return False
    if package_name in sys.modules:
        return sys.modules[package_name] is not None

    spec: Any = None
    for idx in range(len(parts)):
        prefix = ".".join(parts[: idx + 1])
        if prefix in sys.modules:
            mod: Any = sys.modules[prefix]
            if mod is None:
                return False
            mod_spec = getattr(mod, "__spec__", None)
            if mod_spec is None and (mod_path := getattr(mod, "__path__", None)) is not None:
                mod_spec = importlib.machinery.ModuleSpec(prefix, loader=None, is_package=True)
                mod_spec.submodule_search_locations = list(mod_path)
            if mod_spec is not None:
                spec = mod_spec
                continue
            if idx == 0:
                return False
        if idx == 0:
            spec = importlib.util.find_spec(prefix)
        else:
            locations = spec.submodule_search_locations
            spec = (
                _find_sub_spec_via_meta_path(prefix, locations) if locations is not None else None
            )
        if spec is None:
            return False
    return True


class DependencyManager:
    """Manages optional dependencies with lazy loading and consistent error handling."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[str, Any] = {}
        self._availability_cache: dict[str, bool] = {}
        self._env_fingerprint: tuple[tuple[str, ...], tuple[int, ...]] = (
            self._current_env_fingerprint()
        )
        self._env_generation: int = 0
        self._cache_generation: int = 0

    @property
    def env_generation(self) -> int:
        """Monotonic counter incremented when ``sys.path``/``sys.meta_path`` changes."""
        with self._lock:
            self._invalidate_negative_if_env_changed()
            return self._env_generation

    @staticmethod
    def _current_env_fingerprint() -> tuple[tuple[str, ...], tuple[int, ...]]:
        return (tuple(sys.path), tuple(id(f) for f in sys.meta_path))

    def _invalidate_negative_if_env_changed(self) -> None:
        with self._lock:
            current = self._current_env_fingerprint()
            if current != self._env_fingerprint:
                self._env_fingerprint = current
                self._env_generation += 1
                self.clear_failed_cache()

    def clear_failed_cache(self) -> None:
        """Clear availability cache entries and purge failed ``_MISSING`` sentinels."""
        with self._lock:
            self._cache_generation += 1
            self._availability_cache.clear()
            for key in [k for k, v in self._cache.items() if v is _MISSING]:
                del self._cache[key]

    def _check_availability_lazy(self, package_name: str) -> bool:
        """Lazily check if a package is available without importing it."""
        with self._lock:
            self._invalidate_negative_if_env_changed()
            if package_name in self._availability_cache:
                return self._availability_cache[package_name]
            gen = self._cache_generation
        try:
            available = _probe_module_available(package_name)
        except (ImportError, ValueError, AttributeError):
            available = False
        with self._lock:
            if self._cache_generation == gen:
                self._availability_cache[package_name] = available
            return available

    def _load_dependency(
        self, name: str, fallback_value: Any = None, *, _out_error: list[ImportError] | None = None
    ) -> Any:
        """Load a dependency only when it is actually needed."""
        with self._lock:
            self._invalidate_negative_if_env_changed()
            if name in self._cache:
                cached = self._cache[name]
                return fallback_value if cached is _MISSING else cached
            gen = self._cache_generation
        import_err: ImportError | None = None
        try:
            loaded: Any = importlib.import_module(name)
        except ImportError as exc:
            loaded = _MISSING
            import_err = exc
        with self._lock:
            if self._cache_generation == gen:
                self._cache[name] = loaded
                if loaded is _MISSING:
                    prev_avail = self._availability_cache.get(name)
                    self._availability_cache[name] = False
                    if prev_avail is True:
                        self._env_generation += 1
        if import_err is not None and _out_error is not None:
            _out_error.append(import_err)
        return fallback_value if loaded is _MISSING else loaded

    @staticmethod
    def _resolve_package_name(name: str) -> str:
        return PACKAGE_NAME_MAP.get(name.lower(), name)

    def get(self, name: str, default: Any = None) -> Any:
        """Get a dependency, loading it lazily if needed."""
        return self._load_dependency(self._resolve_package_name(name), default)

    def has(self, name: str) -> bool:
        """Check if a dependency is available without importing it."""
        return self._check_availability_lazy(self._resolve_package_name(name))

    def require(self, name: str, purpose: str = "this functionality") -> Any:
        """Require a dependency, raising DependencyError if not available."""
        resolved = self._resolve_package_name(name)
        with self._lock:
            self._invalidate_negative_if_env_changed()
            cached = self._cache.get(resolved)
        if cached is not None and cached is not _MISSING:
            return cached
        import_errors: list[ImportError] = []
        value = (
            self._load_dependency(resolved, _out_error=import_errors)
            if self._check_availability_lazy(resolved)
            else None
        )
        if value is None:
            err = DependencyError(name, purpose, format_install_command(name))
            if import_errors:
                raise err from import_errors[0]
            raise err
        return value


deps = DependencyManager()

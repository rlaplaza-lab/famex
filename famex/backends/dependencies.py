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
    "torch": "torch",
    "jax": "jax",
    "torch_sim": "torch_sim",
    "torch-sim": "torch_sim",
    "pysmiles": "pysmiles",
    "rdkit": "rdkit",
    "pyscf_dispersion": "pyscf.dispersion.dftd3",
    **{
        key: spec.import_module
        for spec in BACKEND_SPECS
        if spec.import_module
        for key in (spec.name, *spec.requirements[:1])
    },
}

_ATTR_LOADERS: dict[str, tuple[str, str]] = {
    "fairchem_pretrained_mlip": ("fairchem.core", "pretrained_mlip"),
    "fairchem_calculator": ("fairchem.core", "FAIRChemCalculator"),
    "fairchem_dftd3_calculator": ("fairchem.core", "DFTD3Calculator"),
    "fairchem_inference_settings": (
        "fairchem.core.units.mlip_unit.api.inference",
        "InferenceSettings",
    ),
}

_FAIRCHEM_ALIASES: frozenset[str] = frozenset(k for k in _ATTR_LOADERS if k.startswith("fairchem_"))
_FAIRCHEM_OPTIONAL_ALIASES: frozenset[str] = frozenset(
    {"fairchem_dftd3_calculator", "fairchem_inference_settings"}
)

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
        ns_dirs = [str(candidate) for loc in locations if (candidate := Path(loc) / leaf).is_dir()]
        if ns_dirs:
            ns_spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
            ns_spec.submodule_search_locations = ns_dirs
            return ns_spec
        sub_spec = None
    if sub_spec is not None:
        return sub_spec
    for finder in sys.meta_path:
        if finder is importlib.machinery.PathFinder:
            continue
        find_spec = getattr(finder, "find_spec", None)
        if callable(find_spec):
            try:
                spec = find_spec(fullname, locations)
            except (ImportError, TypeError, ValueError, AttributeError, KeyError):
                spec = None
            if spec is not None:
                return spec
    return None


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
            if not package_name or any(not part for part in package_name.split(".")):
                available = False
            elif package_name in sys.modules:
                available = sys.modules[package_name] is not None
            elif "." in package_name:
                parts = package_name.split(".")
                spec: Any = None
                available = True
                for idx in range(len(parts)):
                    prefix = ".".join(parts[: idx + 1])
                    if prefix in sys.modules:
                        mod: Any = sys.modules[prefix]
                        if mod is None:
                            available = False
                            break
                        mod_spec = getattr(mod, "__spec__", None)
                        if mod_spec is None:
                            mod_path = getattr(mod, "__path__", None)
                            if mod_path is not None:
                                mod_spec = importlib.machinery.ModuleSpec(
                                    prefix, loader=None, is_package=True
                                )
                                mod_spec.submodule_search_locations = list(mod_path)
                        if mod_spec is not None:
                            spec = mod_spec
                            continue
                        if idx == 0:
                            available = False
                            break
                    if idx == 0:
                        spec = importlib.util.find_spec(prefix)
                    else:
                        locations = spec.submodule_search_locations if spec is not None else None
                        spec = (
                            _find_sub_spec_via_meta_path(prefix, locations)
                            if locations is not None
                            else None
                        )
                    if spec is None:
                        available = False
                        break
            else:
                available = importlib.util.find_spec(package_name) is not None
        except (ImportError, ValueError, AttributeError):
            available = False
        with self._lock:
            if self._cache_generation == gen:
                self._availability_cache[package_name] = available
            return available

    def _load_dependency(self, name: str, fallback_value: Any = None) -> Any:
        """Load a dependency only when it is actually needed."""
        with self._lock:
            self._invalidate_negative_if_env_changed()
            if name in self._cache:
                cached = self._cache[name]
                return fallback_value if cached is _MISSING else cached
            gen = self._cache_generation
        try:
            loader = _ATTR_LOADERS.get(name)
            if loader is not None:
                loaded: Any = getattr(importlib.import_module(loader[0]), loader[1])
            else:
                loaded = importlib.import_module(name)
        except (ImportError, AttributeError):
            loaded = _MISSING
        with self._lock:
            if self._cache_generation == gen:
                self._cache[name] = loaded
                if loaded is _MISSING and name not in _FAIRCHEM_OPTIONAL_ALIASES:
                    self._availability_cache[self._resolve_availability_package(name)] = False
        return fallback_value if loaded is _MISSING else loaded

    @staticmethod
    def _resolve_package_name(name: str) -> str:
        lower = name.lower()
        if lower in _ATTR_LOADERS:
            return lower
        return PACKAGE_NAME_MAP.get(lower, name)

    @classmethod
    def _resolve_availability_package(cls, name: str) -> str:
        lower = name.lower()
        if lower in _FAIRCHEM_ALIASES:
            return PACKAGE_NAME_MAP["fairchem"]
        loader = _ATTR_LOADERS.get(lower)
        return loader[0] if loader is not None else cls._resolve_package_name(name)

    def get(self, name: str, default: Any = None) -> Any:
        """Get a dependency, loading it lazily if needed."""
        return self._load_dependency(self._resolve_package_name(name), default)

    def has(self, name: str) -> bool:
        """Check if a dependency is available without importing it."""
        return self._check_availability_lazy(self._resolve_availability_package(name))

    def require(self, name: str, purpose: str = "this functionality") -> Any:
        """Require a dependency, raising DependencyError if not available."""
        resolved = self._resolve_package_name(name)
        with self._lock:
            cached = self._cache.get(resolved)
        if (cached is None or cached is _MISSING) and not self._check_availability_lazy(
            self._resolve_availability_package(name)
        ):
            install_key = "fairchem" if name.lower() in _FAIRCHEM_ALIASES else name
            raise DependencyError(name, purpose, format_install_command(install_key))
        value = self.get(name)
        if value is None:
            install_key = "fairchem" if name.lower() in _FAIRCHEM_ALIASES else name
            raise DependencyError(name, purpose, format_install_command(install_key))
        return value


deps = DependencyManager()

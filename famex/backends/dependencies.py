"""Centralized dependency management for FAMEX.

This module handles all optional dependencies and provides consistent
import patterns across the package with lazy loading.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
from typing import Any

from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_SO3LR,
    BACKEND_TBLITE,
    BACKEND_UMA,
    format_install_command,
)
from famex.utils.validation import DependencyError

PACKAGE_NAME_MAP: dict[str, str] = {
    "torch": "torch",
    "sella": "sella",
    BACKEND_AIMNET2: "torch",
    "aimnet": "aimnet",
    "fairchem": "fairchem.core",
    BACKEND_UMA: "fairchem.core",
    BACKEND_SO3LR: "so3lr",
    BACKEND_MACE: "mace.calculators",
    "orb_models": "orb_models",
    BACKEND_ORB: "orb_models",
    BACKEND_TBLITE: "tblite",
    "upet": "upet",
    BACKEND_PET: "upet",
    "pyscf": "pyscf",
    BACKEND_PYSCF: "pyscf",
    "pyscf_dispersion": "pyscf.dispersion.dftd3",
}

_FAIRCHEM_ALIASES: frozenset[str] = frozenset(
    {
        "fairchem_pretrained_mlip",
        "fairchem_calculator",
        "fairchem_dftd3_calculator",
        "fairchem_inference_settings",
    }
)

_MISSING = object()


class DependencyManager:
    """Manages optional dependencies with lazy loading and consistent error handling.

    This class provides a centralized way to handle optional dependencies
    across the FAMEX codebase, with lazy loading to avoid importing heavy
    ML backends until actually needed.
    """

    def __init__(self) -> None:
        """Initialize the dependency manager with empty caches."""
        self._cache: dict[str, Any] = {}
        self._availability_cache: dict[str, bool] = {}

    def _check_availability_lazy(self, package_name: str) -> bool:
        """Lazily check if a package is available without importing it.

        This uses importlib.util.find_spec to check package availability
        without actually importing the module, avoiding heavy imports.

        Parameters
        ----------
        package_name : str
            Name of the package to check

        Returns
        -------
        bool
            True if package is available, False otherwise

        """
        if package_name not in self._availability_cache:
            try:
                if not package_name or any(not part for part in package_name.split(".")):
                    available = False
                elif package_name in sys.modules:
                    available = sys.modules[package_name] is not None
                elif "." in package_name:
                    parts = package_name.split(".")
                    top_spec = importlib.util.find_spec(parts[0])
                    if top_spec is None:
                        available = False
                    else:
                        spec = top_spec
                        available = True
                        for part in parts[1:]:
                            locations = spec.submodule_search_locations
                            if locations is None:
                                available = False
                                break
                            sub_spec = importlib.machinery.PathFinder.find_spec(part, locations)
                            if sub_spec is None:
                                if parts[0] in sys.modules:
                                    available = importlib.util.find_spec(package_name) is not None
                                else:
                                    available = False
                                break
                            spec = sub_spec
                else:
                    available = importlib.util.find_spec(package_name) is not None
                self._availability_cache[package_name] = available
            except (ImportError, ValueError, AttributeError):
                self._availability_cache[package_name] = False
        return self._availability_cache[package_name]

    def _load_dependency(self, name: str, fallback_value: Any = None) -> Any:
        """Load a dependency only when it's actually needed.

        Parameters
        ----------
        name : str
            Name of the dependency to load
        fallback_value : Any, optional
            Value to return if import fails

        Returns
        -------
        Any
            The loaded module or fallback value

        """
        if name not in self._cache:
            try:
                if name == "torch":
                    import torch

                    self._cache["torch"] = torch
                elif name == "sella":
                    from sella import Sella

                    self._cache["sella"] = Sella
                elif name == "so3lr":
                    import so3lr

                    self._cache["so3lr"] = so3lr
                elif name == "tblite":
                    import tblite.ase

                    self._cache["tblite"] = tblite.ase
                elif name == "fairchem_pretrained_mlip":
                    from fairchem.core import pretrained_mlip

                    self._cache["fairchem_pretrained_mlip"] = pretrained_mlip
                elif name == "fairchem_calculator":
                    from fairchem.core import FAIRChemCalculator

                    self._cache["fairchem_calculator"] = FAIRChemCalculator
                elif name == "fairchem_dftd3_calculator":
                    from fairchem.core import DFTD3Calculator

                    self._cache["fairchem_dftd3_calculator"] = DFTD3Calculator
                elif name == "fairchem_inference_settings":
                    from fairchem.core.units.mlip_unit.api.inference import (
                        InferenceSettings,
                    )

                    self._cache["fairchem_inference_settings"] = InferenceSettings
                else:
                    # Generic import
                    module = importlib.import_module(name)
                    self._cache[name] = module
            except ImportError:
                self._cache[name] = _MISSING
        cached = self._cache[name]
        return fallback_value if cached is _MISSING else cached

    @staticmethod
    def _resolve_package_name(name: str) -> str:
        return PACKAGE_NAME_MAP.get(name.lower(), name.lower())

    @classmethod
    def _resolve_availability_package(cls, name: str) -> str:
        lowered = name.lower()
        if lowered in _FAIRCHEM_ALIASES:
            return PACKAGE_NAME_MAP["fairchem"]
        return cls._resolve_package_name(lowered)

    def get(self, name: str, default: Any = None) -> Any:
        """Get a dependency, loading it lazily if needed."""
        return self._load_dependency(self._resolve_package_name(name), default)

    def has(self, name: str) -> bool:
        """Check if a dependency is available without importing it."""
        return self._check_availability_lazy(self._resolve_availability_package(name))

    def require(self, name: str, purpose: str = "this functionality") -> Any:
        """Require a dependency, raising DependencyError if not available."""
        lowered = name.lower()
        install_key = "fairchem" if lowered in _FAIRCHEM_ALIASES else name
        load_key = self._resolve_package_name(name)
        avail_pkg = self._resolve_availability_package(name)
        if not self._check_availability_lazy(avail_pkg):
            raise DependencyError(name, purpose, format_install_command(install_key))
        value = self.get(load_key)
        if value is None:
            raise DependencyError(name, purpose, format_install_command(install_key))
        return value


# Global dependency manager instance
deps = DependencyManager()

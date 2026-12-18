"""famex.potentials - lightweight package init.

This module provides small, stable factories and class names for the
potential backends. Heavy backends are imported only when their optional
dependencies are available (via ``famex.backends.dependencies.deps``). When a backend
is unavailable, a clear ImportError is raised with installation instructions.
"""

import importlib
from typing import Any

from famex.backends.availability import get_available_backends, is_backend_available
from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_MOCK,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_SO3LR,
    BACKEND_TBLITE,
    BACKEND_UMA,
)
from famex.backends.registry import BACKEND_CLASSES, calculator_registry
from famex.core.exceptions import BackendError
from famex.potentials._load_utils import BACKEND_LOAD_EXCEPTIONS, raise_backend_load_error
from famex.potentials.base_potential import BasePotential
from famex.potentials.mock_potential import MockCalculator

__all__ = [
    "BasePotential",
    "MockCalculator",
    "get_aimnet2_calculator",
    "get_mace_calculator",
    "get_orb_calculator",
    "get_pet_calculator",
    "get_so3lr_calculator",
    "get_pyscf_calculator",
    "get_tblite_calculator",
    "get_uma_calculator",
]


def _get_calculator_generic(backend: str, **kwargs: Any) -> Any:
    """Create a calculator instance for the given backend via ``calculator_registry``."""
    backend_key = backend.lower()
    if backend_key not in BACKEND_CLASSES:
        allowed = sorted(name for name in BACKEND_CLASSES if name != BACKEND_MOCK)
        raise BackendError(backend, allowed, "calculator creation")

    if not is_backend_available(backend_key):
        raise BackendError(backend, get_available_backends(), "calculator creation")

    module_name, class_or_func_name = BACKEND_CLASSES[backend_key]
    try:
        module = importlib.import_module(module_name)
        class_or_func = getattr(module, class_or_func_name)
    except BACKEND_LOAD_EXCEPTIONS as exc:
        raise_backend_load_error(backend, kwargs.get("model_name"), exc)

    if not callable(class_or_func):
        raise TypeError(f"Expected callable, got {type(class_or_func)}")

    try:
        return calculator_registry.create_calculator(backend_key, **kwargs)
    except BackendError:
        raise
    except BACKEND_LOAD_EXCEPTIONS as exc:
        raise_backend_load_error(backend, kwargs.get("model_name"), exc)


def get_uma_calculator(**kwargs: Any) -> Any:
    """Get UMA (Universal Materials Architecture) calculator."""
    return _get_calculator_generic(BACKEND_UMA, **kwargs)


def get_so3lr_calculator(**kwargs: Any) -> Any:
    """Get SO3LR (SO(3) Local Reference) calculator."""
    return _get_calculator_generic(BACKEND_SO3LR, **kwargs)


def get_aimnet2_calculator(**kwargs: Any) -> Any:
    """Get AIMNet2 calculator."""
    return _get_calculator_generic(BACKEND_AIMNET2, **kwargs)


def get_mace_calculator(**kwargs: Any) -> Any:
    """Get MACE calculator."""
    return _get_calculator_generic(BACKEND_MACE, **kwargs)


def get_orb_calculator(**kwargs: Any) -> Any:
    """Get Orb calculator."""
    return _get_calculator_generic(BACKEND_ORB, **kwargs)


def get_tblite_calculator(**kwargs: Any) -> Any:
    """Get tblite (xTB) calculator."""
    return _get_calculator_generic(BACKEND_TBLITE, **kwargs)


def get_pet_calculator(**kwargs: Any) -> Any:
    """Get PET-MAD calculator."""
    return _get_calculator_generic(BACKEND_PET, **kwargs)


def get_pyscf_calculator(**kwargs: Any) -> Any:
    """Get PySCF calculator."""
    return _get_calculator_generic(BACKEND_PYSCF, **kwargs)

"""Calculator registry and creation for FAMEX."""

from __future__ import annotations

import importlib
import threading
from typing import TYPE_CHECKING, Any

from famex.backends import cache
from famex.backends.availability import clear_reason_cache, get_available_backends
from famex.backends.constants import (
    BACKEND_CLASSES,
    BACKEND_ORB,
    BACKEND_PYSCF,
    BACKEND_SO3LR,
    BACKEND_TBLITE,
    BACKEND_UMA,
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    MODEL_PATH_BACKENDS,
    normalize_backend_name,
)
from famex.backends.model_names import normalize_backend_cache_kwargs
from famex.core.exceptions import BackendError
from famex.utils.device import resolve_backend_device
from famex.utils.logging import get_famex_logger
from famex.utils.validation import clean_optional_str

if TYPE_CHECKING:
    from collections.abc import Callable

logger = get_famex_logger(__name__)


def unavailable_backend_error(
    backend: str,
    *,
    load_err: BaseException | None = None,
    context: str = "calculator creation",
) -> BackendError:
    """Build a ``BackendError`` listing alternative available non-mock backends."""
    backend_key = normalize_backend_name(backend)
    available = [
        b
        for b in get_available_backends(include_mock=False)
        if normalize_backend_name(b) != backend_key
    ]
    if load_err is not None:
        return BackendError(
            backend,
            available,
            f"{context} (load failed: {type(load_err).__name__}: {load_err})",
        )
    return BackendError(backend, available, context)


def _warn_if_model_path_unsupported(
    backend: str,
    backend_key: str,
    model_path: str | None,
) -> bool:
    """Return True when ``model_path`` applies to ``backend_key``; warn otherwise."""
    if model_path is None:
        return False
    if backend_key in MODEL_PATH_BACKENDS or backend_key not in BACKEND_CLASSES:
        return True
    logger.warning(
        "Ignoring model_path=%r for backend=%r (only supported by: %s)",
        model_path,
        backend,
        ", ".join(sorted(MODEL_PATH_BACKENDS)),
    )
    return False


class CalculatorRegistry:
    """Registry for calculator creation with lazy backend loading."""

    def __init__(self) -> None:
        self._registry: dict[str, Callable[..., Any]] = {}
        self._custom_backends: set[str] = set()
        self._load_errors: dict[str, BaseException] = {}
        self._lock = threading.RLock()

    def get_load_error(self, backend_name: str) -> BaseException | None:
        with self._lock:
            return self._load_errors.get(normalize_backend_name(backend_name))

    def clear_load_errors(self) -> None:
        with self._lock:
            self._load_errors.clear()

    def _load_backend(self, backend_name: str) -> None:
        backend_key = normalize_backend_name(backend_name)
        with self._lock:
            if backend_key in self._registry or backend_key not in BACKEND_CLASSES:
                return
            module_name, class_name = BACKEND_CLASSES[backend_key]

        try:
            logger.debug("Loading backend '%s' from %s.%s", backend_key, module_name, class_name)
            module = importlib.import_module(module_name)
            calculator_cls = getattr(module, class_name)
            if not callable(calculator_cls):
                raise TypeError(f"Expected callable, got {type(calculator_cls)}")
            with self._lock:
                if backend_key not in self._registry:
                    self._registry[backend_key] = calculator_cls
                self._load_errors.pop(backend_key, None)
        except (ImportError, AttributeError, TypeError, OSError, RuntimeError) as exc:
            with self._lock:
                if backend_key not in self._registry:
                    self._load_errors[backend_key] = exc
            clear_reason_cache()
            if isinstance(exc, ImportError):
                logger.debug("Backend '%s' not available (ImportError): %s", backend_key, exc)
            else:
                logger.error(
                    "Failed to load backend '%s' from %s.%s: %s",
                    backend_key,
                    module_name,
                    class_name,
                    exc,
                )

    def register(self, backend_name: str, factory_func: Callable[..., Any]) -> None:
        """Register a calculator factory under a backend name."""
        key = normalize_backend_name(backend_name)
        with self._lock:
            self._registry[key] = factory_func
            self._custom_backends.add(key)
            self._load_errors.pop(key, None)
        clear_reason_cache()

    def is_custom_registered(self, name: str) -> bool:
        key = normalize_backend_name(name)
        with self._lock:
            return key in self._custom_backends and key in self._registry

    def is_registered(self, name: str) -> bool:
        with self._lock:
            return normalize_backend_name(name) in self._registry

    def registered_backends(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._registry))

    def __contains__(self, name: str) -> bool:
        return self.is_registered(name)

    def create_calculator(
        self,
        backend: str,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        *,
        _prevalidated: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Create a calculator for a registered backend."""
        backend_key = normalize_backend_name(backend)
        self._load_backend(backend_key)
        with self._lock:
            calculator_cls = self._registry.get(backend_key)
            load_err = self._load_errors.get(backend_key) if calculator_cls is None else None
        if calculator_cls is None:
            err = unavailable_backend_error(backend, load_err=load_err)
            if load_err is not None:
                raise err from load_err
            raise err

        factory_kwargs = kwargs.copy()
        clean_model = clean_optional_str(model_name)
        if clean_model is not None:
            factory_kwargs["model_name"] = clean_model

        if _prevalidated:
            if model_path is not None:
                factory_kwargs["model_path"] = model_path
            factory_kwargs["device"] = device
        else:
            if _warn_if_model_path_unsupported(backend, backend_key, model_path):
                factory_kwargs["model_path"] = model_path
            factory_kwargs["device"] = resolve_backend_device(backend_key, device)

        return calculator_cls(**factory_kwargs)


calculator_registry = CalculatorRegistry()


def create_calculator(
    backend: str,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    charge: int | None = None,
    mult: int | None = None,
    use_cache: bool = True,
    verbose: int = 1,
    needs_hessian: bool = False,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
    **kwargs: Any,
) -> Any:
    """Create an ASE calculator for a backend, reusing a cached one when possible."""
    factory_kwargs: dict[str, Any] = {
        **kwargs,
        "default_charge": default_charge,
        "default_spin": default_spin,
    }
    if charge is not None:
        factory_kwargs["charge"] = charge
    if mult is not None:
        factory_kwargs["mult"] = mult

    backend_lower = normalize_backend_name(backend)
    if backend_lower == BACKEND_UMA:
        factory_kwargs["needs_hessian"] = needs_hessian
        if task_name is not None:
            factory_kwargs["task_name"] = task_name
        if dftd3_functional is not None:
            factory_kwargs["dftd3_functional"] = dftd3_functional
    else:
        if backend_lower == BACKEND_ORB and bool(factory_kwargs.get("compile_model", False)):
            factory_kwargs["needs_hessian"] = needs_hessian
        if task_name is not None or dftd3_functional is not None:
            logger.warning(
                "Ignoring UMA-only options task_name=%r dftd3_functional=%r for backend=%r",
                task_name,
                dftd3_functional,
                backend,
            )

    effective_model_path = (
        model_path if _warn_if_model_path_unsupported(backend, backend_lower, model_path) else None
    )
    resolved_device = resolve_backend_device(backend_lower, device)

    def _build_calculator() -> Any:
        build_kwargs = dict(factory_kwargs)
        if backend_lower in {BACKEND_PYSCF, BACKEND_TBLITE}:
            build_kwargs["verbose"] = verbose
        return calculator_registry.create_calculator(
            backend=backend_lower,
            model_name=model_name,
            model_path=effective_model_path,
            device=resolved_device,
            _prevalidated=True,
            **build_kwargs,
        )

    if use_cache and backend_lower != BACKEND_SO3LR:
        cache_model_name, cache_model_path, cache_kwargs = normalize_backend_cache_kwargs(
            backend_lower,
            model_name,
            model_path=effective_model_path,
            default_spin=default_spin,
            verbose=verbose,
            factory_kwargs=factory_kwargs,
        )
        return cache.get_or_create_cached_calculator(
            _build_calculator,
            backend=backend_lower,
            model_name=cache_model_name,
            model_path=cache_model_path,
            device=resolved_device,
            **cache_kwargs,
        )
    return _build_calculator()

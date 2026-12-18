"""Calculator registry and creation for FAMEX."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from famex.backends import cache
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
    DEFAULT_TBLITE_MODEL,
)
from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.core.exceptions import BackendError
from famex.utils.device import resolve_backend_device
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from collections.abc import Callable

logger = get_famex_logger(__name__)

BACKEND_CLASSES: dict[str, tuple[str, str]] = {
    BACKEND_UMA: ("famex.potentials.uma_potential", "UMAPotential"),
    BACKEND_SO3LR: ("famex.potentials.so3lr_potential", "SO3LRPotential"),
    BACKEND_AIMNET2: ("famex.potentials.aimnet2_potential", "AIMNet2Potential"),
    BACKEND_MACE: ("famex.potentials.mace_potential", "MACEPotential"),
    BACKEND_ORB: ("famex.potentials.orb_potential", "OrbPotential"),
    BACKEND_TBLITE: ("famex.potentials.tblite_potential", "TBLitePotential"),
    BACKEND_PET: ("famex.potentials.pet_potential", "PETPotential"),
    BACKEND_PYSCF: ("famex.potentials.pyscf_potential", "PySCFPotential"),
    BACKEND_MOCK: ("famex.potentials.mock_potential", "MockCalculator"),
}

_MODEL_PATH_BACKENDS: frozenset[str] = frozenset({BACKEND_AIMNET2, BACKEND_PET})


def _warn_if_model_path_unsupported(
    backend: str,
    backend_key: str,
    model_path: str | None,
) -> bool:
    """Return True when ``model_path`` applies to ``backend_key``; warn otherwise."""
    if model_path is None:
        return False
    if backend_key in _MODEL_PATH_BACKENDS or backend_key not in BACKEND_CLASSES:
        return True
    logger.warning(
        "Ignoring model_path=%r for backend=%r (only supported by: %s)",
        model_path,
        backend,
        ", ".join(sorted(_MODEL_PATH_BACKENDS)),
    )
    return False


class CalculatorRegistry:
    """Registry for calculator creation with lazy backend loading."""

    def __init__(self) -> None:
        self._registry: dict[str, Callable[..., Any]] = {}

    def _load_backend(self, backend_name: str) -> None:
        backend_key = backend_name.lower()
        if backend_key in self._registry or backend_key not in BACKEND_CLASSES:
            return

        module_name, class_name = BACKEND_CLASSES[backend_key]
        try:
            logger.debug("Loading backend '%s' from %s.%s", backend_key, module_name, class_name)
            module = importlib.import_module(module_name)
            calculator_cls = getattr(module, class_name)
            if not callable(calculator_cls):
                raise TypeError(f"Expected callable, got {type(calculator_cls)}")
            self._registry[backend_key] = calculator_cls
            logger.debug("Successfully loaded backend '%s'", backend_key)
        except ImportError as exc:
            logger.debug("Backend '%s' not available (ImportError): %s", backend_key, exc)
        except AttributeError as exc:
            logger.error(
                "Failed to load backend '%s': class '%s' not found in module '%s'. Error: %s",
                backend_key,
                class_name,
                module_name,
                exc,
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.exception(
                "Failed to load backend '%s' from module '%s': %s",
                backend_key,
                module_name,
                exc,
            )

    def register(self, backend_name: str, factory_func: Callable[..., Any]) -> None:
        """Register a calculator factory under a backend name.

        Parameters
        ----------
        backend_name : str
            Name used to look up the backend.
        factory_func : callable
            Callable that returns a calculator.

        """
        self._registry[backend_name.lower()] = factory_func

    def is_registered(self, name: str) -> bool:
        """Return True if a calculator factory is registered for ``name``."""
        return name.lower() in self._registry

    def __contains__(self, name: str) -> bool:
        return self.is_registered(name)

    def create_calculator(
        self,
        backend: str,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Create a calculator for a registered backend.

        Parameters
        ----------
        backend : str
            Backend name.
        model_name : str, optional
            Model to load; for ``tblite`` this is the xTB method.
        model_path : str, optional
            Path to a local model file.
        device : str, optional
            ``"cpu"`` or ``"cuda"``; ``None`` picks CUDA when available.
        **kwargs
            Passed to the backend's calculator.

        Returns
        -------
        Any
            An ASE-compatible calculator.

        Raises
        ------
        famex.core.exceptions.BackendError
            If the backend is not available.

        """
        backend_key = backend.lower()
        self._load_backend(backend_key)
        if backend_key not in self._registry:
            available = get_available_backends(include_mock=False)
            raise BackendError(backend, available, "calculator creation")

        calculator_cls = self._registry[backend_key]
        factory_kwargs = kwargs.copy()

        if backend_key == BACKEND_TBLITE:
            factory_kwargs["method"] = (
                model_name or factory_kwargs.get("method") or DEFAULT_TBLITE_MODEL
            )
        elif model_name is not None:
            factory_kwargs["model_name"] = model_name

        if _warn_if_model_path_unsupported(backend, backend_key, model_path):
            factory_kwargs["model_path"] = model_path
        # Always resolve: MLIP → CUDA if available; tblite → CPU (error if CUDA).
        factory_kwargs["device"] = resolve_backend_device(backend_key, device)

        if backend_key == BACKEND_MOCK:
            factory_kwargs.setdefault("backend", "generic")

        return calculator_cls(**factory_kwargs)

    def is_backend_available(self, backend: str) -> bool:
        """Return whether a backend can be used in this environment.

        Parameters
        ----------
        backend : str
            Backend name.

        Returns
        -------
        bool
            ``True`` if its dependencies are installed.

        """
        return is_backend_available(backend)


#: Shared :class:`CalculatorRegistry` used by FAMEX to create calculators.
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
    """Create an ASE calculator for a backend, reusing a cached one when possible.

    Parameters
    ----------
    backend : str
        Backend name (``uma``, ``aimnet2``, ``mace``, ``orb``, ``so3lr``, ``pet``,
        ``tblite``, ``pyscf``, ``mock``).
    model_name : str or None
        Model to load; ``None`` uses the backend default.
    model_path : str or None
        Path to a local model file, if the backend uses one.
    device : str or None
        ``"cpu"`` or ``"cuda"``; ``None`` picks CUDA when available.
    default_charge : int
        Charge used when a structure has none.
    default_spin : int
        Spin multiplicity used when a structure has none.
    charge : int, optional
        Charge that overrides ``default_charge``.
    mult : int, optional
        Spin multiplicity that overrides ``default_spin``.
    use_cache : bool, default True
        Reuse a calculator created earlier with the same settings.
    verbose : int, default 1
        Verbosity level.
    needs_hessian : bool, default False
        UMA only: prepare the model for analytical Hessians.
    task_name : str, optional
        UMA only: task head (``omol``, ``omat``, ...).
    dftd3_functional : str, optional
        UMA only: add DFT-D3(BJ) for this functional (``r2scan`` or ``pbe``).

    Returns
    -------
    Any
        An ASE-compatible calculator.

    """
    factory_kwargs: dict[str, Any] = {
        **kwargs,
        "default_charge": default_charge,
        "default_spin": default_spin,
    }
    if charge is not None:
        factory_kwargs["charge"] = charge
    if mult is not None:
        factory_kwargs["mult"] = mult

    backend_lower = backend.lower()
    if backend_lower in {BACKEND_UMA, BACKEND_ORB}:
        factory_kwargs["needs_hessian"] = needs_hessian
    if backend_lower == BACKEND_UMA:
        if task_name is not None:
            factory_kwargs["task_name"] = task_name
        if dftd3_functional is not None:
            factory_kwargs["dftd3_functional"] = dftd3_functional
    elif task_name is not None or dftd3_functional is not None:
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
    cache_kwargs = dict(factory_kwargs)
    if backend_lower == BACKEND_PYSCF:
        cache_kwargs["verbose"] = verbose

    if use_cache and backend_lower != BACKEND_SO3LR:
        cached_calc = cache.get_cached_calculator(
            backend=backend_lower,
            model_name=model_name,
            model_path=effective_model_path,
            device=resolved_device,
            **cache_kwargs,
        )
        if cached_calc is not None:
            return cached_calc

    calculator = calculator_registry.create_calculator(
        backend=backend_lower,
        model_name=model_name,
        model_path=effective_model_path,
        device=resolved_device,
        verbose=verbose,
        **factory_kwargs,
    )

    if use_cache and backend_lower != BACKEND_SO3LR:
        cache.cache_calculator(
            calculator=calculator,
            backend=backend_lower,
            model_name=model_name,
            model_path=effective_model_path,
            device=resolved_device,
            **cache_kwargs,
        )

    return calculator

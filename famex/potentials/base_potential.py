"""Base potential calculator class for FAMEX ML and QM backends."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
    compare_atoms,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from contextlib import AbstractContextManager

    from ase import Atoms

    from famex.analysis.utils import CalculatorProtocol

from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.backends.constants import BACKEND_GENERIC
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    resolve_charge_and_spin,
    resolve_spin_alias_kwargs,
    sync_atoms_charge_spin,
)
from famex.core.exceptions import CALCULATION_ERRORS, FAMEXError
from famex.optimizers.constants import STATE_CHANGE_TOL
from famex.potentials._load_utils import load_backend_calculator
from famex.utils.device import release_cuda_cache, resolve_backend_device
from famex.utils.hessian_ops import coerce_square_hessian_shape, symmetrize_hessian
from famex.utils.logging import get_famex_logger
from famex.utils.validation import clean_optional_str, optional_int, require_non_periodic

logger = get_famex_logger(__name__)

_OPTIONAL_PROPERTY_GETTERS: dict[str, str] = {
    "hessian": "get_hessian",
    "charges": "get_charges",
    "dipole": "get_dipole_moment",
}


class BasePotential(Calculator):
    """Abstract base class for ML and QM potential calculators."""

    implemented_properties: list[str] = []
    _default_backend: str = BACKEND_GENERIC
    _default_model_name: str | None = None
    _use_delegated_calculate: bool = False
    _calculate_hessian_first: bool = False
    _extra_calc_attrs: tuple[str, ...] = ()

    _calc: Any | None
    atoms: Atoms | None
    _results_atoms_copy: Atoms | None
    _results_charge_mult: tuple[int, int] | None
    _backend_charge_mult: tuple[int, int] | None

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        charge: int | None = None,
        mult: int | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        **kwargs: Any,
    ) -> None:
        Calculator.__init__(self)

        self._calc = None
        self.backend: str = kwargs.get("backend", self._default_backend)
        cleaned_model = clean_optional_str(model_name)
        self.model_name: str | None = (
            cleaned_model if cleaned_model is not None else self._default_model_name
        )
        self.device: str = resolve_backend_device(self.backend, device)
        if charge is not None:
            parsed_charge = optional_int(charge)
            if parsed_charge is None:
                raise ValueError(f"Invalid charge value: {charge!r}")
            self.charge: int | None = parsed_charge
        else:
            self.charge = None
        self.mult: int | None = resolve_spin_alias_kwargs(kwargs, existing_mult=mult)
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)

        self.atoms = None
        self.results: dict[str, Any] = {}
        self._results_atoms_copy = None
        self._results_charge_mult = None
        self._backend_charge_mult = None
        self._warned_keys: set[str] = set()

        if "implemented_properties" in kwargs:
            self.implemented_properties = list(kwargs["implemented_properties"])

        self._supports_batch_evaluation = False

    def _subclass_logger(self) -> Any:
        return getattr(sys.modules.get(type(self).__module__), "logger", logger)

    def _warn_once(self, key: str, msg: str, *args: Any) -> None:
        if key in self._warned_keys:
            return
        self._warned_keys.add(key)
        self._subclass_logger().warning(msg, *args)

    def _reset_backend_calculators(self) -> None:
        self._backend_charge_mult = None
        seen: set[int] = set()
        for backend in (
            self._calc,
            *(getattr(self, attr, None) for attr in self._extra_calc_attrs),
        ):
            if backend is None or id(backend) in seen:
                continue
            seen.add(id(backend))
            reset_fn = getattr(backend, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def _load_context(
        self,
        *,
        label: str | None = None,
        quiet: bool = True,
    ) -> AbstractContextManager[None]:
        return load_backend_calculator(
            self.backend,
            label if label is not None else self.model_name,
            quiet=quiet,
        )

    def _release_for_reload(self) -> None:
        """Evict from calculator cache, clear loaded handles, and release CUDA memory."""
        from famex.backends.cache import evict_cached_calculator

        evict_cached_calculator(self, release_cuda=False)
        self._calc = None
        for attr in self._extra_calc_attrs:
            setattr(self, attr, None)
        self._supports_batch_evaluation = False
        release_cuda_cache(run_gc=True)

    def _prepare_hessian_request(
        self,
        atoms: Atoms | None = None,
        *,
        prepare_fn: Callable[[Atoms], Any] | None = None,
    ) -> tuple[Atoms, np.ndarray | None, Any]:
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        require_non_periodic(target, self.__class__.__name__)
        prepared = (
            prepare_fn(target)
            if prepare_fn is not None
            else self._prepare_atoms_charge_spin(target)
        )
        return target, self._get_cached_hessian(target), prepared

    def _clear_results_cache(self) -> None:
        self.results = {}
        self._results_atoms_copy = None
        self._results_charge_mult = None

    def reset(self) -> None:
        self.atoms = None
        self._clear_results_cache()
        self._reset_backend_calculators()

    def _should_compute_hessian_first(self) -> bool:
        return self._calculate_hessian_first

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        if self._use_delegated_calculate:
            self._calculate_delegated(
                atoms,
                properties,
                system_changes,
                hessian_first=self._should_compute_hessian_first(),
            )
            return
        self._begin_calculate(atoms, clear_only=False)

    def _begin_calculate(
        self,
        atoms: Atoms | None = None,
        *,
        clear_only: bool = True,
    ) -> None:
        if atoms is not None:
            self.atoms = atoms
        if self.atoms is not None:
            require_non_periodic(self.atoms, self.__class__.__name__)
            new_cm = self._resolve_charge_mult(self.atoms)
            self._reset_backend_if_electronic_state_changed(new_cm)
            self._backend_charge_mult = new_cm
            if self._results_are_stale(self.atoms):
                self._clear_results_cache()
                if not clear_only:
                    self._results_atoms_copy = self.atoms.copy()
                    self._results_charge_mult = new_cm
        else:
            self._clear_results_cache()

    def _record_results(self, atoms: Atoms, **values: Any) -> None:
        new_cm = self._resolve_charge_mult(atoms)
        if self._results_are_stale(atoms):
            self.results = {}
            self._results_atoms_copy = atoms.copy()
        self.results.update(values)
        self._results_charge_mult = new_cm

    def _record_optional_energy_forces(
        self,
        target: Atoms,
        raw_energy: Any = None,
        raw_forces: Any = None,
    ) -> None:
        """Record co-computed scalar energy and ``(N, 3)`` forces from a Hessian call."""
        from famex.utils.device import tensor_to_numpy

        extra: dict[str, Any] = {}
        if raw_energy is not None:
            e_arr = tensor_to_numpy(raw_energy).reshape(-1)
            if e_arr.size == 1:
                extra["energy"] = float(e_arr[0])
        if raw_forces is not None:
            f_arr = tensor_to_numpy(raw_forces)
            if f_arr.ndim == 3 and f_arr.shape[0] == 1:
                f_arr = f_arr[0]
            if f_arr.shape == (len(target), 3):
                extra["forces"] = f_arr.copy()
        if extra:
            self._record_results(target, **extra)

    def _reset_backend_if_electronic_state_changed(
        self,
        charge_mult: tuple[int, int],
    ) -> None:
        prev_cm = (
            self._results_charge_mult
            if self._results_charge_mult is not None
            else self._backend_charge_mult
        )
        if prev_cm is not None and prev_cm != charge_mult:
            self._reset_backend_calculators()
            self._clear_results_cache()

    def _effective_default_spin(self) -> int:
        return int(self.default_spin)

    def _allow_zero_spin(self) -> bool:
        return False

    def _charge_spin_task_label(self) -> str | None:
        return None

    def _resolve_charge_mult_with_presence(
        self, atoms: Atoms | None = None
    ) -> tuple[int, int, bool, bool]:
        return resolve_charge_and_spin(
            atoms,
            explicit_charge=self.charge,
            explicit_spin=self.mult,
            default_charge=int(self.default_charge),
            default_spin=self._effective_default_spin(),
            allow_zero_spin=self._allow_zero_spin(),
            task_label=self._charge_spin_task_label(),
            return_presence=True,
        )

    def _sync_prepared_charge_spin(
        self,
        atoms: Atoms,
        charge: int,
        mult: int,
        *,
        charge_present: bool,
        spin_present: bool,
    ) -> tuple[int, int]:
        cm = (charge, mult)
        self._reset_backend_if_electronic_state_changed(cm)
        self._backend_charge_mult = cm
        sync_atoms_charge_spin(
            atoms,
            charge,
            mult,
            charge_present=charge_present,
            spin_present=spin_present,
            force_charge=self.charge is not None,
            force_spin=self.mult is not None,
        )
        return charge, mult

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> tuple[int, int]:
        charge, mult, c_pres, s_pres = self._resolve_charge_mult_with_presence(atoms)
        return self._sync_prepared_charge_spin(
            atoms, charge, mult, charge_present=c_pres, spin_present=s_pres
        )

    def ensure_loaded(self) -> Any | None:
        if self._calc is None:
            self._load_calculator()
        return self._calc

    def _load_calculator(self) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement _load_calculator()")

    def _require_calc(self) -> Any:
        calc = self.ensure_loaded()
        if calc is None:
            raise RuntimeError(
                f"Failed to load {self.backend or self.__class__.__name__} calculator"
            )
        return calc

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        self._prepare_atoms_charge_spin(target)
        return target

    def _backend_for_property(self, target: Atoms) -> Any | None:
        self.atoms = target
        return self.ensure_loaded()

    def _record_requested_results(
        self,
        target: Atoms,
        backend_results: Any,
        properties: Sequence[str],
    ) -> None:
        if not isinstance(backend_results, dict):
            return
        recorded = {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k in properties
            if (v := backend_results.get(k)) is not None
        }
        if recorded:
            self._record_results(target, **recorded)

    def _validate_requested_properties(self, properties: Sequence[str] | None) -> list[str]:
        props = list(properties) if properties is not None else ["energy", "forces"]
        unsupported = [p for p in props if p not in self.implemented_properties]
        if unsupported:
            raise PropertyNotImplementedError(
                f"Properties {unsupported} not supported by {self.__class__.__name__}"
            )
        return props

    def _calculate_delegated(
        self,
        atoms: Atoms | None,
        properties: Sequence[str] | None,
        system_changes: Any,
        *,
        hessian_first: bool = False,
    ) -> None:
        props = self._validate_requested_properties(properties)
        changes = all_changes if system_changes is None else system_changes
        self._begin_calculate(atoms)

        hessian_fn: Callable[[Atoms], Any] | None = None
        if "hessian" in props:
            raw_getter = getattr(self, "get_hessian", None)
            if not callable(raw_getter):
                raise PropertyNotImplementedError(
                    f"Property 'hessian' not supported by {self.__class__.__name__}"
                )
            hessian_fn = raw_getter

        target = self._require_atoms()
        eval_atoms = self._prepare_evaluation_atoms(target)
        ef_props = [p for p in props if p != "hessian"]

        if hessian_first and hessian_fn is not None:
            hessian_fn(target)
            ef_props = [p for p in ef_props if p not in self.results]

        if ef_props:
            calc = self._backend_for_property(target) or self._require_calc()
            self._invoke_backend_call(lambda: calc.calculate(eval_atoms, ef_props, changes))
            self._record_requested_results(target, getattr(calc, "results", None), ef_props)

        if not hessian_first and hessian_fn is not None:
            with self._preserve_non_hessian_results(target):
                hessian_fn(target)

    @contextlib.contextmanager
    def _preserve_non_hessian_results(self, target: Atoms) -> Iterator[None]:
        precomputed = (
            {
                k: (v.copy() if isinstance(v, np.ndarray) else v)
                for k, v in self.results.items()
                if k != "hessian"
            }
            if not self._results_are_stale(target)
            else {}
        )
        yield
        if not precomputed:
            return
        if self._results_are_stale(target):
            self._record_results(target, **precomputed)
        else:
            missing = {k: v for k, v in precomputed.items() if k not in self.results}
            if missing:
                self._record_results(target, **missing)

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        return fn()

    def _get_delegated_property(
        self,
        prop: str,
        backend_method: str,
        atoms: Atoms | None = None,
        *,
        allow_cache: bool = True,
        allow_calculate_fallback: bool = False,
        as_scalar: bool = False,
        extra_args: tuple[Any, ...] = (),
        not_supported_msg: str | None = None,
    ) -> Any:
        """Shared cache-check -> prepare -> backend-call -> record -> copy pipeline."""
        target = atoms if atoms is not None else self._require_atoms()
        if (
            allow_cache
            and not self._results_are_stale(target)
            and prop in self.results
            and self.results[prop] is not None
        ):
            self.atoms = target
            cached = self.results[prop]
            return float(cached) if as_scalar else np.asarray(cached, dtype=np.float64).copy()

        self._begin_calculate(target)
        eval_atoms = self._prepare_evaluation_atoms(target)
        backend = self._backend_for_property(target)

        getter = getattr(backend, backend_method, None) if backend is not None else None
        if callable(getter):
            raw = self._invoke_backend_call(lambda: getter(eval_atoms, *extra_args))
            if (
                allow_cache
                and backend is not None
                and isinstance(getattr(backend, "results", None), dict)
                and callable(getattr(backend, "calculation_required", None))
            ):
                co_computed = [
                    k
                    for k in ("energy", "forces")
                    if k != prop
                    and k in self.implemented_properties
                    and backend.results.get(k) is not None
                    and not backend.calculation_required(eval_atoms, [k])
                ]
                if co_computed:
                    self._record_requested_results(target, backend.results, co_computed)
        elif allow_calculate_fallback:
            self.calculate(target, properties=[prop], system_changes=all_changes)
            raw = self.results.get(prop)
        else:
            msg = not_supported_msg or (
                f"{prop.capitalize()} calculation not supported by "
                f"{self.backend or self.__class__.__name__}"
            )
            raise PropertyNotImplementedError(msg)

        if raw is None:
            raise RuntimeError(
                f"{self.backend or self.__class__.__name__} calculator did not return {prop}"
            )
        if as_scalar:
            scalar = float(raw)
            if allow_cache:
                self._record_results(target, **{prop: scalar})
            return scalar
        arr = np.asarray(raw, dtype=np.float64)
        if allow_cache:
            self._record_results(target, **{prop: arr.copy()})
        return arr.copy()

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        return cast(
            float,
            self._get_delegated_property(
                "energy",
                "get_potential_energy",
                atoms,
                allow_cache=not force_consistent,
                allow_calculate_fallback=True,
                as_scalar=True,
                extra_args=(force_consistent,),
            ),
        )

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        return cast(
            np.ndarray,
            self._get_delegated_property(
                "forces",
                "get_forces",
                atoms,
                allow_calculate_fallback=True,
            ),
        )

    def _resolve_charge_mult(self, atoms: Atoms | None = None) -> tuple[int, int]:
        charge, mult, _, _ = self._resolve_charge_mult_with_presence(atoms)
        return charge, mult

    def _results_are_stale(self, atoms: Atoms | None = None) -> bool:
        target = atoms if atoms is not None else self.atoms
        return target is None or bool(self.check_state(target, tol=STATE_CHANGE_TOL))

    def check_state(self, atoms: Atoms, tol: float = STATE_CHANGE_TOL) -> list[str]:
        if self._results_atoms_copy is None:
            return list(all_changes)
        changes = list(compare_atoms(self._results_atoms_copy, atoms, tol=tol))
        if self._results_charge_mult is not None:
            try:
                if (
                    self._results_charge_mult != self._resolve_charge_mult(atoms)
                    and "info" not in changes
                ):
                    changes.append("info")
            except ValueError:
                if "info" not in changes:
                    changes.append("info")
        return changes

    def calculation_required(self, atoms: Atoms | None, quantities: Sequence[str]) -> bool:
        target = atoms if atoms is not None else self.atoms
        if target is None or self._results_are_stale(target):
            return True
        return any(self.results.get(prop) is None for prop in quantities)

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        supported = name in self.implemented_properties or (
            name == "free_energy" and "energy" in self.implemented_properties
        )
        if not supported:
            raise PropertyNotImplementedError(
                f"Property '{name}' not supported by {self.__class__.__name__}"
            )
        if not allow_calculation:
            if self._results_are_stale(atoms):
                return None
            cached_val = self.results.get(name)
            return cached_val.copy() if isinstance(cached_val, np.ndarray) else cached_val

        getter_name = _OPTIONAL_PROPERTY_GETTERS.get(name)
        getter = getattr(self, getter_name, None) if getter_name is not None else None
        if name not in {"energy", "free_energy", "forces"} and not callable(getter):
            raise PropertyNotImplementedError(
                f"Property '{name}' not supported by {self.__class__.__name__}"
            )
        if atoms is not None:
            self.atoms = atoms
        if name == "energy":
            return self.get_potential_energy(atoms)
        if name == "free_energy":
            return self.get_potential_energy(atoms, force_consistent=True)
        if name == "forces":
            return self.get_forces(atoms)
        if callable(getter):
            return getter(atoms)
        raise PropertyNotImplementedError(
            f"Property '{name}' not supported by {self.__class__.__name__}"
        )

    @property
    def supports_batch_evaluation(self) -> bool:
        return self._supports_batch_evaluation

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        _ = (atoms_list, properties)
        raise NotImplementedError(
            f"Batch evaluation not supported by {self.__class__.__name__}. "
            "Use individual calculations instead."
        )

    def _require_atoms(self) -> Atoms:
        if self.atoms is None:
            raise ValueError("No atoms provided for calculation")
        return self.atoms

    def _get_cached_hessian(self, target: Atoms) -> np.ndarray | None:
        if (
            not self._results_are_stale(target)
            and (cached := self.results.get("hessian")) is not None
        ):
            return np.asarray(cached, dtype=np.float64).copy()
        return None

    def _finalize_hessian(
        self,
        hessian_np: np.ndarray,
        *,
        symmetrize: bool = True,
    ) -> np.ndarray:
        target = self._require_atoms()
        hessian_np = coerce_square_hessian_shape(
            np.asarray(hessian_np, dtype=np.float64),
            len(target),
        )
        if symmetrize:
            hessian_np = symmetrize_hessian(hessian_np)
        else:
            hessian_np = hessian_np.copy()
        self._record_results(target, hessian=hessian_np)
        return hessian_np.copy()

    def _hessian_via_finite_differences(
        self,
        *,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        verbose: int = 0,
    ) -> np.ndarray:
        from famex.analysis.hessian import HessianCalculator

        target = self._require_atoms()
        hc = HessianCalculator(
            target,
            cast("CalculatorProtocol", self),
            delta=delta,
            verbose=verbose,
        )
        with self._preserve_non_hessian_results(target):
            try:
                if self.supports_batch_evaluation:
                    batch_oom = False
                    try:
                        return np.asarray(hc.calculate_batch_hessian(), dtype=np.float64)
                    except FAMEXError:
                        raise
                    except CALCULATION_ERRORS as exc:
                        from famex.utils.device import is_cuda_oom

                        batch_oom = is_cuda_oom(exc)
                        logger.debug("Batch FD Hessian fallback failed (%s); using serial FD.", exc)
                    if batch_oom:
                        release_cuda_cache(run_gc=True)
                return np.asarray(
                    hc.calculate_numerical_hessian(allow_batch=False), dtype=np.float64
                )
            finally:
                self.atoms = target

    def _compute_hessian_with_fd_fallback(
        self,
        target: Atoms,
        compute_fn: Callable[[], np.ndarray],
        *,
        backend_label: str,
        extra_exceptions: tuple[type[BaseException], ...] = (),
        finalize: bool = True,
    ) -> np.ndarray:
        caught_errors: tuple[type[BaseException], ...] = (
            *extra_exceptions,
            AttributeError,
            KeyError,
            TypeError,
            *CALCULATION_ERRORS,
        )
        fallback_err: str | None = None
        was_oom = False
        try:
            hessian = compute_fn()
        except FAMEXError:
            raise
        except caught_errors as exc:
            from famex.utils.device import is_cuda_oom

            fallback_err = str(exc)
            was_oom = is_cuda_oom(exc)
        if fallback_err is not None:
            if was_oom:
                release_cuda_cache(run_gc=True)
            self._subclass_logger().warning(
                "%s analytical Hessian failed (%s); falling back to finite differences.",
                backend_label,
                fallback_err,
            )
            self.atoms = target
            hessian = self._hessian_via_finite_differences()
        return self._finalize_hessian(hessian) if finalize else hessian

    def _get_hessian_with_fallback(
        self,
        atoms: Atoms | None,
        compute_fn: Callable[[Atoms], np.ndarray],
        *,
        backend_label: str,
        prepare_fn: Callable[[Atoms], Any] | None = None,
        extra_exceptions: tuple[type[BaseException], ...] = (),
        require_calc: bool = False,
    ) -> np.ndarray:
        target, cached, _ = self._prepare_hessian_request(atoms, prepare_fn=prepare_fn)
        if cached is not None:
            return cached
        if require_calc:
            self._require_calc()
        return self._compute_hessian_with_fd_fallback(
            target,
            lambda: compute_fn(target),
            backend_label=backend_label,
            extra_exceptions=extra_exceptions,
        )


__all__ = ["BasePotential"]

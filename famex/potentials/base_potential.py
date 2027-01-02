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

from famex.analysis.physics_constants import (
    DEFAULT_FD_HESSIAN_DELTA,
    HESSIAN_ASYMMETRY_WARN_THRESHOLD,
)
from famex.backends.constants import BACKEND_GENERIC
from famex.backends.model_names import (
    backend_model_supports_charge_spin,
    format_unsupported_charge_spin_warning,
)
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    resolve_charge_and_spin,
    resolve_spin_alias_kwargs,
    sync_atoms_charge_spin,
)
from famex.core.exceptions import CALCULATION_ERRORS
from famex.optimizers.constants import STATE_CHANGE_TOL
from famex.potentials._load_utils import load_backend_calculator, run_with_oom_release
from famex.utils.device import release_cuda_cache, resolve_backend_device, tensor_to_numpy
from famex.utils.hessian_ops import (
    coerce_square_hessian_shape,
    max_hessian_asymmetry,
    symmetrize_hessian,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    clean_optional_str,
    optional_int,
    require_int,
    require_int_at_least,
    require_non_periodic,
)

logger = get_famex_logger(__name__)


def _as_scalar_float(value: Any) -> float:
    if hasattr(value, "detach") or hasattr(value, "__array__"):
        return float(tensor_to_numpy(value, dtype=np.float64).reshape(-1)[0])
    return float(value)


class BasePotential(Calculator):
    """Abstract base class for ML and QM potential calculators."""

    implemented_properties: list[str] = []
    _default_backend: str = BACKEND_GENERIC
    _default_model_name: str | None = None
    _calculate_hessian_first: bool = False
    _allow_zero_spin: bool = False
    _charge_spin_task_label: str | None = None
    _extra_calc_attrs: tuple[str, ...] = ()
    _reload_clear_attrs: tuple[str, ...] = ()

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
        cleaned = clean_optional_str(model_name)
        self.model_name: str | None = cleaned if cleaned is not None else self._default_model_name
        self.device: str = resolve_backend_device(self.backend, device)
        self.charge: int | None = None
        if charge is not None:
            if (parsed_charge := optional_int(charge)) is None:
                raise ValueError(f"Invalid charge: charge must be an integer, got {charge!r}")
            self.charge = parsed_charge
        self.mult: int | None = resolve_spin_alias_kwargs(kwargs, existing_mult=mult)
        self.default_charge = require_int("default_charge", default_charge)
        self.default_spin = require_int_at_least("default_spin", default_spin, 0)

        self.atoms = None
        self.results: dict[str, Any] = {}
        self._results_atoms_copy = None
        self._results_charge_mult = None
        self._backend_charge_mult = None
        self._warned_keys: set[str] = set()

        if "implemented_properties" in kwargs:
            self.implemented_properties = list(kwargs["implemented_properties"])
        if unknown := sorted(
            set(kwargs) - {"backend", "spin", "multiplicity", "implemented_properties"}
        ):
            self._subclass_logger().warning(
                "Ignoring unknown %s kwargs: %s", type(self).__name__, ", ".join(unknown)
            )

    def _subclass_logger(self) -> Any:
        return getattr(sys.modules.get(type(self).__module__), "logger", logger)

    def _warn_once(self, key: str, msg: str, *args: Any) -> None:
        if key not in self._warned_keys:
            self._warned_keys.add(key)
            self._subclass_logger().warning(msg, *args)

    @property
    def supports_charge_spin(self) -> bool:
        """Return True when the active backend/model consumes charge and spin metadata."""
        return backend_model_supports_charge_spin(
            self.backend, model_name=self.model_name, model_path=getattr(self, "model_path", None)
        )

    def _warn_if_charge_spin_unsupported(self, charge: int, mult: int) -> None:
        if not self.supports_charge_spin and (
            charge != DEFAULT_CHARGE or mult != DEFAULT_MULTIPLICITY
        ):
            _, msg = format_unsupported_charge_spin_warning(
                self.backend or type(self).__name__,
                model_name=self.model_name,
                model_path=getattr(self, "model_path", None),
                charge=charge,
                mult=mult,
            )
            self._warn_once("unsupported_charge_spin", "%s", msg)

    def _reset_backend_calculators(self) -> None:
        self._backend_charge_mult = None
        seen: set[int] = set()
        for backend in (self._calc, *(getattr(self, a, None) for a in self._extra_calc_attrs)):
            if backend is not None and id(backend) not in seen:
                seen.add(id(backend))
                if callable(reset_fn := getattr(backend, "reset", None)):
                    reset_fn()

    def _load_context(
        self, *, label: str | None = None, quiet: bool = True
    ) -> AbstractContextManager[None]:
        import logging

        from famex.utils.logging import get_famex_logger

        famex_debug = get_famex_logger("famex").getEffectiveLevel() <= logging.DEBUG
        return load_backend_calculator(
            self.backend,
            self.model_name if label is None else label,
            quiet=quiet and not famex_debug,
        )

    def _release_for_reload(self) -> None:
        """Evict from calculator cache, clear loaded handles, and release CUDA memory."""
        from famex.backends.cache import evict_cached_calculator
        from famex.utils.device import is_cuda_device

        evict_cached_calculator(self)
        self._calc = None
        self._backend_charge_mult = None
        for attr in (*self._extra_calc_attrs, *self._reload_clear_attrs):
            setattr(self, attr, None)
        if is_cuda_device(self.device):
            release_cuda_cache(run_gc=True)

    def _upgrade_for_hessian(self, *, attr_updates: dict[str, Any], needs_reload: bool) -> Any:
        """Update attributes and load/reload the backend calculator for Hessian evaluation."""
        from famex.backends.cache import evict_cached_calculator

        prev_attrs = {k: getattr(self, k) for k in attr_updates}
        changed = any(prev_attrs[k] != v for k, v in attr_updates.items())
        for k, v in attr_updates.items():
            setattr(self, k, v)
        try:
            if needs_reload:
                self._release_for_reload()
            calc = self._require_calc()
            if not needs_reload and changed:
                evict_cached_calculator(self)
            return calc
        except BaseException:
            if self._calc is None:
                for k, v in prev_attrs.items():
                    setattr(self, k, v)
            raise

    def reset(self) -> None:
        self.atoms = None
        self.results, self._results_atoms_copy, self._results_charge_mult = {}, None, None
        self._reset_backend_calculators()

    def _begin_calculate(
        self, atoms: Atoms | None = None, *, charge_mult: tuple[int, int] | None = None
    ) -> tuple[int, int] | None:
        target = atoms if atoms is not None else self.atoms
        if target is None:
            self.results, self._results_atoms_copy, self._results_charge_mult = {}, None, None
            return None
        require_non_periodic(target, self.__class__.__name__)
        self.atoms = target
        if charge_mult is None:
            new_cm = self._prepare_atoms_charge_spin(target)
        else:
            new_cm = charge_mult
            self._reset_backend_if_electronic_state_changed(new_cm)
            self._backend_charge_mult = new_cm
        if self._results_are_stale(target, charge_mult=new_cm):
            self.results, self._results_atoms_copy, self._results_charge_mult = {}, None, None
        return new_cm

    def _record_results(
        self, atoms: Atoms, *, charge_mult: tuple[int, int] | None = None, **values: Any
    ) -> None:
        new_cm = charge_mult if charge_mult is not None else self._resolve_charge_mult(atoms)
        if self._results_are_stale(atoms, charge_mult=new_cm):
            self.results = {}
            self._results_atoms_copy = atoms.copy()
        self.results.update(values)
        self._results_charge_mult = new_cm

    def _reset_backend_if_electronic_state_changed(self, charge_mult: tuple[int, int]) -> None:
        prev_cm = (
            self._results_charge_mult
            if self._results_charge_mult is not None
            else self._backend_charge_mult
        )
        if prev_cm is not None and prev_cm != charge_mult:
            self._reset_backend_calculators()
            self.results, self._results_atoms_copy, self._results_charge_mult = {}, None, None

    def _resolve_charge_mult_with_presence(
        self, atoms: Atoms | None = None
    ) -> tuple[int, int, bool, bool]:
        eff_spin = getattr(self, "_effective_default_spin", None)
        return resolve_charge_and_spin(
            atoms,
            explicit_charge=self.charge,
            explicit_spin=self.mult,
            default_charge=int(self.default_charge),
            default_spin=int(eff_spin()) if callable(eff_spin) else int(self.default_spin),
            allow_zero_spin=self._allow_zero_spin,
            task_label=self._charge_spin_task_label,
            return_presence=True,
        )

    def _resolve_charge_mult(self, atoms: Atoms | None = None) -> tuple[int, int]:
        charge, mult, _, _ = self._resolve_charge_mult_with_presence(atoms)
        return charge, mult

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
        return cm

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> tuple[int, int]:
        charge, mult, c_pres, s_pres = self._resolve_charge_mult_with_presence(atoms)
        self._warn_if_charge_spin_unsupported(charge, mult)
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
        if (calc := self.ensure_loaded()) is None:
            raise RuntimeError(
                f"Failed to load {self.backend or self.__class__.__name__} calculator"
            )
        return calc

    def _prepare_evaluation_atoms(
        self, target: Atoms, *, charge_mult: tuple[int, int] | None = None
    ) -> Atoms:
        if charge_mult is None:
            self._prepare_atoms_charge_spin(target)
        return target

    def _backend_for_property(self, target: Atoms) -> Any | None:
        self.atoms = target
        return self.ensure_loaded()

    @staticmethod
    def _coerce_forces(raw: Any, n_atoms: int) -> np.ndarray:
        arr = tensor_to_numpy(raw, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.shape != (n_atoms, 3):
            raise ValueError(f"Expected forces with shape ({n_atoms}, 3), got {arr.shape}")
        return arr.copy()

    def _record_requested_results(
        self,
        target: Atoms,
        backend_results: Any,
        properties: Sequence[str],
        *,
        charge_mult: tuple[int, int] | None = None,
    ) -> None:
        if not isinstance(backend_results, dict):
            return
        recorded: dict[str, Any] = {}
        for k in properties:
            if (v := backend_results.get(k)) is None:
                continue
            if k in {"energy", "free_energy"}:
                recorded[k] = _as_scalar_float(v)
            elif hasattr(v, "detach") or hasattr(v, "__array__"):
                recorded[k] = (
                    self._coerce_forces(v, len(target))
                    if k == "forces"
                    else tensor_to_numpy(v, dtype=np.float64).copy()
                )
            else:
                recorded[k] = v
        if recorded:
            self._record_results(target, charge_mult=charge_mult, **recorded)

    def _validate_requested_properties(self, properties: Sequence[str] | None) -> list[str]:
        props = list(properties) if properties is not None else ["energy", "forces"]
        allow_fe = "energy" in self.implemented_properties
        if unsupported := [
            p
            for p in props
            if p not in self.implemented_properties and not (p == "free_energy" and allow_fe)
        ]:
            raise PropertyNotImplementedError(
                f"Properties {unsupported} not supported by {self.__class__.__name__}"
            )
        return props

    def _aliases_free_energy_to_energy(self, backend: Any = None) -> bool:
        """Return True when ``free_energy`` is aliased to ``energy`` for this potential/backend."""
        if backend is not None:
            backend_impl = getattr(backend, "implemented_properties", None)
            if isinstance(backend_impl, (list, tuple, set, frozenset)):
                return "free_energy" not in backend_impl
        return "free_energy" not in self.implemented_properties

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        props = self._validate_requested_properties(properties)
        changes = all_changes if system_changes is None else system_changes
        cm = self._begin_calculate(atoms)

        hessian_fn: Callable[[Atoms], Any] | None = (
            getattr(self, "get_hessian", None) if "hessian" in props else None
        )

        target = self._require_atoms()
        ef_props = [p for p in props if p != "hessian"]
        want_fe_alias = "free_energy" in ef_props and self._aliases_free_energy_to_energy()

        if self._calculate_hessian_first and hessian_fn is not None:
            hessian_fn(target)
            ef_props = [
                p
                for p in ef_props
                if p not in self.results
                and not (p == "free_energy" and want_fe_alias and "energy" in self.results)
            ]

        if ef_props:
            eval_atoms = self._prepare_evaluation_atoms(target, charge_mult=cm)
            calc = self._backend_for_property(target) or self._require_calc()
            want_fe_alias = "free_energy" in ef_props and self._aliases_free_energy_to_energy(calc)
            backend_props = list(
                dict.fromkeys(
                    "energy" if (p == "free_energy" and want_fe_alias) else p for p in ef_props
                )
            )
            self._invoke_backend_call(lambda: calc.calculate(eval_atoms, backend_props, changes))
            self._record_requested_results(
                target, getattr(calc, "results", None), backend_props, charge_mult=cm
            )

        if want_fe_alias and "free_energy" not in self.results and "energy" in self.results:
            self._record_results(target, charge_mult=cm, free_energy=float(self.results["energy"]))

        if not self._calculate_hessian_first and hessian_fn is not None:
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
            self._record_results(target, charge_mult=None, **precomputed)
        elif missing := {k: v for k, v in precomputed.items() if k not in self.results}:
            self._record_results(target, charge_mult=None, **missing)

    def _invoke_backend_call(self, fn: Callable[[], Any]) -> Any:
        return fn()

    def _get_delegated_property(
        self,
        prop: str,
        backend_method: str,
        atoms: Atoms | None = None,
        *,
        as_scalar: bool = False,
        extra_args: tuple[Any, ...] = (),
    ) -> Any:
        """Shared cache-check -> prepare -> backend-call -> record -> copy pipeline."""
        target = atoms if atoms is not None else self._require_atoms()
        if not self._results_are_stale(target):
            cached = self.results.get(prop)
            if cached is None and prop == "free_energy" and self._aliases_free_energy_to_energy():
                cached = self.results.get("energy")
            if cached is not None:
                self.atoms = target
                return float(cached) if as_scalar else np.asarray(cached, dtype=np.float64).copy()

        cm = self._begin_calculate(target)
        backend = self._backend_for_property(target)
        used_fallback = False
        alias_fe_to_energy = False

        if backend is not None and callable(getter := getattr(backend, backend_method, None)):
            eval_atoms = self._prepare_evaluation_atoms(target, charge_mult=cm)
            call_args = extra_args
            if prop == "free_energy" and self._aliases_free_energy_to_energy(backend):
                alias_fe_to_energy = True
                call_args = ()
            raw = self._invoke_backend_call(lambda: getter(eval_atoms, *call_args))
            if (
                prop in {"energy", "free_energy", "forces"}
                and isinstance(getattr(backend, "results", None), dict)
                and callable(getattr(backend, "calculation_required", None))
                and (
                    co_computed := [
                        k
                        for k in ("energy", "free_energy", "forces")
                        if k != prop
                        and (k in self.implemented_properties or k == "free_energy")
                        and backend.results.get(k) is not None
                        and not backend.calculation_required(eval_atoms, [k])
                    ]
                )
            ):
                self._record_requested_results(target, backend.results, co_computed, charge_mult=cm)
        else:
            used_fallback = True
            self.calculate(target, properties=[prop], system_changes=all_changes)
            raw = self.results.get(prop)
            if raw is None and prop == "free_energy":
                raw = self.results.get("energy")

        if raw is None:
            raise RuntimeError(
                f"{self.backend or self.__class__.__name__} calculator did not return {prop}"
            )
        if as_scalar:
            value: Any = _as_scalar_float(raw)
        elif prop == "forces":
            value = self._coerce_forces(raw, len(target))
        else:
            value = tensor_to_numpy(raw, dtype=np.float64).copy()
        if not used_fallback or self._results_atoms_copy is None or prop not in self.results:
            to_store: dict[str, Any] = {
                prop: value.copy() if isinstance(value, np.ndarray) else value
            }
            if alias_fe_to_energy and "energy" not in self.results:
                to_store["energy"] = value
            self._record_results(target, charge_mult=cm, **to_store)
        return value

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> float:
        return cast(
            float,
            self._get_delegated_property(
                "free_energy" if force_consistent else "energy",
                "get_potential_energy",
                atoms,
                as_scalar=True,
                extra_args=(force_consistent,),
            ),
        )

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        return cast(np.ndarray, self._get_delegated_property("forces", "get_forces", atoms))

    def _results_are_stale(
        self, atoms: Atoms | None = None, *, charge_mult: tuple[int, int] | None = None
    ) -> bool:
        target = atoms if atoms is not None else self.atoms
        if (
            target is None
            or self._results_atoms_copy is None
            or compare_atoms(self._results_atoms_copy, target, tol=STATE_CHANGE_TOL)
        ):
            return True
        if self._results_charge_mult is not None:
            if charge_mult is not None:
                return self._results_charge_mult != charge_mult
            try:
                return self._results_charge_mult != self._resolve_charge_mult(target)
            except ValueError:
                return True
        return False

    def check_state(self, atoms: Atoms, tol: float = STATE_CHANGE_TOL) -> list[str]:
        if self._results_atoms_copy is None:
            return list(all_changes)
        changes = list(compare_atoms(self._results_atoms_copy, atoms, tol=tol))
        if self._results_charge_mult is not None and "info" not in changes:
            try:
                if self._results_charge_mult != self._resolve_charge_mult(atoms):
                    changes.append("info")
            except ValueError:
                changes.append("info")
        return changes

    def calculation_required(self, atoms: Atoms | None, quantities: Sequence[str]) -> bool:
        target = atoms if atoms is not None else self.atoms
        if target is None or self._results_are_stale(target):
            return True
        alias_fe = self._aliases_free_energy_to_energy()
        return any(
            self.results.get(prop) is None
            and not (prop == "free_energy" and alias_fe and self.results.get("energy") is not None)
            for prop in quantities
        )

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        self._validate_requested_properties([name])
        if not allow_calculation:
            if self._results_are_stale(atoms):
                return None
            val = self.results.get(name)
            if val is None and name == "free_energy":
                val = self.results.get("energy")
            return val.copy() if isinstance(val, np.ndarray) else val

        delegated = {"charges": "get_charges", "dipole": "get_dipole_moment"}.get(name)
        hessian_getter = getattr(self, "get_hessian", None) if name == "hessian" else None
        if (
            name not in {"energy", "free_energy", "forces"}
            and delegated is None
            and not callable(hessian_getter)
        ):
            raise PropertyNotImplementedError(
                f"Property '{name}' not supported by {self.__class__.__name__}"
            )
        if atoms is not None:
            require_non_periodic(atoms, self.__class__.__name__)
            self.atoms = atoms
        if name in {"energy", "free_energy"}:
            return self.get_potential_energy(atoms, force_consistent=(name == "free_energy"))
        if name == "forces":
            return self.get_forces(atoms)
        if delegated is not None:
            return self._get_delegated_property(name, delegated, atoms)
        return cast("Callable[[Atoms | None], Any]", hessian_getter)(atoms)

    @property
    def supports_batch_evaluation(self) -> bool:
        return False

    def calculate_batch(
        self, atoms_list: Sequence[Atoms], properties: Sequence[str] | None = None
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

    def _finalize_hessian(self, hessian_np: np.ndarray) -> np.ndarray:
        target = self._require_atoms()
        hessian_np = coerce_square_hessian_shape(
            np.asarray(hessian_np, dtype=np.float64), len(target)
        )
        if (
            asym := max_hessian_asymmetry(hessian_np)
        ) is not None and asym > HESSIAN_ASYMMETRY_WARN_THRESHOLD:
            self._subclass_logger().warning(
                "Hessian asymmetry detected (max deviation: %.2e). Symmetrization will be applied.",
                asym,
            )
        hessian_np = symmetrize_hessian(hessian_np)
        self._record_results(target, hessian=hessian_np)
        return hessian_np.copy()

    def _hessian_via_finite_differences(
        self, *, delta: float = DEFAULT_FD_HESSIAN_DELTA, verbose: int = 0
    ) -> np.ndarray:
        from famex.analysis.hessian import HessianCalculator

        target = self._require_atoms()
        hc = HessianCalculator(
            target, cast("CalculatorProtocol", self), delta=delta, verbose=verbose
        )
        with self._preserve_non_hessian_results(target):
            try:
                if self.supports_batch_evaluation:
                    res, _, exc = run_with_oom_release(
                        lambda: np.asarray(hc.calculate_batch_hessian(), dtype=np.float64),
                        caught=CALCULATION_ERRORS,
                    )
                    if res is not None:
                        return res
                    logger.debug("Batch FD Hessian fallback failed (%s); using serial FD.", exc)
                return np.asarray(
                    hc.calculate_numerical_hessian(allow_batch=False), dtype=np.float64
                )
            finally:
                self.atoms = target

    def _prepare_hessian_request(
        self, atoms: Atoms | None = None, *, prepare_fn: Callable[[Atoms], Any] | None = None
    ) -> tuple[Atoms, np.ndarray | None, Any]:
        target = atoms if atoms is not None else self._require_atoms()
        require_non_periodic(target, self.__class__.__name__)
        self.atoms = target
        prepared = (
            prepare_fn(target)
            if prepare_fn is not None
            else self._prepare_atoms_charge_spin(target)
        )
        if self._results_are_stale(target):
            self.results, self._results_atoms_copy, self._results_charge_mult = {}, None, None
            return target, None, prepared
        cached = self.results.get("hessian")
        return (
            target,
            np.asarray(cached, dtype=np.float64).copy() if cached is not None else None,
            prepared,
        )

    def _compute_hessian_with_fd_fallback(
        self,
        target: Atoms,
        compute_fn: Callable[[], np.ndarray],
        *,
        backend_label: str,
        extra_exceptions: tuple[type[BaseException], ...] = (),
        finalize: bool = True,
    ) -> np.ndarray:
        caught = (*extra_exceptions, *CALCULATION_ERRORS, AttributeError, KeyError, TypeError)
        hessian, _, exc = run_with_oom_release(compute_fn, caught=caught)
        if exc is not None or hessian is None:
            self._subclass_logger().warning(
                "%s analytical Hessian failed (%s); falling back to finite differences.",
                backend_label,
                exc,
            )
            self.atoms = target
            hessian = self._hessian_via_finite_differences()
        return self._finalize_hessian(hessian) if finalize else hessian


__all__ = ["BasePotential"]

"""ASE calculator and optimizer wrappers with profiling, symmetry, and verbosity control."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, TextIO, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize.optimize import Optimizer

from famex.constraints import SOFT_CONSTRAINT_TYPES
from famex.core.charge_spin import extract_charge_spin_from_atoms
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    STATE_CHANGE_TOL,
    canonicalize_optimizer_name,
    max_atomic_force,
    prepare_optimizer_io_args,
    validate_optimizer_path,
)
from famex.utils.hessian_ops import coerce_square_hessian_shape
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_non_periodic

logger = get_famex_logger(__name__)

_ASE_OPTIMIZER_SPECS: dict[str, tuple[str, str]] = {
    "lbfgs": ("ase.optimize.lbfgs", "LBFGS"),
    "bfgs": ("ase.optimize", "BFGS"),
    "fire": ("ase.optimize", "FIRE"),
    "sella": ("sella", "Sella"),
    "sella-analytical": ("sella", "Sella"),
}


def _copy_if_array(val: Any) -> Any:
    return val.copy() if isinstance(val, np.ndarray) else val


class LoggingFile:
    def __init__(self) -> None:
        self.buffer = ""

    @property
    def should_output(self) -> bool:
        return bool(logger.isEnabledFor(logging.INFO))

    def write(self, text: str) -> int:
        if not text:
            return 0
        if not self.should_output:
            return len(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                logger.info("%s", line.strip())
        return len(text)

    def flush(self) -> None:
        if self.should_output and self.buffer.strip():
            logger.info("%s", self.buffer.strip())
        self.buffer = ""

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> LoggingFile:
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()


class _CalculatorWrapperBase(Calculator):
    """Shared ASE Calculator delegation boilerplate for FAMEX wrappers."""

    def __init__(self, calculator: Any) -> None:
        super().__init__()
        self.calculator = calculator
        self._name = getattr(calculator, "name", "wrapped")
        self.implemented_properties = list(
            getattr(calculator, "implemented_properties", ["energy", "forces"])
        )

    def rewrap(self, calculator: Any) -> Any:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return str(self._name)

    def reset(self) -> None:
        super().reset()
        self.calculator.reset()

    def _sync_atoms_ref(self, atoms: Atoms | None = None) -> None:
        wrapped_atoms = getattr(self.calculator, "atoms", None)
        if wrapped_atoms is not None:
            self.atoms = wrapped_atoms
        elif atoms is not None:
            self.atoms = atoms.copy()

    def _sync_state(self, atoms: Atoms | None = None) -> None:
        wrapped_results = getattr(self.calculator, "results", None)
        if isinstance(wrapped_results, dict):
            self.results = dict(wrapped_results)
        self._sync_atoms_ref(atoms)

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> Any:
        energy = self.calculator.get_potential_energy(atoms, force_consistent)
        self._sync_state(atoms)
        return energy

    def check_state(self, atoms: Atoms, tol: float = STATE_CHANGE_TOL) -> list[str]:
        check_fn = getattr(self.calculator, "check_state", None)
        return list(check_fn(atoms, tol)) if callable(check_fn) else list(all_changes)

    def _wrapped_calculation_required(
        self,
        target: Atoms | None,
        quantities: Sequence[str],
        *,
        default: bool,
    ) -> bool:
        calc_req = getattr(self.calculator, "calculation_required", None)
        if callable(calc_req) and target is not None:
            try:
                return bool(calc_req(target, list(quantities)))
            except (TypeError, AttributeError, ValueError) as exc:
                logger.debug(
                    "Wrapped calculator calculation_required(%r) failed (%s); assuming True.",
                    list(quantities),
                    exc,
                )
                return True
        return default

    def calculation_required(self, atoms: Any, quantities: Any) -> bool:
        target = atoms if atoms is not None else self.atoms
        return self._wrapped_calculation_required(target, quantities, default=True)

    @property
    def supports_batch_evaluation(self) -> bool:
        return getattr(self.calculator, "supports_batch_evaluation", False) is True

    def _require_calculate_batch(self) -> Any:
        calculate_batch = getattr(self.calculator, "calculate_batch", None)
        if not callable(calculate_batch):
            raise NotImplementedError(
                f"Batch evaluation not supported by {type(self.calculator).__name__}"
            )
        return calculate_batch

    @staticmethod
    def _normalize_calculate_args(properties: Any, system_changes: Any) -> tuple[Any, Any]:
        return (
            ["energy"] if properties is None else properties,
            list(all_changes) if system_changes is None else system_changes,
        )

    @staticmethod
    def _normalize_batch_args(
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None,
    ) -> tuple[list[Atoms], list[str]]:
        return list(atoms_list), ["energy", "forces"] if properties is None else list(properties)

    def _require_wrapped_get_hessian(self) -> Callable[..., Any]:
        attr = self.calculator.get_hessian
        if not callable(attr):
            raise AttributeError(
                f"Calculator {type(self.calculator).__name__} does not support Hessian calculation"
            )
        return cast(Callable[..., Any], attr)


class ProfilerCalculatorWrapper(_CalculatorWrapperBase):
    def __init__(self, calculator: Any, profiler: Any) -> None:
        super().__init__(calculator)
        self.profiler = profiler
        self._sync_state()

    def rewrap(self, calculator: Any) -> ProfilerCalculatorWrapper:
        return ProfilerCalculatorWrapper(calculator, self.profiler)

    def _record_calls(self, properties: Sequence[str], count: int = 1) -> None:
        if count <= 0:
            return
        if "energy" in properties or "free_energy" in properties:
            self.profiler.increment_call("energy", count)
        for prop in ("forces", "hessian"):
            if prop in properties:
                self.profiler.increment_call(prop, count)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Any = None,
        system_changes: Any = all_changes,
    ) -> Any:
        props, changes = self._normalize_calculate_args(properties, system_changes)
        result = self.calculator.calculate(atoms, props, changes)
        self._record_calls(props)
        self._sync_state(atoms)
        return result

    def __getattr__(self, name: str) -> Any:
        if name in ("calculator", "profiler", "_name", "molecular_symmetry"):
            raise AttributeError(name)
        if name == "get_hessian":
            attr = self._require_wrapped_get_hessian()

            def get_hessian(atoms: Atoms | None = None) -> np.ndarray:
                needed = self.calculation_required(atoms, ["hessian"])
                result = attr(atoms)
                if needed:
                    self.profiler.increment_call("hessian")
                self._sync_state(atoms)
                return cast(np.ndarray, result)

            return get_hessian
        return getattr(self.calculator, name)

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        if not allow_calculation:
            return self.calculator.get_property(name, atoms, allow_calculation=False)
        tracked_prop = "energy" if name == "free_energy" else name
        needed = tracked_prop in ("energy", "forces", "hessian") and self.calculation_required(
            atoms, [name]
        )
        value = self.calculator.get_property(name, atoms, allow_calculation)
        if needed:
            self.profiler.increment_call(tracked_prop)
        self._sync_state(atoms)
        return value

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> Any:
        req_prop = "free_energy" if force_consistent else "energy"
        needed = self.calculation_required(atoms, [req_prop])
        energy = super().get_potential_energy(atoms, force_consistent)
        if needed:
            self.profiler.increment_call("energy")
        return energy

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        needed = self.calculation_required(atoms, ["forces"])
        forces = self.calculator.get_forces(atoms)
        if needed:
            self.profiler.increment_call("forces")
        self._sync_state(atoms)
        return cast(np.ndarray, forces)

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = ("energy", "forces"),
    ) -> list[dict[str, Any]]:
        """Delegate batched evaluation to wrapped calculator and record call counts."""
        calculate_batch = self._require_calculate_batch()
        atoms_batch, props = self._normalize_batch_args(atoms_list, properties)
        results = cast(list[dict[str, Any]], calculate_batch(atoms_batch, props))
        self._record_calls(props, len(atoms_batch))
        self._sync_state()
        return results


class SymmetryCalculatorWrapper(_CalculatorWrapperBase):
    """Project forces and Hessians onto a resolved molecular point group."""

    _PROJECTED_PROPS = ("forces", "hessian")

    def __init__(self, calculator: Any, molecular_symmetry: Any) -> None:
        super().__init__(calculator)
        self.molecular_symmetry = molecular_symmetry
        self._proj_sig: tuple[bytes, bytes, tuple[int, int]] | None = None
        self._proj_cache: dict[str, tuple[Any, np.ndarray]] = {}
        self._sync_state()

    def rewrap(self, calculator: Any) -> SymmetryCalculatorWrapper:
        return SymmetryCalculatorWrapper(calculator, self.molecular_symmetry)

    @staticmethod
    def _state_sig(atoms: Atoms) -> tuple[bytes, bytes, tuple[int, int]]:
        return (
            np.asarray(atoms.positions, dtype=np.float64).tobytes(),
            np.asarray(atoms.numbers, dtype=np.int64).tobytes(),
            extract_charge_spin_from_atoms(atoms, strict=False),
        )

    def _resolve_atoms(self, atoms: Atoms | None) -> Atoms | None:
        if atoms is not None:
            return atoms
        calc_atoms = getattr(self.calculator, "atoms", None)
        return cast(Atoms | None, calc_atoms if calc_atoms is not None else self.atoms)

    def _project_property(self, prop: str, target: Atoms, value: Any) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if prop == "hessian":
            arr = coerce_square_hessian_shape(arr, len(target))
            return np.asarray(
                self.molecular_symmetry.project_hessian(target, arr), dtype=np.float64
            )
        return np.asarray(self.molecular_symmetry.project_forces(target, arr), dtype=np.float64)

    def _get_or_project(
        self, prop: str, atoms: Atoms | None, fetch_fn: Callable[[], Any]
    ) -> np.ndarray | None:
        target = self._resolve_atoms(atoms)
        wrapped = getattr(self.calculator, "results", None)
        if (
            target is not None
            and prop in self._proj_cache
            and self._proj_sig == self._state_sig(target)
        ):
            cached_raw, cached_proj = self._proj_cache[prop]
            wrapped_matches = (
                (prop in wrapped and wrapped[prop] is cached_raw)
                if isinstance(wrapped, dict)
                else True
            )
            if wrapped_matches and not self._wrapped_calculation_required(
                target, [prop], default=False
            ):
                return cached_proj.copy()

        raw = fetch_fn()
        if raw is None:
            self._sync_state(atoms)
            return None
        if not self.molecular_symmetry.should_project:
            self._sync_state(atoms)
            return np.asarray(raw, dtype=np.float64).copy()

        target = self._resolve_atoms(atoms)
        if target is None:
            raise RuntimeError("No atoms available for point-group projection")
        projected = self._project_property(prop, target, raw)
        wrapped = getattr(self.calculator, "results", None)
        raw_source = wrapped.get(prop, raw) if isinstance(wrapped, dict) else raw
        self._sync_state(atoms)
        self._proj_sig = self._state_sig(target)
        self._proj_cache[prop] = (raw_source, projected.copy())
        self.results[prop] = projected.copy()
        return projected.copy()

    def _sync_state(
        self,
        atoms: Atoms | None = None,
        *,
        project_properties: Sequence[str] | None = None,
    ) -> None:
        self._sync_atoms_ref(atoms)
        wrapped = getattr(self.calculator, "results", None)
        if not isinstance(wrapped, dict):
            return
        if not self.molecular_symmetry.should_project:
            self.results = dict(wrapped)
            return

        target = self._resolve_atoms(atoms)
        sig = self._state_sig(target) if target is not None else None
        if sig != self._proj_sig:
            self._proj_cache.clear()
            self._proj_sig = sig

        synced: dict[str, Any] = {
            k: v for k, v in wrapped.items() if k not in self._PROJECTED_PROPS
        }
        for prop in self._PROJECTED_PROPS:
            raw_val = wrapped.get(prop)
            if raw_val is None:
                continue
            cached = self._proj_cache.get(prop)
            if cached is not None and cached[0] is raw_val:
                synced[prop] = cached[1]
            elif project_properties and prop in project_properties and target is not None:
                proj = self._project_property(prop, target, raw_val).copy()
                self._proj_cache[prop] = (raw_val, proj)
                synced[prop] = proj
        self.results = synced

    def reset(self) -> None:
        self._proj_sig = None
        self._proj_cache.clear()
        super().reset()

    def __getattr__(self, name: str) -> Any:
        if name in ("calculator", "molecular_symmetry", "_name", "_proj_sig", "_proj_cache"):
            raise AttributeError(name)
        if name == "get_hessian":
            attr = self._require_wrapped_get_hessian()
            return lambda atoms=None: self._get_or_project("hessian", atoms, lambda: attr(atoms))
        return getattr(self.calculator, name)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Any = None,
        system_changes: Any = all_changes,
    ) -> None:
        props, changes = self._normalize_calculate_args(properties, system_changes)
        self._proj_sig = None
        self._proj_cache.clear()
        self.calculator.calculate(atoms, props, changes)
        self._sync_state(atoms, project_properties=props)

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        if not allow_calculation:
            if name in self._PROJECTED_PROPS:
                return self._get_or_project(
                    name,
                    atoms,
                    lambda: self.calculator.get_property(name, atoms, allow_calculation=False),
                )
            value = self.calculator.get_property(name, atoms, allow_calculation=False)
            return None if value is None else _copy_if_array(value)

        if name == "forces":
            return self.get_forces(atoms)
        if name == "hessian":
            fetch = (
                (lambda: self.calculator.get_hessian(atoms))
                if callable(getattr(self.calculator, "get_hessian", None))
                else (lambda: self.calculator.get_property(name, atoms, allow_calculation=True))
            )
            return self._get_or_project("hessian", atoms, fetch)

        value = self.calculator.get_property(name, atoms, allow_calculation)
        self._sync_state(atoms)
        return _copy_if_array(value)

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        return cast(
            np.ndarray,
            self._get_or_project("forces", atoms, lambda: self.calculator.get_forces(atoms)),
        )

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = ("energy", "forces"),
    ) -> list[dict[str, Any]]:
        """Batch-evaluate then project forces/Hessians when point-group projection is active."""
        atoms_batch, props = self._normalize_batch_args(atoms_list, properties)
        batch_results = cast(
            list[dict[str, Any]], self._require_calculate_batch()(atoms_batch, props)
        )
        self._sync_state()
        if not self.molecular_symmetry.should_project:
            return batch_results
        projected: list[dict[str, Any]] = []
        for atoms, result in zip(atoms_batch, batch_results, strict=True):
            out = dict(result)
            for prop in self._PROJECTED_PROPS:
                if out.get(prop) is not None:
                    out[prop] = self._project_property(prop, atoms, out[prop])
            projected.append(out)
        return projected


def profiler_from_calculator(calc: Any) -> Any | None:
    """Return the first ``PerformanceProfiler`` attached via ``ProfilerCalculatorWrapper``."""
    from famex.analysis.symmetry import iter_unwrapped_calculators

    return next(
        (
            c.profiler
            for c in iter_unwrapped_calculators(calc)
            if isinstance(c, ProfilerCalculatorWrapper)
        ),
        None,
    )


def unwrap_profiler_calculator(calc: Any) -> Any:
    """Strip ``ProfilerCalculatorWrapper`` layers while preserving outer wrapper chains."""
    from famex.analysis.symmetry import strip_calculator_wrapper

    return strip_calculator_wrapper(calc, lambda c: isinstance(c, ProfilerCalculatorWrapper))


def wrap_calc_with_profiler(calc: Any, profiler: Any) -> Any:
    """Wrap ``calc`` in ``ProfilerCalculatorWrapper`` with consistent ``Symmetry(Profiler(base))`` order."""
    if profiler is None or calc is None:
        return calc
    from famex.analysis.symmetry import iter_unwrapped_calculators

    profilers = [
        c for c in iter_unwrapped_calculators(calc) if isinstance(c, ProfilerCalculatorWrapper)
    ]
    if len(profilers) == 1 and profilers[0].profiler is profiler:
        return calc
    base = unwrap_profiler_calculator(calc) if profilers else calc
    if isinstance(base, SymmetryCalculatorWrapper):
        return base.rewrap(ProfilerCalculatorWrapper(base.calculator, profiler))
    return ProfilerCalculatorWrapper(base, profiler)


def wrap_calculator_with_profiler(atoms: Atoms, profiler: Any) -> None:
    """Wrap ``atoms.calc`` in ``ProfilerCalculatorWrapper`` when ``profiler`` is provided."""
    if profiler is None or atoms.calc is None:
        return
    atoms.calc = wrap_calc_with_profiler(atoms.calc, profiler)


class VerboseOptimizerWrapper:
    def __init__(
        self,
        atoms: Atoms,
        wrapped_optimizer_class: type[Optimizer],
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        profiler: Any = None,
        **kwargs: Any,
    ) -> None:
        opt_name = getattr(
            wrapped_optimizer_class, "__name__", type(wrapped_optimizer_class).__name__
        )
        require_non_periodic(atoms, opt_name)
        self.verbose = verbose
        self.profiler = profiler
        self._logging_file: LoggingFile | None = None

        logfile_arg, trajectory_arg = prepare_optimizer_io_args(
            logfile, trajectory, verbose=verbose
        )
        restart = kwargs.pop("restart", None)
        if restart is not None:
            validate_optimizer_path(restart, "restart")

        if verbose >= 1 and logfile_arg == "-":
            self._logging_file = LoggingFile()
            logfile_arg = self._logging_file

        wrap_calculator_with_profiler(atoms, self.profiler)
        self.wrapped_optimizer = wrapped_optimizer_class(
            atoms, restart=restart, logfile=logfile_arg, trajectory=trajectory_arg, **kwargs
        )
        self.atoms = self.wrapped_optimizer.atoms
        logger.debug("Initialized %s optimizer with verbosity control", opt_name)

    @property
    def nsteps(self) -> int:
        return int(self.wrapped_optimizer.nsteps)

    @nsteps.setter
    def nsteps(self, value: int) -> None:
        self.wrapped_optimizer.nsteps = value

    @property
    def fmax(self) -> float:
        val = self.wrapped_optimizer.fmax
        return DEFAULT_FMAX if val is None else float(val)

    @fmax.setter
    def fmax(self, value: float | None) -> None:
        self.wrapped_optimizer.fmax = DEFAULT_FMAX if value is None else float(value)  # type: ignore[assignment]

    @property
    def max_steps(self) -> int:
        return int(self.wrapped_optimizer.max_steps)

    @max_steps.setter
    def max_steps(self, value: int) -> None:
        self.wrapped_optimizer.max_steps = value

    def run(self, fmax: float = DEFAULT_FMAX, steps: int = DEFAULT_OPT_STEPS) -> bool:
        logger.debug("Starting %s optimization", self.wrapped_optimizer.__class__.__name__)
        logger.debug("Convergence criterion: fmax = %s eV/Å", fmax)
        logger.debug("Maximum steps: %s", steps)
        result = bool(self.wrapped_optimizer.run(fmax=fmax, steps=steps))
        if self._logging_file is not None:
            self._logging_file.flush()

        if result:
            logger.info("Optimization converged!")
        else:
            logger.warning(
                "Optimization stopped after %s steps without converging",
                self.wrapped_optimizer.get_number_of_steps(),
            )
            if logger.isEnabledFor(logging.WARNING):
                logger.warning("  (Max outer iterations limit: %s)", steps)
                pes = getattr(self.wrapped_optimizer, "pes", None)
                get_proj_forces = getattr(pes, "get_projected_forces", None)
                if callable(get_proj_forces) and getattr(pes, "curr", None):
                    final_fmax = max_atomic_force(np.asarray(get_proj_forces(), dtype=float))
                else:
                    final_fmax = max_atomic_force(self.atoms.get_forces())
                logger.warning("Final max force: %.6f eV/Å", final_fmax)
        return result

    def close(self) -> None:
        self.wrapped_optimizer.close()
        if self._logging_file is not None:
            self._logging_file.close()

    def __enter__(self) -> VerboseOptimizerWrapper:
        self.wrapped_optimizer.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            return self.wrapped_optimizer.__exit__(exc_type, exc_val, exc_tb)
        finally:
            if self._logging_file is not None:
                self._logging_file.close()

    def converged(self, forces: np.ndarray | None = None) -> bool:
        prev_fmax = self.wrapped_optimizer.fmax
        restore_fmax = prev_fmax is None
        if restore_fmax:
            self.wrapped_optimizer.fmax = self.fmax  # type: ignore[assignment]
        try:
            if forces is None:
                return bool(self.wrapped_optimizer.converged())
            return bool(self.wrapped_optimizer.converged(np.asarray(forces).ravel()))
        finally:
            if restore_fmax:
                self.wrapped_optimizer.fmax = prev_fmax

    def log(self, forces: np.ndarray | None = None) -> None:
        if forces is None:
            if hasattr(self.wrapped_optimizer, "pes"):
                cast(Any, self.wrapped_optimizer).log()
            else:
                self.wrapped_optimizer.log(self.atoms.get_forces())
        else:
            self.wrapped_optimizer.log(forces)

    def __getattr__(self, name: str) -> Any:
        if name in ("wrapped_optimizer", "_logging_file", "verbose", "profiler", "atoms"):
            raise AttributeError(name)
        return getattr(self.wrapped_optimizer, name)


def validate_calculator_supports_hessian(calculator: Any) -> None:
    """Validate that ``calculator`` provides an analytical Hessian for ``sella-analytical``."""
    from famex.analysis.utils import has_calculator_property

    if calculator is None:
        raise ValueError(
            "sella-analytical requires a calculator with analytical Hessian support. "
            "Attach a calculator to the atoms before optimization."
        )
    if not has_calculator_property(calculator, "hessian"):
        raise ValueError(
            f"Calculator '{type(calculator).__name__}' does not provide an analytical Hessian. "
            "Use 'sella' for finite-difference Hessians, or choose a backend that "
            "implements get_hessian / the 'hessian' property (e.g. uma, mace, aimnet2, "
            "pet, so3lr, conservative orb)."
        )


def make_analytical_hessian_function() -> Callable[[Atoms], np.ndarray]:
    """Return a Sella-compatible callback that reads symmetric Hessians from ``atoms.calc``."""

    def hessian_function(atoms: Atoms) -> np.ndarray:
        from famex.analysis.utils import (
            assemble_hessian_with_soft_constraints,
            get_calculator_property,
        )

        calc = atoms.calc
        validate_calculator_supports_hessian(calc)
        hessian = get_calculator_property(calc, "hessian", atoms)
        shaped = coerce_square_hessian_shape(np.asarray(hessian, dtype=float), len(atoms))
        return assemble_hessian_with_soft_constraints(atoms, shaped)

    return hessian_function


def _prepare_sella_constraints(atoms: Atoms, kwargs: dict[str, Any]) -> None:
    """Filter soft FAMEX spring restraints out of ``sella.Constraints``."""
    if "constraints" not in kwargs and any(
        isinstance(c, SOFT_CONSTRAINT_TYPES) for c in atoms.constraints
    ):
        from sella import Constraints as SellaConstraints

        class _SoftIgnoringSellaConstraints(SellaConstraints):
            def merge_ase_constraint(self, ase_cons: Any) -> None:
                if isinstance(ase_cons, SOFT_CONSTRAINT_TYPES):
                    return
                super().merge_ase_constraint(ase_cons)

        kwargs["constraints"] = _SoftIgnoringSellaConstraints(atoms)


def create_ase_optimizer(
    name: str,
    atoms: Atoms,
    *,
    verbose: int = 1,
    profiler: Any = None,
    **kwargs: Any,
) -> VerboseOptimizerWrapper:
    """Create a ``VerboseOptimizerWrapper`` for ``lbfgs``, ``bfgs``, ``fire``, ``sella``, or ``sella-analytical``."""
    canon = canonicalize_optimizer_name(name)
    spec = _ASE_OPTIMIZER_SPECS.get(canon)
    if spec is None:
        raise ValueError(f"Unknown ASE optimizer: {name!r}")
    run_kwargs = dict(kwargs)
    if canon == "sella-analytical" and "hessian_function" not in run_kwargs:
        validate_calculator_supports_hessian(atoms.calc)
        run_kwargs["hessian_function"] = make_analytical_hessian_function()
    if canon in {"sella", "sella-analytical"}:
        _prepare_sella_constraints(atoms, run_kwargs)
    opt_cls = cast(type[Optimizer], getattr(importlib.import_module(spec[0]), spec[1]))
    return VerboseOptimizerWrapper(
        atoms=atoms,
        wrapped_optimizer_class=opt_cls,
        verbose=verbose,
        profiler=profiler,
        **run_kwargs,
    )

"""ASE calculator and optimizer wrappers with profiling, symmetry, and verbosity control."""

from __future__ import annotations

import copy
import importlib
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, TextIO, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes, compare_atoms
from ase.optimize.optimize import Optimizer

from famex.constraints import SOFT_CONSTRAINT_TYPES
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    STATE_CHANGE_TOL,
    max_atomic_force,
    prepare_optimizer_io_args,
    validate_optimizer_path,
)
from famex.utils.hessian_ops import coerce_square_hessian_shape
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_non_periodic

logger = get_famex_logger(__name__)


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

    def _record_calls(self, properties: Sequence[str], count: int = 1) -> None:
        if count <= 0:
            return
        for prop in ("energy", "forces", "hessian"):
            if prop in properties:
                if count == 1:
                    self.profiler.increment_call(prop)
                else:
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
        needed = name in ("energy", "forces", "hessian") and self.calculation_required(
            atoms, [name]
        )
        value = self.calculator.get_property(name, atoms, allow_calculation)
        if needed:
            self.profiler.increment_call(name)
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
        self._reset_projected_cache()
        self._sync_state()

    def _reset_projected_cache(self) -> None:
        self._projected_atoms_copy: Atoms | None = None
        self._projected_state_sig: tuple[Any, ...] | None = None
        self._projected_sources: dict[str, Any] = {}

    def _same_projected_state(
        self, target: Atoms | None, target_sig: tuple[Any, ...] | None = None
    ) -> bool:
        if target is None or self._projected_atoms_copy is None:
            return False
        sig = self._electronic_state_sig(target) if target_sig is None else target_sig
        return self._projected_state_sig == sig and not bool(
            compare_atoms(self._projected_atoms_copy, target)
        )

    @staticmethod
    def _electronic_state_sig(atoms: Atoms) -> tuple[Any, ...]:
        info = atoms.info or {}
        return (
            info.get("charge"),
            info.get("spin"),
            info.get("mult"),
            info.get("multiplicity"),
            getattr(atoms, "charge", None),
            getattr(atoms, "mult", None),
        )

    def _try_atoms_for_projection(self, atoms: Atoms | None) -> Atoms | None:
        if atoms is not None:
            return atoms
        calc_atoms = getattr(self.calculator, "atoms", None)
        if calc_atoms is not None:
            return cast(Atoms, calc_atoms)
        return cast(Atoms, self.atoms) if self.atoms is not None else None

    def _atoms_for_projection(self, atoms: Atoms | None) -> Atoms:
        target = self._try_atoms_for_projection(atoms)
        if target is None:
            raise RuntimeError("No atoms available for point-group projection")
        return target

    def _project_property(self, prop: str, target: Atoms, value: Any) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if prop == "hessian":
            arr = coerce_square_hessian_shape(arr, len(target))
        if prop == "forces":
            return np.asarray(self.molecular_symmetry.project_forces(target, arr), dtype=np.float64)
        return np.asarray(self.molecular_symmetry.project_hessian(target, arr), dtype=np.float64)

    def _has_fresh_projected(self, prop: str, atoms: Atoms | None) -> bool:
        if self.results.get(prop) is None:
            return False
        target = self._try_atoms_for_projection(atoms)
        if not self._same_projected_state(target):
            return False
        wrapped = getattr(self.calculator, "results", None)
        if isinstance(wrapped, dict) and prop in wrapped:
            if wrapped[prop] is not self._projected_sources.get(prop):
                return False
        return not self._wrapped_calculation_required(target, [prop], default=False)

    def _get_or_project(
        self, prop: str, atoms: Atoms | None, fetch_fn: Callable[[], Any]
    ) -> np.ndarray | None:
        if self._has_fresh_projected(prop, atoms):
            return cast(np.ndarray, self.results[prop]).copy()
        raw = fetch_fn()
        if raw is None:
            self._sync_state(atoms)
            return None
        projected = (
            self._project_property(prop, self._atoms_for_projection(atoms), raw)
            if self.molecular_symmetry.should_project
            else np.asarray(raw, dtype=np.float64)
        )
        wrapped = getattr(self.calculator, "results", None)
        raw_source = wrapped.get(prop, raw) if isinstance(wrapped, dict) else raw
        self._sync_state(atoms, preprojected={prop: (projected, raw_source)})
        return projected.copy()

    def _sync_state(
        self,
        atoms: Atoms | None = None,
        *,
        project_properties: Sequence[str] | None = None,
        preprojected: dict[str, tuple[Any, Any]] | None = None,
    ) -> None:
        self._sync_atoms_ref(atoms)
        wrapped = getattr(self.calculator, "results", None)
        if not isinstance(wrapped, dict):
            return
        if not self.molecular_symmetry.should_project:
            self.results = dict(wrapped)
            return

        target = self._try_atoms_for_projection(atoms)
        target_sig = self._electronic_state_sig(target) if target is not None else None
        same_state = self._same_projected_state(target, target_sig)
        synced: dict[str, Any] = {
            k: v for k, v in wrapped.items() if k not in self._PROJECTED_PROPS
        }
        new_sources: dict[str, Any] = {}
        if same_state:
            for key in self._PROJECTED_PROPS:
                if (
                    key in self.results
                    and key in wrapped
                    and wrapped[key] is self._projected_sources.get(key)
                ):
                    synced[key] = self.results[key]
                    new_sources[key] = self._projected_sources[key]
        if preprojected:
            for key, (value, raw_source) in preprojected.items():
                synced[key] = _copy_if_array(value)
                new_sources[key] = raw_source
        if project_properties and target is not None:
            for prop in self._PROJECTED_PROPS:
                if (
                    prop in project_properties
                    and prop not in synced
                    and wrapped.get(prop) is not None
                ):
                    synced[prop] = self._project_property(prop, target, wrapped[prop]).copy()
                    new_sources[prop] = wrapped[prop]

        if target is not None and any(p in synced for p in self._PROJECTED_PROPS):
            self._projected_atoms_copy = target.copy()
            self._projected_state_sig = target_sig
        self._projected_sources = new_sources
        self.results = synced

    def reset(self) -> None:
        self._reset_projected_cache()
        super().reset()

    def __getattr__(self, name: str) -> Any:
        if name in (
            "calculator",
            "molecular_symmetry",
            "_name",
            "_projected_atoms_copy",
            "_projected_state_sig",
            "_projected_sources",
        ):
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
    ) -> Any:
        props, changes = self._normalize_calculate_args(properties, system_changes)
        self._reset_projected_cache()
        result = self.calculator.calculate(atoms, props, changes)
        self._sync_state(atoms, project_properties=props)
        return dict(self.results) if isinstance(result, dict) else result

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


def unwrap_profiler_calculator(calc: Any) -> Any:
    """Strip ``ProfilerCalculatorWrapper`` layers while preserving outer wrapper chains."""

    def _unwrap(current: Any, seen: set[int]) -> Any:
        if current is None or id(current) in seen:
            return current
        seen.add(id(current))
        if isinstance(current, ProfilerCalculatorWrapper):
            return _unwrap(current.calculator, seen)
        child = getattr(current, "__dict__", {}).get("calculator")
        if child is None or (inner := _unwrap(child, seen)) is child:
            return current
        if isinstance(current, SymmetryCalculatorWrapper):
            return SymmetryCalculatorWrapper(inner, current.molecular_symmetry)
        try:
            cloned = copy.copy(current)
            cloned.calculator = inner
            return cloned
        except (AttributeError, TypeError):
            return inner

    return _unwrap(calc, set())


def wrap_calculator_with_profiler(atoms: Atoms, profiler: Any) -> None:
    """Wrap ``atoms.calc`` in ``ProfilerCalculatorWrapper`` when ``profiler`` is provided."""
    if profiler is None or atoms.calc is None:
        return
    current_calc = atoms.calc
    if isinstance(current_calc, SymmetryCalculatorWrapper) and isinstance(
        current_calc.calculator, ProfilerCalculatorWrapper
    ):
        inner = unwrap_profiler_calculator(current_calc.calculator)
        if (
            current_calc.calculator.profiler is not profiler
            or inner is not current_calc.calculator.calculator
        ):
            atoms.calc = SymmetryCalculatorWrapper(
                ProfilerCalculatorWrapper(inner, profiler),
                current_calc.molecular_symmetry,
            )
        return
    from famex.analysis.symmetry import iter_unwrapped_calculators

    profilers = [
        inner
        for inner in iter_unwrapped_calculators(current_calc)
        if isinstance(inner, ProfilerCalculatorWrapper)
    ]
    if len(profilers) == 1 and profilers[0].profiler is profiler:
        return
    base = unwrap_profiler_calculator(current_calc) if profilers else current_calc
    atoms.calc = ProfilerCalculatorWrapper(base, profiler)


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

    def converged(
        self, forces: np.ndarray | None = None, *, gradient: np.ndarray | None = None
    ) -> bool:
        prev_fmax = self.wrapped_optimizer.fmax
        restore_fmax = prev_fmax is None
        if restore_fmax:
            self.wrapped_optimizer.fmax = self.fmax  # type: ignore[assignment]
        try:
            vec = forces if forces is not None else gradient
            if vec is None:
                return bool(self.wrapped_optimizer.converged())
            return bool(self.wrapped_optimizer.converged(np.asarray(vec).ravel()))
        finally:
            if restore_fmax:
                self.wrapped_optimizer.fmax = prev_fmax

    def log(self, forces: np.ndarray | None = None) -> None:
        if forces is None:
            self.wrapped_optimizer.log(self.atoms.get_forces())
        else:
            self.wrapped_optimizer.log(forces)

    def __getattr__(self, name: str) -> Any:
        if name in ("wrapped_optimizer", "_logging_file", "verbose", "profiler", "atoms"):
            raise AttributeError(name)
        return getattr(self.wrapped_optimizer, name)


class _LazyASEVerboseOptimizer(VerboseOptimizerWrapper):
    _ase_module: str
    _ase_class_name: str

    def __init__(
        self,
        atoms: Atoms,
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        opt_cls = cast(
            type[Optimizer],
            getattr(importlib.import_module(self._ase_module), self._ase_class_name),
        )
        super().__init__(
            atoms=atoms,
            wrapped_optimizer_class=opt_cls,
            logfile=logfile,
            trajectory=trajectory,
            verbose=verbose,
            **kwargs,
        )


class VerboseLBFGS(_LazyASEVerboseOptimizer):
    _ase_module = "ase.optimize.lbfgs"
    _ase_class_name = "LBFGS"


class VerboseBFGS(_LazyASEVerboseOptimizer):
    _ase_module = "ase.optimize"
    _ase_class_name = "BFGS"


class VerboseFIRE(_LazyASEVerboseOptimizer):
    _ase_module = "ase.optimize"
    _ase_class_name = "FIRE"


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


class VerboseSella(VerboseOptimizerWrapper):
    def __init__(
        self,
        atoms: Atoms,
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        profiler: Any = None,
        **kwargs: Any,
    ) -> None:
        from sella import Sella

        run_kwargs = dict(kwargs)
        _prepare_sella_constraints(atoms, run_kwargs)
        super().__init__(
            atoms=atoms,
            wrapped_optimizer_class=Sella,
            logfile=logfile,
            trajectory=trajectory,
            verbose=verbose,
            profiler=profiler,
            **run_kwargs,
        )


class VerboseSellaAnalytical(VerboseSella):
    """Sella optimizer that uses analytical Hessians from the attached calculator."""

    def __init__(
        self,
        atoms: Atoms,
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        profiler: Any = None,
        **kwargs: Any,
    ) -> None:
        if "hessian_function" not in kwargs:
            validate_calculator_supports_hessian(atoms.calc)
            kwargs["hessian_function"] = make_analytical_hessian_function()
        super().__init__(
            atoms=atoms,
            logfile=logfile,
            trajectory=trajectory,
            verbose=verbose,
            profiler=profiler,
            **kwargs,
        )

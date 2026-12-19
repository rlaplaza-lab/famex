"""ASE optimizer wrappers with verbosity control for FAMEX."""

from __future__ import annotations

import logging
from collections.abc import Sequence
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
    LBFGS_OPTIMIZER_ALIASES,
    STATE_CHANGE_TOL,
    validate_optimizer_path,
)
from famex.optimizers.messages import (
    MSG_CONVERGENCE_CRITERION_FMAX,
    MSG_INITIALIZED_OPTIMIZER_VERBOSITY,
    MSG_MAXIMUM_STEPS,
    MSG_STARTING_NAMED_OPTIMIZATION,
    log_final_max_force,
    log_optimization_converged,
    log_optimization_stopped,
    max_atomic_force,
)
from famex.optimizers.sella_utils import SELLA_ANALYTICAL_ALIASES
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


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


class ProfilerCalculatorWrapper(Calculator):
    def __init__(self, calculator: Any, profiler: Any) -> None:
        super().__init__()
        self.calculator = calculator
        self.profiler = profiler
        self._name = getattr(calculator, "name", "wrapped")
        self.implemented_properties = list(
            getattr(
                calculator,
                "implemented_properties",
                ["energy", "forces"],
            )
        )
        self._sync_state()

    def _sync_state(self) -> None:
        wrapped_results = getattr(self.calculator, "results", None)
        if isinstance(wrapped_results, dict):
            self.results = dict(wrapped_results)
        wrapped_atoms = getattr(self.calculator, "atoms", None)
        if wrapped_atoms is not None:
            self.atoms = wrapped_atoms

    def _wrapped_calculation_required(self, atoms: Atoms | None, quantities: Sequence[str]) -> bool:
        target = atoms if atoms is not None else self.atoms
        calc_req = getattr(self.calculator, "calculation_required", None)
        if callable(calc_req) and target is not None:
            try:
                return bool(calc_req(target, list(quantities)))
            except (TypeError, AttributeError, ValueError):
                return True
        return True

    def reset(self) -> None:
        super().reset()
        self.calculator.reset()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Any = None,
        system_changes: Any = all_changes,
    ) -> Any:
        if properties is None:
            properties = ["energy"]
        if system_changes is None:
            system_changes = list(all_changes)
        if "energy" in properties:
            self.profiler.increment_call("energy")
        if "forces" in properties:
            self.profiler.increment_call("forces")
        if "hessian" in properties:
            self.profiler.increment_call("hessian")

        result = self.calculator.calculate(atoms, properties, system_changes)
        self._sync_state()
        return result

    @property
    def name(self) -> str:
        return str(self._name)

    def __getattr__(self, name: str) -> Any:
        if name in ("calculator", "profiler", "_name"):
            return object.__getattribute__(self, name)
        if name == "molecular_symmetry":
            raise AttributeError(name)
        attr = getattr(self.calculator, name)
        if name == "get_hessian":
            if not callable(attr):
                msg = f"Calculator {type(self.calculator).__name__} does not support Hessian calculation"
                raise AttributeError(msg)

            def get_hessian(atoms: Atoms | None = None) -> np.ndarray:
                if self._wrapped_calculation_required(atoms, ["hessian"]):
                    self.profiler.increment_call("hessian")
                result = attr(atoms)
                self._sync_state()
                return cast(np.ndarray, result)

            return get_hessian
        return attr

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        if not allow_calculation:
            return self.calculator.get_property(name, atoms, allow_calculation=False)

        if name in ("energy", "forces", "hessian") and self._wrapped_calculation_required(
            atoms, [name]
        ):
            self.profiler.increment_call(name)

        value = self.calculator.get_property(name, atoms, allow_calculation)
        self._sync_state()
        return value

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> Any:
        if self._wrapped_calculation_required(atoms, ["energy"]):
            self.profiler.increment_call("energy")
        energy = self.calculator.get_potential_energy(atoms, force_consistent)
        self._sync_state()
        return energy

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        if self._wrapped_calculation_required(atoms, ["forces"]):
            self.profiler.increment_call("forces")
        forces = self.calculator.get_forces(atoms)
        self._sync_state()
        return cast(np.ndarray, forces)

    def get_stress(self, atoms: Atoms | None = None) -> np.ndarray:
        stress = self.calculator.get_stress(atoms)
        self._sync_state()
        return cast(np.ndarray, stress)

    def calculation_required(self, atoms: Any, quantities: Any) -> bool:
        return self._wrapped_calculation_required(atoms, quantities)

    def check_state(self, atoms: Atoms, tol: float = STATE_CHANGE_TOL) -> list[str]:
        check_fn = getattr(self.calculator, "check_state", None)
        if callable(check_fn):
            return list(check_fn(atoms, tol))
        return list(all_changes)

    @property
    def supports_batch_evaluation(self) -> bool:
        return getattr(self.calculator, "supports_batch_evaluation", False) is True

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = ("energy", "forces"),
    ) -> list[dict[str, Any]]:
        """Delegate batched evaluation to wrapped calculator and record call counts."""
        calculate_batch = getattr(self.calculator, "calculate_batch", None)
        if not callable(calculate_batch):
            raise NotImplementedError(
                f"Batch evaluation not supported by {type(self.calculator).__name__}"
            )
        atoms_batch = list(atoms_list)
        props = ["energy", "forces"] if properties is None else list(properties)
        results = cast(list[dict[str, Any]], calculate_batch(atoms_batch, props))
        n_items = len(atoms_batch)
        if n_items > 0:
            if "energy" in props:
                self.profiler.increment_call("energy", n_items)
            if "forces" in props:
                self.profiler.increment_call("forces", n_items)
            if "hessian" in props:
                self.profiler.increment_call("hessian", n_items)
        self._sync_state()
        return results


class SymmetryCalculatorWrapper(Calculator):
    """Project forces and Hessians onto a resolved molecular point group."""

    def __init__(self, calculator: Any, molecular_symmetry: Any) -> None:
        super().__init__()
        self.calculator = calculator
        self.molecular_symmetry = molecular_symmetry
        self._name = getattr(calculator, "name", "wrapped")
        self.implemented_properties = list(
            getattr(
                calculator,
                "implemented_properties",
                ["energy", "forces"],
            )
        )
        self._projected_atoms_copy: Atoms | None = None
        self._sync_state()

    @property
    def name(self) -> str:
        return str(self._name)

    def _has_fresh_projected(self, prop: str, atoms: Atoms | None) -> bool:
        if prop not in self.results or self.results[prop] is None:
            return False
        target = self._try_atoms_for_projection(atoms)
        if target is None or self._projected_atoms_copy is None:
            return False
        if bool(compare_atoms(self._projected_atoms_copy, target)):
            return False
        calc_req = getattr(self.calculator, "calculation_required", None)
        if callable(calc_req):
            try:
                if bool(calc_req(target, [prop])):
                    return False
            except (TypeError, AttributeError, ValueError):
                return False
        return True

    def _sync_state(
        self,
        atoms: Atoms | None = None,
        *,
        project_properties: Sequence[str] | None = None,
        preprojected: dict[str, Any] | None = None,
    ) -> None:
        wrapped_atoms = getattr(self.calculator, "atoms", None)
        if wrapped_atoms is not None:
            self.atoms = wrapped_atoms
        elif atoms is not None:
            self.atoms = atoms.copy()

        wrapped = getattr(self.calculator, "results", None)
        if not isinstance(wrapped, dict):
            return

        if not self.molecular_symmetry.should_project:
            self.results = dict(wrapped)
            return

        target = self._try_atoms_for_projection(atoms)
        same_projected_geom = (
            target is not None
            and self._projected_atoms_copy is not None
            and not bool(compare_atoms(self._projected_atoms_copy, target))
        )

        synced: dict[str, Any] = {
            key: value for key, value in wrapped.items() if key not in ("forces", "hessian")
        }
        if same_projected_geom:
            for cached_key in ("forces", "hessian"):
                if cached_key in self.results and cached_key in wrapped:
                    synced[cached_key] = self.results[cached_key]
        if preprojected:
            synced.update(preprojected)

        if atoms is not None and project_properties and target is not None:
            if (
                "forces" in project_properties
                and "forces" not in synced
                and wrapped.get("forces") is not None
            ):
                synced["forces"] = np.asarray(
                    self.molecular_symmetry.project_forces(target, wrapped["forces"]),
                    dtype=np.float64,
                )
            if (
                "hessian" in project_properties
                and "hessian" not in synced
                and wrapped.get("hessian") is not None
            ):
                synced["hessian"] = np.asarray(
                    self.molecular_symmetry.project_hessian(target, wrapped["hessian"]),
                    dtype=np.float64,
                )

        if target is not None and ("forces" in synced or "hessian" in synced):
            self._projected_atoms_copy = target.copy()
        self.results = synced

    def reset(self) -> None:
        super().reset()
        self._projected_atoms_copy = None
        self.calculator.reset()

    def __getattr__(self, name: str) -> Any:
        if name in ("calculator", "molecular_symmetry", "_name", "_projected_atoms_copy"):
            return object.__getattribute__(self, name)
        attr = getattr(self.calculator, name)
        if name == "get_hessian":
            if not callable(attr):
                msg = f"Calculator {type(self.calculator).__name__} does not support Hessian calculation"
                raise AttributeError(msg)

            def get_hessian(atoms: Atoms | None = None) -> np.ndarray:
                if self._has_fresh_projected("hessian", atoms):
                    return cast(np.ndarray, self.results["hessian"])
                hessian = np.asarray(attr(atoms), dtype=np.float64)
                if self.molecular_symmetry.should_project:
                    hessian = np.asarray(
                        self.molecular_symmetry.project_hessian(
                            self._atoms_for_projection(atoms), hessian
                        ),
                        dtype=np.float64,
                    )
                self._sync_state(atoms, preprojected={"hessian": hessian})
                return hessian

            return get_hessian
        return attr

    def _try_atoms_for_projection(self, atoms: Atoms | None) -> Atoms | None:
        if atoms is not None:
            return atoms
        calc_atoms = getattr(self.calculator, "atoms", None)
        if calc_atoms is not None:
            return cast(Atoms, calc_atoms)
        if self.atoms is not None:
            return cast(Atoms, self.atoms)
        return None

    def _atoms_for_projection(self, atoms: Atoms | None) -> Atoms:
        target = self._try_atoms_for_projection(atoms)
        if target is None:
            raise RuntimeError("No atoms available for point-group projection")
        return target

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Any = None,
        system_changes: Any = all_changes,
    ) -> Any:
        if properties is None:
            properties = ["energy"]
        if system_changes is None:
            system_changes = list(all_changes)
        self._projected_atoms_copy = None
        result = self.calculator.calculate(atoms, properties, system_changes)
        self._sync_state(atoms, project_properties=properties)
        return result

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        if not allow_calculation:
            if name in ("forces", "hessian") and self._has_fresh_projected(name, atoms):
                return self.results[name]
            value = self.calculator.get_property(name, atoms, allow_calculation=False)
            if value is None:
                return None
            if self.molecular_symmetry.should_project and name in ("forces", "hessian"):
                target = self._atoms_for_projection(atoms)
                if name == "forces":
                    proj_f = np.asarray(
                        self.molecular_symmetry.project_forces(target, value),
                        dtype=np.float64,
                    )
                    self._sync_state(atoms, preprojected={"forces": proj_f})
                    return proj_f
                proj_h = np.asarray(
                    self.molecular_symmetry.project_hessian(target, value),
                    dtype=np.float64,
                )
                self._sync_state(atoms, preprojected={"hessian": proj_h})
                return proj_h
            return value

        if name == "forces":
            return self.get_forces(atoms)
        if name == "hessian":
            if self._has_fresh_projected("hessian", atoms):
                return self.results["hessian"]
            if callable(getattr(self.calculator, "get_hessian", None)):
                return self.get_hessian(atoms)
            hessian = self.calculator.get_property(name, atoms, allow_calculation=True)
            if hessian is None:
                self._sync_state(atoms)
                return None
            arr = np.asarray(hessian, dtype=np.float64)
            if self.molecular_symmetry.should_project:
                arr = np.asarray(
                    self.molecular_symmetry.project_hessian(self._atoms_for_projection(atoms), arr),
                    dtype=np.float64,
                )
            self._sync_state(atoms, preprojected={"hessian": arr})
            return arr
        value = self.calculator.get_property(name, atoms, allow_calculation)
        self._sync_state(atoms)
        return value

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> Any:
        energy = self.calculator.get_potential_energy(atoms, force_consistent)
        self._sync_state(atoms)
        return energy

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        if self._has_fresh_projected("forces", atoms):
            return cast(np.ndarray, self.results["forces"])
        forces = np.asarray(self.calculator.get_forces(atoms), dtype=np.float64)
        if self.molecular_symmetry.should_project:
            forces = np.asarray(
                self.molecular_symmetry.project_forces(self._atoms_for_projection(atoms), forces),
                dtype=np.float64,
            )
        self._sync_state(atoms, preprojected={"forces": forces})
        return forces

    def get_stress(self, atoms: Atoms | None = None) -> np.ndarray:
        stress = self.calculator.get_stress(atoms)
        self._sync_state(atoms)
        return cast(np.ndarray, stress)

    def calculation_required(self, atoms: Any, quantities: Any) -> bool:
        calc_req = getattr(self.calculator, "calculation_required", None)
        if callable(calc_req):
            return bool(calc_req(atoms, quantities))
        return True

    def check_state(self, atoms: Atoms, tol: float = STATE_CHANGE_TOL) -> list[str]:
        check_fn = getattr(self.calculator, "check_state", None)
        if callable(check_fn):
            return list(check_fn(atoms, tol))
        return list(all_changes)

    @property
    def supports_batch_evaluation(self) -> bool:
        return getattr(self.calculator, "supports_batch_evaluation", False) is True

    def calculate_batch(
        self,
        atoms_list: list[Atoms],
        properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Batch-evaluate then project forces when point-group projection is active."""
        calculate_batch = getattr(self.calculator, "calculate_batch", None)
        if not callable(calculate_batch):
            raise NotImplementedError(
                f"Batch evaluation not supported by {type(self.calculator).__name__}"
            )
        batch_results = cast(list[dict[str, Any]], calculate_batch(atoms_list, properties))
        if not self.molecular_symmetry.should_project:
            return batch_results

        projected: list[dict[str, Any]] = []
        for atoms, result in zip(atoms_list, batch_results, strict=True):
            out = dict(result)
            if out.get("forces") is not None:
                out["forces"] = self.molecular_symmetry.project_forces(atoms, out["forces"])
            if out.get("hessian") is not None:
                out["hessian"] = self.molecular_symmetry.project_hessian(atoms, out["hessian"])
            projected.append(out)
        return projected


def wrap_calculator_with_profiler(atoms: Atoms, profiler: Any) -> None:
    """Wrap ``atoms.calc`` in ``ProfilerCalculatorWrapper`` when ``profiler`` is provided."""
    if profiler is None or getattr(atoms, "calc", None) is None:
        return
    current_calc = atoms.calc
    if isinstance(current_calc, ProfilerCalculatorWrapper):
        if current_calc.profiler is not profiler:
            atoms.calc = ProfilerCalculatorWrapper(current_calc.calculator, profiler)
    else:
        atoms.calc = ProfilerCalculatorWrapper(current_calc, profiler)


class VerboseOptimizerWrapper(Optimizer):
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
        validate_optimizer_path(logfile, "logfile")
        validate_optimizer_path(trajectory, "trajectory")

        logfile_arg: Any = str(logfile) if isinstance(logfile, Path) else logfile
        trajectory_arg: Any = str(trajectory) if isinstance(trajectory, Path) else trajectory
        restart = kwargs.pop("restart", None)

        self.verbose = verbose
        self.profiler = profiler
        self._logging_file: LoggingFile | None = None

        if verbose == 0:
            logfile_arg = None
        elif verbose >= 1:
            logging_file = LoggingFile()
            self._logging_file = logging_file
            if logfile_arg is None or logfile_arg == "-":
                logfile_arg = logging_file
        self.wrapped_optimizer = wrapped_optimizer_class(
            atoms,
            restart=restart,
            logfile=logfile_arg,
            trajectory=trajectory_arg,
            **kwargs,
        )

        self.atoms = self.wrapped_optimizer.atoms
        wrap_calculator_with_profiler(self.atoms, self.profiler)

        logger.debug(MSG_INITIALIZED_OPTIMIZER_VERBOSITY, wrapped_optimizer_class.__name__)

    @property
    def nsteps(self) -> int:
        return int(self.wrapped_optimizer.nsteps)

    @nsteps.setter
    def nsteps(self, value: int) -> None:
        self.wrapped_optimizer.nsteps = value

    @property  # type: ignore[override]
    def fmax(self) -> float:
        val = self.wrapped_optimizer.fmax
        return DEFAULT_FMAX if val is None else float(val)

    @fmax.setter
    def fmax(self, value: float | None) -> None:
        resolved_fmax = DEFAULT_FMAX if value is None else float(value)
        self.wrapped_optimizer.fmax = resolved_fmax  # type: ignore[assignment]

    @property
    def max_steps(self) -> int:
        return int(self.wrapped_optimizer.max_steps)

    @max_steps.setter
    def max_steps(self, value: int) -> None:
        self.wrapped_optimizer.max_steps = value

    def run(  # type: ignore[override]
        self, fmax: float = DEFAULT_FMAX, steps: int = DEFAULT_OPT_STEPS
    ) -> bool:
        logger.debug(MSG_STARTING_NAMED_OPTIMIZATION, self.wrapped_optimizer.__class__.__name__)
        logger.debug(MSG_CONVERGENCE_CRITERION_FMAX, fmax)
        logger.debug(MSG_MAXIMUM_STEPS, steps)
        result = bool(self.wrapped_optimizer.run(fmax=fmax, steps=steps))
        if self._logging_file is not None:
            self._logging_file.flush()

        if result:
            log_optimization_converged()
        else:
            actual_steps = self.wrapped_optimizer.get_number_of_steps()
            log_optimization_stopped(actual_steps)
            logger.warning("  (Max outer iterations limit: %s)", steps)
            forces = self.atoms.get_forces()
            log_final_max_force(max_atomic_force(forces))

        return result

    def attach(self, function: Any, interval: int = 1, *args: Any, **kwargs: Any) -> None:
        self.wrapped_optimizer.attach(function, interval, *args, **kwargs)

    def close(self) -> None:
        if hasattr(self.wrapped_optimizer, "close"):
            self.wrapped_optimizer.close()
        pes_traj = getattr(getattr(self.wrapped_optimizer, "pes", None), "traj", None)
        if pes_traj is not None and callable(getattr(pes_traj, "close", None)):
            pes_traj.close()
        if self._logging_file is not None:
            self._logging_file.close()

    def __enter__(self) -> VerboseOptimizerWrapper:
        if hasattr(self.wrapped_optimizer, "__enter__"):
            self.wrapped_optimizer.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            if hasattr(self.wrapped_optimizer, "__exit__"):
                res = self.wrapped_optimizer.__exit__(exc_type, exc_val, exc_tb)
                pes_traj = getattr(getattr(self.wrapped_optimizer, "pes", None), "traj", None)
                if pes_traj is not None and callable(getattr(pes_traj, "close", None)):
                    pes_traj.close()
                return res
            self.close()
            return None
        finally:
            if self._logging_file is not None:
                self._logging_file.close()

    def get_number_of_steps(self) -> int:
        return int(self.wrapped_optimizer.get_number_of_steps())

    def converged(self, *args: Any, **kwargs: Any) -> bool:
        gradient = kwargs.get("gradient")
        forces = args[0] if args else kwargs.get("forces")
        if gradient is None:
            if forces is None:
                gradient = self.atoms.get_forces().ravel()
            else:
                gradient = np.asarray(forces).ravel()
        return bool(self.wrapped_optimizer.converged(gradient))

    def log(self, forces: np.ndarray | None = None) -> None:
        self.wrapped_optimizer.log(forces)

    def call_observers(self) -> None:
        self.wrapped_optimizer.call_observers()

    def dump(self, data: Any) -> None:
        self.wrapped_optimizer.dump(data)

    def load(self) -> None:
        self.wrapped_optimizer.load()


class VerboseLBFGS(VerboseOptimizerWrapper):
    def __init__(
        self,
        atoms: Atoms,
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        from ase.optimize.lbfgs import LBFGS

        super().__init__(
            atoms=atoms,
            wrapped_optimizer_class=LBFGS,
            logfile=logfile,
            trajectory=trajectory,
            verbose=verbose,
            **kwargs,
        )


class VerboseBFGS(VerboseOptimizerWrapper):
    def __init__(
        self,
        atoms: Atoms,
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        from ase.optimize import BFGS

        super().__init__(
            atoms=atoms,
            wrapped_optimizer_class=BFGS,
            logfile=logfile,
            trajectory=trajectory,
            verbose=verbose,
            **kwargs,
        )


class VerboseFIRE(VerboseOptimizerWrapper):
    def __init__(
        self,
        atoms: Atoms,
        logfile: IO[Any] | TextIO | str | Path | None = "-",
        trajectory: str | Path | None = None,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        from ase.optimize import FIRE

        super().__init__(
            atoms=atoms,
            wrapped_optimizer_class=FIRE,
            logfile=logfile,
            trajectory=trajectory,
            verbose=verbose,
            **kwargs,
        )


def _prepare_sella_constraints_and_internal(atoms: Atoms, kwargs: dict[str, Any]) -> None:
    """Filter soft FAMEX spring restraints out of ``sella.Constraints`` and guard ``internal``."""
    if "internal" not in kwargs and (len(atoms) <= 2 or bool(np.any(atoms.pbc))):
        kwargs["internal"] = False

    if "constraints" not in kwargs and atoms.constraints:
        has_soft = any(isinstance(c, SOFT_CONSTRAINT_TYPES) for c in atoms.constraints)
        if has_soft:
            from sella import Constraints as SellaConstraints

            holonomic = [c for c in atoms.constraints if not isinstance(c, SOFT_CONSTRAINT_TYPES)]
            atoms_view = atoms.copy()
            atoms_view.set_constraint(holonomic)
            sella_cons = SellaConstraints(atoms_view)
            # Re-bind target atoms so Sella reads live positions while keeping soft springs active on atoms
            sella_cons.atoms = atoms
            kwargs["constraints"] = sella_cons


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

        kwargs.setdefault("eta", 1e-4)
        explicit_internal = "internal" in kwargs
        _prepare_sella_constraints_and_internal(atoms, kwargs)

        try:
            super().__init__(
                atoms=atoms,
                wrapped_optimizer_class=Sella,
                logfile=logfile,
                trajectory=trajectory,
                verbose=verbose,
                profiler=profiler,
                **kwargs,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if explicit_internal or kwargs.get("internal") is False:
                raise
            logger.warning(
                "Sella internal coordinates failed (%s); falling back to Cartesian (internal=False)",
                exc,
            )
            fallback_kwargs = dict(kwargs)
            fallback_kwargs["internal"] = False
            super().__init__(
                atoms=atoms,
                wrapped_optimizer_class=Sella,
                logfile=logfile,
                trajectory=trajectory,
                verbose=verbose,
                profiler=profiler,
                **fallback_kwargs,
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
        from famex.optimizers.sella_utils import (
            make_analytical_hessian_function,
            validate_calculator_supports_hessian,
        )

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


def get_verbose_ase_optimizer_class(name: str) -> type[Optimizer] | None:
    """Return a verbosity-wrapped ASE optimizer class for a normalized name, if known."""
    normalized = (name or "").lower()
    if normalized in LBFGS_OPTIMIZER_ALIASES:
        return VerboseLBFGS
    if normalized == "bfgs":
        return VerboseBFGS
    if normalized == "fire":
        return VerboseFIRE
    if normalized == "sella":
        return VerboseSella
    if normalized in SELLA_ANALYTICAL_ALIASES:
        return VerboseSellaAnalytical
    return None

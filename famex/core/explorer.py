"""Core Explorer class for FAMEX molecular geometry optimization.

This module provides the main Explorer class that serves as the primary
interface for molecular geometry optimization using ASE and SELLA optimizers
combined with machine learning potentials.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ase import Atoms

from famex.analysis.physics_constants import (
    DEFAULT_FD_HESSIAN_DELTA,
    DEFAULT_SYMMETRY_TOLERANCE,
    STANDARD_TEMPERATURE_K,
)
from famex.analysis.symmetry import (
    MolecularSymmetry,
    MolecularSymmetryPolicy,
    is_path_workflow,
)
from famex.backends.constants import BACKEND_UMA, DEFAULT_EMBEDDER
from famex.core.calculator_manager import CalculatorManager
from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.core.constraint_manager import ConstraintManager
from famex.core.file_io import write_atoms_safely, write_trajectory_safely
from famex.core.registry import REGISTRY
from famex.io.geometry import Geometry, read_geometry
from famex.io.modes import write_vibrational_modes
from famex.io.reaction import load_reaction_endpoints
from famex.optimizers.constants import DEFAULT_MODE_AMPLITUDE, DEFAULT_MODE_FRAMES
from famex.strategies.helpers import (
    FORBIDDEN_BACKENDS_FOR_TS,
    FORBIDDEN_OPTIMIZERS_FOR_TS,
    RFO_OPTIMIZER_ALIASES,
    SADDLE_DENSE_HESSIAN_OPTIMIZER_ALIASES,
    SELLA_ANALYTICAL_ALIASES,
    TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES,
)
from famex.utils.device import resolve_backend_device
from famex.utils.logging import get_famex_logger
from famex.utils.profiler import PerformanceProfiler
from famex.utils.validation import require_compatible_structures

logger = get_famex_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np


def compute_needs_hessian(
    target: str,
    local_optimizer: str,
    *,
    calculate_frequencies: bool = False,
    cleanup_frequencies: bool = False,
    force_finite_diff_hessian: bool = False,
) -> bool:
    """Whether the calculator should load Hessian-capable inference settings."""
    target_norm = (target or "minima").strip().lower()
    opt = (local_optimizer or "").strip().lower()

    if force_finite_diff_hessian:
        return target_norm == "ts" and opt in SELLA_ANALYTICAL_ALIASES

    if calculate_frequencies or cleanup_frequencies:
        return True

    if target_norm == "ts" and opt in SADDLE_DENSE_HESSIAN_OPTIMIZER_ALIASES:
        return True
    return target_norm == "minima" and opt in TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES


class Explorer:
    """Explorer runs optimizations/TS searches on one or more Atoms.

    Uses a target/strategy paradigm:

    - ``target``: What you want (minima, ts, path)
    - ``strategy``: How to get there (local, neb, cineb, interpolate, growing_string, dhs, irc)

    Parameters
    ----------
    atoms : Atoms or Sequence[Atoms]
        Single ASE Atoms object or a sequence of Atoms to operate on.
        For multi-structure strategies (NEB, CI-NEB), provide multiple structures.
    backend : str, default "uma"
        Calculator backend: uma, aimnet2, mace, orb, so3lr, pet, tblite, pyscf, mock
    model_name : str, optional
        Name of the specific model to use. If None, uses backend defaults.
    model_path : str, optional
        Path to a local model file (supported by ``aimnet2`` and ``pet``;
        ignored with a warning for other backends).
    device : str, optional
        Device for computations ("cpu" or "cuda"). For MLIP backends, defaults
        to CUDA when available. TBLite and PySCF are CPU-only and raise if CUDA
        is requested.
    task_name : str, optional
        UMA task head (``omol``, ``omat``, ``oc20``, …). Ignored for other backends.
        Defaults to ``omol`` when using UMA.
    dftd3_functional : str, optional
        Optional FairChem DFT-D3(BJ) wrap for UMA (``r2scan`` or ``pbe``).
    default_charge : int, default 0
        Default total charge used when per-structure metadata is not available.
    default_spin : int, default 1
        Default spin multiplicity used when per-structure metadata is not available.
        For non-``omol`` UMA tasks, prefer ``0`` (FairChem materials/catalysis heads).
    local_optimizer : str, default "default"
        Local optimizer for geometry optimization. If "default", auto-selects based
        on target: "rfo" for TS searches, "lbfgs" for minima/path optimizations.
        Options:

        - ``default``: Auto-select based on target (default)
        - ``sella``: SELLA optimizer
        - ``sella-analytical``: SELLA optimizer with analytical Hessians
        - ``lbfgs``: L-BFGS optimizer
        - ``bfgs``: BFGS optimizer
        - ``fire``: FIRE optimizer
        - ``trust-krylov``: Trust-region with Krylov subspace
        - ``trust-ncg``: Trust-region with nonlinear CG
        - ``trust-exact``: Trust-region with exact Hessian (TS: dense RS-P-RFO)
        - ``newton-cg``: Newton-CG method (minima only; not supported for target="ts")
        - ``rfo``: Rational Function Optimization for TS
    optimizer_kwargs : dict[str, Any], optional
        Keyword arguments forwarded to the local optimizer.
    strategy : str, default "local"
        Strategy type for optimization. Options:

        - ``local``: Direct local optimization
        - ``neb``: Nudged Elastic Band
        - ``cineb``: Climbing Image NEB
        - ``interpolate``: Path interpolation only
        - ``growing_string``: Growing string method
        - ``dhs``: Dewar–Healy–Stewart bracket method
        - ``irc``: Intrinsic Reaction Coordinate
    target : str, default "minima"
        Target type for optimization. Options:

        - ``minima``: Find local minimum
        - ``ts``: Find transition state
        - ``path``: Find reaction pathway
    ts_kwargs : dict[str, Any], optional
        Keyword arguments forwarded to transition state optimizers.
    constraints : str or list, optional
        Constraint specification:

        - String: ``"fix 0,1,2"``
        - List: ``[FixAtoms(indices=[0, 1, 2])]``

        Dict form is not supported (``NotImplementedError``).
    initial_hessian : np.ndarray, optional
        Initial Hessian matrix for optimization (3N x 3N).
    verbose : int, default 1
        Verbosity level (0=quiet, 1=normal, 2=verbose).
    profile : bool, default False
        Record timing information; the summary is added to the run result.
    force_finite_diff_hessian : bool, default False
        Use finite-difference Hessians for TS optimizers and frequency
        calculations even when the backend has an analytical Hessian.
    cleanup_frequencies : bool, default False
        After local optimization, compute frequencies and, if the structure has
        the wrong number of imaginary frequencies (0 for minima, 1 for TS), run a
        Hessian-based cleanup optimization until it does or the attempt limit is
        reached.
    symmetry : bool, default True
        Detect point-group symmetry with libmolsymm and symmetrize forces /
        Hessians. Set ``False`` to disable. Path workflows only activate when
        endpoints share the same point group and principal axis.
    point_group : str, optional
        Enforce this point group (e.g. ``C2v``). Projects input geometries onto
        the group within ``symmetry_tolerance``, or raises ``ValueError`` if
        incompatible.
    symmetry_tolerance : float, default 1e-3
        libmolsymm primary geometry tolerance in Å.

    Notes
    -----
    - Structure ``charge``/``spin`` attributes override defaults.
    - Use :meth:`list_strategies` to discover available strategies.
    - Calculator creation and caching handled automatically.
    - See the `target`/`strategy` matrix in the User Guide's Core Concepts
      section, and the Tutorials, for usage examples.
    """

    # --- Initialization ---

    def __init__(
        self,
        atoms: Atoms | Sequence[Atoms],
        backend: str = BACKEND_UMA,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        local_optimizer: str = "default",
        optimizer_kwargs: dict[str, Any] | None = None,
        strategy: str | None = "local",
        target: str | None = "minima",
        ts_kwargs: dict[str, Any] | None = None,
        constraints: str | list | None = None,
        initial_hessian: np.ndarray | None = None,
        verbose: int = 1,
        profile: bool = False,
        force_finite_diff_hessian: bool = False,
        cleanup_frequencies: bool = False,
        task_name: str | None = None,
        dftd3_functional: str | None = None,
        symmetry: bool = True,
        point_group: str | None = None,
        symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE,
    ) -> None:
        """Initialize the Explorer; parameters are documented on the class."""
        if isinstance(atoms, (str, bytes, Path)):
            raise TypeError(
                f"Explorer expects an Atoms object or sequence of Atoms, got {type(atoms).__name__}. "
                "Use Explorer.from_file() to load a structure from a path."
            )
        if isinstance(atoms, Atoms):
            self.atoms_list: list[Atoms] = [atoms]
        else:
            self.atoms_list = list(atoms)

        if len(self.atoms_list) > 1:
            labels = [f"structure {i}" for i in range(len(self.atoms_list))]
            require_compatible_structures(self.atoms_list, labels)

        self._requested_device: str | None = device
        self._backend = backend
        self._model_name = model_name
        self._model_path = model_path
        self._device = resolve_backend_device(backend, device)
        self._default_charge = default_charge
        self._default_spin = default_spin
        self._task_name = task_name
        self._dftd3_functional = dftd3_functional
        self._verbose = verbose

        # Initialize performance profiler if requested
        self._profile_enabled = bool(profile)
        self.profiler = PerformanceProfiler() if self._profile_enabled else None

        from famex.utils.logging import setup_famex_logging

        setup_famex_logging(verbosity=verbose)

        self.local_optimizer_name = (local_optimizer or "default").strip().lower()
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.strategy = (strategy or "").strip().lower()
        self.target = (target or "").strip().lower()
        self.ts_kwargs = dict(ts_kwargs or {})
        self.force_finite_diff_hessian = force_finite_diff_hessian
        self.cleanup_frequencies = cleanup_frequencies
        if self.force_finite_diff_hessian:
            if self.target == "ts":
                self.ts_kwargs.setdefault("hessian_method", "finite_differences")
            elif (
                self.target in ("minima", "")
                and self._get_effective_optimizer() in TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES
            ):
                self.optimizer_kwargs.setdefault("hessian_method", "finite_differences")

        self.initial_hessian = initial_hessian

        self._symmetry_policy = MolecularSymmetryPolicy(
            enabled=symmetry,
            point_group=point_group,
            primary=symmetry_tolerance,
        )
        if self._symmetry_policy.enabled and self._symmetry_policy.point_group is not None:
            self.atoms_list = [self._clone_input_atoms(a) for a in self.atoms_list]
        self.molecular_symmetry = MolecularSymmetry(
            self._symmetry_policy,
            atoms_list=self.atoms_list,
            is_path=is_path_workflow(target=self.target, strategy=self.strategy),
        )

        self.calculator_manager = CalculatorManager(
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=self._device,
            default_charge=default_charge,
            default_spin=default_spin,
            verbose=verbose,
            task_name=task_name,
            dftd3_functional=dftd3_functional,
            molecular_symmetry=self.molecular_symmetry,
        )
        self.constraint_manager = ConstraintManager(
            constraints_spec=constraints,
        )

    @staticmethod
    def _clone_input_atoms(atoms: Atoms) -> Atoms:
        """Clone an input ``Atoms`` or ``Geometry`` before in-place symmetry projection."""
        copied: Atoms = atoms.copy()
        if atoms.calc is not None:
            copied.calc = atoms.calc
        if not isinstance(atoms, Geometry):
            own_dict = getattr(atoms, "__dict__", {})
            for attr in ("charge", "mult", "_charge_explicit", "_mult_explicit"):
                if attr in own_dict:
                    setattr(copied, attr, getattr(atoms, attr))
        return copied

    # --- Synchronized Configuration Properties ---

    def _sync_calculator_manager(
        self,
        *,
        reset_model_info: bool = False,
        reset_warnings: bool = False,
        **updates: Any,
    ) -> None:
        cm = getattr(self, "calculator_manager", None)
        if cm is not None:
            for key, val in updates.items():
                setattr(cm, key, val)
            if reset_model_info:
                cm._model_info_printed = False
            if reset_warnings:
                cm.reset_structure_warnings()
            managed_ids = {id(c) for c in cm._created_calculators}
            if managed_ids:
                from famex.analysis.symmetry import unwrap_symmetry_calculator

                for atoms in getattr(self, "atoms_list", []):
                    calc = getattr(atoms, "calc", None)
                    if calc is not None and (
                        id(calc) in managed_ids
                        or id(unwrap_symmetry_calculator(calc)) in managed_ids
                    ):
                        atoms.calc = None

    @property
    def backend(self) -> str:
        return self._backend

    @backend.setter
    def backend(self, value: str) -> None:
        resolved_device = resolve_backend_device(value, self._requested_device)
        self._backend = value
        self._device = resolved_device
        self._sync_calculator_manager(backend=value, device=resolved_device, reset_model_info=True)

    @property
    def model_name(self) -> str | None:
        return self._model_name

    @model_name.setter
    def model_name(self, value: str | None) -> None:
        self._model_name = value
        self._sync_calculator_manager(model_name=value, reset_model_info=True)

    @property
    def model_path(self) -> str | None:
        return self._model_path

    @model_path.setter
    def model_path(self, value: str | None) -> None:
        self._model_path = value
        self._sync_calculator_manager(model_path=value, reset_model_info=True)

    @property
    def device(self) -> str:
        return self._device

    @device.setter
    def device(self, value: str | None) -> None:
        resolved = resolve_backend_device(self._backend, value)
        self._requested_device = value
        self._device = resolved
        self._sync_calculator_manager(device=resolved, reset_model_info=True)

    @property
    def default_charge(self) -> int:
        return self._default_charge

    @default_charge.setter
    def default_charge(self, value: int) -> None:
        self._default_charge = value
        self._sync_calculator_manager(default_charge=value, reset_warnings=True)

    @property
    def default_spin(self) -> int:
        return self._default_spin

    @default_spin.setter
    def default_spin(self, value: int) -> None:
        self._default_spin = value
        self._sync_calculator_manager(default_spin=value, reset_warnings=True)

    @property
    def task_name(self) -> str | None:
        return self._task_name

    @task_name.setter
    def task_name(self, value: str | None) -> None:
        self._task_name = value
        self._sync_calculator_manager(task_name=value, reset_model_info=True, reset_warnings=True)

    @property
    def dftd3_functional(self) -> str | None:
        return self._dftd3_functional

    @dftd3_functional.setter
    def dftd3_functional(self, value: str | None) -> None:
        self._dftd3_functional = value
        self._sync_calculator_manager(dftd3_functional=value, reset_model_info=True)

    @property
    def verbose(self) -> int:
        return self._verbose

    @verbose.setter
    def verbose(self, value: int) -> None:
        self._verbose = value
        cm = getattr(self, "calculator_manager", None)
        if cm is not None:
            cm.verbose = value

    # --- Calculator & Constraints Management ---

    @property
    def constraints(self) -> str | list[Any] | None:
        """Active constraint specification configured on this Explorer."""
        return self.constraint_manager.constraints_spec

    @constraints.setter
    def constraints(self, value: str | list[Any] | None) -> None:
        self.constraint_manager.constraints_spec = value
        for atoms in self.atoms_list:
            self.constraint_manager.apply_constraints(atoms)

    def _get_effective_optimizer(self) -> str:
        """Get effective optimizer name after applying defaults."""
        if self.local_optimizer_name != "default":
            return self.local_optimizer_name
        if self.target == "ts":
            return "rfo"
        return "lbfgs"

    def _needs_hessian(
        self,
        *,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        local_optimizer_name: str | None = None,
        require_ts: bool | None = None,
        stationary_point_target: str | None = None,
    ) -> bool:
        """Decide whether the calculator should load Hessian-capable settings."""
        cleanup = self.cleanup_frequencies if cleanup_frequencies is None else cleanup_frequencies
        if stationary_point_target is not None:
            target = stationary_point_target
        elif require_ts is not None:
            target = "ts" if require_ts else "minima"
        else:
            target = self.target or "minima"
        opt_raw = (
            self.local_optimizer_name if local_optimizer_name is None else local_optimizer_name
        )
        opt_norm = (opt_raw or "default").strip().lower()
        effective_optimizer = (
            ("rfo" if target == "ts" else "lbfgs") if opt_norm == "default" else opt_norm
        )
        return compute_needs_hessian(
            target=target,
            local_optimizer=effective_optimizer,
            calculate_frequencies=calculate_frequencies,
            cleanup_frequencies=cleanup,
            force_finite_diff_hessian=self.force_finite_diff_hessian,
        )

    def _create_and_attach_calculator(
        self,
        atoms: Atoms,
        *,
        needs_hessian: bool = False,
    ) -> Any:
        """Create and attach calculator to atoms."""
        return self.calculator_manager.create_and_attach_calculator(
            atoms,
            needs_hessian=needs_hessian,
        )

    def _apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply constraints to atoms."""
        return self.constraint_manager.apply_constraints(atoms)

    # --- Strategy Management ---

    def _ensure_strategies_registered(self) -> None:
        if not REGISTRY._strategies:
            import famex.strategies  # noqa: F401

    def list_strategies(self, kind: str | None = None) -> dict[str, dict[str, str]]:
        """List the registered strategies.

        Parameters
        ----------
        kind : {"minima", "ts", "path"}, optional
            Only list strategies for this target.

        Returns
        -------
        dict[str, dict[str, str]]
            For each strategy name and alias, its ``type`` (``local`` or
            ``multi-structure``) and ``description``.

        """
        self._ensure_strategies_registered()
        out: dict[str, dict[str, str]] = {}
        for name, metadata in REGISTRY.list_strategies(target=kind).items():
            entry = {
                "type": ("multi-structure" if metadata.requires_multiple_structures else "local"),
                "description": metadata.description,
            }
            out[name] = entry
            for alias in metadata.aliases:
                out[alias] = entry.copy()
        return out

    # --- Execution ---

    def _resolve_strategy_name(self) -> str:
        self._ensure_strategies_registered()
        if self.target and self.strategy:
            candidate = f"{self.target}:{self.strategy}"
            if candidate not in REGISTRY._strategies and self.strategy in REGISTRY._strategies:
                aliased_cls = REGISTRY._strategies[self.strategy]
                if aliased_cls.metadata.target == self.target:
                    return aliased_cls.metadata.name
            return candidate
        if self.target or self.strategy:
            msg = (
                f"Incomplete strategy selection: target={self.target!r}, strategy={self.strategy!r}"
            )
            raise ValueError(msg)
        return "minima:local"

    def explain_run(self) -> dict[str, str | bool | int | None]:
        """Describe the strategy and optimizer a run would use, without running.

        Returns
        -------
        dict[str, str | bool | int | None]
            Target, strategy, runner class, whether the selection is ``valid``,
            and a short description. Used by ``--dry-run``.

        Raises
        ------
        StrategyNotFoundError
            If the configured target/strategy is not registered.
        """
        strategy_name = self._resolve_strategy_name()
        strategy_class = REGISTRY.get(strategy_name)
        metadata = strategy_class.metadata
        effective_optimizer = self._get_effective_optimizer()

        valid = True
        invalid_reasons: list[str] = []
        if metadata.target == "ts" and self.backend.lower() in FORBIDDEN_BACKENDS_FOR_TS:
            valid = False
            invalid_reasons.append(f"Backend '{self.backend}' is not supported for target='ts'")
        if metadata.target == "ts" and effective_optimizer in FORBIDDEN_OPTIMIZERS_FOR_TS:
            valid = False
            invalid_reasons.append(
                f"Optimizer '{effective_optimizer}' is not supported for target='ts'"
            )
        if (
            metadata.target == "minima" or metadata.name == "path:irc"
        ) and effective_optimizer in RFO_OPTIMIZER_ALIASES:
            valid = False
            scope = "strategy='irc'" if metadata.name == "path:irc" else "target='minima'"
            invalid_reasons.append(
                f"Optimizer '{effective_optimizer}' is a TS saddle optimizer "
                f"and is not supported for {scope}"
            )

        if invalid_reasons:
            notes = "; ".join(invalid_reasons)
        elif metadata.name == "path:interpolate":
            notes = "Path interpolation only (no local optimizer)"
        elif metadata.name in {"path:neb", "path:cineb"}:
            notes = "Will use Band FIRE path optimizer"
        else:
            notes = f"Will use {effective_optimizer} optimizer"

        return {
            "target": metadata.target,
            "strategy": metadata.strategy,
            "strategy_key": strategy_name,
            "runner": strategy_class.__name__,
            "valid": valid,
            "strategy_type": (
                "multi-structure" if metadata.requires_multiple_structures else "local"
            ),
            "description": metadata.description,
            "notes": notes,
        }

    def run(
        self,
        runner: Callable[..., Any] | None = None,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        record_history: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute a registered or user-supplied runner.

        This method is the main entry point for running optimization tasks. It uses
        the new strategy registry to find and execute the appropriate strategy.

        Parameters
        ----------
        runner : callable, optional
            Optional callable to execute directly, bypassing strategy selection.
        calculate_frequencies : bool, default False
            Whether to perform frequency analysis after optimization.
        cleanup_frequencies : bool, optional
            Whether to run post-optimization Hessian-based frequency cleanup.
            Defaults to the Explorer's ``cleanup_frequencies`` setting.
        record_history : bool, default False
            When True, strategies keep optimizer steps and search paths on the
            result (``optimization_trajectory``, ``search_path``). This does not
            write files; use :func:`famex.io.run_output.write_run_outputs`.
        **kwargs
            Additional keyword arguments forwarded to the strategy runner.

        Returns
        -------
        dict[str, Any]
            Standardized result dictionary containing:

            - ``optimized_atoms``: Optimized structure(s) (Atoms or list[Atoms])
            - ``strategy``: Strategy name used (str)
            - ``converged``: Whether optimization converged (bool)
            - ``steps_taken``: Number of optimization steps (int)
            - ``frequency_analysis``: Frequency analysis results (dict, optional)
            - ``is_minimum`` / ``is_ts``: Validation results (bool, optional)
            - ``free_energy_correction``: Free energy correction in eV (float, optional)
            - Additional strategy-specific metadata

        Examples
        --------
        >>> # Minima optimization
        >>> explorer = Explorer(atoms, target="minima", strategy="local")
        >>> result = explorer.run()

        >>> # Path optimization with NEB
        >>> explorer = Explorer(atoms, target="path", strategy="neb")
        >>> result = explorer.run(npoints=7, fmax=0.05)

        >>> # Transition state optimization
        >>> explorer = Explorer(atoms, target="ts", strategy="local")
        >>> result = explorer.run(fmax=0.01)

        """
        if self._profile_enabled:
            if self.profiler is None or self.profiler.has_recorded_activity():
                self.profiler = PerformanceProfiler()

        if record_history:
            kwargs["record_history"] = True

        if runner is not None:
            call_kwargs = dict(kwargs)
            call_kwargs.setdefault("explorer", self)
            call_kwargs.setdefault("local_optimizer_name", self._get_effective_optimizer())
            call_kwargs.setdefault("verbose", self.verbose)
            call_kwargs.setdefault("calculate_frequencies", calculate_frequencies)
            if cleanup_frequencies is not None:
                call_kwargs["cleanup_frequencies"] = cleanup_frequencies
            else:
                call_kwargs.setdefault("cleanup_frequencies", self.cleanup_frequencies)
            if self.profiler is not None:
                self.profiler.snapshot_memory()
                with self.profiler.profile_section("custom_runner"):
                    result = runner(self.atoms_list, **call_kwargs)
                self.profiler.snapshot_memory()
            else:
                result = runner(self.atoms_list, **call_kwargs)
            if isinstance(result, dict):
                if self.profiler is not None and "performance" not in result:
                    result["performance"] = self.profiler.get_summary()
                return result
            custom_result: dict[str, Any] = {"optimized_atoms": result, "strategy": "custom"}
            if self.profiler is not None:
                custom_result["performance"] = self.profiler.get_summary()
            return custom_result

        strategy_name = self._resolve_strategy_name()

        strategy_class = REGISTRY.get(strategy_name)

        strategy_instance = strategy_class(explorer=self, profiler=self.profiler)
        kwargs.setdefault("local_optimizer_name", self._get_effective_optimizer())
        kwargs.setdefault("verbose", self.verbose)
        kwargs.setdefault("calculate_frequencies", calculate_frequencies)
        if cleanup_frequencies is not None:
            kwargs["cleanup_frequencies"] = cleanup_frequencies
        else:
            kwargs.setdefault("cleanup_frequencies", self.cleanup_frequencies)
        return strategy_instance.run(self.atoms_list, **kwargs)

    @staticmethod
    def _coerce_single_loaded_atoms(
        geom: Atoms | Sequence[Atoms],
        *,
        source_label: str,
        warn_multi_frame: bool = True,
    ) -> Atoms:
        if not isinstance(geom, Atoms):
            if not geom:
                raise ValueError(f"Loaded geometry from '{source_label}' is empty")
            if warn_multi_frame and len(geom) > 1:
                logger.warning(
                    "%s received %d frames; using the last frame only",
                    source_label,
                    len(geom),
                )
            atoms_result: Atoms = geom[-1]
        else:
            atoms_result = geom
        if len(atoms_result) == 0:
            raise ValueError(f"Loaded structure from '{source_label}' has no atoms")
        return atoms_result

    @classmethod
    def _from_geometry(
        cls,
        geom: Atoms | Geometry,
        *,
        backend: str = BACKEND_UMA,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        verbose: int = 1,
        profile: bool = False,
        **kwargs: Any,
    ) -> Explorer:
        return cls(
            atoms=geom,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=default_charge,
            default_spin=default_spin,
            verbose=verbose,
            profile=profile,
            **kwargs,
        )

    @classmethod
    def from_file(
        cls,
        filename: str | Path,
        backend: str = BACKEND_UMA,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        verbose: int = 1,
        profile: bool = False,
        **kwargs: Any,
    ) -> Explorer:
        """Create Explorer instance from a geometry file.

        This is a convenience method that loads a molecular structure from a file
        and creates an Explorer instance ready for optimization. For multi-frame
        files, the last frame (``geom[-1]``) is selected with a warning.

        Parameters
        ----------
        filename : str or Path
            Path to geometry file. Supported formats:

            - ``.xyz``: Extended XYZ format
            - ``.cif``: Crystallographic Information File
            - ``.pdb``: Protein Data Bank format
            - ``.vasp``: VASP POSCAR format
            - ``.json``: ASE JSON format
        backend : str, default "uma"
            Calculator backend to use (see :class:`Explorer` for options).
        model_name : str, optional
            Specific model name to use.
        model_path : str, optional
            Path to local model file.
        device : str, optional
            Device for computations ("cpu" or "cuda").
        default_charge : int, default 0
            Default charge for the system.
        default_spin : int, default 1
            Default spin multiplicity for the system.
        verbose : int, default 1
            Verbosity level for the Explorer.
        profile : bool, default False
            Record timing information.
        **kwargs : Any
            Additional arguments passed to Explorer constructor.

        Returns
        -------
        Explorer
            New Explorer instance with loaded geometry ready for optimization.

        Raises
        ------
        FileNotFoundError
            If the specified file does not exist.
        ValueError
            If the file format is not supported or file is corrupted.

        Examples
        --------
        >>> # Load from XYZ file
        >>> explorer = Explorer.from_file("molecule.xyz", backend="aimnet2", target="minima")
        >>> result = explorer.run()

        >>> # Load with custom settings
        >>> explorer = Explorer.from_file(
        ...     "structure.cif",
        ...     backend="mace",
        ...     device="cuda",
        ...     default_charge=1
        ... )

        """
        geom = read_geometry(str(filename))
        single_geom = cls._coerce_single_loaded_atoms(
            geom,
            source_label=f"Explorer.from_file({filename})",
            warn_multi_frame=True,
        )
        return cls._from_geometry(
            single_geom,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=default_charge,
            default_spin=default_spin,
            verbose=verbose,
            profile=profile,
            **kwargs,
        )

    @classmethod
    def from_smiles(
        cls,
        smiles: str,
        backend: str = BACKEND_UMA,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        verbose: int = 1,
        profile: bool = False,
        *,
        seed: int = 0,
        add_h: bool = True,
        embedder: str = DEFAULT_EMBEDDER,
        **kwargs: Any,
    ) -> Explorer:
        """Create an Explorer from a SMILES string.

        The string is embedded before the Explorer is built. ``embedder``
        selects ``pysmiles`` (``pip install famex[smiles]``) or ``rdkit``
        (``pip install famex[rdkit]``). Charge and spin written on the
        embedded geometry override ``default_charge`` and ``default_spin``.

        Parameters
        ----------
        smiles : str
            OpenSMILES string.
        backend : str, default "uma"
            Calculator backend to use (see :class:`Explorer` for options).
        model_name : str, optional
            Specific model name to use.
        model_path : str, optional
            Path to local model file.
        device : str, optional
            Device for computations ("cpu" or "cuda").
        default_charge : int, default 0
            Default charge for the system.
        default_spin : int, default 1
            Default spin multiplicity for the system.
        verbose : int, default 1
            Verbosity level for the Explorer.
        profile : bool, default False
            Record timing information.
        seed : int, default 0
            Seed for distance sampling.
        add_h : bool, default True
            Add implicit hydrogens before embedding.
        embedder : {"pysmiles", "rdkit"}, default "pysmiles"
            Distance geometry via pysmiles, or RDKit ETKDGv3.
        **kwargs
            Passed to :class:`Explorer`, including ``target`` and ``strategy``.

        Returns
        -------
        Explorer
            New Explorer instance with the embedded geometry.

        """
        geom = Geometry.from_smiles(smiles, seed=seed, add_h=add_h, embedder=embedder)
        return cls._from_geometry(
            geom,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=default_charge,
            default_spin=default_spin,
            verbose=verbose,
            profile=profile,
            **kwargs,
        )

    @classmethod
    def from_reaction(
        cls,
        reactants: str | Sequence[str],
        products: str | Sequence[str] | None = None,
        backend: str = BACKEND_UMA,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int | None = None,
        default_spin: int | None = None,
        verbose: int = 1,
        profile: bool = False,
        *,
        embedder: str = DEFAULT_EMBEDDER,
        remap: bool = False,
        **kwargs: Any,
    ) -> Explorer:
        """Create an Explorer from reactant/product fragments or reaction SMILES.

        ``products`` is optional when ``reactants`` is a reaction SMILES with
        ``>>``. When ``default_charge`` or ``default_spin`` is omitted
        (``None``), multi-fragment formal charges and spins are summed across
        fragments automatically; passing an explicit value overrides them.
        Prepared 3D single-complex endpoints preserve their input atom order by
        default unless ``remap=True`` is passed. Remaining keyword arguments go
        to :class:`Explorer`.
        """
        reactant_tokens = (reactants,) if isinstance(reactants, str) else tuple(reactants)
        if products is None:
            product_tokens: tuple[str, ...] | None = None
        elif isinstance(products, str):
            product_tokens = (products,)
        else:
            product_tokens = tuple(products)
        atoms_list = load_reaction_endpoints(
            reactant_tokens,
            product_tokens,
            embedder=embedder,
            charge=default_charge,
            spin=default_spin,
            overwrite_charge=default_charge is not None,
            overwrite_spin=default_spin is not None,
            remap=remap,
        )
        return cls(
            atoms=atoms_list,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=DEFAULT_CHARGE if default_charge is None else default_charge,
            default_spin=DEFAULT_MULTIPLICITY if default_spin is None else default_spin,
            verbose=verbose,
            profile=profile,
            **kwargs,
        )

    @classmethod
    def from_pubchem(
        cls,
        query: str,
        backend: str = BACKEND_UMA,
        model_name: str | None = None,
        model_path: str | None = None,
        device: str | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        verbose: int = 1,
        profile: bool = False,
        *,
        embedder: str = DEFAULT_EMBEDDER,
        **kwargs: Any,
    ) -> Explorer:
        """Create an Explorer from a PubChem compound name or CID.

        A computed 3D conformer is used when PubChem has one. Otherwise the
        deposited SMILES is embedded with ``embedder``. Charge and spin on the
        downloaded geometry override ``default_charge`` and ``default_spin``.

        Parameters
        ----------
        query : str
            Compound name, CID, or a ``pubchem:`` / ``cid:`` prefixed form.
        backend : str, default "uma"
            Calculator backend to use (see :class:`Explorer` for options).
        model_name : str, optional
            Specific model name to use.
        model_path : str, optional
            Path to local model file.
        device : str, optional
            Device for computations ("cpu" or "cuda").
        default_charge : int, default 0
            Default charge for the system.
        default_spin : int, default 1
            Default spin multiplicity for the system.
        verbose : int, default 1
            Verbosity level for the Explorer.
        profile : bool, default False
            Record timing information.
        embedder : {"pysmiles", "rdkit"}, default "pysmiles"
            Used when PubChem has no 3D conformer.
        **kwargs
            Passed to :class:`Explorer`, including ``target`` and ``strategy``.

        Returns
        -------
        Explorer
            New Explorer instance with the downloaded geometry.

        """
        geom = Geometry.from_pubchem(query, embedder=embedder)
        return cls._from_geometry(
            geom,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=default_charge,
            default_spin=default_spin,
            verbose=verbose,
            profile=profile,
            **kwargs,
        )

    def load_structure(self, filename_or_geom: str | Path | Atoms) -> Atoms:
        """Replace the Explorer's structure with one from a file or an Atoms object.

        Parameters
        ----------
        filename_or_geom : str, Path or Atoms
            Geometry file (last frame is used) or structure.

        Returns
        -------
        Atoms
            The loaded structure.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the file cannot be read or holds no atoms.
        TypeError
            If the argument is not a path or an Atoms object.

        """
        if isinstance(filename_or_geom, str | Path):
            file_path = Path(filename_or_geom)
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            try:
                geom: Atoms | list[Atoms] = read_geometry(str(filename_or_geom))  # type: ignore[assignment]
            except (OSError, ValueError, RuntimeError, IndexError) as e:
                raise ValueError(f"Failed to load geometry from {file_path}: {e}") from e
        elif isinstance(filename_or_geom, Atoms):
            geom = filename_or_geom
        else:
            raise TypeError(f"Expected str, Path, or Atoms, got {type(filename_or_geom).__name__}")

        atoms_result = self._coerce_single_loaded_atoms(
            geom,
            source_label=f"Explorer.load_structure({filename_or_geom})",
            warn_multi_frame=True,
        )
        if self._symmetry_policy.enabled and self._symmetry_policy.point_group is not None:
            atoms_result = self._clone_input_atoms(atoms_result)
        self.atoms_list = [atoms_result]
        self.molecular_symmetry = MolecularSymmetry(
            self._symmetry_policy,
            atoms_list=self.atoms_list,
            is_path=is_path_workflow(target=self.target, strategy=self.strategy),
        )
        self.calculator_manager.molecular_symmetry = self.molecular_symmetry
        self.calculator_manager.reset_structure_warnings()
        return atoms_result

    def save_structure(
        self,
        atoms: Atoms,
        output_file: str | Path,
        format: str | None = None,
    ) -> None:
        """Save structure to file.

        Parameters
        ----------
        atoms : Atoms
            Structure to save
        output_file : str or Path
            Output file path
        format : str, optional
            File format (inferred from extension if None)

        """
        write_atoms_safely(atoms, output_file, format)

    def save_trajectory(
        self,
        atoms_list: list[Atoms],
        output_file: str | Path,
        format: str | None = None,
    ) -> None:
        """Save multiple structures (trajectory) to file.

        This method is particularly useful for saving complete reaction pathways
        from NEB or CI-NEB calculations, which return multiple images along
        the reaction coordinate.

        Parameters
        ----------
        atoms_list : list[Atoms]
            List of structures to save as trajectory
        output_file : str or Path
            Output file path
        format : str, optional
            File format (inferred from extension if None)

        Examples
        --------
        >>> explorer = Explorer(atoms=[reactant, product], target="path")
        >>> result = explorer.run(npoints=7)
        >>> explorer.save_trajectory(result["trajectory"], "reaction_path.xyz")

        """
        write_trajectory_safely(atoms_list, output_file, format)

    def save_vibrational_modes(
        self,
        frequency_result: dict[str, Any],
        output_dir: str | Path,
        atoms: Atoms | None = None,
        *,
        which: str = "all",
        mode_indices: list[int] | None = None,
        amplitude: float = DEFAULT_MODE_AMPLITUDE,
        nframes: int = DEFAULT_MODE_FRAMES,
    ) -> list[str]:
        """Write one multi-frame XYZ animation per selected vibrational mode.

        Parameters
        ----------
        frequency_result : dict
            Result of :meth:`calculate_frequencies`.
        output_dir : str or Path
            Directory that receives one XYZ file per mode.
        atoms : Atoms, optional
            Equilibrium structure. Uses the initial loaded structure
            (``self.atoms_list[0]``) when omitted — pass
            ``result["optimized_atoms"]`` to animate modes around an optimized
            geometry.
        which : {"all", "imaginary"}
            Modes to write when ``mode_indices`` is omitted.
        mode_indices : list of int, optional
            Vibrational-mode columns. Overrides ``which``.
        amplitude : float
            Largest atomic displacement along each mode, in Å.
        nframes : int
            Frames in one oscillation.

        Returns
        -------
        list of str
            Paths written, in mode order.

        """
        if atoms is None:
            if not self.atoms_list:
                msg = "No structure available for vibrational mode export"
                raise RuntimeError(msg)
            atoms = self.atoms_list[0]
        return write_vibrational_modes(
            atoms,
            frequency_result,
            output_dir,
            which=which,
            mode_indices=mode_indices,
            amplitude=amplitude,
            nframes=nframes,
        )

    # --- Analysis Methods ---

    def calculate_frequencies(
        self,
        atoms: Atoms | None = None,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        method: str = "auto",
        temperature: float = STANDARD_TEMPERATURE_K,
        save_hessian: bool = True,
        indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Calculate vibrational frequencies and thermodynamic properties.

        Parameters
        ----------
        atoms : Atoms, optional
            Structure to analyze. Uses the initial loaded structure
            (``self.atoms_list[0]``) when omitted — pass
            ``result["optimized_atoms"]`` to analyze an optimized geometry.
        delta : float, default DEFAULT_FD_HESSIAN_DELTA
            Finite-difference step size in Å for the Hessian.
        method : str, default "auto"
            Hessian method passed to
            :meth:`~famex.analysis.frequency.FrequencyAnalysis.calculate_hessian`
            (``auto``, ``autoselect``, ``direct``, ``direct_frequencies``,
            ``batch`` or ``finite_differences``). With
            ``force_finite_diff_hessian=True``, ``auto`` becomes
            ``finite_differences``.
        temperature : float, default 298.15
            Temperature in K for thermodynamic properties.
        save_hessian : bool, default True
            Whether to include the Hessian matrix in the results.
        indices : list[int], optional
            Atom indices to include in the calculation (all if None).

        Returns
        -------
        dict[str, Any]
            Dictionary containing:

            - ``frequencies``: Vibrational frequencies in cm⁻¹ (list[float])
            - ``all_frequencies``: All frequencies including trans/rot modes (list[float])
            - ``normal_modes``: Vibrational normal mode vectors, one column per mode
              (nested list)
            - ``zero_point_energy``: Zero-point energy in eV (float)
            - ``thermodynamic_properties``: Thermodynamic data (dict[str, Any])
            - ``ts_analysis``: Transition state analysis (dict[str, Any])
            - ``minima_analysis``: Minima analysis (dict[str, Any])
            - ``is_ts``: Whether structure is a transition state (bool)
            - ``is_minimum``: Whether structure is a minimum (bool)
            - ``method_used``: Hessian calculation method (str)
            - ``delta``: Finite difference step size (float)
            - ``temperature``: Temperature for thermodynamic properties (float)
            - ``n_atoms``: Number of atoms (int)
            - ``indices``: Atom indices included (list[int])
            - ``hessian``: Hessian matrix in eV/Å² as a nested list (only when
              ``save_hessian=True``)

        """
        from famex.analysis.frequency import FrequencyAnalysis
        from famex.core.charge_spin import extract_charge_spin_from_atoms

        explicit_atoms = atoms is not None
        if atoms is None:
            if not self.atoms_list:
                msg = "No structure available for frequency calculation"
                raise RuntimeError(msg)
            atoms = self.atoms_list[0]

        if getattr(atoms, "calc", None) is None:
            self._create_and_attach_calculator(atoms, needs_hessian=True)

        freq_analysis = FrequencyAnalysis(
            atoms=atoms,
            calculator=atoms.calc,
            delta=delta,
            indices=indices,
            verbose=self.verbose,
            respect_constraints=True,
        )
        method = method.strip().lower()
        if self.force_finite_diff_hessian and method in {"auto", "autoselect"}:
            method = "finite_differences"
        hessian = freq_analysis.calculate_hessian(method=method)
        frequencies, _ = freq_analysis.diagonalize_hessian()
        vib_frequencies = freq_analysis.get_frequencies()
        vib_normal_modes = freq_analysis.get_normal_modes()
        if explicit_atoms and (not self.atoms_list or atoms is not self.atoms_list[0]):
            sym = MolecularSymmetry(
                self._symmetry_policy,
                atoms_list=[atoms],
                is_path=False,
            )
        else:
            sym = self.molecular_symmetry
        _charge, multiplicity = extract_charge_spin_from_atoms(
            atoms,
            default_charge=self.default_charge,
            default_spin=self.default_spin,
        )
        thermo_multiplicity = max(1, int(multiplicity))
        if self._symmetry_policy.point_group is not None and sym.active:
            thermo_symmetry_number: int | None = sym.symmetry_number
            thermo_point_group: str | None = sym.resolved_point_group
        else:
            thermo_symmetry_number = None
            thermo_point_group = None
        thermo = freq_analysis.get_thermodynamic_properties(
            temperature,
            symmetry_number=thermo_symmetry_number,
            point_group=thermo_point_group,
            multiplicity=thermo_multiplicity,
        )
        ts_analysis = freq_analysis.is_transition_state()
        minima_analysis = freq_analysis.is_minima()

        results = {
            "frequencies": vib_frequencies.tolist(),
            "all_frequencies": frequencies.tolist(),
            "normal_modes": vib_normal_modes.tolist(),
            "zero_point_energy": freq_analysis.get_zero_point_energy(),
            "thermodynamic_properties": thermo,
            "ts_analysis": ts_analysis,
            "minima_analysis": minima_analysis,
            "is_ts": ts_analysis["is_transition_state"],
            "is_minimum": minima_analysis["is_minimum"],
            "method_used": method,
            "delta": delta,
            "temperature": temperature,
            "n_atoms": len(atoms),
            "indices": list(freq_analysis.indices),
        }
        if save_hessian:
            if hessian is None:
                raise RuntimeError("Cannot save Hessian: method did not produce a Hessian matrix")
            results["hessian"] = hessian.tolist()

        return results


__all__ = ["Explorer"]

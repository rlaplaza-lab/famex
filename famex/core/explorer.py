"""Core Explorer class for FAMEX molecular geometry optimization."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ase import Atoms

from famex.analysis.physics_constants import (
    DEFAULT_FD_HESSIAN_DELTA,
    DEFAULT_SYMMETRY_TOLERANCE,
    DEFAULT_THERMO_SYMMETRY_TOLERANCE,
    STANDARD_TEMPERATURE_K,
)
from famex.backends.constants import (
    ALL_BACKENDS,
    BACKEND_UMA,
    DEFAULT_EMBEDDER,
    FORBIDDEN_BACKENDS_FOR_TS,
    normalize_backend_name,
)
from famex.constraints import (
    has_nonlinear_holonomic_constraints,
    is_nonlinear_holonomic_constraint,
)
from famex.core.calculator_manager import CalculatorManager
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    copy_atoms_preserving_charge_spin,
    extract_charge_spin_from_atoms,
    validate_atoms_info_charge_spin,
)
from famex.core.constraint_manager import ConstraintManager
from famex.core.file_io import write_atoms_safely, write_trajectory_safely
from famex.core.registry import REGISTRY
from famex.io.geometry import coerce_single_atoms, read_geometry
from famex.optimizers.constants import (
    CANONICAL_LOCAL_OPTIMIZERS,
    DEFAULT_MODE_AMPLITUDE,
    DEFAULT_MODE_FRAMES,
    FORBIDDEN_OPTIMIZERS_FOR_MINIMA,
    FORBIDDEN_OPTIMIZERS_FOR_TS,
    HESSIAN_OPTIMIZERS,
    SADDLE_DENSE_HESSIAN_OPTIMIZERS,
    TRUST_MINIMA_HESSIAN_OPTIMIZERS,
    canonicalize_optimizer_name,
    is_sella_analytical_optimizer,
)
from famex.utils.device import resolve_backend_device
from famex.utils.hessian_ops import rigid_tr_dof
from famex.utils.logging import get_famex_logger, setup_famex_logging
from famex.utils.profiler import PerformanceProfiler
from famex.utils.validation import (
    optional_int,
    require_compatible_structures,
    require_int_at_least,
    require_non_empty_molecular_atoms,
    require_positive_float,
)

if TYPE_CHECKING:
    import numpy as np

    from famex.analysis.symmetry import MolecularSymmetry

logger = get_famex_logger(__name__)

_NO_LOCAL_OPT_NOTES: dict[str, str] = {
    "path:interpolate": "Path interpolation only (no local optimizer)",
    "path:neb": "Will use Band FIRE path optimizer",
    "path:cineb": "Will use Band FIRE path optimizer",
    "minima:global": "Will run global conformer search (batched MLIP funnel)",
    "minima:dock": "Will run differentiable SE(3) MLIP rigid docking",
}


def _spec_has_nonlinear_holonomic(constraints_spec: Any) -> bool:
    if isinstance(constraints_spec, str):
        return "fixinternals_" in constraints_spec.lower()
    if not isinstance(constraints_spec, Sequence):
        return False
    return any(
        "fixinternals_" in item.lower()
        if isinstance(item, str)
        else is_nonlinear_holonomic_constraint(item)
        for item in constraints_spec
    )


def _extract_embed_kwargs(
    kwargs: dict[str, Any], embedder: str, embed_config: Any
) -> dict[str, Any]:
    from famex.embed.api import extract_mlip_embed_kwargs

    return extract_mlip_embed_kwargs(kwargs, embedder=embedder, embed_config=embed_config)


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
    opt = canonicalize_optimizer_name(local_optimizer, target=target_norm)
    if force_finite_diff_hessian:
        return target_norm in {"ts", "minima"} and is_sella_analytical_optimizer(opt)
    if calculate_frequencies or cleanup_frequencies:
        return True
    if target_norm == "ts" and opt in SADDLE_DENSE_HESSIAN_OPTIMIZERS:
        return True
    return target_norm == "minima" and (
        opt in TRUST_MINIMA_HESSIAN_OPTIMIZERS or is_sella_analytical_optimizer(opt)
    )


class _ManagedCalcConfig:
    """Descriptor forwarding an Explorer config field to ``self.calculator_manager``."""

    def __init__(
        self,
        attr: str,
        *,
        reset_model_info: bool = False,
        reset_warnings: bool = False,
    ) -> None:
        self.attr = attr
        self.reset_model_info = reset_model_info
        self.reset_warnings = reset_warnings

    def __get__(self, obj: Explorer | None, _objtype: Any = None) -> Any:
        return self if obj is None else getattr(obj.calculator_manager, self.attr)

    def __set__(self, obj: Explorer, value: Any) -> None:
        obj._sync_calculator_manager(
            reset_model_info=self.reset_model_info,
            reset_warnings=self.reset_warnings,
            **{self.attr: value},
        )


class Explorer:
    """High-level entry point for FAMEX molecular geometry optimization, TS search, and paths.

    Dispatches by ``(target, strategy)`` where ``target`` is ``minima`` / ``ts`` / ``path``
    and ``strategy`` is ``local``, ``global``, ``dock``, ``neb``, ``cineb``, ``interpolate``,
    ``growing_string``, ``dhs``, or ``irc``.
    """

    model_name: Any = _ManagedCalcConfig("model_name", reset_model_info=True)
    model_path: Any = _ManagedCalcConfig("model_path", reset_model_info=True)
    default_charge: Any = _ManagedCalcConfig("default_charge", reset_warnings=True)
    default_spin: Any = _ManagedCalcConfig("default_spin", reset_warnings=True)
    task_name: Any = _ManagedCalcConfig("task_name", reset_model_info=True, reset_warnings=True)
    dftd3_functional: Any = _ManagedCalcConfig("dftd3_functional", reset_model_info=True)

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
        constraints: str | list[Any] | None = None,
        initial_hessian: np.ndarray | None = None,
        verbose: int = 1,
        profile: bool = False,
        force_finite_diff_hessian: bool = False,
        cleanup_frequencies: bool = False,
        task_name: str | None = None,
        dftd3_functional: str | None = None,
        symmetry: bool = True,
        point_group: str | None = None,
        symmetry_tolerance: float | None = None,
        dock_mode: str = "geometric",
        dock_config: Any = None,
    ) -> None:
        if isinstance(atoms, (str, bytes, Path)):
            raise TypeError(
                f"Explorer expects an Atoms object or sequence of Atoms, got {type(atoms).__name__}. "
                "Use Explorer.from_file() to load a structure from a path."
            )
        self.atoms_list: list[Atoms] = [atoms] if isinstance(atoms, Atoms) else list(atoms)
        for struct in self.atoms_list:
            require_non_empty_molecular_atoms(struct, "Explorer")
        if len(self.atoms_list) > 1:
            require_compatible_structures(
                self.atoms_list, [f"structure {i}" for i in range(len(self.atoms_list))]
            )

        self._requested_device: str | None = device
        self._backend = backend.strip()
        self._verbose = require_int_at_least("verbose", verbose, 0)
        setup_famex_logging(verbosity=self._verbose)

        self.local_optimizer_name = (local_optimizer or "default").strip().lower()
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.strategy = (strategy or "").strip().lower()
        self.target = (target or "").strip().lower()
        self.ts_kwargs = dict(ts_kwargs or {})
        self.force_finite_diff_hessian = force_finite_diff_hessian
        self.cleanup_frequencies = cleanup_frequencies
        self.initial_hessian = initial_hessian

        from famex.io.reaction_align import normalize_dock_mode

        self.dock_mode = normalize_dock_mode(dock_mode)
        self.dock_config = dock_config

        from famex.analysis.symmetry import MolecularSymmetryPolicy, is_path_workflow

        pes_sym_tol = (
            DEFAULT_SYMMETRY_TOLERANCE
            if symmetry_tolerance is None
            else require_positive_float("symmetry_tolerance", symmetry_tolerance)
        )
        self._thermo_symmetry_tolerance = (
            DEFAULT_THERMO_SYMMETRY_TOLERANCE if symmetry_tolerance is None else pes_sym_tol
        )
        self._symmetry_policy = MolecularSymmetryPolicy(
            enabled=symmetry, point_group=point_group, primary=pes_sym_tol
        )
        self.atoms_list, self.molecular_symmetry = self._build_symmetry(
            self.atoms_list,
            is_path=is_path_workflow(target=self.target, strategy=self.strategy),
        )

        self.calculator_manager = CalculatorManager(
            backend=self._backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=default_charge,
            default_spin=default_spin,
            verbose=verbose,
            task_name=task_name,
            dftd3_functional=dftd3_functional,
            molecular_symmetry=self.molecular_symmetry,
        )
        self._device = self.calculator_manager.device
        self._profile_enabled = bool(profile)
        self.profiler: PerformanceProfiler | None = (
            PerformanceProfiler(device=self._device) if self._profile_enabled else None
        )
        self.constraint_manager = ConstraintManager(constraints_spec=constraints)

    def _build_symmetry(
        self,
        atoms_list: list[Atoms],
        *,
        is_path: bool,
        always_clone: bool = False,
    ) -> tuple[list[Atoms], MolecularSymmetry]:
        from famex.analysis.symmetry import MolecularSymmetry

        if always_clone or (
            self._symmetry_policy.enabled and self._symmetry_policy.point_group is not None
        ):
            atoms_list = [copy_atoms_preserving_charge_spin(a, copy_calc=True) for a in atoms_list]
        return atoms_list, MolecularSymmetry(
            self._symmetry_policy, atoms_list=atoms_list, is_path=is_path
        )

    # --- Synchronized Configuration Properties ---

    def _sync_calculator_manager(
        self,
        *,
        reset_model_info: bool = False,
        reset_warnings: bool = False,
        **updates: Any,
    ) -> None:
        cm = self.calculator_manager
        for key, val in updates.items():
            setattr(cm, key, val)
        if reset_model_info:
            cm._model_info_printed = False
        if reset_warnings:
            cm.reset_structure_warnings()
        for atoms in self.atoms_list:
            if cm.is_managed_calculator(atoms.calc):
                atoms.calc = None

    def _set_device_and_profiler(self, resolved_device: str) -> None:
        old_device = self._device
        self._device = resolved_device
        if self._profile_enabled and (self.profiler is None or resolved_device != old_device):
            self.profiler = PerformanceProfiler(device=resolved_device)

    @property
    def backend(self) -> str:
        return self._backend

    @backend.setter
    def backend(self, value: str) -> None:
        cleaned = value.strip()
        resolved_device = resolve_backend_device(cleaned, self._requested_device)
        self._backend = cleaned
        self._set_device_and_profiler(resolved_device)
        self._sync_calculator_manager(
            backend=cleaned, device=resolved_device, reset_model_info=True, reset_warnings=True
        )

    @property
    def device(self) -> str:
        return self._device

    @device.setter
    def device(self, value: str | None) -> None:
        resolved = resolve_backend_device(self._backend, value)
        self._requested_device = value
        self._set_device_and_profiler(resolved)
        self._sync_calculator_manager(device=resolved, reset_model_info=True)

    @property
    def verbose(self) -> int:
        return self._verbose

    @verbose.setter
    def verbose(self, value: int) -> None:
        validated = require_int_at_least("verbose", value, 0)
        setup_famex_logging(verbosity=validated)
        self._verbose = validated
        self.calculator_manager.verbose = validated

    @property
    def constraints(self) -> str | list[Any] | None:
        """Active constraint specification configured on this Explorer."""
        return self.constraint_manager.constraints_spec

    @constraints.setter
    def constraints(self, value: str | list[Any] | None) -> None:
        self.constraint_manager.set_spec_for_atoms(value, self.atoms_list)

    def get_effective_optimizer(self) -> str:
        """Get effective optimizer name after applying defaults."""
        return canonicalize_optimizer_name(
            self.local_optimizer_name, target=self.target or "minima"
        )

    def _needs_hessian(
        self,
        *,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        local_optimizer_name: str | None = None,
        stationary_point_target: str | None = None,
    ) -> bool:
        return compute_needs_hessian(
            target=stationary_point_target or self.target or "minima",
            local_optimizer=(
                self.local_optimizer_name if local_optimizer_name is None else local_optimizer_name
            )
            or "default",
            calculate_frequencies=calculate_frequencies,
            cleanup_frequencies=(
                self.cleanup_frequencies if cleanup_frequencies is None else cleanup_frequencies
            ),
            force_finite_diff_hessian=self.force_finite_diff_hessian,
        )

    def _create_and_attach_calculator(
        self,
        atoms: Atoms,
        *,
        needs_hessian: bool = False,
        molecular_symmetry: Any = None,
        use_manager_symmetry: bool = True,
    ) -> Any:
        return self.calculator_manager.create_and_attach_calculator(
            atoms,
            needs_hessian=needs_hessian,
            molecular_symmetry=molecular_symmetry,
            use_manager_symmetry=use_manager_symmetry,
        )

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply constraints to atoms."""
        return self.constraint_manager.apply_constraints(atoms)

    # --- Strategy Management & Execution ---

    def list_strategies(self, kind: str | None = None) -> dict[str, dict[str, Any]]:
        """List the registered strategies, optionally filtered by target."""
        import famex.strategies  # noqa: F401

        all_strategies = REGISTRY.list_strategies()
        normalized_kind: str | None = None
        if kind is not None:
            if not isinstance(kind, str):
                raise ValueError(f"Unknown strategy kind {kind!r}; expected a target name string.")
            normalized_kind = kind.strip().lower()
            valid_targets = sorted({meta.target for meta in all_strategies.values()})
            if normalized_kind not in valid_targets:
                raise ValueError(
                    f"Unknown strategy kind {kind!r}. Choose from: {', '.join(valid_targets)}"
                )
        return {
            name: {
                "type": "multi-structure" if meta.requires_multiple_structures else "local",
                "description": meta.description,
                "aliases": list(meta.aliases),
            }
            for name, meta in all_strategies.items()
            if normalized_kind is None or meta.target == normalized_kind
        }

    def _resolve_strategy_name(self) -> str:
        import famex.strategies  # noqa: F401

        if self.target and self.strategy:
            candidate = f"{self.target}:{self.strategy}"
            if candidate not in REGISTRY and self.strategy in REGISTRY:
                aliased_cls = REGISTRY.get(self.strategy)
                if aliased_cls.metadata.target == self.target:
                    return aliased_cls.metadata.name
            return candidate
        if self.target or self.strategy:
            raise ValueError(
                f"Incomplete strategy selection: target={self.target!r}, strategy={self.strategy!r}"
            )
        return "minima:local"

    def explain_run(self) -> dict[str, str | bool | int | None]:
        """Describe the strategy and optimizer a run would use, without running."""
        from famex.backends.registry import calculator_registry

        strategy_name = self._resolve_strategy_name()
        strategy_class = REGISTRY.get(strategy_name)
        meta = strategy_class.metadata
        opt = self.get_effective_optimizer()
        backend_key = normalize_backend_name(self.backend)
        uses_local_opt = meta.name not in _NO_LOCAL_OPT_NOTES or meta.name == "minima:dock"

        reasons: list[str] = []
        if backend_key not in ALL_BACKENDS and not calculator_registry.is_registered(self.backend):
            reasons.append(f"Unknown backend '{self.backend}'")
        if not self.atoms_list:
            reasons.append("No structures loaded")
        elif any(len(a) == 0 for a in self.atoms_list):
            reasons.append("Structure contains no atoms")
        elif meta.requires_multiple_structures and len(self.atoms_list) < 2:
            reasons.append(
                f"Strategy '{strategy_name}' requires at least 2 structures, "
                f"got {len(self.atoms_list)}"
            )
        if self.constraints is not None and self.atoms_list:
            try:
                ConstraintManager(self.constraints).apply_constraints(self.atoms_list[0].copy())
            except (ValueError, TypeError) as exc:
                reasons.append(f"Invalid constraints: {exc}")
        if meta.target == "ts" and backend_key in FORBIDDEN_BACKENDS_FOR_TS:
            reasons.append(f"Backend '{self.backend}' is not supported for target='ts'")
        if uses_local_opt:
            if opt not in CANONICAL_LOCAL_OPTIMIZERS:
                reasons.append(f"Unknown local optimizer '{opt}'")
            elif meta.target == "ts" and opt in FORBIDDEN_OPTIMIZERS_FOR_TS:
                reasons.append(f"Optimizer '{opt}' is not supported for target='ts'")
            elif (
                meta.target == "minima" or meta.name == "path:irc"
            ) and opt in FORBIDDEN_OPTIMIZERS_FOR_MINIMA:
                scope = "strategy='irc'" if meta.name == "path:irc" else "target='minima'"
                reasons.append(
                    f"Optimizer '{opt}' is a TS saddle optimizer and is not supported for {scope}"
                )
            elif opt in HESSIAN_OPTIMIZERS and (
                _spec_has_nonlinear_holonomic(self.constraints)
                or any(has_nonlinear_holonomic_constraints(a) for a in self.atoms_list)
            ):
                alt = (
                    "'sella', 'sella-analytical', or harmonic restraints"
                    if meta.target == "ts"
                    else "'lbfgs', 'bfgs', 'fire', 'sella', 'sella-analytical', or harmonic restraints"
                )
                reasons.append(
                    f"Nonlinear holonomic constraints (fixinternals_*) are not supported by "
                    f"optimizer '{opt}'; use {alt}"
                )

        notes = (
            "; ".join(reasons)
            if reasons
            else _NO_LOCAL_OPT_NOTES.get(meta.name, f"Will use {opt} optimizer")
        )
        if (
            not reasons
            and self.dock_mode == "mlip"
            and meta.name != "minima:dock"
            and len(self.atoms_list) >= 2
        ):
            notes = f"{notes}; will MLIP-dock multi-fragment reaction endpoints before running"

        return {
            "target": meta.target,
            "strategy": meta.strategy,
            "strategy_key": strategy_name,
            "runner": strategy_class.__name__,
            "valid": not reasons,
            "strategy_type": "multi-structure" if meta.requires_multiple_structures else "local",
            "description": meta.description,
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
        """Execute a registered strategy or user-supplied runner."""
        if self._profile_enabled and (
            self.profiler is None or self.profiler.has_recorded_activity()
        ):
            self.profiler = PerformanceProfiler(device=self._device)

        call_kwargs = dict(kwargs)
        if record_history:
            call_kwargs["record_history"] = True
        call_kwargs.setdefault("local_optimizer_name", self.get_effective_optimizer())
        call_kwargs.setdefault("verbose", self.verbose)
        call_kwargs["calculate_frequencies"] = calculate_frequencies
        call_kwargs["cleanup_frequencies"] = (
            self.cleanup_frequencies if cleanup_frequencies is None else cleanup_frequencies
        )

        if runner is not None:
            call_kwargs.setdefault("explorer", self)
            if self.profiler is not None:
                self.profiler.snapshot_memory()
                with self.profiler.profile_section("custom_runner"):
                    result = runner(self.atoms_list, **call_kwargs)
                self.profiler.snapshot_memory()
            else:
                result = runner(self.atoms_list, **call_kwargs)
            out: dict[str, Any] = (
                result
                if isinstance(result, dict)
                else {"optimized_atoms": result, "strategy": "custom"}
            )
            if self.profiler is not None:
                out.setdefault("performance", self.profiler.get_summary())
            return out

        from famex.strategies.kwargs_policy import FREQUENCY_UNSUPPORTED_STRATEGIES

        strategy_name = self._resolve_strategy_name()
        strategy_class = REGISTRY.get(strategy_name)
        canonical_name = strategy_class.metadata.name
        if canonical_name in _NO_LOCAL_OPT_NOTES and canonical_name != "minima:dock":
            explicit_opt = kwargs.get("local_optimizer_name")
            if explicit_opt is None and self.local_optimizer_name not in (None, "default"):
                explicit_opt = self.local_optimizer_name
            if explicit_opt is not None and str(explicit_opt).strip().lower() != "default":
                logger.warning(
                    "Ignoring unsupported option local_optimizer_name=%r for %s",
                    explicit_opt,
                    canonical_name,
                )
        strategy_supports_freq = canonical_name not in FREQUENCY_UNSUPPORTED_STRATEGIES
        if (
            self.dock_mode == "mlip"
            and canonical_name != "minima:dock"
            and len(self.atoms_list) >= 2
        ):
            self._maybe_mlip_dock_endpoints(
                needs_hessian=compute_needs_hessian(
                    target=self.target or "minima",
                    local_optimizer=call_kwargs["local_optimizer_name"] or "default",
                    calculate_frequencies=calculate_frequencies and strategy_supports_freq,
                    cleanup_frequencies=call_kwargs["cleanup_frequencies"]
                    and strategy_supports_freq,
                    force_finite_diff_hessian=self.force_finite_diff_hessian,
                )
            )

        return strategy_class(explorer=self, profiler=self.profiler).run(
            self.atoms_list, **call_kwargs
        )

    def _maybe_mlip_dock_endpoints(self, needs_hessian: bool = False) -> None:
        """Refine multi-fragment reaction endpoints via MLIP rigid docking once."""
        if any(
            isinstance(getattr(a, "info", None), dict) and a.info.get("dock_mode") == "mlip"
            for a in self.atoms_list
        ):
            return

        from famex.analysis.symmetry import is_path_workflow
        from famex.dock.rigid_dock import dock_reaction_endpoints_mlip
        from famex.io.reaction import get_bonds
        from famex.io.reaction_mapping import connected_components

        if not any(len(connected_components(len(a), get_bonds(a))) > 1 for a in self.atoms_list):
            return

        probe = copy_atoms_preserving_charge_spin(self.atoms_list[0])
        calc = self._create_and_attach_calculator(
            probe, needs_hessian=needs_hessian, use_manager_symmetry=False
        )
        docked = dock_reaction_endpoints_mlip(
            self.atoms_list, calculator=calc, config=self.dock_config
        )
        self.atoms_list, self.molecular_symmetry = self._build_symmetry(
            docked, is_path=is_path_workflow(target=self.target, strategy=self.strategy)
        )
        self.calculator_manager.molecular_symmetry = self.molecular_symmetry

    # --- Alternative Constructors & I/O ---

    @classmethod
    def from_file(cls, filename: str | Path, **kwargs: Any) -> Explorer:
        """Create an :class:`Explorer` from a geometry file (uses last frame if multi-frame)."""
        geom = read_geometry(str(filename))
        return cls(
            atoms=coerce_single_atoms(geom, source_label=f"Explorer.from_file({filename})"),
            **kwargs,
        )

    @classmethod
    def from_smiles(
        cls,
        smiles: str,
        *,
        seed: int = 0,
        add_h: bool = True,
        embedder: str = DEFAULT_EMBEDDER,
        embed_config: Any = None,
        **kwargs: Any,
    ) -> Explorer:
        """Create an :class:`Explorer` by embedding an OpenSMILES string."""
        from famex.embed.api import smiles_to_atoms

        embed_extra = _extract_embed_kwargs(kwargs, embedder, embed_config)
        parsed_spin = optional_int(kwargs.get("default_spin"))
        spin_kw: dict[str, Any] = (
            {"spin": parsed_spin} if parsed_spin is not None and parsed_spin >= 1 else {}
        )
        geom = smiles_to_atoms(
            smiles, n_conf=1, seed=seed, add_h=add_h, embedder=embedder, **spin_kw, **embed_extra
        )
        return cls(atoms=geom, **kwargs)

    @classmethod
    def from_reaction(
        cls,
        reactants: str | Sequence[str],
        products: str | Sequence[str] | None = None,
        *,
        default_charge: int | None = None,
        default_spin: int | None = None,
        embedder: str = DEFAULT_EMBEDDER,
        remap: bool = False,
        dock_mode: str = "geometric",
        dock_config: Any = None,
        embed_config: Any = None,
        **kwargs: Any,
    ) -> Explorer:
        """Create an :class:`Explorer` from reactant/product fragments or reaction SMILES."""
        from famex.io.reaction import load_reaction_endpoints

        reactant_tokens = (reactants,) if isinstance(reactants, str) else tuple(reactants)
        product_tokens = (
            None
            if products is None
            else ((products,) if isinstance(products, str) else tuple(products))
        )
        embed_extra = _extract_embed_kwargs(kwargs, embedder, embed_config)
        atoms_list = load_reaction_endpoints(
            reactant_tokens,
            product_tokens,
            embedder=embedder,
            charge=default_charge,
            spin=default_spin,
            overwrite_charge=default_charge is not None,
            overwrite_spin=default_spin is not None,
            remap=remap,
            embed_kwargs=embed_extra or None,
        )
        return cls(
            atoms=atoms_list,
            default_charge=DEFAULT_CHARGE if default_charge is None else default_charge,
            default_spin=DEFAULT_MULTIPLICITY if default_spin is None else default_spin,
            dock_mode=dock_mode,
            dock_config=dock_config,
            **kwargs,
        )

    @classmethod
    def from_pubchem(
        cls,
        query: str,
        *,
        embedder: str = DEFAULT_EMBEDDER,
        embed_config: Any = None,
        **kwargs: Any,
    ) -> Explorer:
        """Create an :class:`Explorer` from a PubChem compound name or CID."""
        from famex.io.pubchem import fetch_pubchem

        embed_extra = _extract_embed_kwargs(kwargs, embedder, embed_config)
        geom = fetch_pubchem(query, embedder=embedder, embed_kwargs=embed_extra or None)
        return cls(atoms=geom, **kwargs)

    def load_structure(self, filename_or_geom: str | Path | Atoms) -> Atoms:
        """Replace the Explorer's structure with one from a file or an Atoms object."""
        from famex.analysis.symmetry import is_path_workflow

        if isinstance(filename_or_geom, str | Path):
            geom: Atoms | Sequence[Atoms] = read_geometry(str(filename_or_geom))
            source_desc = str(filename_or_geom)
        elif isinstance(filename_or_geom, Atoms):
            geom, source_desc = filename_or_geom, type(filename_or_geom).__name__
        else:
            raise TypeError(f"Expected str, Path, or Atoms, got {type(filename_or_geom).__name__}")

        atoms_result = coerce_single_atoms(
            geom, source_label=f"Explorer.load_structure({source_desc})"
        )
        require_non_empty_molecular_atoms(atoms_result, "Explorer.load_structure")
        new_atoms_list, new_symmetry = self._build_symmetry(
            [atoms_result], is_path=is_path_workflow(target=self.target, strategy=self.strategy)
        )
        self.atoms_list = new_atoms_list
        self.initial_hessian = None
        self.molecular_symmetry = new_symmetry
        self.calculator_manager.molecular_symmetry = new_symmetry
        self.calculator_manager.reset_structure_warnings()
        self.constraint_manager.reset_history()
        return new_atoms_list[0]

    def save_structure(
        self, atoms: Atoms, output_file: str | Path, format: str | None = None
    ) -> None:
        """Save structure to file."""
        write_atoms_safely(atoms, output_file, format)

    def save_trajectory(
        self, atoms_list: list[Atoms], output_file: str | Path, format: str | None = None
    ) -> None:
        """Save multiple structures (trajectory) to file."""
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
        """Write one multi-frame XYZ animation per selected vibrational mode."""
        from famex.io.modes import write_vibrational_modes

        if atoms is None:
            if not self.atoms_list:
                raise RuntimeError("No structure available for vibrational mode export")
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

    def _ensure_calculator_for_hessian(
        self,
        atoms: Atoms,
        *,
        want_hessian_calc: bool = True,
        molecular_symmetry: Any = None,
        use_manager_symmetry: bool = True,
    ) -> None:
        """Attach a calculator or upgrade a FAMEX-created calculator to ``needs_hessian=True``."""
        calc = atoms.calc
        if calc is None:
            self._create_and_attach_calculator(
                atoms,
                needs_hessian=want_hessian_calc,
                molecular_symmetry=molecular_symmetry,
                use_manager_symmetry=use_manager_symmetry,
            )
            return
        if not (want_hessian_calc and self.calculator_manager.is_managed_calculator(calc)):
            return
        from collections import deque

        from famex.analysis.symmetry import iter_unwrapped_calculators

        raw_calc = deque(iter_unwrapped_calculators(calc), maxlen=1)[0]
        if getattr(raw_calc, "needs_hessian", True):
            return
        from famex.backends.cache import evict_cached_calculator
        from famex.utils.device import is_cuda_device, release_cuda_cache

        was_cuda = is_cuda_device(getattr(raw_calc, "device", None)) or is_cuda_device(self._device)
        for stored in self.atoms_list:
            if (
                stored.calc is not None
                and deque(iter_unwrapped_calculators(stored.calc), maxlen=1)[0] is raw_calc
            ):
                stored.calc = None
        atoms.calc = None
        release_for_reload = getattr(raw_calc, "_release_for_reload", None)
        if callable(release_for_reload):
            release_for_reload()
            del calc, raw_calc
        else:
            evict_cached_calculator(raw_calc)
            del calc, raw_calc
            if was_cuda:
                release_cuda_cache(run_gc=True)
        self._create_and_attach_calculator(
            atoms,
            needs_hessian=True,
            molecular_symmetry=molecular_symmetry,
            use_manager_symmetry=use_manager_symmetry,
        )

    def calculate_frequencies(
        self,
        atoms: Atoms | None = None,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        method: str = "auto",
        temperature: float = STANDARD_TEMPERATURE_K,
        save_hessian: bool = True,
        indices: list[int] | None = None,
        linear: bool | None = None,
    ) -> dict[str, Any]:
        """Calculate vibrational frequencies and thermodynamic properties."""
        from famex.analysis.frequency import FrequencyAnalysis
        from famex.analysis.symmetry import is_path_workflow, unwrap_symmetry_calculator
        from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper

        if atoms is None:
            if not self.atoms_list:
                raise RuntimeError("No structure available for frequency calculation")
            atoms = self.atoms_list[0]
        require_non_empty_molecular_atoms(atoms, "Explorer.calculate_frequencies")
        validate_atoms_info_charge_spin(atoms)

        is_managed = any(atoms is stored for stored in self.atoms_list)
        method = method.strip().lower()
        if self.force_finite_diff_hessian and method in {"auto", "autoselect"}:
            method = "finite_differences"

        if not is_managed or is_path_workflow(target=self.target, strategy=self.strategy):
            cloned_list, sym = self._build_symmetry([atoms], is_path=False, always_clone=True)
            work_atoms = cloned_list[0]
        else:
            work_atoms, sym = (
                copy_atoms_preserving_charge_spin(atoms, copy_calc=True),
                self.molecular_symmetry,
            )
        if is_managed:
            self.apply_constraints(work_atoms)

        self._ensure_calculator_for_hessian(
            work_atoms,
            want_hessian_calc=method in {"auto", "autoselect", "direct", "direct_frequencies"},
            molecular_symmetry=sym,
            use_manager_symmetry=False,
        )
        if not (
            sym.should_project
            and isinstance(work_atoms.calc, SymmetryCalculatorWrapper)
            and work_atoms.calc.molecular_symmetry is sym
        ):
            raw_calc = unwrap_symmetry_calculator(work_atoms.calc)
            work_atoms.calc = (
                SymmetryCalculatorWrapper(raw_calc, sym) if sym.should_project else raw_calc
            )

        explicit_nfree = (
            rigid_tr_dof(linear)
            if (
                linear is not None
                and indices is None
                and len(work_atoms) >= 2
                and not work_atoms.constraints
            )
            else None
        )
        freq = FrequencyAnalysis(
            atoms=work_atoms,
            calculator=work_atoms.calc,
            delta=delta,
            nfree=explicit_nfree,
            indices=indices,
            verbose=self.verbose,
            respect_constraints=True,
        )
        hessian = freq.calculate_hessian(method=method)
        resolved_method = freq.last_method_used or method
        frequencies, _ = freq.diagonalize_hessian()
        vib_modes = freq.get_normal_modes() if hessian is not None else None
        _, multiplicity = extract_charge_spin_from_atoms(
            work_atoms, default_charge=self.default_charge, default_spin=self.default_spin
        )
        use_enforced_pg = self._symmetry_policy.point_group is not None and sym.active
        thermo = freq.get_thermodynamic_properties(
            temperature,
            symmetry_number=sym.symmetry_number if use_enforced_pg else None,
            point_group=sym.resolved_point_group if use_enforced_pg else None,
            symmetry_tolerance=self._thermo_symmetry_tolerance,
            linear=linear,
            multiplicity=max(1, int(multiplicity)),
        )
        ts_analysis, minima_analysis = freq.is_transition_state(), freq.is_minimum()

        results: dict[str, Any] = {
            "frequencies": freq.get_frequencies().tolist(),
            "all_frequencies": frequencies.tolist(),
            "normal_modes": vib_modes.tolist() if vib_modes is not None else [],
            "zero_point_energy": freq.get_zero_point_energy(),
            "thermodynamic_properties": thermo,
            "ts_analysis": ts_analysis,
            "minima_analysis": minima_analysis,
            "is_ts": ts_analysis["is_transition_state"],
            "is_minimum": minima_analysis["is_minimum"],
            "method_used": resolved_method,
            "delta": delta,
            "temperature": temperature,
            "n_atoms": len(atoms),
            "indices": list(freq.indices),
        }
        if save_hessian:
            if hessian is None:
                logger.info(
                    "Skipping Hessian save: method %r did not produce a Hessian matrix",
                    resolved_method,
                )
            else:
                results["hessian"] = hessian.tolist()
        return results


__all__ = ["Explorer", "compute_needs_hessian"]

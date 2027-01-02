"""Local minima and transition-state optimization strategies and execution engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from ase import Atoms

from famex.analysis.symmetry import (
    molecular_symmetry_from_calculator,
    unwrap_symmetry_calculator,
)
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    HESSIAN_OPTIMIZERS,
    TRUST_MINIMA_HESSIAN_OPTIMIZERS,
    TRUST_REGION_TS_OPTIMIZERS,
    canonicalize_optimizer_name,
    is_sella_optimizer,
    resolve_trust_mode,
    resolve_trust_radii,
)
from famex.strategies.helpers import (
    StationaryPointTarget,
    attach_frequency_fields,
    attach_step_recorder,
    create_local_optimizer,
    finalize_ts_frequency_result,
    get_convergence_status,
    get_step_count,
    optimizer_context,
    profiler_section,
    resolve_and_validate_minima_optimizer,
    resolve_and_validate_ts_setup,
    resolve_frequency_options,
    resolve_require_ts,
    resolve_verbose,
    run_frequency_analysis_for_atoms,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)

_CLEANUP_FREQUENCY_CONFIG_KEYS: tuple[str, ...] = (
    "cleanup_frequency_optimizer",
    "cleanup_frequency_max_attempts",
    "cleanup_frequency_steps",
)


def build_optimizer_kwargs(
    optimizer_name: str,
    explorer: Any,
    *,
    target: StationaryPointTarget = "minima",
    initial_hessian: Any = None,
    include_explorer_hessian: bool = True,
) -> dict[str, Any]:
    """Build default keyword arguments for local minima or TS optimizers."""
    is_ts = target == "ts"
    raw_kwargs = (
        getattr(explorer, "ts_kwargs", {}) if is_ts else getattr(explorer, "optimizer_kwargs", {})
    )
    opt_kwargs = dict(raw_kwargs or {})
    if is_ts:
        opt_kwargs.pop("require_ts", None)
    for key in _CLEANUP_FREQUENCY_CONFIG_KEYS:
        opt_kwargs.pop(key, None)

    canon = canonicalize_optimizer_name(optimizer_name, target=target)
    if is_sella_optimizer(canon):
        opt_kwargs.setdefault("order", 1 if is_ts else 0)
        opt_kwargs.pop("hessian_method", None)
    elif (is_ts and canon in TRUST_REGION_TS_OPTIMIZERS) or (
        not is_ts and canon in TRUST_MINIMA_HESSIAN_OPTIMIZERS
    ):
        opt_kwargs.setdefault("hessian_method", "auto")
        opt_kwargs.setdefault("hessian_update_freq", 1)
        if canon == "rfo":
            opt_kwargs.pop("ts_search", None)
        else:
            opt_kwargs.setdefault("use_bfgs_update", False)
            opt_kwargs["ts_search"] = is_ts
        if is_ts or canon in {"trust-krylov", "trust-ncg", "trust-exact"}:
            mode = resolve_trust_mode(canon, ts_search=is_ts)
            trust, max_trust = resolve_trust_radii(
                mode,
                opt_kwargs.get("trust_radius"),
                opt_kwargs.get("max_trust_radius"),
                min_trust_radius=opt_kwargs.get("min_trust_radius"),
            )
            opt_kwargs["trust_radius"] = trust
            opt_kwargs["max_trust_radius"] = max_trust

    hessian_set = TRUST_REGION_TS_OPTIMIZERS if is_ts else TRUST_MINIMA_HESSIAN_OPTIMIZERS
    if getattr(explorer, "force_finite_diff_hessian", False) and canon in hessian_set:
        opt_kwargs["hessian_method"] = "finite_differences"

    if canon in HESSIAN_OPTIMIZERS:
        if initial_hessian is not None:
            opt_kwargs["initial_hessian"] = initial_hessian
        elif include_explorer_hessian:
            explorer_h = getattr(explorer, "initial_hessian", None)
            if explorer_h is not None:
                opt_kwargs.setdefault("initial_hessian", explorer_h)
        else:
            opt_kwargs.pop("initial_hessian", None)
    else:
        dropped = opt_kwargs.pop("initial_hessian", None)
        if (
            dropped is not None
            or initial_hessian is not None
            or (include_explorer_hessian and getattr(explorer, "initial_hessian", None) is not None)
        ):
            logger.warning(
                "Ignoring initial_hessian: optimizer '%s' does not support an initial Hessian.",
                canon,
            )

    return opt_kwargs


def can_use_batched_lbfgs(
    explorer: Any,
    atoms_seq: Sequence[Atoms],
    *,
    local_optimizer_name: str = "lbfgs",
    record_history: bool = False,
    cleanup_frequencies: bool = False,
    initial_hessian: Any = None,
    use_manager_symmetry: bool = True,
    use_explorer_optimizer_kwargs: bool = True,
) -> bool:
    """Return True only when TorchSim batched LBFGS matches serial semantics."""
    resolved_opt = canonicalize_optimizer_name(local_optimizer_name, target="minima")
    if resolved_opt != "lbfgs" or record_history or cleanup_frequencies:
        return False
    if use_manager_symmetry:
        explorer_sym = getattr(explorer, "molecular_symmetry", None)
        if explorer_sym is not None and getattr(explorer_sym, "should_project", False):
            return False
    if any(
        (sym := molecular_symmetry_from_calculator(a.calc)) is not None and sym.should_project
        for a in atoms_seq
        if a.calc is not None
    ):
        return False
    if any(atoms.constraints for atoms in atoms_seq) or getattr(explorer, "constraints", None):
        return False
    if not use_explorer_optimizer_kwargs:
        return True
    opt_kwargs = build_optimizer_kwargs(
        resolved_opt, explorer, target="minima", initial_hessian=initial_hessian
    )
    return not (set(opt_kwargs) - {"verbose", "profiler"})


@dataclass(frozen=True)
class LocalOptimizationConfig:
    """Configuration for ``run_local_optimization_common``."""

    fmax: float
    steps: int
    local_optimizer_name: str
    verbose: int
    calculate_frequencies: bool
    temperature: float
    stationary_point_target: StationaryPointTarget = "minima"
    cleanup_frequencies: bool = False
    record_history: bool = False
    validate_ts: bool = False
    require_ts: bool | None = None
    initial_hessian: Any = None
    use_manager_symmetry: bool = True
    use_explorer_optimizer_kwargs: bool = True
    include_explorer_hessian: bool = True
    reuse_existing_calculator: bool = False

    @property
    def result_key_name(self) -> str:
        return "is_ts" if self.stationary_point_target == "ts" else "is_minimum"

    @property
    def log_prefix(self) -> str:
        return "Transition state" if self.stationary_point_target == "ts" else "Minima"


_LocalPassResult = tuple[list[Atoms], list[int | None], list[bool], list[Atoms]]


def _copy_atoms_reusing_calc(atoms: Atoms, *, use_manager_symmetry: bool) -> Atoms:
    copied = copy_atoms_preserving_charge_spin(atoms, copy_calc=True)
    if not use_manager_symmetry and copied.calc is not None:
        copied.calc = unwrap_symmetry_calculator(copied.calc)
    return copied


def _try_batched_lbfgs_pass(
    strategy: Any,
    atoms_list: list[Atoms],
    config: LocalOptimizationConfig,
    resolved_optimizer: str,
    *,
    needs_hessian: bool,
) -> tuple[_LocalPassResult | None, list[Atoms] | None]:
    if (
        config.stationary_point_target == "ts"
        or len(atoms_list) <= 1
        or not can_use_batched_lbfgs(
            strategy.explorer,
            atoms_list,
            local_optimizer_name=resolved_optimizer,
            record_history=config.record_history,
            cleanup_frequencies=config.cleanup_frequencies,
            initial_hessian=config.initial_hessian,
            use_manager_symmetry=config.use_manager_symmetry,
            use_explorer_optimizer_kwargs=config.use_explorer_optimizer_kwargs,
        )
    ):
        return None, None

    prepared = [
        _copy_atoms_reusing_calc(a, use_manager_symmetry=config.use_manager_symmetry)
        if config.reuse_existing_calculator
        else a.copy()
        for a in atoms_list
    ]
    missing = [img for img in prepared if img.calc is None]
    if missing:
        with profiler_section(strategy.profiler, "calculator_setup"):
            PathManager.attach_calculators(
                strategy.explorer,
                missing,
                needs_hessian=needs_hessian,
                use_manager_symmetry=config.use_manager_symmetry,
            )
    calc = next((a.calc for a in prepared if a.calc is not None), None)
    from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

    with profiler_section(strategy.profiler, "optimization"):
        batched = try_optimize_independent_lbfgs(
            calc, prepared, fmax=config.fmax, max_steps=config.steps
        )
    if batched is None:
        return None, prepared

    batched_atoms, conv_flags, step_counts_b = batched
    for src, dst in zip(prepared, batched_atoms, strict=True):
        if dst.calc is None and src.calc is not None:
            dst.calc = src.calc
        if strategy.profiler is not None:
            wrap_calculator_with_profiler(dst, strategy.profiler)
    if strategy.profiler is not None:
        strategy.profiler.increment_call("optimizer_steps", sum(step_counts_b))
    return (list(batched_atoms), list(step_counts_b), conv_flags, []), prepared


def run_local_optimization_pass(
    strategy: Any,
    atoms_list: list[Atoms],
    config: LocalOptimizationConfig,
    resolved_optimizer: str,
) -> _LocalPassResult:
    """Run batched LBFGS (when eligible) or serial local optimization across ``atoms_list``."""
    is_ts = config.stationary_point_target == "ts"
    needs_hessian = strategy.explorer._needs_hessian(
        calculate_frequencies=bool(config.calculate_frequencies or config.require_ts),
        cleanup_frequencies=config.cleanup_frequencies,
        local_optimizer_name=resolved_optimizer,
        stationary_point_target=config.stationary_point_target,
    ) or (is_ts and config.validate_ts)

    batched_result, prepared = _try_batched_lbfgs_pass(
        strategy, atoms_list, config, resolved_optimizer, needs_hessian=needs_hessian
    )
    if batched_result is not None:
        return batched_result

    opt_kwargs_base = (
        build_optimizer_kwargs(
            resolved_optimizer,
            strategy.explorer,
            target=config.stationary_point_target,
            initial_hessian=(config.initial_hessian if len(atoms_list) == 1 else None),
            include_explorer_hessian=(config.include_explorer_hessian and len(atoms_list) == 1),
        )
        if config.use_explorer_optimizer_kwargs
        else {}
    )
    opt_verbose = opt_kwargs_base.pop("verbose", config.verbose)
    kw_profiler = opt_kwargs_base.pop("profiler", None)
    opt_profiler = strategy.profiler if strategy.profiler is not None else kw_profiler

    results: list[Atoms] = []
    step_counts: list[int | None] = []
    converged_flags: list[bool] = []
    optimization_trajectory: list[Atoms] = []

    for image_index, atoms in enumerate(atoms_list):
        if prepared is not None:
            atoms_copy = prepared[image_index]
        elif config.reuse_existing_calculator and atoms.calc is not None:
            atoms_copy = _copy_atoms_reusing_calc(
                atoms, use_manager_symmetry=config.use_manager_symmetry
            )
            strategy.explorer.apply_constraints(atoms_copy)
        else:
            atoms_copy = atoms.copy()
            with profiler_section(strategy.profiler, "calculator_setup"):
                calc_kw = {} if config.use_manager_symmetry else {"use_manager_symmetry": False}
                strategy.explorer._create_and_attach_calculator(
                    atoms_copy, needs_hessian=needs_hessian, **calc_kw
                )
                strategy.explorer.apply_constraints(atoms_copy)

        opt = create_local_optimizer(
            resolved_optimizer,
            atoms_copy,
            target=config.stationary_point_target,
            verbose=opt_verbose,
            profiler=opt_profiler,
            **dict(opt_kwargs_base),
        )
        if config.record_history:
            attach_step_recorder(
                opt,
                atoms_copy,
                optimization_trajectory,
                image=(image_index if len(atoms_list) > 1 else None),
            )

        with optimizer_context(opt), profiler_section(strategy.profiler, "optimization"):
            opt.run(fmax=config.fmax, steps=config.steps)

        steps_taken = get_step_count(opt)
        converged = get_convergence_status(opt)
        if is_ts and hasattr(opt, "hessian_calls"):
            logger.info(
                "Hessian computed %s time(s) over %s steps (update_freq=%s)",
                opt.hessian_calls,
                steps_taken,
                opt_kwargs_base.get("hessian_update_freq", "default"),
            )
        if strategy.profiler is not None and steps_taken is not None:
            strategy.profiler.increment_call("optimizer_steps", steps_taken)

        results.append(atoms_copy)
        step_counts.append(steps_taken)
        converged_flags.append(converged)

    return results, step_counts, converged_flags, optimization_trajectory


def _run_post_optimization_frequencies(
    strategy: Any,
    results: list[Atoms],
    step_counts: list[int | None],
    converged_flags: list[bool],
    optimization_trajectory: list[Atoms],
    config: LocalOptimizationConfig,
) -> tuple[list[dict[str, Any] | None], list[dict[str, Any] | None]]:
    if config.cleanup_frequencies:
        from famex.strategies.frequency_cleanup import run_frequency_cleanup

        def prep_cleanup(name: str, exp: Any) -> dict[str, Any]:
            return build_optimizer_kwargs(
                name,
                exp,
                target=config.stationary_point_target,
                include_explorer_hessian=False,
            )

        frequency_results: list[dict[str, Any] | None] = []
        cleanup_summaries: list[dict[str, Any] | None] = []
        for idx, atoms_item in enumerate(results):
            with profiler_section(strategy.profiler, "frequency_cleanup"):
                cleaned_atoms, freq_result, cleanup_steps, cleanup_summary = run_frequency_cleanup(
                    atoms_item,
                    strategy.explorer,
                    target=config.stationary_point_target,
                    fmax=config.fmax,
                    temperature=config.temperature,
                    verbose=config.verbose,
                    prepare_optimizer_kwargs=prep_cleanup,
                    profiler=strategy.profiler,
                    record_history=config.record_history,
                    trajectory_out=optimization_trajectory if config.record_history else None,
                    image_index=(idx if len(results) > 1 else None),
                )
            results[idx] = cleaned_atoms
            step_counts[idx] = (step_counts[idx] or 0) + cleanup_steps
            if not cleanup_summary.get("skipped", False) and "converged" in cleanup_summary:
                converged_flags[idx] = bool(cleanup_summary["converged"])
            frequency_results.append(freq_result)
            cleanup_summaries.append(cleanup_summary)
        return frequency_results, cleanup_summaries

    if config.calculate_frequencies:
        with profiler_section(strategy.profiler, "frequency_analysis"):
            frequency_results = [
                run_frequency_analysis_for_atoms(
                    atoms_item,
                    strategy.explorer,
                    temperature=config.temperature,
                    save_hessian=False,
                )
                for atoms_item in results
            ]
        return frequency_results, [None] * len(results)

    return [None] * len(results), [None] * len(results)


def _assemble_local_optimization_result(
    strategy: Any,
    *,
    single_input: bool,
    results: list[Atoms],
    step_counts: list[int | None],
    converged_flags: list[bool],
    optimization_trajectory: list[Atoms],
    validation_results: list[dict[str, Any] | None],
    frequency_results: list[dict[str, Any] | None],
    cleanup_summaries: list[dict[str, Any] | None],
    result_key_name: str,
) -> dict[str, Any]:
    recorded = (
        {"optimization_trajectory": optimization_trajectory} if optimization_trajectory else {}
    )
    collapse = single_input and bool(results)

    def _pack(values: list[Any]) -> Any:
        return values[0] if collapse else values

    result = strategy.prepare_result(
        _pack(results),
        steps_taken=_pack([0 if s is None else s for s in step_counts]),
        converged=_pack([bool(c) for c in converged_flags]),
        **recorded,
    )
    if any(v is not None for v in validation_results):
        result["ts_validation"] = _pack(validation_results)
    if collapse:
        attach_frequency_fields(result, frequency_results[0], result_key=result_key_name)
    elif any(f is not None for f in frequency_results):
        result["frequency_analysis"] = frequency_results
        result[result_key_name] = [
            f.get(result_key_name) if f is not None else None for f in frequency_results
        ]
        result["free_energy_correction"] = [
            read_free_energy_correction(f) for f in frequency_results
        ]
    if any(summary is not None for summary in cleanup_summaries):
        result["frequency_cleanup"] = _pack(cleanup_summaries)

    return cast(dict[str, Any], strategy._merge_profiler_results(result))


def run_local_optimization_common(
    strategy: Any,
    atoms_list: Sequence[Atoms],
    config: LocalOptimizationConfig,
) -> dict[str, Any]:
    """Execute common local optimization workflow for minima and TS."""
    atoms_seq = list(atoms_list)
    strategy.validate_inputs(atoms_seq)
    if config.initial_hessian is not None and len(atoms_seq) > 1:
        logger.warning(
            "Ignoring initial_hessian: custom initial Hessian is only supported for "
            "single-structure optimization (got %d structures).",
            len(atoms_seq),
        )
    if strategy.profiler is not None:
        strategy.profiler.snapshot_memory()

    resolved_optimizer = canonicalize_optimizer_name(
        config.local_optimizer_name, target=config.stationary_point_target
    )
    logger.info("Starting local %s optimization with %s", config.log_prefix, resolved_optimizer)
    logger.info("Force threshold: %s eV/Å, Max steps: %s", config.fmax, config.steps)

    single_input = len(atoms_seq) == 1
    results, step_counts, converged_flags, optimization_trajectory = run_local_optimization_pass(
        strategy, atoms_seq, config, resolved_optimizer
    )

    if single_input and results:
        logger.info(
            "%s optimization completed: converged=%s, steps=%s",
            config.log_prefix,
            bool(converged_flags[0]),
            step_counts[0],
        )
    else:
        logger.info(
            "%s optimization completed: %s/%s structures converged",
            config.log_prefix,
            sum(converged_flags),
            len(converged_flags),
        )

    frequency_results, cleanup_summaries = _run_post_optimization_frequencies(
        strategy, results, step_counts, converged_flags, optimization_trajectory, config
    )

    validation_results: list[dict[str, Any] | None] = [None] * len(results)
    if config.stationary_point_target == "ts" and (config.validate_ts or config.require_ts):
        validate_direct = config.validate_ts and not (
            config.calculate_frequencies or config.cleanup_frequencies or config.require_ts
        )
        for idx, atoms_i in enumerate(results):
            if validate_direct:
                with profiler_section(strategy.profiler, "validation"):
                    validation_results[idx] = validate_ts_structure(atoms_i, strategy.explorer)
                continue
            item_result: dict[str, Any] = {}
            if frequency_results[idx] is not None:
                item_result["frequency_analysis"] = frequency_results[idx]
            need_require_freq = bool(config.require_ts) and frequency_results[idx] is None
            with profiler_section(
                strategy.profiler if need_require_freq else None, "frequency_analysis"
            ):
                frequency_results[idx] = finalize_ts_frequency_result(
                    item_result,
                    atoms_i,
                    strategy.explorer,
                    validate_ts=config.validate_ts,
                    require_ts=bool(config.require_ts),
                    freq_analysis=frequency_results[idx],
                    check_converged=(False if not converged_flags[idx] else None),
                    temperature=config.temperature,
                )
            ts_val = item_result.get("ts_validation")
            validation_results[idx] = ts_val if isinstance(ts_val, dict) else None

    return _assemble_local_optimization_result(
        strategy,
        single_input=single_input,
        results=results,
        step_counts=step_counts,
        converged_flags=converged_flags,
        optimization_trajectory=optimization_trajectory,
        validation_results=validation_results,
        frequency_results=frequency_results,
        cleanup_summaries=cleanup_summaries,
        result_key_name=config.result_key_name,
    )


def _run_local_strategy(
    strategy: BaseStrategy,
    target: StationaryPointTarget,
    atoms_list: Sequence[Atoms],
    fmax: float,
    steps: int,
    calculate_frequencies: bool,
    cleanup_frequencies: bool | None,
    kwargs: dict[str, Any],
    *,
    validate_ts: bool = False,
    require_ts: bool | None = None,
    use_explorer_optimizer_kwargs: bool = True,
    include_explorer_hessian: bool = True,
) -> dict[str, Any]:
    is_ts = target == "ts"
    run_extra = take_allowed_kwargs(kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context=f"{target}:local")
    local_opt = (
        resolve_and_validate_ts_setup(strategy.explorer, run_extra)
        if is_ts
        else resolve_and_validate_minima_optimizer(
            run_extra.get("local_optimizer_name"), context="minima optimization"
        )
    )
    resolved_verbose = resolve_verbose(strategy.explorer, run_extra)
    temperature, resolved_cleanup = resolve_frequency_options(
        strategy.explorer, run_extra, cleanup_frequencies
    )
    resolved_require_ts = resolve_require_ts(strategy.explorer, require_ts) if is_ts else False
    return run_local_optimization_common(
        strategy,
        atoms_list,
        LocalOptimizationConfig(
            fmax=require_positive_float("fmax", fmax),
            steps=require_int_at_least("steps", steps, 0),
            local_optimizer_name=local_opt,
            verbose=resolved_verbose,
            calculate_frequencies=calculate_frequencies,
            temperature=temperature,
            stationary_point_target=target,
            cleanup_frequencies=resolved_cleanup,
            record_history=bool(run_extra.get("record_history", False)),
            validate_ts=validate_ts if is_ts else False,
            require_ts=resolved_require_ts,
            initial_hessian=run_extra.get("initial_hessian"),
            use_explorer_optimizer_kwargs=use_explorer_optimizer_kwargs,
            include_explorer_hessian=include_explorer_hessian,
        ),
    )


class LocalMinimaStrategy(BaseStrategy):
    """Local minima optimization strategy."""

    metadata = StrategyMetadata(
        name="minima:local",
        target="minima",
        strategy="local",
        description="Local minima optimization (ASE/LBFGS or SELLA)",
        aliases=["minima"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        *,
        use_explorer_optimizer_kwargs: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return _run_local_strategy(
            self,
            "minima",
            atoms_list,
            fmax,
            steps,
            calculate_frequencies,
            cleanup_frequencies,
            kwargs,
            use_explorer_optimizer_kwargs=use_explorer_optimizer_kwargs,
        )


class LocalTSStrategy(BaseStrategy):
    """Local transition state optimization strategy."""

    metadata = StrategyMetadata(
        name="ts:local",
        target="ts",
        strategy="local",
        description="Local transition-state optimization (RFO preferred)",
        aliases=["ts"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        validate_ts: bool = False,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        require_ts: bool | None = None,
        *,
        include_explorer_hessian: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return _run_local_strategy(
            self,
            "ts",
            atoms_list,
            fmax,
            steps,
            calculate_frequencies,
            cleanup_frequencies,
            kwargs,
            validate_ts=validate_ts,
            require_ts=require_ts,
            include_explorer_hessian=include_explorer_hessian,
        )


REGISTRY.register(LocalMinimaStrategy)
REGISTRY.register(LocalTSStrategy)

__all__ = [
    "LocalMinimaStrategy",
    "LocalOptimizationConfig",
    "LocalTSStrategy",
    "build_optimizer_kwargs",
    "can_use_batched_lbfgs",
    "run_local_optimization_common",
    "run_local_optimization_pass",
]

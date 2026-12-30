"""Local minima and transition-state optimization strategies and execution engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from ase import Atoms

from famex.analysis.symmetry import unwrap_symmetry_calculator
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    canonicalize_optimizer_name,
)
from famex.strategies.helpers import (
    StationaryPointTarget,
    attach_frequency_fields,
    attach_step_recorder,
    build_optimizer_kwargs,
    can_use_batched_lbfgs,
    finalize_ts_frequency_result,
    get_convergence_status,
    get_local_optimizer_class,
    get_step_count,
    optimizer_context,
    profiler_section,
    resolve_and_validate_minima_optimizer,
    resolve_and_validate_ts_setup,
    resolve_cleanup_frequencies,
    resolve_require_ts,
    resolve_temperature,
    resolve_verbose,
    run_frequency_analysis_for_atoms,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)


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


def run_local_optimization_pass(
    strategy: Any,
    atoms_list: list[Atoms],
    config: LocalOptimizationConfig,
    resolved_optimizer: str,
) -> tuple[list[Atoms], list[int | None], list[bool], list[Atoms]]:
    """Run batched LBFGS (when eligible) or serial local optimization across ``atoms_list``."""
    is_ts = config.stationary_point_target == "ts"
    needs_hessian = strategy.explorer._needs_hessian(
        calculate_frequencies=bool(config.calculate_frequencies or config.require_ts),
        cleanup_frequencies=config.cleanup_frequencies,
        local_optimizer_name=resolved_optimizer,
        stationary_point_target=config.stationary_point_target,
    ) or (is_ts and config.validate_ts)

    prepared: list[Atoms] | None = None
    if (
        not is_ts
        and len(atoms_list) > 1
        and can_use_batched_lbfgs(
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
        if config.reuse_existing_calculator:
            prepared = [copy_atoms_preserving_charge_spin(a, copy_calc=True) for a in atoms_list]
            if not config.use_manager_symmetry:
                for img in prepared:
                    if img.calc is not None:
                        img.calc = unwrap_symmetry_calculator(img.calc)
            missing = [img for img in prepared if img.calc is None]
            if missing:
                with profiler_section(strategy.profiler, "calculator_setup"):
                    PathManager.attach_calculators(
                        strategy.explorer,
                        missing,
                        needs_hessian=needs_hessian,
                        use_manager_symmetry=config.use_manager_symmetry,
                    )
        else:
            prepared = [a.copy() for a in atoms_list]
            with profiler_section(strategy.profiler, "calculator_setup"):
                PathManager.attach_calculators(
                    strategy.explorer,
                    prepared,
                    needs_hessian=needs_hessian,
                    use_manager_symmetry=config.use_manager_symmetry,
                )
        calc = next((a.calc for a in prepared if a.calc is not None), None)
        from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

        with profiler_section(strategy.profiler, "optimization"):
            batched = try_optimize_independent_lbfgs(
                calc, prepared, fmax=config.fmax, max_steps=config.steps
            )
        if batched is not None:
            batched_atoms, conv_flags, step_counts_b = batched
            for src, dst in zip(prepared, batched_atoms, strict=True):
                if dst.calc is None and src.calc is not None:
                    dst.calc = src.calc
            if strategy.profiler is not None:
                strategy.profiler.increment_call("optimizer_steps", sum(step_counts_b))
            return list(batched_atoms), list(step_counts_b), conv_flags, []

    opt_class = get_local_optimizer_class(resolved_optimizer)
    if not config.use_explorer_optimizer_kwargs:
        opt_kwargs_base: dict[str, Any] = {}
    else:
        opt_kwargs_base = build_optimizer_kwargs(
            resolved_optimizer,
            strategy.explorer,
            target=("ts" if is_ts else "minima"),
            initial_hessian=(config.initial_hessian if len(atoms_list) == 1 else None),
            include_explorer_hessian=(config.include_explorer_hessian and len(atoms_list) == 1),
        )
    opt_kwargs_base.setdefault("verbose", config.verbose)
    if strategy.profiler is not None:
        opt_kwargs_base["profiler"] = strategy.profiler

    results: list[Atoms] = []
    step_counts: list[int | None] = []
    converged_flags: list[bool] = []
    optimization_trajectory: list[Atoms] = []

    for image_index, atoms in enumerate(atoms_list):
        if prepared is not None:
            atoms_copy = prepared[image_index]
        elif config.reuse_existing_calculator and atoms.calc is not None:
            atoms_copy = copy_atoms_preserving_charge_spin(atoms, copy_calc=True)
            if not config.use_manager_symmetry and atoms_copy.calc is not None:
                atoms_copy.calc = unwrap_symmetry_calculator(atoms_copy.calc)
            strategy.explorer.apply_constraints(atoms_copy)
        else:
            atoms_copy = atoms.copy()
            with profiler_section(strategy.profiler, "calculator_setup"):
                if config.use_manager_symmetry:
                    strategy.explorer._create_and_attach_calculator(
                        atoms_copy, needs_hessian=needs_hessian
                    )
                else:
                    strategy.explorer._create_and_attach_calculator(
                        atoms_copy, needs_hessian=needs_hessian, use_manager_symmetry=False
                    )
                strategy.explorer.apply_constraints(atoms_copy)

        opt_kwargs = dict(opt_kwargs_base)
        opt = opt_class(atoms_copy, **opt_kwargs)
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
                opt_kwargs.get("hessian_update_freq", "default"),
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
        frequency_results = []
        with profiler_section(strategy.profiler, "frequency_analysis"):
            for atoms_item in results:
                frequency_results.append(
                    run_frequency_analysis_for_atoms(
                        atoms_item,
                        strategy.explorer,
                        temperature=config.temperature,
                        save_hessian=False,
                    )
                )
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
    recorded: dict[str, list[Atoms]] = {}
    if optimization_trajectory:
        recorded["optimization_trajectory"] = optimization_trajectory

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
    if config.stationary_point_target == "ts":
        validate_direct = config.validate_ts and not (
            config.calculate_frequencies or config.cleanup_frequencies or config.require_ts
        )
        for idx, atoms_i in enumerate(results):
            if validate_direct:
                with profiler_section(strategy.profiler, "validation"):
                    val = validate_ts_structure(atoms_i, strategy.explorer)
                validation_results[idx] = val if isinstance(val, dict) else None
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
    return run_local_optimization_common(
        strategy,
        atoms_list,
        LocalOptimizationConfig(
            fmax=require_positive_float("fmax", fmax),
            steps=require_int_at_least("steps", steps, 0),
            local_optimizer_name=local_opt,
            verbose=resolve_verbose(run_extra, strategy.explorer),
            calculate_frequencies=calculate_frequencies,
            temperature=resolve_temperature(run_extra),
            stationary_point_target="ts" if is_ts else "minima",
            cleanup_frequencies=resolve_cleanup_frequencies(cleanup_frequencies, strategy.explorer),
            record_history=bool(run_extra.get("record_history", False)),
            validate_ts=validate_ts if is_ts else False,
            require_ts=resolve_require_ts(require_ts, strategy.explorer) if is_ts else False,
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
    "run_local_optimization_common",
    "run_local_optimization_pass",
]

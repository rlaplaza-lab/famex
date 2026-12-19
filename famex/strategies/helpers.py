"""Helper functions for local strategies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal, cast

from ase import Atoms

from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM, STANDARD_TEMPERATURE_K
from famex.analysis.symmetry import molecular_symmetry_from_calculator
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.backends.constants import BACKEND_MOCK
from famex.io.path_manager import PathManager
from famex.optimizers.constants import (
    ASE_MINIMA_OPTIMIZER_ALIASES,
    LBFGS_OPTIMIZER_ALIASES,
    TRUST_RADIUS_BY_MODE,
)
from famex.optimizers.sella_utils import SELLA_ANALYTICAL_ALIASES, is_sella_optimizer
from famex.strategies.kwargs_policy import inject_initial_hessian
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

StationaryPointTarget = Literal["minima", "ts"]
OptimizerKwargsTarget = Literal["minima_local", "minima_hessian", "ts"]

RFO_OPTIMIZER_ALIASES: frozenset[str] = frozenset(
    {
        "rfo",
        "rfo-ts",
        "rational-function",
        "rational_function",
    }
)

TRUST_KRYLOV_OPTIMIZER_ALIASES: frozenset[str] = frozenset(
    {
        "trust-krylov",
        "trustkrylov",
        "trust_krylov",
    }
)

TRUST_NCG_EXACT_OPTIMIZER_ALIASES: frozenset[str] = frozenset(
    {
        "trust-ncg",
        "trustncg",
        "trust_ncg",
        "trust-exact",
        "trustexact",
        "trust_exact",
    }
)

TRUST_OPTIMIZER_ALIASES: frozenset[str] = (
    TRUST_KRYLOV_OPTIMIZER_ALIASES | TRUST_NCG_EXACT_OPTIMIZER_ALIASES
)

TRUST_REGION_TS_OPTIMIZER_ALIASES: frozenset[str] = RFO_OPTIMIZER_ALIASES | TRUST_OPTIMIZER_ALIASES

NEWTON_CG_OPTIMIZER_ALIASES: frozenset[str] = frozenset(
    {
        "newton-cg",
        "newtoncg",
        "newton_cg",
    }
)

TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES: frozenset[str] = (
    TRUST_OPTIMIZER_ALIASES | NEWTON_CG_OPTIMIZER_ALIASES
)

TRUST_EXACT_ONLY_OPTIMIZER_ALIASES: frozenset[str] = frozenset(
    {
        "trust-exact",
        "trustexact",
        "trust_exact",
    }
)

SADDLE_DENSE_HESSIAN_OPTIMIZER_ALIASES: frozenset[str] = (
    RFO_OPTIMIZER_ALIASES | TRUST_EXACT_ONLY_OPTIMIZER_ALIASES | SELLA_ANALYTICAL_ALIASES
)

INITIAL_HESSIAN_OPTIMIZER_ALIASES: frozenset[str] = (
    TRUST_REGION_TS_OPTIMIZER_ALIASES | TRUST_MINIMA_HESSIAN_OPTIMIZER_ALIASES
)

CANONICAL_LOCAL_OPTIMIZERS: tuple[str, ...] = (
    "default",
    "lbfgs",
    "bfgs",
    "fire",
    "sella",
    "sella-analytical",
    "trust-krylov",
    "trust-ncg",
    "trust-exact",
    "rfo",
    "newton-cg",
)

ALL_LOCAL_OPTIMIZER_CHOICES: tuple[str, ...] = (
    *CANONICAL_LOCAL_OPTIMIZERS,
    *sorted(
        (
            ASE_MINIMA_OPTIMIZER_ALIASES
            | frozenset({"sella"})
            | SELLA_ANALYTICAL_ALIASES
            | INITIAL_HESSIAN_OPTIMIZER_ALIASES
        )
        - set(CANONICAL_LOCAL_OPTIMIZERS)
    ),
)

CLEANUP_FREQUENCY_CONFIG_KEYS: tuple[str, ...] = (
    "cleanup_frequency_optimizer",
    "cleanup_frequency_max_attempts",
    "cleanup_frequency_steps",
)


def supports_initial_hessian(optimizer_name: str) -> bool:
    """Return True if ``optimizer_name`` accepts an ``initial_hessian`` kwarg."""
    return optimizer_name.lower() in INITIAL_HESSIAN_OPTIMIZER_ALIASES


def strip_cleanup_frequency_kwargs(opt_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Remove frequency-cleanup configuration keys before constructing an optimizer."""
    for key in CLEANUP_FREQUENCY_CONFIG_KEYS:
        opt_kwargs.pop(key, None)
    return opt_kwargs


def neb_method_name(*, climb: bool) -> str:
    """Return the user-facing NEB or CI-NEB method label."""
    return "CI-NEB" if climb else "NEB"


FORBIDDEN_BACKENDS_FOR_TS: frozenset[str] = frozenset({BACKEND_MOCK})
FORBIDDEN_OPTIMIZERS_FOR_TS: frozenset[str] = (
    ASE_MINIMA_OPTIMIZER_ALIASES | NEWTON_CG_OPTIMIZER_ALIASES
)
FORBIDDEN_OPTIMIZERS_FOR_MINIMA: frozenset[str] = RFO_OPTIMIZER_ALIASES

_REQUIRE_TS_KWARG = "require_ts"


def profiler_section(profiler: Any | None, name: str) -> AbstractContextManager[Any]:
    if profiler is not None:
        return cast(AbstractContextManager[Any], profiler.profile_section(name))
    return nullcontext()


def optimizer_context(optimizer: Any) -> AbstractContextManager[Any]:
    """Use ``optimizer`` as a context manager when supported so handles close cleanly."""
    if hasattr(optimizer, "__enter__") and hasattr(optimizer, "__exit__"):
        return cast(AbstractContextManager[Any], optimizer)
    return nullcontext(optimizer)


def build_optimizer_kwargs(
    optimizer_name: str,
    explorer: Any,
    *,
    target: OptimizerKwargsTarget = "minima_local",
) -> dict[str, Any]:
    """Build default keyword arguments for local minima or TS optimizers."""
    if target == "ts":
        return prepare_ts_optimizer_kwargs(optimizer_name, explorer)
    if target == "minima_hessian":
        from famex.strategies.frequency_cleanup import (  # circular
            prepare_minima_hessian_optimizer_kwargs,
        )

        return prepare_minima_hessian_optimizer_kwargs(optimizer_name, explorer)
    opt_kwargs = dict(getattr(explorer, "optimizer_kwargs", {}) or {})
    strip_cleanup_frequency_kwargs(opt_kwargs)
    normalized_name = optimizer_name.lower()
    if is_sella_optimizer(normalized_name):
        opt_kwargs.setdefault("internal", True)
        opt_kwargs.setdefault("order", 0)
    inject_initial_hessian(
        opt_kwargs,
        explorer,
        optimizer_name=normalized_name,
        allowed_optimizers=INITIAL_HESSIAN_OPTIMIZER_ALIASES,
    )
    return opt_kwargs


def prepare_ts_optimizer_kwargs(optimizer_name: str, explorer: Any) -> dict[str, Any]:
    """Build default keyword arguments for local TS optimizers."""
    opt_kwargs = getattr(explorer, "ts_kwargs", {}) or {}
    opt_kwargs = dict(opt_kwargs)
    strip_require_ts_from_optimizer_kwargs(opt_kwargs)
    strip_cleanup_frequency_kwargs(opt_kwargs)

    normalized_name = optimizer_name.lower()
    if is_sella_optimizer(normalized_name):
        opt_kwargs.setdefault("internal", True)
        opt_kwargs.setdefault("order", 1)
        opt_kwargs.pop("hessian_method", None)
    elif normalized_name in RFO_OPTIMIZER_ALIASES:
        trust, max_trust = TRUST_RADIUS_BY_MODE["rfo"]
        opt_kwargs.setdefault("hessian_update_freq", 1)
        opt_kwargs.setdefault("hessian_method", "auto")
        opt_kwargs.setdefault("trust_radius", trust)
        opt_kwargs.setdefault("max_trust_radius", max_trust)
    elif normalized_name in TRUST_KRYLOV_OPTIMIZER_ALIASES:
        trust, max_trust = TRUST_RADIUS_BY_MODE["trust-krylov-ts"]
        opt_kwargs.setdefault("ts_search", True)
        opt_kwargs.setdefault("hessian_update_freq", 1)
        opt_kwargs.setdefault("hessian_method", "auto")
        opt_kwargs.setdefault("trust_radius", trust)
        opt_kwargs.setdefault("max_trust_radius", max_trust)
        opt_kwargs.setdefault("use_bfgs_update", False)
    elif normalized_name in TRUST_NCG_EXACT_OPTIMIZER_ALIASES:
        trust, max_trust = TRUST_RADIUS_BY_MODE["trust-ncg-exact"]
        opt_kwargs.setdefault("ts_search", True)
        opt_kwargs.setdefault("hessian_update_freq", 1)
        opt_kwargs.setdefault("hessian_method", "auto")
        opt_kwargs.setdefault("trust_radius", trust)
        opt_kwargs.setdefault("max_trust_radius", max_trust)
        opt_kwargs.setdefault("use_bfgs_update", False)

    if getattr(explorer, "force_finite_diff_hessian", False):
        if normalized_name in TRUST_REGION_TS_OPTIMIZER_ALIASES:
            opt_kwargs["hessian_method"] = "finite_differences"

    inject_initial_hessian(
        opt_kwargs,
        explorer,
        optimizer_name=normalized_name,
        allowed_optimizers=INITIAL_HESSIAN_OPTIMIZER_ALIASES,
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
) -> bool:
    """Return True only when TorchSim batched LBFGS matches serial semantics."""
    if (
        str(local_optimizer_name).strip().lower() not in LBFGS_OPTIMIZER_ALIASES
        or record_history
        or cleanup_frequencies
    ):
        return False
    calc = next((atoms.calc for atoms in atoms_seq if atoms.calc is not None), None)
    sym = molecular_symmetry_from_calculator(calc)
    if sym is not None and sym.should_project:
        return False
    if any(getattr(atoms, "constraints", None) for atoms in atoms_seq):
        return False
    if getattr(explorer, "constraints", None):
        return False
    if getattr(explorer, "optimizer_kwargs", None):
        return False
    return initial_hessian is None and getattr(explorer, "initial_hessian", None) is None


def try_batched_minima_lbfgs(
    explorer: Any,
    atoms_seq: Sequence[Atoms],
    *,
    fmax: float,
    steps: int,
    local_optimizer_name: str = "lbfgs",
    record_history: bool = False,
    cleanup_frequencies: bool = False,
    initial_hessian: Any = None,
) -> tuple[list[Atoms], list[bool], list[int]] | None:
    """Run TorchSim batched LBFGS when eligible, preserving calculator attachments."""
    atoms_list = list(atoms_seq)
    if not can_use_batched_lbfgs(
        explorer,
        atoms_list,
        local_optimizer_name=local_optimizer_name,
        record_history=record_history,
        cleanup_frequencies=cleanup_frequencies,
        initial_hessian=initial_hessian,
    ):
        return None
    from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

    calc = next((atoms.calc for atoms in atoms_list if atoms.calc is not None), None)
    batched = try_optimize_independent_lbfgs(calc, atoms_list, fmax=fmax, max_steps=steps)
    if batched is None:
        return None
    optimized, converged_flags, steps_taken = batched
    for src, dst in zip(atoms_list, optimized, strict=True):
        if dst.calc is None and src.calc is not None:
            dst.calc = src.calc
    return list(optimized), converged_flags, steps_taken


def preflight_band_path(
    path: Sequence[Atoms],
    explorer: Any,
    *,
    method_name: str,
) -> None:
    """Validate band length and attach calculators before NEB/CI-NEB runs."""
    if len(path) < 3:
        logger.debug(
            "%s requires at least 3 images (npoints >= 3), got %d",
            method_name,
            len(path),
        )
        msg = f"{method_name} requires at least 3 images (npoints >= 3)"
        raise ValueError(msg)

    if explorer is not None:
        PathManager.attach_calculators(explorer, path)
        if any(getattr(img, "calc", None) is None for img in path):
            logger.debug(
                "Failed to attach calculators to %s images. Check backend/model availability.",
                method_name,
            )
            raise RuntimeError(
                f"Failed to attach calculators to {method_name} images. "
                "Check backend/model availability.",
            )


def interpolate_and_preflight(
    atoms_list: Sequence[Atoms],
    explorer: Any,
    *,
    npoints: int,
    method: str,
    method_name: str,
) -> list[Atoms]:
    """Interpolate endpoints then run band preflight (shared by TS guess strategies)."""
    prepared_endpoints = PathManager.prepare_constrained_endpoints(explorer, atoms_list)
    path_mgr = PathManager(prepared_endpoints)
    path = path_mgr.interpolate(npoints=npoints, method=method)
    preflight_band_path(path, explorer, method_name=method_name)
    return list(path)


def refine_ts_guess_workflow(
    strategy: Any,
    ts_guess: Atoms,
    *,
    fmax: float,
    steps: int,
    local_optimizer_name: str,
    calculate_frequencies: bool,
    validate_ts: bool,
    ts_run_kwargs: dict[str, Any],
    prepare_result_kwargs: dict[str, Any] | None = None,
    record_history: bool = False,
    search_path: Sequence[Atoms] | None = None,
    ts_strategy_cls: type[Any] | None = None,
    initial_steps_taken: int = 0,
) -> dict[str, Any]:
    """TS guess → local TS optimization → validate → result assembly."""
    if ts_strategy_cls is None:
        from famex.strategies.ts import LocalTSStrategy

        resolved_ts_cls: type[Any] = LocalTSStrategy
    else:
        resolved_ts_cls = ts_strategy_cls

    ts_strategy = resolved_ts_cls(
        strategy.explorer,
        profiler=getattr(strategy, "profiler", None),
    )
    ts_result = ts_strategy.run(
        [ts_guess],
        fmax=fmax,
        steps=steps,
        local_optimizer_name=local_optimizer_name,
        calculate_frequencies=calculate_frequencies,
        record_history=record_history,
        **ts_run_kwargs,
    )

    optimized_atoms = ts_result["optimized_atoms"]
    raw_steps = ts_result.get("steps_taken")
    local_steps = 0 if raw_steps is None else int(raw_steps)
    steps_taken = int(initial_steps_taken) + local_steps

    extra = prepare_result_kwargs or {}
    if isinstance(optimized_atoms, Atoms) or (
        isinstance(optimized_atoms, list) and all(isinstance(a, Atoms) for a in optimized_atoms)
    ):
        result = strategy.prepare_result(
            optimized_atoms,
            steps_taken=steps_taken,
            converged=ts_result["converged"],
            **extra,
        )
    else:
        raise TypeError(
            f"TS strategy returned unexpected optimized_atoms type: {type(optimized_atoms)!r}"
        )

    finalize_ts_frequency_result(
        result,
        optimized_atoms if isinstance(optimized_atoms, Atoms) else None,
        strategy.explorer,
        ts_result=ts_result,
        validate_ts=validate_ts and (calculate_frequencies or isinstance(optimized_atoms, Atoms)),
    )
    if record_history:
        if search_path:
            result["search_path"] = [image.copy() for image in search_path]
        take_optimization_trajectory(result, ts_result)
    return cast(dict[str, Any], strategy._merge_profiler_results(result))


def force_fd_frequency_kwargs(explorer: Any) -> Callable[[Atoms], dict[str, Any]]:
    force_fd = bool(getattr(explorer, "force_finite_diff_hessian", False))

    def prepare_frequency_kwargs(_atoms: Atoms) -> dict[str, Any]:
        return {"method": "finite_differences"} if force_fd else {}

    return prepare_frequency_kwargs


def resolve_require_ts(require_ts: bool | None, explorer: Any) -> bool:
    """Resolve ``require_ts`` from the argument or ``explorer.ts_kwargs``."""
    if require_ts is not None:
        return bool(require_ts)
    explorer_ts_kwargs = getattr(explorer, "ts_kwargs", None) or {}
    return bool(explorer_ts_kwargs.get(_REQUIRE_TS_KWARG, False))


def strip_require_ts_from_optimizer_kwargs(opt_kwargs: dict[str, Any]) -> dict[str, Any]:
    opt_kwargs.pop(_REQUIRE_TS_KWARG, None)
    return opt_kwargs


def ts_has_one_imaginary_mode(freq_analysis: dict[str, Any] | None) -> bool:
    if not freq_analysis:
        return False
    raw_ts = freq_analysis.get("ts_analysis")
    ts_info: dict[str, Any] = raw_ts if isinstance(raw_ts, dict) else {}
    n_imaginary: int | None = None
    if freq_analysis.get("n_imaginary_frequencies") is not None:
        n_imaginary = int(freq_analysis["n_imaginary_frequencies"])
    if n_imaginary is None and ts_info.get("n_imaginary_frequencies") is not None:
        n_imaginary = int(ts_info["n_imaginary_frequencies"])
    if n_imaginary is not None:
        return n_imaginary == 1
    if freq_analysis.get("is_ts") is True:
        return True
    return ts_info.get("is_transition_state") is True


def enforce_require_ts(
    *,
    require_ts: bool,
    atoms: Atoms | None,
    explorer: Any,
    freq_analysis: dict[str, Any] | None = None,
    check_converged: bool | None = None,
    temperature: float = STANDARD_TEMPERATURE_K,
) -> dict[str, Any] | None:
    """Raise if ``require_ts`` and the structure is not a first-order saddle.

    When ``check_converged`` is ``False``, treat failed local refinement as an
    error. ``None``/``True`` skips that check. Returns ``freq_analysis``,
    computing it via ``explorer.calculate_frequencies`` when missing.
    """
    if not require_ts:
        return freq_analysis

    errors: list[str] = []
    if check_converged is False:
        errors.append("Local TS refinement failed to converge.")

    if freq_analysis is None and atoms is not None and explorer is not None:
        freq_analysis = explorer.calculate_frequencies(
            atoms=atoms,
            temperature=temperature,
            save_hessian=False,
        )

    if freq_analysis is None:
        errors.append("Frequency analysis unavailable for TS validation.")
    elif not ts_has_one_imaginary_mode(freq_analysis):
        errors.append(
            "Refined structure is not a first-order saddle "
            "(vibrational characterization failed: need exactly one imaginary mode)."
        )

    if errors:
        raise RuntimeError("TS validation failed with require_ts=True:\n- " + "\n- ".join(errors))
    return freq_analysis


def validate_ts_structure(
    atoms: Atoms,
    explorer: Any,
    threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    return_hessian: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], Any]:
    from famex.analysis.frequency import FrequencyAnalysis

    if getattr(atoms, "calc", None) is None:
        explorer._create_and_attach_calculator(atoms, needs_hessian=True)

    hessian_method = (
        "finite_differences" if getattr(explorer, "force_finite_diff_hessian", False) else "auto"
    )
    freq_analysis = FrequencyAnalysis(
        atoms=atoms,
        calculator=atoms.calc,
        verbose=0,
        respect_constraints=True,
    )
    freq_analysis.calculate_hessian(method=hessian_method)
    freq_analysis.diagonalize_hessian()

    validation_result = freq_analysis.is_transition_state(threshold=threshold)
    if not validation_result["is_transition_state"]:
        n_imaginary = validation_result["n_imaginary_frequencies"]
        assessment = validation_result["assessment"]

        logger.warning(
            "TS validation failed: %s. Expected exactly 1 imaginary frequency, "
            "found %d imaginary frequencies.",
            assessment,
            n_imaginary,
        )

        imaginary_freqs = validation_result.get("imaginary_frequencies")
        if imaginary_freqs and isinstance(imaginary_freqs, list | tuple):
            logger.debug(
                "Imaginary frequencies (cm^-1): %s",
                [f"{f:.1f}" for f in imaginary_freqs],
            )
    else:
        logger.info("TS validation passed: structure has exactly 1 imaginary frequency")

    if return_hessian:
        return validation_result, freq_analysis
    return validation_result


def _validate_minima_optimizer(
    optimizer_name: str,
    *,
    context: str = "minima optimization",
) -> None:
    normalized_name = (optimizer_name or "").strip().lower()
    if normalized_name in FORBIDDEN_OPTIMIZERS_FOR_MINIMA:
        msg = (
            f"Optimizer '{optimizer_name}' is a saddle-point (transition-state) optimizer "
            f"and is not suitable for {context}. Use 'lbfgs', 'bfgs', 'fire', 'sella', "
            "'trust-krylov', 'trust-ncg', 'trust-exact', or 'newton-cg' instead."
        )
        raise ValueError(msg)


def _validate_ts_optimization_setup(backend: str, optimizer_name: str) -> None:
    if backend.lower() in FORBIDDEN_BACKENDS_FOR_TS:
        msg = (
            f"Backend '{backend}' is not suitable for transition state optimization. "
            f"Use a real ML potential backend (uma, aimnet2, mace, so3lr) instead."
        )
        raise ValueError(msg)

    normalized_name = optimizer_name.lower()
    if normalized_name in FORBIDDEN_OPTIMIZERS_FOR_TS:
        msg = (
            f"Optimizer '{optimizer_name}' is not suitable for transition state "
            "optimization. Use 'sella', 'sella-analytical', 'rfo', or a SciPy trust-region "
            "TS optimizer "
            "('trust-krylov', 'trust-ncg', 'trust-exact') for TS searches."
        )
        raise ValueError(msg)


def _get_local_optimizer_class(name: str) -> type[Any]:
    name = (name or "").lower()

    from famex.optimizers.ase_wrappers import get_verbose_ase_optimizer_class

    wrapper_cls = get_verbose_ase_optimizer_class(name)
    if wrapper_cls is not None:
        return wrapper_cls

    if name in TRUST_KRYLOV_OPTIMIZER_ALIASES:
        from famex.optimizers.scipy_optimizers import TrustKrylov

        return TrustKrylov
    if name in RFO_OPTIMIZER_ALIASES:
        from famex.optimizers.rfo_optimizer import RFOTransitionState

        return RFOTransitionState
    if name in TRUST_NCG_EXACT_OPTIMIZER_ALIASES - TRUST_EXACT_ONLY_OPTIMIZER_ALIASES:
        from famex.optimizers.scipy_optimizers import TrustNCG

        return TrustNCG
    if name in TRUST_EXACT_ONLY_OPTIMIZER_ALIASES:
        from famex.optimizers.scipy_optimizers import TrustExact

        return TrustExact
    if name in NEWTON_CG_OPTIMIZER_ALIASES:
        from famex.optimizers.scipy_optimizers import NewtonCG

        return NewtonCG

    msg = f"Unknown optimizer name: {name}"
    raise ValueError(msg)


def _run_local_optimization_common(
    strategy: Any,
    atoms_list: Sequence[Atoms],
    fmax: float,
    steps: int,
    local_optimizer_name: str,
    verbose: int,
    calculate_frequencies: bool,
    temperature: float,
    prepare_optimizer_kwargs: Callable[[str, Any], dict[str, Any]],
    post_optimization_hook: Callable[[Any, Atoms, dict[str, Any]], None] | None = None,
    validation_hook: Callable[[list[Atoms]], list[dict[str, Any] | None]] | None = None,
    prepare_frequency_kwargs: Callable[[Atoms], dict[str, Any]] | None = None,
    result_key_name: str = "is_minimum",
    log_prefix: str = "optimization",
    cleanup_frequencies: bool = False,
    stationary_point_target: Literal["minima", "ts"] = "minima",
    prepare_cleanup_optimizer_kwargs: Callable[[str, Any], dict[str, Any]] | None = None,
    record_history: bool = False,
    require_ts: bool | None = None,
) -> dict[str, Any]:
    """Execute common local optimization pattern for minima and TS."""
    atoms_list = list(atoms_list)
    strategy.validate_inputs(atoms_list)

    if strategy.profiler is not None:
        strategy.profiler.snapshot_memory()

    logger.info("Starting local %s optimization with %s", log_prefix, local_optimizer_name)
    logger.info("Force threshold: %s eV/Å, Max steps: %s", fmax, steps)

    opt_class = _get_local_optimizer_class(local_optimizer_name)
    single_input = len(atoms_list) == 1

    results = []
    step_counts = []
    converged_flags = []
    optimization_trajectory: list[Atoms] = []

    needs_hessian = (
        strategy.explorer._needs_hessian(
            calculate_frequencies=calculate_frequencies,
            cleanup_frequencies=cleanup_frequencies,
            local_optimizer_name=local_optimizer_name,
            require_ts=require_ts,
            stationary_point_target=stationary_point_target,
        )
        or validation_hook is not None
    )
    opt_kwargs_base = prepare_optimizer_kwargs(local_optimizer_name, strategy.explorer)
    opt_kwargs_base.setdefault("verbose", verbose)
    if strategy.profiler is not None:
        opt_kwargs_base["profiler"] = strategy.profiler

    for image_index, atoms in enumerate(atoms_list):
        atoms_copy = atoms.copy()

        with profiler_section(strategy.profiler, "calculator_setup"):
            strategy.explorer._create_and_attach_calculator(
                atoms_copy,
                needs_hessian=needs_hessian,
            )
            strategy.explorer._apply_constraints(atoms_copy)

        opt_kwargs = dict(opt_kwargs_base)
        opt = opt_class(atoms_copy, **opt_kwargs)
        if record_history:
            image_tag = image_index if len(atoms_list) > 1 else None
            attach_step_recorder(opt, atoms_copy, optimization_trajectory, image=image_tag)

        with optimizer_context(opt), profiler_section(strategy.profiler, "optimization"):
            opt.run(fmax=fmax, steps=steps)

        steps_taken = StrategyUtils.get_step_count(opt)
        converged = StrategyUtils.get_convergence_status(opt, atoms_copy)

        if post_optimization_hook is not None:
            post_optimization_hook(opt, atoms_copy, opt_kwargs)

        if strategy.profiler is not None and steps_taken is not None:
            strategy.profiler.increment_call("optimizer_steps", steps_taken)

        results.append(atoms_copy)
        step_counts.append(steps_taken)
        converged_flags.append(converged)

    if single_input and results:
        converged = bool(converged_flags[0])
        steps_taken = step_counts[0]
        logger.info(
            "%s optimization completed: converged=%s, steps=%s",
            log_prefix,
            converged,
            steps_taken,
        )
    else:
        total_converged = sum(converged_flags)
        total_structures = len(converged_flags)
        logger.info(
            "%s optimization completed: %s/%s structures converged",
            log_prefix,
            total_converged,
            total_structures,
        )

    frequency_results: list[dict[str, Any] | None] = []
    cleanup_summaries: list[dict[str, Any] | None] = []

    if cleanup_frequencies:
        if prepare_cleanup_optimizer_kwargs is None:
            msg = "prepare_cleanup_optimizer_kwargs is required when cleanup_frequencies=True"
            raise ValueError(msg)

        from famex.strategies.frequency_cleanup import run_frequency_cleanup

        for idx, atoms_copy in enumerate(results):
            with profiler_section(strategy.profiler, "frequency_cleanup"):
                atoms_copy, freq_result, cleanup_steps, cleanup_summary = run_frequency_cleanup(
                    atoms_copy,
                    strategy.explorer,
                    target=stationary_point_target,
                    fmax=fmax,
                    temperature=temperature,
                    verbose=verbose,
                    prepare_optimizer_kwargs=prepare_cleanup_optimizer_kwargs,
                    prepare_frequency_kwargs=prepare_frequency_kwargs,
                    profiler=strategy.profiler,
                )
            results[idx] = atoms_copy
            step_counts[idx] = (step_counts[idx] or 0) + cleanup_steps
            if not cleanup_summary.get("skipped", False) and "converged" in cleanup_summary:
                converged_flags[idx] = bool(cleanup_summary["converged"])
            frequency_results.append(freq_result)
            cleanup_summaries.append(cleanup_summary)
    elif calculate_frequencies:
        with profiler_section(strategy.profiler, "frequency_analysis"):
            for atoms_copy in results:
                freq_kwargs = {
                    "atoms": atoms_copy,
                    "temperature": temperature,
                    "save_hessian": False,
                }
                if prepare_frequency_kwargs is not None:
                    custom_kwargs = prepare_frequency_kwargs(atoms_copy)
                    freq_kwargs.update(custom_kwargs)
                freq_result = strategy.explorer.calculate_frequencies(**freq_kwargs)
                frequency_results.append(freq_result)
        cleanup_summaries = [None] * len(results)
    else:
        frequency_results = [None] * len(results)
        cleanup_summaries = [None] * len(results)

    if validation_hook is not None:
        with profiler_section(strategy.profiler, "validation"):
            validation_results = validation_hook(results)
    else:
        validation_results = [None] * len(results)

    recorded: dict[str, list[Atoms]] = {}
    if optimization_trajectory:
        recorded["optimization_trajectory"] = optimization_trajectory

    if single_input and results:
        result = strategy.prepare_result(
            results[0],
            steps_taken=0 if step_counts[0] is None else step_counts[0],
            converged=bool(converged_flags[0]),
            **recorded,
        )
        if validation_results[0] is not None:
            result["ts_validation"] = validation_results[0]
        if frequency_results[0] is not None:
            result["frequency_analysis"] = frequency_results[0]
            result[result_key_name] = frequency_results[0].get(result_key_name)
            result["free_energy_correction"] = read_free_energy_correction(frequency_results[0])
        if cleanup_summaries[0] is not None:
            result["frequency_cleanup"] = cleanup_summaries[0]
    else:
        result = strategy.prepare_result(
            results,
            steps_taken=[0 if s is None else s for s in step_counts],
            converged=[bool(c) for c in converged_flags],
            **recorded,
        )
        if any(v is not None for v in validation_results):
            result["ts_validation"] = validation_results
        if any(f is not None for f in frequency_results):
            result["frequency_analysis"] = frequency_results
            result[result_key_name] = [
                f.get(result_key_name) if f is not None else None for f in frequency_results
            ]
            result["free_energy_correction"] = [
                read_free_energy_correction(f) for f in frequency_results
            ]
        if any(summary is not None for summary in cleanup_summaries):
            result["frequency_cleanup"] = cleanup_summaries

    merged_result = strategy._merge_profiler_results(result)
    return cast(dict[str, Any], merged_result)


def copy_labeled_frame(atoms: Atoms, **tags: int) -> Atoms:
    frame = atoms.copy()
    info = dict(frame.info or {})
    info.update(tags)
    frame.info = info
    return cast(Atoms, frame)


def attach_step_recorder(
    optimizer: Any,
    atoms: Atoms,
    frames: list[Atoms],
    image: int | None = None,
) -> None:
    """Record a copy of ``atoms`` each time ``optimizer`` notifies observers.

    ASE wrappers notify on the wrapped optimizer, so the observer is attached
    there when that object exists.
    """
    target = getattr(optimizer, "wrapped_optimizer", optimizer)
    attach = getattr(target, "attach", None)
    if not callable(attach):
        logger.warning(
            "Optimizer %s cannot record geometry history",
            type(target).__name__,
        )
        return

    counter = {"step": 0}

    def _record() -> None:
        tags = {"step": counter["step"]}
        if image is not None:
            tags["image"] = image
        frames.append(copy_labeled_frame(atoms, **tags))
        counter["step"] += 1

    attach(_record)


def take_optimization_trajectory(result: dict[str, Any], source: dict[str, Any]) -> None:
    frames = source.get("optimization_trajectory")
    if isinstance(frames, list) and frames:
        result["optimization_trajectory"] = frames


def merge_ts_frequency_fields(result: dict[str, Any], ts_result: dict[str, Any]) -> None:
    if "frequency_cleanup" in ts_result:
        result["frequency_cleanup"] = ts_result["frequency_cleanup"]
    if "frequency_analysis" not in ts_result:
        return
    result["frequency_analysis"] = ts_result["frequency_analysis"]
    result["is_ts"] = ts_result.get("is_ts")
    result["free_energy_correction"] = ts_result.get("free_energy_correction")


def _ts_validation_from_frequency_analysis(freq_analysis: dict[str, Any]) -> dict[str, Any]:
    ts_info = freq_analysis.get("ts_analysis")
    if isinstance(ts_info, dict):
        return ts_info
    return {
        "is_transition_state": bool(freq_analysis.get("is_ts")),
        "n_imaginary_frequencies": freq_analysis.get("n_imaginary_frequencies"),
    }


def _freq_analysis_from_ts_validation(ts_validation: Any) -> dict[str, Any] | None:
    if not isinstance(ts_validation, dict) or "n_imaginary_frequencies" not in ts_validation:
        return None
    return {
        "n_imaginary_frequencies": ts_validation["n_imaginary_frequencies"],
        "is_ts": ts_validation.get("is_transition_state"),
        "ts_analysis": ts_validation,
    }


def _as_freq_dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def finalize_ts_frequency_result(
    result: dict[str, Any],
    atoms: Atoms | None,
    explorer: Any,
    *,
    ts_result: dict[str, Any] | None = None,
    validate_ts: bool = False,
    require_ts: bool = False,
    freq_analysis: dict[str, Any] | None = None,
    check_converged: bool | None = None,
    temperature: float = STANDARD_TEMPERATURE_K,
    publish_frequency_fields: bool = False,
) -> dict[str, Any] | None:
    if ts_result is not None:
        merge_ts_frequency_fields(result, ts_result)
        freq_analysis = freq_analysis or _as_freq_dict(ts_result.get("frequency_analysis"))
    freq_analysis = freq_analysis or _as_freq_dict(result.get("frequency_analysis"))

    if validate_ts and not require_ts:
        if freq_analysis is not None:
            result["ts_validation"] = _ts_validation_from_frequency_analysis(freq_analysis)
        elif atoms is not None and "ts_validation" not in result:
            validation = validate_ts_structure(atoms, explorer)
            if isinstance(validation, dict):
                result["ts_validation"] = validation

    validation_stub = (
        None
        if freq_analysis is not None
        else _freq_analysis_from_ts_validation(result.get("ts_validation"))
    )
    enforced_freq = enforce_require_ts(
        require_ts=require_ts,
        atoms=atoms,
        explorer=explorer,
        freq_analysis=freq_analysis if freq_analysis is not None else validation_stub,
        check_converged=check_converged,
        temperature=temperature,
    )
    if freq_analysis is None and enforced_freq is not None and enforced_freq is not validation_stub:
        freq_analysis = enforced_freq
    if validate_ts and "ts_validation" not in result:
        if freq_analysis is not None:
            result["ts_validation"] = _ts_validation_from_frequency_analysis(freq_analysis)
        elif atoms is not None:
            validation = validate_ts_structure(atoms, explorer)
            if isinstance(validation, dict):
                result["ts_validation"] = validation
    if freq_analysis is not None and (publish_frequency_fields or require_ts):
        result["frequency_analysis"] = freq_analysis
        result["is_ts"] = freq_analysis.get("is_ts")
        result["free_energy_correction"] = read_free_energy_correction(freq_analysis)
    return freq_analysis

"""Shared helpers, utilities, and workflows for optimization strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, overload

from ase import Atoms

if TYPE_CHECKING:
    from famex.analysis.frequency import FrequencyAnalysis

from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    STANDARD_TEMPERATURE_K,
)
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.backends.constants import FORBIDDEN_BACKENDS_FOR_TS
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import (
    profiler_from_calculator,
    wrap_calculator_with_profiler,
)
from famex.optimizers.constants import (
    FORBIDDEN_OPTIMIZERS_FOR_MINIMA,
    FORBIDDEN_OPTIMIZERS_FOR_TS,
    HESSIAN_OPTIMIZERS,
    canonicalize_optimizer_name,
)
from famex.strategies.kwargs_policy import (
    LOCAL_TS_FORWARD_KEYS,
    pick_pass_through_kwargs,
    take_allowed_kwargs,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    is_finite_number,
    require_int_at_least,
    require_positive_float,
    resolve_optional_param,
)

logger = get_famex_logger(__name__)

StationaryPointTarget = Literal["minima", "ts"]

_ASE_LOCAL_OPTIMIZERS: frozenset[str] = frozenset(
    {"lbfgs", "bfgs", "fire", "sella", "sella-analytical"}
)


def sum_step_counts(raw_steps: Any) -> int:
    """Sum finite integer step counts from a scalar or sequence."""
    items = raw_steps if isinstance(raw_steps, list | tuple) else (raw_steps,)
    return sum(int(s) for s in items if is_finite_number(s))


def resolve_frequency_options(
    explorer: Any, run_extra: Mapping[str, Any], cleanup_frequencies: bool | None = None
) -> tuple[float, bool]:
    """Resolve ``(temperature, cleanup_frequencies)`` from run kwargs and explorer defaults."""
    temperature = resolve_optional_param(
        run_extra.get("temperature"), STANDARD_TEMPERATURE_K, require_positive_float, "temperature"
    )
    raw_cleanup = (
        run_extra.get("cleanup_frequencies") if cleanup_frequencies is None else cleanup_frequencies
    )
    return temperature, bool(
        getattr(explorer, "cleanup_frequencies", False) if raw_cleanup is None else raw_cleanup
    )


def resolve_require_ts(explorer: Any, require_ts: bool | None) -> bool:
    """Resolve ``require_ts`` flag from explicit argument or ``explorer.ts_kwargs``."""
    return bool(
        (getattr(explorer, "ts_kwargs", None) or {}).get("require_ts", False)
        if require_ts is None
        else require_ts
    )


def get_step_count(optimizer: Any) -> int | None:
    """Return the integer step count recorded on ``optimizer``, or ``None``."""
    raw = (
        optimizer.get_number_of_steps()
        if hasattr(optimizer, "get_number_of_steps")
        else getattr(optimizer, "nsteps", None)
    )
    return int(raw) if is_finite_number(raw) else None


def get_convergence_status(optimizer: Any) -> bool:
    """Return the boolean convergence status reported by ``optimizer``."""
    converged_attr = getattr(optimizer, "converged", None)
    return bool(converged_attr()) if callable(converged_attr) else bool(converged_attr)


def warn_if_constraints_ignored(explorer: Any, atoms_seq: Sequence[Atoms], context: str) -> None:
    if getattr(explorer, "constraints", None) or any(
        getattr(a, "constraints", None) for a in atoms_seq
    ):
        logger.warning("Constraints are not enforced during %s and will be ignored.", context)


def resolve_and_validate_minima_optimizer(
    name: Any,
    *,
    context: str,
    default: str | None = None,
) -> str:
    """Resolve and validate a local minima optimizer name."""
    opt = canonicalize_optimizer_name(
        None if name is None else str(name), target="minima", default=default
    )
    if opt in FORBIDDEN_OPTIMIZERS_FOR_MINIMA:
        from famex.core.exceptions import ConfigurationError

        raise ConfigurationError(
            f"Optimizer '{opt}' is a saddle-point (transition-state) optimizer "
            f"and is not suitable for {context}. Use 'lbfgs', 'bfgs', 'fire', 'sella', "
            "'trust-krylov', 'trust-ncg', 'trust-exact', or 'newton-cg' instead."
        )
    return opt


def run_frequency_analysis_for_atoms(
    atoms: Atoms,
    explorer: Any,
    *,
    temperature: float = STANDARD_TEMPERATURE_K,
    save_hessian: bool = False,
) -> dict[str, Any] | None:
    """Invoke ``explorer.calculate_frequencies`` for ``atoms`` with consistent kwargs."""
    raw = explorer.calculate_frequencies(
        atoms=atoms,
        temperature=temperature,
        save_hessian=save_hessian,
    )
    return raw if isinstance(raw, dict) else None


def run_single_point_frequencies_no_cleanup(
    atoms: Atoms,
    explorer: Any,
    *,
    calculate_frequencies: bool,
    cleanup_frequencies: bool,
    temperature: float = STANDARD_TEMPERATURE_K,
    context: str,
    target_dict: dict[str, Any] | None = None,
    result_key: str = "is_minimum",
    profiler: Any | None = None,
) -> dict[str, Any] | None:
    """Compute single-point frequencies without mode-following cleanup, warning if requested."""
    if cleanup_frequencies:
        logger.warning(
            "cleanup_frequencies=True requested for %s; "
            "computing frequencies without mode-following cleanup.",
            context,
        )
    if not (calculate_frequencies or cleanup_frequencies) or explorer is None:
        return None
    with profiler_section(profiler, "frequency_analysis"):
        freq_result = run_frequency_analysis_for_atoms(
            atoms, explorer, temperature=temperature, save_hessian=False
        )
    if target_dict is not None:
        attach_frequency_fields(target_dict, freq_result, result_key=result_key)
    return freq_result


def profiler_section(profiler: Any | None, name: str) -> AbstractContextManager[Any]:
    return (
        cast(AbstractContextManager[Any], profiler.profile_section(name))
        if profiler is not None
        else nullcontext()
    )


def optimizer_context(optimizer: Any) -> AbstractContextManager[Any]:
    if hasattr(optimizer, "__enter__") and hasattr(optimizer, "__exit__"):
        return cast(AbstractContextManager[Any], optimizer)
    return nullcontext(optimizer)


class InterpolatedPath(NamedTuple):
    """Interpolated image sequence paired with iterative-interpolator convergence status."""

    images: list[Atoms]
    converged: bool


def interpolate_and_preflight(
    atoms_list: Sequence[Atoms],
    explorer: Any,
    *,
    npoints: int,
    method: str,
    method_name: str,
    profiler: Any | None = None,
    attach_calculators: bool = True,
) -> InterpolatedPath:
    """Interpolate endpoints, optionally attach calculators, and preserve convergence status."""
    prepared_endpoints = PathManager.prepare_constrained_endpoints(explorer, atoms_list)
    manager = PathManager(prepared_endpoints)
    with profiler_section(profiler, "interpolation"):
        path: list[Atoms] = list(manager.interpolate(npoints=npoints, method=method))
    interp_converged = True if manager.last_converged is None else bool(manager.last_converged)
    if not attach_calculators:
        return InterpolatedPath(path, interp_converged)
    if explorer is not None:
        with profiler_section(profiler, "calculator_setup"):
            PathManager.attach_calculators(explorer, path)
            if any(img.calc is None for img in path):
                raise RuntimeError(
                    f"Failed to attach calculators to {method_name} images. "
                    "Check backend/model availability."
                )
    if profiler is not None:
        for img in path:
            wrap_calculator_with_profiler(img, profiler)
    return InterpolatedPath(path, interp_converged)


@dataclass(frozen=True)
class TSRunSetup:
    """Validated TS strategy preamble shared across multi-structure TS workflows."""

    fmax: float
    steps: int
    refinement_steps: int
    refinement_fmax: float
    local_optimizer_name: str
    record_history: bool
    run_extra: dict[str, Any]


def resolve_verbose(explorer: Any, run_extra: Mapping[str, Any]) -> int:
    """Resolve effective verbosity from ``run_extra['verbose']`` or ``explorer.verbose``."""
    raw = run_extra.get("verbose")
    return int(getattr(explorer, "verbose", 1) if raw is None else raw)


def prepare_ts_run(
    strategy: Any,
    atoms_list: Sequence[Atoms],
    *,
    fmax: float,
    steps: int,
    kwargs: Mapping[str, Any],
    allowed_keys: frozenset[str],
    context: str,
    ts_refinement_steps: Any = None,
    ts_refinement_fmax: Any = None,
    default_refinement_fmax: float | None = None,
    validate_ts_setup: bool = True,
    exact_count: int | None = None,
    exact_count_label: str | None = None,
) -> TSRunSetup:
    """Validate inputs, kwargs, refinement parameters, and TS optimizer setup."""
    strategy.validate_inputs(atoms_list)
    if exact_count is not None and len(atoms_list) != exact_count:
        label = exact_count_label or context
        raise ValueError(
            f"{label} requires exactly {exact_count} structures, got {len(atoms_list)}"
        )
    fmax_val = require_positive_float("fmax", fmax)
    steps_val = require_int_at_least("steps", steps, 0)
    run_extra = take_allowed_kwargs(kwargs, allowed_keys, context=context)
    ref_steps = resolve_optional_param(
        ts_refinement_steps, steps_val, require_int_at_least, "ts_refinement_steps"
    )
    ref_fmax = resolve_optional_param(
        ts_refinement_fmax,
        fmax_val if default_refinement_fmax is None else default_refinement_fmax,
        require_positive_float,
        "ts_refinement_fmax",
    )
    local_optimizer_name = (
        resolve_and_validate_ts_setup(strategy.explorer, run_extra) if validate_ts_setup else ""
    )
    return TSRunSetup(
        fmax=fmax_val,
        steps=steps_val,
        refinement_steps=ref_steps,
        refinement_fmax=ref_fmax,
        local_optimizer_name=local_optimizer_name,
        record_history=bool(run_extra.get("record_history", False)),
        run_extra=run_extra,
    )


def run_ts_refinement(
    strategy: Any,
    setup: TSRunSetup,
    ts_guess: Atoms | Sequence[Atoms],
    *,
    calculate_frequencies: bool,
    validate_ts: bool,
    cleanup_frequencies: bool | None = None,
    require_ts: bool | None = None,
    prepare_result_kwargs: dict[str, Any] | None = None,
    search_path: Sequence[Atoms] | None = None,
    initial_steps_taken: int = 0,
    max_candidates: int = 1,
) -> dict[str, Any]:
    """Refine one or more TS guesses via local TS optimization -> validate -> assemble result."""
    from famex.strategies.local import LocalTSStrategy

    candidates = (
        [ts_guess] if isinstance(ts_guess, Atoms) else list(ts_guess)[: max(1, max_candidates)]
    )
    if not candidates:
        raise RuntimeError("TS refinement received no candidate structures")

    forwarded = pick_pass_through_kwargs(setup.run_extra, LOCAL_TS_FORWARD_KEYS)
    if cleanup_frequencies is not None:
        forwarded["cleanup_frequencies"] = cleanup_frequencies
    resolved_require_ts = resolve_require_ts(strategy.explorer, require_ts)
    temperature, effective_cleanup = resolve_frequency_options(
        strategy.explorer, forwarded, cleanup_frequencies
    )

    profiler = getattr(strategy, "profiler", None)
    ts_strategy = LocalTSStrategy(strategy.explorer, profiler=profiler)
    multi = len(candidates) > 1

    best_ts_result: dict[str, Any] | None = None
    best_is_valid_saddle = False
    best_converged = False
    total_local_steps = 0

    for rank, candidate in enumerate(candidates):
        run_kwargs = dict(forwarded)
        run_kwargs["include_explorer_hessian"] = False
        if rank > 0:
            run_kwargs.pop("initial_hessian", None)
            logger.info("Trying fallback TS candidate #%d", rank + 1)
        run_kwargs["require_ts"] = False
        ts_result = ts_strategy.run(
            [candidate],
            fmax=setup.refinement_fmax,
            steps=setup.refinement_steps,
            local_optimizer_name=setup.local_optimizer_name,
            validate_ts=False,
            calculate_frequencies=(True if multi else calculate_frequencies),
            record_history=setup.record_history,
            **run_kwargs,
        )
        total_local_steps += sum_step_counts(ts_result.get("steps_taken"))
        cand_converged = bool(ts_result.get("converged", False))
        raw_freq = ts_result.get("frequency_analysis")
        is_valid_saddle = ts_has_one_imaginary_mode(
            raw_freq if isinstance(raw_freq, dict) else None
        )

        if best_ts_result is None or (is_valid_saddle, cand_converged) > (
            best_is_valid_saddle,
            best_converged,
        ):
            best_ts_result = ts_result
            best_is_valid_saddle = is_valid_saddle
            best_converged = cand_converged
        if multi and is_valid_saddle and cand_converged:
            break

    best_ts_result = cast(dict[str, Any], best_ts_result)
    if multi and not best_is_valid_saddle:
        logger.warning(
            "TS refinement did not yield a first-order saddle; returning best-effort refined structure"
        )

    optimized_atoms = best_ts_result["optimized_atoms"]
    if not isinstance(optimized_atoms, Atoms):
        raise TypeError(
            f"TS strategy returned unexpected optimized_atoms type: {type(optimized_atoms)!r}"
        )

    result = strategy.prepare_result(
        optimized_atoms,
        steps_taken=int(initial_steps_taken) + total_local_steps,
        converged=best_ts_result["converged"],
        **(prepare_result_kwargs or {}),
    )

    precomputed_freq: dict[str, Any] | None = None
    effective_ts_result: dict[str, Any] = best_ts_result
    if multi and not (calculate_frequencies or resolved_require_ts or effective_cleanup):
        effective_ts_result = dict(best_ts_result)
        raw_best_freq = effective_ts_result.pop("frequency_analysis", None)
        if validate_ts and isinstance(raw_best_freq, dict):
            precomputed_freq = raw_best_freq
        effective_ts_result.pop("is_ts", None)
        effective_ts_result.pop("free_energy_correction", None)

    need_require_freq = resolved_require_ts and not isinstance(
        effective_ts_result.get("frequency_analysis"), dict
    )
    with profiler_section(profiler if need_require_freq else None, "frequency_analysis"):
        finalize_ts_frequency_result(
            result,
            optimized_atoms,
            strategy.explorer,
            ts_result=effective_ts_result,
            validate_ts=validate_ts,
            require_ts=resolved_require_ts,
            freq_analysis=precomputed_freq,
            check_converged=(False if not best_ts_result.get("converged") else None),
            temperature=temperature,
            publish_frequency_fields=bool(calculate_frequencies or effective_cleanup),
        )
    if setup.record_history:
        if search_path:
            result["search_path"] = [image.copy() for image in search_path]
        frames = best_ts_result.get("optimization_trajectory")
        if isinstance(frames, list) and frames:
            result["optimization_trajectory"] = frames
    return cast(dict[str, Any], strategy._merge_profiler_results(result))


def ts_has_one_imaginary_mode(freq_analysis: dict[str, Any] | None) -> bool:
    if not freq_analysis:
        return False
    ts_info = freq_analysis.get("ts_analysis")
    if isinstance(ts_info, dict):
        n_imag = ts_info.get("n_imaginary_frequencies")
        if n_imag is not None:
            return int(n_imag) == 1
        if "is_transition_state" in ts_info:
            return ts_info["is_transition_state"] is True
    return freq_analysis.get("is_ts") is True


def enforce_require_ts(
    *,
    require_ts: bool,
    atoms: Atoms | None,
    explorer: Any,
    freq_analysis: dict[str, Any] | None = None,
    check_converged: bool | None = None,
    temperature: float = STANDARD_TEMPERATURE_K,
) -> dict[str, Any] | None:
    """Raise ``TSValidationError`` if ``require_ts`` and not a first-order saddle."""
    if not require_ts:
        return freq_analysis

    errors: list[str] = []
    if check_converged is False:
        errors.append("Local TS refinement failed to converge.")
    if freq_analysis is None and atoms is not None and explorer is not None:
        freq_analysis = run_frequency_analysis_for_atoms(
            atoms, explorer, temperature=temperature, save_hessian=False
        )
    if freq_analysis is None:
        errors.append("Frequency analysis unavailable for TS validation.")
    elif not ts_has_one_imaginary_mode(freq_analysis):
        errors.append(
            "Refined structure is not a first-order saddle "
            "(vibrational characterization failed: need exactly one imaginary mode)."
        )

    if errors:
        from famex.core.exceptions import TSValidationError

        raise TSValidationError(
            "TS validation failed with require_ts=True:\n- " + "\n- ".join(errors)
        )
    return freq_analysis


def compute_diagonalized_frequencies(
    atoms: Atoms,
    explorer: Any,
    *,
    require_hessian_matrix: bool = False,
) -> Any:
    """Ensure Hessian-capable calculator on a cloned copy, compute Hessian, and diagonalize."""
    from famex.analysis.frequency import FrequencyAnalysis

    work_atoms = copy_atoms_preserving_charge_spin(atoms, copy_calc=True)
    profiler = profiler_from_calculator(atoms.calc) or getattr(explorer, "profiler", None)
    force_fd = bool(getattr(explorer, "force_finite_diff_hessian", False))
    ensure_fn = getattr(explorer, "_ensure_calculator_for_hessian", None)
    if callable(ensure_fn):
        ensure_fn(work_atoms, want_hessian_calc=not force_fd)
    elif work_atoms.calc is None:
        explorer._create_and_attach_calculator(work_atoms, needs_hessian=not force_fd)
    if profiler is not None:
        wrap_calculator_with_profiler(work_atoms, profiler)

    hessian_method = "finite_differences" if force_fd else "auto"
    freq = FrequencyAnalysis(
        atoms=work_atoms,
        calculator=work_atoms.calc,
        verbose=0,
        respect_constraints=True,
    )
    if require_hessian_matrix:
        freq.require_hessian(method=hessian_method)
        freq.diagonalize_hessian()
    elif freq.calculate_hessian(method=hessian_method) is not None:
        freq.diagonalize_hessian()
    return freq


@overload
def validate_ts_structure(
    atoms: Atoms, explorer: Any, threshold: float = ..., *, return_hessian: Literal[False] = False
) -> dict[str, Any]: ...


@overload
def validate_ts_structure(
    atoms: Atoms, explorer: Any, threshold: float = ..., *, return_hessian: Literal[True]
) -> tuple[dict[str, Any], FrequencyAnalysis]: ...


def validate_ts_structure(
    atoms: Atoms,
    explorer: Any,
    threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    *,
    return_hessian: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], FrequencyAnalysis]:
    freq_analysis = compute_diagonalized_frequencies(
        atoms, explorer, require_hessian_matrix=return_hessian
    )
    validation_result = freq_analysis.is_transition_state(threshold=threshold)
    if not validation_result["is_transition_state"]:
        logger.warning(
            "TS validation failed: %s. Expected exactly 1 imaginary frequency, "
            "found %d imaginary frequencies.",
            validation_result["assessment"],
            validation_result["n_imaginary_frequencies"],
        )
        imaginary_freqs = validation_result.get("imaginary_frequencies")
        if imaginary_freqs and isinstance(imaginary_freqs, list | tuple):
            logger.debug("Imaginary frequencies (cm^-1): %s", [f"{f:.1f}" for f in imaginary_freqs])
    else:
        logger.info("TS validation passed: structure has exactly 1 imaginary frequency")
    return (validation_result, freq_analysis) if return_hessian else validation_result


def validate_ts_optimization_setup(backend: str, optimizer_name: str) -> None:
    from famex.core.exceptions import ConfigurationError

    if backend.strip().lower() in FORBIDDEN_BACKENDS_FOR_TS:
        raise ConfigurationError(
            f"Backend '{backend}' is not suitable for transition state optimization. "
            "Use a real ML potential backend (uma, aimnet2, mace, so3lr) instead."
        )
    if (optimizer_name or "").strip().lower() in FORBIDDEN_OPTIMIZERS_FOR_TS:
        raise ConfigurationError(
            f"Optimizer '{optimizer_name}' is not suitable for transition state "
            "optimization. Use 'sella', 'sella-analytical', 'rfo', or a SciPy trust-region "
            "TS optimizer ('trust-krylov', 'trust-ncg', 'trust-exact') for TS searches."
        )


def resolve_and_validate_ts_setup(explorer: Any, run_extra: Mapping[str, Any]) -> str:
    """Resolve ``local_optimizer_name`` (mapping ``'default'``/``None`` -> ``'rfo'``) and validate TS setup."""
    raw_name = run_extra.get("local_optimizer_name")
    local_optimizer_name = canonicalize_optimizer_name(
        None if raw_name is None else str(raw_name), target="ts"
    )
    backend = getattr(explorer, "backend", None)
    validate_ts_optimization_setup(
        backend if isinstance(backend, str) else "", local_optimizer_name
    )
    return local_optimizer_name


def create_local_optimizer(
    name: str,
    atoms: Atoms,
    *,
    target: StationaryPointTarget = "minima",
    verbose: int = 1,
    profiler: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Instantiate a local minima or TS optimizer directly."""
    canon = canonicalize_optimizer_name(name, target=target)
    if canon in _ASE_LOCAL_OPTIMIZERS:
        from famex.optimizers.ase_wrappers import create_ase_optimizer

        return create_ase_optimizer(canon, atoms, verbose=verbose, profiler=profiler, **kwargs)
    if canon in HESSIAN_OPTIMIZERS:
        from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase

        kwargs.pop("ts_search", None)
        return HessianOptimizerBase(
            atoms,
            method=canon,
            ts_search=(target == "ts"),
            verbose=verbose,
            profiler=profiler,
            **kwargs,
        )
    raise ValueError(f"Unknown optimizer name: {name}")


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
    """Record a copy of ``atoms`` each time ``optimizer`` notifies observers."""
    target = getattr(optimizer, "wrapped_optimizer", optimizer)
    attach = getattr(target, "attach", None)
    if not callable(attach):
        logger.warning("Optimizer %s cannot record geometry history", type(target).__name__)
        return
    initial_step = (
        len(frames)
        if image is None
        else sum(1 for frame in frames if frame.info.get("image") == image)
    )
    counter = {"step": initial_step}

    def _record() -> None:
        tags = {"step": counter["step"]}
        if image is not None:
            tags["image"] = image
        frames.append(copy_labeled_frame(atoms, **tags))
        counter["step"] += 1

    attach(_record)


def attach_frequency_fields(
    target_dict: dict[str, Any],
    freq_result: Mapping[str, Any] | None,
    *,
    result_key: str,
) -> None:
    """Attach standard frequency-analysis fields to ``target_dict`` when present."""
    if freq_result is None:
        return
    freq_dict = freq_result if isinstance(freq_result, dict) else dict(freq_result)
    target_dict["frequency_analysis"] = freq_dict
    target_dict[result_key] = freq_dict.get(result_key)
    target_dict["free_energy_correction"] = read_free_energy_correction(freq_dict)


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
        if "frequency_cleanup" in ts_result:
            result["frequency_cleanup"] = ts_result["frequency_cleanup"]
        ts_freq = ts_result.get("frequency_analysis")
        if isinstance(ts_freq, dict):
            attach_frequency_fields(result, ts_freq, result_key="is_ts")
            result.update(
                {k: ts_result[k] for k in ("is_ts", "free_energy_correction") if k in ts_result}
            )
            if freq_analysis is None:
                freq_analysis = ts_freq
    if freq_analysis is None and isinstance(result.get("frequency_analysis"), dict):
        freq_analysis = result["frequency_analysis"]

    freq_analysis = enforce_require_ts(
        require_ts=require_ts,
        atoms=atoms,
        explorer=explorer,
        freq_analysis=freq_analysis,
        check_converged=check_converged,
        temperature=temperature,
    )

    if validate_ts and "ts_validation" not in result:
        if freq_analysis is not None:
            ts_info = freq_analysis.get("ts_analysis")
            result["ts_validation"] = (
                ts_info
                if isinstance(ts_info, dict)
                else {
                    "is_transition_state": bool(freq_analysis.get("is_ts")),
                    "n_imaginary_frequencies": None,
                }
            )
        elif atoms is not None:
            result["ts_validation"] = validate_ts_structure(atoms, explorer)

    if publish_frequency_fields or require_ts:
        attach_frequency_fields(result, freq_analysis, result_key="is_ts")
    return freq_analysis

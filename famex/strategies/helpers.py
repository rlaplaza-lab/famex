"""Shared helpers, utilities, and workflows for optimization strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    STANDARD_TEMPERATURE_K,
)
from famex.analysis.symmetry import (
    iter_unwrapped_calculators,
    molecular_symmetry_from_calculator,
    unwrap_symmetry_calculator,
)
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.backends.constants import FORBIDDEN_BACKENDS_FOR_TS
from famex.core.charge_spin import copy_atoms_preserving_charge_spin
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import (
    ProfilerCalculatorWrapper,
    unwrap_profiler_calculator,
    wrap_calculator_with_profiler,
)
from famex.optimizers.constants import (
    FORBIDDEN_OPTIMIZERS_FOR_MINIMA,
    FORBIDDEN_OPTIMIZERS_FOR_TS,
    HESSIAN_OPTIMIZERS,
    TRUST_MINIMA_HESSIAN_OPTIMIZERS,
    TRUST_REGION_TS_OPTIMIZERS,
    canonicalize_optimizer_name,
    is_sella_optimizer,
    resolve_trust_mode,
    resolve_trust_radii,
)
from famex.potentials.torchsim_batch import (
    check_calculator_batch_support,
    evaluate_atoms_batch_properties,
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

CLEANUP_FREQUENCY_CONFIG_KEYS: tuple[str, ...] = (
    "cleanup_frequency_optimizer",
    "cleanup_frequency_max_attempts",
    "cleanup_frequency_steps",
)

_REQUIRE_TS_KWARG = "require_ts"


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


class BatchBandEvaluator:
    """Stateful batch energy/force evaluator that degrades cleanly to serial on fallback."""

    def __init__(self, calculator: Any, *, enabled: bool | None = None) -> None:
        self.calculator = calculator
        self.supports_batch = (
            check_calculator_batch_support(calculator)
            if enabled is None
            else (bool(enabled) and check_calculator_batch_support(calculator))
        )

    @classmethod
    def for_images(
        cls,
        images: Sequence[Atoms],
        *,
        enabled: bool | None = None,
        profiler: Any | None = None,
    ) -> BatchBandEvaluator:
        """Build a ``BatchBandEvaluator`` sharing one calculator across ``images``."""
        if profiler is not None:
            for img in images:
                wrap_calculator_with_profiler(img, profiler)

        raw_calcs = [unwrap_profiler_calculator(img.calc) for img in images if img.calc is not None]
        calc = raw_calcs[0] if raw_calcs else None
        base_key = (
            (unwrap_symmetry_calculator(calc), molecular_symmetry_from_calculator(calc))
            if calc is not None
            else None
        )
        shared = (
            base_key is not None
            and len(raw_calcs) == len(images)
            and all(
                (unwrap_symmetry_calculator(c), molecular_symmetry_from_calculator(c)) == base_key
                for c in raw_calcs
            )
        )
        if shared:
            if profiler is not None:
                calc = ProfilerCalculatorWrapper(calc, profiler)
            elif all(img.calc is images[0].calc for img in images):
                calc = images[0].calc
            elif isinstance(images[0].calc, ProfilerCalculatorWrapper) and all(
                isinstance(img.calc, ProfilerCalculatorWrapper)
                and img.calc.profiler is images[0].calc.profiler
                for img in images
            ):
                calc = ProfilerCalculatorWrapper(calc, images[0].calc.profiler)
        return cls(calc, enabled=(False if not shared else enabled))

    def evaluate(
        self,
        images: Sequence[Atoms],
        *,
        allow_batch: bool = True,
    ) -> tuple[list[float], list[np.ndarray]]:
        path = list(images)
        use_batch = self.supports_batch and allow_batch
        batch_entries = evaluate_atoms_batch_properties(
            path,
            self.calculator,
            properties=("energy", "forces"),
            supports_batch=use_batch,
        )
        if batch_entries is not None:
            return (
                [float(item["energy"]) for item in batch_entries],
                [np.asarray(item["forces"], dtype=np.float64) for item in batch_entries],
            )
        if use_batch:
            self.supports_batch = False
        energies: list[float] = []
        forces_list: list[np.ndarray] = []
        for atoms in path:
            forces_list.append(np.asarray(atoms.get_forces(), dtype=np.float64))
            energies.append(float(atoms.get_potential_energy()))
        return energies, forces_list


def resolve_and_validate_minima_optimizer(
    name: Any,
    *,
    context: str,
    default: str | None = None,
) -> str:
    """Resolve and validate a local minima optimizer name."""
    raw = None if name is None else str(name)
    opt = canonicalize_optimizer_name(raw, target="minima", default=default)
    _validate_minima_optimizer(opt, context=context)
    return opt


def coerce_step_count(value: Any) -> int:
    """Coerce a finite numeric (non-boolean) step count to ``int``, defaulting to ``0``."""
    return int(value) if is_finite_number(value) else 0


def resolve_temperature(
    kwargs: Mapping[str, Any], default: float = STANDARD_TEMPERATURE_K
) -> float:
    raw = kwargs.get("temperature")
    return default if raw is None else require_positive_float("temperature", raw)


def resolve_verbose(kwargs: Mapping[str, Any], explorer: Any) -> int:
    raw = kwargs.get("verbose")
    return int(getattr(explorer, "verbose", 1)) if raw is None else int(raw)


def resolve_cleanup_frequencies(cleanup_frequencies: bool | None, explorer: Any) -> bool:
    if cleanup_frequencies is not None:
        return bool(cleanup_frequencies)
    return bool(getattr(explorer, "cleanup_frequencies", False))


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


def supports_initial_hessian(optimizer_name: str) -> bool:
    return canonicalize_optimizer_name(optimizer_name) in HESSIAN_OPTIMIZERS


def neb_method_name(*, climb: bool) -> str:
    return "CI-NEB" if climb else "NEB"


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
        opt_kwargs.pop(_REQUIRE_TS_KWARG, None)
    for key in CLEANUP_FREQUENCY_CONFIG_KEYS:
        opt_kwargs.pop(key, None)

    canon = canonicalize_optimizer_name(optimizer_name)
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

    if supports_initial_hessian(canon):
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


def interpolate_and_preflight(
    atoms_list: Sequence[Atoms],
    explorer: Any,
    *,
    npoints: int,
    method: str,
    method_name: str,
    profiler: Any | None = None,
    attach_calculators: bool = True,
) -> list[Atoms]:
    """Interpolate endpoints and optionally attach calculators."""
    prepared_endpoints = PathManager.prepare_constrained_endpoints(explorer, atoms_list)
    with profiler_section(profiler, "interpolation"):
        path: list[Atoms] = list(
            PathManager(prepared_endpoints).interpolate(npoints=npoints, method=method)
        )
    if not attach_calculators:
        return path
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
    return path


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
) -> TSRunSetup:
    """Validate inputs, kwargs, refinement parameters, and TS optimizer setup."""
    strategy.validate_inputs(atoms_list)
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
    if require_ts is not None:
        forwarded["require_ts"] = require_ts
    resolved_require_ts = resolve_require_ts(forwarded.get("require_ts"), strategy.explorer)
    temperature = resolve_temperature(forwarded)
    effective_cleanup = resolve_cleanup_frequencies(
        forwarded.get("cleanup_frequencies"), strategy.explorer
    )

    ts_strategy = LocalTSStrategy(strategy.explorer, profiler=getattr(strategy, "profiler", None))
    multi = len(candidates) > 1

    best_ts_result: dict[str, Any] | None = None
    best_is_valid_saddle = False
    best_converged = False
    total_local_steps = 0

    for rank, candidate in enumerate(candidates):
        if rank > 0:
            logger.info("Trying fallback TS candidate #%d", rank + 1)
        run_kwargs = dict(forwarded)
        if rank > 0:
            run_kwargs.pop("initial_hessian", None)
            run_kwargs["include_explorer_hessian"] = False
        if multi:
            run_kwargs["require_ts"] = False
        ts_result = ts_strategy.run(
            [candidate],
            fmax=setup.refinement_fmax,
            steps=setup.refinement_steps,
            local_optimizer_name=setup.local_optimizer_name,
            validate_ts=(False if multi else validate_ts),
            calculate_frequencies=(True if multi else calculate_frequencies),
            record_history=setup.record_history,
            **run_kwargs,
        )
        total_local_steps += coerce_step_count(ts_result.get("steps_taken"))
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

    if best_ts_result is None:
        raise RuntimeError("No TS candidate was evaluated")
    if multi and not best_is_valid_saddle:
        logger.warning(
            "TS refinement did not yield a first-order saddle; returning best-effort refined structure"
        )

    optimized_atoms = best_ts_result["optimized_atoms"]
    if not isinstance(optimized_atoms, Atoms):
        raise TypeError(
            f"TS strategy returned unexpected optimized_atoms type: {type(optimized_atoms)!r}"
        )

    extra = prepare_result_kwargs or {}
    result = strategy.prepare_result(
        optimized_atoms,
        steps_taken=int(initial_steps_taken) + total_local_steps,
        converged=best_ts_result["converged"],
        **extra,
    )

    precomputed_freq: dict[str, Any] | None = None
    effective_ts_result: dict[str, Any] = best_ts_result
    if multi and not calculate_frequencies and not resolved_require_ts and not effective_cleanup:
        effective_ts_result = dict(best_ts_result)
        raw_best_freq = effective_ts_result.get("frequency_analysis")
        if validate_ts and isinstance(raw_best_freq, dict):
            precomputed_freq = raw_best_freq
        for key in ("frequency_analysis", "is_ts", "free_energy_correction"):
            effective_ts_result.pop(key, None)

    if isinstance(effective_ts_result.get("ts_validation"), dict):
        result["ts_validation"] = effective_ts_result["ts_validation"]

    finalize_ts_frequency_result(
        result,
        optimized_atoms,
        strategy.explorer,
        ts_result=effective_ts_result,
        validate_ts=(validate_ts and "ts_validation" not in result),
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


def resolve_require_ts(require_ts: bool | None, explorer: Any) -> bool:
    if require_ts is not None:
        return bool(require_ts)
    return bool((getattr(explorer, "ts_kwargs", None) or {}).get(_REQUIRE_TS_KWARG, False))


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
    profiler = (
        next(
            (
                inner.profiler
                for inner in iter_unwrapped_calculators(atoms.calc)
                if isinstance(inner, ProfilerCalculatorWrapper)
            ),
            None,
        )
        if atoms.calc is not None
        else None
    )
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


def validate_ts_structure(
    atoms: Atoms,
    explorer: Any,
    threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    return_hessian: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], Any]:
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


def _validate_minima_optimizer(
    optimizer_name: str, *, context: str = "minima optimization"
) -> None:
    if (optimizer_name or "").strip().lower() in FORBIDDEN_OPTIMIZERS_FOR_MINIMA:
        from famex.core.exceptions import ConfigurationError

        raise ConfigurationError(
            f"Optimizer '{optimizer_name}' is a saddle-point (transition-state) optimizer "
            f"and is not suitable for {context}. Use 'lbfgs', 'bfgs', 'fire', 'sella', "
            "'trust-krylov', 'trust-ncg', 'trust-exact', or 'newton-cg' instead."
        )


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


_LOCAL_OPTIMIZER_ATTRS: dict[str, str] = {
    "lbfgs": "VerboseLBFGS",
    "bfgs": "VerboseBFGS",
    "fire": "VerboseFIRE",
    "sella": "VerboseSella",
    "sella-analytical": "VerboseSellaAnalytical",
    "rfo": "RFOTransitionState",
    "trust-krylov": "TrustKrylov",
    "trust-ncg": "TrustNCG",
    "trust-exact": "TrustExact",
    "newton-cg": "NewtonCG",
}


def get_local_optimizer_class(name: str) -> type[Any]:
    canon = canonicalize_optimizer_name(name)
    attr_name = _LOCAL_OPTIMIZER_ATTRS.get(canon)
    if attr_name is not None:
        from famex import optimizers as optimizers_pkg

        return cast(type[Any], getattr(optimizers_pkg, attr_name))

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


def _ts_validation_from_frequency_analysis(freq_analysis: dict[str, Any]) -> dict[str, Any]:
    ts_info = freq_analysis.get("ts_analysis")
    if isinstance(ts_info, dict):
        return ts_info
    return {
        "is_transition_state": bool(freq_analysis.get("is_ts")),
        "n_imaginary_frequencies": None,
    }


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
            result["ts_validation"] = _ts_validation_from_frequency_analysis(freq_analysis)
        elif atoms is not None:
            validation = validate_ts_structure(atoms, explorer)
            if isinstance(validation, dict):
                result["ts_validation"] = validation

    if publish_frequency_fields or require_ts:
        attach_frequency_fields(result, freq_analysis, result_key="is_ts")
    return freq_analysis

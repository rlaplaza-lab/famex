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
from famex.analysis.symmetry import molecular_symmetry_from_calculator
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.backends.constants import FORBIDDEN_BACKENDS_FOR_TS
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
)
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import wrap_calculator_with_profiler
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
OptimizerKwargsTarget = Literal["minima_local", "minima_hessian", "ts"]

CLEANUP_FREQUENCY_CONFIG_KEYS: tuple[str, ...] = (
    "cleanup_frequency_optimizer",
    "cleanup_frequency_max_attempts",
    "cleanup_frequency_steps",
)

_REQUIRE_TS_KWARG = "require_ts"


class StrategyUtils:
    """Shared helper methods for strategy execution and optimizer inspection."""

    @staticmethod
    def ensure_charge_spin_info(
        atoms: Atoms,
        charge: int = DEFAULT_CHARGE,
        spin: int = DEFAULT_MULTIPLICITY,
    ) -> None:
        resolved_charge, resolved_spin = extract_charge_spin_from_atoms(
            atoms, default_charge=charge, default_spin=spin
        )
        ensure_atoms_charge_spin(atoms, resolved_charge, resolved_spin, overwrite=False)

    @staticmethod
    def get_step_count(optimizer: Any) -> int | None:
        raw = (
            optimizer.get_number_of_steps()
            if hasattr(optimizer, "get_number_of_steps")
            else getattr(optimizer, "nsteps", None)
        )
        return int(raw) if is_finite_number(raw) else None

    @staticmethod
    def get_convergence_status(optimizer: Any) -> bool:
        converged_attr = getattr(optimizer, "converged", None)
        return bool(converged_attr()) if callable(converged_attr) else bool(converged_attr)

    @staticmethod
    def calculate_batch_energies_forces(
        path: list[Atoms],
        calculator: Any,
        supports_batch: bool,
    ) -> tuple[list[float], list[np.ndarray], bool]:
        batch_entries = evaluate_atoms_batch_properties(
            path,
            calculator,
            properties=("energy", "forces"),
            supports_batch=supports_batch,
        )
        if batch_entries is not None:
            return (
                [float(item["energy"]) for item in batch_entries],
                [np.asarray(item["forces"], dtype=np.float64) for item in batch_entries],
                True,
            )
        energies: list[float] = []
        forces_list: list[np.ndarray] = []
        for atoms in path:
            forces_list.append(np.asarray(atoms.get_forces(), dtype=np.float64))
            energies.append(float(atoms.get_potential_energy()))
        return energies, forces_list, False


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
        from famex.analysis.symmetry import unwrap_symmetry_calculator
        from famex.optimizers.ase_wrappers import (
            ProfilerCalculatorWrapper,
            unwrap_profiler_calculator,
        )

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
        use_batch = self.supports_batch and allow_batch
        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            list(images), self.calculator, use_batch
        )
        if use_batch and not batch_ok:
            self.supports_batch = False
        return energies, forces_list


def resolve_local_optimizer_name(
    name: str | None,
    *,
    target: StationaryPointTarget = "minima",
    default: str | None = None,
) -> str:
    """Normalize and canonicalize an optimizer name, mapping ``'default'``/``None``."""
    normalized = (str(name) if name is not None else "").strip().lower()
    if default is not None and (not normalized or normalized == "default"):
        return canonicalize_optimizer_name(default, target=target)
    return canonicalize_optimizer_name(normalized, target=target)


def resolve_and_validate_minima_optimizer(
    name: Any,
    *,
    context: str,
    default: str | None = None,
) -> str:
    """Resolve and validate a local minima optimizer name."""
    opt = resolve_local_optimizer_name(name, target="minima", default=default)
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


def resolve_ts_refinement_params(
    steps: int,
    fmax: float,
    *,
    ts_refinement_steps: Any = None,
    ts_refinement_fmax: Any = None,
) -> tuple[int, float]:
    """Validate optional TS refinement overrides, falling back to ``(steps, fmax)``."""
    return (
        resolve_optional_param(
            ts_refinement_steps, steps, require_int_at_least, "ts_refinement_steps"
        ),
        resolve_optional_param(
            ts_refinement_fmax, fmax, require_positive_float, "ts_refinement_fmax"
        ),
    )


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
    return _as_freq_dict(
        explorer.calculate_frequencies(
            atoms=atoms,
            temperature=temperature,
            save_hessian=save_hessian,
        )
    )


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
    target: OptimizerKwargsTarget = "minima_local",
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
    resolved_opt = resolve_local_optimizer_name(local_optimizer_name, target="minima")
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
        resolved_opt, explorer, target="minima_local", initial_hessian=initial_hessian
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
) -> list[Atoms]:
    """Interpolate endpoints and attach calculators."""
    prepared_endpoints = PathManager.prepare_constrained_endpoints(explorer, atoms_list)
    with profiler_section(profiler, "interpolation"):
        path: list[Atoms] = list(
            PathManager(prepared_endpoints).interpolate(npoints=npoints, method=method)
        )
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
    raw_ref_steps = (
        ts_refinement_steps
        if ts_refinement_steps is not None
        else run_extra.get("ts_refinement_steps")
    )
    raw_ref_fmax = (
        ts_refinement_fmax
        if ts_refinement_fmax is not None
        else run_extra.get("ts_refinement_fmax")
    )
    ref_steps, ref_fmax = resolve_ts_refinement_params(
        steps_val,
        fmax_val if default_refinement_fmax is None else default_refinement_fmax,
        ts_refinement_steps=raw_ref_steps,
        ts_refinement_fmax=raw_ref_fmax,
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
    """Forward a :class:`TSRunSetup` into :func:`refine_ts_guess_workflow`."""
    return refine_ts_guess_workflow(
        strategy,
        ts_guess,
        fmax=setup.refinement_fmax,
        steps=setup.refinement_steps,
        local_optimizer_name=setup.local_optimizer_name,
        calculate_frequencies=calculate_frequencies,
        validate_ts=validate_ts,
        ts_run_kwargs=setup.run_extra,
        cleanup_frequencies=cleanup_frequencies,
        require_ts=require_ts,
        prepare_result_kwargs=prepare_result_kwargs,
        record_history=setup.record_history,
        search_path=(search_path if setup.record_history and search_path else None),
        initial_steps_taken=initial_steps_taken,
        max_candidates=max_candidates,
    )


def refine_ts_guess_workflow(
    strategy: Any,
    ts_guess: Atoms | Sequence[Atoms],
    *,
    fmax: float,
    steps: int,
    local_optimizer_name: str,
    calculate_frequencies: bool,
    validate_ts: bool,
    ts_run_kwargs: Mapping[str, Any],
    cleanup_frequencies: bool | None = None,
    require_ts: bool | None = None,
    prepare_result_kwargs: dict[str, Any] | None = None,
    record_history: bool = False,
    search_path: Sequence[Atoms] | None = None,
    initial_steps_taken: int = 0,
    max_candidates: int = 1,
) -> dict[str, Any]:
    """Refine one or more TS guesses via local TS optimization → validate → assemble result."""
    from famex.strategies.local import LocalTSStrategy

    candidates = (
        [ts_guess] if isinstance(ts_guess, Atoms) else list(ts_guess)[: max(1, max_candidates)]
    )
    if not candidates:
        raise RuntimeError("TS refinement received no candidate structures")

    forwarded = pick_pass_through_kwargs(ts_run_kwargs, LOCAL_TS_FORWARD_KEYS)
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
            fmax=fmax,
            steps=steps,
            local_optimizer_name=local_optimizer_name,
            validate_ts=(False if multi else validate_ts),
            calculate_frequencies=(True if multi else calculate_frequencies),
            record_history=record_history,
            **run_kwargs,
        )
        total_local_steps += coerce_step_count(ts_result.get("steps_taken"))
        cand_converged = bool(ts_result.get("converged", False))
        is_valid_saddle = ts_has_one_imaginary_mode(
            _as_freq_dict(ts_result.get("frequency_analysis"))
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
        if validate_ts and "frequency_analysis" in effective_ts_result:
            precomputed_freq = _as_freq_dict(effective_ts_result["frequency_analysis"])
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
    if record_history:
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
    raw_ts_info = freq_analysis.get("ts_analysis")
    ts_info: dict[str, Any] = raw_ts_info if isinstance(raw_ts_info, dict) else {}
    n_imag = freq_analysis.get("n_imaginary_frequencies")
    if n_imag is None:
        n_imag = ts_info.get("n_imaginary_frequencies")
    if n_imag is not None:
        return int(n_imag) == 1
    return freq_analysis.get("is_ts") is True or ts_info.get("is_transition_state") is True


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
    """Ensure Hessian-capable calculator, compute Hessian, and diagonalize."""
    from famex.analysis.frequency import FrequencyAnalysis

    force_fd = bool(getattr(explorer, "force_finite_diff_hessian", False))
    ensure_fn = getattr(explorer, "_ensure_calculator_for_hessian", None)
    if callable(ensure_fn):
        ensure_fn(atoms, want_hessian_calc=not force_fd)
    elif atoms.calc is None:
        explorer._create_and_attach_calculator(atoms, needs_hessian=not force_fd)

    hessian_method = "finite_differences" if force_fd else "auto"
    freq = FrequencyAnalysis(
        atoms=atoms,
        calculator=atoms.calc,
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
    """Resolve ``local_optimizer_name`` (mapping ``'default'``/``None`` → ``'rfo'``) and validate TS setup."""
    local_optimizer_name = resolve_local_optimizer_name(
        run_extra.get("local_optimizer_name"), target="ts"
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
            target=("ts" if is_ts else "minima_local"),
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

        steps_taken = StrategyUtils.get_step_count(opt)
        converged = StrategyUtils.get_convergence_status(opt)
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
                target=("ts" if config.stationary_point_target == "ts" else "minima_hessian"),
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
    if strategy.profiler is not None:
        strategy.profiler.snapshot_memory()

    resolved_optimizer = resolve_local_optimizer_name(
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
            item_result: dict[str, Any] = {}
            if frequency_results[idx] is not None:
                item_result["frequency_analysis"] = frequency_results[idx]
            if validate_direct:
                with profiler_section(strategy.profiler, "validation"):
                    item_result["ts_validation"] = validate_ts_structure(atoms_i, strategy.explorer)
            need_require_freq = bool(config.require_ts) and frequency_results[idx] is None
            with profiler_section(
                strategy.profiler if need_require_freq else None, "frequency_analysis"
            ):
                frequency_results[idx] = finalize_ts_frequency_result(
                    item_result,
                    atoms_i,
                    strategy.explorer,
                    validate_ts=config.validate_ts and not validate_direct,
                    require_ts=bool(config.require_ts),
                    freq_analysis=frequency_results[idx],
                    check_converged=(False if not converged_flags[idx] else None),
                    temperature=config.temperature,
                )
            validation_results[idx] = _as_freq_dict(item_result.get("ts_validation"))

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


def merge_ts_frequency_fields(result: dict[str, Any], ts_result: dict[str, Any]) -> None:
    if "frequency_cleanup" in ts_result:
        result["frequency_cleanup"] = ts_result["frequency_cleanup"]
    if "frequency_analysis" not in ts_result:
        return
    if (freq := _as_freq_dict(ts_result["frequency_analysis"])) is not None:
        attach_frequency_fields(result, freq, result_key="is_ts")
        result.update(
            {k: ts_result[k] for k in ("is_ts", "free_energy_correction") if k in ts_result}
        )
    else:
        result.update(
            {k: ts_result.get(k) for k in ("frequency_analysis", "is_ts", "free_energy_correction")}
        )


def _ts_validation_from_frequency_analysis(freq_analysis: dict[str, Any]) -> dict[str, Any]:
    ts_info = freq_analysis.get("ts_analysis")
    if isinstance(ts_info, dict):
        return ts_info
    return {
        "is_transition_state": bool(freq_analysis.get("is_ts")),
        "n_imaginary_frequencies": freq_analysis.get("n_imaginary_frequencies"),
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

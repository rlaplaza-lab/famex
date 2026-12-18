"""FAMEX Command Line Interface.

This module provides the main CLI interface for FAMEX (Fast Mechanistic Explorer),
allowing users to perform molecular optimization tasks from the command line.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import click
from ase import Atoms
from click.core import ParameterSource

import famex.strategies  # noqa: F401
from famex.analysis.physics_constants import DEFAULT_SYMMETRY_TOLERANCE, STANDARD_TEMPERATURE_K
from famex.backends.constants import ALL_BACKENDS as KNOWN_BACKENDS
from famex.backends.constants import BACKEND_UMA, DEFAULT_EMBEDDER, EMBEDDERS, UMA_TASKS
from famex.cli.cache_commands import cache
from famex.cli.cli_helpers import (
    _echo_frequency_warnings,
    input_stem,
    load_path_structures,
    load_reaction_endpoints,
    parse_kv_pairs,
    print_frequency_summary,
    save_results_json,
    validate_frequency_analysis,
)
from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.core.exceptions import FAMEXError, StrategyNotFoundError
from famex.core.registry import REGISTRY
from famex.interpolation.strategies import INTERPOLATION_REGISTRY
from famex.io.modes import modes_output_dir, write_vibrational_modes
from famex.io.reaction_assemble import split_reaction_smiles
from famex.io.reaction_policy import forbid_multi_arg_reaction_smiles
from famex.io.run_output import default_output_name, write_run_outputs
from famex.optimizers.constants import (
    DEFAULT_DHS_DIST_TOL,
    DEFAULT_DHS_LARGE_STEP,
    DEFAULT_DHS_SMALL_STEP,
    DEFAULT_DHS_SWITCH_THRESH,
    DEFAULT_FMAX,
    DEFAULT_GSM_MAX_NODES,
    DEFAULT_IRC_STEP_SIZE,
    DEFAULT_IRC_STEPS,
    DEFAULT_MODE_AMPLITUDE,
    DEFAULT_MODE_FRAMES,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATH_INTERPOLATION,
    DEFAULT_PATH_NPOINTS,
    DEFAULT_STRATEGY_STEPS,
    DEFAULT_TS_INTERPOLATION,
)
from famex.strategies.helpers import (
    ALL_LOCAL_OPTIMIZER_CHOICES,
    FORBIDDEN_OPTIMIZERS_FOR_TS,
    RFO_OPTIMIZER_ALIASES,
)
from famex.utils.device import normalize_device
from famex.utils.ml_warnings import quiet_backend_loading
from famex.utils.path_security import PathSecurityError, has_unsafe_components, validate_output_path
from famex.utils.validation import require_positive_float

if TYPE_CHECKING:
    from famex.core.explorer import Explorer

os.environ.setdefault("MPLBACKEND", "Agg")

_PREFERRED_STRATEGY_ORDER: dict[str, tuple[str, ...]] = {
    "minima": ("local", "interpolate"),
    "ts": ("local", "interpolate", "cineb", "growing_string", "dhs"),
    "path": ("interpolate", "neb", "cineb", "irc"),
}


def _build_cli_target_strategies() -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for target, preferred in _PREFERRED_STRATEGY_ORDER.items():
        registered = [meta.strategy for meta in REGISTRY.list_strategies(target=target).values()]
        order_index = {name: idx for idx, name in enumerate(preferred)}
        ordered = sorted(registered, key=lambda name: (order_index.get(name, len(preferred)), name))
        out[target] = tuple(ordered)
    return out


CLI_TARGET_STRATEGIES: dict[str, tuple[str, ...]] = _build_cli_target_strategies()
CLI_INTERP_METHODS: tuple[str, ...] = tuple(INTERPOLATION_REGISTRY.keys())

_PRODUCT_REQUIRED_STRATEGIES: frozenset[str] = frozenset(
    meta.strategy
    for meta in REGISTRY.list_strategies().values()
    if meta.target != "path" and meta.requires_multiple_structures
)
_PATH_MULTI_STRUCTURE_STRATEGIES: frozenset[str] = frozenset(
    meta.strategy
    for meta in REGISTRY.list_strategies(target="path").values()
    if meta.requires_multiple_structures
)
_CLI_LOCAL_OPTIMIZERS: tuple[str, ...] = ALL_LOCAL_OPTIMIZER_CHOICES


def __getattr__(name: str) -> Any:
    if name == "Explorer":
        from famex.core import Explorer as _Explorer

        globals()["Explorer"] = _Explorer
        return _Explorer
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def _get_explorer_cls() -> type[Explorer]:
    cls = globals().get("Explorer")
    if cls is None:
        cls = __getattr__("Explorer")
    return cast("type[Explorer]", cls)


def _cli_param_was_explicit(param_name: str) -> bool:
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return False
    return ctx.get_parameter_source(param_name) == ParameterSource.COMMANDLINE


def _strategy_choices(target: str) -> list[str]:
    return list(CLI_TARGET_STRATEGIES[target])


def _validate_positive_float(
    _ctx: Any, param: click.Parameter, value: float | None
) -> float | None:
    if value is None:
        return None
    name = param.human_readable_name or param.name or "value"
    try:
        return require_positive_float(name, value)
    except ValueError as exc:
        raise click.BadParameter(f"{name} must be a positive finite number, got {value}") from exc


def _validate_output_option(_ctx: Any, _param: Any, value: str | None) -> str | None:
    if value is not None:
        try:
            validate_output_path(value)
        except PathSecurityError as exc:
            raise click.BadParameter(str(exc)) from exc
    return value


def _validate_backend_option(_ctx: Any, _param: Any, value: str) -> str:
    cleaned = value.strip()
    lower = cleaned.lower()
    if lower in KNOWN_BACKENDS:
        return lower
    from famex.backends.registry import calculator_registry

    if calculator_registry.is_registered(cleaned):
        return cleaned
    choices = ", ".join(sorted(KNOWN_BACKENDS))
    raise click.BadParameter(f"Unknown backend {value!r}. Choose from: {choices}")


def _validate_device_option(_ctx: Any, _param: Any, value: str | None) -> str | None:
    if value is None:
        return None
    try:
        normalize_device(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    return value.strip().lower()


def _validate_model_path_option(_ctx: Any, _param: Any, value: str | None) -> str | None:
    if value is not None:
        if "\x00" in value or not value.strip() or has_unsafe_components(Path(value)):
            raise click.BadParameter(f"Unsafe model path: {value!r}")
    return value


def _handle_frequency_results(
    results: dict[str, Any],
    output_path: str,
    target: str,
    calculate_frequencies: bool,
    *,
    write_modes: bool = False,
    modes_which: str = "all",
    mode_indices: list[int] | None = None,
    mode_frames: int = DEFAULT_MODE_FRAMES,
    mode_amplitude: float = DEFAULT_MODE_AMPLITUDE,
) -> None:
    if not calculate_frequencies:
        return

    if "frequency_analysis" not in results:
        click.echo(
            "Warning: Frequency analysis was requested (--freq) but not found in results. "
            "This may indicate:\n"
            "  - The optimization failed before frequency calculation\n"
            "  - Frequency calculation encountered an error\n"
            "  - The strategy does not support frequency analysis",
            err=True,
        )
        return

    freq_analysis = results["frequency_analysis"]
    if isinstance(freq_analysis, dict):
        freq_warnings = validate_frequency_analysis(freq_analysis)
        _echo_frequency_warnings(freq_warnings)
        print_frequency_summary(freq_analysis, target=target, validate=False)
    elif isinstance(freq_analysis, list):
        if not freq_analysis:
            click.echo("Warning: Frequency analysis list is empty", err=True)
        for image_index, item in enumerate(freq_analysis):
            if isinstance(item, dict):
                click.echo(f"Image {image_index}:")
                item_warnings = validate_frequency_analysis(item)
                _echo_frequency_warnings(item_warnings)
                print_frequency_summary(item, target=target, validate=False)
            elif item is None:
                click.echo(
                    f"Warning: Frequency analysis missing for image {image_index}.",
                    err=True,
                )
            else:
                click.echo(
                    f"Warning: Frequency analysis for image {image_index} has unexpected "
                    f"type {type(item)}.",
                    err=True,
                )
    else:
        click.echo(
            f"Warning: Frequency analysis result has unexpected type {type(freq_analysis)}. "
            "Expected a dictionary or list of dictionaries.",
            err=True,
        )
        return

    jobs = _vibrational_mode_jobs(results) if write_modes else None

    save_results_json(
        results,
        output_path,
        frequency_warnings=None,
        validate_frequency=False,
    )

    if jobs is not None:
        _write_vibrational_mode_files(
            jobs,
            output_path,
            which=modes_which,
            mode_indices=mode_indices,
            nframes=mode_frames,
            amplitude=mode_amplitude,
        )


def _prepare_mode_output(
    write_modes: bool,
    calculate_frequencies: bool,
    mode_frames: int,
    mode_amplitude: float,
    mode_indices: tuple[int, ...],
) -> tuple[bool, list[int] | None]:
    """Turn frequency analysis on when mode animations were requested."""
    if not write_modes:
        return calculate_frequencies, None
    if mode_frames < 3:
        raise click.BadParameter("--mode-frames must be at least 3")
    try:
        require_positive_float("--mode-amplitude", mode_amplitude)
    except ValueError as exc:
        raise click.BadParameter("--mode-amplitude must be a positive finite number") from exc
    return True, list(mode_indices) or None


def _vibrational_mode_jobs(
    results: dict[str, Any],
) -> list[tuple[Atoms, dict[str, Any], str]]:
    """Build (atoms, freq_dict, prefix) jobs or raise if modes cannot be written."""
    optimized = results.get("optimized_atoms")
    if isinstance(optimized, Atoms):
        structures = [optimized]
    elif (
        isinstance(optimized, list | tuple)
        and optimized
        and all(isinstance(item, Atoms) for item in optimized)
    ):
        structures = list(optimized)
    else:
        raise click.ClickException(
            "Cannot write vibrational modes: optimized structures are missing or invalid."
        )

    freq_analysis = results.get("frequency_analysis")
    if isinstance(freq_analysis, dict):
        if len(structures) != 1:
            raise click.ClickException(
                "Cannot write vibrational modes: expected one optimized structure."
            )
        return [(structures[0], freq_analysis, "")]

    if not isinstance(freq_analysis, list):
        raise click.ClickException(
            "Cannot write vibrational modes: frequency analysis has unexpected format."
        )

    if len(structures) != len(freq_analysis):
        raise click.ClickException(
            "Cannot write vibrational modes: frequency analyses do not match "
            "the optimized structures."
        )
    jobs: list[tuple[Atoms, dict[str, Any], str]] = []
    for image_index, (atoms, item) in enumerate(zip(structures, freq_analysis, strict=True)):
        if not isinstance(item, dict):
            click.echo(
                f"Warning: Skipping vibrational modes for image {image_index}; "
                "frequency analysis is missing.",
                err=True,
            )
            continue
        jobs.append((atoms, item, f"image{image_index}_"))

    if not jobs:
        raise click.ClickException(
            "Cannot write vibrational modes: no frequency analysis was available."
        )
    return jobs


def _write_vibrational_mode_files(
    jobs: list[tuple[Atoms, dict[str, Any], str]],
    output_path: str,
    *,
    which: str,
    mode_indices: list[int] | None,
    nframes: int,
    amplitude: float,
) -> None:
    output_dir = modes_output_dir(output_path)

    for atoms, freq_dict, prefix in jobs:
        try:
            written = write_vibrational_modes(
                atoms,
                freq_dict,
                output_dir,
                which=which,
                mode_indices=mode_indices,
                amplitude=amplitude,
                nframes=nframes,
                filename_prefix=prefix,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        for path in written:
            click.echo(f"Saved vibrational mode: {path}")


def _validate_strategy_requirements(
    strategy: str,
    target: str,
    product: str | tuple[str, ...] | None,
    structures_count: int = 1,
    *,
    has_product: bool | None = None,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    product_present = bool(product) if has_product is None else has_product

    if target != "path" and strategy in _PRODUCT_REQUIRED_STRATEGIES:
        if not product_present:
            errors.append(f"--product is required for {strategy} strategy")

    # Path-specific validations
    if target == "path":
        if strategy in _PATH_MULTI_STRUCTURE_STRATEGIES:
            if structures_count < 2:
                errors.append(
                    f"{strategy} strategy requires at least 2 structures, got {structures_count}"
                )
        elif strategy == "irc":
            if structures_count > 1:
                warnings.append(
                    f"IRC strategy uses only the first structure, "
                    f"ignoring {structures_count - 1} additional structure(s)"
                )

    return errors, warnings


def _raise_or_warn_strategy_requirements(
    strategy: str,
    target: str,
    product: str | tuple[str, ...] | None,
    structures_count: int = 1,
    *,
    has_product: bool | None = None,
) -> list[str]:
    """Validate strategy requirements; raise on errors and echo warnings to stderr."""
    errors, warnings = _validate_strategy_requirements(
        strategy=strategy,
        target=target,
        product=product,
        structures_count=structures_count,
        has_product=has_product,
    )
    for error in errors:
        raise click.BadParameter(error)
    for warning in warnings:
        click.echo(f"Warning: {warning}", err=True)
    return warnings


def _load_two_ended_inputs(
    inputs: tuple[str, ...],
    product: tuple[str, ...],
    *,
    strategy: str,
    target: str,
    embedder: str,
    default_charge: int,
    default_spin: int,
    charge_explicit: bool = False,
    spin_explicit: bool = False,
    remap: bool = False,
) -> list[Atoms]:
    """Shared minima/ts loading for reaction SMILES and ``--product`` fragments."""
    product_paths = tuple(p for p in product if p) or None
    reaction = split_reaction_smiles(inputs[0]) if len(inputs) == 1 else None
    has_reaction_smiles = reaction is not None
    _raise_or_warn_strategy_requirements(
        strategy=strategy,
        target=target,
        product=product_paths,
        structures_count=1,
        has_product=bool(product_paths) or has_reaction_smiles,
    )

    reactant_inputs: tuple[str, ...] = inputs
    if strategy == "local":
        if reaction is not None:
            click.echo(
                "Warning: reaction SMILES product side ignored for local strategy",
                err=True,
            )
            reactant_inputs = (reaction[0],)
        if product_paths:
            click.echo("Warning: --product ignored for local strategy", err=True)

    needs_product = (target == "minima" and strategy == "interpolate") or (
        target == "ts" and strategy in _PRODUCT_REQUIRED_STRATEGIES
    )
    use_product = needs_product and (bool(product_paths) or has_reaction_smiles)
    return load_reaction_endpoints(
        reactant_inputs,
        product_paths if use_product else None,
        embedder=embedder,
        charge=default_charge if charge_explicit else None,
        spin=default_spin if spin_explicit else None,
        overwrite_charge=charge_explicit,
        overwrite_spin=spin_explicit,
        remap=remap,
    )


def _run_two_ended_target(
    *,
    target: str,
    strategy: str,
    inputs: tuple[str, ...],
    product: tuple[str, ...],
    embedder: str,
    default_charge: int,
    default_spin: int,
    require_ts: bool,
    optimizer_kw: Sequence[str],
    ts_kw: Sequence[str] = (),
    remap_atoms: bool = False,
    completed_message: str,
    calculate_frequencies: bool,
    cleanup_frequencies: bool,
    write_modes: bool,
    modes_which: str,
    selected_modes: list[int] | None,
    mode_frames: int,
    mode_amplitude: float,
    output: str | None,
    history: bool,
    dry_run: bool,
    build_run_kwargs: Callable[[Explorer], dict[str, Any]],
    **explorer_opts: Any,
) -> None:
    charge_explicit = _cli_param_was_explicit("default_charge")
    spin_explicit = _cli_param_was_explicit("default_spin")
    atoms_list = _load_two_ended_inputs(
        inputs,
        product,
        strategy=strategy,
        target=target,
        embedder=embedder,
        default_charge=default_charge,
        default_spin=default_spin,
        charge_explicit=charge_explicit,
        spin_explicit=spin_explicit,
        remap=remap_atoms,
    )

    parsed_opt_kwargs = parse_kv_pairs(optimizer_kw)
    parsed_ts_kwargs = parse_kv_pairs(ts_kw)
    if target == "ts":
        ts_kwargs: dict[str, object] = {**parsed_opt_kwargs, **parsed_ts_kwargs}
        optimizer_kwargs: dict[str, object] = {}
    else:
        optimizer_kwargs = parsed_opt_kwargs
        ts_kwargs = parsed_ts_kwargs
    if require_ts:
        ts_kwargs["require_ts"] = True

    ctx = _backend_loading_context(
        backend=explorer_opts["backend"],
        model_name=explorer_opts["model_name"],
        model_path=explorer_opts["model_path"],
        device=explorer_opts["device"],
        verbose=explorer_opts["verbose"],
    )

    _prepare_and_run(
        create_explorer=lambda: _build_explorer(
            atoms=atoms_list,
            target=target,
            strategy=strategy,
            default_charge=default_charge,
            default_spin=default_spin,
            optimizer_kwargs=optimizer_kwargs,
            ts_kwargs=ts_kwargs,
            cleanup_frequencies=cleanup_frequencies,
            **explorer_opts,
        ),
        ctx=ctx,
        dry_run=dry_run,
        run_fn=lambda exp: _run_optimization(exp=exp, **build_run_kwargs(exp)),
        input_path=inputs[0],
        strategy=strategy,
        target=target,
        output=output,
        history=history,
        completed_message=completed_message,
        calculate_frequencies=calculate_frequencies,
        write_modes=write_modes,
        modes_which=modes_which,
        selected_modes=selected_modes,
        mode_frames=mode_frames,
        mode_amplitude=mode_amplitude,
    )


def _backend_loading_context(
    *,
    backend: str,
    model_name: str | None,
    model_path: str | None,
    device: str | None,
    verbose: int,
) -> AbstractContextManager[list[str]]:
    if verbose == 0:
        return quiet_backend_loading(
            backend,
            model_name,
            model_path,
            device,
            show_model_info=False,
            verbose=verbose,
        )
    return nullcontext([])


def _build_explorer(
    atoms: Any,
    target: str,
    strategy: str,
    backend: str,
    model_name: str | None,
    model_path: str | None,
    device: str | None,
    default_charge: int,
    default_spin: int,
    local_optimizer: str,
    optimizer_kwargs: dict[str, Any],
    ts_kwargs: dict[str, Any],
    constraints: str | None,
    verbose: int,
    force_finite_diff_hessian: bool,
    cleanup_frequencies: bool,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
    symmetry: bool = True,
    point_group: str | None = None,
    symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE,
) -> Explorer:
    atoms_for_explorer = atoms[0] if isinstance(atoms, list) and len(atoms) == 1 else atoms
    explorer_cls = _get_explorer_cls()

    return explorer_cls(
        atoms=atoms_for_explorer,
        backend=backend,
        model_name=model_name,
        model_path=model_path,
        device=device,
        default_charge=default_charge,
        default_spin=default_spin,
        local_optimizer=local_optimizer,
        optimizer_kwargs=optimizer_kwargs,
        target=target,
        strategy=strategy,
        ts_kwargs=ts_kwargs,
        constraints=constraints,
        verbose=verbose,
        force_finite_diff_hessian=force_finite_diff_hessian,
        cleanup_frequencies=cleanup_frequencies,
        task_name=task_name,
        dftd3_functional=dftd3_functional,
        symmetry=symmetry,
        point_group=point_group,
        symmetry_tolerance=symmetry_tolerance,
    )


def _validate_optimizer_for_target(exp: Explorer, *, prefix: str = "") -> None:
    """Reject saddle-only or minima-only optimizers used on incompatible targets."""
    effective_opt = exp._get_effective_optimizer()
    lead = f"{prefix}: " if prefix else ""
    if exp.target == "ts" and effective_opt in FORBIDDEN_OPTIMIZERS_FOR_TS:
        raise click.ClickException(
            f"{lead}optimizer '{effective_opt}' is not supported for target='ts'"
        )
    if (
        exp.target in ("minima", "") or (exp.target == "path" and exp.strategy == "irc")
    ) and effective_opt in RFO_OPTIMIZER_ALIASES:
        scope = "strategy='irc'" if exp.target == "path" else "target='minima'"
        raise click.ClickException(
            f"{lead}optimizer '{effective_opt}' is a transition-state saddle optimizer "
            f"and is not supported for {scope}"
        )


def _handle_dry_run(exp: Explorer) -> None:
    """Print dry-run analysis and exit."""
    try:
        explanation = exp.explain_run()
    except StrategyNotFoundError as exc:
        raise click.ClickException(f"Dry-run failed: {exc}") from exc

    if explanation.get("strategy_type") == "multi-structure" and len(exp.atoms_list) < 2:
        raise click.ClickException(
            f"Dry-run failed: strategy '{explanation['strategy_key']}' requires at least 2 structures, "
            f"got {len(exp.atoms_list)}"
        )
    _validate_optimizer_for_target(exp, prefix="Dry-run failed")

    click.echo("Dry-run analysis:")
    click.echo(f"   Target: {explanation['target']}")
    click.echo(f"   Strategy: {explanation['strategy']}")
    click.echo(f"   Runner: {explanation['runner']}")
    click.echo(f"   Valid: {explanation['valid']}")
    click.echo(f"   Notes: {explanation['notes']}")


def _save_run_output(
    results: dict[str, Any],
    input_path: str,
    strategy: str,
    target: str,
    output: str | None,
    history: bool,
    completed_message: str,
) -> str:
    """Write the target's default file and, when asked, geometry history."""
    stem = input_stem(input_path)
    output_result = write_run_outputs(
        results,
        stem,
        target=target,
        strategy=strategy,
        output=output,
        history=history,
    )
    default_path = output_result.written_paths[0]
    if output_result.frame_count > 1:
        click.echo(
            f"{completed_message} Saved {output_result.frame_count} images to: {default_path}"
        )
    else:
        click.echo(f"{completed_message} Saved: {default_path}")
    for extra in output_result.written_paths[1:]:
        click.echo(f"Saved history: {extra}")
    return default_path


def _prepare_and_run(
    *,
    create_explorer: Callable[[], Explorer],
    ctx: AbstractContextManager[list[str]],
    dry_run: bool,
    run_fn: Callable[[Explorer], dict[str, Any]],
    input_path: str,
    strategy: str,
    target: str,
    output: str | None,
    history: bool,
    completed_message: str,
    calculate_frequencies: bool,
    write_modes: bool,
    modes_which: str,
    selected_modes: list[int] | None,
    mode_frames: int,
    mode_amplitude: float,
) -> None:
    """Create and run the explorer inside the loading context, then save outputs."""
    if output is None:
        try:
            planned_default = default_output_name(
                input_stem(input_path),
                target=target,
                strategy=strategy,
            )
            validate_output_path(planned_default)
        except (PathSecurityError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    try:
        with ctx:
            explorer = create_explorer()
            if dry_run:
                _handle_dry_run(explorer)
                return
            _validate_optimizer_for_target(explorer)
            results = run_fn(explorer)

        converged = results.get("converged")
        if converged is False or (isinstance(converged, list) and not all(converged)):
            click.echo(
                "Warning: Optimization did not reach force convergence within the step limit.",
                err=True,
            )

        out = _save_run_output(
            results,
            input_path,
            strategy,
            target,
            output,
            history,
            completed_message,
        )
        _handle_frequency_results(
            results,
            out,
            target=target,
            calculate_frequencies=calculate_frequencies or ("frequency_analysis" in results),
            write_modes=write_modes,
            modes_which=modes_which,
            mode_indices=selected_modes,
            mode_frames=mode_frames,
            mode_amplitude=mode_amplitude,
        )
    except click.ClickException:
        raise
    except (
        FAMEXError,
        PathSecurityError,
        ImportError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc


_STRATEGY_BASE_RUN_KEYS: tuple[str, ...] = (
    "calculate_frequencies",
    "cleanup_frequencies",
    "temperature",
    "record_history",
)

_STRATEGY_RUN_KEYS: dict[tuple[str, str], tuple[str, ...]] = {
    ("minima", "local"): ("fmax", "steps"),
    ("minima", "interpolate"): ("npoints", "method", "fmax", "steps"),
    ("ts", "local"): ("fmax", "steps"),
    ("ts", "interpolate"): ("npoints", "method", "fmax", "steps"),
    ("ts", "growing_string"): (
        "npoints",
        "max_images",
        "distance_threshold",
        "step_size",
        "fmax",
        "steps",
    ),
    ("ts", "cineb"): ("npoints", "method", "fmax", "steps", "spring_constant"),
    ("ts", "dhs"): ("fmax", "steps", "dist_tol", "large_step", "small_step", "switch_thresh"),
    ("path", "interpolate"): ("npoints", "method"),
    ("path", "neb"): ("npoints", "method", "fmax", "steps", "spring_constant"),
    ("path", "cineb"): ("npoints", "method", "fmax", "steps", "spring_constant", "climb"),
    ("path", "irc"): ("fmax", "steps", "step_size", "direction"),
}


def _filter_strategy_run_kwargs(
    target: str,
    strategy: str,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize and filter CLI run kwargs for ``(target, strategy)``, omitting ``None``."""
    default_interp = DEFAULT_TS_INTERPOLATION if target == "ts" else DEFAULT_PATH_INTERPOLATION
    interp = kwargs.get("interp")
    direction = kwargs.get("direction")
    distance_threshold = kwargs.get("distance_threshold")
    step_size = kwargs.get("step_size")

    candidates: dict[str, Any] = dict(kwargs)
    if "method" not in candidates:
        candidates["method"] = (
            interp.lower() if isinstance(interp, str) and interp else default_interp
        )
    candidates["direction"] = (
        direction.lower() if isinstance(direction, str) and direction else "both"
    )
    candidates["dist_tol"] = (
        distance_threshold if distance_threshold is not None else DEFAULT_DHS_DIST_TOL
    )
    candidates["large_step"] = step_size if step_size is not None else DEFAULT_DHS_LARGE_STEP
    candidates["small_step"] = kwargs.get("dhs_small_step", kwargs.get("small_step"))
    candidates["switch_thresh"] = kwargs.get("dhs_switch_thresh", kwargs.get("switch_thresh"))

    fallback_keys: tuple[str, ...] = (
        ("npoints", "method", "fmax", "steps") if target == "minima" else ()
    )
    allowed_keys = _STRATEGY_BASE_RUN_KEYS + _STRATEGY_RUN_KEYS.get(
        (target, strategy), fallback_keys
    )
    return {
        key: candidates[key]
        for key in allowed_keys
        if key in candidates and candidates[key] is not None
    }


def _run_optimization(
    exp: Explorer,
    strategy: str,
    target: str,
    fmax: float,
    steps: int | None,
    calculate_frequencies: bool,
    temperature: float,
    npoints: int | None = None,
    interp: str | None = None,
    max_images: int | None = None,
    distance_threshold: float | None = None,
    step_size: float | None = None,
    spring_constant: float | None = None,
    direction: str | None = None,
    climb: bool = False,
    cleanup_frequencies: bool = False,
    dhs_small_step: float | None = None,
    dhs_switch_thresh: float | None = None,
    record_history: bool = False,
) -> dict[str, Any]:
    run_kwargs = _filter_strategy_run_kwargs(
        target,
        strategy,
        {
            "fmax": fmax,
            "steps": steps,
            "calculate_frequencies": calculate_frequencies,
            "cleanup_frequencies": cleanup_frequencies,
            "temperature": temperature,
            "npoints": npoints,
            "interp": interp,
            "max_images": max_images,
            "distance_threshold": distance_threshold,
            "step_size": step_size,
            "spring_constant": spring_constant,
            "direction": direction,
            "climb": climb,
            "dhs_small_step": dhs_small_step,
            "dhs_switch_thresh": dhs_switch_thresh,
            "record_history": record_history,
        },
    )
    return exp.run(**run_kwargs)


def _common_explorer_options(*, include_freq: bool = True) -> Callable[[Any], Any]:
    def decorator(f: Any) -> Any:
        opts: list[Any] = [
            click.option(
                "--backend",
                default=BACKEND_UMA,
                show_default=True,
                callback=_validate_backend_option,
                help=f"Backend: {'|'.join(KNOWN_BACKENDS)}",
            ),
            click.option("--model-name", default=None, help="Model name for backend"),
            click.option(
                "--model-path",
                default=None,
                callback=_validate_model_path_option,
                help="Path to model file (if applicable)",
            ),
            click.option(
                "--device",
                default=None,
                callback=_validate_device_option,
                help="Device: cpu|cuda|cuda:<index>",
            ),
            click.option(
                "--task-name",
                default=None,
                help=(
                    f"UMA task head: {'|'.join(UMA_TASKS)} "
                    "(default: omol; ignored for non-UMA backends)"
                ),
            ),
            click.option(
                "--dftd3-functional",
                default=None,
                type=click.Choice(["r2scan", "pbe"], case_sensitive=False),
                help=(
                    "Optional FairChem DFT-D3(BJ) wrap for UMA "
                    "(e.g. r2scan with uma-s-1p2p1-ft-r2scan)"
                ),
            ),
            click.option(
                "--default-charge",
                type=int,
                default=DEFAULT_CHARGE,
                show_default=True,
                help="Default molecular charge",
            ),
            click.option(
                "--default-spin",
                type=int,
                default=DEFAULT_MULTIPLICITY,
                show_default=True,
                help="Default spin multiplicity (use 0 for non-omol UMA tasks)",
            ),
            click.option(
                "--local-optimizer",
                "local_optimizer",
                type=click.Choice(_CLI_LOCAL_OPTIMIZERS, case_sensitive=False),
                default="default",
                show_default=True,
                help=(
                    "Local optimizer: default|lbfgs|bfgs|fire|sella|sella-analytical|"
                    "trust-krylov|"
                    "trust-ncg|trust-exact|rfo|newton-cg (newton-cg is minima-only; "
                    "default=auto-select based on target)"
                ),
            ),
            click.option(
                "--optimizer-kw",
                multiple=True,
                help="Optimizer kwargs as key=value, repeatable",
            ),
            click.option(
                "--constraints",
                default=None,
                help=(
                    "Constraints spec string; e.g., "
                    "'fix 0,1; harmonic_bond 2,3 k=5.0; fixinternals_bond 4,5 value=1.25'"
                ),
            ),
            click.option(
                "--verbose",
                "-v",
                count=True,
                default=0,
                help="Verbosity: default quiet, -v normal, -vv or more debug",
            ),
            click.option(
                "--dry-run",
                is_flag=True,
                default=False,
                help="Validate inputs and show strategy selection without running",
            ),
            click.option(
                "--no-symmetry",
                "symmetry",
                is_flag=True,
                flag_value=False,
                default=True,
                help=(
                    "Disable point-group detection and force/Hessian symmetrization "
                    "(enabled by default via libmolsymm)"
                ),
            ),
            click.option(
                "--point-group",
                default=None,
                help=(
                    "Enforce this point group (e.g. C2v). Projects input geometry onto "
                    "the group within --symmetry-tolerance, or errors if incompatible"
                ),
            ),
            click.option(
                "--symmetry-tolerance",
                type=float,
                default=DEFAULT_SYMMETRY_TOLERANCE,
                show_default=True,
                callback=_validate_positive_float,
                help="libmolsymm primary geometry tolerance in Å",
            ),
        ]
        if include_freq:
            opts.extend(
                [
                    click.option(
                        "--freq",
                        "--frequencies",
                        "calculate_frequencies",
                        is_flag=True,
                        default=False,
                        help=(
                            "Perform frequency analysis after optimization "
                            "(includes thermodynamic properties)"
                        ),
                    ),
                    click.option(
                        "--temperature",
                        type=float,
                        default=STANDARD_TEMPERATURE_K,
                        show_default=True,
                        callback=_validate_positive_float,
                        help="Temperature in Kelvin for thermodynamic calculations (must be > 0)",
                    ),
                ]
            )
        opts.append(
            click.option(
                "--force-finite-diff-hessian",
                "force_finite_diff_hessian",
                is_flag=True,
                default=False,
                help=(
                    "Force use of finite difference hessians for TS optimizers "
                    "and frequency calculations"
                ),
            )
        )
        # Cleanup is only meaningful for minima/ts (include_freq=True), not path.
        if include_freq:
            opts.extend(
                [
                    click.option(
                        "--cleanup-frequencies",
                        "cleanup_frequencies",
                        is_flag=True,
                        default=False,
                        help=(
                            "After optimization, run Hessian-based cleanup from the final "
                            "geometry until there are 0 (minima) or 1 (TS) relevant "
                            "imaginary frequencies"
                        ),
                    ),
                    click.option(
                        "--write-modes",
                        is_flag=True,
                        default=False,
                        help=(
                            "Write each vibrational mode as a multi-frame XYZ animation. "
                            "Implies --freq."
                        ),
                    ),
                    click.option(
                        "--modes",
                        "modes_which",
                        type=click.Choice(["all", "imaginary"]),
                        default="all",
                        show_default=True,
                        help=(
                            "Which modes to animate when --write-modes is set. "
                            "Ignored when --mode-index is given."
                        ),
                    ),
                    click.option(
                        "--mode-index",
                        "mode_indices",
                        multiple=True,
                        type=int,
                        help=("Vibrational mode index to write, repeatable. Overrides --modes."),
                    ),
                    click.option(
                        "--mode-frames",
                        type=int,
                        default=DEFAULT_MODE_FRAMES,
                        show_default=True,
                        help="Frames per vibrational-mode animation (minimum 3).",
                    ),
                    click.option(
                        "--mode-amplitude",
                        type=float,
                        default=DEFAULT_MODE_AMPLITUDE,
                        show_default=True,
                        help="Largest atomic displacement in each mode animation, in angstroms.",
                    ),
                ]
            )
        for opt in reversed(opts):
            f = opt(f)
        return f

    return decorator


def _embedder_option(func: Any) -> Any:
    """Add ``--embedder`` for commands that accept SMILES."""
    return click.option(
        "--embedder",
        type=click.Choice(list(EMBEDDERS)),
        default=DEFAULT_EMBEDDER,
        show_default=True,
        help="SMILES 3D method: pysmiles (UFF distance geometry) or rdkit (ETKDGv3)",
    )(func)


def _remap_atoms_option(func: Any) -> Any:
    """Add ``--remap-atoms/--no-remap-atoms`` for commands aligning endpoint pairs."""
    return click.option(
        "--remap-atoms/--no-remap-atoms",
        "remap_atoms",
        default=False,
        show_default=True,
        help=(
            "Allow connectivity-based atom remapping when aligning two structure files "
            "(disabled by default to preserve user atom ordering)."
        ),
    )(func)


_MAIN_HELP = """\
FAMEX CLI: Fast mechanistic explorer with ML potentials.

\b
Commands:
  famex minima : Minima optimization (outputs single structure)
  famex ts     : Transition state optimization (outputs single TS)
  famex path   : Reaction path optimization (outputs trajectories)
  famex cache  : Manage model cache

\b
Examples:
  # Structure inputs: XYZ file, SMILES, or pubchem:NAME / cid: / numeric CID
  famex minima --strategy local "CCO" --backend aimnet2
  famex minima --strategy local pubchem:aspirin --backend aimnet2

\b
  # Minima optimization (outputs single structure)
  famex minima --strategy local reactant.xyz --backend aimnet2 --fmax 0.03
  famex minima --strategy interpolate r.xyz --product p.xyz --interp geodesic --npoints 21

\b
  # Transition state optimization (outputs single TS)
  famex ts --strategy local ts_guess.xyz --ts-kw order=1
  famex ts --strategy interpolate r.xyz --product p.xyz --npoints 15
  famex ts --strategy growing_string r.xyz --product p.xyz --npoints 20 --step-size 0.1
  famex ts --strategy local ts_guess.xyz --local-optimizer rfo --fmax 0.02

\b
  # Reaction path optimization (outputs trajectories)
  famex path --strategy interpolate r.xyz p.xyz --npoints 15
  famex path --strategy neb r.xyz p.xyz --npoints 11 --spring-constant 5.0
  famex path --strategy cineb r.xyz p.xyz --npoints 11 --spring-constant 5.0
  famex path --strategy neb r.xyz intermediate.xyz p.xyz --npoints 11
  famex path --strategy irc ts.xyz --direction both --steps 100

\b
  # Advanced backends
  famex minima --strategy local molecule.xyz --backend mace --model-name mace-omol-0 --device cuda

\b
  # Cache management
  famex cache info  # Show cache information
  famex cache clear # Clear model cache\
"""


@click.group(help=_MAIN_HELP)
@click.version_option()
def main() -> None:
    """Provide main CLI entry point."""


@main.command()
@click.option(
    "--strategy",
    type=click.Choice(_strategy_choices("minima")),
    default="local",
    show_default=True,
    help="Optimization strategy",
)
@click.argument("inputs", nargs=-1, required=True, metavar="INPUT")
@click.option(
    "--product",
    multiple=True,
    help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "Required for interpolate. A reaction SMILES with >> also supplies the product."
    ),
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    default=None,
    callback=_validate_output_option,
    help="Output optimized XYZ path",
)
@click.option(
    "--history",
    is_flag=True,
    default=False,
    help="Also write the optimizer step history",
)
@click.option(
    "--fmax",
    type=float,
    default=DEFAULT_FMAX,
    show_default=True,
    callback=_validate_positive_float,
    help="Convergence threshold",
)
@click.option(
    "--steps",
    type=click.IntRange(min=1),
    default=DEFAULT_OPT_STEPS,
    show_default=True,
    help="Max optimization steps",
)
@click.option(
    "--npoints",
    type=click.IntRange(min=1),
    default=DEFAULT_PATH_NPOINTS,
    show_default=True,
    help="Number of interpolation points (interpolate strategy only)",
)
@click.option(
    "--interp",
    type=click.Choice(CLI_INTERP_METHODS, case_sensitive=False),
    default=DEFAULT_PATH_INTERPOLATION,
    show_default=True,
    help="Interpolation method (interpolate strategy only)",
)
@_remap_atoms_option
@_embedder_option
@_common_explorer_options()
def minima(
    strategy: str,
    inputs: tuple[str, ...],
    product: tuple[str, ...],
    remap_atoms: bool,
    embedder: str,
    output: str | None,
    history: bool,
    fmax: float,
    steps: int,
    npoints: int,
    interp: str,
    backend: str,
    model_name: str | None,
    model_path: str | None,
    device: str | None,
    task_name: str | None,
    dftd3_functional: str | None,
    default_charge: int,
    default_spin: int,
    local_optimizer: str,
    optimizer_kw: tuple[str, ...],
    constraints: str | None,
    verbose: int,
    dry_run: bool,
    symmetry: bool,
    point_group: str | None,
    symmetry_tolerance: float,
    calculate_frequencies: bool,
    temperature: float,
    force_finite_diff_hessian: bool,
    cleanup_frequencies: bool,
    write_modes: bool,
    modes_which: str,
    mode_indices: tuple[int, ...],
    mode_frames: int,
    mode_amplitude: float,
) -> None:
    """Minima optimization using various strategies."""
    calculate_frequencies, selected_modes = _prepare_mode_output(
        write_modes,
        calculate_frequencies,
        mode_frames,
        mode_amplitude,
        mode_indices,
    )
    _run_two_ended_target(
        target="minima",
        strategy=strategy,
        inputs=inputs,
        product=product,
        embedder=embedder,
        default_charge=default_charge,
        default_spin=default_spin,
        require_ts=False,
        optimizer_kw=optimizer_kw,
        remap_atoms=remap_atoms,
        completed_message="Minima optimization completed.",
        calculate_frequencies=calculate_frequencies,
        cleanup_frequencies=cleanup_frequencies,
        write_modes=write_modes,
        modes_which=modes_which,
        selected_modes=selected_modes,
        mode_frames=mode_frames,
        mode_amplitude=mode_amplitude,
        output=output,
        history=history,
        dry_run=dry_run,
        build_run_kwargs=lambda _exp: {
            "strategy": strategy,
            "target": "minima",
            "fmax": fmax,
            "steps": steps,
            "calculate_frequencies": calculate_frequencies,
            "cleanup_frequencies": cleanup_frequencies,
            "temperature": temperature,
            "npoints": npoints,
            "interp": interp,
            "record_history": history,
        },
        backend=backend,
        model_name=model_name,
        model_path=model_path,
        device=device,
        task_name=task_name,
        dftd3_functional=dftd3_functional,
        local_optimizer=local_optimizer,
        constraints=constraints,
        verbose=verbose,
        force_finite_diff_hessian=force_finite_diff_hessian,
        symmetry=symmetry,
        point_group=point_group,
        symmetry_tolerance=symmetry_tolerance,
    )


@main.command()
@click.option(
    "--strategy",
    type=click.Choice(_strategy_choices("ts")),
    default="local",
    show_default=True,
    help="Optimization strategy",
)
@click.argument("inputs", nargs=-1, required=True, metavar="INPUT")
@click.option(
    "--product",
    multiple=True,
    help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "Required for interpolate/cineb/growing_string/dhs. "
        "A reaction SMILES with >> also supplies the product."
    ),
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    default=None,
    callback=_validate_output_option,
    help="Output TS XYZ path",
)
@click.option(
    "--history",
    is_flag=True,
    default=False,
    help="Also write the search path and the TS optimizer history",
)
@click.option(
    "--fmax",
    type=float,
    default=DEFAULT_FMAX,
    show_default=True,
    callback=_validate_positive_float,
    help="Convergence threshold",
)
@click.option(
    "--steps",
    type=click.IntRange(min=1),
    default=None,
    show_default=(
        f"{DEFAULT_OPT_STEPS} (local, interpolate, cineb); "
        f"{DEFAULT_STRATEGY_STEPS} (growing_string, dhs)"
    ),
    help="Max optimization steps. Omit to use the strategy default.",
)
@click.option(
    "--npoints",
    type=click.IntRange(min=1),
    default=None,
    show_default=f"{DEFAULT_PATH_NPOINTS} (interpolate, cineb); {DEFAULT_GSM_MAX_NODES} (growing_string)",
    help="Interpolation images, or growing-string image count when --max-images is omitted.",
)
@click.option(
    "--interp",
    type=click.Choice(CLI_INTERP_METHODS, case_sensitive=False),
    default=DEFAULT_TS_INTERPOLATION,
    show_default=True,
    help="Interpolation method (interpolate/cineb strategies only)",
)
@click.option(
    "--spring-constant",
    type=float,
    default=DEFAULT_NEB_SPRING_CONSTANT,
    show_default=True,
    callback=_validate_positive_float,
    help="Spring constant for CI-NEB (cineb strategy only)",
)
@click.option(
    "--max-images",
    type=click.IntRange(min=1),
    default=None,
    show_default=f"npoints, or {DEFAULT_GSM_MAX_NODES} when both are omitted",
    help="Growing-string image count. Overrides --npoints when set.",
)
@click.option(
    "--distance-threshold",
    type=float,
    default=None,
    show_default=False,
    callback=_validate_positive_float,
    help=f"Distance threshold: growing_string default 0.05; DHS dist_tol default {DEFAULT_DHS_DIST_TOL}",
)
@click.option(
    "--step-size",
    type=float,
    default=None,
    show_default=False,
    callback=_validate_positive_float,
    help=f"Step size: growing_string default 0.1; DHS large_step default {DEFAULT_DHS_LARGE_STEP}",
)
@click.option(
    "--dhs-small-step",
    type=float,
    default=DEFAULT_DHS_SMALL_STEP,
    show_default=True,
    callback=_validate_positive_float,
    help="DHS small step size when images are close (dhs strategy only)",
)
@click.option(
    "--dhs-switch-thresh",
    type=float,
    default=DEFAULT_DHS_SWITCH_THRESH,
    show_default=True,
    callback=_validate_positive_float,
    help="DHS distance below which small_step is used (dhs strategy only)",
)
@click.option(
    "--require-ts/--allow-ts",
    "require_ts",
    default=False,
    show_default=True,
    help="If set, fail when the TS strategy does not yield a validated first-order saddle.",
)
@click.option(
    "--ts-kw",
    multiple=True,
    help="TS optimizer kwargs as key=value, repeatable",
)
@_remap_atoms_option
@_embedder_option
@_common_explorer_options()
def ts(
    strategy: str,
    inputs: tuple[str, ...],
    product: tuple[str, ...],
    remap_atoms: bool,
    embedder: str,
    output: str | None,
    history: bool,
    fmax: float,
    steps: int | None,
    npoints: int | None,
    interp: str,
    spring_constant: float,
    max_images: int | None,
    distance_threshold: float | None,
    step_size: float | None,
    dhs_small_step: float,
    dhs_switch_thresh: float,
    require_ts: bool,
    backend: str,
    model_name: str | None,
    model_path: str | None,
    device: str | None,
    task_name: str | None,
    dftd3_functional: str | None,
    default_charge: int,
    default_spin: int,
    local_optimizer: str,
    optimizer_kw: tuple[str, ...],
    ts_kw: tuple[str, ...],
    constraints: str | None,
    verbose: int,
    dry_run: bool,
    symmetry: bool,
    point_group: str | None,
    symmetry_tolerance: float,
    calculate_frequencies: bool,
    temperature: float,
    force_finite_diff_hessian: bool,
    cleanup_frequencies: bool,
    write_modes: bool,
    modes_which: str,
    mode_indices: tuple[int, ...],
    mode_frames: int,
    mode_amplitude: float,
) -> None:
    """Transition state optimization using various strategies."""
    calculate_frequencies, selected_modes = _prepare_mode_output(
        write_modes,
        calculate_frequencies,
        mode_frames,
        mode_amplitude,
        mode_indices,
    )

    _run_two_ended_target(
        target="ts",
        strategy=strategy,
        inputs=inputs,
        product=product,
        embedder=embedder,
        default_charge=default_charge,
        default_spin=default_spin,
        require_ts=require_ts,
        optimizer_kw=optimizer_kw,
        ts_kw=ts_kw,
        remap_atoms=remap_atoms,
        completed_message="Transition state optimization completed.",
        calculate_frequencies=calculate_frequencies,
        cleanup_frequencies=cleanup_frequencies,
        write_modes=write_modes,
        modes_which=modes_which,
        selected_modes=selected_modes,
        mode_frames=mode_frames,
        mode_amplitude=mode_amplitude,
        output=output,
        history=history,
        dry_run=dry_run,
        build_run_kwargs=lambda _exp: {
            "strategy": strategy,
            "target": "ts",
            "fmax": fmax,
            "steps": steps,
            "calculate_frequencies": calculate_frequencies,
            "cleanup_frequencies": cleanup_frequencies,
            "temperature": temperature,
            "npoints": npoints,
            "interp": interp,
            "spring_constant": spring_constant,
            "max_images": max_images,
            "distance_threshold": distance_threshold,
            "step_size": step_size,
            "dhs_small_step": dhs_small_step,
            "dhs_switch_thresh": dhs_switch_thresh,
            "record_history": history,
        },
        backend=backend,
        model_name=model_name,
        model_path=model_path,
        device=device,
        task_name=task_name,
        dftd3_functional=dftd3_functional,
        local_optimizer=local_optimizer,
        constraints=constraints,
        verbose=verbose,
        force_finite_diff_hessian=force_finite_diff_hessian,
        symmetry=symmetry,
        point_group=point_group,
        symmetry_tolerance=symmetry_tolerance,
    )


main.add_command(cache)


@main.command()
@click.option(
    "--strategy",
    type=click.Choice(_strategy_choices("path")),
    default="neb",
    show_default=True,
    help="Path optimization strategy",
)
@click.argument("structures", nargs=-1, required=True)
@click.option(
    "--product",
    multiple=True,
    help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "When set, positional arguments are reactant fragments and exactly two "
        "endpoints are built. Without --product, each positional argument is one "
        "endpoint (or a multi-frame XYZ). Join fragments in one token with ::."
    ),
)
@_remap_atoms_option
@_embedder_option
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    default=None,
    callback=_validate_output_option,
    help="Output trajectory XYZ path",
)
@click.option(
    "--history",
    is_flag=True,
    default=False,
    help="Also write the NEB iteration history or IRC forward and reverse branches",
)
@click.option(
    "--fmax",
    type=float,
    default=DEFAULT_FMAX,
    show_default=True,
    callback=_validate_positive_float,
    help="Convergence threshold",
)
@click.option(
    "--steps",
    type=click.IntRange(min=1),
    default=None,
    show_default=f"{DEFAULT_OPT_STEPS} (neb, cineb); {DEFAULT_IRC_STEPS} (irc)",
    help="Max optimization steps. Omit to use the strategy default.",
)
@click.option(
    "--npoints",
    type=click.IntRange(min=1),
    default=DEFAULT_PATH_NPOINTS,
    show_default=True,
    help="Number of images in path",
)
@click.option(
    "--interp",
    type=click.Choice(CLI_INTERP_METHODS, case_sensitive=False),
    default=DEFAULT_PATH_INTERPOLATION,
    show_default=True,
    help="Initial interpolation method",
)
@click.option(
    "--spring-constant",
    type=float,
    default=DEFAULT_NEB_SPRING_CONSTANT,
    show_default=True,
    callback=_validate_positive_float,
    help="Spring constant for NEB/CI-NEB",
)
@click.option(
    "--step-size",
    type=float,
    default=DEFAULT_IRC_STEP_SIZE,
    show_default=True,
    callback=_validate_positive_float,
    help="IRC step size (amu^1/2 * Angstrom) (IRC strategy only)",
)
@click.option(
    "--direction",
    type=click.Choice(["forward", "backward", "both"], case_sensitive=False),
    default="both",
    show_default=True,
    help="Direction to follow from TS (IRC strategy only)",
)
@_common_explorer_options(include_freq=False)
def path(
    strategy: str,
    structures: tuple[str, ...],
    product: tuple[str, ...],
    output: str | None,
    history: bool,
    fmax: float,
    steps: int | None,
    npoints: int,
    interp: str,
    spring_constant: float,
    step_size: float,
    direction: str,
    remap_atoms: bool,
    embedder: str,
    backend: str,
    model_name: str | None,
    model_path: str | None,
    device: str | None,
    task_name: str | None,
    dftd3_functional: str | None,
    default_charge: int,
    default_spin: int,
    local_optimizer: str,
    optimizer_kw: tuple[str, ...],
    constraints: str | None,
    verbose: int,
    dry_run: bool,
    symmetry: bool,
    point_group: str | None,
    symmetry_tolerance: float,
    force_finite_diff_hessian: bool,
) -> None:
    """Reaction path optimization using various strategies.

    Strategies:
    - interpolate: Raw path interpolation via --interp (linear, geodesic, or idpp; no optimization)
    - neb: Nudged Elastic Band path optimization
    - cineb: Climbing Image NEB path optimization
    - irc: IRC path from transition state

    Input structures can be provided as:
    - Files, SMILES, ``cid:``, or ``pubchem:`` names, including a mix
    - Multiple endpoints: famex path reactant.xyz "CCO" cid:702
    - Reactant fragments plus ``--product``: famex path r1.xyz r2.xyz --product p.xyz
    - Reaction SMILES: famex path "C=C.C=C>>C1CCC1"
    - Single multi-frame XYZ: famex path path_guess.xyz (all frames used)
    - Single single-frame XYZ: famex path ts.xyz (for IRC strategy)

    Endpoints must have the same number of atoms after assembly and mapping.

    For interpolate, neb, and cineb: provide at least 2 structures.
    For irc: provide 1 structure (transition state).
    """
    product_paths = tuple(p for p in product if p) or None
    reaction = split_reaction_smiles(structures[0]) if len(structures) == 1 else None
    has_reaction_smiles = reaction is not None
    try:
        forbid_multi_arg_reaction_smiles(structures)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    charge_explicit = _cli_param_was_explicit("default_charge")
    spin_explicit = _cli_param_was_explicit("default_spin")
    load_charge = default_charge if charge_explicit else None
    load_spin = default_spin if spin_explicit else None

    if strategy in _PATH_MULTI_STRUCTURE_STRATEGIES and (
        (local_optimizer and local_optimizer.lower() != "default") or optimizer_kw
    ):
        click.echo(
            f"Warning: --local-optimizer and --optimizer-kw are ignored by path '{strategy}' strategy.",
            err=True,
        )

    try:
        if strategy == "irc":
            irc_structures = structures
            if reaction is not None:
                click.echo(
                    "Warning: reaction SMILES product side ignored for IRC strategy",
                    err=True,
                )
                irc_structures = (reaction[0],)
            if product_paths:
                click.echo("Warning: --product ignored for IRC strategy", err=True)
            if len(irc_structures) > 1:
                _raise_or_warn_strategy_requirements(
                    strategy=strategy,
                    target="path",
                    product=None,
                    structures_count=len(irc_structures),
                )
                irc_structures = (irc_structures[0],)
            atoms_list = load_path_structures(
                irc_structures,
                embedder=embedder,
                charge=load_charge,
                spin=load_spin,
                overwrite_charge=charge_explicit,
                overwrite_spin=spin_explicit,
                remap=remap_atoms,
            )
            if len(atoms_list) > 1:
                click.echo(
                    f"Warning: Multi-frame input has {len(atoms_list)} frames; "
                    "IRC strategy uses the last frame",
                    err=True,
                )
                atoms_list = [atoms_list[-1]]
        elif product_paths or has_reaction_smiles:
            atoms_list = load_reaction_endpoints(
                structures,
                product_paths,
                embedder=embedder,
                charge=load_charge,
                spin=load_spin,
                overwrite_charge=charge_explicit,
                overwrite_spin=spin_explicit,
                remap=remap_atoms,
            )
        else:
            atoms_list = load_path_structures(
                structures,
                embedder=embedder,
                charge=load_charge,
                spin=load_spin,
                overwrite_charge=charge_explicit,
                overwrite_spin=spin_explicit,
                remap=remap_atoms,
            )
    except RuntimeError as exc:
        raise click.BadParameter(str(exc)) from exc

    _raise_or_warn_strategy_requirements(
        strategy=strategy, target="path", product=None, structures_count=len(atoms_list)
    )

    optimizer_kwargs = parse_kv_pairs(optimizer_kw)
    ctx = _backend_loading_context(
        backend=backend,
        model_name=model_name,
        model_path=model_path,
        device=device,
        verbose=verbose,
    )
    first_file = structures[0]

    _prepare_and_run(
        create_explorer=lambda: _build_explorer(
            atoms=atoms_list,
            target="path",
            strategy=strategy,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            default_charge=default_charge,
            default_spin=default_spin,
            local_optimizer=local_optimizer,
            optimizer_kwargs=optimizer_kwargs,
            ts_kwargs={},
            constraints=constraints,
            verbose=verbose,
            force_finite_diff_hessian=force_finite_diff_hessian,
            cleanup_frequencies=False,
            task_name=task_name,
            dftd3_functional=dftd3_functional,
            symmetry=symmetry,
            point_group=point_group,
            symmetry_tolerance=symmetry_tolerance,
        ),
        ctx=ctx,
        dry_run=dry_run,
        run_fn=lambda exp: _run_optimization(
            exp=exp,
            strategy=strategy,
            target="path",
            fmax=fmax,
            steps=steps,
            calculate_frequencies=False,
            temperature=STANDARD_TEMPERATURE_K,
            npoints=npoints,
            interp=interp,
            spring_constant=spring_constant,
            step_size=step_size,
            direction=direction,
            climb=(strategy == "cineb"),
            record_history=history,
        ),
        input_path=first_file,
        strategy=strategy,
        target="path",
        output=output,
        history=history,
        completed_message="Path optimization completed.",
        calculate_frequencies=False,
        write_modes=False,
        modes_which="all",
        selected_modes=None,
        mode_frames=DEFAULT_MODE_FRAMES,
        mode_amplitude=DEFAULT_MODE_AMPLITUDE,
    )


__all__ = ["main", "minima", "path", "ts"]


if __name__ == "__main__":
    main()

"""FAMEX Command Line Interface."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import click
from click.core import ParameterSource

from famex.backends.constants import ALL_BACKENDS as KNOWN_BACKENDS
from famex.backends.constants import (
    BACKEND_UMA,
    DEFAULT_CHARGE,
    DEFAULT_EMBEDDER,
    DEFAULT_MULTIPLICITY,
    DEFAULT_SYMMETRY_TOLERANCE,
    EMBEDDERS,
    STANDARD_TEMPERATURE_K,
    UMA_TASKS,
)
from famex.backends.model_names import UMA_DFTD3_FUNCTIONALS
from famex.optimizers.constants import (
    ALL_LOCAL_OPTIMIZER_CHOICES,
    DEFAULT_DHS_DIST_TOL,
    DEFAULT_DHS_LARGE_STEP,
    DEFAULT_DHS_SMALL_STEP,
    DEFAULT_DHS_SWITCH_THRESH,
    DEFAULT_FMAX,
    DEFAULT_GSM_DISTANCE_THRESHOLD,
    DEFAULT_GSM_MAX_NODES,
    DEFAULT_GSM_STEP_SIZE,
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

if TYPE_CHECKING:
    from ase import Atoms

    from famex.core.explorer import Explorer

CLI_TARGET_STRATEGIES: dict[str, tuple[str, ...]] = {
    "minima": ("local", "interpolate"),
    "ts": ("local", "interpolate", "cineb", "growing_string", "dhs"),
    "path": ("interpolate", "neb", "cineb", "irc"),
}
CLI_INTERP_METHODS: tuple[str, ...] = ("linear", "idpp", "geodesic")
_PRODUCT_REQUIRED_STRATEGIES: frozenset[str] = frozenset(
    {"interpolate", "cineb", "growing_string", "dhs"}
)
_PATH_MULTI_STRUCTURE_STRATEGIES: frozenset[str] = frozenset({"interpolate", "neb", "cineb"})
_EXPLORER_OPT_KEYS: tuple[str, ...] = (
    "backend",
    "model_name",
    "model_path",
    "device",
    "task_name",
    "dftd3_functional",
    "default_charge",
    "default_spin",
    "local_optimizer",
    "constraints",
    "verbose",
    "force_finite_diff_hessian",
    "symmetry",
    "point_group",
    "symmetry_tolerance",
)
_STRATEGY_BASE_RUN_KEYS: tuple[str, ...] = (
    "calculate_frequencies",
    "cleanup_frequencies",
    "record_history",
)
_STRATEGY_RUN_KEYS: dict[tuple[str, str], tuple[str, ...]] = {
    ("minima", "local"): ("fmax", "steps", "temperature"),
    ("minima", "interpolate"): ("npoints", "method", "fmax", "steps", "temperature"),
    ("ts", "local"): ("fmax", "steps", "temperature"),
    ("ts", "interpolate"): ("npoints", "method", "fmax", "steps", "temperature"),
    ("ts", "growing_string"): (
        "npoints",
        "max_images",
        "distance_threshold",
        "step_size",
        "fmax",
        "steps",
        "temperature",
    ),
    ("ts", "cineb"): ("npoints", "method", "fmax", "steps", "spring_constant", "temperature"),
    ("ts", "dhs"): (
        "fmax",
        "steps",
        "dist_tol",
        "large_step",
        "small_step",
        "switch_thresh",
        "temperature",
    ),
    ("path", "interpolate"): ("npoints", "method"),
    ("path", "neb"): ("npoints", "method", "fmax", "steps", "spring_constant"),
    ("path", "cineb"): ("npoints", "method", "fmax", "steps", "spring_constant"),
    ("path", "irc"): ("fmax", "steps", "step_size", "direction"),
}


def load_reaction_endpoints(*args: Any, **kwargs: Any) -> list[Atoms]:
    """Lazily delegate to :func:`famex.cli.cli_helpers.load_reaction_endpoints`."""
    from famex.cli.cli_helpers import load_reaction_endpoints as _load

    return _load(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "Explorer":
        from famex.core import Explorer as _Explorer

        globals()["Explorer"] = _Explorer
        return _Explorer
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def _cli_param_was_explicit(param_name: str) -> bool:
    ctx = click.get_current_context(silent=True)
    return ctx is not None and ctx.get_parameter_source(param_name) == ParameterSource.COMMANDLINE


def _validate_float_option(
    param: click.Parameter, value: float | None, *, allow_zero: bool = False
) -> float | None:
    if value is None:
        return None
    from famex.utils.validation import require_non_negative_float, require_positive_float

    name = param.human_readable_name or param.name or "value"
    validator = require_non_negative_float if allow_zero else require_positive_float
    kind = "non-negative" if allow_zero else "positive"
    try:
        return validator(name, value)
    except ValueError as exc:
        raise click.BadParameter(f"{name} must be a {kind} finite number, got {value}") from exc


def _validate_output_option(_ctx: Any, _param: Any, value: str | None) -> str | None:
    if value is not None:
        from famex.utils.path_security import PathSecurityError, validate_output_path

        try:
            validate_output_path(value)
        except PathSecurityError as exc:
            raise click.BadParameter(str(exc)) from exc
    return value


def _validate_backend_option(_ctx: Any, _param: Any, value: str) -> str:
    cleaned = value.strip()
    if cleaned.lower() in KNOWN_BACKENDS:
        return cleaned.lower()
    from famex.backends.registry import calculator_registry

    if calculator_registry.is_registered(cleaned):
        return cleaned
    raise click.BadParameter(
        f"Unknown backend {value!r}. Choose from: {', '.join(sorted(KNOWN_BACKENDS))}"
    )


def _validate_device_option(_ctx: Any, _param: Any, value: str | None) -> str | None:
    if value is None:
        return None
    from famex.utils.device import normalize_device

    try:
        return normalize_device(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def _validate_model_path_option(_ctx: Any, _param: Any, value: str | None) -> str | None:
    if value is not None:
        from famex.utils.path_security import has_unsafe_components

        if not value.strip() or has_unsafe_components(value):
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

    if results.get("frequency_analysis") is None:
        click.echo(
            "Warning: Frequency analysis was requested (--freq) but not found in results. "
            "This may indicate:\n"
            "  - The optimization failed before frequency calculation\n"
            "  - Frequency calculation encountered an error\n"
            "  - The strategy does not support frequency analysis",
            err=True,
        )
        if write_modes:
            raise click.ClickException(
                "Cannot write vibrational modes: frequency analysis is missing."
            )
        return

    from famex.cli.cli_helpers import (
        iter_frequency_entries,
        print_frequency_summary,
        save_results_json,
    )

    freq_analysis = results["frequency_analysis"]
    valid, entries = iter_frequency_entries(freq_analysis)
    if not valid:
        click.echo(
            f"Warning: Frequency analysis result has unexpected type {type(freq_analysis)}. "
            "Expected a dictionary or list of dictionaries.",
            err=True,
        )
        if write_modes:
            raise click.ClickException(
                "Cannot write vibrational modes: frequency analysis has unexpected format."
            )
        return

    if isinstance(freq_analysis, list) and not entries:
        click.echo("Warning: Frequency analysis list is empty", err=True)
    for image_index, item in entries:
        if isinstance(item, dict):
            if image_index is not None:
                click.echo(f"Image {image_index}:")
            print_frequency_summary(item, target=target, validate=True)
        elif item is None:
            click.echo(f"Warning: Frequency analysis missing for image {image_index}.", err=True)
        else:
            click.echo(
                f"Warning: Frequency analysis for image {image_index} has unexpected type {type(item)}.",
                err=True,
            )

    jobs = (
        _vibrational_mode_jobs(results, _entries=(freq_analysis, entries)) if write_modes else None
    )
    save_results_json(results, output_path, validate_frequency=False)
    if jobs is not None:
        from famex.io.modes import modes_output_dir, write_vibrational_modes

        output_dir = modes_output_dir(output_path)
        for atoms, freq_dict, prefix in jobs:
            try:
                written = write_vibrational_modes(
                    atoms,
                    freq_dict,
                    output_dir,
                    which=modes_which,
                    mode_indices=mode_indices,
                    amplitude=mode_amplitude,
                    nframes=mode_frames,
                    filename_prefix=prefix,
                )
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc
            for written_path in written:
                click.echo(f"Saved vibrational mode: {written_path}")


def _vibrational_mode_jobs(
    results: dict[str, Any],
    *,
    _entries: tuple[Any, list[tuple[int | None, Any]]] | None = None,
) -> list[tuple[Atoms, dict[str, Any], str]]:
    """Build (atoms, freq_dict, prefix) jobs or raise if modes cannot be written."""
    from famex.io.run_output import as_atoms_list

    structures = as_atoms_list(results.get("optimized_atoms"))
    if structures is None:
        raise click.ClickException(
            "Cannot write vibrational modes: optimized structures are missing or invalid."
        )

    if _entries is not None:
        freq_analysis, entries = _entries
    else:
        from famex.cli.cli_helpers import iter_frequency_entries

        freq_analysis = results.get("frequency_analysis")
        valid, entries = iter_frequency_entries(freq_analysis)
        if not valid:
            raise click.ClickException(
                "Cannot write vibrational modes: frequency analysis has unexpected format."
            )
    if isinstance(freq_analysis, dict):
        if len(structures) != 1:
            raise click.ClickException(
                "Cannot write vibrational modes: expected one optimized structure."
            )
        return [(structures[0], freq_analysis, "")]
    if len(structures) != len(entries):
        raise click.ClickException(
            "Cannot write vibrational modes: frequency analyses do not match "
            "the optimized structures."
        )

    jobs: list[tuple[Atoms, dict[str, Any], str]] = []
    for (image_index, item), atoms in zip(entries, structures, strict=True):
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


def _check_strategy_requirements(
    *,
    strategy: str,
    target: str,
    product: str | tuple[str, ...] | None = None,
    structures_count: int = 1,
    has_product: bool | None = None,
) -> None:
    """Validate strategy input requirements, raising ``BadParameter`` or echoing warnings."""
    if structures_count < 1:
        raise click.BadParameter(
            f"{strategy} strategy requires at least 1 structure, got {structures_count}"
        )
    product_present = bool(product) if has_product is None else has_product
    if target != "path" and strategy in _PRODUCT_REQUIRED_STRATEGIES and not product_present:
        raise click.BadParameter(f"--product is required for {strategy} strategy")
    if target == "path":
        if strategy in _PATH_MULTI_STRUCTURE_STRATEGIES and structures_count < 2:
            raise click.BadParameter(
                f"{strategy} strategy requires at least 2 structures, got {structures_count}"
            )
        if strategy == "irc" and structures_count > 1:
            click.echo(
                f"Warning: IRC strategy uses only the first structure, "
                f"ignoring {structures_count - 1} additional structure(s)",
                err=True,
            )


def _cli_load_kwargs(opts: Mapping[str, Any]) -> dict[str, Any]:
    charge_explicit = _cli_param_was_explicit("default_charge")
    spin_explicit = _cli_param_was_explicit("default_spin")
    return {
        "embedder": opts["embedder"],
        "charge": opts["default_charge"] if charge_explicit else None,
        "spin": opts["default_spin"] if spin_explicit else None,
        "overwrite_charge": charge_explicit,
        "overwrite_spin": spin_explicit,
        "remap": opts["remap_atoms"],
    }


def _strip_ignored_product(
    inputs: tuple[str, ...],
    reaction: tuple[str, str] | None,
    product_paths: tuple[str, ...] | None,
    strategy_label: str,
) -> tuple[str, ...]:
    if reaction is not None:
        click.echo(
            f"Warning: reaction SMILES product side ignored for {strategy_label} strategy",
            err=True,
        )
        inputs = (reaction[0],)
    if product_paths:
        click.echo(f"Warning: --product ignored for {strategy_label} strategy", err=True)
    return inputs


def _load_two_ended_inputs(
    inputs: tuple[str, ...],
    opts: Mapping[str, Any],
    *,
    strategy: str,
    target: str,
) -> list[Atoms]:
    """Shared minima/ts loading for reaction SMILES and ``--product`` fragments."""
    from famex.io.reaction_smiles import split_reaction_smiles

    product_paths = tuple(p for p in opts["product"] if p) or None
    try:
        reaction = split_reaction_smiles(inputs[0]) if len(inputs) == 1 else None
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    has_reaction_smiles = reaction is not None
    _check_strategy_requirements(
        strategy=strategy,
        target=target,
        product=product_paths,
        has_product=bool(product_paths) or has_reaction_smiles,
    )

    reactant_inputs = (
        _strip_ignored_product(inputs, reaction, product_paths, "local")
        if strategy == "local"
        else inputs
    )
    return load_reaction_endpoints(
        reactant_inputs,
        product_paths if strategy != "local" else None,
        **_cli_load_kwargs(opts),
    )


def _backend_loading_context(opts: Mapping[str, Any]) -> AbstractContextManager[list[str]]:
    verbose = int(opts.get("verbose", 0))
    if verbose < 2:
        from famex.utils.ml_warnings import quiet_backend_loading

        return quiet_backend_loading(
            opts["backend"],
            opts.get("model_name"),
            opts.get("model_path"),
            opts.get("device"),
            show_model_info=False,
            verbose=verbose,
        )
    return nullcontext([])


def _build_explorer(
    *,
    atoms: Any,
    target: str,
    strategy: str,
    optimizer_kwargs: dict[str, Any],
    ts_kwargs: dict[str, Any],
    cleanup_frequencies: bool,
    opts: Mapping[str, Any],
) -> Explorer:
    atoms_for_explorer = atoms[0] if isinstance(atoms, list) and len(atoms) == 1 else atoms
    explorer_kwargs = {k: opts[k] for k in _EXPLORER_OPT_KEYS if k in opts}
    explorer_cls = cast("type[Explorer]", globals().get("Explorer") or __getattr__("Explorer"))
    return explorer_cls(
        atoms=atoms_for_explorer,
        target=target,
        strategy=strategy,
        optimizer_kwargs=optimizer_kwargs,
        ts_kwargs=ts_kwargs,
        cleanup_frequencies=cleanup_frequencies,
        **explorer_kwargs,
    )


def _validate_preflight(exp: Explorer, *, dry_run: bool) -> dict[str, Any]:
    """Validate strategy/optimizer/constraints/electronic-state before running or dry-run."""
    from famex.core.exceptions import FAMEXError, StrategyNotFoundError

    prefix = "Dry-run failed: " if dry_run else ""
    try:
        explanation = exp.explain_run()
    except StrategyNotFoundError as exc:
        raise click.ClickException(f"{prefix}{exc}") from exc
    if not explanation.get("valid", True):
        raise click.ClickException(
            f"{prefix}{explanation.get('notes') or 'invalid run configuration'}"
        )

    if getattr(exp, "constraints", None) and exp.atoms_list:
        try:
            exp.apply_constraints(exp.atoms_list[0].copy())
        except (FAMEXError, ValueError) as exc:
            lead = "Dry-run failed: invalid --constraints" if dry_run else "Invalid --constraints"
            raise click.ClickException(f"{lead}: {exc}") from exc

    if dry_run:
        for atoms in exp.atoms_list:
            try:
                exp.calculator_manager.validate_electronic_state(atoms)
            except ValueError as exc:
                raise click.ClickException(f"{prefix}{exc}") from exc
    return explanation


def _filter_strategy_run_kwargs(
    target: str,
    strategy: str,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize and filter CLI run kwargs for ``(target, strategy)``, omitting ``None``."""
    default_interp = DEFAULT_TS_INTERPOLATION if target == "ts" else DEFAULT_PATH_INTERPOLATION
    interp = kwargs.get("interp")
    direction = kwargs.get("direction")

    candidates: dict[str, Any] = dict(kwargs)
    if "method" not in candidates:
        candidates["method"] = (
            interp.lower() if isinstance(interp, str) and interp else default_interp
        )
    candidates["direction"] = (
        direction.lower() if isinstance(direction, str) and direction else "both"
    )
    for src_key, dst_key, default in (
        ("distance_threshold", "dist_tol", DEFAULT_DHS_DIST_TOL),
        ("step_size", "large_step", DEFAULT_DHS_LARGE_STEP),
        ("dhs_small_step", "small_step", None),
        ("dhs_switch_thresh", "switch_thresh", None),
    ):
        src_val = kwargs.get(src_key)
        candidates[dst_key] = src_val if src_val is not None else kwargs.get(dst_key, default)

    allowed_keys = _STRATEGY_BASE_RUN_KEYS + _STRATEGY_RUN_KEYS.get((target, strategy), ())
    return {
        key: candidates[key]
        for key in allowed_keys
        if key in candidates and candidates[key] is not None
    }


def _run_optimization(exp: Explorer, strategy: str, target: str, **kwargs: Any) -> dict[str, Any]:
    return exp.run(**_filter_strategy_run_kwargs(target, strategy, kwargs))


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
    from famex.cli.cli_helpers import input_stem
    from famex.io.run_output import write_run_outputs

    output_result = write_run_outputs(
        results,
        input_stem(input_path),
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


def _execute_target(
    *,
    target: str,
    strategy: str,
    atoms_list: list[Atoms],
    input_path: str,
    completed_message: str,
    opts: Mapping[str, Any],
    require_ts: bool = False,
    ts_kw: tuple[str, ...] = (),
) -> None:
    """Build Explorer, run preflight/dry-run or optimization, and save outputs."""
    from famex.cli.cli_helpers import input_stem, parse_kv_pairs
    from famex.core.exceptions import FAMEXError
    from famex.io.run_output import validate_run_output_paths
    from famex.utils.ml_warnings import install_runtime_ml_filters
    from famex.utils.path_security import PathSecurityError

    verbose = int(opts.get("verbose", 0))
    output = opts.get("output")
    history = bool(opts.get("history", False))
    dry_run = bool(opts.get("dry_run", False))
    allow_unconverged = bool(opts.get("allow_unconverged", False))
    write_modes = bool(opts.get("write_modes", False))
    calculate_frequencies = True if write_modes else bool(opts.get("calculate_frequencies", False))
    selected_modes = (list(opts.get("mode_indices", ())) or None) if write_modes else None
    cleanup_frequencies = bool(opts.get("cleanup_frequencies", False))

    parsed_opt_kwargs = parse_kv_pairs(opts.get("optimizer_kw", ()))
    parsed_ts_kwargs = parse_kv_pairs(ts_kw)
    if target == "ts":
        ts_kwargs: dict[str, Any] = {**parsed_opt_kwargs, **parsed_ts_kwargs}
        optimizer_kwargs: dict[str, Any] = {}
    else:
        optimizer_kwargs, ts_kwargs = parsed_opt_kwargs, parsed_ts_kwargs
    if require_ts:
        ts_kwargs["require_ts"] = True

    install_runtime_ml_filters(verbosity=verbose)

    try:
        validate_run_output_paths(
            input_stem(input_path),
            target=target,
            strategy=strategy,
            output=output,
            history=history,
            write_modes=write_modes,
            write_json=bool(calculate_frequencies or cleanup_frequencies or require_ts),
        )
    except (PathSecurityError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    full_run_kwargs = {
        **opts,
        "calculate_frequencies": calculate_frequencies,
        "cleanup_frequencies": cleanup_frequencies,
        "record_history": history,
    }

    try:
        with _backend_loading_context(opts):
            explorer = _build_explorer(
                atoms=atoms_list,
                target=target,
                strategy=strategy,
                optimizer_kwargs=optimizer_kwargs,
                ts_kwargs=ts_kwargs,
                cleanup_frequencies=cleanup_frequencies,
                opts=opts,
            )

            explanation = _validate_preflight(explorer, dry_run=dry_run)
            if dry_run:
                click.echo("Dry-run analysis:")
                for label, key in (
                    ("Target", "target"),
                    ("Strategy", "strategy"),
                    ("Runner", "runner"),
                    ("Valid", "valid"),
                    ("Notes", "notes"),
                ):
                    click.echo(f"   {label}: {explanation.get(key)}")
                return

            results = _run_optimization(
                explorer, strategy=strategy, target=target, **full_run_kwargs
            )

        converged = results.get("converged")
        did_not_converge = (isinstance(converged, list) and not all(converged)) or (
            converged is not None and not isinstance(converged, list) and not bool(converged)
        )
        if did_not_converge:
            click.echo(
                "Warning: Optimization did not reach force convergence within the step limit.",
                err=True,
            )

        out = _save_run_output(
            results, input_path, strategy, target, output, history, completed_message
        )
        _handle_frequency_results(
            results,
            out,
            target=target,
            calculate_frequencies=calculate_frequencies
            or (results.get("frequency_analysis") is not None),
            write_modes=write_modes,
            modes_which=str(opts.get("modes_which", "all")),
            mode_indices=selected_modes,
            mode_frames=int(opts.get("mode_frames", DEFAULT_MODE_FRAMES)),
            mode_amplitude=float(opts.get("mode_amplitude", DEFAULT_MODE_AMPLITUDE)),
        )

        if did_not_converge and not allow_unconverged:
            click_ctx = click.get_current_context(silent=True)
            if click_ctx is not None:
                click_ctx.exit(1)
            raise SystemExit(1)
    except (click.ClickException, click.exceptions.Exit, click.Abort):
        raise
    except (FAMEXError, OSError, ValueError, RuntimeError, TypeError) as exc:
        if verbose >= 2:
            raise
        raise click.ClickException(str(exc)) from exc


def _flag(*decls: str, help: str, **kw: Any) -> Callable[[Any], Any]:
    return click.option(*decls, is_flag=True, default=False, help=help, **kw)


def _float_opt(
    *decls: str,
    default: float | None,
    help: str,
    non_negative: bool = False,
    show_default: bool | str = True,
) -> Callable[[Any], Any]:
    return click.option(
        *decls,
        type=float,
        default=default,
        show_default=show_default,
        callback=lambda _ctx, p, v: _validate_float_option(p, v, allow_zero=non_negative),
        help=help,
    )


def _choice_opt(
    *decls: str,
    choices: Any,
    default: str | None,
    help: str,
    case_sensitive: bool = False,
    show_default: bool = True,
) -> Callable[[Any], Any]:
    return click.option(
        *decls,
        type=click.Choice(choices, case_sensitive=case_sensitive),
        default=default,
        show_default=show_default,
        help=help,
    )


def _int_opt(
    *decls: str,
    min_val: int,
    default: int | None,
    help: str,
    show_default: bool | str = True,
) -> Callable[[Any], Any]:
    return click.option(
        *decls,
        type=click.IntRange(min=min_val),
        default=default,
        show_default=show_default,
        help=help,
    )


_FORCE_FD_OPT = _flag(
    "--force-finite-diff-hessian",
    "force_finite_diff_hessian",
    help="Force use of finite difference hessians for TS optimizers and frequency calculations",
)

_SHARED_OPTION_DECORATORS: tuple[Callable[[Any], Any], ...] = (
    click.option(
        "--remap-atoms/--no-remap-atoms",
        "remap_atoms",
        default=False,
        show_default=True,
        help="Allow connectivity-based atom remapping when aligning two structure files (disabled by default to preserve user atom ordering).",
    ),
    _choice_opt(
        "--embedder",
        choices=list(EMBEDDERS),
        default=DEFAULT_EMBEDDER,
        case_sensitive=True,
        help="SMILES 3D method: pysmiles (UFF distance geometry) or rdkit (ETKDGv3)",
    ),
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
        help=f"UMA task head: {'|'.join(UMA_TASKS)} (default: omol; ignored for non-UMA backends)",
    ),
    _choice_opt(
        "--dftd3-functional",
        choices=sorted(UMA_DFTD3_FUNCTIONALS),
        default=None,
        show_default=False,
        help="Optional FairChem DFT-D3(BJ) wrap for UMA (e.g. r2scan with uma-s-1p2p1-ft-r2scan)",
    ),
    click.option(
        "--default-charge",
        type=int,
        default=DEFAULT_CHARGE,
        show_default=True,
        help="Default molecular charge",
    ),
    _int_opt(
        "--default-spin",
        min_val=0,
        default=DEFAULT_MULTIPLICITY,
        help="Default spin multiplicity (use 0 for non-omol UMA tasks)",
    ),
    _choice_opt(
        "--local-optimizer",
        "local_optimizer",
        choices=ALL_LOCAL_OPTIMIZER_CHOICES,
        default="default",
        help="Local optimizer: default|lbfgs|bfgs|fire|sella|sella-analytical|trust-krylov|trust-ncg|trust-exact|rfo|newton-cg (lbfgs|bfgs|fire|newton-cg are minima/IRC-only; rfo is TS-only; default=auto-select based on target)",
    ),
    click.option("--optimizer-kw", multiple=True, help="Optimizer kwargs as key=value, repeatable"),
    click.option(
        "--constraints",
        default=None,
        help="Constraints spec string; e.g., 'fix 0,1; harmonic_bond 2,3 k=5.0; fixinternals_bond 4,5 value=1.25' (fixinternals value= units: Å for bonds, degrees for angles/dihedrals)",
    ),
    click.option(
        "--verbose",
        "-v",
        count=True,
        default=0,
        help="Verbosity: default quiet, -v normal, -vv or more debug",
    ),
    _flag("--dry-run", help="Validate inputs and show strategy selection without running"),
    _flag(
        "--allow-unconverged",
        help="Exit with code 0 even if optimization does not converge within --steps",
    ),
    click.option(
        "--no-symmetry",
        "symmetry",
        is_flag=True,
        flag_value=False,
        default=True,
        help="Disable point-group detection and force/Hessian symmetrization (enabled by default via libmolsymm)",
    ),
    click.option(
        "--point-group",
        default=None,
        help="Enforce this point group (e.g. C2v). Projects input geometry onto the group within --symmetry-tolerance, or errors if incompatible",
    ),
    _float_opt(
        "--symmetry-tolerance",
        default=DEFAULT_SYMMETRY_TOLERANCE,
        help="libmolsymm primary geometry tolerance in Å",
    ),
)

_FREQ_OPTION_DECORATORS: tuple[Callable[[Any], Any], ...] = (
    _flag(
        "--freq",
        "--frequencies",
        "calculate_frequencies",
        help="Perform frequency analysis after optimization (includes thermodynamic properties)",
    ),
    _float_opt(
        "--temperature",
        default=STANDARD_TEMPERATURE_K,
        help="Temperature in Kelvin for thermodynamic calculations (must be > 0)",
    ),
    _FORCE_FD_OPT,
    _flag(
        "--cleanup-frequencies",
        "cleanup_frequencies",
        help="After optimization, run Hessian-based cleanup from the final geometry until there are 0 (minima) or 1 (TS) relevant imaginary frequencies",
    ),
    _flag(
        "--write-modes",
        help="Write each vibrational mode as a multi-frame XYZ animation. Implies --freq.",
    ),
    _choice_opt(
        "--modes",
        "modes_which",
        choices=["all", "imaginary"],
        default="all",
        case_sensitive=True,
        help="Which modes to animate when --write-modes is set. Ignored when --mode-index is given.",
    ),
    click.option(
        "--mode-index",
        "mode_indices",
        multiple=True,
        type=click.IntRange(min=0),
        help="Vibrational mode index to write, repeatable. Overrides --modes.",
    ),
    _int_opt(
        "--mode-frames",
        min_val=3,
        default=DEFAULT_MODE_FRAMES,
        help="Frames per vibrational-mode animation (minimum 3).",
    ),
    _float_opt(
        "--mode-amplitude",
        default=DEFAULT_MODE_AMPLITUDE,
        help="Largest atomic displacement in each mode animation, in angstroms.",
    ),
)


def _common_cli_options(
    *,
    product_help: str,
    output_help: str,
    history_help: str,
    steps_default: int | None,
    steps_show_default: bool | str,
    steps_help: str,
    npoints_min: int,
    npoints_default: int | None,
    npoints_show_default: bool | str,
    npoints_help: str,
    interp_default: str,
    interp_help: str,
    include_freq: bool = True,
    include_spring_constant: bool = False,
    spring_help: str = "Spring constant for NEB/CI-NEB",
) -> Callable[[Any], Any]:
    """Attach shared CLI options for ``minima``, ``ts``, and ``path``."""

    def decorator(func: Any) -> Any:
        opts: list[Any] = [
            click.option("--product", multiple=True, help=product_help),
            click.option(
                "--output",
                type=click.Path(dir_okay=False),
                default=None,
                callback=_validate_output_option,
                help=output_help,
            ),
            _flag("--history", help=history_help),
            _float_opt("--fmax", default=DEFAULT_FMAX, help="Convergence threshold"),
            _int_opt(
                "--steps",
                min_val=1,
                default=steps_default,
                show_default=steps_show_default,
                help=steps_help,
            ),
            _int_opt(
                "--npoints",
                min_val=npoints_min,
                default=npoints_default,
                show_default=npoints_show_default,
                help=npoints_help,
            ),
            _choice_opt(
                "--interp", choices=CLI_INTERP_METHODS, default=interp_default, help=interp_help
            ),
        ]
        if include_spring_constant:
            opts.append(
                _float_opt(
                    "--spring-constant",
                    default=DEFAULT_NEB_SPRING_CONSTANT,
                    non_negative=True,
                    help=spring_help,
                )
            )
        opts.extend(_SHARED_OPTION_DECORATORS)
        opts.extend(_FREQ_OPTION_DECORATORS if include_freq else (_FORCE_FD_OPT,))
        for opt in reversed(opts):
            func = opt(func)
        return func

    return decorator


_MAIN_HELP = """\
FAMEX CLI: Fast mechanistic explorer with ML potentials.

\b
Commands:
  famex minima : Minima optimization (outputs single structure)
  famex ts     : Transition state optimization (outputs single TS)
  famex path   : Reaction path optimization (outputs trajectories)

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
  famex minima --strategy local molecule.xyz --backend mace --model-name mace-omol-0 --device cuda\
"""


@click.group(help=_MAIN_HELP)
@click.version_option()
def main() -> None:
    """Provide main CLI entry point."""


@main.command()
@_choice_opt(
    "--strategy",
    choices=list(CLI_TARGET_STRATEGIES["minima"]),
    default="local",
    case_sensitive=True,
    help="Optimization strategy",
)
@click.argument("inputs", nargs=-1, required=True, metavar="INPUT")
@_common_cli_options(
    product_help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "Required for interpolate. A reaction SMILES with >> also supplies the product."
    ),
    output_help="Output optimized XYZ path",
    history_help="Also write the optimizer step history",
    steps_default=DEFAULT_OPT_STEPS,
    steps_show_default=True,
    steps_help="Max optimization steps",
    npoints_min=2,
    npoints_default=DEFAULT_PATH_NPOINTS,
    npoints_show_default=True,
    npoints_help="Number of interpolation points (interpolate strategy only)",
    interp_default=DEFAULT_PATH_INTERPOLATION,
    interp_help="Interpolation method (interpolate strategy only)",
)
def minima(strategy: str, inputs: tuple[str, ...], **opts: Any) -> None:
    """Minima optimization using various strategies."""
    atoms_list = _load_two_ended_inputs(inputs, opts, strategy=strategy, target="minima")
    _execute_target(
        target="minima",
        strategy=strategy,
        atoms_list=atoms_list,
        input_path=inputs[0],
        completed_message="Minima optimization completed.",
        opts=opts,
    )


@main.command()
@_choice_opt(
    "--strategy",
    choices=list(CLI_TARGET_STRATEGIES["ts"]),
    default="local",
    case_sensitive=True,
    help="Optimization strategy",
)
@click.argument("inputs", nargs=-1, required=True, metavar="INPUT")
@click.option(
    "--max-images",
    type=click.IntRange(min=3),
    default=None,
    show_default=f"npoints, or {DEFAULT_GSM_MAX_NODES} when both are omitted",
    help="Growing-string image count. Overrides --npoints when set.",
)
@_float_opt(
    "--distance-threshold",
    default=None,
    non_negative=True,
    show_default=False,
    help=(
        f"Distance threshold: growing_string default {DEFAULT_GSM_DISTANCE_THRESHOLD}; "
        f"DHS dist_tol default {DEFAULT_DHS_DIST_TOL}"
    ),
)
@_float_opt(
    "--step-size",
    default=None,
    show_default=False,
    help=(
        f"Step size: growing_string default {DEFAULT_GSM_STEP_SIZE}; "
        f"DHS large_step default {DEFAULT_DHS_LARGE_STEP}"
    ),
)
@_float_opt(
    "--dhs-small-step",
    default=DEFAULT_DHS_SMALL_STEP,
    help="DHS small step size when images are close (dhs strategy only)",
)
@_float_opt(
    "--dhs-switch-thresh",
    default=DEFAULT_DHS_SWITCH_THRESH,
    non_negative=True,
    help="DHS distance below which small_step is used (dhs strategy only)",
)
@click.option(
    "--require-ts/--allow-ts",
    "require_ts",
    default=False,
    show_default=True,
    help="If set, fail when the TS strategy does not yield a validated first-order saddle.",
)
@click.option("--ts-kw", multiple=True, help="TS optimizer kwargs as key=value, repeatable")
@_common_cli_options(
    product_help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "Required for interpolate/cineb/growing_string/dhs. "
        "A reaction SMILES with >> also supplies the product."
    ),
    output_help="Output TS XYZ path",
    history_help="Also write the search path and the TS optimizer history",
    steps_default=None,
    steps_show_default=(
        f"{DEFAULT_OPT_STEPS} (local, interpolate, cineb); "
        f"{DEFAULT_STRATEGY_STEPS} (growing_string, dhs)"
    ),
    steps_help="Max optimization steps. Omit to use the strategy default.",
    npoints_min=3,
    npoints_default=None,
    npoints_show_default=(
        f"{DEFAULT_PATH_NPOINTS} (interpolate, cineb); {DEFAULT_GSM_MAX_NODES} (growing_string)"
    ),
    npoints_help="Interpolation images (>= 3), or growing-string image count when --max-images is omitted.",
    interp_default=DEFAULT_TS_INTERPOLATION,
    interp_help="Interpolation method (interpolate/cineb strategies only)",
    include_spring_constant=True,
    spring_help="Spring constant for CI-NEB (cineb strategy only)",
)
def ts(
    strategy: str,
    inputs: tuple[str, ...],
    require_ts: bool,
    ts_kw: tuple[str, ...],
    **opts: Any,
) -> None:
    """Transition state optimization using various strategies."""
    atoms_list = _load_two_ended_inputs(inputs, opts, strategy=strategy, target="ts")
    _execute_target(
        target="ts",
        strategy=strategy,
        atoms_list=atoms_list,
        input_path=inputs[0],
        completed_message="Transition state optimization completed.",
        require_ts=require_ts,
        ts_kw=ts_kw,
        opts=opts,
    )


@main.command()
@_choice_opt(
    "--strategy",
    choices=list(CLI_TARGET_STRATEGIES["path"]),
    default="neb",
    case_sensitive=True,
    help="Path optimization strategy",
)
@click.argument("structures", nargs=-1, required=True)
@_float_opt(
    "--step-size",
    default=DEFAULT_IRC_STEP_SIZE,
    help="IRC step size (amu^1/2 * Angstrom) (IRC strategy only)",
)
@_choice_opt(
    "--direction",
    choices=["forward", "backward", "both"],
    default="both",
    help="Direction to follow from TS (IRC strategy only)",
)
@_common_cli_options(
    product_help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "When set, positional arguments are reactant fragments and exactly two "
        "endpoints are built. Without --product, each positional argument is one "
        "endpoint (or a multi-frame XYZ). Join fragments in one token with ::."
    ),
    output_help="Output trajectory XYZ path",
    history_help="Also write the NEB iteration history or IRC forward and reverse branches",
    steps_default=None,
    steps_show_default=f"{DEFAULT_OPT_STEPS} (neb, cineb); {DEFAULT_IRC_STEPS} (irc)",
    steps_help="Max optimization steps. Omit to use the strategy default.",
    npoints_min=2,
    npoints_default=DEFAULT_PATH_NPOINTS,
    npoints_show_default=True,
    npoints_help="Number of images in path",
    interp_default=DEFAULT_PATH_INTERPOLATION,
    interp_help="Initial interpolation method",
    include_freq=False,
    include_spring_constant=True,
)
def path(
    strategy: str,
    structures: tuple[str, ...],
    **opts: Any,
) -> None:
    """Reaction path optimization using various strategies."""
    from famex.cli.cli_helpers import load_path_structures
    from famex.io.reaction_smiles import forbid_multi_arg_reaction_smiles, split_reaction_smiles

    if strategy in {"neb", "cineb"} and opts["npoints"] < 3:
        raise click.BadParameter(
            f"--npoints must be at least 3 for {strategy} strategy",
            param_hint="--npoints",
        )

    product_paths = tuple(p for p in opts["product"] if p) or None
    try:
        reaction = split_reaction_smiles(structures[0]) if len(structures) == 1 else None
        forbid_multi_arg_reaction_smiles(structures)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc

    load_kwargs = _cli_load_kwargs(opts)

    local_opt = opts["local_optimizer"]
    if strategy in _PATH_MULTI_STRUCTURE_STRATEGIES and (
        (local_opt and local_opt.lower() != "default") or opts["optimizer_kw"]
    ):
        click.echo(
            f"Warning: --local-optimizer and --optimizer-kw are ignored by path '{strategy}' strategy.",
            err=True,
        )

    if strategy == "irc":
        irc_structures = _strip_ignored_product(structures, reaction, product_paths, "IRC")
        if len(irc_structures) > 1:
            _check_strategy_requirements(
                strategy=strategy, target="path", structures_count=len(irc_structures)
            )
            irc_structures = (irc_structures[0],)
        atoms_list = load_path_structures(irc_structures, last_only=True, **load_kwargs)
    elif product_paths or reaction is not None:
        atoms_list = load_reaction_endpoints(structures, product_paths, **load_kwargs)
    else:
        atoms_list = load_path_structures(structures, **load_kwargs)

    _check_strategy_requirements(strategy=strategy, target="path", structures_count=len(atoms_list))
    _execute_target(
        target="path",
        strategy=strategy,
        atoms_list=atoms_list,
        input_path=structures[0],
        completed_message="Path optimization completed.",
        opts=opts,
    )


__all__ = ["main", "minima", "path", "ts"]


if __name__ == "__main__":
    main()

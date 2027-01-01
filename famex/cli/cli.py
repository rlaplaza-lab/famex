"""FAMEX Command Line Interface."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import click
from click.core import ParameterSource

from famex.backends.constants import ALL_BACKENDS as KNOWN_BACKENDS
from famex.backends.constants import (
    BACKEND_UMA,
    CALCULATOR_OPTION_KEYS,
    DEFAULT_CHARGE,
    DEFAULT_EMBEDDER,
    DEFAULT_MULTIPLICITY,
    EMBEDDERS,
    STANDARD_TEMPERATURE_K,
    UMA_TASKS,
)
from famex.backends.model_names import UMA_DFTD3_FUNCTIONALS
from famex.optimizers.constants import (
    CANONICAL_LOCAL_OPTIMIZERS,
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
    DOCK_MODES,
    MIN_MODE_FRAMES,
)
from famex.utils.path_security import validate_optional_model_path, validate_output_path

if TYPE_CHECKING:
    from ase import Atoms

    from famex.core.explorer import Explorer
    from famex.io.modes import PreparedVibrationalModes

_MISSING_FREQ_WARNING = (
    "Warning: Frequency analysis was requested (--freq) but not found in results. "
    "This may indicate:\n"
    "  - The optimization failed before frequency calculation\n"
    "  - Frequency calculation encountered an error\n"
    "  - The strategy does not support frequency analysis"
)

CLI_INTERP_METHODS: tuple[str, ...] = ("linear", "idpp", "geodesic")
_EXPLORER_OPT_KEYS: tuple[str, ...] = (
    *CALCULATOR_OPTION_KEYS,
    "default_charge",
    "default_spin",
    "local_optimizer",
    "constraints",
    "verbose",
    "force_finite_diff_hessian",
    "symmetry",
    "point_group",
    "symmetry_tolerance",
    "dock_mode",
)
_STRATEGY_BASE_RUN_KEYS: tuple[str, ...] = (
    "calculate_frequencies",
    "cleanup_frequencies",
    "record_history",
)
_MINIMA_TS_BASE: tuple[str, ...] = ("fmax", "steps", "temperature")


class _CLIStrategySpec(NamedTuple):
    run_keys: tuple[str, ...]
    requires_product: bool = False
    min_structures: int = 1
    supports_local_opt: bool = True
    supports_dock_mode: bool = True
    supports_force_fd: bool = True
    supports_cleanup_freq: bool = True


_S = _CLIStrategySpec
_STRATEGY_SPECS: dict[tuple[str, str], _CLIStrategySpec] = {
    ("minima", "local"): _S(_MINIMA_TS_BASE, supports_dock_mode=False),
    ("minima", "interpolate"): _S(("npoints", "method", *_MINIMA_TS_BASE), requires_product=True),
    ("minima", "global"): _S(
        (
            *_MINIMA_TS_BASE,
            "n_conf",
            "energy_window",
            "rmsd_tol",
            "search_mode",
            "seed_method",
            "seed",
            "embed_config",
        ),
        supports_local_opt=False,
        supports_dock_mode=False,
        supports_cleanup_freq=False,
    ),
    ("minima", "dock"): _S(
        (
            *_MINIMA_TS_BASE,
            "n_poses",
            "n_refine",
            "reactive_pairs",
            "polish_unbiased",
            "relax_docked",
            "rmsd_tol",
            "seed",
        ),
        supports_dock_mode=False,
        supports_cleanup_freq=False,
    ),
    ("ts", "local"): _S(_MINIMA_TS_BASE, supports_dock_mode=False),
    ("ts", "interpolate"): _S(("npoints", "method", *_MINIMA_TS_BASE), requires_product=True),
    ("ts", "cineb"): _S(
        ("npoints", "method", *_MINIMA_TS_BASE, "spring_constant", "path_fmax"),
        requires_product=True,
    ),
    ("ts", "growing_string"): _S(
        ("npoints", "distance_threshold", "step_size", *_MINIMA_TS_BASE), requires_product=True
    ),
    ("ts", "dhs"): _S(
        (*_MINIMA_TS_BASE, "dist_tol", "large_step", "small_step", "switch_thresh"),
        requires_product=True,
    ),
    ("path", "interpolate"): _S(
        ("npoints", "method"), min_structures=2, supports_local_opt=False, supports_force_fd=False
    ),
    ("path", "neb"): _S(
        ("npoints", "method", "fmax", "steps", "spring_constant"),
        min_structures=2,
        supports_local_opt=False,
        supports_force_fd=False,
    ),
    ("path", "cineb"): _S(
        ("npoints", "method", "fmax", "steps", "spring_constant"),
        min_structures=2,
        supports_local_opt=False,
        supports_force_fd=False,
    ),
    ("path", "irc"): _S(("fmax", "steps", "step_size", "direction"), supports_dock_mode=False),
}
CLI_TARGET_STRATEGIES: dict[str, tuple[str, ...]] = {
    t: tuple(s for tgt, s in _STRATEGY_SPECS if tgt == t) for t in ("minima", "ts", "path")
}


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


def _optional_validator(
    fn: Callable[[str], Any],
) -> Callable[[Any, Any, str | None], str | None]:
    def _callback(_ctx: Any, _param: Any, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            result = fn(value)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc
        return result if isinstance(result, str) else value

    return _callback


def _normalize_device_lazy(value: str) -> str:
    from famex.utils.device import normalize_device

    return normalize_device(value)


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


def _prepare_mode_jobs(
    results: dict[str, Any],
    *,
    modes_which: str,
    mode_indices: list[int] | None,
    mode_amplitude: float,
    mode_frames: int,
) -> list[tuple[Atoms, PreparedVibrationalModes]]:
    """Validate frequency results and prepare vibrational-mode jobs once before writing."""
    from famex.cli.cli_helpers import iter_frequency_entries
    from famex.io.modes import prepare_vibrational_modes
    from famex.io.run_output import as_atoms_list

    freq_analysis = results.get("frequency_analysis")
    if freq_analysis is None:
        click.echo(_MISSING_FREQ_WARNING, err=True)
        raise click.ClickException("Cannot write vibrational modes: frequency analysis is missing.")

    structures = as_atoms_list(results.get("optimized_atoms"))
    if structures is None:
        raise click.ClickException(
            "Cannot write vibrational modes: optimized structures are missing or invalid."
        )

    valid, entries = iter_frequency_entries(freq_analysis)
    if not valid:
        raise click.ClickException(
            "Cannot write vibrational modes: frequency analysis has unexpected format."
        )

    raw_jobs: list[tuple[Atoms, dict[str, Any], str]] = []
    if isinstance(freq_analysis, dict):
        if len(structures) != 1:
            raise click.ClickException(
                "Cannot write vibrational modes: expected one optimized structure."
            )
        raw_jobs.append((structures[0], freq_analysis, ""))
    else:
        if len(structures) != len(entries):
            raise click.ClickException(
                "Cannot write vibrational modes: frequency analyses do not match "
                "the optimized structures."
            )
        for (image_index, item), atoms in zip(entries, structures, strict=True):
            if isinstance(item, dict):
                raw_jobs.append((atoms, item, f"image{image_index}_"))
            else:
                click.echo(
                    f"Warning: Skipping vibrational modes for image {image_index}; "
                    "frequency analysis is missing.",
                    err=True,
                )
        if not raw_jobs:
            raise click.ClickException(
                "Cannot write vibrational modes: no frequency analysis was available."
            )

    prepared_jobs: list[tuple[Atoms, PreparedVibrationalModes]] = []
    for atoms, freq_dict, prefix in raw_jobs:
        try:
            prepared = prepare_vibrational_modes(
                atoms,
                freq_dict,
                which=modes_which,
                mode_indices=mode_indices,
                amplitude=mode_amplitude,
                nframes=mode_frames,
                filename_prefix=prefix,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        prepared_jobs.append((atoms, prepared))
    return prepared_jobs


def _handle_frequency_results(
    results: dict[str, Any],
    output_path: str,
    target: str,
    calculate_frequencies: bool,
    *,
    mode_jobs: list[tuple[Atoms, PreparedVibrationalModes]] | None = None,
) -> None:
    if not calculate_frequencies:
        return

    freq_analysis = results.get("frequency_analysis")
    if freq_analysis is None:
        click.echo(_MISSING_FREQ_WARNING, err=True)
        return

    from famex.cli.cli_helpers import (
        iter_frequency_entries,
        print_frequency_summary,
        save_results_json,
    )

    valid, entries = iter_frequency_entries(freq_analysis)
    if not valid:
        click.echo(
            f"Warning: Frequency analysis result has unexpected type {type(freq_analysis)}. "
            "Expected a dictionary or list of dictionaries.",
            err=True,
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

    save_results_json(results, output_path, validate_frequency=False)
    if mode_jobs:
        from famex.io.modes import modes_output_dir, write_vibrational_modes

        output_dir = modes_output_dir(output_path)
        for atoms, prepared in mode_jobs:
            try:
                written = write_vibrational_modes(atoms, None, output_dir, prepared=prepared)
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc
            for written_path in written:
                click.echo(f"Saved vibrational mode: {written_path}")


def _validate_reactive_pairs_option(
    _ctx: Any, _param: Any, value: tuple[str, ...]
) -> tuple[str, ...]:
    for spec in value:
        parts = [p.strip() for p in spec.split(",")]
        if (
            len(parts) != 2
            or not all(p.isascii() and p.isdigit() for p in parts)
            or int(parts[0]) == int(parts[1])
        ):
            raise click.BadParameter(
                f"Invalid --reactive-pair {spec!r}: expected two distinct 0-based integers 'i,j'"
            )
    return value


def _check_strategy_requirements(
    *,
    strategy: str,
    target: str,
    structures_count: int = 1,
    has_product: bool = False,
) -> None:
    """Validate strategy input requirements, raising ``BadParameter`` or echoing warnings."""
    spec = _STRATEGY_SPECS.get((target, strategy))
    min_required = spec.min_structures if spec is not None else 1
    if structures_count < min_required:
        raise click.BadParameter(
            f"{strategy} strategy requires at least {min_required} "
            f"structure{'s' if min_required > 1 else ''}, got {structures_count}"
        )
    if spec is not None and spec.requires_product and not has_product:
        raise click.BadParameter(f"--product is required for {strategy} strategy")
    if target == "path" and strategy == "irc" and structures_count > 1:
        click.echo(
            f"Warning: IRC strategy uses only the first structure, "
            f"ignoring {structures_count - 1} additional structure(s)",
            err=True,
        )


def _parse_embed_config(opts: Mapping[str, Any]) -> Any:
    raw_embed_kw = opts.get("embed_kw") or ()
    if not raw_embed_kw:
        return None
    from famex.cli.cli_helpers import parse_kv_pairs
    from famex.embed.mlip_embed import MLIPEmbedConfig

    try:
        return MLIPEmbedConfig(**cast(dict[str, Any], parse_kv_pairs(raw_embed_kw)))
    except (TypeError, ValueError) as exc:
        raise click.BadParameter(f"Invalid --embed-kw: {exc}") from exc


def _cli_load_kwargs(opts: Mapping[str, Any]) -> dict[str, Any]:
    charge_explicit = _cli_param_was_explicit("default_charge")
    spin_explicit = _cli_param_was_explicit("default_spin")
    embedder = str(opts["embedder"])
    embed_kwargs: dict[str, Any] = {}
    if opts.get("seed") is not None:
        embed_kwargs["seed"] = int(opts["seed"])
    if embedder.strip().lower() == "mlip":
        from famex.embed.api import extract_mlip_embed_kwargs

        embed_kwargs.update(
            extract_mlip_embed_kwargs(
                opts,
                embedder=embedder,
                dry_run=bool(opts.get("dry_run", False)),
                embed_config=_parse_embed_config(opts),
            )
        )
    return {
        "embedder": opts["embedder"],
        "charge": opts["default_charge"] if charge_explicit else None,
        "spin": opts["default_spin"] if spin_explicit else None,
        "overwrite_charge": charge_explicit,
        "overwrite_spin": spin_explicit,
        "remap": opts["remap_atoms"],
        "embed_kwargs": embed_kwargs or None,
    }


def _parse_reaction_inputs(
    inputs: tuple[str, ...], product_opts: Sequence[str]
) -> tuple[tuple[str, ...] | None, tuple[str, str] | None]:
    """Parse ``--product`` entries and optional single-arg reaction SMILES."""
    from famex.io.reaction import forbid_multi_arg_reaction_smiles, split_reaction_smiles

    product_paths = tuple(p for p in product_opts if p) or None
    try:
        forbid_multi_arg_reaction_smiles(inputs)
        reaction = split_reaction_smiles(inputs[0]) if len(inputs) == 1 else None
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    return product_paths, reaction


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
    from famex.cli.cli_helpers import translate_load_errors
    from famex.io.reaction import load_reaction_endpoints

    product_paths, reaction = _parse_reaction_inputs(inputs, opts["product"])
    _check_strategy_requirements(
        strategy=strategy,
        target=target,
        has_product=bool(product_paths) or reaction is not None,
    )

    ignore_product = strategy in {"local", "global"}
    reactant_inputs = (
        _strip_ignored_product(inputs, reaction, product_paths, strategy)
        if ignore_product
        else inputs
    )
    with translate_load_errors():
        return load_reaction_endpoints(
            reactant_inputs,
            product_paths if not ignore_product else None,
            **_cli_load_kwargs(opts),
        )


def _validate_preflight(exp: Explorer, *, dry_run: bool) -> dict[str, Any]:
    """Validate strategy/optimizer/constraints/electronic-state before running or dry-run."""
    from famex.core.exceptions import StrategyNotFoundError

    prefix = "Dry-run failed: " if dry_run else ""
    try:
        explanation = exp.explain_run()
    except StrategyNotFoundError as exc:
        raise click.ClickException(f"{prefix}{exc}") from exc
    if not explanation.get("valid", True):
        notes = str(explanation.get("notes") or "invalid run configuration")
        notes = notes.replace("Invalid constraints:", "Invalid --constraints:")
        raise click.ClickException(f"{prefix}{notes}")

    if dry_run:
        for atoms in exp.atoms_list:
            try:
                exp.calculator_manager.validate_electronic_state(atoms)
            except ValueError as exc:
                raise click.ClickException(f"{prefix}{exc}") from exc
    return explanation


_STRATEGY_PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "interp": ("method",),
    "distance_threshold": ("distance_threshold", "dist_tol"),
    "step_size": ("step_size", "large_step"),
    "dhs_small_step": ("small_step",),
    "dhs_switch_thresh": ("switch_thresh",),
}
_STRATEGY_FLAG_OVERRIDES: dict[str, str] = {
    "reactive_pairs": "--reactive-pair",
    "polish_unbiased": "--polish/--no-polish",
}
_LOCAL_OPT_FLAGS: tuple[tuple[str, str], ...] = (
    ("local_optimizer", "--local-optimizer"),
    ("optimizer_kw", "--optimizer-kw"),
)
_UMA_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("task_name", "--task-name"),
    ("dftd3_functional", "--dftd3-functional"),
)
_MODE_OPTION_FLAGS: tuple[tuple[str, str], ...] = (
    ("modes_which", "--modes"),
    ("mode_indices", "--mode-index"),
    ("mode_frames", "--mode-frames"),
    ("mode_amplitude", "--mode-amplitude"),
)
_ALIASED_STRATEGY_KEYS: frozenset[str] = frozenset(
    k for keys in _STRATEGY_PARAM_ALIASES.values() for k in keys
)
_STRATEGY_CHECK_PARAMS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *_STRATEGY_PARAM_ALIASES,
            "history",
            *(
                k
                for spec in _STRATEGY_SPECS.values()
                for k in spec.run_keys
                if k not in {"temperature", "seed", "embed_config"}
                and k not in _ALIASED_STRATEGY_KEYS
            ),
        )
    )
)


def _allowed_cli_run_keys(target: str, strategy: str) -> set[str]:
    """Return allowed run-level keys for ``(target, strategy)`` synced with ``kwargs_policy``."""
    from famex.strategies.kwargs_policy import (
        FREQUENCY_UNSUPPORTED_STRATEGIES,
        RECORD_HISTORY_UNSUPPORTED_STRATEGIES,
    )

    canonical = f"{target}:{strategy}"
    spec = _STRATEGY_SPECS.get((target, strategy))
    allowed = set(_STRATEGY_BASE_RUN_KEYS) | set(spec.run_keys if spec is not None else ())
    if canonical in FREQUENCY_UNSUPPORTED_STRATEGIES:
        allowed.discard("calculate_frequencies")
        allowed.discard("cleanup_frequencies")
    if canonical in RECORD_HISTORY_UNSUPPORTED_STRATEGIES:
        allowed.discard("record_history")
    return allowed


def _warn_ignored_cli_options(
    target: str,
    strategy: str,
    *,
    opts: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    write_modes: bool = False,
    calculate_frequencies: bool = False,
    cleanup_frequencies: bool = False,
    temperature_used: bool = False,
) -> None:
    """Warn on stderr when explicitly supplied CLI flags are unused by the active command."""
    from famex.io.run_output import expected_history_tags

    def _warn_explicit(pairs: Sequence[tuple[str, str]], reason: str) -> None:
        flags = [flag for param, flag in pairs if _cli_param_was_explicit(param)]
        if flags:
            click.echo(f"Warning: {', '.join(flags)} ignored {reason}.", err=True)

    spec = _STRATEGY_SPECS.get((target, strategy))
    allowed = _allowed_cli_run_keys(target, strategy)
    history_supported = "record_history" in allowed or bool(expected_history_tags(target, strategy))
    strategy_ignored: list[tuple[str, str]] = [
        (p, _STRATEGY_FLAG_OVERRIDES.get(p, f"--{p.replace('_', '-')}"))
        for p in _STRATEGY_CHECK_PARAMS
        if not (
            history_supported
            if p == "history"
            else any(k in allowed for k in _STRATEGY_PARAM_ALIASES.get(p, (p,)))
        )
    ]
    if spec is not None:
        if not spec.supports_local_opt:
            strategy_ignored.extend(_LOCAL_OPT_FLAGS)
        if not spec.supports_dock_mode:
            strategy_ignored.append(("dock_mode", "--dock-mode"))
        if not spec.supports_force_fd:
            strategy_ignored.append(("force_finite_diff_hessian", "--force-finite-diff-hessian"))
        if not spec.supports_cleanup_freq and (target, strategy) != ("minima", "dock"):
            strategy_ignored.append(("cleanup_frequencies", "--cleanup-frequencies"))
    _warn_explicit(strategy_ignored, f"by {target} '{strategy}' strategy")

    if (target, strategy) == ("minima", "dock") and not (opts or {}).get("relax_docked"):
        _warn_explicit(
            (*_LOCAL_OPT_FLAGS, ("cleanup_frequencies", "--cleanup-frequencies")),
            "by minima 'dock' strategy without --relax-docked",
        )

    embedder = str((opts or {}).get("embedder", DEFAULT_EMBEDDER)).strip().lower()
    if embedder != "mlip" and (target, strategy) != ("minima", "global"):
        _warn_explicit(
            (("embed_kw", "--embed-kw"),),
            "without --embedder mlip or minima 'global' strategy",
        )

    if dry_run and opts is not None:
        backend = str(opts.get("backend", "")).strip().lower()
        if backend != BACKEND_UMA:
            _warn_explicit(_UMA_ONLY_FLAGS, f"for non-UMA backend '{backend}'")

    if not write_modes:
        _warn_explicit(_MODE_OPTION_FLAGS, "without --write-modes")

    if not (calculate_frequencies or cleanup_frequencies or temperature_used):
        enablers = (
            "--freq, --cleanup-frequencies, --write-modes, or --require-ts"
            if target == "ts"
            else "--freq, --cleanup-frequencies, or --write-modes"
        )
        _warn_explicit((("temperature", "--temperature"),), f"without {enablers}")


def _filter_strategy_run_kwargs(
    target: str,
    strategy: str,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize and filter CLI run kwargs for ``(target, strategy)``, omitting ``None``."""
    default_interp = DEFAULT_TS_INTERPOLATION if target == "ts" else DEFAULT_PATH_INTERPOLATION
    candidates: dict[str, Any] = dict(kwargs)
    if "method" not in candidates:
        interp = kwargs.get("interp")
        candidates["method"] = (
            interp.lower() if isinstance(interp, str) and interp else default_interp
        )
    direction = kwargs.get("direction")
    candidates["direction"] = (
        direction.lower() if isinstance(direction, str) and direction else "both"
    )
    for src_key, dst_keys in _STRATEGY_PARAM_ALIASES.items():
        if src_key != "interp":
            src_val = kwargs.get(src_key)
            candidates[dst_keys[-1]] = src_val if src_val is not None else kwargs.get(dst_keys[-1])
    allowed = _allowed_cli_run_keys(target, strategy)
    return {k: candidates[k] for k in allowed if k in candidates and candidates[k] is not None}


def _configure_cli_logging(opts: Mapping[str, Any]) -> int:
    """Configure FAMEX logging and ML noise filters early (before structure loading)."""
    from famex.utils.logging import setup_famex_logging
    from famex.utils.ml_warnings import install_runtime_ml_filters

    verbose = int(opts.get("verbose", 0))
    setup_famex_logging(verbosity=verbose)
    install_runtime_ml_filters(verbosity=verbose)
    return verbose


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
    logging_configured: bool = False,
) -> None:
    """Build Explorer, run preflight/dry-run or optimization, and save outputs."""
    from famex.cli.cli_helpers import input_stem, parse_kv_pairs
    from famex.core.exceptions import FAMEXError
    from famex.io.run_output import validate_run_output_paths, write_run_outputs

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

    verbose = int(opts.get("verbose", 0)) if logging_configured else _configure_cli_logging(opts)
    _warn_ignored_cli_options(
        target,
        strategy,
        opts=opts,
        dry_run=dry_run,
        write_modes=write_modes,
        calculate_frequencies=calculate_frequencies,
        cleanup_frequencies=cleanup_frequencies,
        temperature_used=require_ts or (target == "minima" and strategy == "global"),
    )

    stem = input_stem(input_path)
    try:
        validate_run_output_paths(
            stem,
            target=target,
            strategy=strategy,
            output=output,
            history=history,
            write_modes=write_modes,
            write_json=bool(
                calculate_frequencies
                or cleanup_frequencies
                or require_ts
                or ts_kwargs.get("validate_ts")
                or ts_kwargs.get("require_ts")
            ),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    full_run_kwargs = {
        **opts,
        "embed_config": _parse_embed_config(opts),
        "calculate_frequencies": calculate_frequencies,
        "cleanup_frequencies": cleanup_frequencies,
        "record_history": history,
    }

    if verbose < 2:
        from famex.utils.ml_warnings import quiet_backend_loading

        loading_ctx: AbstractContextManager[None] = quiet_backend_loading(
            opts["backend"], verbose=verbose
        )
    else:
        loading_ctx = nullcontext()

    try:
        with loading_ctx:
            from famex.core.explorer import Explorer

            explorer = Explorer(
                atoms=atoms_list[0] if len(atoms_list) == 1 else atoms_list,
                target=target,
                strategy=strategy,
                optimizer_kwargs=optimizer_kwargs,
                ts_kwargs=ts_kwargs,
                cleanup_frequencies=cleanup_frequencies,
                **{k: opts[k] for k in _EXPLORER_OPT_KEYS if k in opts},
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

            results = explorer.run(**_filter_strategy_run_kwargs(target, strategy, full_run_kwargs))

        converged = results.get("converged")
        did_not_converge = (
            not all(converged)
            if isinstance(converged, (list, tuple))
            else (converged is not None and not bool(converged))
        )
        if did_not_converge:
            click.echo(
                "Warning: Optimization did not reach force convergence within the step limit.",
                err=True,
            )

        mode_jobs = (
            _prepare_mode_jobs(
                results,
                modes_which=str(opts.get("modes_which", "all")),
                mode_indices=selected_modes,
                mode_amplitude=float(opts.get("mode_amplitude", DEFAULT_MODE_AMPLITUDE)),
                mode_frames=int(opts.get("mode_frames", DEFAULT_MODE_FRAMES)),
            )
            if write_modes
            else None
        )

        output_result = write_run_outputs(
            results,
            stem,
            target=target,
            strategy=strategy,
            output=output,
            history=history,
        )
        out = output_result.written_paths[0]
        if output_result.frame_count > 1:
            click.echo(f"{completed_message} Saved {output_result.frame_count} images to: {out}")
        else:
            click.echo(f"{completed_message} Saved: {out}")
        for extra in output_result.written_paths[1:]:
            click.echo(f"Saved history: {extra}")

        _handle_frequency_results(
            results,
            out,
            target=target,
            calculate_frequencies=calculate_frequencies
            or (results.get("frequency_analysis") is not None),
            mode_jobs=mode_jobs,
        )

        if did_not_converge and not allow_unconverged:
            raise click.exceptions.Exit(1)
    except (click.ClickException, click.exceptions.Exit, click.Abort):
        raise
    except (FAMEXError, OSError, ValueError, RuntimeError, TypeError) as exc:
        if verbose >= 2:
            raise
        raise click.ClickException(str(exc)) from exc


def _run_two_ended_target(
    *,
    target: str,
    strategy: str,
    inputs: tuple[str, ...],
    completed_message: str,
    opts: Mapping[str, Any],
    require_ts: bool = False,
    ts_kw: tuple[str, ...] = (),
) -> None:
    _configure_cli_logging(opts)
    atoms_list = _load_two_ended_inputs(inputs, opts, strategy=strategy, target=target)
    _execute_target(
        target=target,
        strategy=strategy,
        atoms_list=atoms_list,
        input_path=inputs[0],
        completed_message=completed_message,
        opts=opts,
        require_ts=require_ts,
        ts_kw=ts_kw,
        logging_configured=True,
    )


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
    case_sensitive: bool = True,
    show_default: bool | str = True,
    metavar: str | None = None,
) -> Callable[[Any], Any]:
    kwargs: dict[str, Any] = {}
    if metavar is not None:
        kwargs["metavar"] = metavar
    return click.option(
        *decls,
        type=click.Choice(choices, case_sensitive=case_sensitive),
        default=default,
        show_default=show_default,
        help=help,
        **kwargs,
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
        choices=EMBEDDERS,
        default=DEFAULT_EMBEDDER,
        help="SMILES 3D method: pysmiles (UFF distance geometry), rdkit (ETKDGv3), or mlip (DG-free MLIP homotopy)",
    ),
    _int_opt(
        "--seed",
        min_val=0,
        default=None,
        show_default=False,
        help="Random seed for SMILES embedding, global conformer search, and rigid docking",
    ),
    click.option(
        "--embed-kw",
        multiple=True,
        help="MLIPEmbedConfig kwargs as key=value, repeatable (used by --embedder mlip and minima:global)",
    ),
    _choice_opt(
        "--dock-mode",
        "dock_mode",
        choices=DOCK_MODES,
        default="geometric",
        help="Multi-fragment reaction endpoint docking mode: geometric (fast Kabsch/hard-sphere) or mlip (differentiable SE(3) MLIP rigid docking)",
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
        callback=_optional_validator(lambda v: validate_optional_model_path(v, must_exist=False)),
        help="Path to model file (if applicable)",
    ),
    click.option(
        "--device",
        default=None,
        callback=_optional_validator(_normalize_device_lazy),
        help="Device: cpu|cuda|cuda:<index>",
    ),
    _choice_opt(
        "--task-name",
        choices=UMA_TASKS,
        default=None,
        case_sensitive=False,
        show_default=False,
        help=f"UMA task head: {'|'.join(UMA_TASKS)} (default: omol; ignored for non-UMA backends)",
    ),
    _choice_opt(
        "--dftd3-functional",
        choices=sorted(UMA_DFTD3_FUNCTIONALS),
        default=None,
        case_sensitive=False,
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
        choices=CANONICAL_LOCAL_OPTIMIZERS,
        default="default",
        case_sensitive=False,
        metavar=f"[{'|'.join(CANONICAL_LOCAL_OPTIMIZERS)}]",
        help="Local optimizer: default|lbfgs|bfgs|fire|sella|sella-analytical|trust-krylov|trust-ncg|trust-exact|rfo|newton-cg (lbfgs|bfgs|fire|newton-cg are minima/IRC-only; rfo is TS-only; default=auto-select based on target)",
    ),
    click.option("--optimizer-kw", multiple=True, help="Optimizer kwargs as key=value, repeatable"),
    click.option(
        "--constraints",
        default=None,
        help=(
            "Constraints spec string; e.g., 'fix 0,1; harmonic_bond 2,3 k=5.0; "
            "fixinternals_bond 4,5 value=1.25' (fixinternals value= units: Å for bonds, "
            "degrees for angles/dihedrals; fixinternals_* requires lbfgs|bfgs|fire|sella|sella-analytical — "
            "for TS, pass --local-optimizer sella or sella-analytical, or use harmonic_* restraints)"
        ),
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
        default=None,
        help="libmolsymm geometry tolerance in Å (default: 1e-3 for PES symmetrization, 0.05 for thermochemistry)",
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
        choices=("all", "imaginary"),
        default="all",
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
        min_val=MIN_MODE_FRAMES,
        default=DEFAULT_MODE_FRAMES,
        help=f"Frames per vibrational-mode animation (minimum {MIN_MODE_FRAMES}).",
    ),
    _float_opt(
        "--mode-amplitude",
        default=DEFAULT_MODE_AMPLITUDE,
        help="Largest atomic displacement in each mode animation, in angstroms.",
    ),
)


def _common_cli_options(
    *,
    target: str,
    strategy_default: str,
    strategy_help: str,
    product_help: str,
    output_help: str,
    history_help: str,
    steps_show_default: bool | str,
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
            _choice_opt(
                "--strategy",
                choices=CLI_TARGET_STRATEGIES[target],
                default=strategy_default,
                help=strategy_help,
            ),
            click.argument("inputs", nargs=-1, required=True, metavar="INPUT"),
            click.option("--product", multiple=True, help=product_help),
            click.option(
                "--output",
                type=click.Path(dir_okay=False),
                default=None,
                callback=_optional_validator(validate_output_path),
                help=output_help,
            ),
            _flag("--history", help=history_help),
            _float_opt("--fmax", default=DEFAULT_FMAX, help="Convergence threshold"),
            _int_opt(
                "--steps",
                min_val=1,
                default=None,
                show_default=steps_show_default,
                help="Max optimization steps. Omit to use the strategy default.",
            ),
            _int_opt(
                "--npoints",
                min_val=npoints_min,
                default=npoints_default,
                show_default=npoints_show_default,
                help=npoints_help,
            ),
            _choice_opt(
                "--interp",
                choices=CLI_INTERP_METHODS,
                default=interp_default,
                case_sensitive=False,
                help=interp_help,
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
@_int_opt(
    "--n-conf",
    min_val=1,
    default=None,
    show_default="10",
    help="Max conformers to return (global strategy only)",
)
@_float_opt(
    "--energy-window",
    default=None,
    non_negative=True,
    show_default="0.25",
    help="Conformer energy window above global minimum in eV (global strategy only)",
)
@_float_opt(
    "--rmsd-tol",
    default=None,
    non_negative=True,
    show_default="0.25 (global); 0.35 (dock)",
    help="Heavy-atom RMSD deduplication threshold in Å (global/dock strategies)",
)
@_choice_opt(
    "--search-mode",
    choices=("funnel", "basin_hopping"),
    default=None,
    show_default="funnel",
    help="Global conformer search mode (global strategy only)",
)
@_choice_opt(
    "--seed-method",
    choices=EMBEDDERS,
    default=None,
    show_default="mlip",
    help="Initial SMILES seeding method for global conformer search (global strategy only)",
)
@_int_opt(
    "--n-poses",
    min_val=1,
    default=None,
    show_default=False,
    help="Initial rigid poses to screen (dock strategy only)",
)
@_int_opt(
    "--n-refine",
    min_val=1,
    default=None,
    show_default="8",
    help="Top poses to optimize in SE(3) (dock strategy only)",
)
@click.option(
    "--reactive-pair",
    "reactive_pairs",
    multiple=True,
    callback=_validate_reactive_pairs_option,
    help="Optional cross-fragment reactive atom pair 'i,j' (0-based, repeatable; dock strategy only)",
)
@click.option(
    "--polish/--no-polish",
    "polish_unbiased",
    default=None,
    show_default="True",
    help="Run short unbiased rigid polish after biased SE(3) docking (dock strategy only)",
)
@_flag(
    "--relax-docked",
    "relax_docked",
    help="Follow rigid docking with unconstrained local minima relaxation (dock strategy only)",
)
@_common_cli_options(
    target="minima",
    strategy_default="local",
    strategy_help="Optimization strategy: local, interpolate, global (conformer search), or dock (rigid fragment docking)",
    product_help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "Required for interpolate; optional for dock. A reaction SMILES with >> also supplies the product."
    ),
    output_help="Output optimized XYZ path",
    history_help="Also write the optimizer step history",
    steps_show_default=f"{DEFAULT_OPT_STEPS} (local, interpolate); 150 (global); 80 (dock)",
    npoints_min=2,
    npoints_default=DEFAULT_PATH_NPOINTS,
    npoints_show_default=True,
    npoints_help="Number of interpolation points (interpolate strategy only)",
    interp_default=DEFAULT_PATH_INTERPOLATION,
    interp_help="Interpolation method (interpolate strategy only)",
)
def minima(strategy: str, inputs: tuple[str, ...], **opts: Any) -> None:
    """Minima optimization using various strategies."""
    if not opts.get("reactive_pairs"):
        opts["reactive_pairs"] = None
    _run_two_ended_target(
        target="minima",
        strategy=strategy,
        inputs=inputs,
        completed_message="Minima optimization completed.",
        opts=opts,
    )


@main.command()
@_float_opt(
    "--distance-threshold",
    default=None,
    non_negative=True,
    show_default=False,
    help=(
        f"Distance threshold (Å): growing_string max per-atom frontier displacement "
        f"(default {DEFAULT_GSM_DISTANCE_THRESHOLD}); "
        f"DHS dist_tol (default {DEFAULT_DHS_DIST_TOL})"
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
@_float_opt(
    "--path-fmax",
    default=None,
    show_default=False,
    help="CI-NEB band force threshold in eV/Å before local TS refinement (cineb strategy only)",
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
    target="ts",
    strategy_default="local",
    strategy_help="Optimization strategy",
    product_help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "Required for interpolate/cineb/growing_string/dhs. "
        "A reaction SMILES with >> also supplies the product."
    ),
    output_help="Output TS XYZ path",
    history_help="Also write the search path and the TS optimizer history",
    steps_show_default=(
        f"{DEFAULT_OPT_STEPS} (local, interpolate, cineb); "
        f"{DEFAULT_STRATEGY_STEPS} (growing_string, dhs)"
    ),
    npoints_min=3,
    npoints_default=None,
    npoints_show_default=(
        f"{DEFAULT_PATH_NPOINTS} (interpolate, cineb); {DEFAULT_GSM_MAX_NODES} (growing_string)"
    ),
    npoints_help="Interpolation images (>= 3), or growing-string image count.",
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
    _run_two_ended_target(
        target="ts",
        strategy=strategy,
        inputs=inputs,
        completed_message="Transition state optimization completed.",
        opts=opts,
        require_ts=require_ts,
        ts_kw=ts_kw,
    )


@main.command()
@_float_opt(
    "--step-size",
    default=DEFAULT_IRC_STEP_SIZE,
    help="IRC step size (amu^1/2 * Angstrom) (IRC strategy only)",
)
@_choice_opt(
    "--direction",
    choices=("forward", "backward", "both"),
    default="both",
    case_sensitive=False,
    help="Direction to follow from TS (IRC strategy only)",
)
@_common_cli_options(
    target="path",
    strategy_default="neb",
    strategy_help="Path optimization strategy",
    product_help=(
        "Product structure, SMILES, or fragment (repeatable). "
        "When set, positional arguments are reactant fragments and exactly two "
        "endpoints are built. Without --product, each positional argument is one "
        "endpoint (or a multi-frame XYZ). Join fragments in one token with ::."
    ),
    output_help="Output trajectory XYZ path",
    history_help="Also write the NEB iteration history or IRC forward and reverse branches",
    steps_show_default=f"{DEFAULT_OPT_STEPS} (neb, cineb); {DEFAULT_IRC_STEPS} (irc)",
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
    inputs: tuple[str, ...],
    **opts: Any,
) -> None:
    """Reaction path optimization using various strategies."""
    from famex.cli.cli_helpers import load_path_structures, translate_load_errors

    _configure_cli_logging(opts)

    if strategy in {"neb", "cineb"} and opts["npoints"] < 3:
        raise click.BadParameter(
            f"--npoints must be at least 3 for {strategy} strategy",
            param_hint="--npoints",
        )

    product_paths, reaction = _parse_reaction_inputs(inputs, opts["product"])
    load_kwargs = _cli_load_kwargs(opts)

    if strategy == "irc":
        irc_structures = _strip_ignored_product(inputs, reaction, product_paths, "IRC")
        if len(irc_structures) > 1:
            _check_strategy_requirements(
                strategy=strategy, target="path", structures_count=len(irc_structures)
            )
            irc_structures = (irc_structures[0],)
        atoms_list = load_path_structures(irc_structures, last_only=True, **load_kwargs)
    elif product_paths or reaction is not None:
        from famex.io.reaction import load_reaction_endpoints

        with translate_load_errors():
            atoms_list = load_reaction_endpoints(inputs, product_paths, **load_kwargs)
    else:
        atoms_list = load_path_structures(inputs, **load_kwargs)

    _check_strategy_requirements(strategy=strategy, target="path", structures_count=len(atoms_list))
    _execute_target(
        target="path",
        strategy=strategy,
        atoms_list=atoms_list,
        input_path=inputs[0],
        completed_message="Path optimization completed.",
        opts=opts,
        logging_configured=True,
    )


__all__ = ["main", "minima", "path", "ts"]

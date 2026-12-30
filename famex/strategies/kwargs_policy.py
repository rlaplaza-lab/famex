"""Whitelist pass-through keyword arguments for strategy runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from famex.optimizers.constants import FIRE_DEFAULTS
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

# Injected by Explorer.run for every strategy; ignored when unused.
EXPLORER_INJECTED_KEYS: frozenset[str] = frozenset(
    {
        "local_optimizer_name",
        "verbose",
        "calculate_frequencies",
        "cleanup_frequencies",
        "record_history",
    }
)

# Default values for behavioral feature flags injected by Explorer.run;
# non-default values dropped by a strategy emit a warning.
EXPLORER_INJECTED_DEFAULTS: dict[str, Any] = {
    "calculate_frequencies": False,
    "cleanup_frequencies": False,
    "record_history": False,
}

# Single source of truth for strategies that do not consume frequency or history flags.
FREQUENCY_UNSUPPORTED_STRATEGIES: frozenset[str] = frozenset(
    {
        "path:interpolate",
        "path:neb",
        "path:cineb",
        "path:irc",
    }
)
RECORD_HISTORY_UNSUPPORTED_STRATEGIES: frozenset[str] = frozenset(
    {
        "path:interpolate",
        "path:irc",
    }
)

LOCAL_OPTIMIZATION_RUN_KEYS: frozenset[str] = frozenset(
    {
        "local_optimizer_name",
        "verbose",
        "temperature",
        "record_history",
        "initial_hessian",
    }
)

NEB_OPTIMIZER_KEYS: frozenset[str] = frozenset(FIRE_DEFAULTS) | {
    "Nmin",
    "record_history",
    "spring_constant_lower",
}

NEB_FILTER_KEYS: frozenset[str] = frozenset(
    {
        "filter_redundant",
        "rmsd_threshold",
        "energy_threshold",
    }
)

LOCAL_TS_FORWARD_KEYS: frozenset[str] = LOCAL_OPTIMIZATION_RUN_KEYS - {
    "local_optimizer_name",
    "record_history",
}

IRC_RUN_KEYS: frozenset[str] = frozenset(
    {
        "local_optimizer_name",
        "verbose",
        "imag_threshold",
    }
)

DHS_RUN_KEYS: frozenset[str] = LOCAL_OPTIMIZATION_RUN_KEYS | {
    "max_macro_steps",
    "ts_refinement_steps",
    "ts_refinement_fmax",
}

TS_INTERPOLATE_RUN_KEYS: frozenset[str] = LOCAL_OPTIMIZATION_RUN_KEYS | frozenset(
    {
        "ts_refinement_steps",
        "ts_refinement_fmax",
    }
)

CONFORMER_CONFIG_FIELDS: tuple[str, ...] = (
    "n_conf",
    "n_init",
    "seed_method",
    "search_mode",
    "energy_window",
    "rmsd_tol",
    "energy_tol",
    "coarse_fmax",
    "coarse_steps",
    "guard_steps",
    "tight_fmax",
    "tight_steps",
    "max_tight",
    "max_step",
    "preserve_topology",
    "preserve_stereo",
    "include_polar_h",
    "max_basin_rounds",
    "stall_rounds",
    "basin_batch_size",
    "spin",
    "seed",
)

GLOBAL_MINIMA_RUN_KEYS: frozenset[str] = frozenset(
    {
        *CONFORMER_CONFIG_FIELDS,
        "embed_config",
        "record_history",
        "temperature",
        "verbose",
    }
)

DOCK_CONFIG_FIELDS: tuple[str, ...] = (
    "n_poses",
    "n_refine",
    "max_step",
    "reactive_window_scale",
    "k_reactive",
    "clash_scale",
    "k_clash",
    "k_confine",
    "confinement_padding",
    "k_ref_tether",
    "polish_unbiased",
    "polish_steps",
    "rmsd_tol",
    "compute_interaction_energy",
    "seed",
)

DOCK_MINIMA_RUN_KEYS: frozenset[str] = frozenset(
    {
        *DOCK_CONFIG_FIELDS,
        "reactive_pairs",
        "relax_docked",
        "record_history",
        "temperature",
        "verbose",
        "local_optimizer_name",
    }
)


def pick_pass_through_kwargs(kwargs: Mapping[str, Any], allowed: frozenset[str]) -> dict[str, Any]:
    """Return only keyword arguments that are allowed for downstream pass-through."""
    return {key: value for key, value in kwargs.items() if key in allowed}


def reject_unknown_kwargs(
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    context: str = "run",
    ignore: frozenset[str] = EXPLORER_INJECTED_KEYS,
) -> None:
    """Raise ``TypeError`` when ``kwargs`` contains keys outside ``allowed``.

    Logs a warning for each ignored Explorer-injected key whose value differs
    from the Explorer default so unsupported options are not silently swallowed.
    """
    unknown = sorted(set(kwargs) - allowed - ignore)
    if unknown:
        raise TypeError(f"Unknown keyword arguments for {context}: {unknown}")
    dropped_injected = sorted((set(kwargs) & ignore) - allowed)
    for key in dropped_injected:
        value = kwargs[key]
        if key in EXPLORER_INJECTED_DEFAULTS and value != EXPLORER_INJECTED_DEFAULTS[key]:
            logger.warning("Ignoring unsupported option %s=%r for %s", key, value, context)


def take_allowed_kwargs(
    kwargs: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    context: str = "run",
) -> dict[str, Any]:
    """Reject unknown keys, then return the allowed subset."""
    reject_unknown_kwargs(kwargs, allowed, context=context)
    return pick_pass_through_kwargs(kwargs, allowed)


__all__ = [
    "CONFORMER_CONFIG_FIELDS",
    "DHS_RUN_KEYS",
    "DOCK_CONFIG_FIELDS",
    "DOCK_MINIMA_RUN_KEYS",
    "EXPLORER_INJECTED_DEFAULTS",
    "EXPLORER_INJECTED_KEYS",
    "FREQUENCY_UNSUPPORTED_STRATEGIES",
    "GLOBAL_MINIMA_RUN_KEYS",
    "IRC_RUN_KEYS",
    "LOCAL_OPTIMIZATION_RUN_KEYS",
    "LOCAL_TS_FORWARD_KEYS",
    "NEB_FILTER_KEYS",
    "NEB_OPTIMIZER_KEYS",
    "RECORD_HISTORY_UNSUPPORTED_STRATEGIES",
    "TS_INTERPOLATE_RUN_KEYS",
    "pick_pass_through_kwargs",
    "reject_unknown_kwargs",
    "take_allowed_kwargs",
]

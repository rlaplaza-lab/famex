"""Whitelist pass-through keyword arguments for strategy runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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

LOCAL_OPTIMIZATION_RUN_KEYS: frozenset[str] = frozenset(
    {
        "local_optimizer_name",
        "verbose",
        "temperature",
        "record_history",
        "initial_hessian",
    }
)

NEB_OPTIMIZER_KEYS: frozenset[str] = frozenset(
    {
        "dt",
        "maxstep",
        "dtmax",
        "dtmin",
        "Nmin",
        "nmin",
        "finc",
        "fdec",
        "astart",
        "fa",
        "record_history",
        "spring_constant_lower",
    }
)

NEB_FILTER_KEYS: frozenset[str] = frozenset(
    {
        "filter_redundant",
        "rmsd_threshold",
        "energy_threshold",
    }
)

LOCAL_TS_FORWARD_KEYS: frozenset[str] = (
    LOCAL_OPTIMIZATION_RUN_KEYS - {"local_optimizer_name", "record_history"}
) | {"cleanup_frequencies", "require_ts"}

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
}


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
    """Raise ``TypeError`` when ``kwargs`` contains keys outside ``allowed``."""
    unknown = sorted(set(kwargs) - allowed - ignore)
    if unknown:
        raise TypeError(f"Unknown keyword arguments for {context}: {unknown}")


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
    "DHS_RUN_KEYS",
    "EXPLORER_INJECTED_KEYS",
    "IRC_RUN_KEYS",
    "LOCAL_OPTIMIZATION_RUN_KEYS",
    "LOCAL_TS_FORWARD_KEYS",
    "NEB_FILTER_KEYS",
    "NEB_OPTIMIZER_KEYS",
    "pick_pass_through_kwargs",
    "reject_unknown_kwargs",
    "take_allowed_kwargs",
]

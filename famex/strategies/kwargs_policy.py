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
        "temperature",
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
        "Nmin",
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
        "rmsd_threshold",
        "energy_threshold",
    }
)

GSM_RUN_KEYS: frozenset[str] = frozenset(
    {
        "npoints",
        "max_images",
        "fmax",
        "steps",
        "perp_thresh",
        "perp_thresh_relaxed",
        "reparam_every",
        "reparam_every_full",
        "optimize_endpoints",
        "refine_ts",
        "local_optimizer_name",
        "reparam_check",
        "distance_threshold",
        "step_size",
        "temperature",
        "record_history",
        "cleanup_frequencies",
        "require_ts",
        "ts_refinement_fmax",
        "ts_refinement_steps",
        "ts_refinement_candidates",
    }
)

PATH_INTERPOLATE_RUN_KEYS: frozenset[str] = frozenset({"record_history", "verbose"})

TS_GUESS_RUN_KEYS: frozenset[str] = frozenset(
    {
        "local_optimizer_name",
        "record_history",
        "verbose",
        "temperature",
        "cleanup_frequencies",
        "require_ts",
        "initial_hessian",
    }
)

IRC_RUN_KEYS: frozenset[str] = frozenset(
    {
        "local_optimizer_name",
        "verbose",
        "imag_threshold",
    }
)

DHS_RUN_KEYS: frozenset[str] = frozenset(
    {
        "record_history",
        "max_macro_steps",
        "local_optimizer_name",
        "verbose",
        "temperature",
        "cleanup_frequencies",
        "ts_refinement_steps",
        "require_ts",
        "initial_hessian",
    }
)


def inject_initial_hessian(
    opt_kwargs: dict[str, Any],
    explorer: Any,
    *,
    optimizer_name: str | None = None,
    allowed_optimizers: frozenset[str] | None = None,
) -> None:
    """Copy ``explorer.initial_hessian`` into ``opt_kwargs`` when supported.

    When ``optimizer_name`` and ``allowed_optimizers`` are supplied, the
    initial Hessian is only injected if ``optimizer_name`` is in
    ``allowed_optimizers`` (case-insensitive).
    """
    if (
        optimizer_name is not None
        and allowed_optimizers is not None
        and optimizer_name.lower() not in allowed_optimizers
    ):
        return
    initial_hessian = getattr(explorer, "initial_hessian", None)
    if initial_hessian is not None:
        opt_kwargs.setdefault("initial_hessian", initial_hessian)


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
    "GSM_RUN_KEYS",
    "IRC_RUN_KEYS",
    "LOCAL_OPTIMIZATION_RUN_KEYS",
    "NEB_FILTER_KEYS",
    "NEB_OPTIMIZER_KEYS",
    "PATH_INTERPOLATE_RUN_KEYS",
    "TS_GUESS_RUN_KEYS",
    "inject_initial_hessian",
    "pick_pass_through_kwargs",
    "reject_unknown_kwargs",
    "take_allowed_kwargs",
]

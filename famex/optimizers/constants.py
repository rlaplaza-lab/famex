"""Shared optimizer defaults and validation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from famex.utils.path_security import PathSecurityError, has_unsafe_components

DEFAULT_FMAX: float = 0.05
DEFAULT_OPT_STEPS: int = 1000
DEFAULT_DHS_SMALL_STEP: float = 0.05
DEFAULT_DHS_DIST_TOL: float = 0.5
DEFAULT_DHS_LARGE_STEP: float = 0.2
DEFAULT_MODE_FRAMES: int = 20
DEFAULT_MODE_AMPLITUDE: float = 0.3

TRUST_RADIUS_BY_MODE: dict[str, tuple[float, float]] = {
    "rfo": (0.02, 0.06),
    "trust-krylov-ts": (0.05, 0.15),
    "trust-krylov-minima": (1.0, 10.0),
    "trust-ncg-exact": (0.1, 0.3),
    "default": (0.1, 0.3),
}


def _require_positive_radius(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def resolve_trust_radii(
    mode: str,
    trust_radius: float | None = None,
    max_trust_radius: float | None = None,
    min_trust_radius: float | None = None,
) -> tuple[float, float]:
    default_trust, default_max = TRUST_RADIUS_BY_MODE[mode]
    resolved_trust = (
        default_trust
        if trust_radius is None
        else _require_positive_radius("trust_radius", trust_radius)
    )
    if max_trust_radius is None:
        resolved_max = (
            max(default_max, 3.0 * resolved_trust) if trust_radius is not None else default_max
        )
    else:
        resolved_max = _require_positive_radius("max_trust_radius", max_trust_radius)
        if trust_radius is None and resolved_trust > resolved_max:
            resolved_trust = resolved_max

    if resolved_trust > resolved_max:
        raise ValueError(
            f"trust_radius ({resolved_trust}) cannot exceed max_trust_radius ({resolved_max})"
        )
    if min_trust_radius is not None:
        min_r = _require_positive_radius("min_trust_radius", min_trust_radius)
        if min_r > resolved_max:
            raise ValueError(
                f"min_trust_radius ({min_r}) cannot exceed max_trust_radius ({resolved_max})"
            )
    return resolved_trust, resolved_max


def validate_optimizer_path(path: Any, label: str) -> None:
    """Reject unsafe filesystem paths for optimizer ``logfile``/``trajectory``."""
    if isinstance(path, (str, Path)):
        path_str = str(path)
        if path_str != "-" and has_unsafe_components(path_str):
            raise PathSecurityError(f"Unsafe {label} path detected: {path_str}")

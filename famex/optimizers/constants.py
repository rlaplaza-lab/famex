"""Shared optimizer defaults and validation helpers."""

from __future__ import annotations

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


def resolve_trust_radii(
    mode: str,
    trust_radius: float | None = None,
    max_trust_radius: float | None = None,
) -> tuple[float, float]:
    default_trust, default_max = TRUST_RADIUS_BY_MODE[mode]
    return (
        default_trust if trust_radius is None else trust_radius,
        default_max if max_trust_radius is None else max_trust_radius,
    )


def validate_optimizer_path(path: Any, label: str) -> None:
    """Reject unsafe filesystem paths for optimizer ``logfile``/``trajectory``."""
    if isinstance(path, (str, Path)):
        path_str = str(path)
        if path_str != "-" and has_unsafe_components(path_str):
            raise PathSecurityError(f"Unsafe {label} path detected: {path_str}")

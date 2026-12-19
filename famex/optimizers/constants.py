"""Shared optimizer defaults and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from famex.utils.path_security import PathSecurityError, has_unsafe_components
from famex.utils.validation import require_positive_float

DEFAULT_FMAX: float = 0.05
DEFAULT_OPT_STEPS: int = 1000
DEFAULT_STRATEGY_STEPS: int = 200
DEFAULT_TS_REFINEMENT_STEPS: int = 500
DEFAULT_IRC_STEPS: int = 100
DEFAULT_IRC_STEP_SIZE: float = 0.1
DEFAULT_DHS_SMALL_STEP: float = 0.05
DEFAULT_DHS_DIST_TOL: float = 0.5
DEFAULT_DHS_LARGE_STEP: float = 0.2
DEFAULT_DHS_SWITCH_THRESH: float = 1.5
DEFAULT_PATH_NPOINTS: int = 11
DEFAULT_GSM_MAX_NODES: int = 15
DEFAULT_GSM_DISTANCE_THRESHOLD: float = 0.05
DEFAULT_NEB_SPRING_CONSTANT: float = 5.0
NEB_LOWER_SPRING_RATIO: float = 0.1
DEFAULT_PATH_INTERPOLATION: str = "geodesic"
DEFAULT_TS_INTERPOLATION: str = "idpp"
DEFAULT_MODE_FRAMES: int = 20
DEFAULT_MODE_AMPLITUDE: float = 0.3
DEFAULT_MIN_TRUST_RADIUS: float = 0.001
STATE_CHANGE_TOL: float = 1e-15

LBFGS_OPTIMIZER_ALIASES: frozenset[str] = frozenset({"lbfgs", "l-bfgs", "l_bfgs"})
ASE_MINIMA_OPTIMIZER_ALIASES: frozenset[str] = LBFGS_OPTIMIZER_ALIASES | frozenset({"bfgs", "fire"})

TRUST_RADIUS_BY_MODE: dict[str, tuple[float, float]] = {
    "rfo": (0.02, 0.06),
    "trust-krylov-ts": (0.05, 0.15),
    "trust-krylov-minima": (1.0, 10.0),
    "trust-ncg-exact": (0.1, 0.3),
    "default": (0.1, 0.3),
}


def _require_positive_radius(name: str, value: float) -> float:
    return require_positive_float(name, value)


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


def max_atomic_force(forces: np.ndarray) -> float:
    """Return ASE-consistent max per-atom Euclidean force norm (eV/Å)."""
    arr = np.asarray(forces, dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 2:
        return float(np.max(np.linalg.norm(arr, axis=1)))
    if arr.ndim == 1 and arr.size % 3 == 0:
        return float(np.max(np.linalg.norm(arr.reshape(-1, 3), axis=1)))
    return float(np.max(np.abs(arr)))

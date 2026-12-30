"""Shared optimizer defaults, alias canonicalization, and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from famex.utils.validation import ZERO_NORM_TOL as ZERO_NORM_TOL

if TYPE_CHECKING:
    import numpy as np

DEFAULT_FMAX: float = 0.05
DEFAULT_OPT_STEPS: int = 1000
DEFAULT_HESSIAN_OPT_STEPS: int = 100
DEFAULT_STRATEGY_STEPS: int = 200
DEFAULT_TS_REFINEMENT_STEPS: int = 500
DEFAULT_GSM_TS_REFINEMENT_FMAX: float = 0.01
DEFAULT_IRC_STEPS: int = 100
DEFAULT_IRC_STEP_SIZE: float = 0.1
DEFAULT_DHS_SMALL_STEP: float = 0.05
DEFAULT_DHS_DIST_TOL: float = 0.5
DEFAULT_DHS_LARGE_STEP: float = 0.2
DEFAULT_DHS_SWITCH_THRESH: float = 1.5
DEFAULT_DHS_CONSTRAIN_STEPS: int = 50
DEFAULT_DHS_TRUST_RADIUS: float = 0.1
DEFAULT_CLEANUP_MAX_ATTEMPTS: int = 3
DEFAULT_PATH_NPOINTS: int = 11
DEFAULT_GSM_MAX_NODES: int = 15
DEFAULT_GSM_STEP_SIZE: float = 0.1
DEFAULT_GSM_DISTANCE_THRESHOLD: float = 0.05
DEFAULT_GSM_PERP_MAX_STEPS: int = 20
DEFAULT_GSM_REPARAM_EVERY: int = 2
DEFAULT_GSM_REPARAM_EVERY_FULL: int = 3
DEFAULT_GSM_TS_CANDIDATES: int = 3
DEFAULT_GSM_PERP_THRESH_RELAXED: float = 1.0
DEFAULT_NEB_SPRING_CONSTANT: float = 5.0
NEB_LOWER_SPRING_RATIO: float = 0.1
DEFAULT_PATH_INTERPOLATION: str = "geodesic"
DEFAULT_TS_INTERPOLATION: str = "idpp"
DEFAULT_MODE_FRAMES: int = 20
DEFAULT_MODE_AMPLITUDE: float = 0.3
DEFAULT_MIN_TRUST_RADIUS: float = 0.001
TRUST_RADIUS_MAX_MULTIPLIER: float = 3.0
DEFAULT_FORCE_THRESHOLD_RATIO: float = 2.0
SCIPY_GTOL_CAP: float = 1e-8
SCIPY_NEWTON_XTOL: float = 1e-12
BFGS_CURVATURE_TOL: float = 1e-10
TS_ZERO_STEP_TOL: float = ZERO_NORM_TOL
FIRE_DEFAULTS: dict[str, float | int] = {
    "dt": 0.1,
    "maxstep": 0.2,
    "dtmax": 1.0,
    "dtmin": 1e-4,
    "nmin": 5,
    "finc": 1.1,
    "fdec": 0.5,
    "astart": 0.1,
    "fa": 0.99,
}
DEFAULT_CINEB_BAND_FMAX: float = 0.10
DEFAULT_BATCH_FIRE_MAX_STEPS: int = 100
DEFAULT_UNRESTRAINED_MAX_STEPS: int = 150
DEFAULT_IDPP_FMAX: float = 0.1
DEFAULT_IDPP_STEPS: int = 100
DEFAULT_IDPP_SPRING_CONSTANT: float = 0.1
STATE_CHANGE_TOL: float = 1e-15

OPTIMIZER_ALIASES: dict[str, str] = {
    "default": "default",
    "lbfgs": "lbfgs",
    "l-bfgs": "lbfgs",
    "l_bfgs": "lbfgs",
    "bfgs": "bfgs",
    "fire": "fire",
    "sella": "sella",
    "sella-analytical": "sella-analytical",
    "sella_analytical": "sella-analytical",
    "sellaanalytical": "sella-analytical",
    "rfo": "rfo",
    "rfo-ts": "rfo",
    "rational-function": "rfo",
    "rational_function": "rfo",
    "trust-krylov": "trust-krylov",
    "trustkrylov": "trust-krylov",
    "trust_krylov": "trust-krylov",
    "trust-ncg": "trust-ncg",
    "trustncg": "trust-ncg",
    "trust_ncg": "trust-ncg",
    "trust-exact": "trust-exact",
    "trustexact": "trust-exact",
    "trust_exact": "trust-exact",
    "newton-cg": "newton-cg",
    "newtoncg": "newton-cg",
    "newton_cg": "newton-cg",
}

CANONICAL_LOCAL_OPTIMIZERS: tuple[str, ...] = (
    "default",
    "lbfgs",
    "bfgs",
    "fire",
    "sella",
    "sella-analytical",
    "trust-krylov",
    "trust-ncg",
    "trust-exact",
    "rfo",
    "newton-cg",
)

ALL_LOCAL_OPTIMIZER_CHOICES: tuple[str, ...] = (
    *CANONICAL_LOCAL_OPTIMIZERS,
    *sorted(set(OPTIMIZER_ALIASES) - set(CANONICAL_LOCAL_OPTIMIZERS)),
)

HESSIAN_OPTIMIZERS: frozenset[str] = frozenset(
    {"rfo", "trust-krylov", "trust-ncg", "trust-exact", "newton-cg"}
)
TRUST_REGION_TS_OPTIMIZERS: frozenset[str] = frozenset(
    {"rfo", "trust-krylov", "trust-ncg", "trust-exact"}
)
TRUST_MINIMA_HESSIAN_OPTIMIZERS: frozenset[str] = frozenset(
    {"trust-krylov", "trust-ncg", "trust-exact", "newton-cg"}
)
SADDLE_DENSE_HESSIAN_OPTIMIZERS: frozenset[str] = frozenset(
    {"rfo", "trust-exact", "sella-analytical"}
)

FORBIDDEN_OPTIMIZERS_FOR_TS: frozenset[str] = frozenset(
    alias
    for alias, canon in OPTIMIZER_ALIASES.items()
    if canon in {"lbfgs", "bfgs", "fire", "newton-cg"}
)
FORBIDDEN_OPTIMIZERS_FOR_MINIMA: frozenset[str] = frozenset(
    alias for alias, canon in OPTIMIZER_ALIASES.items() if canon == "rfo"
)

TRUST_RADIUS_BY_MODE: dict[str, tuple[float, float]] = {
    "rfo": (0.02, 0.06),
    "trust-krylov-ts": (0.05, 0.15),
    "trust-krylov-minima": (0.1, 0.3),
    "trust-ncg-exact": (0.1, 0.3),
    "default": (0.1, 0.3),
}


def canonicalize_optimizer_name(name: str | None, *, target: str | None = None) -> str:
    """Normalize an optimizer name or alias to its canonical form."""
    normalized = (name or "").strip().lower()
    if not normalized or normalized == "default":
        if target == "ts":
            return "rfo"
        if target in {"minima", "path"}:
            return "lbfgs"
        return "default"
    return OPTIMIZER_ALIASES.get(normalized, normalized)


def is_sella_analytical_optimizer(name: str) -> bool:
    return canonicalize_optimizer_name(name) == "sella-analytical"


def is_sella_optimizer(name: str) -> bool:
    return canonicalize_optimizer_name(name) in {"sella", "sella-analytical"}


def resolve_trust_mode(method: str, ts_search: bool = False) -> str:
    """Map canonical optimizer method and TS flag to a key in ``TRUST_RADIUS_BY_MODE``."""
    canon = canonicalize_optimizer_name(method)
    if canon == "rfo":
        return "rfo"
    if canon == "trust-krylov":
        return "trust-krylov-ts" if ts_search else "trust-krylov-minima"
    if canon in {"trust-ncg", "trust-exact"}:
        return "trust-ncg-exact"
    return "default"


def resolve_trust_radii(
    mode: str,
    trust_radius: float | None = None,
    max_trust_radius: float | None = None,
    min_trust_radius: float | None = None,
) -> tuple[float, float]:
    from famex.utils.validation import require_positive_float

    default_trust, default_max = TRUST_RADIUS_BY_MODE[mode]
    resolved_trust = (
        default_trust
        if trust_radius is None
        else require_positive_float("trust_radius", trust_radius)
    )
    if max_trust_radius is None:
        resolved_max = (
            max(default_max, TRUST_RADIUS_MAX_MULTIPLIER * resolved_trust)
            if trust_radius is not None
            else default_max
        )
    else:
        resolved_max = require_positive_float("max_trust_radius", max_trust_radius)
        if trust_radius is None and resolved_trust > resolved_max:
            resolved_trust = resolved_max

    if resolved_trust > resolved_max:
        raise ValueError(
            f"trust_radius ({resolved_trust}) cannot exceed max_trust_radius ({resolved_max})"
        )
    if min_trust_radius is not None:
        min_r = require_positive_float("min_trust_radius", min_trust_radius)
        if min_r > resolved_max:
            raise ValueError(
                f"min_trust_radius ({min_r}) cannot exceed max_trust_radius ({resolved_max})"
            )
        if resolved_trust < min_r:
            if trust_radius is None:
                resolved_trust = min_r
            else:
                raise ValueError(
                    f"trust_radius ({resolved_trust}) cannot be smaller than "
                    f"min_trust_radius ({min_r})"
                )
    return resolved_trust, resolved_max


def validate_optimizer_path(path: Any, label: str) -> None:
    """Reject unsafe filesystem paths for optimizer ``logfile``/``trajectory``/``restart``."""
    if isinstance(path, (str, Path)) and str(path) != "-":
        from famex.utils.path_security import PathSecurityError, validate_output_path

        try:
            validate_output_path(path)
        except PathSecurityError as exc:
            raise PathSecurityError(f"Unsafe {label} path detected: {path}") from exc


def prepare_optimizer_io_args(
    logfile: Any,
    trajectory: Any,
    *,
    verbose: int,
) -> tuple[Any, Any]:
    """Validate and stringify optimizer ``logfile`` and ``trajectory`` paths."""
    validate_optimizer_path(logfile, "logfile")
    validate_optimizer_path(trajectory, "trajectory")
    logfile_arg: Any = str(logfile) if isinstance(logfile, Path) else logfile
    trajectory_arg: Any = str(trajectory) if isinstance(trajectory, Path) else trajectory
    if verbose <= 0 and logfile_arg == "-":
        logfile_arg = None
    return logfile_arg, trajectory_arg


def max_atomic_force(forces: np.ndarray) -> float:
    """Return ASE-consistent max per-atom Euclidean force norm (eV/Å)."""
    import numpy as np

    arr = np.asarray(forces, dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 2:
        return float(np.max(np.linalg.norm(arr, axis=1)))
    if arr.ndim == 1 and arr.size % 3 == 0:
        return float(np.max(np.linalg.norm(arr.reshape(-1, 3), axis=1)))
    return float(np.max(np.abs(arr)))

"""Shared optimizer defaults."""

from __future__ import annotations

DEFAULT_FMAX: float = 0.05
DEFAULT_OPT_STEPS: int = 1000
DEFAULT_DHS_SMALL_STEP: float = 0.05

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

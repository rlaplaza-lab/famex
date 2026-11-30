"""Shared optimizer defaults."""

from __future__ import annotations

DEFAULT_FMAX: float = 0.05
DEFAULT_OPT_STEPS: int = 1000

# (trust_radius, max_trust_radius) by optimizer mode.
TRUST_RADIUS_BY_MODE: dict[str, tuple[float, float]] = {
    "rfo": (0.02, 0.06),
    "trust-krylov-ts": (0.05, 0.15),
    "trust-krylov-minima": (1.0, 10.0),
    "trust-ncg-exact": (0.1, 0.3),
    "default": (0.1, 0.3),
}

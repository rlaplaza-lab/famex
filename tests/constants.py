"""Shared multi-module test constants for the FAMEX test suite."""

from __future__ import annotations

from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA
from famex.optimizers.constants import DEFAULT_FMAX

# ============================================================================
# Delta Values (for finite differences)
# ============================================================================

DEFAULT_DELTA = DEFAULT_FD_HESSIAN_DELTA
TIGHT_DELTA = 0.001
LOOSE_DELTA = 0.02

# ============================================================================
# Convergence Thresholds
# ============================================================================

TIGHT_FMAX = 0.01
LOOSE_FMAX = 0.1
VERY_LOOSE_FMAX = 0.5

# ============================================================================
# Tolerance Tuples (rtol, atol)
# ============================================================================

TIGHT_TOL = (1e-6, 1e-6)
HARMONIC_TOL = (1e-6, 1e-6)

# ============================================================================
# Iteration Counts
# ============================================================================

DEFAULT_STEPS = 10
QUICK_STEPS = 2
QUICK_STEPS_EXTENDED = 3
COMPREHENSIVE_STEPS = 50
LONG_STEPS = 200

# ============================================================================
# Symmetry Tolerances
# ============================================================================

HESSIAN_SYMMETRY_TOL = 1e-10

__all__ = [
    "COMPREHENSIVE_STEPS",
    "DEFAULT_DELTA",
    "DEFAULT_FMAX",
    "DEFAULT_STEPS",
    "HARMONIC_TOL",
    "HESSIAN_SYMMETRY_TOL",
    "LONG_STEPS",
    "LOOSE_DELTA",
    "LOOSE_FMAX",
    "QUICK_STEPS",
    "QUICK_STEPS_EXTENDED",
    "TIGHT_DELTA",
    "TIGHT_FMAX",
    "TIGHT_TOL",
    "VERY_LOOSE_FMAX",
]

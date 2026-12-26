"""Shared multi-module test constants for the FAMEX test suite."""

from __future__ import annotations

# ============================================================================
# Delta Values (for finite differences)
# ============================================================================

# Literal reference values (not imported from production) so tests catch
# accidental changes to production defaults and avoid heavy import chains.
DEFAULT_DELTA = 0.01
TIGHT_DELTA = 0.001
LOOSE_DELTA = 0.02

# ============================================================================
# Convergence Thresholds
# ============================================================================

DEFAULT_FMAX = 0.05

TIGHT_FMAX = 0.01
LOOSE_FMAX = 0.1
VERY_LOOSE_FMAX = 0.5

# ============================================================================
# Tolerance Tuples (rtol, atol)
# ============================================================================

TIGHT_TOL = (1e-6, 1e-6)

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

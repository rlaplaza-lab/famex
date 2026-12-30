"""Shared multi-module test constants for the FAMEX test suite."""

from __future__ import annotations

import math

# ============================================================================
# SI-2019 / CODATA-2018 Literal Physics Reference Constants
# (Independent of production modules so tests catch wrong production constants.)
# ============================================================================

SI_PLANCK_H = 6.62607015e-34  # J·s (exact SI 2019)
SI_BOLTZMANN_KB = 1.380649e-23  # J/K (exact SI 2019)
SI_AVOGADRO_NA = 6.02214076e23  # mol^-1 (exact SI 2019)
SI_ELEMENTARY_CHARGE = 1.602176634e-19  # C (exact SI 2019)
SI_SPEED_OF_LIGHT_CM = 2.99792458e10  # cm/s (exact SI 2019)
SI_AMU_KG = 1.66053906660e-27  # kg (CODATA 2018)
SI_GAS_CONSTANT = SI_BOLTZMANN_KB * SI_AVOGADRO_NA  # J/(mol·K)
SI_J_PER_MOL_TO_EV = 1.0 / (SI_AVOGADRO_NA * SI_ELEMENTARY_CHARGE)
SI_ASE_EIG_TO_CM1 = math.sqrt(SI_ELEMENTARY_CHARGE / (1e-20 * SI_AMU_KG)) / (
    2.0 * math.pi * SI_SPEED_OF_LIGHT_CM
)
IMAGINARY_MODE_THRESHOLD_CM = 50.0
ROTATIONAL_TEMPERATURE_FLOOR = 1e-10
STANDARD_TEMPERATURE_K = 298.15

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

# ============================================================================
# Declared Core Dependency Import Modules
# ============================================================================

CORE_IMPORT_MODULES = (
    "ase",
    "click",
    "molsymm",
    "numpy",
    "pysmiles",
    "requests",
    "scipy",
    "sella",
)

__all__ = [
    "COMPREHENSIVE_STEPS",
    "CORE_IMPORT_MODULES",
    "DEFAULT_DELTA",
    "DEFAULT_FMAX",
    "DEFAULT_STEPS",
    "HESSIAN_SYMMETRY_TOL",
    "IMAGINARY_MODE_THRESHOLD_CM",
    "LONG_STEPS",
    "LOOSE_DELTA",
    "LOOSE_FMAX",
    "QUICK_STEPS",
    "QUICK_STEPS_EXTENDED",
    "ROTATIONAL_TEMPERATURE_FLOOR",
    "SI_AMU_KG",
    "SI_ASE_EIG_TO_CM1",
    "SI_AVOGADRO_NA",
    "SI_BOLTZMANN_KB",
    "SI_ELEMENTARY_CHARGE",
    "SI_GAS_CONSTANT",
    "SI_J_PER_MOL_TO_EV",
    "SI_PLANCK_H",
    "SI_SPEED_OF_LIGHT_CM",
    "STANDARD_TEMPERATURE_K",
    "TIGHT_DELTA",
    "TIGHT_FMAX",
    "TIGHT_TOL",
    "VERY_LOOSE_FMAX",
]

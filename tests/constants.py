"""Shared multi-module test constants for the FAMEX test suite."""

from __future__ import annotations

import math

# SI-2019 / CODATA-2018 literal reference constants (independent of production code).
SI_PLANCK_H = 6.62607015e-34  # J·s
SI_BOLTZMANN_KB = 1.380649e-23  # J/K
SI_AVOGADRO_NA = 6.02214076e23  # mol^-1
SI_ELEMENTARY_CHARGE = 1.602176634e-19  # C
SI_SPEED_OF_LIGHT_CM = 2.99792458e10  # cm/s
SI_AMU_KG = 1.66053906660e-27  # kg
SI_GAS_CONSTANT = SI_BOLTZMANN_KB * SI_AVOGADRO_NA  # J/(mol·K)
SI_J_PER_MOL_TO_EV = 1.0 / (SI_AVOGADRO_NA * SI_ELEMENTARY_CHARGE)
SI_ASE_EIG_TO_CM1 = math.sqrt(SI_ELEMENTARY_CHARGE / (1e-20 * SI_AMU_KG)) / (
    2.0 * math.pi * SI_SPEED_OF_LIGHT_CM
)
IMAGINARY_MODE_THRESHOLD_CM = 50.0
ROTATIONAL_TEMPERATURE_FLOOR = 1e-10
STANDARD_TEMPERATURE_K = 298.15

DEFAULT_DELTA = 0.01
DEFAULT_FMAX = 0.05
TIGHT_FMAX = 0.01
LOOSE_FMAX = 0.1
VERY_LOOSE_FMAX = 0.5
TIGHT_TOL = (1e-6, 1e-6)
DEFAULT_STEPS = 10
QUICK_STEPS = 2
QUICK_STEPS_EXTENDED = 3
HESSIAN_SYMMETRY_TOL = 1e-10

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

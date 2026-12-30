"""Shared physical constants and frequency helpers for analysis."""

from __future__ import annotations

import numpy as np
from ase import units
from numpy.typing import NDArray

from famex.backends.constants import DEFAULT_SYMMETRY_TOLERANCE, STANDARD_TEMPERATURE_K
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_positive_float, require_positive_int

logger = get_famex_logger(__name__)

GAS_CONSTANT = units.kB * units._Nav / units.J  # J/(mol·K)
PLANCK_CONSTANT = units._hplanck  # J·s
HBAR = PLANCK_CONSTANT / (2 * np.pi)
BOLTZMANN_CONSTANT = units.kB / units.J  # J/K
AVOGADRO_CONSTANT = units._Nav
AMU_TO_KG = units._amu  # kg/amu
SPEED_OF_LIGHT = units._c * 100.0  # cm/s
HC_OVER_KB = PLANCK_CONSTANT * SPEED_OF_LIGHT / BOLTZMANN_CONSTANT  # cm⁻¹ → K
# amu·Å² → kg·m² (moments of inertia)
AMU_ANGSTROM2_TO_KG_M2 = AMU_TO_KG * 1e-20
ROTATIONAL_TEMPERATURE_FLOOR = 1e-8  # K; floor for positive rotational temperatures
# Rotational constants: 1 GHz → cm⁻¹
GHZ_TO_CM1 = 1e9 / SPEED_OF_LIGHT
# Hydrogen isotope atomic masses (amu, NIST/IUPAC; avoids network calls from ase.data.isotopes)
DEUTERIUM_MASS_AMU = 2.01410177811
TRITIUM_MASS_AMU = 3.01604928199
# Exact IUPAC atomic masses (amu) for common chemical isotopes when RDKit is unavailable.
_EXACT_ISOTOPE_MASSES_AMU: dict[tuple[str, int], float] = {
    ("H", 1): 1.00782503223,
    ("H", 2): DEUTERIUM_MASS_AMU,
    ("H", 3): TRITIUM_MASS_AMU,
    ("C", 12): 12.0,
    ("C", 13): 13.00335483507,
    ("C", 14): 14.003241988,
    ("N", 14): 14.00307400443,
    ("N", 15): 15.00010889888,
    ("O", 16): 15.99491461957,
    ("O", 17): 16.99913175650,
    ("O", 18): 17.99915961286,
    ("S", 32): 31.9720711744,
    ("S", 33): 32.9714589098,
    ("S", 34): 33.967867004,
    ("Cl", 35): 34.968852682,
    ("Cl", 37): 36.965902602,
    ("Br", 79): 78.9183376,
    ("Br", 81): 80.9162897,
}
# Imaginary-mode cutoff shared by frequency analysis, cleanup, and mode I/O
IMAGINARY_MODE_THRESHOLD_CM = 50.0
# Cutoff below which small negative frequencies are treated as numerical noise vs true imaginary
SMALL_NEGATIVE_FREQ_CUTOFF_CM = -10.0
# Quasi-harmonic / Truhlar–Grimme low-frequency cutoff and damping parameters
DEFAULT_FREQ_CUTOFF = 100.0
QUASIHARMONIC_EXP_CUTOFF = 40.0
QUASIHARMONIC_LOG_CLIP = 700.0
GRIMME_DAMPING_ALPHA = 4.0
GRIMME_AVERAGE_MOMENT_OF_INERTIA = 1.0e-44  # kg·m²
# Solvation & standard-state reference parameters
STANDARD_MOLAR_VOLUME_ML_PER_L = 1000.0
STANDARD_SOLUTION_CONCENTRATION_M = 1.0
#: Default finite-difference displacement step size for Cartesian Hessians (Å).
DEFAULT_FD_HESSIAN_DELTA = 0.01
DEFAULT_SOFT_CONSTRAINT_FD_DELTA = 1e-4
ADAPTIVE_FD_DELTA_RANGE: tuple[float, float] = (0.001, 0.05)
RICHARDSON_DELTA_RTOL = 1e-10
NEAR_ZERO_FREQ_CM1 = 1e-6
DEFAULT_TARGET_FORCE_NOISE = 1e-5
DEFAULT_NOISE_PERTURBATION = 1e-5
DEFAULT_NOISE_SAMPLES = 5
DEFAULT_ADAPTIVE_FD_MAX_ITER = 5
DEFAULT_HESSIAN_BATCH_CHUNK_SIZE = 64
ENERGY_FD_MAX_ATOMS = 20
# Default symmetry tolerance for standalone Hessian validation (eV/Å²)
DEFAULT_HESSIAN_SYMMETRY_TOLERANCE = 1e-6
# Analytical/FD Hessian asymmetry warning & autoselect fallback threshold (eV/Å²)
HESSIAN_ASYMMETRY_WARN_THRESHOLD = 1e-5
# Force noise above this → prefer energy-based FD in autoselect (eV/Å)
FORCE_NOISE_ENERGY_FD_THRESHOLD = 1e-4
# Hessian validation warning thresholds for Richardson Hessian noise (eV/Å²) & force noise (eV/Å)
HIGH_NOISE_THRESHOLD = 0.01
HIGH_FORCE_NOISE_THRESHOLD = 1e-3
J_PER_MOL_TO_EV = units.J / units.mol
EV_TO_MEV = 1000.0
HZ_PER_THZ = 1e12
LITERS_PER_M3 = 1000.0
_PA_PER_KPA = 1000.0
ATMOS_PA = 101325.0  # 1 atm in pascal (Gaussian / ORCA / GoodVibes / ASE default)
BAR_PA = 100000.0  # 1 bar in pascal (IUPAC standard state)


def isotope_mass_amu(symbol: str, mass_number: int) -> float:
    """Return exact atomic mass (amu) for ``(symbol, mass_number)`` with integer fallback."""
    mass_int = require_positive_int("mass_number", mass_number)
    key = (symbol.strip().capitalize(), mass_int)
    exact = _EXACT_ISOTOPE_MASSES_AMU.get(key)
    if exact is not None:
        return exact
    try:
        from rdkit import Chem

        pt = Chem.GetPeriodicTable()
        z = pt.GetAtomicNumber(key[0])
        if z > 0:
            mass = float(pt.GetMassForIsotope(z, key[1]))
            if mass > 0.0:
                return mass
    except (ImportError, RuntimeError, ValueError):
        logger.debug(
            "RDKit unavailable for exact isotope mass of (%s, %d); falling back to integer mass",
            key[0],
            key[1],
        )
    return float(mass_int)


def ideal_gas_concentration(temperature: float, pressure: float = ATMOS_PA) -> float:
    """Ideal-gas concentration in mol/L.

    ``pressure`` is in pascal and defaults to 1 atm (``ATMOS_PA = 101325.0`` Pa,
    matching Gaussian, ORCA, GoodVibes, and ASE ``IdealGasThermo``). Pass
    ``BAR_PA = 100000.0`` for the IUPAC 1-bar standard state. Dividing by 1000
    converts Pa to kPa so ``P / (R T)`` has units of mol/L when ``R`` is in J/(mol·K).
    """
    temp = require_positive_float("temperature", temperature)
    press = require_positive_float("pressure", pressure)
    return (press / _PA_PER_KPA) / (GAS_CONSTANT * temp)


def filter_positive_frequencies(frequencies: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return real, strictly positive vibrational frequencies in cm⁻¹."""
    signed = normalize_frequencies_cm1(frequencies)
    if not np.all(np.isfinite(signed)):
        raise ValueError("Vibrational frequencies must be finite")
    positive = signed[signed > 0]
    return np.asarray(positive, dtype=np.float64)


def normalize_frequencies_cm1(
    frequencies: NDArray[np.complexfloating] | NDArray[np.floating],
) -> NDArray[np.float64]:
    """Convert harmonic frequencies to signed real values in cm⁻¹.

    ASE represents imaginary normal modes as complex frequencies with a
    predominantly imaginary component (e.g. ``0 + 774j`` cm⁻¹) when the
    mass-weighted Hessian has negative eigenvalues. FAMEX follows ASE's
    export convention: imaginary modes are reported as negative real
    frequencies.

    Parameters
    ----------
    frequencies
        Frequencies in cm⁻¹ from ASE or another backend. May be real or complex.

    Returns
    -------
    np.ndarray
        Signed real frequencies in cm⁻¹ (negative for imaginary modes).
    """
    values = np.asarray(frequencies)
    if not np.iscomplexobj(values):
        return np.asarray(values, dtype=np.float64)

    real = np.real(values)
    imag = np.imag(values)
    has_nan = np.isnan(real) | np.isnan(imag)
    signed = np.where(has_nan, np.nan, np.where(np.abs(imag) > np.abs(real), -np.abs(imag), real))
    return np.asarray(signed, dtype=np.float64)


__all__ = [
    "ADAPTIVE_FD_DELTA_RANGE",
    "AMU_ANGSTROM2_TO_KG_M2",
    "AMU_TO_KG",
    "ATMOS_PA",
    "AVOGADRO_CONSTANT",
    "BAR_PA",
    "BOLTZMANN_CONSTANT",
    "DEFAULT_ADAPTIVE_FD_MAX_ITER",
    "DEFAULT_FD_HESSIAN_DELTA",
    "DEFAULT_FREQ_CUTOFF",
    "DEFAULT_HESSIAN_BATCH_CHUNK_SIZE",
    "DEFAULT_HESSIAN_SYMMETRY_TOLERANCE",
    "DEFAULT_NOISE_PERTURBATION",
    "DEFAULT_NOISE_SAMPLES",
    "DEFAULT_SOFT_CONSTRAINT_FD_DELTA",
    "DEFAULT_SYMMETRY_TOLERANCE",
    "DEFAULT_TARGET_FORCE_NOISE",
    "DEUTERIUM_MASS_AMU",
    "ENERGY_FD_MAX_ATOMS",
    "EV_TO_MEV",
    "FORCE_NOISE_ENERGY_FD_THRESHOLD",
    "GAS_CONSTANT",
    "GHZ_TO_CM1",
    "GRIMME_AVERAGE_MOMENT_OF_INERTIA",
    "GRIMME_DAMPING_ALPHA",
    "HBAR",
    "HC_OVER_KB",
    "HESSIAN_ASYMMETRY_WARN_THRESHOLD",
    "HIGH_FORCE_NOISE_THRESHOLD",
    "HIGH_NOISE_THRESHOLD",
    "HZ_PER_THZ",
    "IMAGINARY_MODE_THRESHOLD_CM",
    "J_PER_MOL_TO_EV",
    "LITERS_PER_M3",
    "NEAR_ZERO_FREQ_CM1",
    "PLANCK_CONSTANT",
    "QUASIHARMONIC_EXP_CUTOFF",
    "QUASIHARMONIC_LOG_CLIP",
    "RICHARDSON_DELTA_RTOL",
    "ROTATIONAL_TEMPERATURE_FLOOR",
    "SMALL_NEGATIVE_FREQ_CUTOFF_CM",
    "SPEED_OF_LIGHT",
    "STANDARD_MOLAR_VOLUME_ML_PER_L",
    "STANDARD_SOLUTION_CONCENTRATION_M",
    "STANDARD_TEMPERATURE_K",
    "TRITIUM_MASS_AMU",
    "filter_positive_frequencies",
    "ideal_gas_concentration",
    "isotope_mass_amu",
    "normalize_frequencies_cm1",
]

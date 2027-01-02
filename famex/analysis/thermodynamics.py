"""Thermodynamic property, quasi-harmonic, statistical, and solvation calculations."""

from __future__ import annotations

import math
from typing import Any, TypedDict

import numpy as np
from ase import Atoms, units

from famex.analysis.physics_constants import (
    AMU_ANGSTROM2_TO_KG_M2,
    AMU_TO_KG,
    ATMOS_PA,
    AVOGADRO_CONSTANT,
    BOLTZMANN_CONSTANT,
    DEFAULT_FREQ_CUTOFF,
    DEFAULT_THERMO_SYMMETRY_TOLERANCE,
    GAS_CONSTANT,
    GHZ_TO_CM1,
    GRIMME_AVERAGE_MOMENT_OF_INERTIA,
    GRIMME_DAMPING_ALPHA,
    HBAR,
    HC_OVER_KB,
    J_PER_MOL_TO_EV,
    LITERS_PER_M3,
    PLANCK_CONSTANT,
    QUASIHARMONIC_EXP_CUTOFF,
    QUASIHARMONIC_LOG_CLIP,
    ROTATIONAL_TEMPERATURE_FLOOR,
    SPEED_OF_LIGHT,
    STANDARD_MOLAR_VOLUME_ML_PER_L,
    STANDARD_SOLUTION_CONCENTRATION_M,
    STANDARD_TEMPERATURE_K,
    filter_positive_frequencies,
    ideal_gas_concentration,
    normalize_frequencies_cm1,
)
from famex.analysis.symmetry import resolve_symmetry
from famex.utils.hessian_ops import (
    LINEARITY_MOMENT_THRESHOLD_AMU_ANG2,
    RELATIVE_INERTIA_TOL,
    is_linear_molecule,
    linearity_moment_tol,
    principal_moments_and_axes,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    is_finite_number,
    require_non_empty_molecular_atoms,
    require_non_negative_float,
    require_positive_float,
    require_positive_int,
)

logger = get_famex_logger(__name__)

__all__ = [
    "SUPPORTED_SOLVENTS",
    "ThermochemistryOptions",
    "ThermodynamicProperties",
    "calculate_damping_function",
    "calculate_electronic_entropy",
    "calculate_free_rotor_entropy",
    "calculate_qRRHO_entropy",
    "calculate_rotational_energy",
    "calculate_rotational_entropy",
    "calculate_translational_energy",
    "calculate_translational_entropy",
    "get_free_space",
    "harmonic_heat_capacity_factor",
    "harmonic_zero_point_energy_ev",
    "read_free_energy_correction",
    "rotational_temperatures_from_atoms",
    "vibrational_energy",
    "vibrational_entropy",
    "vibrational_heat_capacity",
]


class ThermochemistryOptions(TypedDict, total=False):
    """Optional keyword parameters shared by thermochemistry entry points.

    Notes
    -----
    - ``rotational_constants_ghz``: rotational constants in **GHz** (Gaussian/ORCA convention).
    - ``pressure``: gas-phase standard-state pressure in **Pa**; defaults to 1 atm
      (``ATMOS_PA = 101325.0`` Pa, matching Gaussian, ORCA, GoodVibes, and ASE
      ``IdealGasThermo``). Pass ``pressure=100000.0`` for the IUPAC 1-bar standard state.
    """

    method: str
    freq_cutoff: float
    freq_scale_factor: float
    rotational_temperatures: np.ndarray | None
    rotational_constants_ghz: np.ndarray | None
    symmetry_number: int | None
    point_group: str | None
    symmetry_tolerance: float
    multiplicity: int
    solvent: str
    concentration: float | None
    use_free_volume: bool
    pressure: float


_ANGSTROM3_PER_LITER = 1e27
_QUASIHARMONIC_METHODS = frozenset({"rrho", "grimme", "truhlar"})

# Based on Shakhnovich & Whitesides, J. Org. Chem. 1998, 63, 3821-3830
# molarity in mol/L, molecular volume in Angstrom^3
SUPPORTED_SOLVENTS: dict[str, dict[str, float]] = {
    "none": {"molarity": 1.0, "molecular_vol": 1.0},
    "H2O": {"molarity": 55.6, "molecular_vol": 27.944},
    "toluene": {"molarity": 9.4, "molecular_vol": 149.070},
    "DMF": {"molarity": 12.9, "molecular_vol": 77.442},
    "AcOH": {"molarity": 17.4, "molecular_vol": 86.10},
    "chloroform": {"molarity": 12.5, "molecular_vol": 97.0},
}


# ---------------------------------------------------------------------------
# Solvation helpers
# ---------------------------------------------------------------------------


def get_free_space(solvent: str) -> float:
    """Return accessible free space in solution (mL per L) per Shakhnovich & Whitesides."""
    if solvent not in SUPPORTED_SOLVENTS:
        raise ValueError(
            f"Unknown solvent: {solvent}. Supported solvents: {list(SUPPORTED_SOLVENTS.keys())}"
        )
    if solvent == "none":
        return STANDARD_MOLAR_VOLUME_ML_PER_L

    solvent_data = SUPPORTED_SOLVENTS[solvent]
    molarity = solvent_data["molarity"]
    molecular_vol = solvent_data["molecular_vol"]
    # Keep 0.333333 (not 1/3) to match GoodVibes exactly.
    v_free = (
        8
        * (
            (_ANGSTROM3_PER_LITER / (molarity * AVOGADRO_CONSTANT)) ** 0.333333
            - molecular_vol**0.333333
        )
        ** 3
    )
    return float(
        v_free
        * molarity
        * AVOGADRO_CONSTANT
        * STANDARD_MOLAR_VOLUME_ML_PER_L
        / _ANGSTROM3_PER_LITER
    )


def _resolve_solvation(
    solvent: str,
    temperature: float,
    pressure: float,
    concentration: float | None,
    use_free_volume: bool,
) -> tuple[float, float]:
    """Validate solvation inputs and return ``(concentration_M, free_space_ml_per_l)``."""
    require_positive_float("temperature", temperature)
    require_positive_float("pressure", pressure)
    if concentration is not None:
        eff_conc = require_positive_float("concentration", concentration)
    elif solvent == "none":
        eff_conc = ideal_gas_concentration(temperature, pressure)
    else:
        eff_conc = STANDARD_SOLUTION_CONCENTRATION_M
    free_space = get_free_space(solvent)
    return eff_conc, (free_space if use_free_volume else STANDARD_MOLAR_VOLUME_ML_PER_L)


# ---------------------------------------------------------------------------
# Statistical thermodynamics (translational, rotational, electronic)
# ---------------------------------------------------------------------------


def _require_non_negative_array(
    name: str, values: np.ndarray | list[float], *, flatten: bool = False
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if flatten:
        arr = arr.reshape(-1)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative, got {values!r}")
    return arr


def _require_valid_masses(atoms: Atoms) -> np.ndarray:
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    if not np.all(np.isfinite(masses)) or np.any(masses < 0.0) or float(np.sum(masses)) <= 0.0:
        raise ValueError("Atoms must have finite non-negative masses with positive total mass")
    return masses


def rotational_temperatures_from_atoms(atoms: Atoms, linear: bool) -> np.ndarray:
    """Compute rotational temperatures (K) from principal moments of inertia."""
    require_non_empty_molecular_atoms(atoms, context="rotational_temperatures_from_atoms")
    masses = _require_valid_masses(atoms)
    if len(atoms) == 1:
        return np.zeros(1 if linear else 3, dtype=np.float64)

    _, moments_amu_ang2, _ = principal_moments_and_axes(
        np.asarray(atoms.get_positions(), dtype=np.float64), masses
    )
    tol_amu_ang2 = linearity_moment_tol(float(moments_amu_ang2[-1]))
    candidates_amu = moments_amu_ang2[1:] if linear else moments_amu_ang2
    valid_kg_m2 = candidates_amu[candidates_amu > tol_amu_ang2] * AMU_ANGSTROM2_TO_KG_M2
    if valid_kg_m2.size == 0:
        return np.zeros(1 if linear else 3, dtype=np.float64)
    thetas = (HBAR**2) / (2.0 * valid_kg_m2 * BOLTZMANN_CONSTANT)
    return (
        np.array([float(np.mean(thetas))], dtype=np.float64)
        if linear
        else np.asarray(thetas, dtype=np.float64)
    )


def calculate_translational_energy(temperature: float) -> float:
    """Calculate translational energy contribution (J/mol)."""
    require_positive_float("temperature", temperature)
    return 1.5 * GAS_CONSTANT * temperature


def calculate_translational_entropy(
    molecular_mass: float,
    temperature: float,
    concentration: float = STANDARD_SOLUTION_CONCENTRATION_M,
    free_space_ml_per_l: float = STANDARD_MOLAR_VOLUME_ML_PER_L,
) -> float:
    """Calculate Sackur-Tetrode translational entropy contribution in J/(mol·K)."""
    require_positive_float("molecular_mass", molecular_mass)
    require_positive_float("temperature", temperature)
    require_positive_float("concentration", concentration)
    require_positive_float("free_space_ml_per_l", free_space_ml_per_l)
    inverse_thermal_wavelength = (
        math.sqrt(2.0 * math.pi * molecular_mass * AMU_TO_KG * BOLTZMANN_CONSTANT * temperature)
        / PLANCK_CONSTANT
    )
    number_density = (
        concentration
        * LITERS_PER_M3
        * AVOGADRO_CONSTANT
        / (free_space_ml_per_l / STANDARD_MOLAR_VOLUME_ML_PER_L)
    )
    return GAS_CONSTANT * (2.5 + math.log(inverse_thermal_wavelength**3 / number_density))


# Threshold Θ_A / T above which the 1D axial quantum rotor sum replaces the classical
# high-T approximation sqrt(pi * T / Θ_A). At x = 0.25, Poisson summation agrees with
# the classical limit to < 2 * exp(-pi^2 / 0.25) ~= 1.4e-17 (float64 machine precision).
_AXIAL_QUANTUM_ROTOR_THRESHOLD = 0.25


def _positive_rotational_temperatures(
    rotational_temperatures: np.ndarray | list[float],
) -> np.ndarray:
    rotational_temps = _require_non_negative_array(
        "rotational_temperatures", rotational_temperatures, flatten=True
    )
    return rotational_temps[rotational_temps > ROTATIONAL_TEMPERATURE_FLOOR]


def _quantum_axial_rotor_terms(theta_a: float, temperature: float) -> tuple[float, float]:
    """Return ``(E_A / (R * T), S_A / R)`` for a 1D axial rotor with ``x = theta_a / T``.

    Evaluates the exact Jacobi theta sum ``q_A(x) = 1 + 2 * sum_{K>=1} exp(-x * K^2)``
    for ``x > _AXIAL_QUANTUM_ROTOR_THRESHOLD``, smoothly bridging the classical
    asymmetric-top limit and the linear-rotor limit (``x -> inf``, ``E_A = S_A = 0``).
    """
    x = float(theta_a) / float(temperature)
    q = 1.0
    weighted = 0.0
    k = 1
    while True:
        k2 = k * k
        exponent = x * k2
        if exponent > QUASIHARMONIC_LOG_CLIP:
            break
        term = 2.0 * math.exp(-exponent)
        q += term
        weighted += k2 * term
        if term < 1e-15 * q:
            break
        k += 1
    e_over_rt = x * weighted / q
    return e_over_rt, math.log(q) + e_over_rt


def _validate_nonlinear_rotational_temps(positive: np.ndarray, *, label: str) -> None:
    if positive.size == 3:
        return
    extra = ""
    if positive.size == 2:
        extra = (
            " (only 2 axes exceeded the "
            f"{LINEARITY_MOMENT_THRESHOLD_AMU_ANG2:g} amu·Å² / "
            f"{RELATIVE_INERTIA_TOL:g}·I_max inertia "
            "linearity tolerance; pass linear=True, or linear=None to "
            "ThermodynamicProperties, for linear/near-linear geometries)"
        )
    raise ValueError(
        f"Non-linear rotational {label} expects 3 positive rotational temperatures "
        f"(> {ROTATIONAL_TEMPERATURE_FLOOR:g} K), got {positive.size}{extra}"
    )


def calculate_rotational_energy(
    temperature: float,
    linear: bool = False,
    is_atom: bool = False,
    rotational_temperatures: np.ndarray | list[float] | None = None,
) -> float:
    """Calculate rotational energy contribution in J/mol."""
    require_positive_float("temperature", temperature)
    if is_atom:
        return 0.0
    positive = (
        _positive_rotational_temperatures(rotational_temperatures)
        if rotational_temperatures is not None
        else None
    )
    if positive is not None and positive.size == 0:
        return 0.0
    if linear:
        return GAS_CONSTANT * temperature
    if positive is not None:
        _validate_nonlinear_rotational_temps(positive, label="energy")
        theta_a = float(np.max(positive))
        if theta_a / float(temperature) > _AXIAL_QUANTUM_ROTOR_THRESHOLD:
            e_a_over_rt, _ = _quantum_axial_rotor_terms(theta_a, temperature)
            return (1.0 + e_a_over_rt) * GAS_CONSTANT * temperature
    return 1.5 * GAS_CONSTANT * temperature


def _linear_rotational_temperature(positive: np.ndarray) -> float:
    """Return the unique linear-rotor temperature in Kelvin from positive values."""
    if positive.size > 3:
        raise ValueError(
            f"Linear rotational entropy expects at most 3 rotational temperatures, got {positive.size} positive values"
        )
    if positive.size == 3:
        sorted_vals = np.sort(positive)
        positive = (
            sorted_vals[:2]
            if (sorted_vals[1] - sorted_vals[0]) <= (sorted_vals[2] - sorted_vals[1])
            else sorted_vals[1:]
        )
    return float(np.mean(positive))


def calculate_rotational_entropy(
    rotational_temperatures: np.ndarray | list[float],
    symmetry_number: int,
    temperature: float,
    linear: bool = False,
    is_atom: bool = False,
) -> float:
    """Calculate rotational entropy contribution in J/(mol·K)."""
    require_positive_float("temperature", temperature)
    require_positive_int("symmetry_number", symmetry_number)
    positive = _positive_rotational_temperatures(rotational_temperatures)
    if is_atom or positive.size == 0:
        return 0.0

    if linear:
        theta = _linear_rotational_temperature(positive)
        q_rot = float(temperature) / theta
        return GAS_CONSTANT * (math.log(q_rot / symmetry_number) + 1.0)

    _validate_nonlinear_rotational_temps(positive, label="entropy")
    sorted_vals = np.sort(positive)
    theta_a = float(sorted_vals[2])
    if theta_a / float(temperature) > _AXIAL_QUANTUM_ROTOR_THRESHOLD:
        _, s_a_over_r = _quantum_axial_rotor_terms(theta_a, temperature)
        q_bc = float(temperature) / math.sqrt(float(sorted_vals[0]) * float(sorted_vals[1]))
        return GAS_CONSTANT * (math.log(q_bc / symmetry_number) + 1.0 + s_a_over_r)
    q_rot = math.sqrt(math.pi * float(temperature) ** 3 / float(np.prod(positive)))
    return GAS_CONSTANT * (math.log(q_rot / symmetry_number) + 1.5)


def calculate_electronic_entropy(multiplicity: int) -> float:
    """Calculate electronic entropy contribution ``R ln(2S + 1)`` in J/(mol·K)."""
    require_positive_int("multiplicity", multiplicity)
    return 0.0 if multiplicity == 1 else GAS_CONSTANT * math.log(int(multiplicity))


# ---------------------------------------------------------------------------
# Quasi-harmonic (RRHO, Grimme, Truhlar) vibrational thermodynamics
# ---------------------------------------------------------------------------


def _nan_preserving_zeros(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.where(np.isnan(values), np.nan, 0.0), dtype=np.float64)


def _as_frequency_array(frequencies: np.ndarray) -> np.ndarray:
    return np.atleast_1d(normalize_frequencies_cm1(frequencies))


def _scale_frequencies(frequencies: np.ndarray, freq_scale_factor: float = 1.0) -> np.ndarray:
    scale = require_positive_float("freq_scale_factor", freq_scale_factor)
    return np.asarray(_as_frequency_array(frequencies) * scale, dtype=np.float64)


def _validate_qh_method(method: str) -> str:
    if method not in _QUASIHARMONIC_METHODS:
        raise ValueError(f"Unknown method: {method}. Must be 'rrho', 'grimme', or 'truhlar'")
    return method


def _positive_scaled_frequencies(
    frequencies: np.ndarray, freq_scale_factor: float = 1.0
) -> np.ndarray:
    scale = require_positive_float("freq_scale_factor", freq_scale_factor)
    return np.asarray(filter_positive_frequencies(frequencies) * scale, dtype=np.float64)


def calculate_damping_function(
    frequencies: np.ndarray,
    freq_cutoff: float,
    alpha: float = GRIMME_DAMPING_ALPHA,
) -> np.ndarray:
    """Head-Gordon / Grimme damping weight ``1 / (1 + (freq_cutoff / freq)^alpha)``."""
    cutoff = require_non_negative_float("freq_cutoff", freq_cutoff)
    alpha_val = require_positive_float("alpha", alpha)
    signed_freqs = _as_frequency_array(frequencies)
    if cutoff == 0.0:
        return np.asarray(
            np.where(np.isnan(signed_freqs), np.nan, np.where(signed_freqs > 0.0, 1.0, 0.0)),
            dtype=np.float64,
        )

    damp = _nan_preserving_zeros(signed_freqs)
    positive = signed_freqs > 0.0
    if np.any(positive):
        log_ratio = alpha_val * (math.log(cutoff) - np.log(signed_freqs[positive]))
        damp[positive] = 1.0 / (
            1.0 + np.exp(np.clip(log_ratio, -QUASIHARMONIC_LOG_CLIP, QUASIHARMONIC_LOG_CLIP))
        )
    return damp


def _thermal_factor_from_real(freqs_f64: np.ndarray, temperature: float) -> np.ndarray:
    return np.asarray(
        HC_OVER_KB * freqs_f64 / require_positive_float("temperature", temperature),
        dtype=np.float64,
    )


def _rrho_entropy_from_x(x: np.ndarray) -> np.ndarray:
    """RRHO entropy in J/(mol·K). Non-positive and high-frequency limits are 0; NaN propagates."""
    entropy = _nan_preserving_zeros(x)
    stable = (x > 0.0) & (x < QUASIHARMONIC_EXP_CUTOFF)
    if np.any(stable):
        xs = x[stable]
        entropy[stable] = GAS_CONSTANT * (xs / np.expm1(xs) - np.log(-np.expm1(-xs)))
    return entropy


def _rrho_energy_from_x(x: np.ndarray, temperature: float) -> np.ndarray:
    """RRHO energy in J/mol including zero-point energy."""
    energy = _nan_preserving_zeros(x)
    positive = x > 0.0
    if np.any(positive):
        xp = x[positive]
        thermal = np.zeros(xp.shape, dtype=np.float64)
        stable = xp < QUASIHARMONIC_EXP_CUTOFF
        if np.any(stable):
            thermal[stable] = xp[stable] / np.expm1(xp[stable])
        energy[positive] = GAS_CONSTANT * temperature * (0.5 * xp + thermal)
    return energy


def harmonic_heat_capacity_factor(x: np.ndarray) -> np.ndarray:
    """Return ``x² e^x / (e^x − 1)²``; non-positive and high-frequency limits are 0."""
    values = np.asarray(x, dtype=np.float64)
    factor = _nan_preserving_zeros(values)
    stable = (values > 0.0) & (values < QUASIHARMONIC_EXP_CUTOFF)
    if np.any(stable):
        xs = values[stable]
        factor[stable] = (xs / np.expm1(xs)) ** 2 * np.exp(xs)
    return factor


def harmonic_zero_point_energy_ev(frequencies_cm1: np.ndarray) -> float:
    """Harmonic zero-point energy in eV from positive vibrational frequencies."""
    freqs = filter_positive_frequencies(frequencies_cm1)
    return float(0.5 * float(np.sum(freqs)) * units.invcm)


def calculate_free_rotor_entropy(
    frequencies: np.ndarray,
    temperature: float,
    freq_scale_factor: float = 1.0,
    average_moment_of_inertia: float = GRIMME_AVERAGE_MOMENT_OF_INERTIA,
) -> np.ndarray:
    """Calculate Grimme free-rotor entropy per mode in J/(mol·K)."""
    temp = require_positive_float("temperature", temperature)
    avg_moi = require_positive_float("average_moment_of_inertia", average_moment_of_inertia)
    frequencies_scaled = _scale_frequencies(frequencies, freq_scale_factor)
    entropy = _nan_preserving_zeros(frequencies_scaled)
    positive = (frequencies_scaled > 0.0) & np.isfinite(frequencies_scaled)
    if np.any(positive):
        fp = frequencies_scaled[positive]
        mu = PLANCK_CONSTANT / (8.0 * math.pi**2 * fp * SPEED_OF_LIGHT)
        mu_primed = mu * avg_moi / (mu + avg_moi)
        factor = 8.0 * math.pi**3 * mu_primed * BOLTZMANN_CONSTANT * temp / PLANCK_CONSTANT**2
        entropy[positive] = (0.5 + 0.5 * np.log(factor)) * GAS_CONSTANT
    return entropy


def calculate_qRRHO_entropy(  # noqa: N802
    frequencies: np.ndarray,
    temperature: float,
    freq_cutoff: float,
    freq_scale_factor: float = 1.0,
) -> np.ndarray:
    """Calculate Truhlar quasi-RRHO entropy per mode in J/(mol·K)."""
    cutoff = require_non_negative_float("freq_cutoff", freq_cutoff)
    scaled = _scale_frequencies(frequencies, freq_scale_factor)
    entropy_full = _rrho_entropy_from_x(_thermal_factor_from_real(scaled, temperature))
    if cutoff == 0.0:
        return entropy_full
    x_cutoff = np.array([HC_OVER_KB * cutoff / float(temperature)], dtype=np.float64)
    entropy_cutoff = float(_rrho_entropy_from_x(x_cutoff)[0])
    return np.asarray(
        np.where(
            np.isnan(scaled),
            np.nan,
            np.where(scaled <= 0.0, 0.0, np.where(scaled > cutoff, entropy_full, entropy_cutoff)),
        ),
        dtype=np.float64,
    )


def _prepare_qh_inputs(
    frequencies: np.ndarray,
    temperature: float,
    method: str,
    freq_cutoff: float,
    freq_scale_factor: float,
    alpha: float,
) -> tuple[float, float, float, np.ndarray]:
    _validate_qh_method(method)
    temp = require_positive_float("temperature", temperature)
    cutoff = require_non_negative_float("freq_cutoff", freq_cutoff)
    alpha_val = require_positive_float("alpha", alpha)
    return temp, cutoff, alpha_val, _positive_scaled_frequencies(frequencies, freq_scale_factor)


def vibrational_entropy(
    frequencies: np.ndarray,
    temperature: float,
    *,
    method: str = "rrho",
    freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
    freq_scale_factor: float = 1.0,
    alpha: float = GRIMME_DAMPING_ALPHA,
    average_moment_of_inertia: float = GRIMME_AVERAGE_MOMENT_OF_INERTIA,
) -> tuple[float, np.ndarray]:
    """Return ``(total_entropy, per_mode_entropies)`` in J/(mol·K)."""
    temp, cutoff, alpha_val, real_freqs = _prepare_qh_inputs(
        frequencies, temperature, method, freq_cutoff, freq_scale_factor, alpha
    )
    avg_moi = require_positive_float("average_moment_of_inertia", average_moment_of_inertia)

    if method == "truhlar":
        per_mode = _rrho_entropy_from_x(
            _thermal_factor_from_real(np.maximum(real_freqs, cutoff), temp)
        )
    else:
        per_mode = _rrho_entropy_from_x(_thermal_factor_from_real(real_freqs, temp))
        if method == "grimme":
            s_free_rot = calculate_free_rotor_entropy(
                real_freqs, temp, average_moment_of_inertia=avg_moi
            )
            damp = calculate_damping_function(real_freqs, cutoff, alpha_val)
            per_mode = per_mode * damp + (1.0 - damp) * s_free_rot
    return float(np.sum(per_mode)), per_mode


def vibrational_energy(
    frequencies: np.ndarray,
    temperature: float,
    *,
    method: str = "rrho",
    freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
    freq_scale_factor: float = 1.0,
    alpha: float = GRIMME_DAMPING_ALPHA,
) -> tuple[float, np.ndarray]:
    """Return ``(total_energy, per_mode_energies)`` in J/mol."""
    temp, cutoff, alpha_val, real_freqs = _prepare_qh_inputs(
        frequencies, temperature, method, freq_cutoff, freq_scale_factor, alpha
    )
    per_mode = _rrho_energy_from_x(_thermal_factor_from_real(real_freqs, temp), temp)
    if method == "grimme":
        damp = calculate_damping_function(real_freqs, cutoff, alpha_val)
        per_mode = per_mode * damp + (1.0 - damp) * 0.5 * GAS_CONSTANT * temp
    return float(np.sum(per_mode)), per_mode


def vibrational_heat_capacity(
    frequencies: np.ndarray,
    temperature: float,
    *,
    method: str = "rrho",
    freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
    freq_scale_factor: float = 1.0,
    alpha: float = GRIMME_DAMPING_ALPHA,
) -> tuple[float, np.ndarray]:
    """Return ``(total_cv, per_mode_cv)`` in J/(mol·K), matching ``dU_vib/dT``."""
    temp, cutoff, alpha_val, real_freqs = _prepare_qh_inputs(
        frequencies, temperature, method, freq_cutoff, freq_scale_factor, alpha
    )
    per_mode = GAS_CONSTANT * harmonic_heat_capacity_factor(
        _thermal_factor_from_real(real_freqs, temp)
    )
    if method == "grimme":
        damp = calculate_damping_function(real_freqs, cutoff, alpha_val)
        per_mode = per_mode * damp + (1.0 - damp) * 0.5 * GAS_CONSTANT
    return float(np.sum(per_mode)), per_mode


# ---------------------------------------------------------------------------
# Complete thermochemistry aggregator
# ---------------------------------------------------------------------------


def _to_ev(value_j_per_mol: float) -> float:
    """Convert J/mol (or J/(mol·K) for entropy) to eV-scale."""
    return value_j_per_mol * J_PER_MOL_TO_EV


def read_free_energy_correction(frequency_result: dict[str, Any] | None) -> float | None:
    """Return ``G − E`` (eV) from a frequency-analysis result, or ``None``."""
    if frequency_result is None:
        return None
    thermo = frequency_result.get("thermodynamic_properties", {})
    if not isinstance(thermo, dict):
        return None
    correction = thermo.get("free_energy_correction")
    if correction is None or not is_finite_number(correction):
        return None
    return float(correction)


class ThermodynamicProperties:
    """Calculate complete thermodynamic properties from vibrational frequencies.

    Gas-phase standard state defaults to 1 atm (``ATMOS_PA = 101325.0`` Pa,
    consistent with Gaussian, ORCA, GoodVibes, and ASE ``IdealGasThermo``).
    Pass ``pressure=100000.0`` (1 bar in Pa) for the IUPAC 1-bar convention.
    ``rotational_constants_ghz`` expects rotational constants in GHz.
    """

    def __init__(
        self,
        frequencies: np.ndarray,
        atoms: Atoms,
        temperature: float = STANDARD_TEMPERATURE_K,
        pressure: float = ATMOS_PA,
        method: str = "rrho",
        freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
        freq_scale_factor: float = 1.0,
        rotational_temperatures: np.ndarray | None = None,
        rotational_constants_ghz: np.ndarray | None = None,
        symmetry_number: int | None = None,
        point_group: str | None = None,
        symmetry_tolerance: float = DEFAULT_THERMO_SYMMETRY_TOLERANCE,
        linear: bool | None = None,
        multiplicity: int = 1,
        solvent: str = "none",
        concentration: float | None = None,
        use_free_volume: bool = False,
        include_translation: bool = True,
        include_rotation: bool = True,
    ) -> None:
        require_non_empty_molecular_atoms(atoms, "ThermodynamicProperties")
        temp = require_positive_float("temperature", temperature)
        press = require_positive_float("pressure", pressure)
        signed_frequencies = normalize_frequencies_cm1(frequencies)
        if not np.all(np.isfinite(signed_frequencies)):
            raise ValueError("Vibrational frequencies must be finite")
        self.n_imaginary_frequencies = int(np.sum(signed_frequencies < 0.0))
        if self.n_imaginary_frequencies > 0:
            logger.warning(
                "Excluding %d negative/imaginary frequency mode(s) (< 0 cm^-1) from thermochemistry.",
                self.n_imaginary_frequencies,
            )
        self.frequencies = signed_frequencies[signed_frequencies > 0.0]
        self.atoms = atoms
        self.temperature = temp
        self.include_translation = bool(include_translation)
        self.include_rotation = bool(include_rotation)

        self.method = _validate_qh_method(method)
        self.freq_cutoff = require_non_negative_float("freq_cutoff", freq_cutoff)
        self.freq_scale_factor = require_positive_float("freq_scale_factor", freq_scale_factor)
        self.multiplicity = require_positive_int("multiplicity", multiplicity)
        self.molecular_mass = float(np.sum(_require_valid_masses(atoms)))
        self.is_atom = len(atoms) == 1

        self.solvent = solvent
        self.use_free_volume = bool(use_free_volume)
        self.concentration, self.free_space_ml_per_l = _resolve_solvation(
            solvent, temp, press, concentration, self.use_free_volume
        )
        self.symmetry_number, self.point_group = resolve_symmetry(
            symmetry_number=symmetry_number,
            point_group=point_group,
            atoms=atoms if self.include_rotation else None,
            symmetry_tolerance=symmetry_tolerance,
            warn_on_assumptions=self.include_rotation,
        )
        effective_linear = (
            True if (linear is None and self.point_group in {"Cinfv", "Dinfh"}) else linear
        )
        self.linear = (
            is_linear_molecule(atoms, list(range(len(atoms))))
            if effective_linear is None
            else bool(effective_linear)
        )
        if rotational_temperatures is not None and rotational_constants_ghz is not None:
            raise ValueError(
                "Specify at most one of rotational_temperatures and rotational_constants_ghz"
            )
        if not self.include_rotation:
            self.rotational_temperatures = np.zeros(0, dtype=np.float64)
        elif rotational_temperatures is not None:
            self.rotational_temperatures = _require_non_negative_array(
                "rotational_temperatures", rotational_temperatures
            )
        elif rotational_constants_ghz is not None:
            constants = _require_non_negative_array(
                "rotational_constants_ghz", rotational_constants_ghz
            )
            self.rotational_temperatures = np.asarray(
                HC_OVER_KB * constants * GHZ_TO_CM1, dtype=np.float64
            )
        else:
            self.rotational_temperatures = rotational_temperatures_from_atoms(atoms, self.linear)

    def heat_capacity_vibrational(self) -> float:
        """Calculate vibrational heat capacity in eV/K (consistent with the active qRRHO method)."""
        cv_j_per_mol_k, _ = vibrational_heat_capacity(
            self.frequencies,
            self.temperature,
            method=self.method,
            freq_cutoff=self.freq_cutoff,
            freq_scale_factor=self.freq_scale_factor,
        )
        return _to_ev(cv_j_per_mol_k)

    def calculate_complete_thermodynamics(self, energy: float | None = None) -> dict[str, Any]:
        """Calculate complete thermodynamic properties (energies in eV, entropies in eV/K)."""
        if energy is None:
            calc = self.atoms.calc
            if calc is None:
                raise ValueError(
                    "Electronic energy is required for thermochemistry; "
                    "pass energy=... or attach a calculator that provides energy."
                )
            if not callable(getattr(calc, "get_potential_energy", None)):
                raise ValueError(
                    "Calculator does not provide an electronic energy for thermochemistry."
                )
            raw_energy = self.atoms.get_potential_energy()
            if raw_energy is None:
                raise ValueError("Calculator returned no electronic energy for thermochemistry.")
            energy = float(raw_energy)
            if not np.isfinite(energy):
                raise ValueError(f"Electronic energy must be finite, got {energy!r}")
        else:
            if not is_finite_number(energy):
                raise ValueError(f"energy must be a finite number, got {energy!r}")
            energy = float(energy)

        zpe_harmonic = self.calculate_zero_point_energy()
        zpe_harmonic_j = zpe_harmonic / J_PER_MOL_TO_EV

        u_vib, _ = vibrational_energy(
            self.frequencies,
            self.temperature,
            method=self.method,
            freq_cutoff=self.freq_cutoff,
            freq_scale_factor=self.freq_scale_factor,
        )
        s_vib_actual, _ = vibrational_entropy(
            self.frequencies,
            self.temperature,
            method=self.method,
            freq_cutoff=self.freq_cutoff,
            freq_scale_factor=self.freq_scale_factor,
        )

        # For Grimme/Head-Gordon, total U_vib is damped directly toward 0.5 RT so ZPE is folded
        # into enthalpy_vib (zpe = 0.0); for RRHO and Truhlar, split harmonic ZPE into zpe.
        if self.method == "grimme":
            enthalpy_vib, zpe = u_vib, 0.0
        else:
            enthalpy_vib, zpe = u_vib - zpe_harmonic_j, zpe_harmonic

        pv_term = (
            GAS_CONSTANT * self.temperature
            if (self.include_translation and self.solvent == "none")
            else 0.0
        )
        enthalpy_trans = (
            calculate_translational_energy(self.temperature) + pv_term
            if self.include_translation
            else 0.0
        )
        enthalpy_rot = (
            calculate_rotational_energy(
                self.temperature,
                self.linear,
                self.is_atom,
                rotational_temperatures=self.rotational_temperatures,
            )
            if self.include_rotation
            else 0.0
        )
        entropy_trans = (
            calculate_translational_entropy(
                self.molecular_mass,
                self.temperature,
                self.concentration,
                self.free_space_ml_per_l,
            )
            if self.include_translation
            else 0.0
        )
        entropy_rot = (
            calculate_rotational_entropy(
                self.rotational_temperatures,
                self.symmetry_number,
                self.temperature,
                self.linear,
                self.is_atom,
            )
            if self.include_rotation
            else 0.0
        )
        entropy_elec = calculate_electronic_entropy(self.multiplicity)

        h_corr = _to_ev(enthalpy_trans + enthalpy_rot + u_vib)
        entropy_total = _to_ev(entropy_trans + entropy_rot + s_vib_actual + entropy_elec)
        g_corr = h_corr - self.temperature * entropy_total
        enthalpy_total = energy + h_corr
        gibbs_free_energy = energy + g_corr

        h_trans, h_rot, h_vib, pv_ev = (
            _to_ev(enthalpy_trans),
            _to_ev(enthalpy_rot),
            _to_ev(enthalpy_vib),
            _to_ev(pv_term),
        )
        s_trans, s_rot, s_vib, s_elec = (
            _to_ev(entropy_trans),
            _to_ev(entropy_rot),
            _to_ev(s_vib_actual),
            _to_ev(entropy_elec),
        )

        return {
            "energy": energy,
            "zpe": zpe,
            "pv_term": pv_ev,
            "enthalpy_trans": h_trans,
            "enthalpy_rot": h_rot,
            "enthalpy_vib": h_vib,
            "enthalpy_total": enthalpy_total,
            "entropy_trans": s_trans,
            "entropy_rot": s_rot,
            "entropy_vib": s_vib,
            "entropy_elec": s_elec,
            "entropy_total": entropy_total,
            "gibbs_free_energy": gibbs_free_energy,
            "free_energy_correction": g_corr,
            "temperature": self.temperature,
            "method": self.method,
            "freq_cutoff": self.freq_cutoff,
            "freq_scale_factor": self.freq_scale_factor,
            "symmetry_number": self.symmetry_number,
            "point_group": self.point_group,
            "solvent": self.solvent,
            "use_free_volume": self.use_free_volume,
            "free_space_ml_per_l": self.free_space_ml_per_l,
            "concentration": self.concentration,
            "n_imaginary_frequencies": self.n_imaginary_frequencies,
            "contributions": {
                "translational": {"enthalpy": h_trans, "entropy": s_trans},
                "rotational": {"enthalpy": h_rot, "entropy": s_rot},
                "vibrational": {"enthalpy": h_vib, "entropy": s_vib},
                "electronic": {"enthalpy": 0.0, "entropy": s_elec},
                "zero_point": zpe,
            },
        }

    def calculate_zero_point_energy(self) -> float:
        """Calculate scaled harmonic zero-point energy in eV."""
        return harmonic_zero_point_energy_ev(self.frequencies * self.freq_scale_factor)

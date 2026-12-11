"""Quasi-harmonic corrections for low-frequency vibrational modes.

This module implements Grimme's and Truhlar's methods for correcting
harmonic oscillator entropies and energies for low-frequency modes that
behave more like free rotors at typical reaction temperatures.
"""

from __future__ import annotations

import math

import numpy as np

from famex.analysis.physics_constants import (
    AVOGADRO_CONSTANT,
    BOLTZMANN_CONSTANT,
    DEFAULT_FREQ_CUTOFF,
    GAS_CONSTANT,
    HC_OVER_KB,
    J_PER_MOL_TO_EV,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    filter_positive_frequencies,
    normalize_frequencies_cm1,
)

__all__ = [
    "QuasiHarmonicHandler",
    "calculate_damping_function",
    "calculate_rrho_entropy",
    "calculate_rrho_energy",
    "calculate_free_rotor_entropy",
    "calculate_qRRHO_entropy",
    "harmonic_heat_capacity_factor",
    "harmonic_zero_point_energy_ev",
    "vibrational_thermal_factor",
]

# Above this reduced frequency, exp(x) overflows and the thermal terms vanish.
_X_STABLE = 40.0


def _require_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
    return float(value)


def _require_positive_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def calculate_damping_function(
    frequencies: np.ndarray, freq_cutoff: float, alpha: float = 4
) -> np.ndarray:
    """Calculate damping function for interpolating RRHO and free rotor entropies.

    Damping function d = 1 / (1 + (freq_cutoff / freq)^alpha)
    - d ≈ 1 for high frequencies (RRHO behavior)
    - d ≈ 0 for low frequencies (free rotor behavior)

    Parameters
    ----------
    frequencies : np.ndarray
        Vibrational frequencies in cm⁻¹
    freq_cutoff : float
        Cutoff frequency in cm⁻¹
    alpha : float
        Damping parameter (default: 4)

    Returns
    -------
    np.ndarray
        Damping factors (0 to 1)
    """
    cutoff = _require_non_negative_float("freq_cutoff", freq_cutoff)
    alpha_val = _require_positive_float("alpha", alpha)
    signed_freqs = np.atleast_1d(normalize_frequencies_cm1(frequencies))
    if cutoff == 0.0:
        return np.ones(signed_freqs.shape, dtype=np.float64)

    damp = np.zeros(signed_freqs.shape, dtype=np.float64)
    positive = signed_freqs > 0.0
    if np.any(positive):
        log_ratio = alpha_val * (math.log(cutoff) - np.log(signed_freqs[positive]))
        clipped = np.clip(log_ratio, -700.0, 700.0)
        damp[positive] = 1.0 / (1.0 + np.exp(clipped))
    return damp


def _as_frequency_array(frequencies: np.ndarray) -> np.ndarray:
    return np.atleast_1d(normalize_frequencies_cm1(frequencies))


def _scale_frequencies(frequencies: np.ndarray, freq_scale_factor: float = 1.0) -> np.ndarray:
    scale = _require_positive_float("freq_scale_factor", freq_scale_factor)
    return _as_frequency_array(frequencies) * scale


def vibrational_thermal_factor(frequencies_cm1: np.ndarray, temperature: float) -> np.ndarray:
    """Return x = hν/kT for frequencies in cm^-1."""
    temp = _require_positive_float("temperature", temperature)
    return HC_OVER_KB * _as_frequency_array(frequencies_cm1) / temp


def _rrho_entropy_from_x(x: np.ndarray) -> np.ndarray:
    """RRHO entropy in J/(mol·K). Non-positive and high-frequency limits are 0."""
    entropy = np.zeros(x.shape, dtype=np.float64)
    stable = (x > 0.0) & (x < _X_STABLE)
    if np.any(stable):
        xs = x[stable]
        entropy[stable] = GAS_CONSTANT * (xs / np.expm1(xs) - np.log(-np.expm1(-xs)))
    return entropy


def _rrho_energy_from_x(x: np.ndarray, temperature: float) -> np.ndarray:
    """RRHO energy in J/mol, including the zero-point term. Non-positive modes return 0."""
    energy = np.zeros(x.shape, dtype=np.float64)
    positive = x > 0.0
    if np.any(positive):
        xp = x[positive]
        thermal = np.zeros(xp.shape, dtype=np.float64)
        stable = xp < _X_STABLE
        if np.any(stable):
            thermal[stable] = xp[stable] / np.expm1(xp[stable])
        energy[positive] = GAS_CONSTANT * temperature * (0.5 * xp + thermal)
    return energy


def harmonic_heat_capacity_factor(x: np.ndarray) -> np.ndarray:
    """Return x² e^x / (e^x − 1)². Non-positive and high-frequency limits are 0."""
    values = np.asarray(x, dtype=np.float64)
    factor = np.zeros_like(values)
    stable = (values > 0.0) & (values < _X_STABLE)
    if np.any(stable):
        xs = values[stable]
        factor[stable] = xs**2 * np.exp(xs) / np.expm1(xs) ** 2
    return factor


def harmonic_zero_point_energy_ev(frequencies_cm1: np.ndarray) -> float:
    """Harmonic zero-point energy in eV from positive vibrational frequencies."""
    freqs = filter_positive_frequencies(frequencies_cm1)
    zpe_j_per_mol = (
        0.5 * PLANCK_CONSTANT * float(np.sum(freqs)) * SPEED_OF_LIGHT * AVOGADRO_CONSTANT
    )
    return float(zpe_j_per_mol * J_PER_MOL_TO_EV)


def calculate_rrho_entropy(
    frequencies: np.ndarray,
    temperature: float,
    freq_scale_factor: float = 1.0,
) -> np.ndarray:
    """Calculate rigid rotor harmonic oscillator (RRHO) entropy per mode.

    Sv = R [hv/(kT(e^(hv/kT)-1)) - ln(1-e^(-hv/kT))]

    Parameters
    ----------
    frequencies : np.ndarray
        Vibrational frequencies in cm⁻¹
    temperature : float
        Temperature in Kelvin
    freq_scale_factor : float
        Frequency scaling factor (default: 1.0)

    Returns
    -------
    np.ndarray
        RRHO entropy in J/(mol·K) for each mode
    """
    scaled = _scale_frequencies(frequencies, freq_scale_factor)
    return _rrho_entropy_from_x(vibrational_thermal_factor(scaled, temperature))


def calculate_rrho_energy(
    frequencies: np.ndarray,
    temperature: float,
    freq_scale_factor: float = 1.0,
) -> np.ndarray:
    """Calculate rigid rotor harmonic oscillator (RRHO) energy per mode.

    Evib = RT [0.5 x + x / (e^x - 1)], where x = hν / (kT)

    Parameters
    ----------
    frequencies : np.ndarray
        Vibrational frequencies in cm⁻¹
    temperature : float
        Temperature in Kelvin
    freq_scale_factor : float
        Frequency scaling factor (default: 1.0)

    Returns
    -------
    np.ndarray
        RRHO energy in J/mol for each mode
    """
    scaled = _scale_frequencies(frequencies, freq_scale_factor)
    return _rrho_energy_from_x(vibrational_thermal_factor(scaled, temperature), temperature)


def calculate_free_rotor_entropy(
    frequencies: np.ndarray,
    temperature: float,
    freq_scale_factor: float = 1.0,
    average_moment_of_inertia: float = 1.0e-44,
) -> np.ndarray:
    """Calculate free rotor entropy per mode.

    Sr = R [1/2 + 1/2 ln(8π³μ'kT/h²)]
    where μ' is the reduced mass μb/(μ+b) with b the average moment of inertia

    Parameters
    ----------
    frequencies : np.ndarray
        Vibrational frequencies in cm⁻¹
    temperature : float
        Temperature in Kelvin
    freq_scale_factor : float
        Frequency scaling factor (default: 1.0)
    average_moment_of_inertia : float
        Average moment of inertia in kg·m² (default: 1e-44 from Grimme)

    Returns
    -------
    np.ndarray
        Free rotor entropy in J/(mol·K) for each mode
    """
    temp = _require_positive_float("temperature", temperature)
    avg_moi = _require_positive_float("average_moment_of_inertia", average_moment_of_inertia)
    frequencies_scaled = _scale_frequencies(frequencies, freq_scale_factor)
    entropy = np.zeros(frequencies_scaled.shape, dtype=np.float64)
    positive = frequencies_scaled > 0.0
    if np.any(positive):
        fp = frequencies_scaled[positive]
        mu = PLANCK_CONSTANT / (8 * math.pi**2 * fp * SPEED_OF_LIGHT)
        mu_primed = mu * avg_moi / (mu + avg_moi)
        factor = 8 * math.pi**3 * mu_primed * BOLTZMANN_CONSTANT * temp / PLANCK_CONSTANT**2
        entropy[positive] = (0.5 + np.log(np.sqrt(factor))) * GAS_CONSTANT
    return entropy


def calculate_qRRHO_entropy(  # noqa: N802
    frequencies: np.ndarray,
    temperature: float,
    freq_cutoff: float,
    freq_scale_factor: float = 1.0,
) -> np.ndarray:
    """Calculate Truhlar's quasi-RRHO entropy.

    For frequencies > freq_cutoff: use RRHO entropy
    For frequencies ≤ freq_cutoff: use quasi-RRHO entropy with freq_cutoff

    Parameters
    ----------
    frequencies : np.ndarray
        Vibrational frequencies in cm⁻¹
    temperature : float
        Temperature in Kelvin
    freq_cutoff : float
        Cutoff frequency in cm⁻¹
    freq_scale_factor : float
        Frequency scaling factor (default: 1.0)

    Returns
    -------
    np.ndarray
        Quasi-RRHO entropy in J/(mol·K) for each mode
    """
    cutoff = _require_non_negative_float("freq_cutoff", freq_cutoff)
    scaled = _scale_frequencies(frequencies, freq_scale_factor)
    entropy_full = _rrho_entropy_from_x(vibrational_thermal_factor(scaled, temperature))
    if cutoff == 0.0:
        return entropy_full
    x_cutoff = np.array([HC_OVER_KB * cutoff / float(temperature)], dtype=np.float64)
    entropy_cutoff = float(_rrho_entropy_from_x(x_cutoff)[0])
    return np.where(
        scaled <= 0.0,
        0.0,
        np.where(scaled > cutoff, entropy_full, entropy_cutoff),
    )


class QuasiHarmonicHandler:
    """Handles quasi-harmonic corrections for vibrational thermodynamics."""

    def __init__(
        self,
        method: str = "rrho",
        freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
        freq_scale_factor: float = 1.0,
        alpha: float = 4.0,
        average_moment_of_inertia: float = 1.0e-44,
    ):
        """Initialize quasi-harmonic handler.

        Parameters
        ----------
        method : str
            Method to use: 'rrho', 'grimme', or 'truhlar'
        freq_cutoff : float
            Cutoff frequency in cm⁻¹ for low-frequency corrections
        freq_scale_factor : float
            Frequency scaling factor (default: 1.0)
        alpha : float
            Damping parameter for Grimme method (default: 4.0)
        average_moment_of_inertia : float
            Average moment of inertia for free rotor calculations (default: 1e-44)
        """
        if method not in ["rrho", "grimme", "truhlar"]:
            msg = f"Unknown method: {method}. Must be 'rrho', 'grimme', or 'truhlar'"
            raise ValueError(msg)
        self.method = method
        self.freq_cutoff = _require_non_negative_float("freq_cutoff", freq_cutoff)
        self.freq_scale_factor = _require_positive_float("freq_scale_factor", freq_scale_factor)
        self.alpha = _require_positive_float("alpha", alpha)
        self.average_moment_of_inertia = _require_positive_float(
            "average_moment_of_inertia", average_moment_of_inertia
        )

    def _positive_scaled_frequencies(self, frequencies: np.ndarray) -> np.ndarray:
        return _scale_frequencies(filter_positive_frequencies(frequencies), self.freq_scale_factor)

    def vibrational_entropy(
        self,
        frequencies: np.ndarray,
        temperature: float,
    ) -> tuple[float, np.ndarray]:
        """Calculate vibrational entropy with quasi-harmonic corrections.

        Parameters
        ----------
        frequencies : np.ndarray
            Vibrational frequencies in cm⁻¹
        temperature : float
            Temperature in Kelvin

        Returns
        -------
        tuple[float, np.ndarray]
            Total entropy and per-mode entropies in J/(mol·K)
        """
        real_freqs = self._positive_scaled_frequencies(frequencies)

        if self.method == "grimme":
            s_rrho = calculate_rrho_entropy(real_freqs, temperature)
            s_free_rot = calculate_free_rotor_entropy(
                real_freqs,
                temperature,
                average_moment_of_inertia=self.average_moment_of_inertia,
            )
            damp = calculate_damping_function(real_freqs, self.freq_cutoff, self.alpha)
            per_mode_entropy = s_rrho * damp + (1 - damp) * s_free_rot
        elif self.method == "truhlar":
            per_mode_entropy = calculate_qRRHO_entropy(real_freqs, temperature, self.freq_cutoff)
        else:
            per_mode_entropy = calculate_rrho_entropy(real_freqs, temperature)

        return float(np.sum(per_mode_entropy)), per_mode_entropy

    def vibrational_energy(
        self,
        frequencies: np.ndarray,
        temperature: float,
    ) -> tuple[float, np.ndarray]:
        """Calculate vibrational energy with quasi-harmonic corrections.

        Parameters
        ----------
        frequencies : np.ndarray
            Vibrational frequencies in cm⁻¹
        temperature : float
            Temperature in Kelvin

        Returns
        -------
        tuple[float, np.ndarray]
            Total energy and per-mode energies in J/mol
        """
        real_freqs = self._positive_scaled_frequencies(frequencies)
        per_mode_energy = calculate_rrho_energy(real_freqs, temperature)
        if self.method == "grimme":
            damp = calculate_damping_function(real_freqs, self.freq_cutoff, self.alpha)
            per_mode_energy = per_mode_energy * damp + (1 - damp) * 0.5 * GAS_CONSTANT * temperature
        return float(np.sum(per_mode_energy)), per_mode_energy

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"QuasiHarmonicHandler(method='{self.method}', freq_cutoff={self.freq_cutoff:.1f} cm⁻¹)"
        )

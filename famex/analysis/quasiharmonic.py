"""Quasi-harmonic (RRHO, Grimme, Truhlar) corrections for vibrational thermochemistry."""

from __future__ import annotations

import math

import numpy as np
from ase import units

from famex.analysis.physics_constants import (
    BOLTZMANN_CONSTANT,
    DEFAULT_FREQ_CUTOFF,
    GAS_CONSTANT,
    GRIMME_AVERAGE_MOMENT_OF_INERTIA,
    GRIMME_DAMPING_ALPHA,
    HC_OVER_KB,
    PLANCK_CONSTANT,
    QUASIHARMONIC_EXP_CUTOFF,
    QUASIHARMONIC_LOG_CLIP,
    SPEED_OF_LIGHT,
    filter_positive_frequencies,
    normalize_frequencies_cm1,
)
from famex.utils.validation import require_non_negative_float, require_positive_float

__all__ = [
    "QuasiHarmonicHandler",
    "calculate_damping_function",
    "calculate_free_rotor_entropy",
    "calculate_qRRHO_entropy",
    "calculate_rrho_energy",
    "calculate_rrho_entropy",
    "harmonic_heat_capacity_factor",
    "harmonic_zero_point_energy_ev",
]


def _nan_preserving_zeros(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.where(np.isnan(values), np.nan, 0.0), dtype=np.float64)


def _as_frequency_array(frequencies: np.ndarray) -> np.ndarray:
    return np.atleast_1d(normalize_frequencies_cm1(frequencies))


def _scale_frequencies(frequencies: np.ndarray, freq_scale_factor: float = 1.0) -> np.ndarray:
    scale = require_positive_float("freq_scale_factor", freq_scale_factor)
    return np.asarray(_as_frequency_array(frequencies) * scale, dtype=np.float64)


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


def calculate_rrho_entropy(
    frequencies: np.ndarray,
    temperature: float,
    freq_scale_factor: float = 1.0,
) -> np.ndarray:
    """Calculate RRHO vibrational entropy per mode in J/(mol·K)."""
    scaled = _scale_frequencies(frequencies, freq_scale_factor)
    return _rrho_entropy_from_x(_thermal_factor_from_real(scaled, temperature))


def calculate_rrho_energy(
    frequencies: np.ndarray,
    temperature: float,
    freq_scale_factor: float = 1.0,
) -> np.ndarray:
    """Calculate RRHO vibrational energy (including ZPE) per mode in J/mol."""
    scaled = _scale_frequencies(frequencies, freq_scale_factor)
    return _rrho_energy_from_x(_thermal_factor_from_real(scaled, temperature), temperature)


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
        entropy[positive] = (0.5 + np.log(np.sqrt(factor))) * GAS_CONSTANT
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


class QuasiHarmonicHandler:
    """Handles RRHO, Grimme, and Truhlar quasi-harmonic vibrational thermodynamics."""

    def __init__(
        self,
        method: str = "rrho",
        freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
        freq_scale_factor: float = 1.0,
        alpha: float = GRIMME_DAMPING_ALPHA,
        average_moment_of_inertia: float = GRIMME_AVERAGE_MOMENT_OF_INERTIA,
    ) -> None:
        if method not in {"rrho", "grimme", "truhlar"}:
            raise ValueError(f"Unknown method: {method}. Must be 'rrho', 'grimme', or 'truhlar'")
        self.method = method
        self.freq_cutoff = require_non_negative_float("freq_cutoff", freq_cutoff)
        self.freq_scale_factor = require_positive_float("freq_scale_factor", freq_scale_factor)
        self.alpha = require_positive_float("alpha", alpha)
        self.average_moment_of_inertia = require_positive_float(
            "average_moment_of_inertia", average_moment_of_inertia
        )

    def _positive_scaled_frequencies(self, frequencies: np.ndarray) -> np.ndarray:
        return np.asarray(
            filter_positive_frequencies(frequencies) * self.freq_scale_factor, dtype=np.float64
        )

    def vibrational_entropy(
        self, frequencies: np.ndarray, temperature: float
    ) -> tuple[float, np.ndarray]:
        """Return ``(total_entropy, per_mode_entropies)`` in J/(mol·K)."""
        temp = require_positive_float("temperature", temperature)
        real_freqs = self._positive_scaled_frequencies(frequencies)

        if self.method == "truhlar":
            per_mode = calculate_qRRHO_entropy(real_freqs, temp, self.freq_cutoff)
        else:
            per_mode = _rrho_entropy_from_x(_thermal_factor_from_real(real_freqs, temp))
            if self.method == "grimme":
                s_free_rot = calculate_free_rotor_entropy(
                    real_freqs,
                    temp,
                    average_moment_of_inertia=self.average_moment_of_inertia,
                )
                damp = calculate_damping_function(real_freqs, self.freq_cutoff, self.alpha)
                per_mode = per_mode * damp + (1.0 - damp) * s_free_rot

        return float(np.sum(per_mode)), per_mode

    def vibrational_energy(
        self, frequencies: np.ndarray, temperature: float
    ) -> tuple[float, np.ndarray]:
        """Return ``(total_energy, per_mode_energies)`` in J/mol."""
        temp = require_positive_float("temperature", temperature)
        real_freqs = self._positive_scaled_frequencies(frequencies)
        per_mode = _rrho_energy_from_x(_thermal_factor_from_real(real_freqs, temp), temp)
        if self.method == "grimme":
            damp = calculate_damping_function(real_freqs, self.freq_cutoff, self.alpha)
            per_mode = per_mode * damp + (1.0 - damp) * 0.5 * GAS_CONSTANT * temp
        return float(np.sum(per_mode)), per_mode

    def vibrational_heat_capacity(
        self, frequencies: np.ndarray, temperature: float
    ) -> tuple[float, np.ndarray]:
        """Return ``(total_cv, per_mode_cv)`` in J/(mol·K), matching ``dU_vib/dT``."""
        temp = require_positive_float("temperature", temperature)
        real_freqs = self._positive_scaled_frequencies(frequencies)
        per_mode = GAS_CONSTANT * harmonic_heat_capacity_factor(
            _thermal_factor_from_real(real_freqs, temp)
        )
        if self.method == "grimme":
            damp = calculate_damping_function(real_freqs, self.freq_cutoff, self.alpha)
            per_mode = per_mode * damp + (1.0 - damp) * 0.5 * GAS_CONSTANT
        return float(np.sum(per_mode)), per_mode

    def __repr__(self) -> str:
        return (
            f"QuasiHarmonicHandler(method='{self.method}', freq_cutoff={self.freq_cutoff:.1f} cm⁻¹)"
        )

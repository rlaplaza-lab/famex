"""Thermodynamic property calculations from vibrational frequencies.

This module provides the ThermodynamicProperties class for calculating
complete thermodynamic properties including vibrational, translational,
rotational, and electronic contributions with quasi-harmonic corrections.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms, units

from famex.analysis.physics_constants import (
    ATMOS_PA,
    DEFAULT_FREQ_CUTOFF,
    GAS_CONSTANT,
    J_PER_MOL_TO_EV,
    STANDARD_TEMPERATURE_K,
    filter_positive_frequencies,
)
from famex.analysis.quasiharmonic import (
    QuasiHarmonicHandler,
    harmonic_heat_capacity_factor,
    harmonic_zero_point_energy_ev,
    vibrational_thermal_factor,
)
from famex.analysis.solvation import SolvationHandler
from famex.analysis.statistical_thermo import StatisticalThermodynamics
from famex.analysis.symmetry import SymmetryHandler

__all__ = ["ThermodynamicProperties", "read_free_energy_correction"]


def _to_ev(value_j_per_mol: float) -> float:
    """Convert J/mol (or J/(mol·K) for entropy) to eV-scale."""
    return value_j_per_mol * J_PER_MOL_TO_EV


def read_free_energy_correction(
    frequency_result: dict[str, Any] | None,
) -> float | None:
    """Return ``G − E`` (eV) from a frequency-analysis result, or ``None``."""
    if frequency_result is None:
        return None
    thermo = frequency_result.get("thermodynamic_properties", {})
    if not isinstance(thermo, dict):
        return None
    correction = thermo.get("free_energy_correction")
    if isinstance(correction, bool) or not isinstance(
        correction, (int, float, np.integer, np.floating)
    ):
        return None
    val = float(correction)
    if not np.isfinite(val):
        return None
    return val


class ThermodynamicProperties:
    """Calculate complete thermodynamic properties from vibrational frequencies.

    This class integrates vibrational, translational, rotational, and electronic
    contributions with support for quasi-harmonic corrections, solvation effects,
    and symmetry corrections.

    Parameters
    ----------
    frequencies : np.ndarray
        Vibrational frequencies in cm⁻¹. Imaginary (negative) and zero modes are
        dropped.
    atoms : Atoms
        Structure, used for masses, rotational constants and symmetry.
    temperature : float, default 298.15
        Temperature in K.
    pressure : float, default ATMOS_PA
        Pressure in Pa.
    method : {"rrho", "grimme", "truhlar"}, default "rrho"
        Treatment of low-frequency vibrations.
    freq_cutoff : float, default 100.0
        Cutoff in cm⁻¹ for the quasi-harmonic corrections.
    freq_scale_factor : float, default 1.0
        Factor applied to the frequencies.
    rotational_temperatures : np.ndarray, optional
        Rotational temperatures in K; computed from ``atoms`` when omitted.
    rotational_constants : np.ndarray, optional
        Rotational constants in GHz.
    symmetry_number : int, optional
        Rotational symmetry number; detected from the geometry when omitted.
    point_group : str, optional
        Point group used to look up the symmetry number.
    linear : bool, optional
        Whether the molecule is linear; detected when omitted.
    multiplicity : int, default 1
        Spin multiplicity 2S+1.
    solvent : str, default "none"
        Solvent name; "none" means gas phase.
    concentration : float, optional
        Concentration in mol/L. When omitted, the ideal-gas value at
        ``pressure`` is used in the gas phase and 1 mol/L in solution.

    """

    def __init__(
        self,
        frequencies: np.ndarray,
        atoms: Atoms,
        temperature: float = STANDARD_TEMPERATURE_K,
        pressure: float = ATMOS_PA,
        # Quasi-harmonic parameters
        method: str = "rrho",
        freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
        freq_scale_factor: float = 1.0,
        # Statistical thermodynamics parameters
        rotational_temperatures: np.ndarray | None = None,
        rotational_constants: np.ndarray | None = None,
        symmetry_number: int | None = None,
        point_group: str | None = None,
        linear: bool | None = None,
        multiplicity: int = 1,
        # Solvation parameters
        solvent: str = "none",
        concentration: float | None = None,
    ) -> None:
        if len(atoms) == 0:
            raise ValueError("Atoms object must contain at least one atom")
        if isinstance(temperature, bool) or not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
        if isinstance(pressure, bool) or not np.isfinite(pressure) or pressure <= 0.0:
            raise ValueError(f"pressure must be positive and finite, got {pressure!r}")
        self.frequencies = filter_positive_frequencies(frequencies)
        self.atoms = atoms
        self.temperature = float(temperature)

        self.qh_handler = QuasiHarmonicHandler(method, freq_cutoff, freq_scale_factor)
        self.solvation_handler = SolvationHandler(
            solvent,
            concentration=concentration,
            temperature=self.temperature,
            pressure=float(pressure),
        )
        self.symmetry_handler = SymmetryHandler(
            symmetry_number=symmetry_number,
            point_group=point_group,
            atoms=atoms,
        )
        effective_linear = linear
        if effective_linear is None and self.symmetry_handler.point_group in {"Cinfv", "Dinfh"}:
            effective_linear = True
        self.stat_thermo = StatisticalThermodynamics(
            atoms,
            rotational_temperatures,
            rotational_constants,
            self.symmetry_handler.symmetry_number,
            effective_linear,
            multiplicity,
        )

    def _scaled_frequencies(self) -> np.ndarray:
        return self.frequencies * self.qh_handler.freq_scale_factor

    def heat_capacity_vibrational(self) -> float:
        """Calculate harmonic vibrational heat capacity in eV/K."""
        frequencies = self._scaled_frequencies()
        thermal_factor = vibrational_thermal_factor(frequencies, self.temperature)
        return float(np.sum(units.kB * harmonic_heat_capacity_factor(thermal_factor)))

    def calculate_complete_thermodynamics(
        self,
        energy: float | None = None,
    ) -> dict[str, Any]:
        """Calculate complete thermodynamic properties.

        Parameters
        ----------
        energy : float, optional
            Electronic energy in eV; taken from the attached calculator when
            omitted (raises ``ValueError`` if no calculator providing energy is
            attached).

        Returns
        -------
        dict[str, Any]
            Energies in eV and entropies in eV/K:

            - ``energy``: Electronic energy
            - ``zpe``: Zero-point energy (0 for ``grimme``, where it is part of
              ``enthalpy_vib``)
            - ``enthalpy_trans``, ``enthalpy_rot``, ``enthalpy_vib``: Thermal
              enthalpy contributions
            - ``enthalpy_total``: Total enthalpy H
            - ``entropy_trans``, ``entropy_rot``, ``entropy_vib``,
              ``entropy_elec``: Entropy contributions
            - ``entropy_total``: Total entropy S
            - ``gibbs_free_energy``: G = H − T·S
            - ``free_energy_correction``: G − ``energy``
            - ``temperature``, ``method``, ``freq_cutoff``, ``freq_scale_factor``,
              ``symmetry_number``, ``point_group``, ``concentration``: Settings used
            - ``contributions``: The same terms grouped by translational,
              rotational, vibrational and electronic parts

        """
        if energy is None:
            calc = getattr(self.atoms, "calc", None)
            if calc is None:
                raise ValueError(
                    "Electronic energy is required for thermochemistry; "
                    "pass energy=... or attach a calculator that provides energy."
                )
            if hasattr(calc, "get_potential_energy"):
                energy = self.atoms.get_potential_energy()
            elif hasattr(calc, "results") and "energy" in calc.results:
                calc_atoms = getattr(calc, "atoms", None)
                if calc_atoms is not None and (
                    len(calc_atoms) != len(self.atoms)
                    or not np.array_equal(calc_atoms.numbers, self.atoms.numbers)
                    or not np.allclose(calc_atoms.positions, self.atoms.positions)
                ):
                    raise ValueError(
                        "Calculator cached results belong to a different geometry; "
                        "pass energy=... explicitly or use a calculator with get_potential_energy()."
                    )
                energy = calc.results["energy"]
            else:
                raise ValueError(
                    "Calculator does not provide an electronic energy for thermochemistry."
                )
            if energy is None:
                raise ValueError("Calculator returned no electronic energy for thermochemistry.")
            energy = float(energy)
        else:
            if isinstance(energy, bool) or not np.isfinite(energy):
                raise ValueError(f"energy must be a finite number, got {energy!r}")
            energy = float(energy)
        if not np.isfinite(energy):
            raise ValueError(f"Electronic energy must be finite, got {energy!r}")

        energy_J_per_mol = energy / J_PER_MOL_TO_EV
        zpe_harmonic = self.calculate_zero_point_energy()
        zpe_harmonic_j = zpe_harmonic / J_PER_MOL_TO_EV

        u_vib, _ = self.qh_handler.vibrational_energy(self.frequencies, self.temperature)
        s_vib_actual, _ = self.qh_handler.vibrational_entropy(self.frequencies, self.temperature)

        # U_vib already includes the model's ZPE; do not add harmonic ZPE again.
        # RRHO/Truhlar: report thermal vib separately so zpe + enthalpy_vib == U_vib.
        # Grimme: U_vib is the full contribution (ZPE folded into the handler energy).
        if self.qh_handler.method == "grimme":
            enthalpy_vib = u_vib
            zpe = 0.0
        else:
            enthalpy_vib = u_vib - zpe_harmonic_j
            zpe = zpe_harmonic

        enthalpy_trans = self.stat_thermo.translational_energy(self.temperature)
        enthalpy_rot = self.stat_thermo.rotational_energy(self.temperature)

        entropy_trans = self.stat_thermo.translational_entropy(
            self.temperature,
            self.solvation_handler.concentration,
            self.solvation_handler.free_space_ml_per_l,
        )
        entropy_rot = self.stat_thermo.rotational_entropy(self.temperature)
        entropy_elec = self.stat_thermo.electronic_entropy()

        H_total_J_per_mol = (
            energy_J_per_mol
            + enthalpy_trans
            + enthalpy_rot
            + u_vib
            + GAS_CONSTANT * self.temperature
        )

        S_total_J_per_K = entropy_trans + entropy_rot + s_vib_actual + entropy_elec

        enthalpy_total = _to_ev(H_total_J_per_mol)
        entropy_total = _to_ev(S_total_J_per_K)
        gibbs_free_energy = enthalpy_total - self.temperature * entropy_total
        free_energy_correction = gibbs_free_energy - energy

        h_trans = _to_ev(enthalpy_trans)
        h_rot = _to_ev(enthalpy_rot)
        h_vib = _to_ev(enthalpy_vib)
        s_trans = _to_ev(entropy_trans)
        s_rot = _to_ev(entropy_rot)
        s_vib = _to_ev(s_vib_actual)
        s_elec = _to_ev(entropy_elec)

        return {
            "energy": energy,
            "zpe": zpe,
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
            "free_energy_correction": free_energy_correction,
            "temperature": self.temperature,
            "method": self.qh_handler.method,
            "freq_cutoff": self.qh_handler.freq_cutoff,
            "freq_scale_factor": self.qh_handler.freq_scale_factor,
            "symmetry_number": self.symmetry_handler.symmetry_number,
            "point_group": self.symmetry_handler.point_group,
            "concentration": self.solvation_handler.concentration,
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
        return harmonic_zero_point_energy_ev(self._scaled_frequencies())

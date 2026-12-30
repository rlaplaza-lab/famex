"""Thermodynamic property and solvation calculations from vibrational frequencies."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import (
    ATMOS_PA,
    AVOGADRO_CONSTANT,
    DEFAULT_FREQ_CUTOFF,
    DEFAULT_SYMMETRY_TOLERANCE,
    GAS_CONSTANT,
    J_PER_MOL_TO_EV,
    STANDARD_MOLAR_VOLUME_ML_PER_L,
    STANDARD_SOLUTION_CONCENTRATION_M,
    STANDARD_TEMPERATURE_K,
    ideal_gas_concentration,
    normalize_frequencies_cm1,
)
from famex.analysis.quasiharmonic import (
    QuasiHarmonicHandler,
    harmonic_zero_point_energy_ev,
)
from famex.analysis.statistical_thermo import StatisticalThermodynamics
from famex.analysis.symmetry import SymmetryHandler
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    is_finite_number,
    require_non_empty_molecular_atoms,
    require_positive_float,
)

logger = get_famex_logger(__name__)

__all__ = [
    "SUPPORTED_SOLVENTS",
    "SolvationHandler",
    "ThermochemistryOptions",
    "ThermodynamicProperties",
    "get_free_space",
    "read_free_energy_correction",
]


class ThermochemistryOptions(TypedDict, total=False):
    """Optional keyword parameters shared by thermochemistry entry points.

    Notes
    -----
    - ``rotational_constants_ghz``: rotational constants in **GHz** (Gaussian/ORCA convention).
    - ``pressure``: gas-phase standard-state pressure in **Pa**; defaults to 1 atm
      (``ATMOS_PA = 101325.0`` Pa, matching Gaussian, ORCA, GoodVibes, and ASE
      ``IdealGasThermo``). Pass ``BAR_PA = 100000.0`` for the IUPAC 1-bar standard state.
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
_ML_PER_ANGSTROM3 = 1e-24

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
    return float(v_free * molarity * AVOGADRO_CONSTANT * _ML_PER_ANGSTROM3)


class SolvationHandler:
    """Handles solvation corrections for solution-phase thermochemistry."""

    def __init__(
        self,
        solvent: str = "none",
        concentration: float | None = None,
        temperature: float = STANDARD_TEMPERATURE_K,
        pressure: float = ATMOS_PA,
        use_free_volume: bool = False,
    ) -> None:
        require_positive_float("temperature", temperature)
        require_positive_float("pressure", pressure)
        if concentration is not None:
            require_positive_float("concentration", concentration)
        free_space = get_free_space(solvent)
        self.solvent = solvent
        self.use_free_volume = bool(use_free_volume)
        if concentration is not None:
            self.concentration = float(concentration)
        elif solvent == "none":
            self.concentration = ideal_gas_concentration(temperature, pressure)
        else:
            self.concentration = STANDARD_SOLUTION_CONCENTRATION_M
        self.free_space_ml_per_l = (
            free_space if self.use_free_volume else STANDARD_MOLAR_VOLUME_ML_PER_L
        )

    def is_gas_phase(self) -> bool:
        return self.solvent == "none"

    def __repr__(self) -> str:
        phase = "gas" if self.is_gas_phase() else f"solution ({self.solvent})"
        return f"SolvationHandler({phase}, {self.concentration} M)"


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
    Pass ``pressure=BAR_PA`` (``100000.0`` Pa) for the IUPAC 1-bar convention.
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
        symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE,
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

        self.qh_handler = QuasiHarmonicHandler(method, freq_cutoff, freq_scale_factor)
        self.solvation_handler = SolvationHandler(
            solvent,
            concentration=concentration,
            temperature=self.temperature,
            pressure=press,
            use_free_volume=use_free_volume,
        )
        self.symmetry_handler = SymmetryHandler(
            symmetry_number=symmetry_number,
            point_group=point_group,
            atoms=atoms if self.include_rotation else None,
            warn_on_assumptions=self.include_rotation,
            symmetry_tolerance=symmetry_tolerance,
        )
        effective_linear = (
            True
            if (linear is None and self.symmetry_handler.point_group in {"Cinfv", "Dinfh"})
            else linear
        )
        self.stat_thermo = StatisticalThermodynamics(
            atoms,
            rotational_temperatures,
            rotational_constants_ghz,
            self.symmetry_handler.symmetry_number,
            effective_linear,
            multiplicity,
            include_rotation=self.include_rotation,
        )

    def _scaled_frequencies(self) -> np.ndarray:
        return self.frequencies * self.qh_handler.freq_scale_factor

    def heat_capacity_vibrational(self) -> float:
        """Calculate vibrational heat capacity in eV/K (consistent with the active qRRHO method)."""
        cv_j_per_mol_k, _ = self.qh_handler.vibrational_heat_capacity(
            self.frequencies, self.temperature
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

        u_vib, _ = self.qh_handler.vibrational_energy(self.frequencies, self.temperature)
        s_vib_actual, _ = self.qh_handler.vibrational_entropy(self.frequencies, self.temperature)

        # For Grimme/Head-Gordon, total U_vib is damped directly toward 0.5 RT so ZPE is folded
        # into enthalpy_vib (zpe = 0.0); for RRHO and Truhlar, split harmonic ZPE into zpe.
        if self.qh_handler.method == "grimme":
            enthalpy_vib, zpe = u_vib, 0.0
        else:
            enthalpy_vib, zpe = u_vib - zpe_harmonic_j, zpe_harmonic

        pv_term = (
            GAS_CONSTANT * self.temperature
            if (self.include_translation and self.solvation_handler.is_gas_phase())
            else 0.0
        )
        enthalpy_trans = (
            self.stat_thermo.translational_energy(self.temperature) + pv_term
            if self.include_translation
            else 0.0
        )
        enthalpy_rot = (
            self.stat_thermo.rotational_energy(self.temperature) if self.include_rotation else 0.0
        )
        entropy_trans = (
            self.stat_thermo.translational_entropy(
                self.temperature,
                self.solvation_handler.concentration,
                self.solvation_handler.free_space_ml_per_l,
            )
            if self.include_translation
            else 0.0
        )
        entropy_rot = (
            self.stat_thermo.rotational_entropy(self.temperature) if self.include_rotation else 0.0
        )
        entropy_elec = self.stat_thermo.electronic_entropy()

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
            "method": self.qh_handler.method,
            "freq_cutoff": self.qh_handler.freq_cutoff,
            "freq_scale_factor": self.qh_handler.freq_scale_factor,
            "symmetry_number": self.symmetry_handler.symmetry_number,
            "point_group": self.symmetry_handler.point_group,
            "solvent": self.solvation_handler.solvent,
            "use_free_volume": self.solvation_handler.use_free_volume,
            "free_space_ml_per_l": self.solvation_handler.free_space_ml_per_l,
            "concentration": self.solvation_handler.concentration,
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
        return harmonic_zero_point_energy_ev(self._scaled_frequencies())

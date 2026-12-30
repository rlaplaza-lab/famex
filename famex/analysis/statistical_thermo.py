"""Statistical thermodynamics contributions for thermochemistry."""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import (
    AMU_ANGSTROM2_TO_KG_M2,
    AMU_TO_KG,
    AVOGADRO_CONSTANT,
    BOLTZMANN_CONSTANT,
    GAS_CONSTANT,
    GHZ_TO_CM1,
    HBAR,
    HC_OVER_KB,
    LITERS_PER_M3,
    PLANCK_CONSTANT,
    ROTATIONAL_TEMPERATURE_FLOOR,
    STANDARD_MOLAR_VOLUME_ML_PER_L,
    STANDARD_SOLUTION_CONCENTRATION_M,
)
from famex.utils.hessian_ops import (
    LINEARITY_MOMENT_THRESHOLD_AMU_ANG2,
    RELATIVE_INERTIA_TOL,
    is_linear_molecule,
    linearity_moment_tol,
    principal_moments_and_axes,
)
from famex.utils.validation import (
    require_non_empty_molecular_atoms,
    require_positive_float,
    require_positive_int,
)

__all__ = [
    "StatisticalThermodynamics",
    "calculate_electronic_entropy",
    "calculate_rotational_energy",
    "calculate_rotational_entropy",
    "calculate_translational_energy",
    "calculate_translational_entropy",
    "rotational_temperatures_from_atoms",
]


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


def calculate_rotational_energy(
    temperature: float,
    linear: bool = False,
    is_atom: bool = False,
) -> float:
    """Calculate rotational energy contribution in J/mol."""
    require_positive_float("temperature", temperature)
    if is_atom:
        return 0.0
    return (1.0 if linear else 1.5) * GAS_CONSTANT * temperature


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
    rotational_temps = _require_non_negative_array(
        "rotational_temperatures", rotational_temperatures, flatten=True
    )
    positive = rotational_temps[rotational_temps > ROTATIONAL_TEMPERATURE_FLOOR]
    if is_atom or positive.size == 0:
        return 0.0

    if linear:
        theta = _linear_rotational_temperature(positive)
        q_rot = float(temperature) / theta
        return GAS_CONSTANT * (math.log(q_rot / symmetry_number) + 1.0)

    if positive.size != 3:
        extra = ""
        if positive.size == 2:
            extra = (
                " (only 2 axes exceeded the "
                f"{LINEARITY_MOMENT_THRESHOLD_AMU_ANG2:g} amu·Å² / "
                f"{RELATIVE_INERTIA_TOL:g}·I_max inertia "
                "linearity tolerance; pass linear=True, or linear=None to "
                "StatisticalThermodynamics, for linear/near-linear geometries)"
            )
        raise ValueError(
            "Non-linear rotational entropy expects 3 positive rotational temperatures "
            f"(> {ROTATIONAL_TEMPERATURE_FLOOR:g} K), got {positive.size}{extra}"
        )
    q_rot = math.sqrt(math.pi * float(temperature) ** 3 / float(np.prod(positive)))
    return GAS_CONSTANT * (math.log(q_rot / symmetry_number) + 1.5)


def calculate_electronic_entropy(multiplicity: int) -> float:
    """Calculate electronic entropy contribution ``R ln(2S + 1)`` in J/(mol·K)."""
    require_positive_int("multiplicity", multiplicity)
    return 0.0 if multiplicity == 1 else GAS_CONSTANT * math.log(int(multiplicity))


class StatisticalThermodynamics:
    """Calculate translational, rotational, and electronic statistical thermodynamics."""

    def __init__(
        self,
        atoms: Atoms,
        rotational_temperatures: np.ndarray | None = None,
        rotational_constants_ghz: np.ndarray | None = None,
        symmetry_number: int = 1,
        linear: bool | None = None,
        multiplicity: int = 1,
        include_rotation: bool = True,
    ) -> None:
        """Initialize statistical thermodynamics.

        Parameters
        ----------
        rotational_temperatures : np.ndarray, optional
            Rotational temperatures in K (mutually exclusive with ``rotational_constants_ghz``).
        rotational_constants_ghz : np.ndarray, optional
            Rotational constants in **GHz** (Gaussian/ORCA convention; mutually exclusive
            with ``rotational_temperatures``).
        """
        require_non_empty_molecular_atoms(atoms, context="StatisticalThermodynamics")
        require_positive_int("symmetry_number", symmetry_number)
        require_positive_int("multiplicity", multiplicity)
        self.atoms = atoms
        self.include_rotation = bool(include_rotation)
        self.multiplicity = int(multiplicity)
        self.symmetry_number = int(symmetry_number)
        self.molecular_mass = float(np.sum(_require_valid_masses(atoms)))
        self.is_atom = len(atoms) == 1
        self.linear = (
            is_linear_molecule(atoms, list(range(len(atoms)))) if linear is None else bool(linear)
        )
        if rotational_temperatures is not None and rotational_constants_ghz is not None:
            raise ValueError(
                "Specify at most one of rotational_temperatures and rotational_constants_ghz"
            )
        if not self.include_rotation:
            self.rotational_temperatures = np.zeros(0, dtype=np.float64)
        else:
            self.rotational_temperatures = self._process_rotational_data(
                rotational_temperatures, rotational_constants_ghz
            )

    def _process_rotational_data(
        self,
        rotational_temperatures: np.ndarray | None,
        rotational_constants_ghz: np.ndarray | None,
    ) -> np.ndarray:
        if rotational_temperatures is not None:
            return _require_non_negative_array("rotational_temperatures", rotational_temperatures)
        if rotational_constants_ghz is not None:
            constants = _require_non_negative_array(
                "rotational_constants_ghz", rotational_constants_ghz
            )
            return np.asarray(HC_OVER_KB * constants * GHZ_TO_CM1, dtype=np.float64)
        return rotational_temperatures_from_atoms(self.atoms, self.linear)

    def translational_energy(self, temperature: float) -> float:
        return calculate_translational_energy(temperature)

    def translational_entropy(
        self,
        temperature: float,
        concentration: float = STANDARD_SOLUTION_CONCENTRATION_M,
        free_space_ml_per_l: float = STANDARD_MOLAR_VOLUME_ML_PER_L,
    ) -> float:
        return calculate_translational_entropy(
            self.molecular_mass, temperature, concentration, free_space_ml_per_l
        )

    def rotational_energy(self, temperature: float) -> float:
        if not self.include_rotation:
            require_positive_float("temperature", temperature)
            return 0.0
        return calculate_rotational_energy(temperature, self.linear, self.is_atom)

    def rotational_entropy(self, temperature: float) -> float:
        if not self.include_rotation:
            require_positive_float("temperature", temperature)
            return 0.0
        return calculate_rotational_entropy(
            self.rotational_temperatures,
            self.symmetry_number,
            temperature,
            self.linear,
            self.is_atom,
        )

    def electronic_entropy(self) -> float:
        return calculate_electronic_entropy(self.multiplicity)

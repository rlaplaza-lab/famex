"""Solvation corrections for solution-phase thermochemistry.

This module provides corrections for solution-phase entropy calculations
based on the accessible free space in solution.
"""

from __future__ import annotations

import math

from famex.analysis.physics_constants import (
    ATMOS_PA,
    AVOGADRO_CONSTANT,
    STANDARD_TEMPERATURE_K,
    ideal_gas_concentration,
)

__all__ = ["SolvationHandler", "get_free_space", "SUPPORTED_SOLVENTS"]

# Supported solvents and their properties
# Based on Shakhnovich & Whitesides, J. Org. Chem. 1998, 63, 3821-3830
# molarity in mol/L, molecular volume in Angstrom^3
SUPPORTED_SOLVENTS = {
    "none": {"molarity": 1.0, "molecular_vol": 1.0},
    "H2O": {"molarity": 55.6, "molecular_vol": 27.944},
    "toluene": {"molarity": 9.4, "molecular_vol": 149.070},
    "DMF": {"molarity": 12.9, "molecular_vol": 77.442},
    "AcOH": {"molarity": 17.4, "molecular_vol": 86.10},
    "chloroform": {"molarity": 12.5, "molecular_vol": 97.0},
}


def get_free_space(solvent: str) -> float:
    """Get accessible free space in solution (mL per L).

    Calculates the free space in a liter of bulk solvent based on
    Shakhnovich & Whitesides (J. Org. Chem. 1998, 63, 3821-3830).
    This represents the volume not occupied by solvent molecules and
    accessible to a solute immersed in bulk solvent.

    Parameters
    ----------
    solvent : str
        Solvent name (must be in SUPPORTED_SOLVENTS)

    Returns
    -------
    float
        Accessible free space in mL per L

    Raises
    ------
    ValueError
        If solvent is not in supported solvents list

    Examples
    --------
    >>> get_free_space("H2O")
    0.084...  # approximately, mL/L
    >>> get_free_space("none")
    1000.0
    """
    if solvent not in SUPPORTED_SOLVENTS:
        supported = list(SUPPORTED_SOLVENTS.keys())
        msg = f"Unknown solvent: {solvent}. Supported solvents: {supported}"
        raise ValueError(msg)

    solvent_data = SUPPORTED_SOLVENTS[solvent]
    molarity = solvent_data["molarity"]
    molecular_vol = solvent_data["molecular_vol"]

    if solvent == "none":
        return 1000.0  # Gas phase

    # GoodVibes / Shakhnovich–Whitesides free-space formula (Å³ → mL/L).
    # Keep 0.333333 (not 1/3) to match GoodVibes.
    v_free = (
        8 * ((1e27 / (molarity * AVOGADRO_CONSTANT)) ** 0.333333 - molecular_vol**0.333333) ** 3
    )
    return float(v_free * molarity * AVOGADRO_CONSTANT * 1e-24)


class SolvationHandler:
    """Handles solvation corrections for thermodynamic calculations."""

    def __init__(
        self,
        solvent: str = "none",
        concentration: float | None = None,
        temperature: float = STANDARD_TEMPERATURE_K,
        pressure: float = ATMOS_PA,
    ):
        """Initialize solvation handler.

        Parameters
        ----------
        solvent : str
            Solvent name (default: 'none' for gas phase)
        concentration : float, optional
            Concentration in mol/L. When omitted, gas phase uses the ideal-gas
            concentration at ``pressure`` and solution phase uses 1.0 M.
        temperature : float
            Temperature in Kelvin used for the gas-phase default
        pressure : float
            Gas-phase pressure in pascal. Ignored when ``concentration`` is set
            and ignored in solution.
        """
        if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
        if isinstance(pressure, bool) or not math.isfinite(pressure) or pressure <= 0.0:
            raise ValueError(f"pressure must be positive and finite, got {pressure!r}")
        if concentration is not None and (
            isinstance(concentration, bool)
            or not math.isfinite(concentration)
            or concentration <= 0.0
        ):
            raise ValueError(f"concentration must be positive and finite, got {concentration!r}")
        self.solvent = solvent
        if concentration is not None:
            self.concentration = concentration
        elif solvent == "none":
            self.concentration = ideal_gas_concentration(temperature, pressure)
        else:
            self.concentration = 1.0
        self.free_space_ml_per_l = get_free_space(solvent)

    def is_gas_phase(self) -> bool:
        """Check if in gas phase.

        Returns
        -------
        bool
            True if solvent is 'none' (gas phase)
        """
        return self.solvent == "none"

    def __repr__(self) -> str:
        """Return string representation."""
        phase = "gas" if self.is_gas_phase() else f"solution ({self.solvent})"
        return f"SolvationHandler({phase}, {self.concentration} M)"

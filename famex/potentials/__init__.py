"""Core potential exports for FAMEX.

Use :func:`famex.create_calculator` to instantiate concrete backend calculators.
"""

from __future__ import annotations

from famex.potentials.base_potential import BasePotential
from famex.potentials.mock_potential import MockCalculator

__all__ = ["BasePotential", "MockCalculator"]

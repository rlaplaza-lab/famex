"""Analysis subpackage: frequency analysis, symmetry, and thermochemistry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from famex.utils.validation import lazy_module_getattr

if TYPE_CHECKING:
    from famex.analysis.frequency import FrequencyAnalysis
    from famex.analysis.hessian import EnergyBasedHessianCalculator, HessianCalculator
    from famex.analysis.noise_estimation import (
        estimate_force_noise,
        estimate_optimal_delta,
    )
    from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
    from famex.analysis.thermodynamics import ThermodynamicProperties

__all__ = [
    "EnergyBasedHessianCalculator",
    "FrequencyAnalysis",
    "HessianCalculator",
    "MolecularSymmetry",
    "MolecularSymmetryPolicy",
    "ThermodynamicProperties",
    "estimate_force_noise",
    "estimate_optimal_delta",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FrequencyAnalysis": ("famex.analysis.frequency", "FrequencyAnalysis"),
    "HessianCalculator": ("famex.analysis.hessian", "HessianCalculator"),
    "EnergyBasedHessianCalculator": ("famex.analysis.hessian", "EnergyBasedHessianCalculator"),
    "estimate_force_noise": ("famex.analysis.noise_estimation", "estimate_force_noise"),
    "estimate_optimal_delta": ("famex.analysis.noise_estimation", "estimate_optimal_delta"),
    "MolecularSymmetry": ("famex.analysis.symmetry", "MolecularSymmetry"),
    "MolecularSymmetryPolicy": ("famex.analysis.symmetry", "MolecularSymmetryPolicy"),
    "ThermodynamicProperties": ("famex.analysis.thermodynamics", "ThermodynamicProperties"),
}


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

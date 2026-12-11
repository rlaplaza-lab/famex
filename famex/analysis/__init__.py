"""Analysis subpackage: frequency analysis, symmetry, and thermochemistry."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from famex.analysis.frequency import FrequencyAnalysis
    from famex.analysis.hessian import HessianCalculator
    from famex.analysis.hessian_comparison import HessianComparisonReport, compare_hessian_methods
    from famex.analysis.hessian_energy import EnergyBasedHessianCalculator
    from famex.analysis.noise_estimation import (
        estimate_force_noise,
        estimate_optimal_delta,
        estimate_richardson_noise,
    )
    from famex.analysis.quasiharmonic import QuasiHarmonicHandler
    from famex.analysis.solvation import SolvationHandler
    from famex.analysis.statistical_thermo import StatisticalThermodynamics
    from famex.analysis.symmetry import (
        MolecularSymmetry,
        MolecularSymmetryPolicy,
        SymmetryHandler,
    )
    from famex.analysis.thermodynamics import ThermodynamicProperties

__all__ = [
    "EnergyBasedHessianCalculator",
    "FrequencyAnalysis",
    "HessianCalculator",
    "HessianComparisonReport",
    "MolecularSymmetry",
    "MolecularSymmetryPolicy",
    "QuasiHarmonicHandler",
    "SolvationHandler",
    "StatisticalThermodynamics",
    "SymmetryHandler",
    "ThermodynamicProperties",
    "compare_hessian_methods",
    "estimate_force_noise",
    "estimate_optimal_delta",
    "estimate_richardson_noise",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FrequencyAnalysis": ("famex.analysis.frequency", "FrequencyAnalysis"),
    "HessianCalculator": ("famex.analysis.hessian", "HessianCalculator"),
    "HessianComparisonReport": (
        "famex.analysis.hessian_comparison",
        "HessianComparisonReport",
    ),
    "compare_hessian_methods": (
        "famex.analysis.hessian_comparison",
        "compare_hessian_methods",
    ),
    "EnergyBasedHessianCalculator": (
        "famex.analysis.hessian_energy",
        "EnergyBasedHessianCalculator",
    ),
    "estimate_force_noise": ("famex.analysis.noise_estimation", "estimate_force_noise"),
    "estimate_optimal_delta": ("famex.analysis.noise_estimation", "estimate_optimal_delta"),
    "estimate_richardson_noise": (
        "famex.analysis.noise_estimation",
        "estimate_richardson_noise",
    ),
    "QuasiHarmonicHandler": ("famex.analysis.quasiharmonic", "QuasiHarmonicHandler"),
    "SolvationHandler": ("famex.analysis.solvation", "SolvationHandler"),
    "StatisticalThermodynamics": (
        "famex.analysis.statistical_thermo",
        "StatisticalThermodynamics",
    ),
    "MolecularSymmetry": ("famex.analysis.symmetry", "MolecularSymmetry"),
    "MolecularSymmetryPolicy": ("famex.analysis.symmetry", "MolecularSymmetryPolicy"),
    "SymmetryHandler": ("famex.analysis.symmetry", "SymmetryHandler"),
    "ThermodynamicProperties": ("famex.analysis.thermodynamics", "ThermodynamicProperties"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

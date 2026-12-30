"""Optimizer implementations for FAMEX with PEP 562 lazy imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from famex.optimizers.ase_wrappers import (
        ProfilerCalculatorWrapper,
        SymmetryCalculatorWrapper,
        VerboseBFGS,
        VerboseFIRE,
        VerboseLBFGS,
        VerboseOptimizerWrapper,
        VerboseSella,
        VerboseSellaAnalytical,
        make_analytical_hessian_function,
    )
    from famex.optimizers.constants import is_sella_analytical_optimizer, is_sella_optimizer
    from famex.optimizers.hessian_optimizer_base import (
        HessianOptimizerBase,
        NewtonCG,
        RFOTransitionState,
        TrustExact,
        TrustKrylov,
        TrustNCG,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ProfilerCalculatorWrapper": ("famex.optimizers.ase_wrappers", "ProfilerCalculatorWrapper"),
    "SymmetryCalculatorWrapper": ("famex.optimizers.ase_wrappers", "SymmetryCalculatorWrapper"),
    "VerboseOptimizerWrapper": ("famex.optimizers.ase_wrappers", "VerboseOptimizerWrapper"),
    "VerboseLBFGS": ("famex.optimizers.ase_wrappers", "VerboseLBFGS"),
    "VerboseBFGS": ("famex.optimizers.ase_wrappers", "VerboseBFGS"),
    "VerboseFIRE": ("famex.optimizers.ase_wrappers", "VerboseFIRE"),
    "VerboseSella": ("famex.optimizers.ase_wrappers", "VerboseSella"),
    "VerboseSellaAnalytical": ("famex.optimizers.ase_wrappers", "VerboseSellaAnalytical"),
    "is_sella_analytical_optimizer": (
        "famex.optimizers.constants",
        "is_sella_analytical_optimizer",
    ),
    "is_sella_optimizer": ("famex.optimizers.constants", "is_sella_optimizer"),
    "make_analytical_hessian_function": (
        "famex.optimizers.ase_wrappers",
        "make_analytical_hessian_function",
    ),
    "HessianOptimizerBase": ("famex.optimizers.hessian_optimizer_base", "HessianOptimizerBase"),
    "RFOTransitionState": ("famex.optimizers.hessian_optimizer_base", "RFOTransitionState"),
    "TrustKrylov": ("famex.optimizers.hessian_optimizer_base", "TrustKrylov"),
    "TrustNCG": ("famex.optimizers.hessian_optimizer_base", "TrustNCG"),
    "TrustExact": ("famex.optimizers.hessian_optimizer_base", "TrustExact"),
    "NewtonCG": ("famex.optimizers.hessian_optimizer_base", "NewtonCG"),
}

__all__ = [
    "HessianOptimizerBase",
    "NewtonCG",
    "ProfilerCalculatorWrapper",
    "RFOTransitionState",
    "SymmetryCalculatorWrapper",
    "TrustExact",
    "TrustKrylov",
    "TrustNCG",
    "VerboseBFGS",
    "VerboseFIRE",
    "VerboseLBFGS",
    "VerboseOptimizerWrapper",
    "VerboseSella",
    "VerboseSellaAnalytical",
    "is_sella_analytical_optimizer",
    "is_sella_optimizer",
    "make_analytical_hessian_function",
]


def __getattr__(name: str) -> Any:
    from famex.utils.validation import lazy_module_getattr

    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

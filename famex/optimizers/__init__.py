"""Optimizer implementations for FAMEX with PEP 562 lazy imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from famex.optimizers.ase_wrappers import (
        LoggingFile,
        ProfilerCalculatorWrapper,
        SymmetryCalculatorWrapper,
        VerboseOptimizerWrapper,
        create_ase_optimizer,
    )
    from famex.optimizers.batched_opt import (
        BatchedMLIPEvaluator,
        relax_batch_unrestrained,
        run_batched_fire,
    )
    from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BatchedMLIPEvaluator": ("famex.optimizers.batched_opt", "BatchedMLIPEvaluator"),
    "HessianOptimizerBase": ("famex.optimizers.hessian_optimizer_base", "HessianOptimizerBase"),
    "LoggingFile": ("famex.optimizers.ase_wrappers", "LoggingFile"),
    "ProfilerCalculatorWrapper": ("famex.optimizers.ase_wrappers", "ProfilerCalculatorWrapper"),
    "SymmetryCalculatorWrapper": ("famex.optimizers.ase_wrappers", "SymmetryCalculatorWrapper"),
    "VerboseOptimizerWrapper": ("famex.optimizers.ase_wrappers", "VerboseOptimizerWrapper"),
    "create_ase_optimizer": ("famex.optimizers.ase_wrappers", "create_ase_optimizer"),
    "relax_batch_unrestrained": ("famex.optimizers.batched_opt", "relax_batch_unrestrained"),
    "run_batched_fire": ("famex.optimizers.batched_opt", "run_batched_fire"),
}

__all__ = [
    "BatchedMLIPEvaluator",
    "HessianOptimizerBase",
    "LoggingFile",
    "ProfilerCalculatorWrapper",
    "SymmetryCalculatorWrapper",
    "VerboseOptimizerWrapper",
    "create_ase_optimizer",
    "relax_batch_unrestrained",
    "run_batched_fire",
]


def __getattr__(name: str) -> Any:
    from famex.utils.validation import lazy_module_getattr

    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

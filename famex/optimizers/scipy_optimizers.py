"""SciPy-based optimizers with Hessian support for FAMEX."""

from __future__ import annotations

from typing import Any

from ase import Atoms
from scipy.optimize import minimize

from famex.optimizers._exceptions import ConvergedError
from famex.optimizers.constants import resolve_trust_radii
from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase

__all__ = [
    "ConvergedError",
    "HessianOptimizerBase",
    "NewtonCG",
    "TrustExact",
    "TrustKrylov",
    "TrustNCG",
    "minimize",
]


class _NamedSciPyHessianOptimizer(HessianOptimizerBase):
    """Boilerplate subclass selecting a fixed SciPy ``method``."""

    method_name: str = "trust-krylov"

    def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
        super().__init__(atoms=atoms, method=self.method_name, **kwargs)


class TrustKrylov(_NamedSciPyHessianOptimizer):
    """Trust-Krylov optimizer for ASE."""

    def __init__(
        self,
        atoms: Atoms,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        **kwargs: Any,
    ) -> None:
        ts_search = bool(kwargs.get("ts_search", False))
        mode = "trust-krylov-ts" if ts_search else "trust-krylov-minima"
        trust_radius, max_trust_radius = resolve_trust_radii(mode, trust_radius, max_trust_radius)
        super().__init__(
            atoms,
            trust_radius=trust_radius,
            max_trust_radius=max_trust_radius,
            **kwargs,
        )


class TrustNCG(_NamedSciPyHessianOptimizer):
    """Trust-NCG optimizer for ASE."""

    method_name = "trust-ncg"

    def __init__(
        self,
        atoms: Atoms,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        **kwargs: Any,
    ) -> None:
        trust_radius, max_trust_radius = resolve_trust_radii(
            "trust-ncg-exact", trust_radius, max_trust_radius
        )
        super().__init__(
            atoms,
            trust_radius=trust_radius,
            max_trust_radius=max_trust_radius,
            **kwargs,
        )


class TrustExact(_NamedSciPyHessianOptimizer):
    """Trust-Exact optimizer for ASE."""

    method_name = "trust-exact"

    def __init__(
        self,
        atoms: Atoms,
        trust_radius: float | None = None,
        max_trust_radius: float | None = None,
        **kwargs: Any,
    ) -> None:
        trust_radius, max_trust_radius = resolve_trust_radii(
            "trust-ncg-exact", trust_radius, max_trust_radius
        )
        super().__init__(
            atoms,
            trust_radius=trust_radius,
            max_trust_radius=max_trust_radius,
            **kwargs,
        )


class NewtonCG(_NamedSciPyHessianOptimizer):
    """Newton-CG optimizer for ASE."""

    method_name = "Newton-CG"

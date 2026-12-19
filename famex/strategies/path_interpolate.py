"""Generate interpolated path only (no optimization)."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import DEFAULT_PATH_INTERPOLATION, DEFAULT_PATH_NPOINTS
from famex.strategies.kwargs_policy import reject_unknown_kwargs


class PathInterpolateStrategy(BaseStrategy):
    """Generate interpolated path only (no optimization)."""

    metadata = StrategyMetadata(
        name="path:interpolate",
        target="path",
        strategy="interpolate",
        description="Generate interpolated path only (no optimization)",
        aliases=["interpolate"],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_PATH_INTERPOLATION,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate interpolated path using PathManager without optimization."""
        self.validate_inputs(atoms_list)
        reject_unknown_kwargs(kwargs, frozenset(), context="path:interpolate")

        prepared_endpoints = PathManager.prepare_constrained_endpoints(self.explorer, atoms_list)
        path_mgr = PathManager(prepared_endpoints)
        path = path_mgr.interpolate(npoints=npoints, method=method)
        return self.prepare_result(
            optimized_atoms=path,
            converged=True,
            trajectory=path,
        )


# Register the strategy
REGISTRY.register(PathInterpolateStrategy)

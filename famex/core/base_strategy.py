"""Base strategy classes for FAMEX Explorer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms

from famex.core.charge_spin import reconcile_electronic_states
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_compatible_structures,
    require_non_empty_molecular_atoms,
)

logger = get_famex_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from famex.core.explorer import Explorer
    from famex.utils.profiler import PerformanceProfiler


@dataclass
class StrategyMetadata:
    """Metadata for strategy registration."""

    name: str
    """Registry name of the strategy."""
    target: str
    """Target the strategy serves (``minima``, ``ts`` or ``path``)."""
    strategy: str
    """Strategy keyword, such as ``local`` or ``neb``."""
    description: str
    """One-line description shown by :meth:`~famex.core.explorer.Explorer.list_strategies`."""
    aliases: list[str]
    """Other names accepted for the strategy."""
    requires_multiple_structures: bool = False
    """Whether the strategy needs at least two input structures."""


class BaseStrategy(ABC):
    """Base class for all optimization strategies."""

    metadata: StrategyMetadata

    def __init__(
        self,
        explorer: Explorer,
        profiler: PerformanceProfiler | None = None,
    ) -> None:
        self.explorer = explorer
        self.profiler = profiler

    @abstractmethod
    def run(self, atoms_list: list[Atoms], **kwargs: Any) -> dict[str, Any]:
        """Execute strategy. Returns standardized result dict."""

    def validate_inputs(self, atoms_list: list[Atoms]) -> None:
        """Check that the input structures suit the strategy."""
        if not atoms_list:
            raise ValueError("No atoms provided")
        for atoms in atoms_list:
            require_non_empty_molecular_atoms(atoms, context=f"Strategy '{self.metadata.name}'")
        if self.metadata.requires_multiple_structures and len(atoms_list) < 2:
            raise ValueError(
                f"Strategy '{self.metadata.name}' requires multiple structures "
                f"(at least 2), but only {len(atoms_list)} provided"
            )
        if len(atoms_list) > 1:
            labels = [f"structure {i}" for i in range(len(atoms_list))]
            require_compatible_structures(atoms_list, labels)
            reconcile_electronic_states(atoms_list, labels)

    def _merge_profiler_results(self, result: dict[str, Any]) -> dict[str, Any]:
        if self.profiler is not None:
            result["performance"] = self.profiler.get_summary()
        return result

    def prepare_result(
        self,
        optimized_atoms: Atoms | Sequence[Atoms],
        **metadata: Any,
    ) -> dict[str, Any]:
        """Build the standard result dictionary."""
        result: dict[str, Any] = {
            "optimized_atoms": optimized_atoms,
            "strategy": self.metadata.name,
        }
        for key, value in metadata.items():
            if value is None or isinstance(
                value, (Atoms, list, dict, tuple, np.ndarray, bool, int, float, str)
            ):
                result[key] = value
            elif isinstance(value, (np.bool_, np.integer, np.floating)):
                result[key] = value.item()
            else:
                logger.warning(
                    "Metadata key '%s' has non-standard type %s. "
                    "Converting to string. Consider using standard types "
                    "(Atoms, list, dict, tuple, ndarray, bool, int, float, str) to preserve information.",
                    key,
                    type(value).__name__,
                )
                result[key] = str(value)
        return result

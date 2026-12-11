"""Base strategy classes for FAMEX Explorer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms

from famex.core.charge_spin import extract_charge_spin_from_atoms
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_compatible_structures

logger = get_famex_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from famex.core.protocols import ExplorerProtocol, PerformanceProfilerProtocol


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
    """Base class for all optimization strategies.

    Parameters
    ----------
    explorer : Explorer
        Explorer that runs the strategy and provides calculators and settings.
    profiler : PerformanceProfiler, optional
        Profiler whose summary is added to the result.

    """

    metadata: StrategyMetadata
    """Registration metadata of the strategy."""

    def __init__(
        self,
        explorer: ExplorerProtocol,
        profiler: PerformanceProfilerProtocol | None = None,
    ) -> None:
        self.explorer = explorer
        self.profiler = profiler

    @abstractmethod
    def run(
        self,
        atoms_list: list[Atoms],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute strategy. Returns standardized result dict."""

    def validate_inputs(self, atoms_list: list[Atoms]) -> None:
        """Check that the input structures suit the strategy.

        Parameters
        ----------
        atoms_list : list[Atoms]
            Input structures.

        Raises
        ------
        ValueError
            If no structures are given, too few are given for a multi-structure
            strategy, or the structures differ in atom count or composition.

        """
        if not atoms_list:
            msg = "No atoms provided"
            raise ValueError(msg)

        if self.metadata.requires_multiple_structures and len(atoms_list) < 2:
            msg = (
                f"Strategy '{self.metadata.name}' requires multiple structures "
                f"(at least 2), but only {len(atoms_list)} provided"
            )
            raise ValueError(msg)

        if len(atoms_list) > 1:
            self._validate_structure_compatibility(atoms_list)

    def _validate_structure_compatibility(self, atoms_list: list[Atoms]) -> None:
        labels = [f"structure {i}" for i in range(len(atoms_list))]
        require_compatible_structures(atoms_list, labels)

        ref_charge: tuple[int, int] | None = None
        ref_spin: tuple[int, int] | None = None
        for idx, atoms in enumerate(atoms_list):
            charge, spin, charge_present, spin_present = extract_charge_spin_from_atoms(
                atoms,
                return_presence=True,
            )
            info = getattr(atoms, "info", None)
            spin_inferred = bool(isinstance(info, dict) and info.get("spin_inferred"))
            if charge_present:
                if ref_charge is None:
                    ref_charge = (idx, charge)
                elif charge != ref_charge[1]:
                    raise ValueError(
                        f"Inconsistent explicit charges across input structures: "
                        f"structure {ref_charge[0]} has charge={ref_charge[1]}, "
                        f"structure {idx} has charge={charge}"
                    )
            if spin_present and not spin_inferred:
                if ref_spin is None:
                    ref_spin = (idx, spin)
                elif spin != ref_spin[1]:
                    raise ValueError(
                        f"Inconsistent explicit spin multiplicities across input structures: "
                        f"structure {ref_spin[0]} has spin={ref_spin[1]}, "
                        f"structure {idx} has spin={spin}"
                    )

    def _merge_profiler_results(self, result: dict[str, Any]) -> dict[str, Any]:
        if self.profiler is not None:
            result["performance"] = self.profiler.get_summary()
        return result

    def prepare_result(
        self,
        optimized_atoms: Atoms | Sequence[Atoms],
        **metadata: Any,
    ) -> dict[str, Any]:
        """Build the standard result dictionary.

        Parameters
        ----------
        optimized_atoms : Atoms or Sequence[Atoms]
            Final structure or structures.
        **metadata
            Extra result entries. Values that are not ``Atoms``, ``list``, ``bool``,
            ``int``, ``float`` or ``str`` are converted to strings with a warning.

        Returns
        -------
        dict[str, Any]
            Result with ``optimized_atoms``, ``strategy`` and the extra entries.

        """
        result: dict[str, Any] = {
            "optimized_atoms": optimized_atoms,
            "strategy": self.metadata.name,
        }
        for key, value in metadata.items():
            if value is None or isinstance(value, (Atoms, list, bool, int, float, str)):
                result[key] = value
            elif isinstance(value, (np.bool_, np.integer, np.floating)):
                result[key] = value.item()
            else:
                logger.warning(
                    "Metadata key '%s' has non-standard type %s. "
                    "Converting to string. Consider using standard types "
                    "(Atoms, list, bool, int, float, str) to preserve information.",
                    key,
                    type(value).__name__,
                )
                result[key] = str(value)
        return result

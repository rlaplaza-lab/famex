"""Differentiable SE(3) MLIP rigid-body docking for complexes and bimolecular reactions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from famex.utils.validation import lazy_module_getattr

if TYPE_CHECKING:
    from famex.dock.rigid_dock import (
        DockResult as DockResult,
    )
    from famex.dock.rigid_dock import (
        RigidDockConfig as RigidDockConfig,
    )
    from famex.dock.rigid_dock import (
        dock_complex_mlip as dock_complex_mlip,
    )
    from famex.dock.rigid_dock import (
        dock_reaction_endpoints_mlip as dock_reaction_endpoints_mlip,
    )
    from famex.dock.rigid_dock import (
        dock_reaction_mlip as dock_reaction_mlip,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DockResult": ("famex.dock.rigid_dock", "DockResult"),
    "RigidDockConfig": ("famex.dock.rigid_dock", "RigidDockConfig"),
    "dock_complex_mlip": ("famex.dock.rigid_dock", "dock_complex_mlip"),
    "dock_reaction_endpoints_mlip": ("famex.dock.rigid_dock", "dock_reaction_endpoints_mlip"),
    "dock_reaction_mlip": ("famex.dock.rigid_dock", "dock_reaction_mlip"),
}

__all__ = sorted(_LAZY_EXPORTS)  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

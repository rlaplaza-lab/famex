"""Public I/O and geometry facade for FAMEX.

``__all__`` defines the supported package-level ``famex.io`` API. Low-level
transport, serialization, and graph-matching helpers live in their dedicated
submodules (for example ``famex.io.http``, ``famex.io.reaction_mapping``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from famex.utils.validation import lazy_module_getattr

if TYPE_CHECKING:
    from famex.io.geometry import (
        Geometry as Geometry,
    )
    from famex.io.geometry import (
        read_gaussian_input as read_gaussian_input,
    )
    from famex.io.geometry import (
        read_geometry as read_geometry,
    )
    from famex.io.geometry import (
        write_geometry as write_geometry,
    )
    from famex.io.modes import write_vibrational_modes as write_vibrational_modes
    from famex.io.path_manager import PathManager as PathManager
    from famex.io.pubchem import fetch_pubchem as fetch_pubchem
    from famex.io.reaction import (
        load_complex as load_complex,
    )
    from famex.io.reaction import (
        load_reaction_endpoints as load_reaction_endpoints,
    )
    from famex.io.reaction_align import align_endpoints as align_endpoints
    from famex.io.xyz_io import (
        read_xyz_with_metadata as read_xyz_with_metadata,
    )
    from famex.io.xyz_io import (
        write_xyz_with_metadata as write_xyz_with_metadata,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Geometry": ("famex.io.geometry", "Geometry"),
    "PathManager": ("famex.io.path_manager", "PathManager"),
    "align_endpoints": ("famex.io.reaction_align", "align_endpoints"),
    "fetch_pubchem": ("famex.io.pubchem", "fetch_pubchem"),
    "load_complex": ("famex.io.reaction", "load_complex"),
    "load_reaction_endpoints": ("famex.io.reaction", "load_reaction_endpoints"),
    "read_gaussian_input": ("famex.io.geometry", "read_gaussian_input"),
    "read_geometry": ("famex.io.geometry", "read_geometry"),
    "read_xyz_with_metadata": ("famex.io.xyz_io", "read_xyz_with_metadata"),
    "write_geometry": ("famex.io.geometry", "write_geometry"),
    "write_vibrational_modes": ("famex.io.modes", "write_vibrational_modes"),
    "write_xyz_with_metadata": ("famex.io.xyz_io", "write_xyz_with_metadata"),
}

__all__ = sorted(_LAZY_EXPORTS)  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

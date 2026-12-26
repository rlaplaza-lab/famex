"""I/O and geometry handling for FAMEX."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from famex.io.geometry import Geometry, read_gaussian_input, read_geometry, write_geometry
    from famex.io.modes import modes_output_dir, write_vibrational_modes
    from famex.io.path_manager import PathManager
    from famex.io.pubchem import fetch_pubchem, parse_pubchem_query
    from famex.io.reaction import (
        align_endpoints,
        concatenate_fragments,
        load_atoms_from_path,
        load_complex,
        load_reaction_endpoints,
        load_structure_or_smiles,
        split_reaction_smiles,
    )
    from famex.io.run_output import (
        RunOutputResult,
        default_output_name,
        history_output_name,
        select_default_frames,
        write_run_outputs,
    )
    from famex.io.xyz_io import (
        format_xyz_comment,
        parse_xyz_comment,
        read_xyz_with_metadata,
        validate_xyz_structure,
        write_xyz_with_metadata,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "Geometry": ("famex.io.geometry", "Geometry"),
    "read_gaussian_input": ("famex.io.geometry", "read_gaussian_input"),
    "read_geometry": ("famex.io.geometry", "read_geometry"),
    "write_geometry": ("famex.io.geometry", "write_geometry"),
    "PathManager": ("famex.io.path_manager", "PathManager"),
    "fetch_pubchem": ("famex.io.pubchem", "fetch_pubchem"),
    "parse_pubchem_query": ("famex.io.pubchem", "parse_pubchem_query"),
    "align_endpoints": ("famex.io.reaction", "align_endpoints"),
    "concatenate_fragments": ("famex.io.reaction", "concatenate_fragments"),
    "load_atoms_from_path": ("famex.io.reaction", "load_atoms_from_path"),
    "load_complex": ("famex.io.reaction", "load_complex"),
    "load_reaction_endpoints": ("famex.io.reaction", "load_reaction_endpoints"),
    "load_structure_or_smiles": ("famex.io.reaction", "load_structure_or_smiles"),
    "split_reaction_smiles": ("famex.io.reaction", "split_reaction_smiles"),
    "modes_output_dir": ("famex.io.modes", "modes_output_dir"),
    "write_vibrational_modes": ("famex.io.modes", "write_vibrational_modes"),
    "RunOutputResult": ("famex.io.run_output", "RunOutputResult"),
    "default_output_name": ("famex.io.run_output", "default_output_name"),
    "history_output_name": ("famex.io.run_output", "history_output_name"),
    "select_default_frames": ("famex.io.run_output", "select_default_frames"),
    "write_run_outputs": ("famex.io.run_output", "write_run_outputs"),
    "format_xyz_comment": ("famex.io.xyz_io", "format_xyz_comment"),
    "parse_xyz_comment": ("famex.io.xyz_io", "parse_xyz_comment"),
    "read_xyz_with_metadata": ("famex.io.xyz_io", "read_xyz_with_metadata"),
    "validate_xyz_structure": ("famex.io.xyz_io", "validate_xyz_structure"),
    "write_xyz_with_metadata": ("famex.io.xyz_io", "write_xyz_with_metadata"),
}

__all__ = [
    "Geometry",
    "PathManager",
    "RunOutputResult",
    "align_endpoints",
    "concatenate_fragments",
    "default_output_name",
    "fetch_pubchem",
    "format_xyz_comment",
    "history_output_name",
    "load_atoms_from_path",
    "load_complex",
    "load_reaction_endpoints",
    "load_structure_or_smiles",
    "modes_output_dir",
    "parse_pubchem_query",
    "parse_xyz_comment",
    "read_gaussian_input",
    "read_geometry",
    "read_xyz_with_metadata",
    "select_default_frames",
    "split_reaction_smiles",
    "validate_xyz_structure",
    "write_geometry",
    "write_run_outputs",
    "write_vibrational_modes",
    "write_xyz_with_metadata",
]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = _EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

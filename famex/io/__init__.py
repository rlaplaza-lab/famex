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
        Geometry,
        coerce_single_atoms,
        read_gaussian_input,
        read_geometry,
        write_geometry,
    )
    from famex.io.modes import (
        MIN_MODE_FRAMES,
        modes_output_dir,
        preflight_vibrational_modes,
        write_vibrational_modes,
    )
    from famex.io.path_manager import PathManager
    from famex.io.pubchem import fetch_pubchem, parse_pubchem_query
    from famex.io.reaction import (
        concatenate_fragments,
        covalent_radius_for_z,
        formula,
        fragment_vdw_gap,
        get_atom_map,
        get_bonds,
        load_atoms_from_path,
        load_complex,
        load_reaction_endpoints,
        load_structure_or_smiles,
        normalize_bonds,
        perceive_bonds,
        split_fragment_token,
    )
    from famex.io.reaction_align import (
        align_endpoints,
        dock_reaction_endpoints_mlip,
        normalize_dock_mode,
    )
    from famex.io.reaction_mapping import bond_changes, permute_atoms, solve_mapping
    from famex.io.reaction_smiles import is_reaction_smiles, split_reaction_smiles
    from famex.io.run_output import (
        RunOutputResult,
        as_atoms_list,
        default_output_name,
        history_output_name,
        results_json_path,
        select_default_frames,
        validate_run_output_paths,
        write_run_outputs,
    )
    from famex.io.xyz_io import (
        format_xyz_comment,
        parse_xyz_comment,
        read_xyz_with_metadata,
        validate_xyz_structure,
        write_xyz_with_metadata,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Geometry": ("famex.io.geometry", "Geometry"),
    "coerce_single_atoms": ("famex.io.geometry", "coerce_single_atoms"),
    "read_gaussian_input": ("famex.io.geometry", "read_gaussian_input"),
    "read_geometry": ("famex.io.geometry", "read_geometry"),
    "write_geometry": ("famex.io.geometry", "write_geometry"),
    "PathManager": ("famex.io.path_manager", "PathManager"),
    "fetch_pubchem": ("famex.io.pubchem", "fetch_pubchem"),
    "parse_pubchem_query": ("famex.io.pubchem", "parse_pubchem_query"),
    "align_endpoints": ("famex.io.reaction_align", "align_endpoints"),
    "dock_reaction_endpoints_mlip": ("famex.io.reaction_align", "dock_reaction_endpoints_mlip"),
    "normalize_dock_mode": ("famex.io.reaction_align", "normalize_dock_mode"),
    "bond_changes": ("famex.io.reaction_mapping", "bond_changes"),
    "permute_atoms": ("famex.io.reaction_mapping", "permute_atoms"),
    "solve_mapping": ("famex.io.reaction_mapping", "solve_mapping"),
    "is_reaction_smiles": ("famex.io.reaction_smiles", "is_reaction_smiles"),
    "split_reaction_smiles": ("famex.io.reaction_smiles", "split_reaction_smiles"),
    "concatenate_fragments": ("famex.io.reaction", "concatenate_fragments"),
    "covalent_radius_for_z": ("famex.io.reaction", "covalent_radius_for_z"),
    "formula": ("famex.io.reaction", "formula"),
    "fragment_vdw_gap": ("famex.io.reaction", "fragment_vdw_gap"),
    "get_atom_map": ("famex.io.reaction", "get_atom_map"),
    "get_bonds": ("famex.io.reaction", "get_bonds"),
    "load_atoms_from_path": ("famex.io.reaction", "load_atoms_from_path"),
    "load_complex": ("famex.io.reaction", "load_complex"),
    "load_reaction_endpoints": ("famex.io.reaction", "load_reaction_endpoints"),
    "load_structure_or_smiles": ("famex.io.reaction", "load_structure_or_smiles"),
    "normalize_bonds": ("famex.io.reaction", "normalize_bonds"),
    "perceive_bonds": ("famex.io.reaction", "perceive_bonds"),
    "split_fragment_token": ("famex.io.reaction", "split_fragment_token"),
    "MIN_MODE_FRAMES": ("famex.io.modes", "MIN_MODE_FRAMES"),
    "modes_output_dir": ("famex.io.modes", "modes_output_dir"),
    "preflight_vibrational_modes": ("famex.io.modes", "preflight_vibrational_modes"),
    "write_vibrational_modes": ("famex.io.modes", "write_vibrational_modes"),
    "RunOutputResult": ("famex.io.run_output", "RunOutputResult"),
    "as_atoms_list": ("famex.io.run_output", "as_atoms_list"),
    "default_output_name": ("famex.io.run_output", "default_output_name"),
    "history_output_name": ("famex.io.run_output", "history_output_name"),
    "results_json_path": ("famex.io.run_output", "results_json_path"),
    "select_default_frames": ("famex.io.run_output", "select_default_frames"),
    "validate_run_output_paths": ("famex.io.run_output", "validate_run_output_paths"),
    "write_run_outputs": ("famex.io.run_output", "write_run_outputs"),
    "format_xyz_comment": ("famex.io.xyz_io", "format_xyz_comment"),
    "parse_xyz_comment": ("famex.io.xyz_io", "parse_xyz_comment"),
    "read_xyz_with_metadata": ("famex.io.xyz_io", "read_xyz_with_metadata"),
    "validate_xyz_structure": ("famex.io.xyz_io", "validate_xyz_structure"),
    "write_xyz_with_metadata": ("famex.io.xyz_io", "write_xyz_with_metadata"),
}

__all__ = [
    "MIN_MODE_FRAMES",
    "Geometry",
    "PathManager",
    "RunOutputResult",
    "align_endpoints",
    "as_atoms_list",
    "bond_changes",
    "coerce_single_atoms",
    "concatenate_fragments",
    "covalent_radius_for_z",
    "default_output_name",
    "dock_reaction_endpoints_mlip",
    "fetch_pubchem",
    "format_xyz_comment",
    "formula",
    "fragment_vdw_gap",
    "get_atom_map",
    "get_bonds",
    "history_output_name",
    "is_reaction_smiles",
    "load_atoms_from_path",
    "load_complex",
    "load_reaction_endpoints",
    "load_structure_or_smiles",
    "modes_output_dir",
    "normalize_bonds",
    "normalize_dock_mode",
    "parse_pubchem_query",
    "parse_xyz_comment",
    "perceive_bonds",
    "permute_atoms",
    "preflight_vibrational_modes",
    "read_gaussian_input",
    "read_geometry",
    "read_xyz_with_metadata",
    "results_json_path",
    "select_default_frames",
    "solve_mapping",
    "split_fragment_token",
    "split_reaction_smiles",
    "validate_run_output_paths",
    "validate_xyz_structure",
    "write_geometry",
    "write_run_outputs",
    "write_vibrational_modes",
    "write_xyz_with_metadata",
]


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""SMILES to 3D embedding and MLIP conformer generation.

``embedder='pysmiles'`` (default, included with ``famex``) is distance geometry
from UFF bounds. ``embedder='rdkit'`` is optional RDKit ETKDGv3
(``pip install famex[rdkit]``). ``embedder='mlip'`` uses DG-free MLIP graph
homotopy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from famex.utils.validation import lazy_module_getattr

if TYPE_CHECKING:
    from famex.embed.api import (
        DEFAULT_EMBEDDER,
        EMBEDDERS,
        embed_smiles,
        normalize_embedder,
        smiles_pair_to_atoms,
        smiles_to_atoms,
    )
    from famex.embed.conformers import (
        ConformerConfig,
        ConformerEnsemble,
        generate_conformers,
        identify_rotatable_bonds,
    )
    from famex.embed.mlip_embed import MLIPEmbedConfig, embed_with_mlip

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ConformerConfig": ("famex.embed.conformers", "ConformerConfig"),
    "ConformerEnsemble": ("famex.embed.conformers", "ConformerEnsemble"),
    "DEFAULT_EMBEDDER": ("famex.embed.api", "DEFAULT_EMBEDDER"),
    "EMBEDDERS": ("famex.embed.api", "EMBEDDERS"),
    "MLIPEmbedConfig": ("famex.embed.mlip_embed", "MLIPEmbedConfig"),
    "embed_smiles": ("famex.embed.api", "embed_smiles"),
    "embed_with_mlip": ("famex.embed.mlip_embed", "embed_with_mlip"),
    "generate_conformers": ("famex.embed.conformers", "generate_conformers"),
    "identify_rotatable_bonds": ("famex.embed.conformers", "identify_rotatable_bonds"),
    "normalize_embedder": ("famex.embed.api", "normalize_embedder"),
    "smiles_pair_to_atoms": ("famex.embed.api", "smiles_pair_to_atoms"),
    "smiles_to_atoms": ("famex.embed.api", "smiles_to_atoms"),
}

__all__ = [
    "DEFAULT_EMBEDDER",
    "EMBEDDERS",
    "ConformerConfig",
    "ConformerEnsemble",
    "MLIPEmbedConfig",
    "embed_smiles",
    "embed_with_mlip",
    "generate_conformers",
    "identify_rotatable_bonds",
    "normalize_embedder",
    "smiles_pair_to_atoms",
    "smiles_to_atoms",
]


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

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
        embed_smiles,
        smiles_pair_to_atoms,
        smiles_to_atoms,
    )
    from famex.embed.conformers import (
        ConformerConfig,
        ConformerEnsemble,
        generate_conformers,
    )
    from famex.embed.mlip_embed import MLIPEmbedConfig, embed_with_mlip

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ConformerConfig": ("famex.embed.conformers", "ConformerConfig"),
    "ConformerEnsemble": ("famex.embed.conformers", "ConformerEnsemble"),
    "MLIPEmbedConfig": ("famex.embed.mlip_embed", "MLIPEmbedConfig"),
    "embed_smiles": ("famex.embed.api", "embed_smiles"),
    "embed_with_mlip": ("famex.embed.mlip_embed", "embed_with_mlip"),
    "generate_conformers": ("famex.embed.conformers", "generate_conformers"),
    "smiles_pair_to_atoms": ("famex.embed.api", "smiles_pair_to_atoms"),
    "smiles_to_atoms": ("famex.embed.api", "smiles_to_atoms"),
}

__all__ = sorted(_LAZY_EXPORTS)  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    return lazy_module_getattr(__name__, _LAZY_EXPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""Public SMILES to 3D entry points."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, overload

import numpy as np

from famex.backends.constants import (
    BACKEND_UMA,
    CALCULATOR_OPTION_KEYS,
    DEFAULT_EMBEDDER,
    EMBEDDERS,
    EmbedderName,
)
from famex.io.geometry import Geometry, apply_isotope_masses
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least

if TYPE_CHECKING:
    from famex.embed.mlip_embed import MLIPEmbedConfig

logger = get_famex_logger(__name__)


def normalize_embedder(embedder: str) -> EmbedderName:
    """Return a known embedder name, or raise ``ValueError``."""
    key = embedder.strip().lower()
    for name in EMBEDDERS:
        if key == name:
            return name
    choices = ", ".join(EMBEDDERS)
    raise ValueError(f"Unknown SMILES embedder {embedder!r}. Choose from: {choices}")


def to_geometry(
    smiles: str,
    graph_charge: int,
    elements: list[str],
    coords: np.ndarray,
    *,
    embedder: EmbedderName,
    spin: int | None = None,
    atom_maps: list[int] | None = None,
    bonds: list[list[int]] | None = None,
    isotopes: list[int] | None = None,
) -> Geometry:
    """Wrap embedded SMILES coordinates and metadata into a :class:`Geometry`."""
    geom = Geometry(
        atoms=elements,
        positions=np.asarray(coords, dtype=float),
        charge=graph_charge,
        mult=spin,
    )
    apply_isotope_masses(geom, mass_numbers=isotopes)
    geom.info["smiles"] = smiles
    geom.info["embedder"] = embedder
    if atom_maps is not None:
        atom_map = [int(m) if int(m) > 0 else None for m in atom_maps]
        if any(value is not None for value in atom_map):
            geom.info["atom_map"] = atom_map
    if bonds is not None:
        geom.info["bonds"] = [list(pair) for pair in bonds]
    return geom


def extract_mlip_embed_kwargs(
    source: Mapping[str, Any],
    *,
    embedder: str,
    dry_run: bool = False,
    embed_config: Any = None,
) -> dict[str, Any]:
    """Extract backend/config kwargs forwarded to :func:`embed_smiles` when ``embedder='mlip'``."""
    if embedder.strip().lower() != "mlip":
        return {}
    if dry_run:
        return {"dry_run": True}
    out = {k: source[k] for k in CALCULATOR_OPTION_KEYS if k in source and source[k] is not None}
    if embed_config is not None:
        out["embed_config"] = embed_config
    return out


class _MLIPCalcKwargs(TypedDict, total=False):
    calculator: Any
    backend: str | None
    model_name: str | None
    model_path: str | None
    device: str | None
    task_name: str | None
    dftd3_functional: str | None


class _EmbedKwargs(_MLIPCalcKwargs, total=False):
    seed: int
    add_h: bool
    embedder: str
    spin: int | None
    embed_config: MLIPEmbedConfig | None
    dry_run: bool


def _resolve_mlip_calculator(**kwargs: Unpack[_MLIPCalcKwargs]) -> Any:
    if (calc := kwargs.get("calculator")) is not None:
        return calc
    from famex.backends.registry import create_calculator

    return create_calculator(
        backend=kwargs.get("backend") or BACKEND_UMA,
        model_name=kwargs.get("model_name"),
        model_path=kwargs.get("model_path"),
        device=kwargs.get("device"),
        task_name=kwargs.get("task_name"),
        dftd3_functional=kwargs.get("dftd3_functional"),
    )


def embed_smiles(
    smiles: str,
    *,
    n_conf: int = 1,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
    spin: int | None = None,
    embed_config: MLIPEmbedConfig | None = None,
    dry_run: bool = False,
    **calc_kwargs: Unpack[_MLIPCalcKwargs],
) -> list[Geometry]:
    """Embed up to ``n_conf`` 3D geometries from a SMILES string."""
    n_conf = require_int_at_least("n_conf", n_conf, 1)
    seed = require_int_at_least("seed", seed, 0)
    resolved_spin = require_int_at_least("spin", spin, 1) if spin is not None else None
    chosen = normalize_embedder(embedder)
    if dry_run and chosen != "mlip":
        logger.warning(
            "dry_run=True only applies to embedder='mlip'; ignoring for embedder=%r.",
            chosen,
        )
    if chosen == "mlip":
        if dry_run:
            from famex.embed.mlip_embed import embed_with_mlip_dry_run

            return embed_with_mlip_dry_run(
                smiles, n_conf=n_conf, seed=seed, add_h=add_h, spin=resolved_spin
            )
        from famex.embed.mlip_embed import embed_with_mlip

        return embed_with_mlip(
            smiles,
            calculator=_resolve_mlip_calculator(**calc_kwargs),
            n_conf=n_conf,
            seed=seed,
            add_h=add_h,
            spin=resolved_spin,
            config=embed_config,
        )
    from famex.embed.rdkit_embed import embed_with_rdkit

    return embed_with_rdkit(smiles, n_conf=n_conf, seed=seed, add_h=add_h, spin=resolved_spin)


@overload
def smiles_to_atoms(
    smiles: str, *, n_conf: Literal[1] = 1, **kwargs: Unpack[_EmbedKwargs]
) -> Geometry: ...


@overload
def smiles_to_atoms(
    smiles: str, *, n_conf: int, **kwargs: Unpack[_EmbedKwargs]
) -> Geometry | list[Geometry]: ...


def smiles_to_atoms(
    smiles: str, *, n_conf: int = 1, **kwargs: Unpack[_EmbedKwargs]
) -> Geometry | list[Geometry]:
    """Build one (``n_conf=1``) or ``n_conf`` 3D geometries from SMILES."""
    geoms = embed_smiles(smiles, n_conf=n_conf, **kwargs)
    return geoms[0] if n_conf == 1 else geoms

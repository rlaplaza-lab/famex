"""Public SMILES to 3D entry points."""

from __future__ import annotations

from typing import Literal, overload

import numpy as np

from famex.embed.dgeom import embed_coordinates, geometry_score, prepare_embed_context
from famex.embed.mapping import AtomMapSpec, shared_atom_orders, split_reaction_smiles
from famex.embed.parse import MolGraph, parse_smiles
from famex.embed.typing import assign_parameters
from famex.io.geometry import Geometry
from famex.io.reaction_policy import forbid_reaction_smiles_split_sides
from famex.utils.hessian_ops import bond_key
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

EmbedderName = Literal["pysmiles", "rdkit"]
EMBEDDERS: tuple[EmbedderName, ...] = ("pysmiles", "rdkit")
DEFAULT_EMBEDDER: EmbedderName = "pysmiles"


def normalize_embedder(embedder: str) -> EmbedderName:
    """Return a known embedder name, or raise ``ValueError``."""
    key = embedder.strip().lower()
    for name in EMBEDDERS:
        if key == name:
            return name
    choices = ", ".join(EMBEDDERS)
    raise ValueError(f"Unknown SMILES embedder {embedder!r}. Choose from: {choices}")


def _bond_pairs(
    bond_orders: dict[tuple[int, int], float] | list[tuple[int, int]],
) -> list[list[int]]:
    """Store undirected bonds as ``[i, j]`` with ``i < j`` for geometry ``info``."""
    keys = bond_orders.keys() if isinstance(bond_orders, dict) else bond_orders
    pairs = {bond_key(int(i), int(j)) for i, j in keys}
    return [list(pair) for pair in sorted(pairs)]


def _to_geometry(
    smiles: str,
    graph_charge: int,
    graph_mult: int,
    elements: list[str],
    coords: np.ndarray,
    embedder: EmbedderName,
    atom_maps: list[int] | None = None,
    bonds: list[list[int]] | None = None,
) -> Geometry:
    geom = Geometry(
        atoms=elements,
        positions=np.asarray(coords, dtype=float),
        charge=graph_charge,
        mult=graph_mult,
    )
    geom.info["charge"] = graph_charge
    geom.info["spin"] = graph_mult
    geom.info["smiles"] = smiles
    geom.info["embedder"] = embedder
    if atom_maps is not None:
        geom.info["atom_maps"] = list(atom_maps)
        atom_map = [m if int(m) > 0 else None for m in atom_maps]
        if any(value is not None for value in atom_map):
            geom.info["atom_map"] = atom_map
    if bonds is not None:
        geom.info["bonds"] = [list(pair) for pair in bonds]
    return geom


def _rdkit_to_geometry(
    text: str,
    charge: int,
    mult: int,
    elements: list[str],
    coords: np.ndarray,
    maps: list[int],
    bonds: list[list[int]] | None = None,
) -> Geometry:
    return _to_geometry(
        text,
        charge,
        mult,
        elements,
        coords,
        "rdkit",
        atom_maps=maps,
        bonds=bonds,
    )


def _embed_pysmiles(
    smiles: str,
    *,
    n_conf: int,
    seed: int,
    add_h: bool,
    graph: MolGraph | None = None,
) -> list[Geometry]:
    graph = graph if graph is not None else parse_smiles(smiles, add_h=add_h)
    params = assign_parameters(graph)
    context = prepare_embed_context(graph, params)
    n_trials = max(4, n_conf * 3)
    ranked: list[tuple[float, np.ndarray]] = []
    for attempt in range(n_trials):
        rng = np.random.default_rng(seed + attempt)
        try:
            coords = embed_coordinates(
                graph,
                params,
                rng,
                deterministic=(attempt == 0),
                context=context,
            )
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            logger.debug("SMILES embed attempt %s failed: %s", attempt, exc)
            continue
        if not np.isfinite(coords).all():
            continue
        ranked.append((geometry_score(coords, graph, params), coords))
    if not ranked:
        raise RuntimeError(f"Distance geometry failed for SMILES {smiles!r}")
    if len(ranked) < n_conf:
        raise RuntimeError(
            f"Distance geometry produced {len(ranked)} conformer(s) for {smiles!r}; "
            f"requested {n_conf}"
        )
    ranked.sort(key=lambda item: item[0])
    best_score = ranked[0][0]
    if best_score > 0.5 * max(graph.n_atoms, 1):
        logger.warning(
            "Distance-geometry embedding for %s is a rough guess (score %.3f). "
            "Relax it with UMA or PET before production use.",
            smiles,
            best_score,
        )
    chosen = ranked[:n_conf]
    bonds = _bond_pairs(graph.bond_orders)
    return [
        _to_geometry(
            smiles.strip(),
            graph.total_charge,
            graph.multiplicity,
            graph.elements,
            coords,
            "pysmiles",
            atom_maps=graph.atom_maps,
            bonds=bonds,
        )
        for _score, coords in chosen
    ]


def embed_smiles(
    smiles: str,
    *,
    n_conf: int = 1,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
) -> list[Geometry]:
    """Embed ``n_conf`` 3D guesses from a SMILES string.

    ``embedder='pysmiles'`` (the default) builds bounds from UFF, embeds them
    with classical distance geometry, and runs a short UFF-like cleanup.
    Install that path with ``pip install famex[smiles]``.

    ``embedder='rdkit'`` uses RDKit ETKDGv3. Install it with
    ``pip install famex[rdkit]``.

    Parameters
    ----------
    smiles : str
        OpenSMILES string.
    n_conf : int, default 1
        How many conformers to return.
    seed : int, default 0
        Seed for distance sampling. The first pysmiles trial is deterministic.
    add_h : bool, default True
        Add implicit hydrogens before embedding.
    embedder : {"pysmiles", "rdkit"}, default "pysmiles"
        Which optional embedding backend to use.

    Returns
    -------
    list of Geometry
        For ``pysmiles``, best-first. For ``rdkit``, ETKDGv3 conformer order.
    """
    if n_conf < 1:
        raise ValueError(f"n_conf must be >= 1, got {n_conf}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    chosen = normalize_embedder(embedder)
    match chosen:
        case "pysmiles":
            return _embed_pysmiles(smiles, n_conf=n_conf, seed=seed, add_h=add_h)
        case "rdkit":
            # RDKit is an optional extra. Import it only when this backend is selected.
            from famex.embed.rdkit_embed import embed_with_rdkit

            return embed_with_rdkit(
                smiles,
                n_conf=n_conf,
                seed=seed,
                add_h=add_h,
                to_geometry=_rdkit_to_geometry,
            )


def embed_smiles_pair(
    reactant: str,
    product: str,
    *,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
) -> tuple[Geometry, Geometry]:
    """Embed reactant and product SMILES onto one shared atom index.

    Uses explicit OpenSMILES maps when present, otherwise MCS on heavy atoms.
    See :func:`~famex.embed.mapping.shared_atom_orders`.
    """
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    chosen = normalize_embedder(embedder)
    reactant_text = reactant.strip()
    product_text = product.strip()
    if chosen == "pysmiles":
        reactant_graph = parse_smiles(reactant_text, add_h=add_h)
        product_graph = parse_smiles(product_text, add_h=add_h)
        reactant_order, product_order = shared_atom_orders(
            AtomMapSpec.from_mol_graph(reactant_graph),
            AtomMapSpec.from_mol_graph(product_graph),
        )
        reactant_geom = _embed_pysmiles(
            reactant_text, n_conf=1, seed=seed, add_h=add_h, graph=reactant_graph
        )[0]
        product_geom = _embed_pysmiles(
            product_text, n_conf=1, seed=seed, add_h=add_h, graph=product_graph
        )[0]
    else:
        from famex.embed.rdkit_embed import (
            _prepare_rdkit_mol,
            embed_with_rdkit,
            map_spec_from_rdkit_mol,
        )

        reactant_mol = _prepare_rdkit_mol(reactant_text, add_h=add_h)
        product_mol = _prepare_rdkit_mol(product_text, add_h=add_h)
        reactant_order, product_order = shared_atom_orders(
            map_spec_from_rdkit_mol(reactant_mol),
            map_spec_from_rdkit_mol(product_mol),
        )
        reactant_geom = embed_with_rdkit(
            reactant_text,
            n_conf=1,
            seed=seed,
            add_h=add_h,
            to_geometry=_rdkit_to_geometry,
            mol=reactant_mol,
        )[0]
        product_geom = embed_with_rdkit(
            product_text,
            n_conf=1,
            seed=seed,
            add_h=add_h,
            to_geometry=_rdkit_to_geometry,
            mol=product_mol,
        )[0]
    return reactant_geom.reorder_atoms(reactant_order), product_geom.reorder_atoms(product_order)


@overload
def smiles_to_atoms(
    smiles: str,
    *,
    n_conf: Literal[1] = 1,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
) -> Geometry: ...


@overload
def smiles_to_atoms(
    smiles: str,
    *,
    n_conf: int,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
) -> Geometry | list[Geometry]: ...


def smiles_to_atoms(
    smiles: str,
    *,
    n_conf: int = 1,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
) -> Geometry | list[Geometry]:
    """Build a 3D geometry from SMILES.

    With ``n_conf=1`` (the default) this returns one
    :class:`~famex.io.geometry.Geometry`. With ``n_conf>1`` it returns that
    many geometries. See :func:`embed_smiles` for ``embedder``.

    ``pysmiles`` requires ``pip install famex[smiles]``. ``rdkit`` requires
    ``pip install famex[rdkit]``.
    """
    geoms = embed_smiles(smiles, n_conf=n_conf, seed=seed, add_h=add_h, embedder=embedder)
    if n_conf == 1:
        return geoms[0]
    return geoms


def smiles_pair_to_atoms(
    reactant: str,
    product: str | None = None,
    *,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
) -> tuple[Geometry, Geometry]:
    """Embed a reactant/product SMILES pair onto one shared atom index.

    Pass a single reaction SMILES ``R>>P``, or both sides separately. Do not mix
    ``R>>P`` with a second argument.
    """
    if product is None:
        split = split_reaction_smiles(reactant)
        if split is None:
            raise ValueError(
                f"Expected reactant and product SMILES, or a single 'R>>P' string; got {reactant!r}"
            )
        reactant, product = split
    else:
        forbid_reaction_smiles_split_sides(reactant, product)
    return embed_smiles_pair(
        reactant,
        product,
        seed=seed,
        add_h=add_h,
        embedder=embedder,
    )

"""Public SMILES to 3D entry points."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from famex.backends.constants import BACKEND_UMA, DEFAULT_EMBEDDER, EMBEDDERS, EmbedderName
from famex.embed.dgeom import (
    compute_ez_penalty,
    count_chiral_violations,
    embed_coordinates,
    geometry_score,
    prepare_embed_context,
)
from famex.embed.parse import parse_smiles
from famex.embed.typing import assign_parameters
from famex.io.geometry import Geometry, apply_isotope_masses, serialize_bonds
from famex.io.reaction_smiles import forbid_multi_arg_reaction_smiles, split_reaction_smiles
from famex.utils.kabsch import greedy_rmsd_dedup
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least

if TYPE_CHECKING:
    from famex.embed.mlip_embed import MLIPEmbedConfig

logger = get_famex_logger(__name__)

_MIN_CONFORMER_TRIALS = 4
_TRIALS_PER_CONFORMER = 3
_ROUGH_SCORE_PER_ATOM = 0.5
_MAX_EZ_PENALTY_WARN = 0.1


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


def _embed_pysmiles(
    smiles: str,
    *,
    n_conf: int,
    seed: int,
    add_h: bool,
    spin: int | None = None,
) -> list[Geometry]:
    graph = parse_smiles(smiles, add_h=add_h)
    params = assign_parameters(graph)
    context = prepare_embed_context(graph, params)
    n_trials = max(_MIN_CONFORMER_TRIALS, n_conf * _TRIALS_PER_CONFORMER)
    ranked: list[tuple[float, np.ndarray]] = []
    for attempt in range(n_trials):
        rng = np.random.default_rng((seed, attempt))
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
        if np.isfinite(coords).all():
            ranked.append(
                (geometry_score(coords, graph, params, ideal_bonds=context.ideal_bonds), coords)
            )
    if not ranked:
        raise RuntimeError(f"Distance geometry failed for SMILES {smiles!r}")
    if len(ranked) < n_conf:
        raise RuntimeError(
            f"Distance geometry produced {len(ranked)} conformer(s) for {smiles!r}; "
            f"requested {n_conf}"
        )
    ranked.sort(key=lambda item: item[0])
    if n_conf > 1:
        from famex.embed.conformers import (
            PRE_DEDUP_RMSD,
            compute_heavy_automorphisms,
            symmetry_aware_rmsd,
        )

        bonds_list = list(graph.bond_orders.keys())
        heavy_indices, automorphisms = compute_heavy_automorphisms(graph.elements, bonds_list)
        unique, _n_dups, _n_win = greedy_rmsd_dedup(
            ranked,
            lambda a, b: symmetry_aware_rmsd(a[1], b[1], heavy_indices, automorphisms),
            PRE_DEDUP_RMSD,
            max_keep=n_conf,
        )
        if len(unique) < n_conf:
            logger.warning(
                "Distance-geometry embedding for %s found only %d unique conformer(s) "
                "(rmsd_tol=%.2f Å); requested up to %d.",
                smiles,
                len(unique),
                PRE_DEDUP_RMSD,
                n_conf,
            )
        selected = unique
    else:
        selected = ranked[:n_conf]
    worst_score = max(score for score, _coords in selected)
    if worst_score > _ROUGH_SCORE_PER_ATOM * max(graph.n_atoms, 1):
        logger.warning(
            "Distance-geometry embedding for %s is a rough guess (score %.3f). "
            "Relax it with UMA or PET before production use.",
            smiles,
            worst_score,
        )
    max_chiral_bad = max(count_chiral_violations(coords, graph) for _score, coords in selected)
    max_ez_bad = max(compute_ez_penalty(coords, graph) for _score, coords in selected)
    if max_chiral_bad > 0 or max_ez_bad > _MAX_EZ_PENALTY_WARN:
        logger.warning(
            "Distance-geometry embedding for %s could not satisfy all stereo annotations "
            "(chiral_violations=%d, ez_penalty=%.3f).",
            smiles,
            max_chiral_bad,
            max_ez_bad,
        )
    bonds = serialize_bonds(graph.bond_orders)
    return [
        to_geometry(
            smiles.strip(),
            graph.total_charge,
            graph.elements,
            coords,
            embedder="pysmiles",
            spin=spin,
            atom_maps=graph.atom_maps,
            bonds=bonds,
            isotopes=graph.isotopes,
        )
        for _score, coords in selected
    ]


_MLIP_EMBED_BACKEND_KEYS: tuple[str, ...] = (
    "backend",
    "model_name",
    "model_path",
    "device",
    "task_name",
    "dftd3_functional",
)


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
    out = {k: source[k] for k in _MLIP_EMBED_BACKEND_KEYS if k in source and source[k] is not None}
    if embed_config is not None:
        out["embed_config"] = embed_config
    return out


def _resolve_mlip_calculator(
    *,
    calculator: Any = None,
    backend: str | None = None,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
) -> Any:
    if calculator is not None:
        return calculator
    from famex.backends.registry import create_calculator

    return create_calculator(
        backend=backend or BACKEND_UMA,
        model_name=model_name,
        model_path=model_path,
        device=device,
        task_name=task_name,
        dftd3_functional=dftd3_functional,
    )


def embed_smiles(
    smiles: str,
    *,
    n_conf: int = 1,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
    spin: int | None = None,
    calculator: Any = None,
    backend: str | None = None,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
    embed_config: MLIPEmbedConfig | None = None,
    dry_run: bool = False,
) -> list[Geometry]:
    """Embed up to ``n_conf`` 3D geometries from a SMILES string.

    ``len(result)`` is at most ``n_conf`` (for ``embedder='pysmiles'``, symmetry-aware
    deduplication may return fewer distinct conformers with a warning, whereas raw
    distance-geometry failure raises ``RuntimeError``).
    """
    n_conf = require_int_at_least("n_conf", n_conf, 1)
    seed = require_int_at_least("seed", seed, 0)
    resolved_spin = require_int_at_least("spin", spin, 1) if spin is not None else None
    chosen = normalize_embedder(embedder)
    if dry_run and chosen != "mlip":
        logger.warning(
            "dry_run=True only applies to embedder='mlip'; ignoring for embedder=%r.",
            chosen,
        )
    if chosen == "pysmiles":
        return _embed_pysmiles(smiles, n_conf=n_conf, seed=seed, add_h=add_h, spin=resolved_spin)
    if chosen == "mlip":
        if dry_run:
            from famex.embed.mlip_embed import embed_with_mlip_dry_run

            return embed_with_mlip_dry_run(
                smiles, n_conf=n_conf, seed=seed, add_h=add_h, spin=resolved_spin
            )
        from famex.embed.mlip_embed import embed_with_mlip

        calc = _resolve_mlip_calculator(
            calculator=calculator,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            task_name=task_name,
            dftd3_functional=dftd3_functional,
        )
        return embed_with_mlip(
            smiles,
            calculator=calc,
            n_conf=n_conf,
            seed=seed,
            add_h=add_h,
            spin=resolved_spin,
            config=embed_config,
        )
    from famex.embed.rdkit_embed import embed_with_rdkit

    return embed_with_rdkit(
        smiles,
        n_conf=n_conf,
        seed=seed,
        add_h=add_h,
        to_geometry=functools.partial(to_geometry, embedder="rdkit"),
        spin=resolved_spin,
    )


@overload
def smiles_to_atoms(
    smiles: str,
    *,
    n_conf: Literal[1] = 1,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
    spin: int | None = None,
    calculator: Any = None,
    backend: str | None = None,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
    embed_config: MLIPEmbedConfig | None = None,
    dry_run: bool = False,
) -> Geometry: ...


@overload
def smiles_to_atoms(
    smiles: str,
    *,
    n_conf: int,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
    spin: int | None = None,
    calculator: Any = None,
    backend: str | None = None,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
    embed_config: MLIPEmbedConfig | None = None,
    dry_run: bool = False,
) -> Geometry | list[Geometry]: ...


def smiles_to_atoms(smiles: str, *, n_conf: int = 1, **kwargs: Any) -> Geometry | list[Geometry]:
    """Build one (``n_conf=1``) or ``n_conf`` 3D geometries from SMILES."""
    geoms = embed_smiles(smiles, n_conf=n_conf, **kwargs)
    return geoms[0] if n_conf == 1 else geoms


def smiles_pair_to_atoms(
    reactant: str,
    product: str | None = None,
    *,
    seed: int = 0,
    add_h: bool = True,
    embedder: str = DEFAULT_EMBEDDER,
    spin: int | None = None,
    calculator: Any = None,
    backend: str | None = None,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    task_name: str | None = None,
    dftd3_functional: str | None = None,
    embed_config: MLIPEmbedConfig | None = None,
    dry_run: bool = False,
) -> tuple[Geometry, Geometry]:
    """Embed a reactant/product SMILES pair onto one shared atom index and aligned 3D pose.

    Pass a single reaction SMILES ``R>>P``, or both sides separately. Do not mix
    ``R>>P`` with a second argument.
    """
    from famex.io.reaction_align import align_endpoints

    if product is None:
        split = split_reaction_smiles(reactant)
        if split is None:
            raise ValueError(
                f"Expected reactant and product SMILES, or a single 'R>>P' string; got {reactant!r}"
            )
        reactant, product = split
    else:
        forbid_multi_arg_reaction_smiles((reactant, product))

    resolved_calc = (
        _resolve_mlip_calculator(
            calculator=calculator,
            backend=backend,
            model_name=model_name,
            model_path=model_path,
            device=device,
            task_name=task_name,
            dftd3_functional=dftd3_functional,
        )
        if normalize_embedder(embedder) == "mlip" and not dry_run
        else calculator
    )
    embed_kwargs: dict[str, Any] = {
        "n_conf": 1,
        "seed": seed,
        "add_h": add_h,
        "embedder": embedder,
        "spin": spin,
        "calculator": resolved_calc,
        "embed_config": embed_config,
        "dry_run": dry_run,
    }
    reactant_geom = embed_smiles(reactant.strip(), **embed_kwargs)[0]
    product_geom = embed_smiles(product.strip(), **embed_kwargs)[0]
    aligned_r, aligned_p = align_endpoints([reactant_geom, product_geom])
    return cast(Geometry, aligned_r), cast(Geometry, aligned_p)

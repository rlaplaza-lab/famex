"""DG-free, MLIP-driven 2D->3D SMILES embedding via smooth graph homotopy.

Embeds molecular graphs directly on a differentiable MLIP potential energy
surface without a distance-bounds matrix, Floyd-Warshall smoothing, metric MDS,
or UFF atom-typing tables.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import eigh as scipy_eigh
from scipy.optimize import minimize

from famex.embed.api import to_geometry
from famex.embed.dgeom import enforce_ez, fix_chirality, pack_fragments_along_x
from famex.embed.parse import ChiralCenter, EZBond, MolGraph, parse_smiles
from famex.embed.restraints import (
    METAL_ATOMIC_NUMBERS,
    GraphRestraintModel,
    check_stereo_preserved,
    check_topology_preserved,
    make_restrained_eval_fn,
)
from famex.io.geometry import Geometry, apply_isotope_masses, serialize_bonds
from famex.io.reaction import covalent_radius_for_z
from famex.optimizers.batched_opt import (
    BatchedMLIPEvaluator,
    atoms_batch_from_coords,
    is_valid_trial,
    relax_batch_unrestrained,
    run_batched_fire,
)
from famex.utils.kabsch import AXIS_NORM_TOL, fibonacci_sphere
from famex.utils.logging import get_famex_logger
from famex.utils.validation import bond_key, require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)

InitMode = Literal["spectral", "random", "dg"]

_PRECOND_MAXITER = 50
_PRECOND_MAXFUN = 100
_SPECTRAL_NOISE_SCALE = 0.35
_RANDOM_RADIUS_SCALE = 1.15
_MIN_EIG_TOL = 1e-8
_TRIAL_SEED_STRIDE = 1009


@dataclass(frozen=True)
class MLIPEmbedConfig:
    """Configuration for DG-free MLIP-driven 2D->3D embedding."""

    n_trials: int | None = None
    init_mode: InitMode = "spectral"
    homotopy_steps_stage1: int = 60
    homotopy_steps_stage2: int = 40
    homotopy_fmax_stage1: float = 0.25
    homotopy_fmax_stage2: float = 0.15
    polish_steps: int = 150
    polish_fmax: float = 0.05
    max_step: float = 0.15
    preserve_topology: bool = True
    preserve_stereo: bool = True

    def __post_init__(self) -> None:
        if self.n_trials is not None:
            require_int_at_least("n_trials", self.n_trials, 1)
        if self.init_mode not in {"spectral", "random", "dg"}:
            raise ValueError(
                f"Unknown init_mode {self.init_mode!r}. Choose from: spectral, random, dg"
            )
        require_int_at_least("homotopy_steps_stage1", self.homotopy_steps_stage1, 0)
        require_int_at_least("homotopy_steps_stage2", self.homotopy_steps_stage2, 0)
        require_int_at_least("polish_steps", self.polish_steps, 0)
        require_positive_float("homotopy_fmax_stage1", self.homotopy_fmax_stage1)
        require_positive_float("homotopy_fmax_stage2", self.homotopy_fmax_stage2)
        require_positive_float("polish_fmax", self.polish_fmax)
        require_positive_float("max_step", self.max_step)


def _coordination_shell_directions(n: int, *, planar_cn4: bool) -> np.ndarray:
    """Return diverse initial ligand directions for a single high-coordination center."""
    if n == 2:
        # Bent (~120 deg) avoids linear saddle traps for H2O / 3-atom star graphs on trial 0.
        return np.array(
            [[1.0, 0.0, 0.0], [-0.5, float(np.sqrt(3.0)) / 2.0, 0.0]],
            dtype=np.float64,
        )
    if n == 3:
        # Slightly pyramidal trigonal avoids coplanar saddle traps for NH3 / trigonal pyramids.
        s3 = float(np.sqrt(3.0)) / 2.0
        pyr = np.array(
            [[1.0, 0.0, 0.15], [-0.5, s3, 0.15], [-0.5, -s3, 0.15]],
            dtype=np.float64,
        )
        return np.asarray(pyr / np.linalg.norm(pyr, axis=1, keepdims=True), dtype=np.float64)
    if n == 4 and planar_cn4:
        sq = np.array(
            [[1.0, 0.0, 0.05], [-1.0, 0.0, 0.05], [0.0, 1.0, -0.05], [0.0, -1.0, -0.05]],
            dtype=np.float64,
        )
        return np.asarray(sq / np.linalg.norm(sq, axis=1, keepdims=True), dtype=np.float64)
    if n == 4:
        tet = np.array(
            [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=np.float64,
        )
        return np.asarray(tet / np.linalg.norm(tet, axis=1, keepdims=True), dtype=np.float64)
    if n == 6:
        return np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
    return fibonacci_sphere(n)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Return a Haar-uniform proper SO(3) rotation matrix (Mezzadri 2007)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] *= -1.0
    return np.asarray(q, dtype=np.float64)


def _laplacian_3d_coords(
    m: int,
    local_bonds: Sequence[tuple[int, int]],
    degrees: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Compute bond-scaled 3D coordinates from the 3 lowest non-trivial Laplacian eigenvectors."""
    adj = np.zeros((m, m), dtype=np.float64)
    for i, j in local_bonds:
        adj[i, j] = adj[j, i] = 1.0
    inv_sqrt_deg = np.where(degrees > 0, 1.0 / np.sqrt(np.maximum(degrees, 1.0)), 0.0)
    lap = np.eye(m, dtype=np.float64) - (inv_sqrt_deg[:, None] * adj * inv_sqrt_deg[None, :])
    evals, evecs = scipy_eigh(lap, subset_by_index=[0, min(m, 4) - 1])
    coords = np.zeros((m, 3), dtype=np.float64)
    for axis, col in enumerate([i for i, val in enumerate(evals) if val > _MIN_EIG_TOL][:3]):
        coords[:, axis] = evecs[:, col]

    if local_bonds:
        bi = np.asarray([i for i, _j in local_bonds], dtype=np.intp)
        bj = np.asarray([j for _i, j in local_bonds], dtype=np.intp)
        cur_d = np.linalg.norm(coords[bj] - coords[bi], axis=1)
        target_d = radii[bi] + radii[bj]
        pos = cur_d > AXIS_NORM_TOL
        scale = (
            float(np.median(target_d[pos] / cur_d[pos]))
            if np.any(pos)
            else float(np.median(target_d))
        )
        coords *= scale
    return coords


def _flatten_cn4_metals(
    coords: np.ndarray,
    graph: MolGraph,
    rng: np.random.Generator,
) -> None:
    """Flatten CN=4 metal coordination shells on odd trials to seed square-planar basins."""
    for loc_i, nbs in enumerate(graph.neighbor_lists):
        if len(nbs) == 4 and int(graph.numbers[loc_i]) in METAL_ATOMIC_NUMBERS:
            for nb in nbs:
                coords[nb, 2] = coords[loc_i, 2] + rng.normal(scale=0.05)


def _spectral_seed_component(
    graph: MolGraph,
    rng: np.random.Generator,
    *,
    trial_idx: int,
    init_mode: InitMode,
) -> np.ndarray:
    """Generate a DG-free 3D initial coordinate seed for a single-component ``MolGraph``."""
    m = graph.n_atoms
    if m <= 1:
        return np.zeros((m, 3), dtype=np.float64)
    radii = np.asarray([covalent_radius_for_z(z) for z in graph.numbers], dtype=np.float64)
    if m == 2:
        return np.array([[0.0, 0.0, 0.0], [float(radii[0] + radii[1]), 0.0, 0.0]], dtype=np.float64)
    if init_mode == "random":
        scale = max(_RANDOM_RADIUS_SCALE * (2.0 * float(np.mean(radii))) * (m ** (1.0 / 3.0)), 0.8)
        coords = rng.normal(scale=scale, size=(m, 3))
        return np.asarray(coords - coords.mean(axis=0), dtype=np.float64)

    degrees = np.asarray([len(nbs) for nbs in graph.neighbor_lists], dtype=int)
    center = int(np.argmax(degrees))
    if degrees[center] == m - 1:
        coords = np.zeros((m, 3), dtype=np.float64)
        nbs = [idx for idx in range(m) if idx != center]
        dirs = _coordination_shell_directions(
            len(nbs), planar_cn4=(len(nbs) == 4 and trial_idx % 2 == 1)
        ) @ _random_rotation(rng)
        for k, nb in enumerate(nbs):
            jitter = rng.normal(scale=0.12, size=3) if trial_idx > 0 else np.zeros(3)
            coords[nb] = float(radii[center] + radii[nb]) * dirs[k] + jitter
        return np.asarray(coords - coords.mean(axis=0), dtype=np.float64)

    local_bonds = [(i, j) for i, j, _o in graph.bonds]
    coords = _laplacian_3d_coords(m, local_bonds, degrees, radii)
    coords += rng.normal(scale=_SPECTRAL_NOISE_SCALE * (1.0 + 0.15 * (trial_idx % 4)), size=(m, 3))
    if trial_idx % 2 == 1:
        _flatten_cn4_metals(coords, graph, rng)
    return np.asarray(coords - coords.mean(axis=0), dtype=np.float64)


def _precondition_seed(coords: np.ndarray, restraint: GraphRestraintModel) -> np.ndarray:
    """Stage 0 micro soft-core clearance (~1-2 ms) so MLIP starts inside its valid domain."""
    if restraint.n_atoms <= 2:
        return np.asarray(coords, dtype=np.float64).copy()
    x0 = np.asarray(coords, dtype=np.float64).reshape(-1)

    def _obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        e, g = restraint.energy_grad(
            x_flat.reshape(restraint.n_atoms, 3), w_topo=1.0, w_stereo=1.0, harmonic_bonds=True
        )
        return e, np.ascontiguousarray(g.reshape(-1))

    res = minimize(
        _obj,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": _PRECOND_MAXITER, "maxfun": _PRECOND_MAXFUN, "ftol": 1e-6},
    )
    cand = np.asarray(res.x, dtype=np.float64).reshape(restraint.n_atoms, 3)
    return (cand - cand.mean(axis=0)) if np.all(np.isfinite(cand)) else x0.reshape(-1, 3).copy()


def _sub_molgraph(graph: MolGraph, comp_indices: Sequence[int]) -> MolGraph:
    """Slice ``graph`` down to one connected component."""
    idx_list = [int(i) for i in comp_indices]
    g2l = {g: loc for loc, g in enumerate(idx_list)}
    return MolGraph(
        elements=[graph.elements[g] for g in idx_list],
        numbers=[graph.numbers[g] for g in idx_list],
        charges=[graph.charges[g] for g in idx_list],
        aromatic=[graph.aromatic[g] for g in idx_list],
        bond_orders={
            bond_key(g2l[i], g2l[j]): o
            for (i, j), o in graph.bond_orders.items()
            if i in g2l and j in g2l
        },
        chiral=[
            ChiralCenter(
                center=g2l[s.center],
                neighbors=(
                    g2l[s.neighbors[0]],
                    g2l[s.neighbors[1]],
                    g2l[s.neighbors[2]],
                    g2l[s.neighbors[3]],
                ),
            )
            for s in graph.chiral
            if s.center in g2l and all(nb in g2l for nb in s.neighbors)
        ],
        ez=[
            EZBond(
                ligand_a=g2l[s.ligand_a],
                anchor_a=g2l[s.anchor_a],
                anchor_b=g2l[s.anchor_b],
                ligand_b=g2l[s.ligand_b],
                kind=s.kind,
            )
            for s in graph.ez
            if all(a in g2l for a in (s.ligand_a, s.anchor_a, s.anchor_b, s.ligand_b))
        ],
        total_charge=int(sum(graph.charges[g] for g in idx_list)),
        implicit_h=[graph.implicit_h[g] for g in idx_list],
        atom_maps=[graph.atom_maps[g] for g in idx_list],
        isotopes=[graph.isotopes[g] for g in idx_list] if graph.isotopes else [],
    )


def _stage0_seeds(
    sub_graph: MolGraph,
    restraint: GraphRestraintModel,
    *,
    n_trials: int,
    seed: int,
    init_mode: InitMode,
) -> list[np.ndarray]:
    """Generate ``n_trials`` Stage-0 initial seeds via spectral/random or optional DG."""
    if init_mode == "dg":
        from famex.embed.dgeom import embed_coordinates, prepare_embed_context
        from famex.embed.typing import assign_parameters

        params = assign_parameters(sub_graph)
        context = prepare_embed_context(sub_graph, params)
        out: list[np.ndarray] = []
        for trial in range(n_trials):
            rng = np.random.default_rng((seed, trial))
            try:
                coords = embed_coordinates(
                    sub_graph, params, rng, deterministic=(trial == 0), context=context
                )
                if np.all(np.isfinite(coords)):
                    out.append(coords)
                    continue
            except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
                logger.debug(
                    "DG stage-0 seed trial %d failed, falling back to spectral: %s", trial, exc
                )
            raw = _spectral_seed_component(sub_graph, rng, trial_idx=trial, init_mode="spectral")
            out.append(_precondition_seed(raw, restraint))
        return out

    return [
        _precondition_seed(
            _spectral_seed_component(
                sub_graph,
                np.random.default_rng((seed, trial)),
                trial_idx=trial,
                init_mode=init_mode,
            ),
            restraint,
        )
        for trial in range(n_trials)
    ]


def _rank_component_trials(
    relaxed_atoms: Sequence[Any],
    energies: np.ndarray,
    valid: np.ndarray,
    sub_graph: MolGraph,
    config: MLIPEmbedConfig,
) -> list[tuple[np.ndarray, float, bool, bool]]:
    """Verify topology & stereo on relaxed trials and sort by ``(validity_bucket, energy)``."""
    expected_bonds = [(i, j) for i, j, _o in sub_graph.bonds]
    scored: list[tuple[int, float, np.ndarray, bool, bool]] = []
    for idx, atoms_i in enumerate(relaxed_atoms):
        pos = np.asarray(atoms_i.get_positions(), dtype=np.float64)
        if not is_valid_trial(bool(valid[idx]), float(energies[idx]), pos):
            continue
        pos = pos - pos.mean(axis=0)
        topo_ok = check_topology_preserved(atoms_i, expected_bonds)
        stereo_ok = check_stereo_preserved(pos, sub_graph)
        if (topo_ok or not config.preserve_topology) and (stereo_ok or not config.preserve_stereo):
            bucket = 0
        elif stereo_ok:
            bucket = 1
        elif topo_ok:
            bucket = 2
        else:
            bucket = 3
        scored.append((bucket, float(energies[idx]), pos, topo_ok, stereo_ok))
    if not scored:
        raise RuntimeError("MLIP embedding produced no finite geometries")
    scored.sort(key=lambda item: (item[0], item[1]))
    return [(pos, energy, topo_ok, stereo_ok) for _b, energy, pos, topo_ok, stereo_ok in scored]


def _embed_component_mlip(
    sub_graph: MolGraph,
    evaluator: BatchedMLIPEvaluator,
    *,
    n_trials: int,
    seed: int,
    spin: int | None,
    config: MLIPEmbedConfig,
) -> list[tuple[np.ndarray, float, bool, bool]]:
    """Embed one connected component on the MLIP PES; return ranked trial tuples."""
    template = Geometry(
        atoms=sub_graph.elements,
        positions=np.zeros((sub_graph.n_atoms, 3), dtype=float),
        charge=sub_graph.total_charge,
        mult=spin,
    )
    apply_isotope_masses(template, mass_numbers=sub_graph.isotopes)
    if sub_graph.n_atoms == 1:
        energies, _f, valid = evaluator.evaluate([template], properties=("energy",))
        if not (bool(valid[0]) and np.isfinite(float(energies[0]))):
            raise RuntimeError(
                f"MLIP evaluation failed for monoatomic component {sub_graph.elements[0]!r}"
            )
        e0 = float(energies[0])
        return [(np.zeros((1, 3), dtype=float), e0, True, True) for _ in range(n_trials)]

    restraint = GraphRestraintModel.from_molgraph(sub_graph)
    coords_cur = _stage0_seeds(
        sub_graph, restraint, n_trials=n_trials, seed=seed, init_mode=config.init_mode
    )

    if config.homotopy_steps_stage1 > 0:
        stage1_res = run_batched_fire(
            coords_cur,
            make_restrained_eval_fn(template, evaluator, restraint, w_topo=1.0, w_stereo=1.0),
            fmax=config.homotopy_fmax_stage1,
            max_steps=config.homotopy_steps_stage1,
            max_step=config.max_step,
        )
        coords_cur = [c for c, ok in zip(stage1_res.coords, stage1_res.valid, strict=True) if ok]
        if not coords_cur:
            raise RuntimeError("MLIP embedding produced no finite geometries")

    if sub_graph.chiral or sub_graph.ez:
        for idx, pos in enumerate(coords_cur):
            fixed = pos.copy()
            enforce_ez(fixed, sub_graph)
            if fix_chirality(fixed, sub_graph):
                enforce_ez(fixed, sub_graph)
            if not np.array_equal(fixed, pos) and np.all(np.isfinite(fixed)):
                coords_cur[idx] = fixed

    if config.homotopy_steps_stage2 > 0:
        stage2_res = run_batched_fire(
            coords_cur,
            make_restrained_eval_fn(template, evaluator, restraint, w_topo=0.25, w_stereo=0.25),
            fmax=config.homotopy_fmax_stage2,
            max_steps=config.homotopy_steps_stage2,
            max_step=config.max_step,
        )
        coords_cur = [c for c, ok in zip(stage2_res.coords, stage2_res.valid, strict=True) if ok]
        if not coords_cur:
            raise RuntimeError("MLIP embedding produced no finite geometries")

    polish_atoms = atoms_batch_from_coords(template, coords_cur)
    if config.polish_steps > 0:
        relaxed, energies, _conv, valid = relax_batch_unrestrained(
            polish_atoms,
            evaluator.calculator,
            fmax=config.polish_fmax,
            max_steps=config.polish_steps,
            max_step=config.max_step,
            evaluator=evaluator,
        )
    else:
        energies, _f, valid = evaluator.evaluate(polish_atoms, properties=("energy",))
        relaxed = polish_atoms
    return _rank_component_trials(relaxed, energies, valid, sub_graph, config)


def _build_mlip_geometry(
    graph: MolGraph,
    coords: np.ndarray,
    smiles: str,
    spin: int | None,
    bonds: list[list[int]],
    *,
    energy: float | None = None,
    topo_ok: bool | None = None,
    stereo_ok: bool | None = None,
) -> Geometry:
    """Wrap embedded coordinates in a :class:`Geometry` with full FAMEX metadata."""
    geom = to_geometry(
        smiles.strip(),
        graph.total_charge,
        graph.elements,
        coords,
        embedder="mlip",
        spin=spin,
        atom_maps=graph.atom_maps,
        bonds=bonds,
        isotopes=graph.isotopes,
    )
    if energy is not None:
        geom.energy = float(energy)
        geom.info["mlip_energy"] = float(energy)
    if topo_ok is not None:
        geom.info["topology_preserved"] = topo_ok
    if stereo_ok is not None:
        geom.info["stereo_preserved"] = stereo_ok
    return geom


def _prepare_embed_inputs(
    smiles: str,
    *,
    n_conf: int,
    seed: int,
    add_h: bool,
    spin: int | None,
) -> tuple[int, int, int | None, MolGraph, list[list[int]]]:
    n_conf = require_int_at_least("n_conf", n_conf, 1)
    seed = require_int_at_least("seed", seed, 0)
    resolved_spin = require_int_at_least("spin", spin, 1) if spin is not None else None
    graph = parse_smiles(smiles, add_h=add_h)
    components = graph.connected_components()
    if len(components) > 1 and resolved_spin is not None:
        raise ValueError(
            "Explicit spin cannot be unambiguously partitioned across disconnected fragments "
            "in embed_with_mlip(); embed each fragment individually with its own spin."
        )
    return n_conf, seed, resolved_spin, graph, components


def embed_with_mlip(
    smiles: str,
    *,
    calculator: Any,
    n_conf: int = 1,
    seed: int = 0,
    add_h: bool = True,
    spin: int | None = None,
    config: MLIPEmbedConfig | None = None,
) -> list[Geometry]:
    """Embed ``n_conf`` 3D geometries from SMILES via DG-free MLIP homotopy."""
    n_conf, seed, resolved_spin, graph, components = _prepare_embed_inputs(
        smiles, n_conf=n_conf, seed=seed, add_h=add_h, spin=spin
    )
    cfg = config if config is not None else MLIPEmbedConfig()

    evaluator = BatchedMLIPEvaluator(calculator)
    default_trials = max(8, 3 * n_conf) if evaluator.supports_batch else max(4, 2 * n_conf)
    n_trials = max(cfg.n_trials if cfg.n_trials is not None else default_trials, n_conf)

    comp_results = [
        _embed_component_mlip(
            _sub_molgraph(graph, comp),
            evaluator,
            n_trials=n_trials,
            seed=seed + _TRIAL_SEED_STRIDE * ci,
            spin=resolved_spin,
            config=cfg,
        )
        for ci, comp in enumerate(components)
    ]
    n_available = min(len(r) for r in comp_results)
    if n_available < n_conf:
        raise RuntimeError(
            f"MLIP embedding produced {n_available} valid conformer(s) for {smiles!r}; "
            f"requested {n_conf}"
        )

    bonds = serialize_bonds(graph.bond_orders)
    geometries: list[Geometry] = []
    any_topo_warn = any_stereo_warn = False
    for rank in range(n_conf):
        if len(components) == 1:
            coords, total_e, topo_ok, stereo_ok = comp_results[0][rank]
        else:
            pieces = [(comp, comp_results[ci][rank][0]) for ci, comp in enumerate(components)]
            coords = pack_fragments_along_x(graph.n_atoms, graph.numbers, pieces)
            total_e = float(sum(comp_results[ci][rank][1] for ci in range(len(components))))
            topo_ok = all(comp_results[ci][rank][2] for ci in range(len(components)))
            stereo_ok = all(comp_results[ci][rank][3] for ci in range(len(components)))
        any_topo_warn |= not topo_ok
        any_stereo_warn |= not stereo_ok
        geometries.append(
            _build_mlip_geometry(
                graph,
                coords,
                smiles,
                resolved_spin,
                bonds,
                energy=total_e,
                topo_ok=topo_ok,
                stereo_ok=stereo_ok,
            )
        )

    if any_topo_warn and cfg.preserve_topology:
        logger.warning("MLIP embedding for %s could not preserve all input graph bonds.", smiles)
    if any_stereo_warn and cfg.preserve_stereo:
        logger.warning("MLIP embedding for %s could not satisfy all annotated stereo.", smiles)
    return geometries


def embed_with_mlip_dry_run(
    smiles: str,
    *,
    n_conf: int = 1,
    seed: int = 0,
    add_h: bool = True,
    spin: int | None = None,
) -> list[Geometry]:
    """Validate SMILES and build Stage-0 spectral placeholder geometries without loading an MLIP."""
    n_conf, seed, resolved_spin, graph, components = _prepare_embed_inputs(
        smiles, n_conf=n_conf, seed=seed, add_h=add_h, spin=spin
    )
    bonds = serialize_bonds(graph.bond_orders)
    comp_seeds = [
        _stage0_seeds(
            sub_g,
            GraphRestraintModel.from_molgraph(sub_g),
            n_trials=n_conf,
            seed=seed + _TRIAL_SEED_STRIDE * ci,
            init_mode="spectral",
        )
        for ci, comp in enumerate(components)
        for sub_g in (_sub_molgraph(graph, comp),)
    ]
    out: list[Geometry] = []
    for idx in range(n_conf):
        if len(components) == 1:
            coords = comp_seeds[0][idx]
        else:
            pieces = [(comp, comp_seeds[ci][idx]) for ci, comp in enumerate(components)]
            coords = pack_fragments_along_x(graph.n_atoms, graph.numbers, pieces)
        out.append(_build_mlip_geometry(graph, coords, smiles, resolved_spin, bonds))
    return out


__all__ = [
    "InitMode",
    "MLIPEmbedConfig",
    "embed_with_mlip",
    "embed_with_mlip_dry_run",
]

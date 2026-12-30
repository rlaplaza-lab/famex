"""Batched MLIP global conformer search with symmetry-aware RMSD pruning and Boltzmann ranking."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.units import kB, kcal, mol

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.embed.dgeom import rotate_atoms, separate_clashes, split_bond_side
from famex.embed.mlip_embed import MLIPEmbedConfig, embed_with_mlip
from famex.embed.parse import MolGraph, parse_smiles
from famex.embed.restraints import (
    GraphRestraintModel,
    check_stereo_preserved,
    check_topology_preserved,
    make_restrained_eval_fn,
)
from famex.io.geometry import Geometry, serialize_bonds
from famex.io.reaction import covalent_radius_for_z, get_bonds
from famex.io.reaction_mapping import adjacency_lists
from famex.optimizers.batched_opt import (
    BatchedMLIPEvaluator,
    atoms_batch_from_coords,
    is_valid_trial,
    relax_batch_unrestrained,
    run_batched_fire,
)
from famex.utils.kabsch import kabsch_rmsd, proper_rotation_about_origin
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    bond_key,
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
)

logger = get_famex_logger(__name__)

ConformerSeedMethod = Literal["mlip", "pysmiles", "rdkit"]
ConformerSearchMode = Literal["funnel", "basin_hopping"]

_EV_TO_KCAL_MOL = float(mol / kcal)
_MAX_AUTOMORPHISMS = 256
_AUT_NODE_BUDGET = 20_000
_POLAR_H_PARENTS = frozenset({"O", "N", "S", "Se", "P"})
_SYMMETRIC_LEAF_ELEMENTS = frozenset({"H", "F", "Cl", "Br", "I"})
PRE_DEDUP_RMSD = 0.20
_CONFORMER_CLASH_MIN_DIST = 0.75
_DEFAULT_MAX_INIT = 64
# Heavy-heavy bond shorter than 90% of covalent radius sum indicates multiple bond order (C=C, C≡C, C=O, etc.).
_MULTIPLE_BOND_COVALENT_RATIO = 0.90


def _perceive_multiple_bond_orders_3d(
    template: Atoms,
    bonds: Sequence[tuple[int, int]],
) -> dict[tuple[int, int], float]:
    """Infer approximate bond orders (1.0 vs 2.0) from 3D heavy-atom bond lengths."""
    pos = np.asarray(template.get_positions(), dtype=float)
    nums = [int(z) for z in template.get_atomic_numbers()]
    orders: dict[tuple[int, int], float] = {}
    for raw_i, raw_j in bonds:
        key = bond_key(raw_i, raw_j)
        zi, zj = nums[key[0]], nums[key[1]]
        if zi == 1 or zj == 1:
            orders[key] = 1.0
            continue
        dist = float(np.linalg.norm(pos[key[0]] - pos[key[1]]))
        r_sum = covalent_radius_for_z(zi) + covalent_radius_for_z(zj)
        orders[key] = 2.0 if dist < _MULTIPLE_BOND_COVALENT_RATIO * r_sum else 1.0
    return orders


@dataclass(frozen=True)
class RotatableBond:
    """An acyclic rotatable bond with its downstream rigid branch indices."""

    atom_a: int
    atom_b: int
    branch_atoms: tuple[int, ...]


@dataclass(frozen=True)
class ConformerConfig:
    """Configuration for batched MLIP global conformer search.

    Notes
    -----
    Tight-stage deduplication merges two conformers only when both
    ``heavy_rmsd < rmsd_tol`` and ``|ΔE| <= energy_tol`` (CREST-style
    ``rthr`` + ``ethr`` semantics). Because heavy-atom RMSD excludes
    hydrogens, a positive ``energy_tol`` preserves distinct polar-H and
    intramolecular hydrogen-bond conformers regardless of molecule size,
    while the default ``0.005`` eV (~0.12 kcal/mol) absorbs residual
    optimization noise at ``tight_fmax = 0.05`` eV/Å. Coarse and
    basin-hopping stages always deduplicate with ``energy_tol = 0.0``
    (pure heavy-atom RMSD). Pass ``energy_tol = 0.0`` to enforce strict
    heavy-atom RMSD-only deduplication at the tight stage as well.
    """

    n_conf: int = 10
    n_init: int | None = None
    seed_method: ConformerSeedMethod = "mlip"
    search_mode: ConformerSearchMode = "funnel"
    energy_window: float = 0.25
    rmsd_tol: float = 0.25
    energy_tol: float = 0.005
    coarse_fmax: float = 0.15
    coarse_steps: int = 100
    guard_steps: int = 20
    tight_fmax: float = 0.05
    tight_steps: int = 150
    max_tight: int | None = None
    max_step: float = 0.18
    temperature: float = STANDARD_TEMPERATURE_K
    preserve_topology: bool = True
    preserve_stereo: bool = True
    include_polar_h: bool = True
    max_basin_rounds: int = 4
    stall_rounds: int = 2
    basin_batch_size: int = 12
    spin: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        require_int_at_least("n_conf", self.n_conf, 1)
        if self.n_init is not None:
            require_int_at_least("n_init", self.n_init, 1)
        if self.seed_method not in {"mlip", "pysmiles", "rdkit"}:
            raise ValueError(
                f"Unknown seed_method {self.seed_method!r}. Choose from: mlip, pysmiles, rdkit"
            )
        if self.search_mode not in {"funnel", "basin_hopping"}:
            raise ValueError(
                f"Unknown search_mode {self.search_mode!r}. Choose from: funnel, basin_hopping"
            )
        require_non_negative_float("energy_window", self.energy_window)
        require_non_negative_float("rmsd_tol", self.rmsd_tol)
        require_non_negative_float("energy_tol", self.energy_tol)
        require_positive_float("coarse_fmax", self.coarse_fmax)
        require_int_at_least("coarse_steps", self.coarse_steps, 0)
        require_int_at_least("guard_steps", self.guard_steps, 0)
        require_positive_float("tight_fmax", self.tight_fmax)
        require_int_at_least("tight_steps", self.tight_steps, 0)
        if self.max_tight is not None:
            require_int_at_least("max_tight", self.max_tight, 1)
        require_positive_float("max_step", self.max_step)
        require_positive_float("temperature", self.temperature)
        require_int_at_least("max_basin_rounds", self.max_basin_rounds, 1)
        require_int_at_least("stall_rounds", self.stall_rounds, 1)
        require_int_at_least("basin_batch_size", self.basin_batch_size, 1)
        if self.spin is not None:
            require_int_at_least("spin", self.spin, 1)
        require_int_at_least("seed", self.seed, 0)


@dataclass(frozen=True)
class ConformerEnsemble:
    """Ranked conformer ensemble with MLIP energies and Boltzmann weights."""

    conformers: list[Geometry]
    energies: np.ndarray
    boltzmann_weights: np.ndarray
    n_generated: int
    n_rejected_topology: int
    n_rejected_stereo: int
    n_pruned_duplicates: int
    n_pruned_energy_window: int = 0
    n_failed_optimization: int = 0
    n_truncated: int = 0
    n_opt_steps: int = 0
    converged: bool = True


def _is_symmetric_terminal_group(
    center: int, blocked: int, symbols: Sequence[str], adj: Sequence[Sequence[int]]
) -> bool:
    leaves = [nb for nb in adj[center] if nb != blocked]
    return (
        len(leaves) >= 3
        and len({symbols[nb] for nb in leaves}) == 1
        and all(len(adj[nb]) == 1 and symbols[nb] in _SYMMETRIC_LEAF_ELEMENTS for nb in leaves)
    )


def identify_rotatable_bonds(
    n_atoms: int,
    symbols: Sequence[str],
    bonds: Sequence[tuple[int, int]],
    *,
    bond_orders: Mapping[tuple[int, int], float] | None = None,
    include_polar_h: bool = True,
) -> list[RotatableBond]:
    """Identify acyclic rotatable single bonds and their smaller downstream branch."""
    if n_atoms < 4 or not bonds:
        return []
    adj = [tuple(sorted(nbs)) for nbs in adjacency_lists(n_atoms, bonds)]
    rotatable: list[RotatableBond] = []
    for raw_i, raw_j in sorted({bond_key(i, j) for i, j in bonds}):
        if bond_orders is not None and float(bond_orders.get(bond_key(raw_i, raw_j), 1.0)) > 1.25:
            continue
        if len(adj[raw_i]) <= 1 or len(adj[raw_j]) <= 1:
            continue
        side_j, is_bridge = split_bond_side(adj, raw_j, raw_i)
        if (
            not is_bridge
            or _is_symmetric_terminal_group(raw_i, raw_j, symbols, adj)
            or _is_symmetric_terminal_group(raw_j, raw_i, symbols, adj)
        ):
            continue

        heavy_i = [nb for nb in adj[raw_i] if nb != raw_j and symbols[nb] != "H"]
        heavy_j = [nb for nb in adj[raw_j] if nb != raw_i and symbols[nb] != "H"]
        if not heavy_i or not heavy_j:
            ends = (
                (raw_i, raw_j)
                if (not heavy_i and not heavy_j)
                else (raw_i if not heavy_i else raw_j,)
            )
            if not (include_polar_h and any(symbols[end] in _POLAR_H_PARENTS for end in ends)):
                continue

        side_i, _ = split_bond_side(adj, raw_i, raw_j)
        a_idx, b_idx, branch = (
            (raw_i, raw_j, sorted(side_j))
            if len(side_j) <= len(side_i)
            else (raw_j, raw_i, sorted(side_i))
        )
        rotatable.append(RotatableBond(atom_a=a_idx, atom_b=b_idx, branch_atoms=tuple(branch)))
    return rotatable


def _heavy_graph_color_classes(
    symbols: Sequence[str],
    bonds: Sequence[tuple[int, int]],
    heavy: Sequence[int],
) -> tuple[list[set[int]], list[Any], dict[Any, list[int]]]:
    g2l = {g: loc for loc, g in enumerate(heavy)}
    m = len(heavy)
    h_adj: list[set[int]] = [set() for _ in range(m)]
    h_count = [0] * m
    for i, j in bonds:
        if i in g2l and j in g2l:
            h_adj[g2l[i]].add(g2l[j])
            h_adj[g2l[j]].add(g2l[i])
        elif i in g2l and symbols[j] == "H":
            h_count[g2l[i]] += 1
        elif j in g2l and symbols[i] == "H":
            h_count[g2l[j]] += 1
    raw_colors: list[Any] = [(symbols[heavy[i]], len(h_adj[i]), h_count[i]) for i in range(m)]
    palette: dict[Any, int] = {}
    colors: list[Any] = [palette.setdefault(c, len(palette)) for c in raw_colors]
    prev_count = 0
    while len(palette) > prev_count and len(palette) < m:
        prev_count = len(palette)
        sigs = [(colors[i], tuple(sorted(colors[nb] for nb in h_adj[i]))) for i in range(m)]
        palette = {}
        colors = [palette.setdefault(s, len(palette)) for s in sigs]
    classes: dict[Any, list[int]] = defaultdict(list)
    for node_idx, col in enumerate(colors):
        classes[col].append(node_idx)
    return h_adj, colors, classes


def compute_heavy_automorphisms(
    symbols: Sequence[str],
    bonds: Sequence[tuple[int, int]],
    *,
    max_automorphisms: int = _MAX_AUTOMORPHISMS,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return ``(heavy_indices, list_of_local_permutations)`` for heavy-atom graph symmetry."""
    heavy = [i for i, sym in enumerate(symbols) if sym != "H"]
    if len(heavy) < 2:
        idx = np.asarray(heavy or list(range(len(symbols))), dtype=np.intp)
        return idx, [np.arange(len(idx), dtype=np.intp)]

    h_arr = np.asarray(heavy, dtype=np.intp)
    m = len(heavy)
    h_adj, colors, classes = _heavy_graph_color_classes(symbols, bonds, heavy)
    order = sorted(range(m), key=lambda i: (len(classes[colors[i]]), -len(h_adj[i]), i))
    pos_of = {node: depth for depth, node in enumerate(order)}
    prev_nbs = [[nb for nb in h_adj[u] if pos_of[nb] < d] for d, u in enumerate(order)]

    mapping, used = [-1] * m, [False] * m
    automorphisms: list[np.ndarray] = []
    nodes_visited = 0
    truncated = False

    def _dfs(depth: int) -> None:
        nonlocal nodes_visited, truncated
        nodes_visited += 1
        if nodes_visited > _AUT_NODE_BUDGET or len(automorphisms) >= max_automorphisms:
            truncated = True
            return
        if depth == m:
            automorphisms.append(np.asarray(mapping, dtype=np.intp).copy())
            return
        u = order[depth]
        req = [mapping[nb] for nb in prev_nbs[depth]]
        for v in classes[colors[u]]:
            if used[v] or any(rnb not in h_adj[v] for rnb in req):
                continue
            used[v] = True
            mapping[u] = v
            _dfs(depth + 1)
            mapping[u] = -1
            used[v] = False
            if truncated:
                return

    _dfs(0)
    if truncated:
        logger.warning(
            "Heavy-atom automorphism search truncated at %d permutations (%d nodes); "
            "symmetry-equivalent conformers may not be fully deduplicated.",
            len(automorphisms),
            nodes_visited,
        )
    return h_arr, automorphisms or [np.arange(m, dtype=np.intp)]


def symmetry_aware_rmsd(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    heavy_indices: np.ndarray,
    automorphisms: Sequence[np.ndarray],
) -> float:
    """Minimum Kabsch heavy-atom RMSD over graph automorphisms."""
    if heavy_indices.size == 0:
        return kabsch_rmsd(pos_a, pos_b)
    pa, pb = pos_a[heavy_indices], pos_b[heavy_indices]
    if len(pa) <= 1:
        return kabsch_rmsd(pa, pb)
    pa_c = np.asarray(pa, dtype=float) - np.mean(pa, axis=0)
    pb_c = np.asarray(pb, dtype=float) - np.mean(pb, axis=0)
    perms = np.asarray(automorphisms, dtype=np.intp)
    if perms.size == 0:
        return kabsch_rmsd(pa_c, pb_c)
    if len(perms) == 1:
        pb_p = pb_c[perms[0]]
        diff = pb_p @ proper_rotation_about_origin(pa_c, pb_p) - pa_c
        return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    pb_all = pb_c[perms]
    cov = np.einsum("kni,nj->kij", pb_all, pa_c)
    if not np.all(np.isfinite(cov)):
        raise ValueError("Kabsch rotation received non-finite coordinates")
    v, s, wt = np.linalg.svd(cov)
    sign = np.where(np.linalg.det(v @ wt) < 0.0, -1.0, 1.0)
    best_k = int(np.argmax(s[:, 0] + s[:, 1] + sign * s[:, 2]))
    rot_best = v[best_k] @ np.diag([1.0, 1.0, float(sign[best_k])]) @ wt[best_k]
    diff = pb_all[best_k] @ rot_best - pa_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _latin_hypercube_angles(n_samples: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    if n_samples <= 0 or n_dims <= 0:
        return np.empty((n_samples, n_dims), dtype=np.float64)
    out = np.empty((n_samples, n_dims), dtype=np.float64)
    for dim in range(n_dims):
        strata = (np.arange(n_samples, dtype=np.float64) + rng.uniform(size=n_samples)) / n_samples
        rng.shuffle(strata)
        out[:, dim] = (2.0 * strata - 1.0) * math.pi
    return out


def _apply_torsion_deltas(
    coords: np.ndarray, rot_bonds: Sequence[RotatableBond], deltas: np.ndarray
) -> np.ndarray:
    out = np.asarray(coords, dtype=np.float64).copy()
    for bond, delta in zip(rot_bonds, deltas, strict=True):
        if abs(float(delta)) >= 1e-6:
            rotate_atoms(
                out,
                bond.branch_atoms,
                out[bond.atom_a],
                out[bond.atom_b] - out[bond.atom_a],
                float(delta),
            )
    separate_clashes(out, min_dist=_CONFORMER_CLASH_MIN_DIST)
    return np.asarray(out - out.mean(axis=0), dtype=np.float64)


def _compute_boltzmann_weights(energies_ev: np.ndarray, temperature: float) -> np.ndarray:
    if energies_ev.size == 0:
        return np.empty(0, dtype=np.float64)
    shifted = energies_ev - float(np.min(energies_ev))
    exps = np.exp(-np.clip(shifted / max(float(kB * temperature), 1e-12), 0.0, 700.0))
    total = float(np.sum(exps))
    return exps / total if total > 0.0 else np.full(energies_ev.size, 1.0 / energies_ev.size)


def _deduplicate_candidates(
    candidates: Sequence[tuple[float, np.ndarray]],
    *,
    heavy_indices: np.ndarray,
    automorphisms: Sequence[np.ndarray],
    rmsd_tol: float,
    energy_tol: float,
    energy_window: float,
) -> tuple[list[tuple[float, np.ndarray]], int, int]:
    """Deduplicate sorted ``(energy, coords)`` entries by energy window + (dE, sym-RMSD)."""
    from famex.utils.kabsch import greedy_rmsd_dedup

    if not candidates:
        return [], 0, 0
    ordered = sorted(candidates, key=lambda item: item[0])
    return greedy_rmsd_dedup(
        ordered,
        lambda a, b: symmetry_aware_rmsd(a[1], b[1], heavy_indices, automorphisms),
        rmsd_tol,
        energy_fn=lambda item: item[0],
        energy_tol=energy_tol,
        energy_window=energy_window,
    )


def _seed_pool_from_base(
    base_coords_list: Sequence[np.ndarray],
    rot_bonds: Sequence[RotatableBond],
    n_init: int,
    rng: np.random.Generator,
    heavy_indices: np.ndarray,
    automorphisms: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Expand base 3D structures into ``n_init`` pre-deduplicated conformational seeds."""
    from famex.utils.kabsch import greedy_rmsd_dedup

    pool = [np.asarray(c, dtype=np.float64).copy() for c in base_coords_list]
    needed = max(0, n_init - len(pool))
    if needed > 0 and rot_bonds:
        angles = _latin_hypercube_angles(needed, len(rot_bonds), rng)
        for i in range(needed):
            pool.append(
                _apply_torsion_deltas(pool[i % len(base_coords_list)], rot_bonds, angles[i])
            )
    elif needed > 0:
        for i in range(needed):
            cand = pool[i % len(base_coords_list)] + rng.normal(scale=0.18, size=pool[0].shape)
            separate_clashes(cand, min_dist=_CONFORMER_CLASH_MIN_DIST)
            pool.append(cand - cand.mean(axis=0))

    finite_initial = [pos for pos in pool[:n_init] if np.all(np.isfinite(pos))]
    if not finite_initial:
        raise RuntimeError("Conformer seeding produced no finite coordinates")
    kept, _n_dups, _n_win = greedy_rmsd_dedup(
        finite_initial,
        lambda a, b: symmetry_aware_rmsd(a, b, heavy_indices, automorphisms),
        PRE_DEDUP_RMSD,
    )
    return kept


def _relax_and_filter_batch(
    coords_batch: Sequence[np.ndarray],
    template: Geometry,
    evaluator: BatchedMLIPEvaluator,
    restraint: GraphRestraintModel,
    expected_bonds: Sequence[tuple[int, int]],
    graph: MolGraph | None,
    config: ConformerConfig,
    *,
    guard_steps: int | None = None,
    relax_steps: int | None = None,
    relax_fmax: float | None = None,
    rejected_out: list[tuple[float, np.ndarray, bool]] | None = None,
) -> tuple[list[tuple[float, np.ndarray]], int, int, int, int, bool]:
    """Run optional guarded relax + unrestrained relax + topology/stereo filtering.

    Returns ``(accepted, n_rej_topo, n_rej_stereo, n_failed_opt, n_opt_steps, best_converged)``.
    """
    if not coords_batch:
        return [], 0, 0, 0, 0, False
    eff_guard = config.guard_steps if guard_steps is None else guard_steps
    eff_steps = config.coarse_steps if relax_steps is None else relax_steps
    eff_fmax = config.coarse_fmax if relax_fmax is None else relax_fmax

    n_opt_steps = 0
    n_failed_opt = 0
    cur_coords = [np.asarray(c, dtype=np.float64).copy() for c in coords_batch]
    if eff_guard > 0 and expected_bonds:
        guarded = run_batched_fire(
            cur_coords,
            make_restrained_eval_fn(template, evaluator, restraint, w_topo=0.5, w_stereo=0.5),
            fmax=max(eff_fmax, 0.25),
            max_steps=eff_guard,
            max_step=config.max_step,
        )
        n_opt_steps += int(np.sum(guarded.steps))
        n_failed_opt += int(np.sum(~guarded.valid))
        cur_coords = [c for c, ok in zip(guarded.coords, guarded.valid, strict=True) if ok]
        if not cur_coords:
            return [], 0, 0, n_failed_opt, n_opt_steps, False

    atoms_batch = atoms_batch_from_coords(template, cur_coords)
    if eff_steps > 0:
        unrestrained_steps: list[int] = []
        relaxed, energies, conv_flags, valid = relax_batch_unrestrained(
            atoms_batch,
            evaluator.calculator,
            fmax=eff_fmax,
            max_steps=eff_steps,
            max_step=config.max_step,
            evaluator=evaluator,
            steps_out=unrestrained_steps,
        )
        n_opt_steps += sum(unrestrained_steps)
    else:
        energies, _f, valid = evaluator.evaluate(atoms_batch, properties=("energy",))
        conv_flags = np.zeros(len(atoms_batch), dtype=bool)
        relaxed = atoms_batch

    accepted: list[tuple[float, np.ndarray]] = []
    accepted_conv: list[tuple[float, bool]] = []
    n_rej_topo = n_rej_stereo = 0
    for idx, atoms_i in enumerate(relaxed):
        pos = np.asarray(atoms_i.get_positions(), dtype=np.float64)
        if not is_valid_trial(bool(valid[idx]), float(energies[idx]), pos):
            n_failed_opt += 1
            continue
        centered = pos - pos.mean(axis=0)
        e_val = float(energies[idx])
        conv_flag = bool(conv_flags[idx])
        if (
            config.preserve_topology
            and expected_bonds
            and not check_topology_preserved(atoms_i, expected_bonds)
        ):
            n_rej_topo += 1
            if rejected_out is not None:
                rejected_out.append((e_val, centered, conv_flag))
            continue
        if (
            config.preserve_stereo
            and graph is not None
            and (graph.chiral or graph.ez)
            and not check_stereo_preserved(pos, graph)
        ):
            n_rej_stereo += 1
            if rejected_out is not None:
                rejected_out.append((e_val, centered, conv_flag))
            continue
        accepted.append((e_val, centered))
        accepted_conv.append((e_val, conv_flag))
    best_converged = min(accepted_conv, key=lambda item: item[0])[1] if accepted_conv else False
    return accepted, n_rej_topo, n_rej_stereo, n_failed_opt, n_opt_steps, best_converged


def _embed_smiles_seeds(
    smiles: str,
    calculator: Any,
    cfg: ConformerConfig,
    *,
    spin: int | None = None,
    embed_config: MLIPEmbedConfig | None = None,
) -> list[Geometry]:
    n_base = min(max(4, cfg.n_conf), 8)
    if cfg.n_init is not None:
        n_base = min(n_base, cfg.n_init)
    if cfg.seed_method == "mlip":
        embed_cfg = (
            embed_config
            if embed_config is not None
            else MLIPEmbedConfig(
                n_trials=max(n_base + 2, 2 * n_base),
                homotopy_steps_stage1=45,
                homotopy_steps_stage2=25,
                polish_steps=0,
                preserve_topology=cfg.preserve_topology,
                preserve_stereo=cfg.preserve_stereo,
            )
        )
        return embed_with_mlip(
            smiles, calculator=calculator, n_conf=n_base, seed=cfg.seed, spin=spin, config=embed_cfg
        )
    from famex.embed.api import embed_smiles

    return embed_smiles(smiles, n_conf=n_base, seed=cfg.seed, embedder=cfg.seed_method, spin=spin)


def _prepare_base_inputs(
    structure_or_smiles: str | Atoms,
    calculator: Any,
    cfg: ConformerConfig,
    *,
    reseed_from_smiles: bool = False,
    spin: int | None = None,
    embed_config: MLIPEmbedConfig | None = None,
) -> tuple[Geometry, list[np.ndarray], list[tuple[int, int]], MolGraph | None]:
    """Parse SMILES or wrap 3D ``Atoms`` into template, base coords, bonds, and optional graph."""
    eff_spin = spin if spin is not None else cfg.spin
    if isinstance(structure_or_smiles, str):
        smiles = structure_or_smiles.strip()
        graph = parse_smiles(smiles, add_h=True)
        seed_spin = (
            eff_spin if (eff_spin is not None and len(graph.connected_components()) == 1) else None
        )
        base_geoms = _embed_smiles_seeds(
            smiles, calculator, cfg, spin=seed_spin, embed_config=embed_config
        )
        template = base_geoms[0].copy()
        if eff_spin is not None:
            template.mult = int(eff_spin)
        return (
            template,
            [np.asarray(g.get_positions(), dtype=np.float64) for g in base_geoms],
            [(i, j) for i, j, _o in graph.bonds],
            graph,
        )

    base = (
        structure_or_smiles.copy()
        if isinstance(structure_or_smiles, Geometry)
        else Geometry(ase_atoms=structure_or_smiles)
    )
    if eff_spin is not None:
        base.mult = int(eff_spin)
    recovered_graph: MolGraph | None = None
    raw_smiles = base.info.get("smiles") if isinstance(getattr(base, "info", None), dict) else None
    smiles_str = raw_smiles.strip() if isinstance(raw_smiles, str) else ""
    base_symbols = list(base.get_chemical_symbols())
    base_bonds = get_bonds(base)
    if smiles_str:
        try:
            cand = parse_smiles(smiles_str, add_h=True)
            if (
                cand.n_atoms == len(base)
                and cand.elements == base_symbols
                and [(i, j) for i, j, _o in cand.bonds] == base_bonds
            ):
                recovered_graph = cand
        except (ValueError, RuntimeError, ImportError) as exc:
            logger.debug("Could not recover MolGraph from info['smiles'] %r: %s", smiles_str, exc)
            recovered_graph = None
    bonds = base_bonds
    base.info["bonds"] = serialize_bonds(bonds)
    base_coords = [np.asarray(base.get_positions(), dtype=np.float64)]
    if reseed_from_smiles and recovered_graph is not None:
        from famex.core.charge_spin import extract_charge_spin_from_atoms

        _c, raw_s, _c_pres, s_pres = extract_charge_spin_from_atoms(base, return_presence=True)
        resolved_s = eff_spin if eff_spin is not None else (raw_s if s_pres else None)
        seed_spin = (
            resolved_s
            if resolved_s is not None
            and resolved_s >= 1
            and len(recovered_graph.connected_components()) == 1
            else None
        )
        reseeded = _embed_smiles_seeds(
            smiles_str, calculator, cfg, spin=seed_spin, embed_config=embed_config
        )
        base_coords.extend(
            np.asarray(g.get_positions(), dtype=np.float64)
            for g in reseeded
            if list(g.get_chemical_symbols()) == base_symbols and get_bonds(g) == bonds
        )
    return base, base_coords, bonds, recovered_graph


def _run_basin_hopping(
    survivors: list[tuple[float, np.ndarray]],
    rot_bonds: Sequence[RotatableBond],
    template: Geometry,
    evaluator: BatchedMLIPEvaluator,
    restraint: GraphRestraintModel,
    expected_bonds: Sequence[tuple[int, int]],
    graph: MolGraph | None,
    heavy_indices: np.ndarray,
    automorphisms: Sequence[np.ndarray],
    cfg: ConformerConfig,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, np.ndarray]], int, int, int, int, int, int, int]:
    """Run iterative Boltzmann-weighted torsion-kick basin-hopping rounds."""
    n_gen = n_rt = n_rs = n_failed = n_pruned = n_window = n_opt_steps = stalls = 0
    for _ in range(cfg.max_basin_rounds):
        probs = _compute_boltzmann_weights(
            np.asarray([e for e, _p in survivors], dtype=np.float64), max(cfg.temperature, 500.0)
        )
        kicks: list[np.ndarray] = []
        for _k in range(cfg.basin_batch_size):
            parent = survivors[int(rng.choice(len(survivors), p=probs))][1]
            if rot_bonds:
                deltas = np.zeros(len(rot_bonds), dtype=np.float64)
                n_kick = min(len(rot_bonds), int(rng.integers(1, min(3, len(rot_bonds)) + 1)))
                deltas[rng.choice(len(rot_bonds), size=n_kick, replace=False)] = rng.uniform(
                    -math.pi, math.pi, size=n_kick
                )
                kicks.append(_apply_torsion_deltas(parent, rot_bonds, deltas))
            else:
                cand = parent + rng.normal(scale=0.22, size=parent.shape)
                separate_clashes(cand, min_dist=_CONFORMER_CLASH_MIN_DIST)
                kicks.append(cand - cand.mean(axis=0))

        n_gen += len(kicks)
        new_ok, r_t, r_s, r_fail, r_steps, _r_conv = _relax_and_filter_batch(
            kicks, template, evaluator, restraint, expected_bonds, graph, cfg
        )
        n_rt += r_t
        n_rs += r_s
        n_failed += r_fail
        n_opt_steps += r_steps
        prev_len, prev_emin = len(survivors), survivors[0][0]
        merged, pruned_r, window_r = _deduplicate_candidates(
            [*survivors, *new_ok],
            heavy_indices=heavy_indices,
            automorphisms=automorphisms,
            rmsd_tol=cfg.rmsd_tol,
            energy_tol=0.0,
            energy_window=cfg.energy_window,
        )
        n_pruned += pruned_r
        n_window += window_r
        improved = len(merged) > prev_len or (
            bool(merged) and merged[0][0] < prev_emin - cfg.energy_tol
        )
        survivors = merged
        stalls = 0 if improved else stalls + 1
        if stalls >= cfg.stall_rounds or not survivors:
            break
    return survivors, n_gen, n_rt, n_rs, n_failed, n_pruned, n_window, n_opt_steps


def _build_ensemble(
    selected: Sequence[tuple[float, np.ndarray]],
    template: Geometry,
    temperature: float,
    *,
    n_generated: int,
    n_rejected_topology: int,
    n_rejected_stereo: int,
    n_pruned_duplicates: int,
    n_pruned_energy_window: int = 0,
    n_failed_optimization: int = 0,
    n_truncated: int = 0,
    n_opt_steps: int = 0,
    converged: bool = True,
) -> ConformerEnsemble:
    energies = np.asarray([e for e, _p in selected], dtype=np.float64)
    weights = _compute_boltzmann_weights(energies, temperature)
    e0 = float(energies[0]) if energies.size > 0 else 0.0
    out_geoms: list[Geometry] = []
    for rank, ((energy, pos), weight) in enumerate(zip(selected, weights, strict=True)):
        geom = template.copy()
        geom.calc = None
        geom.set_positions(pos, apply_constraint=False)
        geom.energy = float(energy)
        rel_ev = float(energy - e0)
        geom.info.update(
            {
                "energy": float(energy),
                "rel_energy_ev": rel_ev,
                "rel_energy_kcal": rel_ev * _EV_TO_KCAL_MOL,
                "boltzmann_weight": float(weight),
                "conformer_rank": rank,
            }
        )
        out_geoms.append(geom)
    return ConformerEnsemble(
        conformers=out_geoms,
        energies=energies,
        boltzmann_weights=weights,
        n_generated=n_generated,
        n_rejected_topology=n_rejected_topology,
        n_rejected_stereo=n_rejected_stereo,
        n_pruned_duplicates=n_pruned_duplicates,
        n_pruned_energy_window=n_pruned_energy_window,
        n_failed_optimization=n_failed_optimization,
        n_truncated=n_truncated,
        n_opt_steps=n_opt_steps,
        converged=converged,
    )


def generate_conformers(
    structure_or_smiles: str | Atoms,
    *,
    calculator: Any,
    config: ConformerConfig | None = None,
    reseed_from_smiles: bool = False,
    spin: int | None = None,
    embed_config: MLIPEmbedConfig | None = None,
) -> ConformerEnsemble:
    """Generate a ranked, deduplicated MLIP conformer ensemble from SMILES or 3D Atoms.

    Returns at most ``config.n_conf`` unique conformers within ``config.energy_window``.
    """
    cfg = config if config is not None else ConformerConfig()
    resolved_spin = require_int_at_least("spin", spin, 1) if spin is not None else cfg.spin
    rng = np.random.default_rng(cfg.seed)
    evaluator = BatchedMLIPEvaluator(calculator)

    template, base_coords, expected_bonds, graph = _prepare_base_inputs(
        structure_or_smiles,
        calculator,
        cfg,
        reseed_from_smiles=reseed_from_smiles,
        spin=resolved_spin,
        embed_config=embed_config,
    )
    symbols = list(template.get_chemical_symbols())
    if graph is None:
        perceived_orders = _perceive_multiple_bond_orders_3d(template, expected_bonds)
        if cfg.preserve_stereo:
            logger.warning(
                "No molecular graph/SMILES available for 3D input; chiral and E/Z "
                "stereochemistry cannot be enforced during conformer search."
            )
        else:
            logger.info(
                "No molecular graph/SMILES available for 3D input; using 3D bond-length "
                "heuristic to exclude multiple bonds from torsion seeding."
            )
    else:
        perceived_orders = graph.bond_orders
    rot_bonds = identify_rotatable_bonds(
        len(template),
        symbols,
        expected_bonds,
        bond_orders=perceived_orders,
        include_polar_h=cfg.include_polar_h,
    )
    heavy_indices, automorphisms = compute_heavy_automorphisms(symbols, expected_bonds)
    restraint = (
        GraphRestraintModel.from_molgraph(graph)
        if graph is not None
        else GraphRestraintModel([int(z) for z in template.get_atomic_numbers()], expected_bonds)
    )

    n_init = (
        cfg.n_init
        if cfg.n_init is not None
        else min(_DEFAULT_MAX_INIT, max(4 * cfg.n_conf, 8 * (len(rot_bonds) + 1)))
    )
    seed_pool = _seed_pool_from_base(
        base_coords, rot_bonds, n_init, rng, heavy_indices, automorphisms
    )
    n_generated = len(seed_pool)

    eff_cfg = cfg
    coarse_rejected: list[tuple[float, np.ndarray, bool]] = []
    (
        coarse_ok,
        n_rej_topo,
        n_rej_stereo,
        n_failed_opt,
        n_opt_steps,
        best_converged,
    ) = _relax_and_filter_batch(
        seed_pool,
        template,
        evaluator,
        restraint,
        expected_bonds,
        graph,
        eff_cfg,
        rejected_out=coarse_rejected,
    )
    if not coarse_ok and (n_rej_topo > 0 or n_rej_stereo > 0) and coarse_rejected:
        logger.warning(
            "All conformers failed topology/stereo checks; relaxing filters for fallback."
        )
        eff_cfg = replace(cfg, preserve_topology=False, preserve_stereo=False)
        coarse_ok = [(e, pos) for e, pos, _conv in coarse_rejected]
        best_converged = min(coarse_rejected, key=lambda item: item[0])[2]

    survivors, n_pruned, n_window = _deduplicate_candidates(
        coarse_ok,
        heavy_indices=heavy_indices,
        automorphisms=automorphisms,
        rmsd_tol=cfg.rmsd_tol,
        energy_tol=0.0,
        energy_window=cfg.energy_window,
    )
    if cfg.search_mode == "basin_hopping" and survivors:
        survivors, bh_gen, bh_rt, bh_rs, bh_fail, bh_pruned, bh_window, bh_steps = (
            _run_basin_hopping(
                survivors,
                rot_bonds,
                template,
                evaluator,
                restraint,
                expected_bonds,
                graph,
                heavy_indices,
                automorphisms,
                eff_cfg,
                rng,
            )
        )
        n_generated += bh_gen
        n_rej_topo += bh_rt
        n_rej_stereo += bh_rs
        n_failed_opt += bh_fail
        n_pruned += bh_pruned
        n_window += bh_window
        n_opt_steps += bh_steps

    n_truncated = 0
    max_tight = cfg.max_tight if cfg.max_tight is not None else max(2 * cfg.n_conf, 16)
    to_tight = survivors[:max_tight]
    if to_tight and cfg.tight_steps > 0:
        tight_cands, t_rt, t_rs, t_fail, t_steps, tight_conv = _relax_and_filter_batch(
            [p for _e, p in to_tight],
            template,
            evaluator,
            restraint,
            expected_bonds,
            graph,
            eff_cfg,
            guard_steps=0,
            relax_steps=cfg.tight_steps,
            relax_fmax=cfg.tight_fmax,
        )
        n_rej_topo += t_rt
        n_rej_stereo += t_rs
        n_failed_opt += t_fail
        n_opt_steps += t_steps
        if tight_cands:
            n_truncated += max(0, len(survivors) - len(to_tight))
            best_converged = tight_conv
            # Tight stage applies CREST-style (rmsd_tol AND energy_tol) so
            # polar-H / intramolecular H-bond rotamers with identical heavy
            # scaffolds are preserved; users may set energy_tol=0.0 for strict
            # heavy-atom RMSD-only deduplication.
            survivors, pruned_t, window_t = _deduplicate_candidates(
                tight_cands,
                heavy_indices=heavy_indices,
                automorphisms=automorphisms,
                rmsd_tol=cfg.rmsd_tol,
                energy_tol=cfg.energy_tol,
                energy_window=cfg.energy_window,
            )
            n_pruned += pruned_t
            n_window += window_t
        else:
            best_converged = False
            logger.warning(
                "All tight conformer relaxations failed validation; returning coarse survivors."
            )

    selected = survivors[: cfg.n_conf]
    n_truncated += max(0, len(survivors) - len(selected))
    if len(selected) < cfg.n_conf:
        logger.warning(
            "Conformer search returned %d unique conformer(s) within energy_window=%.3f eV "
            "(requested up to %d).",
            len(selected),
            cfg.energy_window,
            cfg.n_conf,
        )

    return _build_ensemble(
        selected,
        template,
        cfg.temperature,
        n_generated=n_generated,
        n_rejected_topology=n_rej_topo,
        n_rejected_stereo=n_rej_stereo,
        n_pruned_duplicates=n_pruned,
        n_pruned_energy_window=n_window,
        n_failed_optimization=n_failed_opt,
        n_truncated=n_truncated,
        n_opt_steps=n_opt_steps,
        converged=bool(survivors) and best_converged,
    )


__all__ = [
    "ConformerConfig",
    "ConformerEnsemble",
    "ConformerSearchMode",
    "ConformerSeedMethod",
    "RotatableBond",
    "compute_heavy_automorphisms",
    "generate_conformers",
    "identify_rotatable_bonds",
    "symmetry_aware_rmsd",
]

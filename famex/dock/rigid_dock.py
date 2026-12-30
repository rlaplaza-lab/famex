"""Differentiable SE(3) MLIP rigid-body docking for complexes and bimolecular reactions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms

from famex.dock.potentials import (
    DEFAULT_CLASH_SCALE,
    DEFAULT_CONFINE_PADDING,
    DEFAULT_K_CLASH,
    DEFAULT_K_CONFINE,
    DEFAULT_K_REACTIVE,
    DEFAULT_REACTIVE_WINDOW,
    DockingBiasPotential,
)
from famex.dock.se3 import RigidBodySystem, super_fibonacci_rotations
from famex.embed.conformers import compute_heavy_automorphisms, symmetry_aware_rmsd
from famex.io.geometry import Geometry, serialize_bonds
from famex.io.reaction import (
    concatenate_fragments,
    covalent_radius_for_z,
    get_bonds,
    perceive_bonds_from_arrays,
)
from famex.io.reaction_align import (
    clearance_matrix,
    dock_fragments,
    is_dockable,
    order_fragments_largest_first,
    required_shift_along_direction,
)
from famex.io.reaction_mapping import bond_changes, connected_components
from famex.optimizers.batched_opt import (
    BatchedMLIPEvaluator,
    atoms_batch_from_coords,
    is_valid_trial,
    run_batched_fire,
)
from famex.utils.kabsch import (
    AXIS_NORM_TOL,
    align_rigid_with_roll,
    fibonacci_sphere,
    greedy_rmsd_dedup,
    kabsch_rmsd,
    rodrigues_rotation_matrix,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    bond_key,
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
)

logger = get_famex_logger(__name__)

_DEFAULT_N_POSES_COMPLEX = 36
_DEFAULT_N_POSES_REACTION = 24
_DEFAULT_N_REFINE = 8
_POLISH_MAX_STEP = 0.08
_POLISH_STEPS = 25


@dataclass(frozen=True)
class RigidDockConfig:
    """Configuration for differentiable SE(3) MLIP rigid docking."""

    n_poses: int | None = None
    n_refine: int = _DEFAULT_N_REFINE
    max_steps: int = 80
    fmax: float = 0.05
    max_step: float = 0.25
    reactive_window_scale: tuple[float, float] = DEFAULT_REACTIVE_WINDOW
    k_reactive: float = DEFAULT_K_REACTIVE
    clash_scale: float = DEFAULT_CLASH_SCALE
    k_clash: float = DEFAULT_K_CLASH
    k_confine: float = DEFAULT_K_CONFINE
    confinement_padding: float = DEFAULT_CONFINE_PADDING
    k_ref_tether: float = 0.0
    polish_unbiased: bool = True
    polish_steps: int = _POLISH_STEPS
    rmsd_tol: float = 0.35
    compute_interaction_energy: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_poses is not None:
            require_int_at_least("n_poses", self.n_poses, 1)
        require_int_at_least("n_refine", self.n_refine, 1)
        require_int_at_least("max_steps", self.max_steps, 0)
        require_positive_float("fmax", self.fmax)
        require_positive_float("max_step", self.max_step)
        if len(self.reactive_window_scale) != 2 or (
            self.reactive_window_scale[0] <= 0.0
            or self.reactive_window_scale[1] < self.reactive_window_scale[0]
        ):
            raise ValueError(
                "reactive_window_scale must be (lo, hi) with 0 < lo <= hi, "
                f"got {self.reactive_window_scale!r}"
            )
        require_non_negative_float("k_reactive", self.k_reactive)
        require_positive_float("clash_scale", self.clash_scale)
        require_non_negative_float("k_clash", self.k_clash)
        require_non_negative_float("k_confine", self.k_confine)
        require_non_negative_float("confinement_padding", self.confinement_padding)
        require_non_negative_float("k_ref_tether", self.k_ref_tether)
        require_int_at_least("polish_steps", self.polish_steps, 0)
        require_non_negative_float("rmsd_tol", self.rmsd_tol)
        require_int_at_least("seed", self.seed, 0)


@dataclass(frozen=True)
class DockResult:
    """Ranked rigid-docked poses with MLIP energies and optional interaction energies."""

    best_atoms: Atoms
    poses: list[Atoms]
    energies: np.ndarray
    interaction_energies: np.ndarray | None
    fragment_energies: list[float] | None
    n_screened: int
    n_refined: int
    n_opt_steps: int = 0
    converged: bool = True


def _unit_dir(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm >= AXIS_NORM_TOL:
        return arr / norm
    return (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if fallback is None
        else np.asarray(fallback, dtype=np.float64)
    )


def _precompute_clearance_sq(
    fragments: Sequence[Sequence[int]],
    radii: np.ndarray,
    reactive_set: set[tuple[int, int]],
) -> list[np.ndarray]:
    """Precompute squared pairwise clearance matrices for each mobile fragment placement step."""
    placed: list[int] = list(fragments[0])
    d_min_sq_list: list[np.ndarray] = []
    for frag in fragments[1:]:
        d_min = clearance_matrix(placed, list(frag), radii, reactive_set)
        d_min_sq_list.append(d_min * d_min)
        placed.extend(frag)
    return d_min_sq_list


def _project_pose_clash_free(
    positions: np.ndarray,
    fragments: Sequence[Sequence[int]],
    radii: np.ndarray,
    reactive_set: set[tuple[int, int]],
    directions: Sequence[np.ndarray],
    d_min_sq_list: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Shift each mobile fragment outward along ``directions[mob_i]`` until clash-free."""
    pos = np.asarray(positions, dtype=np.float64).copy()
    placed: list[int] = list(fragments[0])
    for mob_i, frag in enumerate(fragments[1:]):
        guest_idx = np.asarray(frag, dtype=np.intp)
        u_dir = _unit_dir(directions[mob_i])
        if d_min_sq_list is not None:
            d_min_sq = d_min_sq_list[mob_i]
        else:
            d_min = clearance_matrix(placed, list(frag), radii, reactive_set)
            d_min_sq = d_min * d_min
        shift = required_shift_along_direction(
            pos[np.asarray(placed, dtype=np.intp)],
            placed,
            pos[guest_idx],
            list(frag),
            u_dir,
            radii,
            reactive_set,
            d_min_sq_matrix=d_min_sq,
        )
        pos[guest_idx] = pos[guest_idx] + shift * u_dir
        placed.extend(frag)
    return pos


def _generate_standalone_poses(
    base_atoms: Atoms,
    fragments: Sequence[Sequence[int]],
    reactive_set: set[tuple[int, int]],
    n_poses: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate deterministic Fibonacci-sphere + Super-Fibonacci SO(3) rigid contact poses."""
    base_pos = np.asarray(base_atoms.get_positions(), dtype=np.float64)
    radii = np.asarray(
        [covalent_radius_for_z(int(z)) for z in base_atoms.get_atomic_numbers()], dtype=float
    )
    n_mobile = len(fragments) - 1
    anchor_idx = np.asarray(fragments[0], dtype=np.intp)
    anchor_centroid = base_pos[anchor_idx].mean(axis=0)
    anchor_rad = (
        float(np.max(np.linalg.norm(base_pos[anchor_idx] - anchor_centroid, axis=1)))
        if len(anchor_idx) > 1
        else 1.0
    )
    sphere_dirs = fibonacci_sphere(max(n_poses, 1))
    n_dirs = len(sphere_dirs)
    dir_stride = 7
    while n_dirs > 1 and math.gcd(dir_stride, n_dirs) != 1:
        dir_stride += 1
    rotations = super_fibonacci_rotations(max(n_poses * n_mobile, 1))
    d_min_sq_list = _precompute_clearance_sq(fragments, radii, reactive_set)

    poses: list[np.ndarray] = []
    for p_idx in range(n_poses):
        pos = base_pos.copy()
        dirs: list[np.ndarray] = []
        for mob_i, frag in enumerate(fragments[1:]):
            f_idx = np.asarray(frag, dtype=np.intp)
            f_rel = base_pos[f_idx] - base_pos[f_idx].mean(axis=0)
            rot = rotations[(p_idx * n_mobile + mob_i) % len(rotations)]
            u_dir = sphere_dirs[(p_idx + dir_stride * mob_i) % n_dirs].copy()
            if mob_i > 0 and n_poses > 1:
                u_dir = _unit_dir(u_dir + rng.normal(scale=0.15, size=3))
            pos[f_idx] = f_rel @ rot.T + anchor_centroid + (0.25 * anchor_rad) * u_dir
            dirs.append(u_dir)
        poses.append(
            _project_pose_clash_free(
                pos, fragments, radii, reactive_set, dirs, d_min_sq_list=d_min_sq_list
            )
        )
    return poses


def _approach_axes(
    base_pos: np.ndarray,
    fragments: Sequence[Sequence[int]],
    reactive_pairs: Sequence[tuple[int, int]],
) -> list[np.ndarray]:
    anchor_set = set(fragments[0])
    anchor_centroid = base_pos[np.asarray(fragments[0], dtype=np.intp)].mean(axis=0)
    axes: list[np.ndarray] = []
    for frag in fragments[1:]:
        f_set = set(frag)
        vecs = [
            (base_pos[b] - base_pos[a])
            if (a in anchor_set and b in f_set)
            else (base_pos[a] - base_pos[b])
            for a, b in reactive_pairs
            if (a in anchor_set and b in f_set) or (b in anchor_set and a in f_set)
        ]
        raw = (
            np.mean(np.asarray(vecs, dtype=np.float64), axis=0)
            if vecs
            else base_pos[np.asarray(frag, dtype=np.intp)].mean(axis=0) - anchor_centroid
        )
        axes.append(_unit_dir(raw))
    return axes


def _generate_reaction_poses(
    seeded_atoms: Atoms,
    fragments: Sequence[Sequence[int]],
    reactive_pairs: Sequence[tuple[int, int]],
    n_poses: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate reaction-guided poses around the geometric dock (pose 0)."""
    base_pos = np.asarray(seeded_atoms.get_positions(), dtype=np.float64)
    poses: list[np.ndarray] = [base_pos.copy()]
    if n_poses <= 1:
        return poses

    radii = np.asarray(
        [covalent_radius_for_z(int(z)) for z in seeded_atoms.get_atomic_numbers()], dtype=float
    )
    reactive_set = {bond_key(a, b) for a, b in reactive_pairs}
    anchor_centroid = base_pos[np.asarray(fragments[0], dtype=np.intp)].mean(axis=0)
    axes = _approach_axes(base_pos, fragments, reactive_pairs)
    n_roll = n_poses // 2
    n_mobile = max(len(fragments) - 1, 1)
    n_global = max(n_poses - 1 - n_roll, 0)
    rotations = super_fibonacci_rotations(max(n_global * n_mobile, 1))
    d_min_sq_list = _precompute_clearance_sq(fragments, radii, reactive_set)

    for p_idx in range(1, n_poses):
        pos = base_pos.copy()
        dirs: list[np.ndarray] = []
        for mob_i, frag in enumerate(fragments[1:]):
            f_idx = np.asarray(frag, dtype=np.intp)
            f_centroid = base_pos[f_idx].mean(axis=0)
            f_rel = base_pos[f_idx] - f_centroid
            axis = axes[mob_i]
            if p_idx <= n_roll:
                roll = rodrigues_rotation_matrix(axis, (2.0 * math.pi * p_idx) / (n_roll + 1))
                tilt_ax = rng.normal(size=3)
                tilt_ax -= float(np.dot(tilt_ax, axis)) * axis
                tilt_norm = float(np.linalg.norm(tilt_ax))
                tilt = (
                    rodrigues_rotation_matrix(tilt_ax / tilt_norm, float(rng.uniform(-0.65, 0.65)))
                    if tilt_norm > AXIS_NORM_TOL
                    else np.eye(3)
                )
                rot, jitter = tilt @ roll, rng.normal(scale=0.35, size=3)
            else:
                rot = rotations[((p_idx - n_roll - 1) * n_mobile + mob_i) % len(rotations)]
                jitter = rng.normal(scale=0.55, size=3)
            pos[f_idx] = f_rel @ rot.T + f_centroid + jitter
            dirs.append(_unit_dir(pos[f_idx].mean(axis=0) - anchor_centroid, fallback=axis))
        poses.append(
            _project_pose_clash_free(
                pos, fragments, radii, reactive_set, dirs, d_min_sq_list=d_min_sq_list
            )
        )
    return poses


def _has_interfragment_covalent_bond(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    fragments: Sequence[Sequence[int]],
) -> bool:
    frag_of = {int(i): f_idx for f_idx, frag in enumerate(fragments) for i in frag}
    return any(
        frag_of.get(i) != frag_of.get(j)
        for i, j in perceive_bonds_from_arrays(positions, atomic_numbers)
    )


def _heavy_rmsd(pos_a: np.ndarray, pos_b: np.ndarray, heavy_idx: np.ndarray) -> float:
    return (
        kabsch_rmsd(pos_a[heavy_idx], pos_b[heavy_idx])
        if heavy_idx.size
        else kabsch_rmsd(pos_a, pos_b)
    )


def _optimize_se3_poses(
    seed_poses: Sequence[np.ndarray],
    template: Atoms,
    fragments: Sequence[Sequence[int]],
    bias: DockingBiasPotential,
    evaluator: BatchedMLIPEvaluator,
    *,
    max_steps: int,
    fmax: float,
    max_step: float,
    include_reactive: bool,
    include_ref_tether: bool,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, int]:
    if not seed_poses:
        return (
            [],
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=bool),
            0,
        )
    systems = [RigidBodySystem(pos, fragments) for pos in seed_poses]

    def _eval(
        active_idx: np.ndarray, q_active: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cart_list = [systems[int(t)].forward(q_active[r]) for r, t in enumerate(active_idx)]
        e_mlip, f_list, ok = evaluator.evaluate(
            atoms_batch_from_coords(template, cart_list), properties=("energy", "forces")
        )
        e_tot = np.full(active_idx.size, np.nan, dtype=np.float64)
        f_q = np.zeros((active_idx.size, systems[0].dof), dtype=np.float64)
        for row_i, traj_i in enumerate(active_idx):
            if not ok[row_i]:
                continue
            e_b, g_b = bias.energy_grad(
                cart_list[row_i],
                include_reactive=include_reactive,
                include_ref_tether=include_ref_tether,
            )
            e_tot[row_i] = float(e_mlip[row_i]) + e_b
            f_q[row_i] = -systems[int(traj_i)].pullback_grad(q_active[row_i], -f_list[row_i] + g_b)
        return e_tot, f_q, ok

    def _retract(i: int, q_r: np.ndarray, v_r: np.ndarray) -> Any:
        if not systems[i].needs_recenter(q_r):
            return None
        snap = systems[i].snapshot()
        return snap if systems[i].recenter_if_needed(q_r, v_r) else None

    def _rollback(i: int, snap: Any) -> None:
        systems[i].restore(snap)

    res = run_batched_fire(
        [s.zero_coords() for s in systems],
        _eval,
        fmax=fmax,
        max_steps=max_steps,
        max_step=max_step,
        per_atom_3d=False,
        retract_fn=_retract,
        rollback_fn=_rollback,
    )
    return (
        [systems[i].forward(res.coords[i]) for i in range(len(systems))],
        res.energies,
        res.valid,
        res.converged,
        int(np.sum(res.steps)),
    )


def _evaluate_isolated_fragments(
    template: Atoms, fragments: Sequence[Sequence[int]], evaluator: BatchedMLIPEvaluator
) -> list[float] | None:
    from famex.core.charge_spin import extract_charge_spin_from_atoms

    charge, spin = extract_charge_spin_from_atoms(template)
    if charge != 0 or spin != 1:
        return None
    numbers = np.asarray(template.get_atomic_numbers(), dtype=int)
    frag_indices = [np.asarray(frag, dtype=np.intp) for frag in fragments]
    # Neutral closed-shell fragments require even total nuclear charge per fragment
    # (skip ionic pairs like [Na+].[Cl-] and singlet biradicals like [CH3].[OH]).
    if any(int(np.sum(numbers[idx])) % 2 != 0 for idx in frag_indices):
        return None
    pos = np.asarray(template.get_positions(), dtype=np.float64)
    symbols = list(template.get_chemical_symbols())
    frag_atoms = [
        Geometry(
            atoms=[symbols[int(i)] for i in idx],
            positions=pos[idx] - pos[idx].mean(axis=0),
            charge=0,
            mult=1,
        )
        for idx in frag_indices
    ]
    e_frags, _f, ok = evaluator.evaluate(frag_atoms, properties=("energy",))
    return [float(e) for e in e_frags] if np.all(ok) else None


def _screen_top_poses(
    initial_poses: Sequence[np.ndarray],
    template: Atoms,
    bias: DockingBiasPotential,
    evaluator: BatchedMLIPEvaluator,
    pose_distance_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    include_reactive: bool,
    include_ref_tether: bool,
    config: RigidDockConfig,
) -> list[np.ndarray]:
    e_mlip, _f, ok = evaluator.evaluate(
        atoms_batch_from_coords(template, initial_poses), properties=("energy",)
    )
    scored: list[tuple[float, int]] = []
    for idx, pos in enumerate(initial_poses):
        if not ok[idx]:
            continue
        e_b, _g = bias.energy_grad(
            pos, include_reactive=include_reactive, include_ref_tether=include_ref_tether
        )
        if math.isfinite(float(e_mlip[idx]) + e_b):
            scored.append((float(e_mlip[idx]) + e_b, idx))
    if not scored:
        raise RuntimeError("MLIP rigid docking screening produced no finite energies")
    scored.sort(key=lambda item: item[0])

    selected, _n_dups, _n_win = greedy_rmsd_dedup(
        [initial_poses[idx] for _score, idx in scored],
        pose_distance_fn,
        config.rmsd_tol,
        max_keep=config.n_refine,
    )
    return selected


def _polish_poses(
    poses: Sequence[np.ndarray],
    converged_flags: Sequence[bool],
    template: Atoms,
    fragments: Sequence[Sequence[int]],
    bias: DockingBiasPotential,
    evaluator: BatchedMLIPEvaluator,
    config: RigidDockConfig,
) -> tuple[list[np.ndarray], list[bool], int]:
    if not (config.polish_unbiased and config.polish_steps > 0):
        return list(poses), [bool(c) for c in converged_flags], 0
    pol_poses, _e, pol_ok, pol_conv, pol_steps = _optimize_se3_poses(
        poses,
        template,
        fragments,
        bias,
        evaluator,
        max_steps=config.polish_steps,
        fmax=config.fmax,
        max_step=min(config.max_step, _POLISH_MAX_STEP),
        include_reactive=False,
        include_ref_tether=False,
    )
    numbers = np.asarray(template.get_atomic_numbers(), dtype=int)
    out_poses: list[np.ndarray] = []
    out_conv: list[bool] = []
    for orig_p, orig_c, pol_p, ok, conv in zip(
        poses, converged_flags, pol_poses, pol_ok, pol_conv, strict=True
    ):
        if not ok or _has_interfragment_covalent_bond(pol_p, numbers, fragments):
            out_poses.append(orig_p)
            out_conv.append(bool(orig_c))
        else:
            out_poses.append(pol_p)
            out_conv.append(bool(conv))
    return out_poses, out_conv, pol_steps


def _stamp_dock_pose(
    template: Atoms,
    energy: float,
    rank: int,
    *,
    positions: np.ndarray | None = None,
    interaction_energy: float | None = None,
) -> Atoms:
    """Return a copy of ``template`` stamped with MLIP docking energy and rank metadata."""
    pose: Atoms = template.copy()
    pose.calc = None
    if positions is not None:
        pose.set_positions(positions, apply_constraint=False)
    e_val = float(energy)
    if isinstance(pose, Geometry):
        pose.energy = e_val
    pose.info.update(
        {
            "energy": e_val,
            "dock_energy_ev": e_val,
            "dock_mode": "mlip",
            "dock_rank": rank,
        }
    )
    if interaction_energy is not None:
        pose.info["interaction_energy_ev"] = float(interaction_energy)
    return pose


def _finalize_dock_result(
    poses: Sequence[np.ndarray],
    converged_flags: Sequence[bool],
    template: Atoms,
    fragments: Sequence[Sequence[int]],
    evaluator: BatchedMLIPEvaluator,
    pose_distance_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_screened: int,
    n_refined: int,
    n_opt_steps: int,
    config: RigidDockConfig,
) -> DockResult:
    pure_e, _f, pure_ok = evaluator.evaluate(
        atoms_batch_from_coords(template, poses), properties=("energy",)
    )
    ranked = sorted(
        [
            (float(pure_e[i]), poses[i], bool(converged_flags[i]))
            for i in range(len(poses))
            if is_valid_trial(bool(pure_ok[i]), float(pure_e[i]), poses[i])
        ],
        key=lambda item: item[0],
    )
    if not ranked:
        raise RuntimeError("MLIP rigid docking produced no finite final poses")

    deduped, _n_dups, _n_win = greedy_rmsd_dedup(
        ranked,
        lambda a, b: pose_distance_fn(a[1], b[1]),
        config.rmsd_tol,
    )

    frag_e = (
        _evaluate_isolated_fragments(template, fragments, evaluator)
        if config.compute_interaction_energy
        else None
    )
    energies = np.asarray([e for e, _p, _c in deduped], dtype=np.float64)
    inter_e = energies - float(sum(frag_e)) if frag_e is not None else None

    out_poses = [
        _stamp_dock_pose(
            template,
            energy,
            rank,
            positions=pos,
            interaction_energy=float(inter_e[rank]) if inter_e is not None else None,
        )
        for rank, (energy, pos, _conv) in enumerate(deduped)
    ]

    return DockResult(
        best_atoms=out_poses[0].copy(),
        poses=out_poses,
        energies=energies,
        interaction_energies=inter_e,
        fragment_energies=frag_e,
        n_screened=n_screened,
        n_refined=n_refined,
        n_opt_steps=n_opt_steps,
        converged=bool(deduped[0][2]),
    )


def _run_dock_pipeline(
    template: Atoms,
    fragments: Sequence[Sequence[int]],
    initial_poses: Sequence[np.ndarray],
    *,
    calculator: Any,
    reactive_pairs: Sequence[tuple[int, int]],
    reference_positions: np.ndarray | None,
    config: RigidDockConfig,
) -> DockResult:
    evaluator = BatchedMLIPEvaluator(calculator)
    symbols = list(template.get_chemical_symbols())
    heavy_idx = np.asarray([i for i, sym in enumerate(symbols) if sym != "H"], dtype=np.intp)
    use_rxn = bool(reactive_pairs)
    if not use_rxn and reference_positions is None:
        sym_heavy, automorphisms = compute_heavy_automorphisms(symbols, get_bonds(template))

        def _pose_dist(a: np.ndarray, b: np.ndarray) -> float:
            return symmetry_aware_rmsd(a, b, sym_heavy, automorphisms)

    else:

        def _pose_dist(a: np.ndarray, b: np.ndarray) -> float:
            return _heavy_rmsd(a, b, heavy_idx)

    bias = DockingBiasPotential.with_auto_confinement(
        np.asarray(template.get_positions(), dtype=np.float64),
        [int(z) for z in template.get_atomic_numbers()],
        fragments,
        padding=config.confinement_padding,
        reactive_pairs=reactive_pairs,
        reactive_window_scale=config.reactive_window_scale,
        k_reactive=config.k_reactive,
        clash_scale=config.clash_scale,
        k_clash=config.k_clash,
        k_confine=config.k_confine,
        reference_positions=reference_positions,
        k_ref_tether=config.k_ref_tether,
    )
    use_ref = reference_positions is not None and config.k_ref_tether > 0.0

    refine_seeds = _screen_top_poses(
        initial_poses,
        template,
        bias,
        evaluator,
        _pose_dist,
        include_reactive=use_rxn,
        include_ref_tether=use_ref,
        config=config,
    )
    opt_poses, _e, opt_ok, opt_conv, opt_steps = _optimize_se3_poses(
        refine_seeds,
        template,
        fragments,
        bias,
        evaluator,
        max_steps=config.max_steps,
        fmax=config.fmax,
        max_step=config.max_step,
        include_reactive=use_rxn,
        include_ref_tether=use_ref,
    )
    surviving = [
        (p, bool(conv)) for p, ok, conv in zip(opt_poses, opt_ok, opt_conv, strict=True) if ok
    ]
    fell_back = not surviving
    if fell_back:
        logger.warning("All SE(3) docking optimizations failed; falling back to top screened pose.")
        surviving = [(refine_seeds[0], False)]
    polished, pol_conv, pol_steps = _polish_poses(
        [p for p, _c in surviving],
        [c for _p, c in surviving],
        template,
        fragments,
        bias,
        evaluator,
        config,
    )
    final_conv = [False] * len(polished) if fell_back else pol_conv
    return _finalize_dock_result(
        polished,
        final_conv,
        template,
        fragments,
        evaluator,
        _pose_dist,
        n_screened=len(initial_poses),
        n_refined=len(refine_seeds),
        n_opt_steps=opt_steps + pol_steps,
        config=config,
    )


def dock_complex_mlip(
    fragments_or_complex: Atoms | Sequence[Atoms],
    *,
    calculator: Any,
    reactive_pairs: Sequence[tuple[int, int]] = (),
    config: RigidDockConfig | None = None,
) -> DockResult:
    """Rigidly dock two or more fragments into a low-energy complex using MLIP forces."""
    cfg = config if config is not None else RigidDockConfig()
    if cfg.k_ref_tether > 0.0:
        raise ValueError(
            "RigidDockConfig.k_ref_tether > 0 is not supported by dock_complex_mlip "
            "(no reference structure); use dock_reaction_mlip or leave k_ref_tether=0.0"
        )
    if isinstance(fragments_or_complex, Atoms):
        assembled = fragments_or_complex.copy()
    else:
        frag_list = list(fragments_or_complex)
        if len(frag_list) < 2:
            raise ValueError(
                f"dock_complex_mlip requires at least 2 fragments, got {len(frag_list)}"
            )
        assembled = concatenate_fragments(frag_list)

    bonds = get_bonds(assembled)
    assembled.info["bonds"] = serialize_bonds(bonds)
    fragments = order_fragments_largest_first(
        assembled.get_chemical_symbols(), connected_components(len(assembled), bonds)
    )
    if len(fragments) < 2:
        raise ValueError(
            "dock_complex_mlip requires at least 2 disconnected molecular fragments "
            "(found 1 connected component)"
        )

    n_poses = cfg.n_poses if cfg.n_poses is not None else _DEFAULT_N_POSES_COMPLEX
    initial_poses = _generate_standalone_poses(
        assembled,
        fragments,
        {bond_key(a, b) for a, b in reactive_pairs},
        n_poses,
        np.random.default_rng(cfg.seed),
    )
    return _run_dock_pipeline(
        assembled,
        fragments,
        initial_poses,
        calculator=calculator,
        reactive_pairs=reactive_pairs,
        reference_positions=None,
        config=cfg,
    )


def dock_reaction_mlip(
    mobile: Atoms,
    reference: Atoms,
    *,
    calculator: Any,
    reactive_pairs: Sequence[tuple[int, int]] | None = None,
    config: RigidDockConfig | None = None,
) -> DockResult:
    """Rigidly dock multi-fragment ``mobile`` onto ``reference`` with MLIP + reactive bias."""
    cfg = config if config is not None else RigidDockConfig()
    seeded = dock_fragments(mobile, reference)
    bonds = get_bonds(seeded)
    seeded.info["bonds"] = serialize_bonds(bonds)
    fragments = order_fragments_largest_first(
        seeded.get_chemical_symbols(), connected_components(len(seeded), bonds)
    )

    if len(fragments) < 2:
        e_arr, _f, ok = BatchedMLIPEvaluator(calculator).evaluate([seeded], properties=("energy",))
        if not ok[0] or not math.isfinite(float(e_arr[0])):
            raise RuntimeError("MLIP rigid docking produced no finite final poses")
        e_val = float(e_arr[0])
        stamped = _stamp_dock_pose(seeded, e_val, 0)
        return DockResult(
            best_atoms=stamped.copy(),
            poses=[stamped],
            energies=np.asarray([e_val], dtype=np.float64),
            interaction_energies=None,
            fragment_energies=None,
            n_screened=1,
            n_refined=0,
            converged=True,
        )

    if reactive_pairs is None:
        formed, broken = bond_changes(list(range(len(seeded))), bonds, get_bonds(reference))
        frag_of = {idx: f_i for f_i, frag in enumerate(fragments) for idx in frag}
        pairs = list(
            {
                bond_key(i, j)
                for i, j in (*formed, *broken)
                if frag_of.get(i, -1) != frag_of.get(j, -1)
            }
        )
    else:
        pairs = list(reactive_pairs)

    n_poses = cfg.n_poses if cfg.n_poses is not None else _DEFAULT_N_POSES_REACTION
    initial_poses = _generate_reaction_poses(
        seeded, fragments, pairs, n_poses, np.random.default_rng(cfg.seed)
    )
    seeded_pos = np.asarray(seeded.get_positions(), dtype=np.float64)
    ref_pos = np.asarray(reference.get_positions(), dtype=np.float64)
    f0 = np.asarray(fragments[0], dtype=np.intp)
    ref_pos = align_rigid_with_roll(seeded_pos[f0], ref_pos[f0], ref_pos)
    return _run_dock_pipeline(
        seeded,
        fragments,
        initial_poses,
        calculator=calculator,
        reactive_pairs=pairs,
        reference_positions=ref_pos,
        config=cfg,
    )


def dock_reaction_endpoints_mlip(
    endpoints: Sequence[Atoms],
    *,
    calculator: Any,
    config: RigidDockConfig | None = None,
    stats_out: dict[str, int] | None = None,
) -> list[Atoms]:
    """MLIP rigid-dock multi-fragment reaction endpoints anchored on largest conserved fragments.

    Expects index-matched ``endpoints`` (as returned by :func:`align_endpoints`).
    Handles unimolecular-to-bimolecular (``A.B>>C`` / ``C>>A.B``) and bilateral
    multimolecular reactions (``A.B>>C.D``), anchoring both sides on the largest
    conserved heavy-atom scaffold.
    """
    if stats_out is not None:
        stats_out.setdefault("n_screened", 0)
        stats_out.setdefault("n_refined", 0)
        stats_out.setdefault("n_opt_steps", 0)
    if len(endpoints) < 2:
        return [a.copy() for a in endpoints]

    def _dock_side(
        mobile: Atoms, ref: Atoms, reactive_pairs: Sequence[tuple[int, int]] | None = None
    ) -> Atoms:
        res = dock_reaction_mlip(
            mobile, ref, calculator=calculator, reactive_pairs=reactive_pairs, config=config
        )
        if stats_out is not None:
            stats_out["n_screened"] += res.n_screened
            stats_out["n_refined"] += res.n_refined
            stats_out["n_opt_steps"] += res.n_opt_steps
        return res.best_atoms

    reactant = endpoints[0].copy()
    product = endpoints[-1].copy()
    r_bonds = get_bonds(reactant)
    p_bonds = get_bonds(product)
    r_comps = len(connected_components(len(reactant), r_bonds))
    p_comps = len(connected_components(len(product), p_bonds))

    formed, broken = bond_changes(list(range(len(reactant))), r_bonds, p_bonds)
    all_reactive = list({bond_key(i, j) for i, j in (*formed, *broken)})
    r_reactive = list(formed) if formed else all_reactive
    p_reactive = list(broken) if broken else all_reactive

    r_out = _dock_side(reactant, product, r_reactive) if r_comps > 1 else reactant
    p_out = _dock_side(product, r_out, p_reactive) if p_comps > 1 else product
    middle_out = [
        _dock_side(extra, r_out)
        if len(connected_components(len(extra), get_bonds(extra))) > 1 and is_dockable(extra)
        else extra.copy()
        for extra in endpoints[1:-1]
    ]

    formed_lists = serialize_bonds(formed)
    broken_lists = serialize_bonds(broken)
    for atoms in (r_out, p_out):
        atoms.info["formed_bonds"] = [list(pair) for pair in formed_lists]
        atoms.info["broken_bonds"] = [list(pair) for pair in broken_lists]
    return [r_out, *middle_out, p_out]


__all__ = [
    "DockResult",
    "RigidDockConfig",
    "dock_complex_mlip",
    "dock_reaction_endpoints_mlip",
    "dock_reaction_mlip",
]

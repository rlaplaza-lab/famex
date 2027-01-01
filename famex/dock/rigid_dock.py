"""Differentiable SE(3) MLIP rigid-body docking for complexes and bimolecular reactions."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import starmap
from operator import itemgetter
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
from famex.utils.validation import bond_key, require_int_at_least, validate_fields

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
            object.__setattr__(self, "n_poses", require_int_at_least("n_poses", self.n_poses, 1))
        if len(self.reactive_window_scale) != 2 or (
            self.reactive_window_scale[0] <= 0.0
            or self.reactive_window_scale[1] < self.reactive_window_scale[0]
        ):
            raise ValueError(
                "reactive_window_scale must be (lo, hi) with 0 < lo <= hi, "
                f"got {self.reactive_window_scale!r}"
            )
        validate_fields(
            self,
            positive_floats=("fmax", "max_step", "clash_scale"),
            non_neg_floats=(
                "k_reactive",
                "k_clash",
                "k_confine",
                "confinement_padding",
                "k_ref_tether",
                "rmsd_tol",
            ),
            min_ints=(("n_refine", 1), ("max_steps", 0), ("polish_steps", 0), ("seed", 0)),
        )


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


def _unit_vector(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm >= AXIS_NORM_TOL:
        return arr / norm
    return np.array([1.0, 0.0, 0.0]) if fallback is None else fallback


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
    d_min_sq_list: Sequence[np.ndarray],
) -> np.ndarray:
    """Shift each mobile fragment outward along ``directions[mob_i]`` until clash-free."""
    pos = np.asarray(positions, dtype=np.float64).copy()
    placed: list[int] = list(fragments[0])
    for mob_i, frag in enumerate(fragments[1:]):
        guest_idx = np.asarray(frag, dtype=np.intp)
        u_dir = _unit_vector(directions[mob_i])
        shift = required_shift_along_direction(
            pos[np.asarray(placed, dtype=np.intp)],
            placed,
            pos[guest_idx],
            list(frag),
            u_dir,
            radii,
            reactive_set,
            d_min_sq_matrix=d_min_sq_list[mob_i],
        )
        pos[guest_idx] = pos[guest_idx] + shift * u_dir
        placed.extend(frag)
    return pos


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
        axes.append(_unit_vector(raw))
    return axes


def _generate_reaction_poses(
    base_pos: np.ndarray,
    mobile_info: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    anchor_centroid: np.ndarray,
    axes: Sequence[np.ndarray],
    n_poses: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, list[np.ndarray]]]:
    n_roll, n_mobile = n_poses // 2, len(mobile_info)
    rotations = super_fibonacci_rotations(max((n_poses - 1 - n_roll) * n_mobile, 1))
    for p_idx in range(1, n_poses):
        pos, dirs = base_pos.copy(), []
        for mob_i, (f_idx, f_cen, f_rel) in enumerate(mobile_info):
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
            pos[f_idx] = f_rel @ rot.T + f_cen + jitter
            dirs.append(_unit_vector(pos[f_idx].mean(axis=0) - anchor_centroid, fallback=axis))
        yield pos, dirs


def _generate_complex_poses(
    base_pos: np.ndarray,
    mobile_info: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    anchor_centroid: np.ndarray,
    anchor_rad: float,
    n_poses: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, list[np.ndarray]]]:
    sphere_dirs = fibonacci_sphere(max(n_poses, 1))
    n_dirs, n_mobile = len(sphere_dirs), len(mobile_info)
    dir_stride = next(s for s in range(7, n_dirs + 8) if n_dirs <= 1 or math.gcd(s, n_dirs) == 1)
    rotations = super_fibonacci_rotations(max(n_poses * n_mobile, 1))
    for p_idx in range(n_poses):
        pos, dirs = base_pos.copy(), []
        for mob_i, (f_idx, _f_cen, f_rel) in enumerate(mobile_info):
            rot = rotations[(p_idx * n_mobile + mob_i) % len(rotations)]
            u_dir = sphere_dirs[(p_idx + dir_stride * mob_i) % n_dirs].copy()
            if mob_i > 0 and n_poses > 1:
                u_dir = _unit_vector(u_dir + rng.normal(scale=0.15, size=3))
            pos[f_idx] = f_rel @ rot.T + anchor_centroid + (0.25 * anchor_rad) * u_dir
            dirs.append(u_dir)
        yield pos, dirs


def _generate_poses(
    atoms: Atoms,
    fragments: Sequence[Sequence[int]],
    reactive_pairs: Sequence[tuple[int, int]],
    n_poses: int,
    rng: np.random.Generator,
    *,
    reaction_guided: bool,
) -> list[np.ndarray]:
    """Generate deterministic clash-free standalone or reaction-guided rigid poses."""
    base_pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    if reaction_guided and n_poses <= 1:
        return [base_pos.copy()]

    radii = np.asarray([covalent_radius_for_z(int(z)) for z in atoms.get_atomic_numbers()])
    reactive_set = set(starmap(bond_key, reactive_pairs))
    d_min_sq_list = _precompute_clearance_sq(fragments, radii, reactive_set)
    anchor_idx = np.asarray(fragments[0], dtype=np.intp)
    anchor_centroid = base_pos[anchor_idx].mean(axis=0)
    mobile_info = [
        (
            f_idx := np.asarray(f, dtype=np.intp),
            c := base_pos[f_idx].mean(axis=0),
            base_pos[f_idx] - c,
        )
        for f in fragments[1:]
    ]
    if reaction_guided:
        axes = _approach_axes(base_pos, fragments, reactive_pairs)
        raw_poses = _generate_reaction_poses(
            base_pos, mobile_info, anchor_centroid, axes, n_poses, rng
        )
    else:
        anchor_rad = (
            float(np.max(np.linalg.norm(base_pos[anchor_idx] - anchor_centroid, axis=1)))
            if len(anchor_idx) > 1
            else 1.0
        )
        raw_poses = _generate_complex_poses(
            base_pos, mobile_info, anchor_centroid, anchor_rad, n_poses, rng
        )
    poses = [base_pos.copy()] if reaction_guided else []
    poses.extend(
        _project_pose_clash_free(pos, fragments, radii, reactive_set, dirs, d_min_sq_list)
        for pos, dirs in raw_poses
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


def _ordered_fragments(atoms: Atoms) -> tuple[list[tuple[int, int]], list[list[int]]]:
    bonds = get_bonds(atoms)
    atoms.info["bonds"] = serialize_bonds(bonds)
    fragments = order_fragments_largest_first(
        atoms.get_chemical_symbols(), connected_components(len(atoms), bonds)
    )
    return bonds, fragments


class _DockPipeline:
    """Stateful MLIP rigid-body screening, SE(3) optimization, polishing, and finalization."""

    def __init__(
        self,
        template: Atoms,
        fragments: Sequence[Sequence[int]],
        *,
        calculator: Any,
        reactive_pairs: Sequence[tuple[int, int]],
        reference_positions: np.ndarray | None,
        config: RigidDockConfig,
    ) -> None:
        self.template = template
        self.fragments = fragments
        self.config = config
        self.evaluator = BatchedMLIPEvaluator(calculator)
        self.use_rxn = bool(reactive_pairs)
        self.use_ref = reference_positions is not None and config.k_ref_tether > 0.0

        symbols = list(template.get_chemical_symbols())
        needs_all_atoms = any(
            sum(1 for i in frag if symbols[int(i)] != "H") < 3 for frag in fragments
        )
        if needs_all_atoms:
            self._pose_dist: Callable[[np.ndarray, np.ndarray], float] = kabsch_rmsd
        elif not self.use_rxn and reference_positions is None:
            sym_heavy, automorphisms = compute_heavy_automorphisms(symbols, get_bonds(template))
            self._pose_dist = lambda a, b: symmetry_aware_rmsd(a, b, sym_heavy, automorphisms)
        else:
            heavy_idx = np.asarray(
                [i for i, sym in enumerate(symbols) if sym != "H"], dtype=np.intp
            )
            self._pose_dist = (
                (lambda a, b: kabsch_rmsd(a[heavy_idx], b[heavy_idx]))
                if heavy_idx.size
                else kabsch_rmsd
            )

        self.bias = DockingBiasPotential(
            [int(z) for z in template.get_atomic_numbers()],
            fragments,
            positions=np.asarray(template.get_positions(), dtype=np.float64),
            confinement_padding=config.confinement_padding,
            reactive_pairs=reactive_pairs,
            reactive_window_scale=config.reactive_window_scale,
            k_reactive=config.k_reactive,
            clash_scale=config.clash_scale,
            k_clash=config.k_clash,
            k_confine=config.k_confine,
            reference_positions=reference_positions,
            k_ref_tether=config.k_ref_tether,
        )

    def _optimize_se3(
        self,
        seed_poses: Sequence[np.ndarray],
        *,
        max_steps: int,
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
        systems = [RigidBodySystem(pos, self.fragments) for pos in seed_poses]

        def _eval(
            active_idx: np.ndarray, q_active: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            cart_list = [systems[int(t)].forward(q_active[r]) for r, t in enumerate(active_idx)]
            e_mlip, f_list, ok = self.evaluator.evaluate(
                atoms_batch_from_coords(self.template, cart_list),
                properties=("energy", "forces"),
            )
            e_tot = np.full(active_idx.size, np.nan, dtype=np.float64)
            f_q = np.zeros((active_idx.size, systems[0].dof), dtype=np.float64)
            for row_i, traj_i in enumerate(active_idx):
                if not ok[row_i]:
                    continue
                e_b, g_b = self.bias.energy_grad(
                    cart_list[row_i],
                    include_reactive=include_reactive,
                    include_ref_tether=include_ref_tether,
                )
                e_tot[row_i] = float(e_mlip[row_i]) + e_b
                f_q[row_i] = -systems[int(traj_i)].pullback_grad(
                    q_active[row_i], -f_list[row_i] + g_b
                )
            return e_tot, f_q, ok

        res = run_batched_fire(
            [s.zero_coords() for s in systems],
            _eval,
            fmax=self.config.fmax,
            max_steps=max_steps,
            max_step=max_step,
            per_atom_3d=False,
            retract_fn=lambda i, q_r, v_r: systems[i].recenter_if_needed(q_r, v_r),
            rollback_fn=lambda i, snap: systems[i].restore(snap),
        )
        return (
            [systems[i].forward(res.coords[i]) for i in range(len(systems))],
            res.energies,
            res.valid,
            res.converged,
            int(np.sum(res.steps)),
        )

    def _screen(self, initial_poses: Sequence[np.ndarray]) -> list[np.ndarray]:
        e_mlip, _f, ok = self.evaluator.evaluate(
            atoms_batch_from_coords(self.template, initial_poses), properties=("energy",)
        )
        scored: list[tuple[float, int]] = []
        for idx, pos in enumerate(initial_poses):
            if not ok[idx]:
                continue
            e_b, _g = self.bias.energy_grad(
                pos, include_reactive=self.use_rxn, include_ref_tether=self.use_ref
            )
            if math.isfinite(float(e_mlip[idx]) + e_b):
                scored.append((float(e_mlip[idx]) + e_b, idx))
        if not scored:
            raise RuntimeError("MLIP rigid docking screening produced no finite energies")
        scored.sort(key=itemgetter(0))
        selected, _n_dups, _n_win = greedy_rmsd_dedup(
            [initial_poses[idx] for _score, idx in scored],
            self._pose_dist,
            self.config.rmsd_tol,
            max_keep=self.config.n_refine,
        )
        return selected

    def _polish(
        self, poses: Sequence[np.ndarray], converged_flags: Sequence[bool]
    ) -> tuple[list[np.ndarray], list[bool], int]:
        if not (self.config.polish_unbiased and self.config.polish_steps > 0):
            return list(poses), [bool(c) for c in converged_flags], 0
        pol_poses, _e, pol_ok, pol_conv, pol_steps = self._optimize_se3(
            poses,
            max_steps=self.config.polish_steps,
            max_step=min(self.config.max_step, _POLISH_MAX_STEP),
            include_reactive=False,
            include_ref_tether=False,
        )
        numbers = np.asarray(self.template.get_atomic_numbers(), dtype=int)
        out_poses: list[np.ndarray] = []
        out_conv: list[bool] = []
        for orig_p, orig_c, pol_p, ok, conv in zip(
            poses, converged_flags, pol_poses, pol_ok, pol_conv, strict=True
        ):
            if not ok or _has_interfragment_covalent_bond(pol_p, numbers, self.fragments):
                out_poses.append(orig_p)
                out_conv.append(bool(orig_c))
            else:
                out_poses.append(pol_p)
                out_conv.append(bool(conv))
        return out_poses, out_conv, pol_steps

    def _finalize(
        self,
        poses: Sequence[np.ndarray],
        converged_flags: Sequence[bool],
        *,
        n_screened: int,
        n_refined: int,
        n_opt_steps: int,
    ) -> DockResult:
        pure_e, _f, pure_ok = self.evaluator.evaluate(
            atoms_batch_from_coords(self.template, poses), properties=("energy",)
        )
        rank_biased = not (self.config.polish_unbiased and self.config.polish_steps > 0) and (
            self.use_rxn or self.use_ref
        )
        scored_rows: list[tuple[float, float, np.ndarray, bool]] = []
        for i in range(len(poses)):
            if not is_valid_trial(bool(pure_ok[i]), float(pure_e[i]), poses[i]):
                continue
            p_e = float(pure_e[i])
            if rank_biased:
                b_e, _ = self.bias.energy_grad(
                    poses[i], include_reactive=self.use_rxn, include_ref_tether=self.use_ref
                )
                score = p_e + b_e
            else:
                score = p_e
            scored_rows.append((score, p_e, poses[i], bool(converged_flags[i])))
        scored_rows.sort(key=itemgetter(0))
        if not scored_rows:
            raise RuntimeError("MLIP rigid docking produced no finite final poses")
        deduped, _n_dups, _n_win = greedy_rmsd_dedup(
            scored_rows, lambda a, b: self._pose_dist(a[2], b[2]), self.config.rmsd_tol
        )
        frag_e = (
            _evaluate_isolated_fragments(self.template, self.fragments, self.evaluator)
            if self.config.compute_interaction_energy
            else None
        )
        energies = np.asarray([e for _s, e, _p, _c in deduped], dtype=np.float64)
        inter_e = energies - float(sum(frag_e)) if frag_e is not None else None
        out_poses = [
            _stamp_dock_pose(
                self.template,
                energy,
                rank,
                positions=pos,
                interaction_energy=float(inter_e[rank]) if inter_e is not None else None,
            )
            for rank, (_score, energy, pos, _conv) in enumerate(deduped)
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
            converged=bool(deduped[0][3]),
        )

    def run(self, initial_poses: Sequence[np.ndarray]) -> DockResult:
        refine_seeds = self._screen(initial_poses)
        opt_poses, _e, opt_ok, opt_conv, opt_steps = self._optimize_se3(
            refine_seeds,
            max_steps=self.config.max_steps,
            max_step=self.config.max_step,
            include_reactive=self.use_rxn,
            include_ref_tether=self.use_ref,
        )
        surviving = [
            (p, bool(conv)) for p, ok, conv in zip(opt_poses, opt_ok, opt_conv, strict=True) if ok
        ]
        if not surviving:
            logger.warning(
                "All SE(3) docking optimizations failed; falling back to top screened pose."
            )
            polished, pol_conv, pol_steps = [refine_seeds[0]], [False], 0
        else:
            polished, pol_conv, pol_steps = self._polish(
                [p for p, _c in surviving], [c for _p, c in surviving]
            )
        return self._finalize(
            polished,
            pol_conv,
            n_screened=len(initial_poses),
            n_refined=len(refine_seeds),
            n_opt_steps=opt_steps + pol_steps,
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

    _bonds, fragments = _ordered_fragments(assembled)
    if len(fragments) < 2:
        raise ValueError(
            "dock_complex_mlip requires at least 2 disconnected molecular fragments "
            "(found 1 connected component)"
        )

    n_poses = cfg.n_poses if cfg.n_poses is not None else _DEFAULT_N_POSES_COMPLEX
    initial_poses = _generate_poses(
        assembled,
        fragments,
        reactive_pairs,
        n_poses,
        np.random.default_rng(cfg.seed),
        reaction_guided=False,
    )
    return _DockPipeline(
        assembled,
        fragments,
        calculator=calculator,
        reactive_pairs=reactive_pairs,
        reference_positions=None,
        config=cfg,
    ).run(initial_poses)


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
    bonds, fragments = _ordered_fragments(seeded)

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
    initial_poses = _generate_poses(
        seeded,
        fragments,
        pairs,
        n_poses,
        np.random.default_rng(cfg.seed),
        reaction_guided=True,
    )
    seeded_pos = np.asarray(seeded.get_positions(), dtype=np.float64)
    ref_pos = np.asarray(reference.get_positions(), dtype=np.float64)
    f0 = np.asarray(fragments[0], dtype=np.intp)
    f0_set = set(f0.tolist())
    non_anchor = np.asarray([i for i in range(len(seeded)) if i not in f0_set], dtype=np.intp)
    ref_pos = align_rigid_with_roll(
        seeded_pos[f0],
        ref_pos[f0],
        ref_pos,
        ref_aux=seeded_pos[non_anchor] if non_anchor.size else None,
        mov_aux=ref_pos[non_anchor] if non_anchor.size else None,
    )
    return _DockPipeline(
        seeded,
        fragments,
        calculator=calculator,
        reactive_pairs=pairs,
        reference_positions=ref_pos,
        config=cfg,
    ).run(initial_poses)


def dock_reaction_endpoints_mlip(
    endpoints: Sequence[Atoms],
    *,
    calculator: Any,
    config: RigidDockConfig | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[Atoms]:
    """MLIP rigid-dock multi-fragment reaction endpoints anchored on largest conserved fragments.

    Expects index-matched ``endpoints`` (as returned by :func:`align_endpoints`).
    Handles unimolecular-to-bimolecular (``A.B>>C`` / ``C>>A.B``) and bilateral
    multimolecular reactions (``A.B>>C.D``), anchoring both sides on the largest
    conserved heavy-atom scaffold.
    """
    all_converged = True
    if stats_out is not None:
        stats_out.setdefault("n_screened", 0)
        stats_out.setdefault("n_refined", 0)
        stats_out.setdefault("n_opt_steps", 0)
        stats_out["converged"] = True
    if len(endpoints) < 2:
        return [a.copy() for a in endpoints]

    def _dock_side(
        mobile: Atoms, ref: Atoms, reactive_pairs: Sequence[tuple[int, int]] | None = None
    ) -> Atoms:
        nonlocal all_converged
        res = dock_reaction_mlip(
            mobile, ref, calculator=calculator, reactive_pairs=reactive_pairs, config=config
        )
        all_converged = all_converged and res.converged
        if stats_out is not None:
            stats_out["n_screened"] += res.n_screened
            stats_out["n_refined"] += res.n_refined
            stats_out["n_opt_steps"] += res.n_opt_steps
            stats_out["converged"] = bool(all_converged)
        return res.best_atoms

    reactant = endpoints[0].copy()
    product = endpoints[-1].copy()
    r_bonds = get_bonds(reactant)
    p_bonds = get_bonds(product)
    r_comps = len(connected_components(len(reactant), r_bonds))
    p_comps = len(connected_components(len(product), p_bonds))

    formed, broken = bond_changes(list(range(len(reactant))), r_bonds, p_bonds)
    all_reactive = list(set(starmap(bond_key, (*formed, *broken))))
    r_reactive = list(formed) if formed else all_reactive
    p_reactive = list(broken) if broken else all_reactive

    r_out = (
        _dock_side(reactant, product, r_reactive)
        if r_comps > 1 and is_dockable(reactant)
        else reactant
    )
    p_out = (
        _dock_side(product, r_out, p_reactive) if p_comps > 1 and is_dockable(product) else product
    )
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
    identity_map = list(range(len(r_out)))
    for mid in middle_out:
        m_formed, m_broken = bond_changes(identity_map, r_bonds, get_bonds(mid))
        mid.info["formed_bonds"] = [list(pair) for pair in serialize_bonds(m_formed)]
        mid.info["broken_bonds"] = [list(pair) for pair in serialize_bonds(m_broken)]
    return [r_out, *middle_out, p_out]


__all__ = [
    "DockResult",
    "RigidDockConfig",
    "dock_complex_mlip",
    "dock_reaction_endpoints_mlip",
    "dock_reaction_mlip",
]

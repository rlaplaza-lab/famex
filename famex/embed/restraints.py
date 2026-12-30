"""Differentiable graph-topology and stereochemistry restraints in eV / (eV/Å).

Shared by DG-free MLIP 2D->3D embedding, global conformer search, and rigid
docking. Uses only ASE covalent radii and molecular graph connectivity/stereo
(no UFF atom typing or valence-angle targets), so the MLIP determines all
equilibrium bond lengths, angles, hybridization, and coordination geometries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from famex.embed.bounds import expand_ez_lookup
from famex.embed.cleanup import (
    build_chiral_arrays,
    chiral_volume_energy,
    topo_distance_matrix,
    torsion_energy,
)
from famex.embed.dgeom import compute_ez_penalty, count_chiral_violations
from famex.embed.parse import ChiralCenter, EZBond, MolGraph
from famex.io.reaction import COVALENT_SCALE, covalent_radius_for_z, perceive_bonds_from_arrays
from famex.io.reaction_mapping import adjacency_lists
from famex.optimizers.batched_opt import (
    BatchedMLIPEvaluator,
    BatchEvalFn,
    atoms_batch_from_coords,
)
from famex.utils.kabsch import AXIS_NORM_TOL
from famex.utils.validation import bond_key

_DEFAULT_BOND_K = 15.0  # eV / Å^2
_DEFAULT_HARMONIC_BOND_K = 20.0  # eV / Å^2
_DEFAULT_NB_K = 10.0  # eV / Å^2
_DEFAULT_CHIRAL_K = 5.0  # eV / Å^6
_DEFAULT_EZ_V1 = 1.5  # eV
_BOND_FLAT_LO = 0.65
_BOND_FLAT_HI = 1.25
_METAL_BOND_FLAT_HI = 1.55
_NB_13_SCALE = 0.70
_NB_LONG_SCALE = 1.25
_NB_PRECOND_LONG_SCALE = 0.85
_MAX_EZ_PENALTY_VALID = 0.1

METAL_ATOMIC_NUMBERS: frozenset[int] = frozenset(
    {
        3,
        4,
        11,
        12,
        13,
        19,
        20,
        *range(21, 32),
        37,
        38,
        *range(39, 51),
        55,
        56,
        *range(57, 84),
        87,
        88,
        *range(89, 113),
    }
)


@dataclass(frozen=True)
class TopologyCheckResult:
    """Outcome of post-relaxation molecular-graph connectivity verification."""

    preserved: bool
    missing_bonds: tuple[tuple[int, int], ...]
    extra_bonds: tuple[tuple[int, int], ...]


def accumulate_pair_flat_bottom(
    pos: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    r_lo: np.ndarray | None,
    r_hi: np.ndarray | None,
    k: float,
    grad: np.ndarray,
) -> float:
    """Accumulate pairwise harmonic/flat-bottom/one-sided wall energy and gradient in-place.

    Pass ``r_lo == r_hi`` for a harmonic spring, ``r_lo < r_hi`` for a flat-bottom
    well, ``r_hi=None`` for a lower repulsive wall, or ``r_lo=None`` for an upper wall.
    """
    if idx_i.size == 0 or k <= 0.0:
        return 0.0
    vec = pos[idx_j] - pos[idx_i]
    dist = np.sqrt(np.einsum("ij,ij->i", vec, vec))
    diff = np.zeros_like(dist)
    if r_lo is not None:
        diff += np.minimum(0.0, dist - r_lo)
    if r_hi is not None:
        diff += np.maximum(0.0, dist - r_hi)
    active = diff != 0.0
    if not np.any(active):
        return 0.0

    vec_a, dist_a, diff_a = vec[active], dist[active], diff[active]
    tiny = dist_a < AXIS_NORM_TOL
    dist_use = np.where(tiny, AXIS_NORM_TOL, dist_a)
    hat = np.zeros_like(vec_a)
    hat[~tiny] = vec_a[~tiny] / dist_use[~tiny, None]
    hat[tiny, 0] = 1.0
    pair_grad = (k * diff_a)[:, None] * hat
    np.add.at(grad, idx_j[active], pair_grad)
    np.add.at(grad, idx_i[active], -pair_grad)
    return 0.5 * k * float(np.sum(diff_a * diff_a))


def _build_ez_arrays(
    n: int,
    canon_bonds: Sequence[tuple[int, int]],
    ez: Sequence[EZBond],
    v1_ez: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    adj = adjacency_lists(n, canon_bonds)
    lookup = expand_ez_lookup(ez, [tuple(sorted(nbs)) for nbs in adj])
    quartets: list[tuple[int, int, int, int, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for (a, j, k, b), label in sorted(lookup.items()):
        if (a, j, k, b) in seen or (b, k, j, a) in seen:
            continue
        seen.add((a, j, k, b))
        quartets.append((a, j, k, b, -1.0 if label == "cis" else 1.0))
    m = len(quartets)
    return (
        np.asarray([q[0] for q in quartets], dtype=np.intp),
        np.asarray([q[1] for q in quartets], dtype=np.intp),
        np.asarray([q[2] for q in quartets], dtype=np.intp),
        np.asarray([q[3] for q in quartets], dtype=np.intp),
        np.zeros(m, dtype=float),
        np.full(m, float(v1_ez), dtype=float),
        np.asarray([q[4] for q in quartets], dtype=float),
    )


class GraphRestraintModel:
    """Differentiable flat-bottom topology + stereo restraint in eV and eV/Å."""

    def __init__(
        self,
        atomic_numbers: Sequence[int],
        bonds: Sequence[tuple[int, int]],
        *,
        chiral: Sequence[ChiralCenter] = (),
        ez: Sequence[EZBond] = (),
        k_bond: float = _DEFAULT_BOND_K,
        k_harmonic_bond: float = _DEFAULT_HARMONIC_BOND_K,
        k_nb: float = _DEFAULT_NB_K,
        k_chiral: float = _DEFAULT_CHIRAL_K,
        v1_ez: float = _DEFAULT_EZ_V1,
    ) -> None:
        self.n_atoms = len(atomic_numbers)
        self.k_bond = float(k_bond)
        self.k_harmonic_bond = float(k_harmonic_bond)
        self.k_nb = float(k_nb)
        self.k_chiral = float(k_chiral)

        radii = np.asarray([covalent_radius_for_z(int(z)) for z in atomic_numbers], dtype=float)
        canon_bonds = sorted({bond_key(int(i), int(j)) for i, j in bonds if int(i) != int(j)})
        self.bond_i = np.asarray([i for i, _j in canon_bonds], dtype=np.intp)
        self.bond_j = np.asarray([j for _i, j in canon_bonds], dtype=np.intp)
        r0 = radii[self.bond_i] + radii[self.bond_j] if canon_bonds else np.empty(0, dtype=float)
        self.bond_r0 = np.asarray(r0, dtype=float)
        self.bond_r_lo = _BOND_FLAT_LO * self.bond_r0
        is_metal_bond = np.asarray(
            [
                int(atomic_numbers[i]) in METAL_ATOMIC_NUMBERS
                or int(atomic_numbers[j]) in METAL_ATOMIC_NUMBERS
                for i, j in canon_bonds
            ],
            dtype=bool,
        )
        hi_scale = np.where(is_metal_bond, _METAL_BOND_FLAT_HI, _BOND_FLAT_HI)
        self.bond_r_hi = hi_scale * self.bond_r0

        topo = topo_distance_matrix(self.n_atoms, canon_bonds)
        iu, ju = np.triu_indices(self.n_atoms, k=1)
        nb_mask = topo[iu, ju] != 1
        self.nb_i = np.asarray(iu[nb_mask], dtype=np.intp)
        self.nb_j = np.asarray(ju[nb_mask], dtype=np.intp)
        is_13 = topo[self.nb_i, self.nb_j] == 2
        r_nb = radii[self.nb_i] + radii[self.nb_j]
        self.nb_d_homotopy = np.asarray(
            np.where(is_13, _NB_13_SCALE * r_nb, _NB_LONG_SCALE * r_nb), dtype=float
        )
        self.nb_d_precond = np.asarray(
            np.where(is_13, _NB_13_SCALE * r_nb, _NB_PRECOND_LONG_SCALE * r_nb), dtype=float
        )

        self.chi_a, self.chi_b, self.chi_c, self.chi_d, self.chi_vmin = build_chiral_arrays(chiral)
        (
            self.tor_i,
            self.tor_j,
            self.tor_k,
            self.tor_l,
            self.tor_v2,
            self.tor_v1,
            self.tor_v1_sign,
        ) = _build_ez_arrays(self.n_atoms, canon_bonds, ez, v1_ez)

    @classmethod
    def from_molgraph(cls, graph: MolGraph) -> GraphRestraintModel:
        """Build a :class:`GraphRestraintModel` directly from ``graph``."""
        return cls(
            graph.numbers,
            [(i, j) for i, j, _o in graph.bonds],
            chiral=graph.chiral,
            ez=graph.ez,
        )

    def energy_grad(
        self,
        coords: np.ndarray,
        *,
        w_topo: float = 1.0,
        w_stereo: float = 1.0,
        harmonic_bonds: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Return ``(energy_eV, grad_eV_per_Ang)`` of shape ``(N, 3)``."""
        pos = np.asarray(coords, dtype=np.float64).reshape(self.n_atoms, 3)
        grad = np.zeros_like(pos)
        energy = 0.0

        if w_topo > 0.0:
            if harmonic_bonds:
                energy += accumulate_pair_flat_bottom(
                    pos,
                    self.bond_i,
                    self.bond_j,
                    self.bond_r0,
                    self.bond_r0,
                    w_topo * self.k_harmonic_bond,
                    grad,
                )
            else:
                energy += accumulate_pair_flat_bottom(
                    pos,
                    self.bond_i,
                    self.bond_j,
                    self.bond_r_lo,
                    self.bond_r_hi,
                    w_topo * self.k_bond,
                    grad,
                )
            d_cut = self.nb_d_precond if harmonic_bonds else self.nb_d_homotopy
            energy += accumulate_pair_flat_bottom(
                pos, self.nb_i, self.nb_j, d_cut, None, w_topo * self.k_nb, grad
            )

        if w_stereo > 0.0:
            if self.chi_a.size > 0:
                energy += chiral_volume_energy(
                    pos,
                    grad,
                    self.chi_a,
                    self.chi_b,
                    self.chi_c,
                    self.chi_d,
                    self.chi_vmin,
                    k_chiral=w_stereo * self.k_chiral,
                )
            if self.tor_i.size > 0:
                energy += torsion_energy(
                    pos,
                    grad,
                    self.tor_i,
                    self.tor_j,
                    self.tor_k,
                    self.tor_l,
                    self.tor_v2,
                    w_stereo * self.tor_v1,
                    self.tor_v1_sign,
                )
        return float(energy), grad


def make_restrained_eval_fn(
    template: Atoms,
    evaluator: BatchedMLIPEvaluator,
    restraint: GraphRestraintModel,
    *,
    w_topo: float = 1.0,
    w_stereo: float = 1.0,
) -> BatchEvalFn:
    """Build a ``run_batched_fire`` callback combining ``E_MLIP + w_topo*E_topo + w_stereo*E_s``."""
    n = len(template)

    def _eval(
        active_idx: np.ndarray, x_active: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        coords_seq = [x_active[row_i].reshape(n, 3) for row_i in range(active_idx.size)]
        e_mlip, f_mlip_list, ok = evaluator.evaluate(
            atoms_batch_from_coords(template, coords_seq), properties=("energy", "forces")
        )
        e_tot = e_mlip.copy()
        f_tot = np.zeros((active_idx.size, 3 * n), dtype=np.float64)
        for row_i, pos_i in enumerate(coords_seq):
            if not ok[row_i]:
                continue
            e_r, g_r = restraint.energy_grad(
                pos_i, w_topo=w_topo, w_stereo=w_stereo, harmonic_bonds=False
            )
            e_tot[row_i] = float(e_mlip[row_i]) + e_r
            f_tot[row_i] = (f_mlip_list[row_i] - g_r).reshape(-1)
        return e_tot, f_tot, ok

    return _eval


def check_topology_preserved(
    atoms: Atoms,
    expected_bonds: Sequence[tuple[int, int]],
    *,
    covalent_scale: float = _BOND_FLAT_HI,
    metal_bond_scale: float = _METAL_BOND_FLAT_HI,
    min_bond_scale: float = 0.55,
) -> TopologyCheckResult:
    """Verify that relaxed ``atoms`` preserves expected covalent connectivity."""
    positions = np.asarray(atoms.get_positions(), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    expected_set = {bond_key(int(i), int(j)) for i, j in expected_bonds if int(i) != int(j)}
    if not np.all(np.isfinite(positions)):
        return TopologyCheckResult(
            preserved=False, missing_bonds=tuple(sorted(expected_set)), extra_bonds=()
        )
    if len(atoms) < 2:
        return TopologyCheckResult(
            preserved=not expected_set, missing_bonds=tuple(sorted(expected_set)), extra_bonds=()
        )

    sorted_expected = sorted(expected_set)
    missing: list[tuple[int, int]] = []
    if sorted_expected:
        radii = np.asarray(
            [covalent_radius_for_z(int(z), dummy_zero=True) for z in numbers], dtype=float
        )
        ei, ej = np.asarray(sorted_expected, dtype=np.intp).T
        dists = np.linalg.norm(positions[ej] - positions[ei], axis=1)
        r_sum = radii[ei] + radii[ej]
        is_metal = np.isin(numbers[ei], tuple(METAL_ATOMIC_NUMBERS)) | np.isin(
            numbers[ej], tuple(METAL_ATOMIC_NUMBERS)
        )
        hi_scale = np.where(is_metal, metal_bond_scale, covalent_scale)
        non_dummy = (numbers[ei] > 0) & (numbers[ej] > 0)
        ok = (~non_dummy) | ((dists >= min_bond_scale * r_sum) & (dists <= hi_scale * r_sum))
        missing = [pair for pair, good in zip(sorted_expected, ok, strict=True) if not good]

    extra_scale = min(float(covalent_scale), COVALENT_SCALE)
    extra = [
        pair
        for pair in perceive_bonds_from_arrays(positions, numbers, scale=extra_scale)
        if pair not in expected_set
    ]
    return TopologyCheckResult(
        preserved=(not missing and not extra),
        missing_bonds=tuple(missing),
        extra_bonds=tuple(extra),
    )


def check_stereo_preserved(coords: np.ndarray, graph: MolGraph) -> tuple[bool, int, float]:
    """Return ``(stereo_ok, chiral_violations, ez_penalty)`` for ``coords``."""
    chiral_bad = count_chiral_violations(coords, graph)
    ez_bad = compute_ez_penalty(coords, graph)
    return (chiral_bad == 0 and ez_bad <= _MAX_EZ_PENALTY_VALID), chiral_bad, ez_bad


__all__ = [
    "GraphRestraintModel",
    "TopologyCheckResult",
    "accumulate_pair_flat_bottom",
    "check_stereo_preserved",
    "check_topology_preserved",
    "make_restrained_eval_fn",
]

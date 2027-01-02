"""Differentiable graph-topology and stereochemistry restraints in eV / (eV/Å).

Shared by DG-free MLIP 2D->3D embedding and global conformer search. Uses only
ASE covalent radii and molecular graph connectivity/stereo (no UFF atom typing
or valence-angle targets), so the MLIP determines all equilibrium bond lengths,
angles, hybridization, and coordination geometries.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from famex.embed.parse import ChiralCenter, EZBond, MolGraph
from famex.embed.stereo import (
    MAX_EZ_PENALTY,
    compute_ez_penalty,
    count_chiral_violations,
    expand_ez_lookup,
    signed_tetrahedral_volume,
)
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
_MIN_BOND_SCALE = 0.55
_NB_13_SCALE = 0.70
_NB_LONG_SCALE = 1.25
_NB_PRECOND_LONG_SCALE = 0.85
_TORSION_NORM_SQ_FLOOR = 1e-14
_CHIRAL_VMIN_EXPLICIT = 0.15
_CHIRAL_VMIN_IMPLICIT_H = 0.08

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
_IS_METAL_Z = np.zeros(119, dtype=bool)
_IS_METAL_Z[list(METAL_ATOMIC_NUMBERS)] = True


def _unpack_cols(rows: Sequence[Sequence[Any]], dtypes: Sequence[Any]) -> tuple[np.ndarray, ...]:
    if not rows:
        return tuple(np.empty(0, dtype=dt) for dt in dtypes)
    arr = np.asarray(rows, dtype=float).T
    return tuple(np.asarray(col, dtype=dt) for col, dt in zip(arr, dtypes, strict=True))


def accumulate_pair_flat_bottom(
    pos: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    r_lo: np.ndarray | None,
    r_hi: np.ndarray | None,
    k: float | np.ndarray,
    grad: np.ndarray,
) -> float:
    """Accumulate pairwise harmonic/flat-bottom/one-sided wall energy and gradient in-place."""
    if idx_i.size == 0 or (not isinstance(k, np.ndarray) and k <= 0.0):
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
    k_a: float | np.ndarray = k[active] if isinstance(k, np.ndarray) else k
    pair_grad = (k_a * diff_a)[:, None] * hat
    np.add.at(grad, idx_j[active], pair_grad)
    np.add.at(grad, idx_i[active], -pair_grad)
    return 0.5 * float(np.sum(k_a * diff_a * diff_a))


def _topo_distance_matrix(n: int, bonds: Sequence[tuple[int, int]]) -> np.ndarray:
    if n == 0 or not bonds:
        mat = np.full((n, n), -1, dtype=int)
        np.fill_diagonal(mat, 0)
        return mat
    rows = [int(b[0]) for b in bonds] + [int(b[1]) for b in bonds]
    cols = [int(b[1]) for b in bonds] + [int(b[0]) for b in bonds]
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    dists = shortest_path(adj, directed=False, unweighted=True)
    return np.asarray(np.where(np.isfinite(dists), dists, -1), dtype=int)


def _build_chiral_arrays(
    chiral: Sequence[ChiralCenter],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a, b, c, d = (np.asarray([s.neighbors[k] for s in chiral], dtype=np.intp) for k in range(4))
    vmin = np.asarray(
        [
            _CHIRAL_VMIN_IMPLICIT_H if s.center in s.neighbors else _CHIRAL_VMIN_EXPLICIT
            for s in chiral
        ],
        dtype=float,
    )
    return a, b, c, d, vmin


def _chiral_volume_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    chi_a: np.ndarray,
    chi_b: np.ndarray,
    chi_c: np.ndarray,
    chi_d: np.ndarray,
    chi_vmin: np.ndarray,
    k_chiral: float,
) -> float:
    """One-sided signed tetrahedral volume penalty ``0.5 * k * max(0, v_min - vol)^2``."""
    if chi_a.size == 0:
        return 0.0
    vol = np.asarray(signed_tetrahedral_volume(coords, chi_a, chi_b, chi_c, chi_d), dtype=float)
    diff = vol - chi_vmin
    violated = diff < 0.0
    if not np.any(violated):
        return 0.0

    idx_a, idx_b, idx_c, idx_d = chi_a[violated], chi_b[violated], chi_c[violated], chi_d[violated]
    v1_v = coords[idx_a] - coords[idx_d]
    v2_v = coords[idx_b] - coords[idx_d]
    v3_v = coords[idx_c] - coords[idx_d]
    diff_v = diff[violated]
    scale = (0.25 * k_chiral * diff_v)[:, None]
    ga = scale * np.cross(v2_v, v3_v)
    gb = scale * np.cross(v3_v, v1_v)
    gc = scale * np.cross(v1_v, v2_v)
    np.add.at(grad, idx_a, ga)
    np.add.at(grad, idx_b, gb)
    np.add.at(grad, idx_c, gc)
    np.add.at(grad, idx_d, -(ga + gb + gc))
    return 0.5 * k_chiral * float(np.sum(diff_v * diff_v))


def _ez_torsion_energy(
    coords: np.ndarray,
    grad: np.ndarray,
    tor_i: np.ndarray,
    tor_j: np.ndarray,
    tor_k: np.ndarray,
    tor_l: np.ndarray,
    tor_v1: np.ndarray,
    tor_v1_sign: np.ndarray,
    *,
    v1_scale: float = 1.0,
) -> float:
    """Vectorized 1-fold E/Z restraint with Blondel-Karplus gradients."""
    if tor_i.size == 0:
        return 0.0
    b0 = coords[tor_j] - coords[tor_i]
    b1 = coords[tor_k] - coords[tor_j]
    b2 = coords[tor_l] - coords[tor_k]
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    n1_sq = np.einsum("ij,ij->i", n1, n1)
    n2_sq = np.einsum("ij,ij->i", n2, n2)
    b1_sq = np.einsum("ij,ij->i", b1, b1)
    valid = (
        (n1_sq > _TORSION_NORM_SQ_FLOOR)
        & (n2_sq > _TORSION_NORM_SQ_FLOOR)
        & (b1_sq > _TORSION_NORM_SQ_FLOOR)
    )
    if not np.any(valid):
        return 0.0

    idx_i, idx_j, idx_k, idx_l = tor_i[valid], tor_j[valid], tor_k[valid], tor_l[valid]
    b0_v, b1_v, b2_v = b0[valid], b1[valid], b2[valid]
    n1_v, n2_v = n1[valid], n2[valid]
    n1_sq_v, n2_sq_v, b1_sq_v = n1_sq[valid], n2_sq[valid], b1_sq[valid]
    b1_norm_v = np.sqrt(b1_sq_v)
    v1_v = tor_v1[valid] if v1_scale == 1.0 else v1_scale * tor_v1[valid]
    s1_v = tor_v1_sign[valid]

    n1_hat = n1_v / np.sqrt(n1_sq_v)[:, None]
    n2_hat = n2_v / np.sqrt(n2_sq_v)[:, None]
    m1 = np.cross(n1_hat, b1_v / b1_norm_v[:, None])
    cos_phi = np.clip(np.einsum("ij,ij->i", n1_hat, n2_hat), -1.0, 1.0)
    sin_phi = np.clip(np.einsum("ij,ij->i", m1, n2_hat), -1.0, 1.0)

    energy_terms = 0.5 * v1_v * (1.0 + s1_v * cos_phi)
    d_e_d_phi = -0.5 * v1_v * s1_v * sin_phi

    dphi_dri = (b1_norm_v / n1_sq_v)[:, None] * n1_v
    dphi_drl = -(b1_norm_v / n2_sq_v)[:, None] * n2_v
    c01 = np.einsum("ij,ij->i", b0_v, b1_v) / b1_sq_v
    c21 = np.einsum("ij,ij->i", b2_v, b1_v) / b1_sq_v
    dphi_drj = (-1.0 - c01)[:, None] * dphi_dri + c21[:, None] * dphi_drl
    dphi_drk = -(dphi_dri + dphi_drj + dphi_drl)

    scale = d_e_d_phi[:, None]
    np.add.at(grad, idx_i, scale * dphi_dri)
    np.add.at(grad, idx_j, scale * dphi_drj)
    np.add.at(grad, idx_k, scale * dphi_drk)
    np.add.at(grad, idx_l, scale * dphi_drl)
    return float(np.sum(energy_terms))


def _build_ez_arrays(
    n: int,
    canon_bonds: Sequence[tuple[int, int]],
    ez: Sequence[EZBond],
    v1_ez: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not ez:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty(0, dtype=float)
        return empty_i, empty_i, empty_i, empty_i, empty_f, empty_f
    adj = adjacency_lists(n, canon_bonds)
    lookup = expand_ez_lookup(ez, [tuple(sorted(nbs)) for nbs in adj])
    quartets: list[tuple[int, int, int, int, float, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for (a, j, k, b), label in sorted(lookup.items()):
        if (a, j, k, b) in seen or (b, k, j, a) in seen:
            continue
        seen.add((a, j, k, b))
        quartets.append((a, j, k, b, float(v1_ez), -1.0 if label == "cis" else 1.0))
    tor_i, tor_j, tor_k, tor_l, tor_v1, tor_v1_sign = _unpack_cols(
        quartets, (np.intp, np.intp, np.intp, np.intp, float, float)
    )
    return tor_i, tor_j, tor_k, tor_l, tor_v1, tor_v1_sign


class GraphRestraintModel:
    """Differentiable flat-bottom topology + stereo restraint in eV and eV/Å."""

    def __init__(
        self,
        atomic_numbers: Sequence[int],
        bonds: Sequence[tuple[int, int]],
        *,
        chiral: Sequence[ChiralCenter] = (),
        ez: Sequence[EZBond] = (),
    ) -> None:
        self.n_atoms = len(atomic_numbers)

        radii = np.asarray([covalent_radius_for_z(int(z)) for z in atomic_numbers], dtype=float)
        canon_bonds = sorted({bond_key(int(i), int(j)) for i, j in bonds if int(i) != int(j)})
        self.bond_i = np.asarray([i for i, _j in canon_bonds], dtype=np.intp)
        self.bond_j = np.asarray([j for _i, j in canon_bonds], dtype=np.intp)
        r0 = radii[self.bond_i] + radii[self.bond_j] if canon_bonds else np.empty(0, dtype=float)
        self.bond_r0 = np.asarray(r0, dtype=float)
        self.bond_r_lo = _BOND_FLAT_LO * self.bond_r0
        z_arr = np.asarray(atomic_numbers, dtype=np.intp)
        is_metal_atom = (
            (z_arr >= 0)
            & (z_arr < _IS_METAL_Z.size)
            & _IS_METAL_Z[np.clip(z_arr, 0, _IS_METAL_Z.size - 1)]
        )
        is_metal_bond = (
            is_metal_atom[self.bond_i] | is_metal_atom[self.bond_j]
            if canon_bonds
            else np.empty(0, dtype=bool)
        )
        hi_scale = np.where(is_metal_bond, _METAL_BOND_FLAT_HI, _BOND_FLAT_HI)
        self.bond_r_hi = hi_scale * self.bond_r0

        topo = _topo_distance_matrix(self.n_atoms, canon_bonds)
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

        self._chiral = _build_chiral_arrays(chiral)
        self._torsions = _build_ez_arrays(self.n_atoms, canon_bonds, ez, _DEFAULT_EZ_V1)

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
            r_lo, r_hi, k_bond = (
                (self.bond_r0, self.bond_r0, _DEFAULT_HARMONIC_BOND_K)
                if harmonic_bonds
                else (self.bond_r_lo, self.bond_r_hi, _DEFAULT_BOND_K)
            )
            energy += accumulate_pair_flat_bottom(
                pos, self.bond_i, self.bond_j, r_lo, r_hi, w_topo * k_bond, grad
            )
            d_cut = self.nb_d_precond if harmonic_bonds else self.nb_d_homotopy
            energy += accumulate_pair_flat_bottom(
                pos, self.nb_i, self.nb_j, d_cut, None, w_topo * _DEFAULT_NB_K, grad
            )

        if w_stereo > 0.0:
            energy += _chiral_volume_energy(
                pos, grad, *self._chiral, k_chiral=w_stereo * _DEFAULT_CHIRAL_K
            )
            energy += _ez_torsion_energy(pos, grad, *self._torsions, v1_scale=w_stereo)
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
) -> bool:
    """Verify that relaxed ``atoms`` preserves expected covalent connectivity."""
    positions = np.asarray(atoms.get_positions(), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    expected_set = {bond_key(int(i), int(j)) for i, j in expected_bonds if int(i) != int(j)}
    if not np.all(np.isfinite(positions)):
        return False
    if len(atoms) < 2:
        return not expected_set

    sorted_expected = sorted(expected_set)
    if sorted_expected:
        radii = np.asarray(
            [covalent_radius_for_z(int(z), dummy_zero=True) for z in numbers], dtype=float
        )
        ei, ej = np.asarray(sorted_expected, dtype=np.intp).T
        dists = np.linalg.norm(positions[ej] - positions[ei], axis=1)
        r_sum = radii[ei] + radii[ej]
        zi = numbers[ei]
        zj = numbers[ej]
        max_z = len(_IS_METAL_Z) - 1
        is_metal = _IS_METAL_Z[np.clip(zi, 0, max_z)] | _IS_METAL_Z[np.clip(zj, 0, max_z)]
        hi_scale = np.where(is_metal, _METAL_BOND_FLAT_HI, _BOND_FLAT_HI)
        non_dummy = (zi > 0) & (zj > 0)
        ok = (~non_dummy) | ((dists >= _MIN_BOND_SCALE * r_sum) & (dists <= hi_scale * r_sum))
        if not bool(np.all(ok)):
            return False

    return all(
        pair in expected_set
        for pair in perceive_bonds_from_arrays(positions, numbers, scale=COVALENT_SCALE)
    )


def check_stereo_preserved(coords: np.ndarray, graph: MolGraph) -> bool:
    """Return True if ``coords`` satisfies all chiral and E/Z stereo annotations in ``graph``."""
    return (
        count_chiral_violations(coords, graph) == 0
        and compute_ez_penalty(coords, graph) <= MAX_EZ_PENALTY
    )


__all__ = [
    "METAL_ATOMIC_NUMBERS",
    "GraphRestraintModel",
    "accumulate_pair_flat_bottom",
    "check_stereo_preserved",
    "check_topology_preserved",
    "make_restrained_eval_fn",
]

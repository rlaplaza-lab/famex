"""Unit tests for famex.utils.kabsch rigid alignment, rotations, and deduplication."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

import famex.utils.kabsch as kabsch_mod
from famex.utils.kabsch import (
    align_rigid_with_roll,
    fibonacci_sphere,
    greedy_rmsd_dedup,
    kabsch_rmsd,
    kabsch_transform,
    proper_rotation_about_origin,
    rodrigues_rotation_matrix,
)
from tests.helpers import random_proper_rotation


def test_kabsch_all_exports_resolve() -> None:
    assert len(kabsch_mod.__all__) > 0
    for name in kabsch_mod.__all__:
        assert hasattr(kabsch_mod, name)
        assert getattr(kabsch_mod, name) is not None


def test_rodrigues_rotation_matrix_and_row_column_convention() -> None:
    np.testing.assert_allclose(rodrigues_rotation_matrix(np.zeros(3), 1.2), np.eye(3), atol=1e-14)
    rz90 = rodrigues_rotation_matrix(np.array([0.0, 0.0, 2.0]), 0.5 * np.pi)
    assert float(np.linalg.det(rz90)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(rz90 @ rz90.T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(rz90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-14)

    rz180 = rodrigues_rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi)
    np.testing.assert_allclose(rz180 @ np.array([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-14)

    # Column-vector Rodrigues vs row-vector Kabsch convention: mov @ R_col.T == (R_col @ mov.T).T
    axis = np.array([1.0, -2.0, 0.5], dtype=float)
    r_col = rodrigues_rotation_matrix(axis, 1.15)
    mov = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.2, -0.4],
            [-0.5, 1.1, 0.8],
            [0.4, -0.7, 1.5],
        ],
        dtype=float,
    )
    ref_row = mov @ r_col.T
    ref_col = (r_col @ mov.T).T
    np.testing.assert_allclose(ref_row, ref_col, atol=1e-14)

    r_kabsch, trans, rmsd = kabsch_transform(ref_row, mov)
    np.testing.assert_allclose(r_kabsch, r_col.T, atol=1e-12)
    np.testing.assert_allclose(trans, np.zeros(3), atol=1e-12)
    assert rmsd == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(mov @ r_kabsch + trans, ref_col, atol=1e-12)


def test_proper_rotation_about_origin_edge_cases_and_reflection_guard() -> None:
    np.testing.assert_allclose(
        proper_rotation_about_origin(np.zeros((0, 3)), np.zeros((0, 3))), np.eye(3)
    )
    with pytest.raises(ValueError, match="matching point counts"):
        proper_rotation_about_origin(np.zeros((2, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        proper_rotation_about_origin(np.array([[np.nan, 0.0, 0.0]]), np.zeros((1, 3)))

    # Pure mirror reflection must still return a proper SO(3) rotation with det == +1.
    ref = np.array(
        [
            [1.0, 0.2, -0.3],
            [-0.4, 1.5, 0.7],
            [0.3, -0.8, 1.2],
            [-0.9, -0.5, -0.6],
        ],
        dtype=float,
    )
    mirrored = ref.copy()
    mirrored[:, 0] *= -1.0
    rot = proper_rotation_about_origin(ref, mirrored)
    assert float(np.linalg.det(rot)) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)


def test_kabsch_transform_rmsd_and_chirality(methane_molecule: Atoms) -> None:
    with pytest.raises(ValueError, match="matching point counts"):
        kabsch_transform(np.zeros((1, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        kabsch_transform(np.array([[np.nan, 0.0, 0.0]]), np.zeros((1, 3)))

    assert kabsch_transform(np.zeros((0, 3)), np.zeros((0, 3)))[2] == 0.0
    rot1, trans1, rmsd1 = kabsch_transform(np.array([[1.0, 2.0, 3.0]]), np.array([[0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(rot1, np.eye(3))
    np.testing.assert_allclose(trans1, [1.0, 2.0, 3.0])
    assert rmsd1 == 0.0

    assert kabsch_rmsd(np.zeros((1, 3)), np.zeros((2, 3))) == float("inf")
    assert kabsch_rmsd(np.zeros((0, 3)), np.zeros((0, 3))) == pytest.approx(0.0, abs=1e-12)

    pos1 = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    pos2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.3, 0.9, 0.0]])
    raw_rmsd = float(np.sqrt(np.mean(np.sum((pos1 - pos2) ** 2, axis=1))))
    aligned_rmsd = kabsch_rmsd(pos1, pos2)
    assert aligned_rmsd > 0.0
    assert aligned_rmsd <= raw_rmsd + 1e-12
    assert kabsch_rmsd(pos1, pos1) == pytest.approx(0.0, abs=1e-12)

    ch4 = methane_molecule.copy()
    rotation = random_proper_rotation(np.random.default_rng(0))
    rotated = ch4.get_positions() @ rotation.T + np.array([2.0, -3.0, 1.5])
    assert kabsch_rmsd(ch4.get_positions(), rotated) < 1e-8

    # Mirror image must not collapse to ~0 under proper-rotation Kabsch.
    mirror = ch4.get_positions().copy()
    mirror[:, 0] *= -1.0
    assert kabsch_rmsd(ch4.get_positions(), mirror) > 1.0


def test_align_rigid_with_roll_cores_and_nontrivial_2pt_roll() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="matching core point counts"):
        align_rigid_with_roll(np.zeros((1, 3)), np.zeros((2, 3)), pts)
    with pytest.raises(ValueError, match="auxiliary point counts"):
        align_rigid_with_roll(
            pts[:2], pts[:2], pts, ref_aux=np.array([[0.0, 0.0, 1.0]]), mov_aux=np.zeros((2, 3))
        )

    np.testing.assert_allclose(align_rigid_with_roll(np.zeros((0, 3)), np.zeros((0, 3)), pts), pts)
    out_1_no_aux = align_rigid_with_roll(
        np.array([[2.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]), pts
    )
    np.testing.assert_allclose(out_1_no_aux[0], [2.0, 0.0, 0.0])

    out_1_aux = align_rigid_with_roll(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        pts,
        ref_aux=np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
        mov_aux=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )
    np.testing.assert_allclose(out_1_aux[1], [0.0, 1.0, 0.0], atol=1e-12)

    out_2_no_aux = align_rigid_with_roll(pts[:2], pts[:2], pts)
    np.testing.assert_allclose(out_2_no_aux[:2], pts[:2], atol=1e-12)
    out_2_collinear = align_rigid_with_roll(
        pts[:2],
        pts[:2],
        pts,
        ref_aux=np.array([[2.0, 0.0, 0.0]]),
        mov_aux=np.array([[2.0, 0.0, 0.0]]),
    )
    np.testing.assert_allclose(out_2_collinear[:2], pts[:2], atol=1e-12)
    out_2_roll = align_rigid_with_roll(
        pts[:2],
        pts[:2],
        pts,
        ref_aux=np.array([[0.0, 0.0, 1.0]]),
        mov_aux=np.array([[0.0, 1.0, 0.0]]),
    )
    np.testing.assert_allclose(out_2_roll[2], [0.0, 0.0, 1.0], atol=1e-12)

    # 2-point align_rigid_with_roll with non-identity 3D rotation, translation, and bond roll.
    mov_pts = np.array(
        [
            [0.2, -0.3, 0.1],
            [1.6, 0.4, -0.2],
            [0.8, 1.2, 0.9],
            [-0.4, 0.7, -1.1],
        ],
        dtype=float,
    )
    rot_true = random_proper_rotation(np.random.default_rng(17))
    trans_true = np.array([-3.5, 2.2, 1.4], dtype=float)
    ref_pts = mov_pts @ rot_true.T + trans_true
    aligned_2pt = align_rigid_with_roll(
        ref_pts[:2],
        mov_pts[:2],
        mov_pts,
        ref_aux=ref_pts[2:],
        mov_aux=mov_pts[2:],
    )
    np.testing.assert_allclose(aligned_2pt, ref_pts, atol=1e-12)

    # >=3-point core uses full Kabsch rigid map.
    aligned_3pt = align_rigid_with_roll(ref_pts[:3], mov_pts[:3], mov_pts)
    np.testing.assert_allclose(aligned_3pt, ref_pts, atol=1e-12)


def test_fibonacci_sphere() -> None:
    s0 = fibonacci_sphere(0)
    assert s0.shape == (0, 3)

    s1 = fibonacci_sphere(1)
    assert s1.shape == (1, 3)
    np.testing.assert_allclose(s1, [[1.0, 0.0, 0.0]], atol=1e-14)

    s10 = fibonacci_sphere(10)
    assert s10.shape == (10, 3)
    np.testing.assert_allclose(np.linalg.norm(s10, axis=1), np.ones(10), atol=1e-12)
    np.testing.assert_allclose(s10, fibonacci_sphere(10), atol=0.0)
    assert float(np.min(s10[:, 1])) == pytest.approx(-1.0, abs=1e-12)
    assert float(np.max(s10[:, 1])) == pytest.approx(1.0, abs=1e-12)
    dists = np.linalg.norm(s10[:, None, :] - s10[None, :, :], axis=-1)
    iu = np.triu_indices(10, k=1)
    assert float(np.min(dists[iu])) > 0.5


def test_greedy_rmsd_dedup() -> None:
    assert greedy_rmsd_dedup([], lambda a, b: 0.0, rmsd_tol=0.1) == ([], 0, 0)

    # Items as (label, x_coord, energy) sorted by energy ascending.
    items = [
        ("a", 0.0, 0.00),
        ("b_dup_same_e", 0.05, 0.005),
        ("c_close_high_de", 0.05, 0.05),
        ("d_distinct", 1.0, 0.06),
        ("e_over_window", 2.0, 0.25),
        ("f_distinct2", 3.0, 0.08),
    ]
    dist_fn = lambda u, v: abs(u[1] - v[1])  # noqa: E731
    energy_fn = lambda u: u[2]  # noqa: E731

    kept, n_dups, n_window = greedy_rmsd_dedup(
        items,
        dist_fn,
        rmsd_tol=0.1,
        energy_fn=energy_fn,
        energy_tol=0.01,
        energy_window=0.10,
    )
    assert [x[0] for x in kept] == ["a", "c_close_high_de", "d_distinct", "f_distinct2"]
    assert n_dups == 1
    assert n_window == 1

    # max_keep stops early once cap is reached.
    kept_capped, n_dups_cap, n_win_cap = greedy_rmsd_dedup(
        items,
        dist_fn,
        rmsd_tol=0.1,
        energy_fn=energy_fn,
        energy_tol=0.01,
        energy_window=0.10,
        max_keep=2,
    )
    assert [x[0] for x in kept_capped] == ["a", "c_close_high_de"]
    assert n_dups_cap == 1
    assert n_win_cap == 0

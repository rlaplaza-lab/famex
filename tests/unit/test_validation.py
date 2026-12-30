from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest
from ase import Atoms

from famex.core.explorer import Explorer
from famex.utils.kabsch import (
    align_rigid_with_roll,
    kabsch_rmsd,
    kabsch_transform,
    proper_rotation_about_origin,
    rodrigues_rotation_matrix,
)
from famex.utils.validation import (
    bond_key,
    clean_optional_str,
    is_finite_number,
    optional_finite_float,
    optional_int,
    require_compatible_structures,
    require_int_at_least,
    require_non_empty_molecular_atoms,
    require_non_negative_float,
    require_non_periodic,
    require_positive_float,
    require_positive_int,
)
from tests.helpers import h2_atoms


class TestRequireCompatibleStructures:
    def test_compatible_and_incompatible_atoms(self):
        atoms1, atoms2 = h2_atoms(1.0), h2_atoms(1.1)
        require_compatible_structures([atoms1, atoms2], ["s0", "s1"])

        h2s = Atoms("H2S", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        with pytest.raises(ValueError, match=r"Atom counts do not match.*2 atoms.*3 atoms"):
            require_compatible_structures([atoms1, h2s], ["path segment 0", "s1"])

        he2 = Atoms("He2", positions=[[0, 0, 0], [1, 0, 0]])
        with pytest.raises(ValueError, match=r"Element mismatch at index 0.*H.*He"):
            require_compatible_structures([atoms1, he2], ["s0", "s1"])

        left = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]])
        right = Atoms("OC", positions=[[0, 0, 0], [1.2, 0, 0]])
        with pytest.raises(ValueError, match="Element mismatch at index 0"):
            Explorer([left, right], backend="mock", target="path", strategy="interpolate")

        # Regression: 2-point align_rigid_with_roll rejects mismatched auxiliary lengths.
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="auxiliary point counts"):
            align_rigid_with_roll(
                pts, pts, pts, ref_aux=np.array([[0.0, 0.0, 1.0]]), mov_aux=np.zeros((2, 3))
            )


def test_scalar_parsers_clean_str_and_bond_key() -> None:
    assert optional_int(3) == 3
    assert optional_int("7") == 7
    assert optional_int(3.0) == 3
    assert optional_int(np.float64(4.0)) == 4
    assert optional_int(Decimal("3")) == 3
    for bad in (
        None,
        "x",
        True,
        False,
        np.bool_(True),
        3.5,
        np.float64(-2.25),
        float("nan"),
        float("inf"),
        np.array([1]),
        np.array(True),
        np.array(5.5),
        np.array(3),
        Decimal("1.5"),
        Decimal("NaN"),
        np.complex128(1 + 5j),
    ):
        assert optional_int(bad) is None

    for bad_f in (np.complex128(1 + 5j), 10**400, np.array(True), np.array(5.5)):
        assert optional_finite_float(bad_f) is None
    assert optional_finite_float(Decimal("1.5")) == pytest.approx(1.5)
    assert is_finite_number(10**400) is False

    assert clean_optional_str("  hello  ") == "hello"
    assert clean_optional_str("") is None
    assert clean_optional_str("   ") is None
    assert clean_optional_str(None) is None

    assert bond_key(2, 0) == (0, 2)
    assert bond_key(1, 1) == (1, 1)


def test_require_numeric_and_molecular_atoms_helpers() -> None:
    assert require_positive_float("x", 1.5) == 1.5
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="positive"):
            require_positive_float("x", bad)

    assert require_non_negative_float("x", 0.0) == 0.0
    assert require_non_negative_float("x", 2.5) == 2.5
    for bad in (-0.1, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="non-negative"):
            require_non_negative_float("x", bad)

    assert require_int_at_least("n", 0, 0) == 0
    assert require_int_at_least("n", np.int64(3), 2) == 3
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="integer >="):
            require_int_at_least("n", bad, 0)

    assert require_positive_int("k", 1) == 1
    for bad in (0, -2, False, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            require_positive_int("k", bad)

    from famex.utils.validation import validate_unique_index_list

    with pytest.raises(ValueError, match="sequence of integer indices"):
        validate_unique_index_list(np.array(0), 3)

    h2 = h2_atoms()
    require_non_periodic(h2)
    require_non_empty_molecular_atoms(h2, context="unit")

    with pytest.raises(ValueError, match="at least one atom"):
        require_non_empty_molecular_atoms(Atoms(), context="unit")

    periodic = Atoms(
        "H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10], pbc=[False, True, False]
    )
    with pytest.raises(ValueError, match="unit.*non-periodic"):
        require_non_periodic(periodic, context="unit")
    with pytest.raises(ValueError, match="unit.*non-periodic"):
        require_non_empty_molecular_atoms(periodic, context="unit")


def test_kabsch_rodrigues_and_align_rigid_with_roll() -> None:
    # Zero axis -> identity; pi/2 about z maps x -> y; pi about z maps x -> -x
    np.testing.assert_allclose(rodrigues_rotation_matrix(np.zeros(3), 1.2), np.eye(3), atol=1e-14)
    rz90 = rodrigues_rotation_matrix(np.array([0.0, 0.0, 2.0]), 0.5 * np.pi)
    assert float(np.linalg.det(rz90)) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(rz90 @ rz90.T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(rz90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-14)
    rz180 = rodrigues_rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi)
    np.testing.assert_allclose(rz180 @ np.array([1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-14)

    # Edge cases in proper_rotation_about_origin, kabsch_transform, kabsch_rmsd
    np.testing.assert_allclose(
        proper_rotation_about_origin(np.zeros((0, 3)), np.zeros((0, 3))), np.eye(3)
    )
    with pytest.raises(ValueError, match="matching point counts"):
        proper_rotation_about_origin(np.zeros((2, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        proper_rotation_about_origin(np.array([[np.nan, 0.0, 0.0]]), np.zeros((1, 3)))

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
    assert kabsch_rmsd(np.zeros((0, 3)), np.zeros((0, 3))) == 0.0

    # align_rigid_with_roll: mismatched cores rejected; 0-, 1-, 2-, and >=3-point cores handled
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="matching core point counts"):
        align_rigid_with_roll(np.zeros((1, 3)), np.zeros((2, 3)), pts)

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

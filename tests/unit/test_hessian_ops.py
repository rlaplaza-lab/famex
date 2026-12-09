"""Unit tests for famex.utils.hessian_ops."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from famex.utils.hessian_ops import (
    MAX_CONDITION_NUMBER,
    bond_key,
    build_translation_rotation_basis,
    compute_hessian_metrics,
    condition_number_and_vibrational_eigenvalues,
    frequencies_from_hessian,
    optional_int,
    project_gradient,
    project_hessian,
    symmetrize_hessian,
)


def test_optional_int():
    assert optional_int(3) == 3
    assert optional_int("7") == 7
    assert optional_int(None) is None
    assert optional_int("x") is None


def test_bond_key():
    assert bond_key(2, 0) == (0, 2)
    assert bond_key(1, 1) == (1, 1)


def test_max_condition_number_constant():
    assert MAX_CONDITION_NUMBER == 1e18


def test_build_translation_rotation_basis_orthonormal():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    basis = build_translation_rotation_basis(positions, masses)
    assert basis.shape == (9, 6)
    np.testing.assert_allclose(basis.T @ basis, np.eye(6), atol=1e-10)


def test_translation_rotation_basis_axis_aligned_linear_has_five_modes():
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    basis = build_translation_rotation_basis(positions, np.ones(2))
    assert basis.shape == (6, 5)


def test_translation_rotation_basis_rotated_linear_rank_and_projection():
    direction = np.ones(3) / np.sqrt(3.0)
    positions = np.array([-0.37 * direction, 0.37 * direction])
    basis = build_translation_rotation_basis(positions, np.ones(2))
    assert basis.shape == (6, 5)
    np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=1e-10)
    eigenvalues = np.linalg.eigvalsh(project_hessian(np.eye(6) * 2.0, basis))
    assert np.count_nonzero(np.abs(eigenvalues) > 1e-8) == 1


def test_translation_rotation_basis_rotated_linear_triatomic_has_five_modes():
    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    positions = np.array([-1.16 * axis, np.zeros(3), 1.16 * axis])
    basis = build_translation_rotation_basis(positions, np.array([12.0, 16.0, 16.0]))
    assert basis.shape == (9, 5)


def test_project_gradient_removes_translation():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    basis = build_translation_rotation_basis(positions, masses)
    gradient = np.ones(9)
    projected = project_gradient(gradient, basis)
    for col in range(basis.shape[1]):
        assert abs(float(projected @ basis[:, col])) < 1e-10


def test_project_hessian_symmetry():
    rng = np.random.default_rng(0)
    hessian = rng.normal(size=(9, 9))
    hessian = symmetrize_hessian(hessian)
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    basis = build_translation_rotation_basis(positions, masses)
    projected = project_hessian(hessian, basis)
    np.testing.assert_allclose(projected, projected.T, atol=1e-12)


def test_condition_number_and_vibrational_eigenvalues():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    hessian = project_hessian(np.eye(9) * 2.0, build_translation_rotation_basis(positions, masses))
    cond, vibrational, n_null = condition_number_and_vibrational_eigenvalues(
        hessian, positions=positions, masses=masses
    )
    assert n_null > 0
    assert len(vibrational) > 0
    assert cond < 10.0


def test_frequencies_from_hessian():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    hessian = np.eye(6) * 10.0
    freqs, modes = frequencies_from_hessian(hessian, atoms, project_tr=True)
    assert freqs.ndim == 1
    assert modes.ndim == 2
    assert len(freqs) == modes.shape[1]
    assert modes.shape[0] == 6


def test_compute_hessian_metrics_empty_and_positional():
    empty = compute_hessian_metrics(np.zeros((0, 0)))
    assert empty["rms_value"] == 0.0
    assert empty["max_asymmetry"] == 0.0
    assert empty["condition_number"] == 0.0
    assert empty["has_nan"] is False
    assert empty["has_inf"] is False

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    hessian = project_hessian(np.eye(9) * 2.0, build_translation_rotation_basis(positions, masses))
    metrics = compute_hessian_metrics(hessian, positions, masses)
    assert metrics["condition_number"] < 10.0
    assert metrics["max_asymmetry"] < 1e-12


def test_singular_vibrational_hessian_condition_number_is_inf():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    # Zero Hessian has exact zero vibrational eigenvalues -> inf condition number
    cond_zero, _vib, n_null = condition_number_and_vibrational_eigenvalues(
        np.zeros((9, 9)), positions=positions, masses=masses
    )
    assert n_null == 6
    assert cond_zero == float("inf")

    # Rank-1 vibrational matrix -> near-singular / infinite condition number
    basis = build_translation_rotation_basis(positions, masses)
    projector = np.eye(9) - basis @ basis.T
    _, vecs = np.linalg.eigh(projector)
    vib_vec = vecs[:, -1]
    singular_h = np.outer(vib_vec, vib_vec)
    cond, _vib2, n_null2 = condition_number_and_vibrational_eigenvalues(
        singular_h, positions=positions, masses=masses
    )
    assert n_null2 == 6
    assert cond > 1e14


def test_translation_rotation_basis_zero_masses_no_nan():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    basis = build_translation_rotation_basis(positions, np.zeros(3))
    assert basis.shape == (9, 6)
    assert np.all(np.isfinite(basis))

"""Unit tests for famex.utils.hessian_ops."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from famex.utils.hessian_ops import (
    build_residual_tr_basis,
    build_translation_rotation_basis,
    coerce_square_hessian_shape,
    condition_number_and_vibrational_eigenvalues,
    determine_degrees_of_freedom,
    frequencies_from_hessian,
    is_linear_molecule,
    is_residual_tr_symmetry_preserved,
    max_hessian_asymmetry,
    principal_moments_and_axes,
    project_gradient,
    project_hessian,
    symmetrize_hessian,
)
from tests.helpers import water_c2v_atoms


def test_principal_moments_and_axes_empty_input() -> None:
    rel, moments, axes = principal_moments_and_axes(np.zeros((0, 3)), np.zeros(0))
    assert rel.shape == (0, 3)
    np.testing.assert_array_equal(moments, np.zeros(3))
    np.testing.assert_array_equal(axes, np.eye(3))


def test_coerce_square_hessian_shape() -> None:
    base = np.arange(36, dtype=np.float64).reshape(6, 6)
    for raw in (
        base,
        base.reshape(1, 6, 6),
        base.reshape(2, 3, 2, 3),
        base.reshape(6, 2, 3),
        base.reshape(2, 3, 6),
        base.reshape(36),
    ):
        np.testing.assert_array_equal(coerce_square_hessian_shape(raw, n_atoms=2), base)

    with pytest.raises(ValueError, match="unexpected shape"):
        coerce_square_hessian_shape(np.zeros((5, 5)), n_atoms=2)


def test_max_hessian_asymmetry() -> None:
    assert max_hessian_asymmetry(np.eye(3)) == 0.0
    asym = np.array([[1.0, 2.0], [2.5, 1.0]])
    assert max_hessian_asymmetry(asym) == pytest.approx(0.5)
    assert max_hessian_asymmetry(np.zeros((0, 0))) is None
    assert max_hessian_asymmetry(np.zeros((2, 3))) is None
    assert max_hessian_asymmetry(np.array([[1.0, np.nan], [0.0, 1.0]])) is None


def test_build_translation_rotation_basis_and_residual_tr_basis():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    basis = build_translation_rotation_basis(positions, masses)
    assert basis.shape == (9, 6)
    np.testing.assert_allclose(basis.T @ basis, np.eye(6), atol=1e-10)

    # Empty frozen_dofs returns full TR basis; freezing atom 0 leaves 3 rotations about atom 0.
    assert build_residual_tr_basis(
        np.zeros((0, 3)), np.zeros(0), np.array([], dtype=int)
    ).shape == (
        0,
        0,
    )
    np.testing.assert_allclose(
        build_residual_tr_basis(positions, masses, np.array([], dtype=int)), basis
    )
    res = build_residual_tr_basis(positions, masses, np.array([0, 1, 2]))
    assert res.shape == (9, 3)
    np.testing.assert_allclose(res[:3, :], 0.0, atol=1e-12)
    np.testing.assert_allclose(res.T @ res, np.eye(3), atol=1e-10)

    # Freezing all atoms leaves no residual rigid-body modes.
    assert build_residual_tr_basis(positions, masses, np.arange(9)).shape == (9, 0)


def test_is_residual_tr_symmetry_preserved() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    q_tr = build_residual_tr_basis(positions, masses, np.array([0, 1, 2]))

    assert is_residual_tr_symmetry_preserved(np.zeros((9, 0))) is False
    bad_q = q_tr.copy()
    bad_q[0, 0] = np.nan
    assert is_residual_tr_symmetry_preserved(bad_q) is False

    h_zero = project_hessian(np.eye(9) * 2.0, q_tr)
    assert is_residual_tr_symmetry_preserved(q_tr, forces=np.zeros((3, 3)), hessian=h_zero) is True
    # Large torque along a residual rotation breaks symmetry.
    assert is_residual_tr_symmetry_preserved(q_tr, forces=q_tr[:, 0].reshape(3, 3)) is False
    # Large curvature along a residual rotation breaks symmetry.
    assert (
        is_residual_tr_symmetry_preserved(q_tr, forces=np.zeros((3, 3)), hessian=np.eye(9) * 5.0)
        is False
    )
    # Non-finite forces or Hessian rejected.
    nan_f = np.zeros((3, 3))
    nan_f[1, 0] = np.nan
    assert is_residual_tr_symmetry_preserved(q_tr, forces=nan_f) is False
    assert is_residual_tr_symmetry_preserved(q_tr, hessian=np.full((9, 9), np.inf)) is False


def test_translation_rotation_basis_linear_orientations_and_zero_masses():
    assert build_translation_rotation_basis(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]), np.ones(2)
    ).shape == (6, 5)

    direction = np.ones(3) / np.sqrt(3.0)
    basis_rot = build_translation_rotation_basis(
        np.array([-0.37 * direction, 0.37 * direction]), np.ones(2)
    )
    assert basis_rot.shape == (6, 5)
    np.testing.assert_allclose(basis_rot.T @ basis_rot, np.eye(5), atol=1e-10)
    eigenvalues = np.linalg.eigvalsh(project_hessian(np.eye(6) * 2.0, basis_rot))
    assert np.count_nonzero(np.abs(eigenvalues) > 1e-8) == 1

    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    assert build_translation_rotation_basis(
        np.array([-1.16 * axis, np.zeros(3), 1.16 * axis]), np.array([12.0, 16.0, 16.0])
    ).shape == (9, 5)

    zero_m = build_translation_rotation_basis(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.zeros(3)
    )
    assert zero_m.shape == (9, 6)
    assert np.all(np.isfinite(zero_m))


def test_project_gradient_and_hessian():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    basis = build_translation_rotation_basis(positions, masses)
    projected_g = project_gradient(np.ones(9), basis)
    np.testing.assert_allclose(basis.T @ projected_g, 0.0, atol=1e-10)

    rng = np.random.default_rng(0)
    hessian = symmetrize_hessian(rng.normal(size=(9, 9)))
    projected_h = project_hessian(hessian, basis)
    np.testing.assert_allclose(projected_h, projected_h.T, atol=1e-12)


def test_condition_number_and_vibrational_eigenvalues():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    masses = np.ones(3)
    basis = build_translation_rotation_basis(positions, masses)
    hessian = project_hessian(np.eye(9) * 2.0, basis)
    cond, vibrational, n_null = condition_number_and_vibrational_eigenvalues(
        hessian, positions=positions, masses=masses
    )
    assert n_null == 6
    assert len(vibrational) == 3
    assert cond == pytest.approx(1.0, abs=1e-10)

    # Zero Hessian and rank-1 vibrational Hessian yield inf / huge condition number.
    cond_zero, _vib, n_null_z = condition_number_and_vibrational_eigenvalues(
        np.zeros((9, 9)), positions=positions, masses=masses
    )
    assert n_null_z == 6
    assert cond_zero == float("inf")

    _, vecs = np.linalg.eigh(np.eye(9) - basis @ basis.T)
    cond_sing, _vib2, n_null_s = condition_number_and_vibrational_eigenvalues(
        np.outer(vecs[:, -1], vecs[:, -1]), positions=positions, masses=masses
    )
    assert n_null_s == 6
    assert cond_sing > 1e14

    # Single atom (eigenvalues <= n_null).
    cond_one, vib_one, n_null_one = condition_number_and_vibrational_eigenvalues(
        np.zeros((3, 3)), positions=np.array([[0.0, 0.0, 0.0]]), masses=np.array([1.0])
    )
    assert cond_one == 0.0
    assert vib_one.size == 0
    assert n_null_one == 3


def test_frequencies_from_hessian():
    from tests.constants import SI_AMU_KG, SI_ELEMENTARY_CHARGE, SI_SPEED_OF_LIGHT_CM

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    hessian = np.eye(6) * 10.0
    freqs, modes = frequencies_from_hessian(hessian, atoms, project_tr=True)
    assert freqs.ndim == 1
    assert modes.shape == (6, 6)
    assert int(np.sum(np.abs(freqs) < 1e-3)) == 5
    m_h = float(atoms.get_masses()[0])
    k_si = 10.0 * SI_ELEMENTARY_CHARGE / (1e-10**2)
    expected_cm1 = float(np.sqrt(k_si / (m_h * SI_AMU_KG)) / (2.0 * np.pi * SI_SPEED_OF_LIGHT_CM))
    assert float(np.max(freqs)) == pytest.approx(expected_cm1, rel=1e-6)


def test_frequencies_from_hessian_uses_mass_weighted_eckart_projection():
    """Mass-weighted Eckart projection preserves heteronuclear vibrations at non-equilibrium."""
    from ase.calculators.emt import EMT

    from famex.analysis.hessian import HessianCalculator

    atoms = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [-0.25, 0.85, 0.0]])
    hessian = HessianCalculator(
        atoms.copy(), EMT(), delta=0.005, verbose=0
    ).calculate_numerical_hessian()

    freqs_proj, _ = frequencies_from_hessian(hessian, atoms, project_tr=True)

    positions = atoms.get_positions()
    masses = atoms.get_masses()
    basis = build_translation_rotation_basis(positions, masses)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m = 1.0 / sqrt_m
    q, r = np.linalg.qr(sqrt_m[:, None] * basis)
    mw_basis = q[:, np.abs(np.diag(r)) > 1e-12]
    mw_hessian = (hessian * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
    mw_proj = project_hessian(mw_hessian, mw_basis)
    h_eckart = symmetrize_hessian((mw_proj * sqrt_m[:, None]) * sqrt_m[None, :])
    freqs_ref, _ = frequencies_from_hessian(h_eckart, atoms, project_tr=False)

    np.testing.assert_allclose(freqs_proj, freqs_ref, atol=1e-4, rtol=1e-6)
    vib_mask = np.abs(freqs_ref) > 1.0
    np.testing.assert_allclose(freqs_proj[vib_mask], freqs_ref[vib_mask], atol=1e-9, rtol=1e-9)
    assert np.sum(np.abs(freqs_proj) < 1e-3) == 6
    h_unweighted = project_hessian(hessian, basis)
    freqs_unweighted, _ = frequencies_from_hessian(h_unweighted, atoms, project_tr=False)
    assert float(np.max(np.abs(freqs_proj - freqs_unweighted))) > 5.0


def test_frequencies_from_hessian_svd_projection_with_collinear_and_1d_extra_basis() -> None:
    water = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.24, 0.93, 0.0]])
    rng = np.random.default_rng(11)
    a = rng.standard_normal((9, 9))
    hess = a.T @ a + 0.5 * np.eye(9)
    tr = build_translation_rotation_basis(water.get_positions(), water.get_masses())
    vib_dir = np.array([1.0, -0.5, 0.25, -0.4, 0.7, -0.1, -0.6, -0.2, -0.15])
    vib_dir /= np.linalg.norm(vib_dir)

    freqs_ref, _ = frequencies_from_hessian(hess, water, project_tr=True, extra_basis=vib_dir)
    freqs_collinear, _ = frequencies_from_hessian(
        hess, water, project_tr=True, extra_basis=np.column_stack([tr[:, 0], vib_dir])
    )
    np.testing.assert_allclose(freqs_collinear, freqs_ref, rtol=1e-10, atol=1e-3)
    np.testing.assert_allclose(freqs_collinear[-2:], freqs_ref[-2:], rtol=1e-10, atol=1e-10)


_GEOMETRY_CASES: list[tuple[str, list[list[float]], list[int], bool, int]] = [
    ("H", [[0, 0, 0]], [0], False, 3),
    ("H2", [[0, 0, 0], [0.74, 0, 0]], [0, 1], True, 5),
    ("OCO", [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]], [0, 1, 2], True, 5),
    ("HCN", [[-1.06, 0, 0], [0, 0, 0], [1.15, 0, 0]], [0, 1, 2], True, 5),
    ("OHH", [[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]], [0, 1, 2], False, 6),
    ("OHH", [[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]], [1, 2], True, 5),
    ("OCO", [[-1.16, 0, 0], [0, 0, 0], [1.16, 0.1, 0]], [0, 1, 2], False, 6),
    (
        "CHHHH",
        [
            [0.0, 0.0, 0.0],
            [1.09, 0.0, 0.0],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89],
            [-0.36, -0.51, -0.89],
        ],
        [0, 1, 2, 3, 4],
        False,
        6,
    ),
    ("H" * 10, [[float(i), 0.0, 0.0] for i in range(10)], list(range(10)), True, 5),
    (
        "H" * 10,
        [[float(i), 0.0 if i % 2 == 0 else 0.5, 0.0] for i in range(10)],
        list(range(10)),
        False,
        6,
    ),
]


class TestMolecularGeometryProperties:
    @pytest.mark.parametrize(
        ("symbols", "positions", "indices", "expected_linear", "expected_dof"),
        _GEOMETRY_CASES,
    )
    def test_linearity_and_degrees_of_freedom(
        self, symbols, positions, indices, expected_linear, expected_dof
    ):
        atoms = Atoms(symbols, positions=positions)
        assert is_linear_molecule(atoms, indices) is expected_linear
        assert determine_degrees_of_freedom(atoms, indices) == expected_dof

    def test_near_linear_matches_inertia_floor(self):
        from famex.analysis.thermodynamics import (
            calculate_rotational_entropy,
            rotational_temperatures_from_atoms,
        )

        atoms = Atoms("OCO", positions=[[-1.16, 0, 0], [0, 0, 0], [1.16, 0.001, 0]])
        assert is_linear_molecule(atoms, [0, 1, 2]) is True
        thetas = rotational_temperatures_from_atoms(atoms, linear=True)
        entropy = calculate_rotational_entropy(thetas, 1, 298.15, linear=True)
        assert np.isfinite(entropy)
        assert entropy > 0.0

    def test_empty_indices(self, water_molecule):
        assert determine_degrees_of_freedom(water_molecule, []) == 0


def test_linear_tr_basis_and_noisy_co2_frequencies() -> None:
    """Preserve 5 TR columns and all 4 CO2 vibrational modes under 1e-8 A transverse noise."""
    from famex.analysis.frequency import FrequencyAnalysis

    single = Atoms("He", positions=[[0.0, 0.0, 0.0]])
    h2_noisy = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 1e-8, 0.0]])
    co2_noisy = Atoms(
        "OCO",
        positions=[[-1.16, 0.0, 0.0], [0.0, 1e-8, 0.0], [1.16, 0.0, 0.0]],
    )
    water = water_c2v_atoms()

    assert build_translation_rotation_basis(single.positions, single.get_masses()).shape == (3, 3)
    assert build_translation_rotation_basis(h2_noisy.positions, h2_noisy.get_masses()).shape == (
        6,
        5,
    )
    assert build_translation_rotation_basis(co2_noisy.positions, co2_noisy.get_masses()).shape == (
        9,
        5,
    )
    assert build_translation_rotation_basis(water.positions, water.get_masses()).shape == (9, 6)

    u_s1 = np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u_s2 = np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    u_by = np.array([0.0, 1.0, 0.0, 0.0, -2.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    u_bz = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -2.0, 0.0, 0.0, 1.0], dtype=np.float64)
    spring_h = 15.0 * (np.outer(u_s1, u_s1) + np.outer(u_s2, u_s2)) + 2.0 * (
        np.outer(u_by, u_by) + np.outer(u_bz, u_bz)
    )
    all_freqs, _modes = frequencies_from_hessian(spring_h, co2_noisy)
    sorted_all = np.sort(all_freqs)
    assert np.all(np.abs(sorted_all[:5]) < 1e-3)
    vib_from_spring = sorted_all[5:]
    assert len(vib_from_spring) == 4
    assert np.all(vib_from_spring > 400.0)
    assert vib_from_spring[0] == pytest.approx(vib_from_spring[1], abs=1e-4)

    direct_calc = SimpleNamespace(
        implemented_properties=["hessian"],
        get_property=lambda name, atoms=None: (
            spring_h.copy() if name == "hessian" else (_ for _ in ()).throw(AssertionError(name))
        ),
    )

    fa = FrequencyAnalysis(co2_noisy, direct_calc, verbose=0)
    assert fa.nfree == 5
    fa_freqs = np.sort(fa.get_frequencies())
    assert len(fa_freqs) == 4
    assert np.all(fa_freqs > 400.0)
    assert fa_freqs[0] == pytest.approx(fa_freqs[1], abs=1e-4)


def test_partial_indices_skip_global_tr_projection() -> None:
    """Skip global TR projection when frequencies_from_hessian analyzes a subset of atoms."""
    water = water_c2v_atoms()
    sub_hessian = 5.0 * np.eye(3, dtype=np.float64)
    freqs, modes = frequencies_from_hessian(sub_hessian, water, indices=[0])
    assert freqs.shape == (3,)
    assert modes.shape == (3, 3)
    assert np.all(freqs > 200.0)
    np.testing.assert_allclose(freqs, freqs[0], rtol=1e-12, atol=1e-12)

    # Regression: 1D/wrong-shape Hessians must raise ValueError instead of broadcasting.
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    for bad in (np.ones(6), np.ones((1, 6)), np.eye(3)):
        with pytest.raises(ValueError, match="Hessian shape|Expected square 2D"):
            frequencies_from_hessian(bad, h2)


def test_hessian_ops_all_exports_linearity_helpers() -> None:
    import famex.utils.hessian_ops as hessian_ops

    assert "linearity_moment_tol" in hessian_ops.__all__
    assert "RELATIVE_INERTIA_TOL" in hessian_ops.__all__
    assert callable(hessian_ops.linearity_moment_tol)
    assert hessian_ops.RELATIVE_INERTIA_TOL > 0.0


def test_autograd_hessian_rows_from_forces() -> None:
    torch = pytest.importorskip("torch")
    from famex.utils.hessian_ops import autograd_hessian_rows_from_forces

    # General coupled non-diagonal quadratic E = 0.5 x^T A x -> F = -A x -> H = A.
    rng = np.random.default_rng(123)
    raw_mat = rng.normal(size=(6, 6))
    a_np = 0.5 * (raw_mat + raw_mat.T)
    a_t = torch.tensor(a_np, dtype=torch.float64)
    pos = torch.tensor(
        [[0.2, -0.5, 1.1], [-0.8, 0.4, 0.3]], dtype=torch.float64, requires_grad=True
    )
    flat = pos.reshape(-1)
    energy = 0.5 * (flat @ (a_t @ flat))
    forces = -torch.autograd.grad(energy, pos, create_graph=True)[0]

    rows = autograd_hessian_rows_from_forces(forces, pos)
    assert len(rows) == 6
    hess_np = torch.stack(rows).detach().numpy()
    np.testing.assert_allclose(hess_np, a_np, atol=1e-12)

    # requires_grad=False produces independent non-aliased zero rows.
    pos_nograd = torch.zeros((2, 3), dtype=torch.float64, requires_grad=False)
    forces_nograd = torch.ones((2, 3), dtype=torch.float64, requires_grad=False)
    zero_rows = autograd_hessian_rows_from_forces(forces_nograd, pos_nograd)
    assert len(zero_rows) == 6
    for row in zero_rows:
        np.testing.assert_array_equal(row.numpy(), np.zeros(6))
    zero_rows[0][0] = 99.0
    assert float(zero_rows[1][0]) == 0.0

    # Unused coordinates (requires_grad=True on component, grad w.r.t. positions is None).
    pos_u = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64, requires_grad=True
    )
    external = torch.tensor(7.0, dtype=torch.float64, requires_grad=True)
    forces_u = torch.stack(
        [
            -2.0 * pos_u[0, 0] - 0.5 * pos_u[1, 2],
            3.0 * external,
            -4.0 * pos_u[0, 2],
            -1.0 * external,
            -0.5 * pos_u[0, 0] - 5.0 * pos_u[1, 1],
            -0.5 * pos_u[0, 0] - 6.0 * pos_u[1, 2],
        ]
    ).reshape(2, 3)
    rows_u = autograd_hessian_rows_from_forces(forces_u, pos_u)
    assert len(rows_u) == 6
    np.testing.assert_allclose(rows_u[0].numpy(), [2.0, 0.0, 0.0, 0.0, 0.0, 0.5], atol=1e-12)
    np.testing.assert_array_equal(rows_u[1].numpy(), np.zeros(6))
    np.testing.assert_allclose(rows_u[2].numpy(), [0.0, 0.0, 4.0, 0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(rows_u[3].numpy(), np.zeros(6))
    np.testing.assert_allclose(rows_u[4].numpy(), [0.5, 0.0, 0.0, 0.0, 5.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rows_u[5].numpy(), [0.5, 0.0, 0.0, 0.0, 0.0, 6.0], atol=1e-12)
    rows_u[1][0] = 123.0
    assert float(rows_u[3][0]) == 0.0

"""Unit tests for shared TS step utilities."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms, FixCartesian
from scipy.linalg import eigh as scipy_eigh
from scipy.sparse.linalg import ArpackNoConvergence

from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.optimizers.ts_step import (
    NULL_MODE_THRESHOLD,
    _alpha_and_eigen_for_trust_radius,
    _restricted_prfo_eigen_step,
    _restricted_subspace_shift,
    adjust_trust_radius,
    build_image_operators,
    compute_matrix_free_ts_step,
    compute_restricted_prfo_step,
    compute_step_quality,
    lowest_eigenpair,
    make_atoms_hessp,
    select_transition_mode,
)
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import build_translation_rotation_basis, project_gradient
from tests.helpers import (
    CountingBatchCalculator,
    QuadraticCalculator,
    h2_atoms,
    water_c2v_atoms,
)


class TestTSStep:
    def test_cartesian_basis_projects_heteroatomic_translation(self):
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.96], [0.0, 0.0, 1.92]])
        basis = build_translation_rotation_basis(positions, np.array([16.0, 1.0, 1.0]))
        gradient = np.zeros(9)
        gradient[2::3] = 1.0
        assert np.linalg.norm(project_gradient(gradient, basis)) < 1e-10

    def test_select_transition_mode_behaviors(self):
        # Follows previous mode
        idx, _mode, omega = select_transition_mode(
            np.array([-0.1, 0.2, 0.5]), np.eye(3), np.eye(3)[:, 1]
        )
        assert idx == 1
        assert omega == 0.2

        # Ignores null modes both with and without previous mode
        idx2, _, omega2 = select_transition_mode(np.array([0.0, 0.0, -0.5, 1.0]), np.eye(4), None)
        assert idx2 == 2
        assert omega2 == -0.5
        idx3, _, omega3 = select_transition_mode(
            np.array([0.0, 0.0, -0.4, 1.2]), np.eye(4), np.array([0.99, 0.0, 0.14, 0.01])
        )
        assert idx3 == 2
        assert omega3 == pytest.approx(-0.4)

        # Raises without vibrational modes
        with pytest.raises(RuntimeError, match="no vibrational eigenvalues"):
            select_transition_mode(
                np.array([0.0, 1e-6, -1e-6]), np.eye(3), None, null_threshold=NULL_MODE_THRESHOLD
            )

    def test_matrix_free_predicted_uses_real_quadratic_model(self):
        gradient = np.array([0.1, -0.2, 0.05, 0.0])
        hessian = np.diag([-0.5, 0.3, 0.4, 0.5])

        def hessp(vec: np.ndarray) -> np.ndarray:
            return hessian @ vec

        result = compute_matrix_free_ts_step(
            gradient=gradient, hessp=hessp, trust_radius=0.2, subproblem="ncg"
        )
        expected = float(
            np.dot(result.step, gradient) + 0.5 * np.dot(result.step, hessp(result.step))
        )
        assert result.predicted_energy_change == pytest.approx(expected)

    def test_restricted_prfo_matches_scaled_augmented_hessian(self):
        eigenvalues = np.array([-0.2, 0.5, 800.0])
        eigenvectors = np.eye(3)
        gradient = np.array([0.05, 2.0, 4.0])
        alpha = 0.25
        step = eigenvectors @ _restricted_prfo_eigen_step(
            eigenvectors.T @ gradient, eigenvalues, 0, alpha
        )

        def _augmented_step(omega: np.ndarray, force: np.ndarray, kind: str) -> np.ndarray:
            size = len(omega)
            matrix = np.zeros((size + 1, size + 1))
            matrix[:size, :size] = np.diag(omega / alpha)
            matrix[-1, :-1], matrix[:-1, -1] = force, force / alpha
            values, vectors = np.linalg.eig(matrix)
            chosen = int(np.argmax(values.real) if kind == "max" else np.argmin(values.real))
            return vectors.real[:-1, chosen] / vectors.real[-1, chosen]

        expected = np.concatenate(
            [
                _augmented_step(eigenvalues[:1], gradient[:1], "max"),
                _augmented_step(eigenvalues[1:], gradient[1:], "min"),
            ]
        )
        assert step == pytest.approx(expected, rel=1e-10, abs=1e-12)

    def test_matrix_free_skips_null_and_follows_previous_mode(self):
        hessian = np.diag([0.0, 0.05, 1.0, 2.0, 3.0, 4.0])
        gradient = np.array([0.0, 0.2, 0.0, 0.0, 0.0, 0.0])
        result = compute_matrix_free_ts_step(
            gradient=gradient, hessp=lambda vec: hessian @ vec, trust_radius=0.1
        )
        assert abs(float(result.transition_mode[1])) == pytest.approx(1.0, abs=1e-6)

        h4 = np.diag([-0.5, 0.2, 1.0, 2.0])
        _eig, mode, _dense = lowest_eigenpair(
            lambda vec: h4 @ vec, n=4, previous_mode=np.array([0.0, 1.0, 0.0, 0.0])
        )
        assert abs(float(mode[1])) == pytest.approx(1.0, abs=1e-6)

    def test_restricted_prfo_trust_radius_and_early_exit(self):
        rng = np.random.default_rng(0)
        hessian = rng.standard_normal((6, 6))
        hessian = hessian + hessian.T
        result = compute_restricted_prfo_step(
            gradient=rng.standard_normal(6), hessian=hessian, trust_radius=0.1
        )
        assert result.step.shape == (6,)
        assert np.linalg.norm(result.step) <= 0.1 * 1.01

        res_small = compute_restricted_prfo_step(
            np.array([1e-8, -1e-8, 0.005, 0.01, -0.01]),
            np.diag([0.0, 0.0, -1.0, 2.0, 3.0]),
            trust_radius=0.1,
            alpha=5.0,
        )
        assert res_small.alpha == pytest.approx(1.0)
        assert np.linalg.norm(res_small.step) < 0.1
        assert res_small.step[0] == pytest.approx(0.0)
        assert res_small.step[1] == pytest.approx(0.0)

    def test_step_quality_and_adjust_trust_radius_bounds(self):
        assert compute_step_quality(1.0, 1.0) == pytest.approx(1.0)
        assert compute_step_quality(2.5, 1.0) == pytest.approx(-0.5)
        assert adjust_trust_radius(0.1, 0.8, 0.05, 0.001, 0.3) == pytest.approx(0.1 * np.sqrt(2.0))
        assert adjust_trust_radius(0.1, 0.6, 0.05, 0.001, 0.3) == pytest.approx(0.1)
        assert adjust_trust_radius(0.01, 0.1, 0.005, 0.001, 0.05) == pytest.approx(0.0025)
        assert adjust_trust_radius(0.001, 1.0, 0.0001, 0.001, 0.01) == pytest.approx(
            0.001 * np.sqrt(2.0)
        )
        assert adjust_trust_radius(0.008, 1.0, 0.008, 0.001, 0.01) == pytest.approx(0.01)
        assert adjust_trust_radius(0.001, 0.0, 0.0001, 0.001, 0.01) == pytest.approx(0.001)

    def test_make_atoms_hessp_normalizes_vec_handles_zero_and_restores_on_error(self):
        atoms = h2_atoms(axis="z")
        base_calc = MockCalculator()
        x0 = atoms.get_positions().ravel().copy()
        delta = 1e-3
        displacements: list[float] = []
        fail = [False]

        class _SpyCalc:
            def get_forces(self, target=None):
                if fail[0]:
                    raise RuntimeError("boom")
                assert target is not None
                diff = float(np.linalg.norm(target.get_positions().ravel() - x0))
                if diff > 0:
                    displacements.append(diff)
                return base_calc.get_forces(target)

        atoms.calc = _SpyCalc()
        hessp = make_atoms_hessp(atoms, x0, delta=delta)

        assert np.allclose(hessp(np.zeros(6)), 0.0)
        assert displacements == []

        unit = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        hv_unit, hv_scaled = hessp(unit), hessp(1e3 * unit)
        assert len(displacements) == 4
        assert all(d == pytest.approx(delta, rel=1e-9) for d in displacements)
        assert np.allclose(hv_scaled, 1e3 * hv_unit, rtol=1e-9)
        assert np.allclose(atoms.get_positions().ravel(), x0)

        fail[0] = True
        with pytest.raises(RuntimeError, match="boom"):
            hessp(unit)
        assert np.allclose(atoms.get_positions().ravel(), x0)

    def test_lowest_eigenpair_diatomic_all_frozen_and_rank_deficient_null(self):
        hessian = np.diag([0.0, 0.0, 0.0, 0.0, 0.0, -0.35])
        eigval, mode, _dense = lowest_eigenpair(lambda v: hessian @ v, n=6)
        assert eigval == pytest.approx(-0.35)
        assert abs(float(mode[5])) == pytest.approx(1.0)

        eig_z, vec_z, dense_z = lowest_eigenpair(hessp=lambda v: v, n=6, null_basis=np.eye(6))
        assert eig_z == 0.0
        assert dense_z is None
        np.testing.assert_allclose(vec_z, 0.0)

        # Rank-deficient null_basis (duplicate columns spanning e0) must retain all 3 free modes via SVD.
        h_rd = np.diag([10.0, -1.5, 2.0, 3.0])
        e0 = np.array([1.0, 0.0, 0.0, 0.0])
        rank_def_null = np.column_stack([e0, 2.0 * e0])
        eig_rd, mode_rd, dense_rd = lowest_eigenpair(
            lambda v: h_rd @ v, n=4, null_basis=rank_def_null
        )
        assert eig_rd == pytest.approx(-1.5)
        assert abs(float(mode_rd[1])) == pytest.approx(1.0)
        assert dense_rd is not None
        np.testing.assert_allclose(np.linalg.eigvalsh(dense_rd), [-1.5, 0.0, 2.0, 3.0], atol=1e-12)

    def test_make_atoms_hessp_unwraps_symmetry_calculator(self, water_c2v):
        water = water_c2v.copy()
        eq_pos = water.get_positions().copy()
        k_diag = np.arange(1.0, 10.0)
        sym = MolecularSymmetry(
            MolecularSymmetryPolicy(enabled=True, point_group="C2v"), atoms_list=[water]
        )
        assert sym.should_project
        raw_calc = QuadraticCalculator(curvatures=k_diag, origin=eq_pos, include_hessian=False)
        sym_calc = SymmetryCalculatorWrapper(raw_calc, sym)
        water.calc = sym_calc

        hessp = make_atoms_hessp(water, eq_pos.ravel(), delta=1e-4)
        vec = np.zeros(9)
        vec[3] = 1.0
        hv = hessp(vec)
        assert water.calc is sym_calc
        assert raw_calc.call_counts["forces"] == 2
        np.testing.assert_allclose(hv, k_diag * vec, atol=1e-6)

    @pytest.mark.parametrize("subproblem", ["krylov", "ncg"])
    def test_matrix_free_convex_hard_case_escapes_along_softest_mode(self, subproblem: str) -> None:
        h_mat = np.diag([1.0, 2.0, 3.0])
        grad = np.array([0.0, 0.05, 0.0])
        res = compute_matrix_free_ts_step(
            grad, lambda v: h_mat @ v, trust_radius=0.1, subproblem=subproblem
        )
        assert abs(float(res.step[0])) > 0.09
        assert float(np.linalg.norm(res.step)) == pytest.approx(0.1, rel=1e-5)


@pytest.mark.parametrize(("n_dim", "expect_ncv"), [(24, [None, 24]), (51, [None, 40])])
def test_arpack_retry_and_dense_fallback(
    monkeypatch: pytest.MonkeyPatch, n_dim: int, expect_ncv: list[int | None]
) -> None:
    seen_ncv: list[int | None] = []
    diag = np.arange(1.0, float(n_dim) + 1.0)
    diag[0] = -2.0
    h_mat = np.diag(diag)

    def _fail(*_args, **kwargs):
        seen_ncv.append(kwargs.get("ncv"))
        raise ArpackNoConvergence("not converged", np.array([999.0]), np.eye(n_dim, 1))

    monkeypatch.setattr("famex.optimizers.ts_step.eigsh", _fail)
    eigval, mode, _dense = lowest_eigenpair(lambda v: h_mat @ v, n_dim)
    assert seen_ncv == expect_ncv
    assert eigval == pytest.approx(-2.0)
    assert abs(float(mode[0])) == pytest.approx(1.0)


def test_select_transition_mode_aligns_sign_and_preserves_orthogonal_mode() -> None:
    from famex.optimizers.ts_step import select_transition_mode

    evals = np.array([-2.0, 1.0, 3.0])
    evecs = np.eye(3)
    prev = np.array([-1.0, 0.0, 0.0])
    _idx, mode, _val = select_transition_mode(evals, evecs, prev)
    assert float(np.dot(mode, prev)) > 0.0
    np.testing.assert_allclose(mode, prev)

    # Orthogonal fallback: previous_mode has max overlap 1/sqrt(5) ≈ 0.447 < 0.5 with all
    # positive modes and 0.0 with the negative mode, so it must fall back to idx 0 (-2.0)
    # without zeroing out the eigenvector via sign(0) == 0.
    evals6 = np.array([-2.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    evecs6 = np.eye(6)
    orth_prev = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    idx2, mode2, val2 = select_transition_mode(evals6, evecs6, orth_prev)
    assert idx2 == 0
    assert val2 == pytest.approx(-2.0)
    assert float(np.linalg.norm(mode2)) == pytest.approx(1.0)


def test_build_image_operators_and_null_basis_projection() -> None:
    h_mat = np.array([[2.0, 0.4, 0.0], [0.4, 5.0, 0.0], [0.0, 0.0, 8.0]])
    approx_mode = np.array([1.0, 0.0, 0.0])
    lam = float(approx_mode @ (h_mat @ approx_mode))
    _img_g, img_hessp = build_image_operators(lambda v: h_mat @ v, np.ones(3), lam, approx_mode)

    img_h = np.column_stack([img_hessp(e) for e in np.eye(3)])
    np.testing.assert_allclose(img_h, img_h.T, atol=1e-12)
    np.testing.assert_allclose(img_h @ approx_mode, -lam * approx_mode, atol=1e-12)

    hess = np.diag([-1.0, 2.0, 3.0, 0.0])
    null_basis = np.array([[0.0], [0.0], [0.0], [1.0]])
    res_clean = compute_matrix_free_ts_step(
        np.array([0.05, 0.1, -0.05, 0.0]),
        lambda v: hess @ v,
        trust_radius=0.1,
        null_basis=null_basis,
    )
    res_dirty = compute_matrix_free_ts_step(
        np.array([0.05, 0.1, -0.05, 50.0]),
        lambda v: hess @ v,
        trust_radius=0.1,
        null_basis=null_basis,
    )
    np.testing.assert_allclose(res_dirty.step, res_clean.step, atol=1e-10)
    assert res_dirty.predicted_energy_change == pytest.approx(
        res_clean.predicted_energy_change, abs=1e-10
    )


def test_restricted_prfo_hard_case_bisection_and_convex_escape() -> None:
    """Escape convex ridges and keep ||y(alpha)|| monotone during RS-P-RFO hard-case bisection."""
    # Unconstrained alpha=1 hard case: fills trust sphere along positive tv mode
    grad_sym = np.array([0.0, 0.1, 0.0])
    res_convex = compute_restricted_prfo_step(grad_sym, np.diag([1.0, 5.0, 10.0]), trust_radius=0.1)
    assert abs(res_convex.step[0]) > 0.05
    assert float(np.linalg.norm(res_convex.step)) == pytest.approx(0.1, abs=1e-6)

    # True saddle along tv_index (omega < 0, g_tv == 0): y_tv stays 0
    res_saddle = compute_restricted_prfo_step(
        grad_sym, np.diag([-1.0, 5.0, 10.0]), trust_radius=0.1
    )
    assert res_saddle.step[0] == pytest.approx(0.0, abs=1e-12)

    # Regression (Bug 1.3): hard-case padding must NOT flatten ||y(alpha)|| during alpha bisection.
    # For H = diag(1, 2, 3), g = [0, 0.3, 0], R = 0.10, exact alpha* where ||y_ot(alpha)|| = 0.10 is 33.33.
    eigs_hc = np.array([1.0, 2.0, 3.0])
    grad_hc = np.array([0.0, 0.3, 0.0])
    for init_alpha in (1.0, 1000.0):
        alpha_opt, y_opt = _alpha_and_eigen_for_trust_radius(
            grad_hc, eigs_hc, tv_index=0, trust_radius=0.10, alpha=init_alpha, max_iter=25
        )
        assert 25.0 < alpha_opt < 45.0, f"Expected alpha ~33.3, got {alpha_opt}"
        assert float(np.linalg.norm(y_opt)) == pytest.approx(0.10, rel=0.06)


def test_restricted_prfo_high_alpha_monotonicity_and_matrix_free_zero_grad_escape() -> None:
    eigvals = np.array([-0.5, 1e-4, 2.0, 10.0])
    grad = np.array([1e-3, 1e-3, 0.2, -0.1])
    norms = [
        float(np.linalg.norm(_restricted_prfo_eigen_step(grad, eigvals, 0, alpha)))
        for alpha in (1e4, 1e8, 1e12, 1e16)
    ]
    assert all(np.isfinite(norms))
    assert norms[0] > norms[1] > norms[2] > norms[3] > 0.0

    hess_pos = np.diag([0.5, 2.0, 5.0, 8.0])
    res = compute_matrix_free_ts_step(np.zeros(4), lambda v: hess_pos @ v, trust_radius=0.1)
    assert float(np.linalg.norm(res.step)) == pytest.approx(0.1, abs=1e-10)
    assert abs(float(res.step[0])) == pytest.approx(0.1, abs=1e-10)


def test_make_atoms_hessp_central_fd_linearity() -> None:
    class _CubicAnharmonicCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, stiffness: np.ndarray, cubic_coeff: float, x_ref: np.ndarray) -> None:
            super().__init__()
            self.stiffness, self.cubic_coeff, self.x_ref = stiffness, cubic_coeff, x_ref

        def calculate(
            self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
        ):
            super().calculate(atoms, list(properties), system_changes)
            assert self.atoms is not None
            dx = self.atoms.get_positions().ravel() - self.x_ref
            energy = 0.5 * float(dx @ (self.stiffness @ dx))
            grad = self.stiffness @ dx
            for dof in (0, 1, 4):
                energy += self.cubic_coeff * float(dx[dof] ** 3)
                grad[dof] += 3.0 * self.cubic_coeff * float(dx[dof] ** 2)
            self.results = {"energy": energy, "forces": (-grad).reshape(-1, 3)}

    water = water_c2v_atoms()
    x0 = water.get_positions().ravel().copy()
    stiffness = np.diag(np.linspace(1.5, 5.5, len(x0)))
    stiffness[0, 4] = stiffness[4, 0] = 0.35
    water.calc = _CubicAnharmonicCalculator(stiffness=stiffness, cubic_coeff=3.0, x_ref=x0)
    hessp = make_atoms_hessp(water, x0, delta=1e-3)

    vec = np.random.default_rng(7).standard_normal(len(x0))
    hv_pos, hv_neg = hessp(vec), hessp(-vec)
    assert np.max(np.abs(hv_neg + hv_pos)) < 1e-10
    np.testing.assert_allclose(hv_pos, stiffness @ vec, rtol=1e-7, atol=1e-7)


def test_compute_step_quality_and_select_transition_mode_regressions() -> None:
    assert compute_step_quality(2e-6, 1e-9) == pytest.approx(1.0 - (2e-6 - 1e-9) / 1e-4)
    assert compute_step_quality(5e-4, 1e-9) < 0.0
    assert abs(compute_step_quality(-1e-4, -0.99e-4) - compute_step_quality(-1e-4, -1.01e-4)) < 0.02

    eigenvalues = np.array([-2.5, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    eigenvectors = np.eye(6, dtype=np.float64)
    tv_idx, mode, omega = select_transition_mode(
        eigenvalues, eigenvectors, np.array([0.10, 0.46, 0.44, 0.44, 0.44, 0.44])
    )
    assert tv_idx == 0
    assert omega == pytest.approx(-2.5)
    np.testing.assert_allclose(np.abs(mode), eigenvectors[:, 0])

    tv_idx_keep, _, omega_keep = select_transition_mode(
        eigenvalues, eigenvectors, np.array([0.10, 0.95, 0.0, 0.0, 0.0, 0.0])
    )
    assert tv_idx_keep == 1
    assert omega_keep == pytest.approx(1.0)


def test_secular_rs_prfo_solver_matches_generalized_eigh_across_regimes() -> None:
    def _ref_generalized_eigh(omega: np.ndarray, grad: np.ndarray, alpha_val: float) -> float:
        m = len(omega)
        aug_h = np.zeros((m + 1, m + 1), dtype=float)
        aug_h[:m, :m] = np.diag(omega)
        aug_h[:m, m] = aug_h[m, :m] = grad
        metric = np.ones(m + 1, dtype=float)
        metric[:m] = alpha_val
        return float(scipy_eigh(aug_h, np.diag(metric), eigvals_only=True)[0])

    rng = np.random.default_rng(42)
    cases = [
        (np.array([0.4, 1.2, 3.5, 8.0]), np.array([0.15, -0.3, 0.25, 0.05]), 1.0),
        (np.array([0.4, 1.2, 3.5, 8.0]), np.array([0.15, -0.3, 0.25, 0.05]), 250.0),
        (np.array([-0.8, 0.5, 2.0, 5.0]), np.array([0.12, 0.4, -0.2, 0.1]), 3.5),
        (np.array([-1.25, -0.3, 1.0, 4.0]), np.array([0.0, 0.2, -0.1, 0.3]), 2.0),
        (np.array([1.0, 1.0 + 1e-9, 1.0 + 2e-9, 4.0]), rng.normal(scale=0.2, size=4), 12.0),
        (np.array([0.5, 2.0, 6.0]), np.array([0.8, -0.6, 0.4]), 1e6),
        (np.array([-1.0, 1.0]), np.array([1e-12, 1.0]), 1.0),
    ]
    for omega, grad, alpha_val in cases:
        u_val, t_val = _restricted_subspace_shift(omega, grad, alpha_val)
        assert (u_val - t_val) / alpha_val == pytest.approx(
            _ref_generalized_eigh(omega, grad, alpha_val), abs=1e-11, rel=1e-11
        )

    alpha_hc, step_hc = _alpha_and_eigen_for_trust_radius(
        gradient_eigen=np.array([0.0, 0.0, 5e-16]),
        eigenvalues=np.array([-3.0, -2.0, -2.0 + 5e-16]),
        tv_index=0,
        trust_radius=0.05,
        alpha=1.0,
        max_iter=25,
    )
    assert alpha_hc < 1e3
    assert np.linalg.norm(step_hc) == pytest.approx(0.05, rel=1e-6)

    alpha_found, step_found = _alpha_and_eigen_for_trust_radius(
        gradient_eigen=np.array([50.0, 80.0, -60.0, 40.0]),
        eigenvalues=np.array([-2.0, 0.5, 1.5, 4.0]),
        tv_index=0,
        trust_radius=1e-4,
        alpha=1.0,
        max_iter=25,
    )
    assert alpha_found > 1e5
    assert float(np.linalg.norm(step_found)) <= 1e-4 * 1.05

    # make_atoms_hessp latches can_batch=False after a failed batch call.
    h2 = h2_atoms()
    h2.calc = CountingBatchCalculator()
    h2.calc.calculate_batch = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    hessp = make_atoms_hessp(h2, h2.get_positions().ravel())
    hessp(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    hessp(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    assert h2.calc.calculate_batch.call_count == 1


def test_make_atoms_hessp_zeros_frozen_dofs_with_constraints() -> None:
    h2 = h2_atoms()
    h2.set_constraint([FixAtoms(indices=[0]), FixCartesian(1, mask=[True, False, False])])
    calc = CountingBatchCalculator()
    h2.calc = calc
    hessp = make_atoms_hessp(h2, h2.get_positions().ravel())

    # Purely frozen direction -> zero output without any force evaluations
    out_frozen = hessp(np.array([1.0, 2.0, 3.0, 4.0, 0.0, 0.0]))
    np.testing.assert_allclose(out_frozen, 0.0, atol=1e-15)
    assert (calc.batch_calls, calc.single_calls, calc.eval_count) == (0, 0, 0)

    # Mixed direction -> frozen DOFs (0,1,2,3) stay zero, free DOFs (4,5) are populated
    out_mixed = hessp(np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(out_mixed[:4], 0.0, atol=1e-15)
    assert np.linalg.norm(out_mixed[4:]) > 0.0

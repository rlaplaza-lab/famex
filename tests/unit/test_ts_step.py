"""Unit tests for shared TS step utilities."""

from __future__ import annotations

import numpy as np
import pytest

from famex.optimizers.ts_step import (
    NULL_MODE_THRESHOLD,
    TSStepResult,
    _restricted_prfo_step_from_eigen,
    adjust_trust_radius,
    build_translation_rotation_basis,
    compute_matrix_free_ts_step,
    compute_restricted_prfo_step,
    compute_step_quality,
    lowest_eigenpair,
    make_atoms_hessp,
    project_gradient,
    select_transition_mode,
)


class TestTSStep:
    def test_cartesian_basis_projects_heteroatomic_translation(self):
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.96], [0.0, 0.0, 1.92]])
        masses = np.array([16.0, 1.0, 1.0])
        basis = build_translation_rotation_basis(positions, masses)
        # Pure Cartesian translation along z
        gradient = np.zeros(9)
        gradient[2::3] = 1.0
        projected = project_gradient(gradient, basis)
        assert np.linalg.norm(projected) < 1e-10

    def test_select_transition_mode_follows_previous(self):
        eigenvalues = np.array([-0.1, 0.2, 0.5])
        eigenvectors = np.eye(3)
        idx, mode, omega = select_transition_mode(eigenvalues, eigenvectors, eigenvectors[:, 1])
        assert idx == 1
        assert omega == 0.2

    def test_select_transition_mode_ignores_null_eigenvalues(self):
        eigenvalues = np.array([0.0, 0.0, -0.5, 1.0])
        eigenvectors = np.eye(4)
        idx, _mode, omega = select_transition_mode(eigenvalues, eigenvectors, None)
        assert idx == 2
        assert omega == -0.5

    def test_select_transition_mode_raises_without_vibrational_modes(self):
        eigenvalues = np.array([0.0, 1e-6, -1e-6])
        eigenvectors = np.eye(3)
        with pytest.raises(RuntimeError, match="no vibrational eigenvalues"):
            select_transition_mode(
                eigenvalues, eigenvectors, None, null_threshold=NULL_MODE_THRESHOLD
            )

    def test_matrix_free_predicted_uses_real_quadratic_model(self):
        gradient = np.array([0.1, -0.2, 0.05, 0.0])
        hessian = np.diag([-0.5, 0.3, 0.4, 0.5])

        def hessp(vec: np.ndarray) -> np.ndarray:
            return hessian @ vec

        result = compute_matrix_free_ts_step(
            gradient=gradient,
            hessp=hessp,
            trust_radius=0.2,
            subproblem="ncg",
        )
        expected_predicted = float(
            np.dot(result.step, gradient) + 0.5 * np.dot(result.step, hessp(result.step)),
        )
        assert result.predicted_energy_change == pytest.approx(expected_predicted)

    def test_step_quality_increases_trust_radius_on_good_match(self):
        predicted = 0.05
        actual = 0.05
        quality = compute_step_quality(actual, predicted)
        assert quality >= 0.75
        new_trust = adjust_trust_radius(0.1, quality, 0.05, 0.001, 0.3)
        assert new_trust > 0.1

    def test_make_atoms_hessp_caches_base_forces(self):
        from ase import Atoms

        from famex.potentials.mock_potential import MockCalculator

        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms.calc = MockCalculator()
        x = atoms.get_positions().ravel()
        call_count = 0
        original_get_forces = atoms.get_forces

        def counting_get_forces():
            nonlocal call_count
            call_count += 1
            return original_get_forces()

        atoms.get_forces = counting_get_forces  # type: ignore[method-assign]
        hessp = make_atoms_hessp(atoms, x, lambda arr: arr.reshape(-1, 3))
        vec = np.ones(6)
        hessp(vec)
        hessp(vec)
        assert call_count == 4

    def test_make_atoms_hessp_invalidates_cache_on_position_change(self):
        from ase import Atoms

        from famex.potentials.mock_potential import MockCalculator

        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms.calc = MockCalculator()
        x0 = atoms.get_positions().ravel()
        hessp0 = make_atoms_hessp(atoms, x0, lambda arr: arr.reshape(-1, 3))
        call_count = 0
        original_get_forces = atoms.get_forces

        def counting_get_forces():
            nonlocal call_count
            call_count += 1
            return original_get_forces()

        atoms.get_forces = counting_get_forces  # type: ignore[method-assign]
        vec = np.ones(6)
        hessp0(vec)
        x1 = x0.copy()
        x1[2] += 0.01
        hessp1 = make_atoms_hessp(atoms, x1, lambda arr: arr.reshape(-1, 3))
        hessp1(vec)
        assert call_count == 4

    def test_restricted_prfo_matches_scaled_augmented_hessian(self):
        """Minimization components use the scaled augmented Hessian at alpha ≠ 1."""
        eigenvalues = np.array([-0.2, 0.5, 800.0])
        eigenvectors = np.eye(3)
        gradient = np.array([0.05, 2.0, 4.0])
        alpha = 0.25

        step = _restricted_prfo_step_from_eigen(
            eigenvectors.T @ gradient, eigenvalues, eigenvectors, 0, alpha
        )

        def augmented_step(omega: np.ndarray, force: np.ndarray, kind: str) -> np.ndarray:
            size = len(omega)
            matrix = np.zeros((size + 1, size + 1))
            matrix[:size, :size] = np.diag(omega / alpha)
            matrix[-1, :-1] = force
            matrix[:-1, -1] = force / alpha
            values, vectors = np.linalg.eig(matrix)
            values = values.real
            vectors = vectors.real
            chosen = int(np.argmax(values) if kind == "max" else np.argmin(values))
            return vectors[:-1, chosen] / vectors[-1, chosen]

        expected = np.concatenate(
            [
                augmented_step(eigenvalues[:1], gradient[:1], "max"),
                augmented_step(eigenvalues[1:], gradient[1:], "min"),
            ]
        )
        assert step == pytest.approx(expected, rel=1e-10, abs=1e-12)

    def test_restricted_step_respects_trust_radius(self):
        hessian = np.diag([-0.2, 800.0, 800.0])
        gradient = np.array([0.05, 4.0, -3.0])
        trust_radius = 0.05
        restricted = compute_restricted_prfo_step(gradient, hessian, trust_radius=trust_radius).step
        assert np.linalg.norm(restricted) == pytest.approx(trust_radius, rel=0.1)

    def test_matrix_free_skips_null_mode(self):
        hessian = np.diag([0.0, 0.05, 1.0, 2.0, 3.0, 4.0])
        gradient = np.zeros(6)
        gradient[1] = 0.2

        result = compute_matrix_free_ts_step(
            gradient=gradient,
            hessp=lambda vec: hessian @ vec,
            trust_radius=0.1,
        )
        soft = np.zeros(6)
        soft[1] = 1.0
        overlap = abs(float(np.dot(result.transition_mode, soft)))
        assert overlap == pytest.approx(1.0, abs=1e-6)

    def test_matrix_free_follows_previous_vibrational_mode(self):
        hessian = np.diag([-0.5, 0.2, 1.0, 2.0])
        previous = np.array([0.0, 1.0, 0.0, 0.0])
        _eigenvalue, mode = lowest_eigenpair(
            lambda vec: hessian @ vec,
            n=4,
            previous_mode=previous,
        )
        assert abs(float(mode[1])) == pytest.approx(1.0, abs=1e-6)

    def test_restricted_prfo_step_respects_trust_radius(self):
        n = 6
        rng = np.random.default_rng(0)
        hessian = rng.standard_normal((n, n))
        hessian = hessian + hessian.T
        gradient = rng.standard_normal(n)
        trust_radius = 0.1
        result = compute_restricted_prfo_step(
            gradient=gradient,
            hessian=hessian,
            trust_radius=trust_radius,
        )
        assert result.step.shape == (n,)
        assert np.linalg.norm(result.step) <= trust_radius * 1.01

    def test_step_quality_and_adjust_trust_radius_bounds(self):
        assert compute_step_quality(1.0, 1.0) == 1.0
        assert compute_step_quality(2.5, 1.0) < 0.5
        assert adjust_trust_radius(0.1, 0.8, 0.05, 0.001, 0.3) > 0.1
        assert adjust_trust_radius(0.01, 0.1, 0.005, 0.001, 0.05) <= 0.01
        assert adjust_trust_radius(0.001, 1.0, 0.0001, 0.001, 0.01) <= 0.01
        assert adjust_trust_radius(0.001, 0.0, 0.0001, 0.001, 0.01) >= 0.001

    def test_select_transition_mode_filters_null_modes_when_following_previous(self):
        eigenvalues = np.array([0.0, 0.0, -0.4, 1.2])
        eigenvectors = np.eye(4)
        # Previous mode points exactly along a null mode (index 0) with small overlap on index 2.
        previous_mode = np.array([0.99, 0.0, 0.14, 0.01])
        idx, _mode, omega = select_transition_mode(eigenvalues, eigenvectors, previous_mode)
        assert idx == 2
        assert omega == pytest.approx(-0.4)

    def test_make_atoms_hessp_normalizes_vec_handles_zero_and_restores_on_error(self):
        from ase import Atoms

        from famex.potentials.mock_potential import MockCalculator

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        atoms.calc = MockCalculator()
        x0 = atoms.get_positions().ravel().copy()
        delta = 1e-3

        displacements: list[float] = []
        orig_set_positions = atoms.set_positions

        def tracking_set_positions(pos):
            diff = float(np.linalg.norm(np.asarray(pos).ravel() - x0))
            if diff > 0:
                displacements.append(diff)
            orig_set_positions(pos)

        atoms.set_positions = tracking_set_positions  # type: ignore[method-assign]
        hessp = make_atoms_hessp(atoms, x0, lambda arr: arr.reshape(-1, 3), delta=delta)

        # Tiny/zero vector returns zeros without perturbing atoms.
        assert np.allclose(hessp(np.zeros(6)), 0.0)
        assert displacements == []

        # Large vector must still displace by exactly delta and scale result linearly.
        unit = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        hv_unit = hessp(unit)
        hv_scaled = hessp(1e3 * unit)
        assert all(d == pytest.approx(delta, rel=1e-9) for d in displacements)
        assert np.allclose(hv_scaled, 1e3 * hv_unit, rtol=1e-9)

        # Restoration on calculator error.
        atoms.set_positions = orig_set_positions  # type: ignore[method-assign]

        def failing_forces():
            raise RuntimeError("boom")

        atoms.get_forces = failing_forces  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="boom"):
            hessp(unit)
        assert np.allclose(atoms.get_positions().ravel(), x0)

    def test_lowest_eigenpair_diatomic_with_five_null_modes(self):
        # Diatomic has 5 rigid-body null modes and 1 vibrational mode (n=6 <= 9).
        hessian = np.diag([0.0, 0.0, 0.0, 0.0, 0.0, -0.35])
        eigval, mode = lowest_eigenpair(lambda v: hessian @ v, n=6)
        assert eigval == pytest.approx(-0.35)
        assert abs(float(mode[5])) == pytest.approx(1.0)

    def test_lowest_eigenpair_recovers_from_arpack_no_convergence(self, monkeypatch):
        from scipy.sparse.linalg import ArpackNoConvergence

        diag = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.6, 0.5, 1.0, 2.0, 3.0, 4.0])
        hessian = np.diag(diag)

        def fake_eigsh(*args, **kwargs):
            raise ArpackNoConvergence("no conv", np.array([]), np.zeros((12, 0)))

        monkeypatch.setattr("famex.optimizers.ts_step.eigsh", fake_eigsh)
        eigval, mode = lowest_eigenpair(lambda v: hessian @ v, n=12)
        assert eigval == pytest.approx(-0.6)
        assert abs(float(mode[6])) == pytest.approx(1.0)

    def test_compute_restricted_prfo_early_exit_inside_trust_sphere(self):
        # Small gradient -> natural P-RFO step (alpha=1) is already inside trust_radius.
        hessian = np.diag([0.0, 0.0, -1.0, 2.0, 3.0])
        gradient = np.array([1e-8, -1e-8, 0.005, 0.01, -0.01])
        result = compute_restricted_prfo_step(gradient, hessian, trust_radius=0.1, alpha=5.0)
        assert result.alpha == pytest.approx(1.0)
        assert np.linalg.norm(result.step) < 0.1
        # Null mode components must stay zero.
        assert result.step[0] == pytest.approx(0.0)
        assert result.step[1] == pytest.approx(0.0)

    def test_make_atoms_hessp_unwraps_symmetry_calculator_for_both_evaluations(self, water_c2v):
        from ase.calculators.calculator import Calculator, all_changes

        from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
        from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper

        water = water_c2v.copy()
        eq_pos = water.get_positions().copy()
        k_diag = np.arange(1.0, 10.0)

        class _DiagHarmonicCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.force_calls = 0

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                assert atoms is not None
                self.force_calls += 1
                disp = (atoms.get_positions() - eq_pos).ravel()
                forces = -(k_diag * disp).reshape(-1, 3)
                energy = float(0.5 * np.dot(disp, k_diag * disp))
                self.results = {"energy": energy, "forces": forces}

        sym = MolecularSymmetry(
            MolecularSymmetryPolicy(enabled=True, point_group="C2v"),
            atoms_list=[water],
        )
        assert sym.should_project
        raw_calc = _DiagHarmonicCalc()
        sym_calc = SymmetryCalculatorWrapper(raw_calc, sym)
        water.calc = sym_calc

        # A symmetry-breaking displacement would fail explicit C2v projection if not unwrapped.
        x0 = eq_pos.ravel()
        hessp = make_atoms_hessp(water, x0, lambda arr: arr.reshape(-1, 3), delta=1e-4)
        vec = np.zeros(9)
        vec[3] = 1.0  # Displace only one H atom in x -> breaks C2v
        hv = hessp(vec)

        assert water.calc is sym_calc
        assert raw_calc.force_calls == 2
        np.testing.assert_allclose(hv, k_diag * vec, atol=1e-6)

    def test_ts_driver_rejects_poor_quality_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from unittest.mock import MagicMock

        from ase import Atoms

        from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop
        from famex.potentials.mock_potential import MockCalculator

        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atoms.calc = MockCalculator()
        x0 = atoms.get_positions().ravel().copy()
        rejected: list[float] = []
        opt = MagicMock()
        opt.nsteps = 0
        opt.converged.return_value = False

        monkeypatch.setattr("famex.optimizers.ts_driver.log_rejected_poor_ts_step", rejected.append)
        monkeypatch.setattr(atoms, "get_potential_energy", lambda: 1.0)
        monkeypatch.setattr(atoms, "get_forces", lambda: np.zeros((1, 3)))

        converged, x_final, _trust, _energy = run_ts_optimization_loop(
            opt,
            x0,
            compute_step=lambda _x: TSStepResult(
                step=np.array([0.2, 0.0, 0.0]),
                predicted_energy_change=-0.01,
                transition_mode=np.array([1.0, 0.0, 0.0]),
            ),
            x_to_positions=lambda x: x.reshape(-1, 3),
            atoms=atoms,
            options=TSDriverOptions(),
            max_steps=1,
            trust_radius=0.1,
            min_trust_radius=0.01,
            max_trust_radius=1.0,
            previous_energy=0.0,
        )
        assert not converged
        assert rejected and rejected[0] < -1.0
        np.testing.assert_allclose(x_final, x0)

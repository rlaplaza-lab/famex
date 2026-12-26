"""Unit tests for finite-difference schemes, numerical Hessians, Richardson, adaptive delta, and energy-FD."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import (
    EnergyBasedHessianCalculator,
    HessianCalculator,
)
from famex.analysis.symmetry import finalize_assembled_hessian
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import symmetrize_hessian
from tests.constants import (
    DEFAULT_DELTA,
    HESSIAN_SYMMETRY_TOL,
    TIGHT_TOL,
)
from tests.helpers import (
    BatchEMTCalculator,
    NoisyCalculator,
    QuadraticCalculator,
)

ADAPTIVE_HESSIAN_TOL = (1e-6, 1e-6)


class TestNumericalHessianAndRichardson:
    @pytest.mark.parametrize("method", ["forward", "central", "5point", "7point"])
    def test_fd_methods_harmonic_accuracy_and_symmetry(self, water_molecule, method: str) -> None:
        calc = QuadraticCalculator(k=1.0)
        hessian = HessianCalculator(
            water_molecule, calc, delta=DEFAULT_DELTA, method=method, verbose=0
        ).calculate_numerical_hessian()
        assert hessian.shape == (9, 9)
        assert float(np.max(np.abs(hessian - hessian.T))) < HESSIAN_SYMMETRY_TOL
        np.testing.assert_allclose(
            hessian, calc.get_hessian(water_molecule), rtol=TIGHT_TOL[0], atol=TIGHT_TOL[1]
        )

    def test_invalid_method_and_forward_richardson_raise(self) -> None:
        calc = QuadraticCalculator(k=1.0)
        h = Atoms("H", positions=[[0, 0, 0]])
        with pytest.raises(ValueError, match="Unknown finite difference method"):
            HessianCalculator(h, calc, method="invalid", verbose=0)
        with pytest.raises(ValueError, match="Richardson extrapolation currently supported only"):
            HessianCalculator(h, calc, method="forward", richardson=True, verbose=0)

    def test_anharmonic_quartic_sextic_stencil_and_richardson_order(self) -> None:
        """Away from x=0 on anharmonic E(x), 5-point/7-point/Richardson beat 2-point central."""

        class _AnharmonicCalculator:
            """E(x) = sum_i (0.5*k*x_i^2 + (gamma/24)*x_i^4 + (beta/720)*x_i^6)."""

            def __init__(
                self,
                k: float = 2.0,
                gamma: float = 24.0,
                beta: float = 720.0,
            ) -> None:
                self.k = k
                self.gamma = gamma
                self.beta = beta

            def get_potential_energy(
                self, atoms: Atoms | None = None, force_consistent: bool = False
            ) -> float:
                _ = force_consistent
                assert atoms is not None
                x = atoms.get_positions().ravel()
                return float(
                    np.sum(
                        0.5 * self.k * x**2
                        + (self.gamma / 24.0) * x**4
                        + (self.beta / 720.0) * x**6
                    )
                )

            def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
                assert atoms is not None
                x = atoms.get_positions()
                return np.asarray(
                    -self.k * x - (self.gamma / 6.0) * x**3 - (self.beta / 120.0) * x**5,
                    dtype=np.float64,
                )

            def exact_hessian(self, atoms: Atoms) -> np.ndarray:
                x = atoms.get_positions().ravel()
                diag = self.k + 0.5 * self.gamma * x**2 + (self.beta / 24.0) * x**4
                return np.diag(diag)

        atoms = Atoms("CH", positions=[[0.30, -0.20, 0.15], [-0.25, 0.35, -0.10]])
        calc = _AnharmonicCalculator(k=2.0, gamma=24.0, beta=720.0)
        atoms.calc = calc
        h_exact = calc.exact_hessian(atoms)
        delta = 0.05

        h_central = HessianCalculator(
            atoms, calc, delta=delta, method="central", verbose=0
        ).calculate_numerical_hessian()

        h_5point = HessianCalculator(
            atoms, calc, delta=delta, method="5point", verbose=0
        ).calculate_numerical_hessian()
        h_7point = HessianCalculator(
            atoms, calc, delta=delta, method="7point", verbose=0
        ).calculate_numerical_hessian()
        h_central_rich = HessianCalculator(
            atoms,
            calc,
            delta=delta,
            method="central",
            richardson=True,
            delta2=0.025,
            verbose=0,
        ).calculate_numerical_hessian()
        hc_7_rich = HessianCalculator(
            atoms,
            calc,
            delta=delta,
            method="7point",
            richardson=True,
            delta2=0.025,
            verbose=0,
        )
        assert hc_7_rich._richardson_order == 6

        err_central = float(np.max(np.abs(h_central - h_exact)))
        err_5point = float(np.max(np.abs(h_5point - h_exact)))
        err_7point = float(np.max(np.abs(h_7point - h_exact)))
        err_central_rich = float(np.max(np.abs(h_central_rich - h_exact)))

        assert err_central > 1e-2
        assert err_5point < 0.02 * err_central
        assert err_central_rich < 0.005 * err_central
        assert err_7point < 1e-5 * err_5point


class TestMockCalculatorCopyAndParallelFD:
    def test_copy_preserves_nondefault_physics_and_parallel_clones(self, water_molecule) -> None:
        calc = MockCalculator(
            force_constant=2.5,
            k_angle=9.9,
            epsilon=0.5,
            sigma=2.0,
            lj_cutoff=5.0,
            use_nonbonded=False,
        )
        cloned = calc.copy()
        assert cloned is not calc
        for attr in ("force_constant", "k_angle", "epsilon", "sigma", "lj_cutoff", "use_nonbonded"):
            assert getattr(cloned, attr) == getattr(calc, attr)

        atoms = water_molecule.copy()
        atoms.calc = calc
        forces_orig = atoms.get_forces()
        atoms.calc = cloned
        np.testing.assert_allclose(forces_orig, atoms.get_forces())

        hc = HessianCalculator(atoms, calc, delta=0.01, method="central", n_workers=2, verbose=0)
        displaced = hc._calculator_for_displacement()
        assert displaced is not calc and isinstance(displaced, MockCalculator)
        assert displaced.k_angle == calc.k_angle

    def test_n_workers_parallel_central_hessian(self, water_molecule) -> None:
        calc = MockCalculator()
        atoms = water_molecule.copy()
        atoms.calc = calc
        h_par = HessianCalculator(
            atoms, calc, delta=0.01, method="central", n_workers=2, verbose=0
        ).calculate_numerical_hessian()
        h_ser = HessianCalculator(
            water_molecule.copy(),
            MockCalculator(),
            delta=0.01,
            method="central",
            n_workers=1,
            verbose=0,
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(h_par, h_ser, atol=1e-10, rtol=1e-10)


class TestAdaptiveAndNoisyHessians:
    def test_adaptive_delta_vs_fixed_and_small_range(self, harmonic_atoms) -> None:
        calc = QuadraticCalculator()
        harmonic_atoms.calc = calc
        h_fixed = HessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, adaptive_delta=False, verbose=0
        ).calculate_numerical_hessian()
        h_adaptive = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            max_iterations=2,
            verbose=0,
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(
            h_fixed,
            h_adaptive,
            rtol=ADAPTIVE_HESSIAN_TOL[0],
            atol=ADAPTIVE_HESSIAN_TOL[1],
        )

        h_small_range = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            delta_range=(0.0001, 0.001),
            max_iterations=1,
            verbose=0,
        ).calculate_numerical_hessian()
        assert h_small_range.shape == (6, 6)
        np.testing.assert_allclose(h_small_range, np.eye(6), atol=1e-6)

    @pytest.mark.parametrize(("noise_level", "adapt_atol"), [(1e-6, 1e-3), (0.01, 2.0)])
    def test_adaptive_and_energy_fd_on_noisy_systems(
        self, noise_level: float, adapt_atol: float
    ) -> None:
        noisy_atoms = Atoms(
            symbols="HHH",
            positions=[[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
        )
        calc = NoisyCalculator(noise_level=noise_level)
        noisy_atoms.calc = calc
        calc.atoms = noisy_atoms

        h_adapt = HessianCalculator(
            noisy_atoms,
            calc,
            delta=DEFAULT_DELTA,
            adaptive_delta=True,
            max_iterations=2,
            verbose=0,
        ).calculate_numerical_hessian(allow_batch=False)
        assert h_adapt.shape == (9, 9) and np.all(np.isfinite(h_adapt))
        np.testing.assert_allclose(h_adapt, h_adapt.T, atol=HESSIAN_SYMMETRY_TOL)
        np.testing.assert_allclose(h_adapt, np.eye(9), atol=adapt_atol)

        h_energy = EnergyBasedHessianCalculator(
            noisy_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        ).calculate_energy_hessian()
        assert h_energy.shape == (9, 9) and np.all(np.isfinite(h_energy))
        np.testing.assert_allclose(h_energy, np.eye(9), atol=1e-5)

    def test_adaptive_delta_forwards_allow_batch_false(self) -> None:
        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        seen_allow_batch: list[bool] = []

        def _spy(self_hc, *, allow_batch: bool = True):
            seen_allow_batch.append(allow_batch)
            return np.eye(6)

        with patch.object(HessianCalculator, "calculate_numerical_hessian", _spy):
            from famex.analysis.noise_estimation import search_optimal_delta

            search_optimal_delta(
                h2, QuadraticCalculator(k=1.0), max_iterations=1, allow_batch=False
            )
        assert seen_allow_batch and all(flag is False for flag in seen_allow_batch)


class TestEnergyBasedAndConstrainedFDHessians:
    def test_energy_fd_diagonal_exact_on_anisotropic_quadratic_surface(self) -> None:
        curvatures = np.array([1.2, 2.4, 3.6, 0.8, 1.9, 4.1])
        atoms = Atoms("H2", positions=[[0.1, -0.2, 0.3], [-0.4, 0.25, -0.15]])
        calc = QuadraticCalculator(curvatures)
        atoms.calc = calc
        h_fd = EnergyBasedHessianCalculator(
            atoms, calc, delta=1e-3, verbose=0
        ).calculate_energy_hessian()
        np.testing.assert_allclose(h_fd, np.diag(curvatures), atol=1e-6)

    def test_energy_vs_force_consistency_and_off_diagonal_couplings(
        self, harmonic_atoms, water_c2v: Atoms
    ) -> None:
        calc = QuadraticCalculator()
        harmonic_atoms.calc = calc
        h_e = EnergyBasedHessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        ).calculate_energy_hessian()
        h_f = HessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(
            h_e, h_f, rtol=ADAPTIVE_HESSIAN_TOL[0], atol=ADAPTIVE_HESSIAN_TOL[1]
        )

        h_energy = EnergyBasedHessianCalculator(
            water_c2v.copy(), EMT(), delta=0.005, verbose=0
        ).calculate_energy_hessian()
        h_force = HessianCalculator(
            water_c2v.copy(), EMT(), delta=0.005, verbose=0
        ).calculate_numerical_hessian()
        off_diag = h_force - np.diag(np.diag(h_force))
        assert float(np.max(np.abs(off_diag))) > 1.0
        np.testing.assert_allclose(h_energy, h_force, rtol=1e-2, atol=1e-2)

    def test_finalize_assembled_hessian_and_non_finite_reference_rejection(
        self, h2_equilibrium_molecule
    ) -> None:
        rng = np.random.default_rng(0)
        raw = rng.normal(size=(6, 6))
        np.testing.assert_allclose(
            finalize_assembled_hessian(h2_equilibrium_molecule, raw, calculator=None),
            symmetrize_hessian(raw),
        )

        class _NanEnergyCalc:
            def get_potential_energy(self, atoms=None, force_consistent=False):
                return float("nan")

            def get_forces(self, atoms=None):
                return np.zeros((2, 3))

        with pytest.raises(RuntimeError, match="non-finite reference energy"):
            EnergyBasedHessianCalculator(
                h2_equilibrium_molecule.copy(), _NanEnergyCalc(), delta=0.01, verbose=0
            ).calculate_energy_hessian()

    def test_energy_and_force_fd_hessians_unconstrained_under_fix_atoms(
        self, h2_equilibrium_molecule, water_molecule
    ) -> None:
        # Energy-FD exact eval count and FixAtoms invariance
        atoms_free = h2_equilibrium_molecule.copy()
        atoms_fixed = atoms_free.copy()
        atoms_fixed.set_constraint(FixAtoms(indices=[0]))

        calc_free = QuadraticCalculator(k=2.0)
        h_e_free = EnergyBasedHessianCalculator(
            atoms_free, calc_free, delta=0.005, verbose=0
        ).calculate_energy_hessian()

        calc_fixed = QuadraticCalculator(k=2.0)
        h_e_fixed = EnergyBasedHessianCalculator(
            atoms_fixed, calc_fixed, delta=0.005, verbose=0
        ).calculate_energy_hessian()

        n_coords = 3 * len(atoms_free)
        assert calc_free.call_counts["energy"] == 2 * n_coords * n_coords + 1
        assert calc_fixed.call_counts["energy"] == 2 * n_coords * n_coords + 1
        np.testing.assert_allclose(h_e_fixed, h_e_free, atol=1e-10, rtol=1e-10)

        # Force-FD and Batch-FD FixAtoms invariance
        w_free = water_molecule.copy()
        w_fixed = water_molecule.copy()
        w_fixed.set_constraint(FixAtoms(indices=[0, 1]))

        for method in ("forward", "central", "5point"):
            hf = HessianCalculator(
                w_free.copy(), EMT(), delta=0.005, method=method, verbose=0
            ).calculate_numerical_hessian()
            hx = HessianCalculator(
                w_fixed.copy(), EMT(), delta=0.005, method=method, verbose=0
            ).calculate_numerical_hessian()
            np.testing.assert_allclose(hx, hf, atol=1e-10, rtol=1e-10)

        h_par_free = HessianCalculator(
            w_free.copy(), MockCalculator(), delta=0.005, method="central", n_workers=2, verbose=0
        ).calculate_numerical_hessian()
        h_par_fixed = HessianCalculator(
            w_fixed.copy(), MockCalculator(), delta=0.005, method="central", n_workers=2, verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(h_par_fixed, h_par_free, atol=1e-10, rtol=1e-10)

        h_batch_free = FrequencyAnalysis(
            w_free.copy(), BatchEMTCalculator(), delta=0.005, verbose=0
        ).calculate_hessian(method="batch")
        h_batch_fixed = FrequencyAnalysis(
            w_fixed.copy(), BatchEMTCalculator(), delta=0.005, verbose=0
        ).calculate_hessian(method="batch")
        assert h_batch_free is not None and h_batch_fixed is not None
        np.testing.assert_allclose(h_batch_fixed, h_batch_free, atol=1e-10, rtol=1e-10)


def test_batch_hessian_does_not_transpose_asymmetric_columns() -> None:
    """Verify calculate_batch_hessian fills columns, not rows."""
    jacobian = np.array(
        [
            [2.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.1, 3.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 6.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 7.0],
        ]
    )

    class _AsymBatchCalc(Calculator):
        implemented_properties = ["energy", "forces"]
        supports_batch_evaluation = True

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x = self.atoms.get_positions().ravel()
            self.results = {"energy": 0.0, "forces": -(jacobian @ x).reshape(-1, 3)}

        def calculate_batch(self, atoms_list, properties=("forces",)):
            return [
                {"forces": -(jacobian @ a.get_positions().ravel()).reshape(-1, 3)}
                for a in atoms_list
            ]

    atoms = Atoms("H2", positions=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    calc = _AsymBatchCalc()
    atoms.calc = calc
    hc = HessianCalculator(atoms, calc, delta=1e-3, verbose=0)
    with patch(
        "famex.analysis.hessian.finalize_assembled_hessian",
        side_effect=lambda _atoms, raw, *_args, **_kw: raw,
    ):
        h = hc.calculate_batch_hessian()
    np.testing.assert_allclose(h, jacobian, atol=1e-9)


def test_force_fd_retry_deterministic_failure_and_adaptive_richardson(harmonic_atoms) -> None:
    """Cover lazy exports, adaptive Richardson, serial fallback, and force retry/error paths."""
    import famex.analysis as analysis_pkg

    assert analysis_pkg.HessianCalculator is HessianCalculator
    assert "HessianCalculator" in dir(analysis_pkg)
    with pytest.raises(AttributeError):
        _ = analysis_pkg.NonExistentExport

    calc = QuadraticCalculator(k=2.0)
    for kwargs in (
        {"adaptive_delta": True, "richardson": True, "max_iterations": 2},
        {"n_workers": 2},
    ):
        h = HessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, verbose=0, **kwargs
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(h, 2.0 * np.eye(6), atol=1e-8)

    class _StubForceCalc:
        def __init__(self, handler) -> None:
            self._handler = handler
            self.calls = 0

        def get_forces(self, atoms=None):
            self.calls += 1
            return self._handler(self.calls, atoms)

        def get_potential_energy(self, atoms=None, force_consistent=False):
            return 0.0

    flaky = _StubForceCalc(
        lambda c, a: (
            (_ for _ in ()).throw(RuntimeError("transient")) if c == 1 else -a.get_positions()
        )
    )
    h_retry = HessianCalculator(
        harmonic_atoms, flaky, delta=DEFAULT_DELTA, verbose=0
    ).calculate_numerical_hessian()
    np.testing.assert_allclose(h_retry, np.eye(6), atol=1e-8)

    for handler, match in (
        (lambda _c, _a: (_ for _ in ()).throw(RuntimeError("boom")), "after 3 attempts"),
        (lambda _c, _a: (_ for _ in ()).throw(ValueError("bad geometry")), "bad geometry"),
        (lambda _c, _a: np.full((2, 3), np.nan), "invalid forces"),
    ):
        with pytest.raises(RuntimeError, match=match):
            HessianCalculator(
                harmonic_atoms, _StubForceCalc(handler), delta=DEFAULT_DELTA, verbose=0
            ).calculate_numerical_hessian()

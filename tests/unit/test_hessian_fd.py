"""Unit tests for finite-difference schemes, numerical Hessians, Richardson, adaptive delta, and energy-FD."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from famex.analysis.finite_differences import (
    CentralDifferenceScheme,
    FivePointCentralDifferenceScheme,
    ForwardDifferenceScheme,
    SevenPointCentralDifferenceScheme,
)
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.hessian_energy import EnergyBasedHessianCalculator
from famex.analysis.symmetry import finalize_assembled_hessian
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import symmetrize_hessian
from tests.constants import (
    DEFAULT_DELTA,
    HARMONIC_TOL,
    HESSIAN_SYMMETRY_TOL,
    LOOSE_DELTA,
    TIGHT_TOL,
)
from tests.helpers import (
    BatchEMTCalculator,
    HarmonicCalculator,
    NoisyCalculator,
    QuadraticCalculator,
)

EXTRA_TIGHT_TOL = (1e-8, 1e-8)
RICHARDSON_ERROR_TOL = 1e-10
ADAPTIVE_HESSIAN_TOL = (0.01, 0.1)


class TestFiniteDifferenceSchemes:
    def test_central_and_forward_compute_derivative(self) -> None:
        forces_plus = np.array([1.0, 2.0, 3.0])
        forces_minus = np.array([0.5, 1.5, 2.5])

        central = CentralDifferenceScheme().compute_derivative(
            forces_plus, forces_minus, None, DEFAULT_DELTA
        )
        np.testing.assert_allclose(central, np.array([-25.0, -25.0, -25.0]))

        forward = ForwardDifferenceScheme().compute_derivative(
            forces_plus, None, forces_minus, DEFAULT_DELTA
        )
        np.testing.assert_allclose(forward, np.array([-50.0, -50.0, -50.0]))

    def test_central_and_forward_reject_missing_required_forces(self) -> None:
        forces_plus = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="Central difference requires forces_minus"):
            CentralDifferenceScheme().compute_derivative(forces_plus, None, None, DEFAULT_DELTA)
        with pytest.raises(ValueError, match="Forward difference requires forces_ref"):
            ForwardDifferenceScheme().compute_derivative(forces_plus, None, None, DEFAULT_DELTA)

    def test_five_and_seven_point_success(self) -> None:
        f_p1 = np.array([1.0, 2.0, 3.0])
        f_m1 = np.array([0.5, 1.5, 2.5])
        f_p2 = np.array([1.5, 2.5, 3.5])
        f_m2 = np.array([0.0, 1.0, 2.0])
        f_p3 = np.array([2.0, 3.0, 4.0])
        f_m3 = np.array([-0.5, 0.5, 1.5])

        res5 = FivePointCentralDifferenceScheme().compute_derivative(
            f_p1, f_m1, None, DEFAULT_DELTA, forces_plus2=f_p2, forces_minus2=f_m2
        )
        assert res5.shape == f_p1.shape

        res7 = SevenPointCentralDifferenceScheme().compute_derivative(
            f_p1,
            f_m1,
            None,
            DEFAULT_DELTA,
            forces_plus2=f_p2,
            forces_minus2=f_m2,
            forces_plus3=f_p3,
            forces_minus3=f_m3,
        )
        assert res7.shape == f_p1.shape

    @pytest.mark.parametrize(
        ("forces_minus", "extra_kwargs", "match"),
        [
            (None, {}, "5-point central difference requires forces_minus"),
            (
                np.array([0.5, 1.5, 2.5]),
                {"forces_minus2": np.array([0.0, 1.0, 2.0])},
                "5-point central difference requires forces_plus2 and forces_minus2",
            ),
            (
                np.array([0.5, 1.5, 2.5]),
                {"forces_plus2": np.array([1.5, 2.5, 3.5])},
                "5-point central difference requires forces_plus2 and forces_minus2",
            ),
            (
                np.array([0.5, 1.5, 2.5]),
                {},
                "5-point central difference requires forces_plus2 and forces_minus2",
            ),
        ],
    )
    def test_five_point_missing_forces(self, forces_minus, extra_kwargs, match) -> None:
        f_p1 = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match=match):
            FivePointCentralDifferenceScheme().compute_derivative(
                f_p1, forces_minus, None, DEFAULT_DELTA, **extra_kwargs
            )

    @pytest.mark.parametrize(
        ("forces_minus", "drop_key", "match"),
        [
            (None, None, "7-point central difference requires forces_minus"),
            (np.array([0.5, 1.5, 2.5]), "forces_plus2", "7-point central difference requires"),
            (np.array([0.5, 1.5, 2.5]), "forces_minus2", "7-point central difference requires"),
            (np.array([0.5, 1.5, 2.5]), "forces_plus3", "7-point central difference requires"),
            (np.array([0.5, 1.5, 2.5]), "forces_minus3", "7-point central difference requires"),
            (np.array([0.5, 1.5, 2.5]), "all", "7-point central difference requires"),
        ],
    )
    def test_seven_point_missing_forces(self, forces_minus, drop_key, match) -> None:
        f_p1 = np.array([1.0, 2.0, 3.0])
        full = {
            "forces_plus2": np.array([1.5, 2.5, 3.5]),
            "forces_minus2": np.array([0.0, 1.0, 2.0]),
            "forces_plus3": np.array([2.0, 3.0, 4.0]),
            "forces_minus3": np.array([-0.5, 0.5, 1.5]),
        }
        if drop_key == "all":
            full = {}
        elif drop_key is not None:
            full.pop(drop_key)

        with pytest.raises(ValueError, match=match):
            SevenPointCentralDifferenceScheme().compute_derivative(
                f_p1, forces_minus, None, DEFAULT_DELTA, **full
            )


class TestNumericalHessianAndRichardson:
    def test_5point_and_7point_harmonic_accuracy(self, harmonic_atoms, water_molecule) -> None:
        calc = HarmonicCalculator(k=1.0)
        hessian_5point = HessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, method="5point", verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(
            hessian_5point,
            calc.get_hessian(harmonic_atoms),
            rtol=HARMONIC_TOL[0],
            atol=HARMONIC_TOL[1],
        )

        hessian_7point = HessianCalculator(
            water_molecule, calc, method="7point", verbose=0
        ).calculate_numerical_hessian()
        assert hessian_7point.shape == (9, 9)
        assert float(np.max(np.abs(hessian_7point - hessian_7point.T))) < HESSIAN_SYMMETRY_TOL

    def test_method_shapes_and_invalid_method(self, water_molecule) -> None:
        calc = HarmonicCalculator(k=1.0)
        shapes = {
            HessianCalculator(water_molecule, calc, method=m, verbose=0)
            .calculate_numerical_hessian()
            .shape
            for m in ("forward", "central", "5point")
        }
        assert shapes == {(9, 9)}

        with pytest.raises(ValueError, match="Unknown finite difference method"):
            HessianCalculator(Atoms("H", positions=[[0, 0, 0]]), calc, method="invalid", verbose=0)

    def test_richardson_order_detection_and_harmonic_accuracy(self, harmonic_atoms) -> None:
        calc = HarmonicCalculator(k=1.0)
        hc_3 = HessianCalculator(harmonic_atoms, calc, method="central", richardson=True, verbose=0)
        hc_5 = HessianCalculator(harmonic_atoms, calc, method="5point", richardson=True, verbose=0)
        assert hc_3._richardson_order == 2
        assert hc_5._richardson_order == 4

        with pytest.raises(ValueError, match="Richardson extrapolation currently supported only"):
            HessianCalculator(
                Atoms("H", positions=[[0, 0, 0]]),
                calc,
                method="forward",
                richardson=True,
                verbose=0,
            )

        hessian_analytical = calc.get_hessian(harmonic_atoms)
        hessian_5point_rich = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=DEFAULT_DELTA,
            method="5point",
            richardson=True,
            delta2=0.005,
            verbose=0,
        ).calculate_numerical_hessian()
        assert (
            float(np.max(np.abs(hessian_5point_rich - hessian_analytical))) < RICHARDSON_ERROR_TOL
        )

        hessian_rich = HessianCalculator(
            harmonic_atoms,
            calc,
            delta=LOOSE_DELTA,
            method="central",
            richardson=True,
            delta2=DEFAULT_DELTA,
            verbose=0,
        ).calculate_numerical_hessian()
        hessian_no_rich = HessianCalculator(
            harmonic_atoms, calc, delta=DEFAULT_DELTA, method="central", verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(
            hessian_rich, hessian_analytical, rtol=EXTRA_TIGHT_TOL[0], atol=EXTRA_TIGHT_TOL[1]
        )
        error_rich = float(np.max(np.abs(hessian_rich - hessian_analytical)))
        error_no_rich = float(np.max(np.abs(hessian_no_rich - hessian_analytical)))
        assert error_rich < error_no_rich or np.isclose(
            error_rich, error_no_rich, rtol=TIGHT_TOL[0]
        )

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

        hc_central = HessianCalculator(atoms, calc, delta=delta, method="central", verbose=0)
        h_central_raw = hc_central._calculate_hessian_fixed()
        h_central = 0.5 * (h_central_raw + h_central_raw.T)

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

    def test_n_workers_skips_ase_central_shortcut(self, water_molecule, monkeypatch) -> None:
        from famex.analysis import hessian as hessian_mod

        calc = MockCalculator()
        atoms = water_molecule.copy()
        atoms.calc = calc
        called = {"ase": False}

        def _fake_ase(**_kwargs):
            called["ase"] = True
            return np.eye(3 * len(atoms))

        monkeypatch.setattr(hessian_mod, "hessian_via_ase", _fake_ase)
        hessian = HessianCalculator(
            atoms, calc, delta=0.01, method="central", n_workers=2, verbose=0
        ).calculate_numerical_hessian()
        assert not called["ase"]
        assert hessian.shape == (9, 9)


class TestAdaptiveAndNoisyHessians:
    def test_adaptive_delta_vs_fixed_and_small_range(self, harmonic_atoms) -> None:
        calc = HarmonicCalculator()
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

    @pytest.mark.parametrize("noise_level", [1e-6, 0.01])
    def test_adaptive_and_energy_fd_on_noisy_systems(self, noise_level: float) -> None:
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
        ).calculate_numerical_hessian()
        assert h_adapt.shape == (9, 9)

        h_energy = EnergyBasedHessianCalculator(
            noisy_atoms, calc, delta=DEFAULT_DELTA, verbose=0
        ).calculate_energy_hessian()
        assert h_energy.shape == (9, 9)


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
        calc = HarmonicCalculator()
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

"""Tests for energy-based Hessian evaluation counts and finalize helper."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from famex.analysis.hessian import HessianCalculator
from famex.analysis.hessian_energy import EnergyBasedHessianCalculator
from famex.analysis.symmetry import finalize_assembled_hessian
from famex.utils.hessian_ops import symmetrize_hessian


class _CountingCalc(EMT):
    def __init__(self) -> None:
        super().__init__()
        self.energy_calls = 0

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self.energy_calls += 1
        return super().get_potential_energy(atoms, force_consistent)


def test_energy_hessian_diagonal_reuses_equilibrium_energy():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = _CountingCalc()
    atoms.calc = calc
    n_coords = 3 * len(atoms)
    naive = 4 * (n_coords * (n_coords + 1) // 2)
    expected_max = naive - n_coords  # one saved eval per diagonal element (+ shared E0)

    hessian_calc = EnergyBasedHessianCalculator(atoms, calc, delta=0.01, verbose=0)
    hessian = hessian_calc.calculate_energy_hessian()

    assert hessian.shape == (n_coords, n_coords)
    # +1 for the cached reference energy itself
    assert calc.energy_calls <= expected_max + 1
    assert calc.energy_calls < naive


def test_finalize_assembled_hessian_matches_inline_sequence():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(6, 6))
    expected = symmetrize_hessian(raw)
    got = finalize_assembled_hessian(atoms, raw, calculator=None)
    np.testing.assert_allclose(got, expected)


def test_energy_hessian_off_diagonal_matches_force_fd():
    """Regression: off-diagonal elements must NOT be halved by symmetrization."""
    atoms = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ],
    )
    h_energy = EnergyBasedHessianCalculator(
        atoms.copy(), EMT(), delta=0.005, verbose=0
    ).calculate_energy_hessian()
    h_force = HessianCalculator(
        atoms.copy(), EMT(), delta=0.005, verbose=0
    ).calculate_numerical_hessian()

    # Confirm non-trivial off-diagonal couplings exist and match force FD
    off_diag = h_force - np.diag(np.diag(h_force))
    assert float(np.max(np.abs(off_diag))) > 1.0
    np.testing.assert_allclose(h_energy, h_force, rtol=1e-2, atol=1e-2)


def test_energy_hessian_rejects_non_finite_reference_energy():
    class _NanEnergyCalc:
        def get_potential_energy(self, atoms=None, force_consistent=False):
            return float("nan")

        def get_forces(self, atoms=None):
            return np.zeros((2, 3))

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = EnergyBasedHessianCalculator(atoms, _NanEnergyCalc(), delta=0.01, verbose=0)
    with pytest.raises(RuntimeError, match="non-finite reference energy"):
        calc.calculate_energy_hessian()


def test_energy_hessian_unconstrained_under_fix_atoms_and_exact_eval_count():
    from ase.constraints import FixAtoms

    atoms_free = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms_fixed = atoms_free.copy()
    atoms_fixed.set_constraint(FixAtoms(indices=[0]))

    calc_free = _CountingCalc()
    h_free = EnergyBasedHessianCalculator(
        atoms_free, calc_free, delta=0.005, verbose=0
    ).calculate_energy_hessian()

    calc_fixed = _CountingCalc()
    h_fixed = EnergyBasedHessianCalculator(
        atoms_fixed, calc_fixed, delta=0.005, verbose=0
    ).calculate_energy_hessian()

    n_coords = 3 * len(atoms_free)
    assert calc_free.energy_calls == 2 * n_coords * n_coords + 1
    assert calc_fixed.energy_calls == 2 * n_coords * n_coords + 1
    np.testing.assert_allclose(h_fixed, h_free, atol=1e-10, rtol=1e-10)

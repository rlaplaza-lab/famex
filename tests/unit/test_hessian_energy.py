"""Tests for energy-based Hessian evaluation counts and finalize helper."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT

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

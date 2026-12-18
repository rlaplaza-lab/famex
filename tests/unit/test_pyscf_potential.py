"""Tests for the PySCF DFT backend."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr, Hartree

from famex.potentials.pyscf_potential import (
    DEFAULT_BASIS,
    DEFAULT_XC,
    PySCFPotential,
    parse_pyscf_model_name,
    xc_needs_dispersion,
)


@pytest.mark.parametrize(
    ("model_name", "expected_xc", "expected_basis"),
    [
        (None, DEFAULT_XC, DEFAULT_BASIS),
        ("pbe0-d3bj/def2-tzvp", "pbe0-d3bj", "def2-tzvp"),
        ("wb97x-d3bj", "wb97x-d3bj", DEFAULT_BASIS),
    ],
)
def test_parse_pyscf_model_name(model_name, expected_xc, expected_basis):
    assert parse_pyscf_model_name(model_name) == (expected_xc, expected_basis)


def test_xc_needs_dispersion():
    assert xc_needs_dispersion("b3lyp-d3bj")
    assert not xc_needs_dispersion("b3lyp")


def test_pyscf_lazy_gradients_unit_conversion_and_defensive_forces_copy():
    from unittest.mock import MagicMock

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = PySCFPotential(model_name="b3lyp/sto-3g", density_fit=False, verbose=0)

    energy_ha = -1.174474
    raw_grad = np.array([[0.12, -0.05, 0.03], [-0.12, 0.05, -0.03]], dtype=float)
    raw_hess = np.eye(6, dtype=float).reshape(2, 3, 2, 3).transpose(0, 2, 1, 3) * 0.35

    mock_mf = MagicMock()
    mock_mf.converged = True
    mock_mf.e_tot = energy_ha
    mock_mf.kernel.return_value = energy_ha
    mock_grad = MagicMock()
    mock_grad.kernel.return_value = raw_grad
    mock_mf.nuc_grad_method.return_value = mock_grad
    mock_hess = MagicMock()
    mock_hess.kernel.return_value = raw_hess
    mock_mf.Hessian.return_value = mock_hess

    mock_gto = MagicMock()
    mock_dft = MagicMock()
    mock_dft.RKS.return_value = mock_mf

    calc._calc = mock_dft
    calc._pyscf_gto = mock_gto
    calc._pyscf_dft = mock_dft

    # Energy-only request converts Hartree -> eV and must NOT compute nuclear gradients
    calc.calculate(atoms, properties=["energy"])
    assert calc.results["energy"] == pytest.approx(energy_ha * Hartree, rel=1e-12)
    assert "forces" not in calc.results
    mock_mf.nuc_grad_method.assert_not_called()

    # Forces request reuses SCF, converts -grad * (Hartree / Bohr), and copies defensively
    expected_forces = -raw_grad * (Hartree / Bohr)
    calc.calculate(atoms, properties=["forces"])
    assert mock_mf.kernel.call_count == 1
    assert mock_mf.nuc_grad_method.call_count == 1
    forces1 = calc.results["forces"]
    np.testing.assert_allclose(forces1, expected_forces, rtol=1e-12, atol=1e-12)
    forces1[:] = 999.0

    # Cached forces must not be corrupted by caller mutation
    calc.calculate(atoms, properties=["forces"])
    assert mock_mf.nuc_grad_method.call_count == 1
    np.testing.assert_allclose(calc.results["forces"], expected_forces, rtol=1e-12, atol=1e-12)

    # Hessian converts Hartree / Bohr^2 -> eV / Angstrom^2
    hess_ev = calc.get_hessian(atoms)
    np.testing.assert_allclose(
        hess_ev,
        0.35 * np.eye(6) * (Hartree / (Bohr**2)),
        rtol=1e-12,
        atol=1e-12,
    )

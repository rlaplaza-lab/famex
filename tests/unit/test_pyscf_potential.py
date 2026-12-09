"""Tests for the PySCF DFT backend."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.utils import has_calculator_property
from famex.potentials.pyscf_potential import (
    DEFAULT_BASIS,
    DEFAULT_XC,
    PySCFPotential,
    parse_pyscf_model_name,
    xc_needs_dispersion,
)
from tests.test_utils import requires_backend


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


def test_pyscf_lazy_gradients_and_defensive_forces_copy():
    from unittest.mock import MagicMock

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = PySCFPotential(model_name="b3lyp/sto-3g", density_fit=False, verbose=0)

    mock_mf = MagicMock()
    mock_mf.converged = True
    mock_mf.e_tot = -1.1
    mock_mf.kernel.return_value = -1.1
    mock_grad = MagicMock()
    mock_grad.kernel.return_value = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
    mock_mf.nuc_grad_method.return_value = mock_grad

    mock_gto = MagicMock()
    mock_dft = MagicMock()
    mock_dft.RKS.return_value = mock_mf

    calc._calc = mock_dft
    calc._pyscf_gto = mock_gto
    calc._pyscf_dft = mock_dft

    # Energy-only request must NOT compute nuclear gradients
    calc.calculate(atoms, properties=["energy"])
    assert "energy" in calc.results
    assert "forces" not in calc.results
    mock_mf.nuc_grad_method.assert_not_called()

    # Forces request reuses SCF and computes nuclear gradients once
    calc.calculate(atoms, properties=["forces"])
    assert mock_mf.kernel.call_count == 1
    assert mock_mf.nuc_grad_method.call_count == 1
    forces1 = calc.results["forces"]
    forces1[:] = 999.0

    # Cached forces must not be corrupted by caller mutation
    calc.calculate(atoms, properties=["forces"])
    assert mock_mf.nuc_grad_method.call_count == 1
    assert not np.allclose(calc.results["forces"], 999.0)


@requires_backend("pyscf")
def test_h2_energy_and_forces():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = PySCFPotential(verbose=0)
    energy = calc.get_potential_energy(atoms)
    forces = calc.get_forces(atoms)
    assert np.isfinite(energy)
    assert forces.shape == (2, 3)
    assert np.linalg.norm(forces) > 0.0


@requires_backend("pyscf")
def test_h2_analytical_hessian():
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = PySCFPotential(verbose=0, model_name="b3lyp/sto-3g", density_fit=False)
    assert has_calculator_property(calc, "hessian")
    hessian = calc.get_hessian(atoms)
    assert hessian.shape == (6, 6)
    assert np.all(np.isfinite(hessian))
    assert np.max(np.abs(hessian - hessian.T)) < 1e-10

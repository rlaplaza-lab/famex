"""Gated smoke tests for AIMNet2-2025 / NSE / rxn via the official aimnet package."""

from __future__ import annotations

import math

import pytest
from ase import Atoms

pytest.importorskip("aimnet.calculators")
pytest.importorskip("torch")

from famex.potentials.aimnet2_potential import AIMNet2Potential


def _water() -> Atoms:
    return Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )


def _h_atom() -> Atoms:
    return Atoms("H", positions=[[0.0, 0.0, 0.0]])


@pytest.mark.integration
def test_aimnet2_2025_energy_forces() -> None:
    atoms = _water()
    calc = AIMNet2Potential(model_name="aimnet2-2025", device="cpu", charge=0, mult=1)
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    assert math.isfinite(energy)
    assert forces.shape == (3, 3)
    assert all(math.isfinite(float(x)) for x in forces.ravel())


@pytest.mark.integration
def test_aimnet2_nse_open_shell_h() -> None:
    atoms = _h_atom()
    calc = AIMNet2Potential(model_name="aimnet2-nse", device="cpu", charge=0, mult=2)
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    assert math.isfinite(energy)
    assert forces.shape == (1, 3)


@pytest.mark.integration
def test_aimnet2_rxn_water_energy() -> None:
    atoms = _water()
    calc = AIMNet2Potential(model_name="aimnet2-rxn", device="cpu", charge=0, mult=1)
    atoms.calc = calc
    energy = float(atoms.get_potential_energy())
    assert math.isfinite(energy)


@pytest.mark.integration
def test_aimnet2_rxn_rejects_charged_water() -> None:
    atoms = _water()
    calc = AIMNet2Potential(model_name="aimnet2-rxn", device="cpu", charge=-1, mult=1)
    atoms.calc = calc
    with pytest.raises(ValueError, match="net-neutral"):
        atoms.get_potential_energy()

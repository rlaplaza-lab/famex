"""Gated integration tests for AIMNet2 analytical Hessians and package models."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.utils import get_calculator_property, has_calculator_property
from famex.optimizers.ase_wrappers import validate_calculator_supports_hessian
from famex.potentials.aimnet2_potential import AIMNet2Potential
from famex.utils.device import release_cuda_cache
from tests.helpers import requires_backend


def _load_aimnet2(**kwargs) -> AIMNet2Potential:
    pot = AIMNet2Potential(**kwargs)
    pot.ensure_loaded()
    return pot


def _h2_equilibrium() -> Atoms:
    return Atoms("H2", positions=[[0.0, 0.0, -0.3707], [0.0, 0.0, 0.3707]])


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("aimnet2")
class TestAIMNet2AnalyticalHessian:
    """Integration tests for AIMNet2 analytical Hessian against live checkpoint."""

    @pytest.fixture(scope="class")
    @staticmethod
    def aimnet2_pot() -> Iterator[AIMNet2Potential]:
        pot = _load_aimnet2(device=None)
        yield pot
        del pot
        release_cuda_cache()

    def test_hessian_fd_agreement(self, aimnet2_pot: AIMNet2Potential) -> None:
        atoms = _h2_equilibrium()
        atoms.calc = aimnet2_pot
        h_analytical = aimnet2_pot.get_hessian(atoms)
        h_fd = HessianCalculator(
            atoms, aimnet2_pot, delta=0.002, verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(h_analytical, h_fd, atol=5e-2, rtol=1e-2)

    def test_h2_and_water_frequencies_sensible(
        self, aimnet2_pot: AIMNet2Potential, water_c2v: Atoms
    ) -> None:
        for atoms in (_h2_equilibrium(), water_c2v.copy()):
            freq = FrequencyAnalysis(atoms, aimnet2_pot, verbose=0)
            freq.calculate_hessian(method="direct")
            freq.diagonalize_hessian()
            freqs = np.asarray(freq.get_frequencies(), dtype=float)
            assert np.all(np.isfinite(freqs))
            assert np.all(freqs > 1000.0), f"Expected real positive frequencies, got {freqs}"
            assert 3000.0 < float(freqs.max()) < 5500.0

    def test_property_dispatch_and_frequency_analysis_auto(
        self, aimnet2_pot: AIMNet2Potential, water_c2v: Atoms
    ) -> None:
        assert has_calculator_property(aimnet2_pot, "hessian")
        validate_calculator_supports_hessian(aimnet2_pot)

        atoms = water_c2v.copy()
        atoms.calc = aimnet2_pot
        hessian = get_calculator_property(aimnet2_pot, "hessian", atoms)
        assert hessian.shape == (9, 9)
        assert np.all(np.isfinite(hessian))

        freq = FrequencyAnalysis(atoms, aimnet2_pot, delta=0.01, verbose=0)
        h_auto = freq.calculate_hessian(method="auto")
        assert freq.last_method_used == "direct"
        np.testing.assert_allclose(h_auto, hessian, atol=1e-5, rtol=1e-5)
        freqs = np.asarray(freq.get_frequencies(), dtype=float)
        assert np.all(freqs > 1000.0)
        assert float(freqs.max()) > 3000.0

    def test_charge_mult_handling(self, aimnet2_pot: AIMNet2Potential) -> None:
        h2 = _h2_equilibrium()
        h_neutral = aimnet2_pot.get_hessian(h2)
        pot = _load_aimnet2(device=None, charge=1, mult=2)
        h_cation = pot.get_hessian(h2)
        assert h_cation.shape == (6, 6)
        assert np.all(np.isfinite(h_cation))
        assert float(np.max(np.abs(h_cation - h_neutral))) > 0.1


@pytest.mark.integration
class TestAIMNet2PackageSmoke:
    """Gated smoke tests for AIMNet2-2025 / NSE / rxn via the official aimnet package."""

    @pytest.fixture(scope="class", autouse=True)
    @staticmethod
    def _require_aimnet_package() -> None:
        pytest.importorskip("aimnet.calculators")
        pytest.importorskip("torch")

    @pytest.fixture(scope="class")
    @staticmethod
    def aimnet2_2025_pot() -> Iterator[AIMNet2Potential]:
        pot = _load_aimnet2(model_name="aimnet2-2025", device=None, charge=0, mult=1)
        yield pot
        del pot
        release_cuda_cache()

    def test_aimnet2_2025_energy_forces(
        self, aimnet2_2025_pot: AIMNet2Potential, water_c2v: Atoms
    ) -> None:
        atoms_a, atoms_b = water_c2v.copy(), water_c2v.copy()
        atoms_b.positions[1, 0] += 0.03
        batch_out = aimnet2_2025_pot.calculate_batch([atoms_a.copy(), atoms_b.copy()])
        assert len(batch_out) == 2
        for atoms, entry in zip((atoms_a, atoms_b), batch_out, strict=True):
            atoms.calc = aimnet2_2025_pot
            energy, forces = float(atoms.get_potential_energy()), atoms.get_forces()
            assert math.isfinite(energy)
            assert forces.shape == (3, 3)
            assert np.all(np.isfinite(forces))
            assert entry["energy"] == pytest.approx(energy, abs=1e-4)
            np.testing.assert_allclose(entry["forces"], forces, atol=1e-4, rtol=1e-4)

    @pytest.mark.slow
    def test_aimnet2_2025_analytical_hessian_matches_fd(
        self, aimnet2_2025_pot: AIMNet2Potential
    ) -> None:
        atoms = _h2_equilibrium()
        atoms.calc = aimnet2_2025_pot
        h_analytical = aimnet2_2025_pot.get_hessian(atoms)
        h_fd = HessianCalculator(
            atoms, aimnet2_2025_pot, delta=0.002, verbose=0
        ).calculate_numerical_hessian()
        assert h_analytical.shape == (6, 6)
        np.testing.assert_allclose(h_analytical, h_fd, atol=5e-2, rtol=1e-2)

    @pytest.mark.slow
    def test_aimnet2_nse_open_shell_h(self) -> None:
        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atoms.calc = AIMNet2Potential(model_name="aimnet2-nse", device=None, charge=0, mult=2)
        assert math.isfinite(float(atoms.get_potential_energy()))
        assert atoms.get_forces().shape == (1, 3)

    @pytest.mark.slow
    def test_aimnet2_rxn_water_and_charge_rejection(self, water_c2v: Atoms) -> None:
        neutral = water_c2v.copy()
        neutral.calc = AIMNet2Potential(model_name="aimnet2-rxn", device=None, charge=0, mult=1)
        assert math.isfinite(float(neutral.get_potential_energy()))

        charged = water_c2v.copy()
        # Water has 10 electrons, so charge=-1 (11 electrons) requires a doublet (mult=2)
        # to satisfy electron/spin parity and exercise aimnet2-rxn's net-neutral guardrail.
        charged.calc = AIMNet2Potential(model_name="aimnet2-rxn", device=None, charge=-1, mult=2)
        with pytest.raises(ValueError, match="net-neutral"):
            charged.get_potential_energy()

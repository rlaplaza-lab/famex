"""Gated integration tests for AIMNet2 analytical Hessians and package models."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.vibrations import VibrationsData

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.utils import get_calculator_property, has_calculator_property
from famex.optimizers.sella_utils import validate_calculator_supports_hessian
from famex.potentials.aimnet2_potential import AIMNet2Potential


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _aimnet2_model_available() -> bool:
    """Check if torch and a locally cached AIMNet2 model exist without downloading."""
    if not _torch_available():
        return False
    try:
        from famex.backends.cache import get_model_cache
        from famex.core.exceptions import FAMEXError
        from famex.potentials.aimnet2_potential import MODEL_REGISTRY

        default_cache_dir = Path.home() / ".famex" / "cache" / "models"
        if not (default_cache_dir / "metadata.json").is_file():
            return False
        model_rel = MODEL_REGISTRY["aimnet2"]
        if not model_rel.endswith(".jpt"):
            model_rel = f"{model_rel}.jpt"
        cache_key = f"aimnet2/{model_rel}"
        model_url = f"https://github.com/zubatyuk/aimnet-model-zoo/raw/main/{model_rel}"
        cached = get_model_cache().get_cached_model(cache_key, model_url)
        return cached is not None and cached.is_file()
    except (ImportError, RuntimeError, OSError, FAMEXError):
        return False


def _water_equilibrium() -> Atoms:
    theta = np.radians(104.5)
    r = 0.9572
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, r * np.sin(theta), r * np.cos(theta)],
            [0.0, -r * np.sin(theta), r * np.cos(theta)],
        ]
    )
    return Atoms("H2O", positions=pos)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not _aimnet2_model_available(), reason="AIMNet2 model not cached locally")
class TestAIMNet2AnalyticalHessian:
    """Integration tests for AIMNet2 analytical Hessian against cached checkpoint."""

    @pytest.fixture
    def aimnet2_pot(self) -> AIMNet2Potential:
        pot = AIMNet2Potential(device="cpu")
        pot.ensure_loaded()
        return pot

    @pytest.mark.parametrize(
        "atoms_factory",
        [
            lambda: Atoms("H2", positions=[[0.0, 0.0, -0.3707], [0.0, 0.0, 0.3707]]),
            _water_equilibrium,
        ],
        ids=["h2", "water"],
    )
    def test_hessian_symmetry_and_fd_agreement(
        self, aimnet2_pot: AIMNet2Potential, atoms_factory
    ) -> None:
        atoms = atoms_factory()
        atoms.calc = aimnet2_pot
        h_analytical = aimnet2_pot.get_hessian(atoms)
        assert float(np.max(np.abs(h_analytical - h_analytical.T))) < 1e-4

        h_fd = HessianCalculator(
            atoms, aimnet2_pot, delta=0.002, verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(h_analytical, h_fd, atol=5e-2, rtol=1e-2)

    def test_h2_and_water_frequencies_sensible(self, aimnet2_pot: AIMNet2Potential) -> None:
        for atoms in (
            Atoms("H2", positions=[[0.0, 0.0, -0.3707], [0.0, 0.0, 0.3707]]),
            _water_equilibrium(),
        ):
            h_mat = aimnet2_pot.get_hessian(atoms)
            freqs = np.abs(np.asarray(VibrationsData.from_2d(atoms, h_mat).get_frequencies()))
            assert np.all(np.isfinite(freqs))
            assert 3000.0 < float(freqs.max()) < 5500.0

    def test_property_dispatch_and_frequency_analysis_auto(
        self, aimnet2_pot: AIMNet2Potential
    ) -> None:
        assert has_calculator_property(aimnet2_pot, "hessian")
        validate_calculator_supports_hessian(aimnet2_pot)

        atoms = _water_equilibrium()
        atoms.calc = aimnet2_pot
        hessian = get_calculator_property(aimnet2_pot, "hessian", atoms)
        assert hessian.shape == (9, 9)
        assert np.all(np.isfinite(hessian))

        freq = FrequencyAnalysis(atoms, aimnet2_pot, delta=0.01, verbose=0)
        h_auto = freq.calculate_hessian(method="auto")
        assert h_auto.shape == (9, 9)
        assert float(np.abs(freq.get_frequencies()).max()) > 3000.0

    def test_charge_mult_handling(self) -> None:
        pot = AIMNet2Potential(device="cpu", charge=1, mult=2)
        atoms = Atoms("H2", positions=[[0.0, 0.0, -0.3707], [0.0, 0.0, 0.3707]])
        h_mat = pot.get_hessian(atoms)
        assert h_mat.shape == (6, 6)
        assert float(np.max(np.abs(h_mat - h_mat.T))) < 1e-4
        assert np.all(np.isfinite(h_mat))


@pytest.mark.integration
class TestAIMNet2PackageSmoke:
    """Gated smoke tests for AIMNet2-2025 / NSE / rxn via the official aimnet package."""

    @pytest.fixture(autouse=True)
    def _require_aimnet_package(self) -> None:
        pytest.importorskip("aimnet.calculators")
        pytest.importorskip("torch")

    def test_aimnet2_2025_energy_forces(self, water_c2v: Atoms) -> None:
        atoms = water_c2v.copy()
        atoms.calc = AIMNet2Potential(model_name="aimnet2-2025", device=None, charge=0, mult=1)
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        assert math.isfinite(energy)
        assert forces.shape == (3, 3)
        assert np.all(np.isfinite(forces))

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
        charged.calc = AIMNet2Potential(model_name="aimnet2-rxn", device=None, charge=-1, mult=1)
        with pytest.raises(ValueError, match="net-neutral"):
            charged.get_potential_energy()

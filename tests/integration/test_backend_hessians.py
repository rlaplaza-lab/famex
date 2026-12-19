"""Gated live-checkpoint integration tests for MLIP analytical/FD Hessians and batch forwards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read
from ase.vibrations.data import VibrationsData

import famex
from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    normalize_frequencies_cm1,
)
from famex.analysis.utils import has_calculator_property
from famex.backends.availability import is_backend_available
from famex.backends.constants import DEFAULT_UMA_MODEL
from famex.potentials import get_uma_calculator
from famex.potentials.pet_potential import PETPotential
from tests.constants import (
    DEFAULT_DELTA,
    HESSIAN_SYMMETRY_TOL,
    LOOSE_DELTA,
    TIGHT_DELTA,
)
from tests.helpers import parametrize_backends, requires_backend

UMA_MACE_HESSIAN_TOL = (0.001, 0.01)
UMA_MACE_FREQUENCY_TOL = (0.01, 5.0)
FD_FORWARD_TOL = (0.05, 2.0)
FD_CENTRAL_TOL = (0.002, 0.02)
FD_5POINT_TOL = (0.001, 0.01)
FAIRCHEM_LOOP_REPRO_TOL = (1e-5, 1e-5)
HESSIAN_NEAR_SYMMETRY_TOL = 0.01
ADAPTIVE_HESSIAN_ASYMMETRY_TOL = 0.001

_HESSIAN_CALC_CACHE: dict[str, object] = {}


@pytest.fixture(scope="module", autouse=True)
def _release_hessian_calc_cache():
    yield
    _HESSIAN_CALC_CACHE.clear()
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def get_backend_calculator_with_hessian(backend_name: str, model_name: str | None = None):
    """Get and cache a live backend calculator that supports analytical Hessians."""
    cache_key = f"{backend_name}:{model_name or ''}"
    if cache_key in _HESSIAN_CALC_CACHE:
        return _HESSIAN_CALC_CACHE[cache_key]

    if not is_backend_available(backend_name):
        pytest.skip(f"{backend_name} backend not available")

    if backend_name == "mace":
        calc = famex.get_mace_calculator(model_name=model_name or "mace-omol-0")
    elif backend_name == "uma":
        calc = famex.get_uma_calculator(
            model_name=model_name or DEFAULT_UMA_MODEL,
            needs_hessian=True,
        )
    else:
        pytest.skip(f"Unknown backend: {backend_name}")

    calc.ensure_loaded()
    if not has_calculator_property(calc, "hessian"):
        pytest.skip(f"{backend_name} does not support analytical Hessian")

    _HESSIAN_CALC_CACHE[cache_key] = calc
    return calc


@pytest.fixture
def uma_water_with_hessian(water_molecule):
    atoms = water_molecule.copy()
    atoms.calc = get_backend_calculator_with_hessian("uma")
    return atoms


@pytest.mark.integration
class TestBackendEnergyForceSmoke:
    """Lightweight non-slow single-point smoke tests on auto device for GPU smoke CI."""

    @parametrize_backends(backends=["aimnet2", "mace", "orb", "pet", "uma"])
    def test_single_point_energy_and_forces_smoke(self, water_c2v: Atoms, backend: str) -> None:
        if not is_backend_available(backend):
            pytest.skip(f"{backend} backend not available")

        from famex.core.exceptions import DownloadError

        atoms = water_c2v.copy()
        if backend == "aimnet2":
            atoms.calc = famex.get_aimnet2_calculator(model_name="aimnet2", device=None)
        elif backend == "mace":
            atoms.calc = famex.get_mace_calculator(model_name="mace-omol-0", device=None)
        elif backend == "orb":
            atoms.calc = famex.get_orb_calculator(device=None)
        elif backend == "pet":
            atoms.calc = PETPotential(model_name="pet-mad-s", device=None)
        else:
            atoms.calc = famex.get_uma_calculator(model_name=DEFAULT_UMA_MODEL, device=None)

        try:
            energy = float(atoms.get_potential_energy())
            forces = np.asarray(atoms.get_forces(), dtype=float)
        except DownloadError as exc:
            pytest.skip(f"{backend} checkpoint download unavailable offline: {exc}")
        assert np.isfinite(energy)
        assert forces.shape == (3, 3)
        assert np.all(np.isfinite(forces))


@pytest.mark.integration
@pytest.mark.slow
class TestBackendHessianConsistency:
    """Unified tests for backend Hessian consistency across live MLIP backends."""

    @parametrize_backends(backends=["mace", "uma"])
    def test_backend_hessian_consistency(self, water_molecule, backend):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian(backend)

        hessian_analytical = atoms.calc.get_hessian(atoms)
        hc_tight = HessianCalculator(atoms, atoms.calc, delta=TIGHT_DELTA, verbose=0)
        hessian_fd_tight = hc_tight.calculate_numerical_hessian()

        assert hessian_analytical.shape == hessian_fd_tight.shape
        rtol, atol = UMA_MACE_HESSIAN_TOL
        np.testing.assert_allclose(hessian_analytical, hessian_fd_tight, rtol=rtol, atol=atol)

    @parametrize_backends(backends=["mace", "uma"])
    def test_backend_hessian_methane(self, methane_molecule, backend):
        atoms = methane_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian(backend)

        hessian_analytical = atoms.calc.get_hessian(atoms)
        hc = HessianCalculator(atoms, atoms.calc, delta=TIGHT_DELTA, method="central", verbose=0)
        hessian_fd = hc.calculate_numerical_hessian()

        assert hessian_analytical.shape == hessian_fd.shape
        rtol, atol = UMA_MACE_HESSIAN_TOL
        np.testing.assert_allclose(hessian_analytical, hessian_fd, rtol=rtol, atol=atol)

    @parametrize_backends(backends=["mace", "uma"])
    @pytest.mark.parametrize("method", ["central", "5point"], ids=["central", "5point"])
    def test_backend_fd_methods(self, water_molecule, backend, method):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian(backend)

        hessian_analytical = atoms.calc.get_hessian(atoms)
        delta = TIGHT_DELTA if method != "forward" else DEFAULT_DELTA
        hc = HessianCalculator(atoms, atoms.calc, delta=delta, method=method, verbose=0)
        hessian_fd = hc.calculate_numerical_hessian()

        rtol, atol = (
            FD_FORWARD_TOL
            if method == "forward"
            else (FD_CENTRAL_TOL if method == "central" else FD_5POINT_TOL)
        )
        assert hessian_analytical.shape == hessian_fd.shape
        np.testing.assert_allclose(hessian_analytical, hessian_fd, rtol=rtol, atol=atol)

    @parametrize_backends(backends=["mace", "uma"])
    def test_backend_hessian_frequency_consistency(self, water_molecule, backend):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian(backend)

        freq_analytical = FrequencyAnalysis(atoms, atoms.calc, delta=DEFAULT_DELTA, verbose=0)
        freq_analytical.calculate_hessian(method="direct")
        freq_analytical.diagonalize_hessian()
        freqs_analytical_vib = freq_analytical.get_frequencies()
        modes_analytical_vib = freq_analytical.get_normal_modes()

        freq_fd = FrequencyAnalysis(atoms, atoms.calc, delta=TIGHT_DELTA, verbose=0)
        freq_fd.calculate_hessian(method="finite_differences")
        freq_fd.diagonalize_hessian()
        freqs_fd_vib = freq_fd.get_frequencies()
        modes_fd_vib = freq_fd.get_normal_modes()

        order_a = np.argsort(freqs_analytical_vib)
        order_f = np.argsort(freqs_fd_vib)
        freqs_analytical_vib = freqs_analytical_vib[order_a]
        freqs_fd_vib = freqs_fd_vib[order_f]
        modes_analytical_vib = modes_analytical_vib[:, order_a]
        modes_fd_vib = modes_fd_vib[:, order_f]

        rtol, atol = UMA_MACE_FREQUENCY_TOL
        np.testing.assert_allclose(freqs_analytical_vib, freqs_fd_vib, rtol=rtol, atol=atol)

        for i in range(len(freqs_analytical_vib)):
            closest_idx = int(np.argmin(np.abs(freqs_fd_vib - freqs_analytical_vib[i])))
            mode_overlap = np.abs(np.dot(modes_analytical_vib[:, i], modes_fd_vib[:, closest_idx]))
            assert mode_overlap > 0.8

        n_imag_a = int(np.sum(freqs_analytical_vib < -IMAGINARY_MODE_THRESHOLD_CM))
        n_imag_f = int(np.sum(freqs_fd_vib < -IMAGINARY_MODE_THRESHOLD_CM))
        assert n_imag_a == n_imag_f


@pytest.mark.integration
@pytest.mark.slow
class TestUMAHessianMethodsAndReload:
    @pytest.mark.parametrize("symmetrize", [True, False], ids=["sym", "no_sym"])
    def test_uma_auto_hessian_reproducible_and_matches_fd(self, uma_water_with_hessian, symmetrize):
        atoms = uma_water_with_hessian
        hessian1 = atoms.calc.get_hessian(atoms, method="auto", symmetrize=symmetrize)
        hessian2 = atoms.calc.get_hessian(atoms, method="auto", symmetrize=symmetrize)

        np.testing.assert_allclose(
            hessian1,
            hessian2,
            rtol=FAIRCHEM_LOOP_REPRO_TOL[0],
            atol=FAIRCHEM_LOOP_REPRO_TOL[1],
        )

        hc = HessianCalculator(atoms, atoms.calc, delta=TIGHT_DELTA, method="central", verbose=0)
        hessian_fd = hc.calculate_numerical_hessian()
        np.testing.assert_allclose(
            hessian1,
            hessian_fd,
            rtol=UMA_MACE_HESSIAN_TOL[0],
            atol=UMA_MACE_HESSIAN_TOL[1],
        )

    def test_uma_rejects_removed_legacy_methods(self, uma_water_with_hessian):
        atoms = uma_water_with_hessian
        for method in ("vmap", "double_backward", "fairchem", "fairchem_loop"):
            with pytest.raises(ValueError, match="method='auto'"):
                atoms.calc.get_hessian(atoms, method=method)

    def test_uma_symmetrization_and_richardson(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian("uma")

        hessian_sym = atoms.calc.get_hessian(atoms, method="auto", symmetrize=True)
        hessian_no_sym = atoms.calc.get_hessian(atoms, method="auto", symmetrize=False)
        assert np.max(np.abs(hessian_sym - hessian_sym.T)) < HESSIAN_SYMMETRY_TOL
        assert np.max(np.abs(hessian_no_sym - hessian_no_sym.T)) < HESSIAN_NEAR_SYMMETRY_TOL

        hc_rich = HessianCalculator(
            atoms,
            atoms.calc,
            delta=LOOSE_DELTA,
            method="central",
            richardson=True,
            delta2=DEFAULT_DELTA,
            verbose=0,
        )
        hessian_rich = hc_rich.calculate_numerical_hessian()
        np.testing.assert_allclose(
            hessian_rich, hessian_sym, rtol=FD_CENTRAL_TOL[0], atol=FD_CENTRAL_TOL[1]
        )

    def test_frequency_analysis_methods_and_partial_indices(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian("uma")

        hessian_direct = FrequencyAnalysis(
            atoms, atoms.calc, delta=DEFAULT_DELTA, verbose=0
        ).calculate_hessian(method="direct")
        hessian_auto = FrequencyAnalysis(
            atoms, atoms.calc, delta=DEFAULT_DELTA, verbose=0
        ).calculate_hessian(method="auto")
        np.testing.assert_allclose(
            hessian_direct,
            hessian_auto,
            rtol=FAIRCHEM_LOOP_REPRO_TOL[0],
            atol=FAIRCHEM_LOOP_REPRO_TOL[1],
        )

        hessian_partial = HessianCalculator(
            atoms, atoms.calc, delta=TIGHT_DELTA, indices=[0, 1], verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(
            hessian_partial,
            hessian_direct[:6, :6],
            rtol=UMA_MACE_HESSIAN_TOL[0],
            atol=UMA_MACE_HESSIAN_TOL[1],
        )

    @requires_backend("uma")
    def test_water_hessian_after_reload_and_autoselect(self, water_molecule):
        atoms = water_molecule.copy()
        calc = get_uma_calculator(
            model_name=DEFAULT_UMA_MODEL,
            needs_hessian=False,
            device="cpu",
        )
        atoms.calc = calc
        assert calc.needs_hessian is False
        assert calc._hessian_capable is False

        hessian = calc.get_hessian(atoms)
        assert calc._hessian_capable is True
        assert hessian.shape == (9, 9)
        assert np.all(np.isfinite(hessian))
        assert float(np.max(np.abs(hessian - hessian.T))) < 1e-4

        auto_h = FrequencyAnalysis(atoms, calc, verbose=0).calculate_hessian(method="autoselect")
        assert auto_h.shape == (9, 9)
        assert float(np.max(np.abs(auto_h - auto_h.T))) < ADAPTIVE_HESSIAN_ASYMMETRY_TOL

    @requires_backend("uma")
    def test_bh28_ts_detects_imaginary_mode_with_uma(self):
        ts_path = (
            Path(__file__).resolve().parents[2]
            / "examples/bh28_benchmark/bh28_dataset/BHDIV_3_ts.xyz"
        )
        assert ts_path.exists(), "BH28 dataset missing from checkout"

        atoms = read(str(ts_path))
        atoms.calc = get_uma_calculator(model_name=DEFAULT_UMA_MODEL)
        freq = FrequencyAnalysis(atoms=atoms, calculator=atoms.calc, verbose=0)
        freq.calculate_hessian(method="auto")
        freq.diagonalize_hessian()
        result = freq.is_transition_state()

        assert result["n_imaginary_frequencies"] == 1
        assert result["is_transition_state"] is True
        assert min(result["imaginary_frequencies"]) < -IMAGINARY_MODE_THRESHOLD_CM

        vib = VibrationsData.from_2d(atoms, freq._hessian, indices=freq.indices)
        raw = vib.get_frequencies()
        assert np.any(np.imag(raw) != 0)
        assert np.any(normalize_frequencies_cm1(raw) < -IMAGINARY_MODE_THRESHOLD_CM)


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("pet")
class TestPETHessianIntegration:
    def test_water_analytical_hessian(self, water_molecule, famex_caplog):
        import logging

        atoms = water_molecule.copy()
        calc = PETPotential(model_name="pet-mad-s", device=None)
        atoms.calc = calc

        with famex_caplog.at_level(logging.WARNING, logger="famex.potentials"):
            hessian = calc.get_hessian(atoms)
        assert not any(
            "falling back to finite differences" in rec.message.lower()
            for rec in famex_caplog.records
        )
        assert hessian.shape == (3 * len(atoms), 3 * len(atoms))
        assert np.all(np.isfinite(hessian))
        hessian_fd = HessianCalculator(
            atoms, calc, delta=TIGHT_DELTA, verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(hessian, hessian_fd, rtol=5e-2, atol=1e-1)


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("orb")
class TestOrbHessianIntegration:
    def test_water_conservative_analytical_hessian(self, water_molecule, famex_caplog):
        import logging

        atoms = water_molecule.copy()
        calc = famex.get_orb_calculator(needs_hessian=True, device=None)
        atoms.calc = calc

        with famex_caplog.at_level(logging.WARNING, logger="famex.potentials"):
            hessian = calc.get_hessian(atoms)
        assert not any(
            "falling back to finite differences" in rec.message.lower()
            for rec in famex_caplog.records
        )
        assert hessian.shape == (3 * len(atoms), 3 * len(atoms))
        assert np.all(np.isfinite(hessian))
        hessian_fd = HessianCalculator(
            atoms, calc, delta=TIGHT_DELTA, verbose=0
        ).calculate_numerical_hessian()
        np.testing.assert_allclose(hessian, hessian_fd, rtol=5e-2, atol=1e-1)


@pytest.mark.integration
@requires_backend("tblite")
class TestTBLiteIntegration:
    def test_tblite_water_energy_forces_and_fd_hessian(self, water_c2v: Atoms) -> None:
        atoms = water_c2v.copy()
        calc = famex.get_tblite_calculator(model_name="GFN2-xTB")
        atoms.calc = calc
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=float)
        assert np.isfinite(energy)
        assert forces.shape == (3, 3)
        assert np.all(np.isfinite(forces))
        freq = famex.FrequencyAnalysis(atoms, calc, delta=0.005, verbose=0)
        freqs = freq.get_frequencies()
        assert len(freqs) == 3
        assert np.all(np.isfinite(freqs))
        assert float(np.max(freqs)) > 3000.0


@pytest.mark.integration
@pytest.mark.slow
def test_mace_packed_and_capacity_serial_paths_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real MACE: packed TorchSim forward matches serial within float32 tolerance."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    pytest.importorskip("mace")
    from famex.potentials import torchsim_batch as tsb
    from famex.potentials.mace_potential import MACEPotential

    atoms_a = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    atoms_b = atoms_a.copy()
    atoms_b.positions[1, 0] += 0.02
    for atoms in (atoms_a, atoms_b):
        atoms.info = {"charge": 0, "spin": 1}

    pot = MACEPotential(model_name="mace-off-small", device="cpu")
    pot.ensure_loaded()
    model = pot.get_torchsim_model()
    if model is None:
        pytest.skip("MaceModel unavailable in this environment")

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    packed = tsb.calculate_batch_via_torchsim(pot, [atoms_a.copy(), atoms_b.copy()])

    pot_serial = MACEPotential(model_name="mace-off-small", device="cpu")
    pot_serial.ensure_loaded()
    pot_serial._torchsim_model = model
    pot_serial._supports_batch_evaluation = True
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: False)
    serial = tsb.calculate_batch_via_torchsim(pot_serial, [atoms_a.copy(), atoms_b.copy()])

    atol = float(np.finfo(np.float32).eps) * 64
    for left, right in zip(packed, serial, strict=True):
        assert left["energy"] == pytest.approx(right["energy"], abs=atol, rel=0.0)
        np.testing.assert_allclose(left["forces"], right["forces"], atol=atol, rtol=0.0)


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("pyscf")
def test_pyscf_h2_energy_forces_and_analytical_hessian() -> None:
    from famex.potentials.pyscf_potential import PySCFPotential

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    calc = PySCFPotential(verbose=0, model_name="b3lyp/sto-3g", density_fit=False)
    assert has_calculator_property(calc, "hessian")
    energy = calc.get_potential_energy(atoms)
    forces = calc.get_forces(atoms)
    hessian = calc.get_hessian(atoms)
    assert np.isfinite(energy)
    assert forces.shape == (2, 3)
    assert np.linalg.norm(forces) > 0.0
    assert hessian.shape == (6, 6)
    assert np.all(np.isfinite(hessian))
    hessian_fd = HessianCalculator(
        atoms, calc, delta=0.002, verbose=0
    ).calculate_numerical_hessian()
    np.testing.assert_allclose(hessian, hessian_fd, rtol=1e-2, atol=2e-2)

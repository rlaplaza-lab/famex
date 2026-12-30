"""Gated live-checkpoint integration tests for MLIP analytical/FD Hessians and batch forwards."""

from __future__ import annotations

import logging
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
from famex.backends.registry import create_calculator
from tests.constants import (
    DEFAULT_DELTA,
    HESSIAN_SYMMETRY_TOL,
    LOOSE_DELTA,
    TIGHT_DELTA,
)
from tests.helpers import h2_atoms, requires_backend, water_c2v_atoms

UMA_MACE_HESSIAN_TOL = (0.001, 0.01)
UMA_MACE_FREQUENCY_TOL = (0.01, 5.0)
# Float32 autograd noise tolerance for PET / Orb analytical-vs-FD Hessian parity.
PET_ORB_HESSIAN_TOL = (5e-2, 1e-1)
FD_CENTRAL_TOL = (0.002, 0.02)
FD_5POINT_TOL = (0.001, 0.01)
FAIRCHEM_LOOP_REPRO_TOL = (1e-5, 1e-5)
HESSIAN_NEAR_SYMMETRY_TOL = 0.01
ADAPTIVE_HESSIAN_ASYMMETRY_TOL = 0.001


def get_backend_calculator_with_hessian(backend_name: str, model_name: str | None = None):
    """Get a live backend calculator (via FAMEX CalculatorCache) that supports analytical Hessians."""
    if not is_backend_available(backend_name):
        pytest.skip(f"{backend_name} backend not available")

    if backend_name == "mace":
        calc = create_calculator("mace", model_name=model_name or "mace-omol-0")
    elif backend_name == "uma":
        calc = create_calculator(
            "uma", model_name=model_name or DEFAULT_UMA_MODEL, needs_hessian=True
        )
    else:
        pytest.skip(f"Unknown backend: {backend_name}")

    calc.ensure_loaded()
    assert has_calculator_property(calc, "hessian"), (
        f"{backend_name} lost analytical Hessian support"
    )
    return calc


@pytest.fixture
def uma_water_with_hessian(water_molecule):
    atoms = water_molecule.copy()
    atoms.calc = get_backend_calculator_with_hessian("uma")
    return atoms


@pytest.mark.integration
class TestBackendEnergyForceSmoke:
    """Lightweight non-slow single-point smoke tests on auto device for GPU smoke CI."""

    @pytest.mark.parametrize("backend", ["aimnet2", "mace", "orb", "pet", "uma"])
    def test_single_point_energy_and_forces_smoke(self, water_c2v: Atoms, backend: str) -> None:
        if not is_backend_available(backend):
            pytest.skip(f"{backend} backend not available")

        atoms = water_c2v.copy()
        atoms.calc = create_calculator(backend, device=None)

        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=float)
        assert np.isfinite(energy)
        assert forces.shape == (3, 3)
        assert np.all(np.isfinite(forces))


@pytest.mark.integration
@pytest.mark.slow
class TestBackendHessianConsistency:
    """Unified tests for backend Hessian consistency across live MLIP backends."""

    @pytest.mark.parametrize("backend", ["mace", "uma"])
    @pytest.mark.parametrize(
        ("fixture_name", "fd_method", "tol"),
        [
            ("water_molecule", "central", UMA_MACE_HESSIAN_TOL),
            ("methane_molecule", "central", UMA_MACE_HESSIAN_TOL),
            ("water_molecule", "5point", FD_5POINT_TOL),
        ],
    )
    def test_backend_hessian_consistency(
        self, request: pytest.FixtureRequest, backend: str, fixture_name: str, fd_method: str, tol
    ):
        atoms = request.getfixturevalue(fixture_name).copy()
        atoms.calc = get_backend_calculator_with_hessian(backend)

        hessian_analytical = atoms.calc.get_hessian(atoms)
        hessian_fd = HessianCalculator(
            atoms, atoms.calc, delta=TIGHT_DELTA, method=fd_method, verbose=0
        ).calculate_numerical_hessian()

        assert hessian_analytical.shape == hessian_fd.shape
        np.testing.assert_allclose(hessian_analytical, hessian_fd, rtol=tol[0], atol=tol[1])

    @pytest.mark.parametrize("backend", ["mace", "uma"])
    def test_backend_hessian_frequency_consistency(self, water_molecule, backend):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian(backend)

        def _diag(method: str, delta: float) -> tuple[np.ndarray, np.ndarray]:
            fa = FrequencyAnalysis(atoms, atoms.calc, delta=delta, verbose=0)
            fa.calculate_hessian(method=method)
            fa.diagonalize_hessian()
            freqs, modes = fa.get_frequencies(), fa.get_normal_modes()
            order = np.argsort(freqs)
            return freqs[order], modes[:, order]

        freqs_a, modes_a = _diag("direct", DEFAULT_DELTA)
        freqs_f, modes_f = _diag("finite_differences", TIGHT_DELTA)

        rtol, atol = UMA_MACE_FREQUENCY_TOL
        np.testing.assert_allclose(freqs_a, freqs_f, rtol=rtol, atol=atol)
        for i, freq in enumerate(freqs_a):
            closest_idx = int(np.argmin(np.abs(freqs_f - freq)))
            assert np.abs(np.dot(modes_a[:, i], modes_f[:, closest_idx])) > 0.8
        assert int(np.sum(freqs_a < -IMAGINARY_MODE_THRESHOLD_CM)) == int(
            np.sum(freqs_f < -IMAGINARY_MODE_THRESHOLD_CM)
        )


@pytest.mark.integration
@pytest.mark.slow
class TestUMAHessianMethodsAndReload:
    @pytest.mark.parametrize("symmetrize", [True, False], ids=["sym", "no_sym"])
    def test_uma_auto_hessian_reproducible(self, uma_water_with_hessian, symmetrize):
        atoms = uma_water_with_hessian
        atoms.calc.reset()
        hessian1 = atoms.calc.get_hessian(atoms, symmetrize=symmetrize)
        atoms.calc.reset()
        hessian2 = atoms.calc.get_hessian(atoms, symmetrize=symmetrize)

        np.testing.assert_allclose(
            hessian1,
            hessian2,
            rtol=FAIRCHEM_LOOP_REPRO_TOL[0],
            atol=FAIRCHEM_LOOP_REPRO_TOL[1],
        )

    def test_uma_symmetrization_and_richardson(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.calc = get_backend_calculator_with_hessian("uma")

        hessian_sym = atoms.calc.get_hessian(atoms, symmetrize=True)
        hessian_no_sym = atoms.calc.get_hessian(atoms, symmetrize=False)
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
        calc = create_calculator(
            "uma",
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
        atoms.calc = create_calculator("uma", model_name=DEFAULT_UMA_MODEL)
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
@pytest.mark.parametrize(
    ("backend", "calc_kwargs"),
    [("pet", {}), ("orb", {"needs_hessian": True})],
    ids=["pet", "orb"],
)
def test_pet_and_orb_water_analytical_hessian(
    water_molecule: Atoms,
    caplog: pytest.LogCaptureFixture,
    backend: str,
    calc_kwargs: dict[str, object],
) -> None:
    if not is_backend_available(backend):
        pytest.skip(f"{backend} backend not available")

    atoms = water_molecule.copy()
    calc = create_calculator(backend, device=None, **calc_kwargs)
    atoms.calc = calc

    with caplog.at_level(logging.WARNING, logger="famex.potentials"):
        hessian = calc.get_hessian(atoms)
    assert not any(
        "falling back to finite differences" in rec.message.lower() for rec in caplog.records
    )
    assert hessian.shape == (3 * len(atoms), 3 * len(atoms))
    assert np.all(np.isfinite(hessian))
    hessian_fd = HessianCalculator(
        atoms, calc, delta=TIGHT_DELTA, verbose=0
    ).calculate_numerical_hessian()
    np.testing.assert_allclose(
        hessian, hessian_fd, rtol=PET_ORB_HESSIAN_TOL[0], atol=PET_ORB_HESSIAN_TOL[1]
    )


@pytest.mark.integration
@requires_backend("tblite")
class TestTBLiteIntegration:
    def test_tblite_water_energy_forces_and_fd_hessian(self, water_c2v: Atoms) -> None:
        atoms = water_c2v.copy()
        calc = create_calculator("tblite", model_name="GFN2-xTB")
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
    pytest.importorskip("torch_sim.models.mace")
    pytest.importorskip("mace")
    from famex.potentials import torchsim_batch as tsb
    from famex.potentials.mace_potential import MACEPotential

    atoms_a = water_c2v_atoms()
    atoms_b = atoms_a.copy()
    atoms_b.positions[1, 0] += 0.02
    for atoms in (atoms_a, atoms_b):
        atoms.info = {"charge": 0, "spin": 1}

    pot = MACEPotential(model_name="mace-off-small", device="cpu")
    pot.ensure_loaded()
    model = pot.get_torchsim_model()
    assert model is not None

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    packed = tsb.calculate_batch_via_torchsim(pot, [atoms_a.copy(), atoms_b.copy()])

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: False)
    serial = tsb.calculate_batch_via_torchsim(pot, [atoms_a.copy(), atoms_b.copy()])

    atol = float(np.finfo(np.float32).eps) * 64
    for left, right in zip(packed, serial, strict=True):
        assert left["energy"] == pytest.approx(right["energy"], abs=atol, rel=0.0)
        np.testing.assert_allclose(left["forces"], right["forces"], atol=atol, rtol=0.0)


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("pyscf")
def test_pyscf_h2_energy_forces_and_analytical_hessian() -> None:
    from famex.potentials.pyscf_potential import PySCFPotential

    atoms = h2_atoms()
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


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("pyscf")
def test_pyscf_h2o_absolute_frequencies_against_nist() -> None:
    """Anchor end-to-end vibrational frequencies to NIST H2O fundamentals (#64).

    NIST experimental fundamentals: (1594.7, 3657.1, 3755.9) cm^-1.
    Harmonic B3LYP/def2-SVP frequencies scaled by the standard 0.961 factor match
    NIST fundamentals within ~2.5%, catching any systematic cm^-1 unit/scale error.
    """
    from ase.optimize import BFGS

    from famex.potentials.pyscf_potential import PySCFPotential

    atoms = water_c2v_atoms()
    calc = PySCFPotential(verbose=0, model_name="b3lyp/def2-svp", density_fit=True)
    atoms.calc = calc
    BFGS(atoms, logfile=None).run(fmax=1e-4, steps=50)

    fa = FrequencyAnalysis(atoms, calc, verbose=0)
    fa.calculate_hessian(method="direct")
    fa.diagonalize_hessian()
    freqs = np.sort(fa.get_frequencies())
    assert len(freqs) == 3 and np.all(freqs > 1000.0)

    nist_fundamentals_cm1 = np.array([1594.7, 3657.1, 3755.9])
    # B3LYP/def2-SVP harmonic scale factor (~0.961) accounts for anharmonicity + basis set.
    scaled_freqs = freqs * 0.961
    np.testing.assert_allclose(scaled_freqs, nist_fundamentals_cm1, rtol=0.03, atol=15.0)

"""Unit tests for TorchSim-style batching call sites (CPU-only, no GPU)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.analysis.symmetry_fd import (
    build_symmetry_displacement_set,
    unique_displaced_atoms,
    unique_displacement_count,
)
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
from famex.strategies.neb_optimizer import NEBOptimizer, _FIREBandStepper
from famex.strategies.utils import StrategyUtils


def _harmonic_energy_forces(atoms: Atoms) -> tuple[float, np.ndarray]:
    """Shared analytic well used by both packed and serial fake paths."""
    centered = atoms.positions - np.mean(atoms.positions, axis=0, keepdims=True)
    forces = -0.1 * centered
    energy = 0.05 * float(np.sum(atoms.positions**2))
    return energy, np.asarray(forces, dtype=np.float64)


class CountingBatchCalculator(Calculator):
    """Fake calculator whose ``calculate_batch`` is one packed call."""

    implemented_properties = ["energy", "forces"]

    def __init__(self) -> None:
        super().__init__()
        self.batch_calls = 0
        self.single_calls = 0
        self.supports_batch_evaluation = True

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = all_changes,
    ) -> None:
        del properties, system_changes
        self.single_calls += 1
        if atoms is None:
            raise ValueError("atoms required")
        self.atoms = atoms
        energy, forces = _harmonic_energy_forces(atoms)
        self.results = {"energy": energy, "forces": forces}

    def calculate_batch(
        self,
        atoms_list: list[Atoms],
        properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        del properties
        self.batch_calls += 1
        results = [
            {"energy": e, "forces": f}
            for e, f in (_harmonic_energy_forces(atoms) for atoms in atoms_list)
        ]
        self.atoms = None
        self.results = {}
        return results


def _h2_band(n_images: int = 5) -> list[Atoms]:
    images: list[Atoms] = []
    calc = CountingBatchCalculator()
    for i in range(n_images):
        bond = 0.74 + 0.05 * i
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [bond, 0.0, 0.0]])
        atoms.calc = calc
        images.append(atoms)
    return images


def test_neb_issues_one_batch_per_fire_iteration() -> None:
    images = _h2_band(5)
    calc = images[0].calc
    assert isinstance(calc, CountingBatchCalculator)

    # Tiny fmax so FIRE cannot converge immediately; steps caps the iterations
    # (3 step evaluations + 1 post-final-step convergence check).
    opt = NEBOptimizer(images, fmax=1e-12, steps=3, spring_constant=1.0)
    opt.optimize()

    assert calc.batch_calls == 4
    assert calc.single_calls == 0


def test_fire_caps_per_atom_displacement() -> None:
    fire = _FIREBandStepper(maxstep=0.2, dt=1.0)
    # Large forces → large proposed step before the cap.
    positions = np.zeros(18)  # 6 atoms
    forces = np.ones(18) * 10.0
    new_positions = fire.step(positions, forces).reshape(-1, 3)
    displacements = new_positions  # started at origin
    max_atom = float(np.max(np.linalg.norm(displacements, axis=1)))
    assert max_atom <= 0.2 + 1e-12


def test_gsm_perpendicular_one_batch_per_descent_iteration() -> None:
    images = _h2_band(5)
    calc = images[0].calc
    assert isinstance(calc, CountingBatchCalculator)

    strategy = MultiStructureGrowingStringStrategy(explorer=None)
    strategy.images = images
    strategy.left_string = images[:3]
    strategy.right_string = images[3:][::-1]
    strategy.supports_batch = True

    before = calc.batch_calls
    # Tiny fmax keeps free nodes active for all micro-steps.
    strategy.optimize_perpendicular(fmax=1e-12, max_steps=4)
    # Seed eval + 4 descent batches + final full-band eval.
    assert calc.batch_calls - before == 6
    assert calc.single_calls == 0


def test_strategy_utils_serial_fallback_when_batch_raises() -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    calc = CountingBatchCalculator()
    atoms.calc = calc

    class RaisingBatch(CountingBatchCalculator):
        def calculate_batch(self, atoms_list, properties=None):
            raise RuntimeError("batch boom")

    raising = RaisingBatch()
    atoms.calc = raising
    energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
        [atoms],
        raising,
        True,
    )
    assert batch_ok is False
    assert len(energies) == 1
    assert len(forces_list) == 1
    assert raising.single_calls == 1


def test_supports_batch_false_uses_serial() -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    calc = CountingBatchCalculator()
    calc.supports_batch_evaluation = False
    atoms.calc = calc
    _energies, _forces, batch_ok = StrategyUtils.calculate_batch_energies_forces(
        [atoms],
        calc,
        False,
    )
    assert batch_ok is False
    assert calc.batch_calls == 0
    assert calc.single_calls == 1


@pytest.fixture
def water_c2v() -> Atoms:
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ],
    )


def test_symmetry_wrapper_projects_batch_forces(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])

    class AsymmetricBatch(CountingBatchCalculator):
        def calculate_batch(self, atoms_list, properties=None):
            self.batch_calls += 1
            out = []
            for _atoms in atoms_list:
                forces = np.array(
                    [[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]],
                    dtype=np.float64,
                )
                out.append({"energy": 0.0, "forces": forces})
            self.atoms = None
            self.results = {}
            return out

    wrapped = SymmetryCalculatorWrapper(AsymmetricBatch(), sym)
    assert wrapped.supports_batch_evaluation is True
    results = wrapped.calculate_batch([water_c2v], properties=["energy", "forces"])
    forces = np.asarray(results[0]["forces"])
    assert abs(float(forces[1, 0] + forces[2, 0])) < 1e-8


def test_symmetry_reduced_fd_uses_unique_displacements(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    assert sym.should_project

    class CountingForces(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self.n_force_evals = 0
            self.supports_batch_evaluation = True

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            self.n_force_evals += 1
            assert atoms is not None
            self.results = {
                "energy": 0.0,
                "forces": -0.01 * atoms.positions,
            }

        def calculate_batch(self, atoms_list, properties=None):
            results = []
            for atoms in atoms_list:
                self.n_force_evals += 1
                results.append(
                    {
                        "energy": 0.0,
                        "forces": -0.01 * np.asarray(atoms.positions, dtype=float),
                    }
                )
            return results

    calc = CountingForces()
    water_c2v.calc = calc
    # Attach MolecularSymmetry through the wrapper so FD helpers find it.
    wrapped = SymmetryCalculatorWrapper(calc, sym)
    water_c2v.calc = wrapped

    displacement_set = build_symmetry_displacement_set(
        water_c2v,
        delta=1e-3,
        molecular_symmetry=sym,
    )
    assert displacement_set is not None
    n_unique = unique_displacement_count(displacement_set)
    assert n_unique < 3 * len(water_c2v)
    assert n_unique * 2 < 6 * len(water_c2v)

    plus_atoms, minus_atoms = unique_displaced_atoms(water_c2v, displacement_set)
    assert len(plus_atoms) == n_unique

    # Serial symmetry-reduced path via HessianCalculator
    calc.n_force_evals = 0
    hess_calc = HessianCalculator(
        water_c2v,
        wrapped,
        delta=1e-3,
        method="central",
        richardson=False,
        adaptive_delta=False,
        verbose=0,
    )
    # Inject symmetry by calculator wrapper already present.
    hessian = hess_calc.calculate_numerical_hessian()
    assert hessian.shape == (9, 9)
    assert calc.n_force_evals == 2 * n_unique

    # Batch FD path should also use unique displacements.
    calc.n_force_evals = 0
    freq = FrequencyAnalysis(atoms=water_c2v, calculator=wrapped, verbose=0, delta=1e-3)
    batch_hessian = freq._calculate_hessian_batch()
    assert batch_hessian.shape == (9, 9)
    assert calc.n_force_evals == 2 * n_unique
    np.testing.assert_allclose(hessian, batch_hessian, atol=1e-8)


def test_uma_dftd3_disables_batch_flag() -> None:
    """UMA with DFT-D3 must not advertise TorchSim batch evaluation."""
    pytest.importorskip("fairchem")
    from famex.potentials.uma_potential import UMAPotential

    pot = UMAPotential(dftd3_functional="pbe")
    assert pot.supports_batch_evaluation is False
    assert pot.get_torchsim_model() is None


class _DeterministicTorchSimModel:
    """Minimal TorchSim-like model with the same analytic well as serial calculate."""

    def __init__(self) -> None:
        import torch

        self.device = torch.device("cpu")
        self.dtype = torch.float64

    def __call__(self, state: Any) -> dict[str, Any]:
        import torch

        energies: list[Any] = []
        forces = torch.zeros_like(state.positions)
        for system_i in range(int(state.n_systems)):
            mask = state.system_idx == system_i
            pos = state.positions[mask]
            energies.append(0.05 * (pos**2).sum())
            centered = pos - pos.mean(dim=0, keepdim=True)
            forces[mask] = -0.1 * centered
        return {"energy": torch.stack(energies), "forces": forces}


class _CapacityAwarePotential(CountingBatchCalculator):
    """Potential that exposes a deterministic TorchSim model and matching serial path."""

    def __init__(self) -> None:
        super().__init__()
        self._model = _DeterministicTorchSimModel()

    def get_torchsim_model(self) -> Any:
        return self._model


def _compare_batch_results(
    packed: list[dict[str, Any]],
    serial: list[dict[str, Any]],
    *,
    atol: float = 1e-12,
) -> None:
    assert len(packed) == len(serial)
    for left, right in zip(packed, serial, strict=True):
        assert left["energy"] == pytest.approx(right["energy"], abs=atol, rel=0.0)
        np.testing.assert_allclose(left["forces"], right["forces"], atol=atol, rtol=0.0)


def _ensure_sim_state_builder(monkeypatch: pytest.MonkeyPatch, tsb: Any) -> None:
    """Provide a minimal pure-PyTorch SimState stub when optional torch_sim is absent."""
    if tsb.try_import_torch_sim() is not None:
        return
    from types import SimpleNamespace

    import torch

    def _stub_atoms_to_sim_state(atoms_list: list[Atoms], device: Any, dtype: Any) -> Any:
        positions = torch.cat(
            [torch.as_tensor(a.get_positions(), device=device, dtype=dtype) for a in atoms_list],
            dim=0,
        )
        system_idx = torch.cat(
            [
                torch.full((len(a),), idx, device=device, dtype=torch.int64)
                for idx, a in enumerate(atoms_list)
            ],
            dim=0,
        )
        return SimpleNamespace(
            positions=positions,
            system_idx=system_idx,
            n_systems=len(atoms_list),
            device=device,
        )

    monkeypatch.setattr(tsb, "atoms_to_sim_state", _stub_atoms_to_sim_state)


def test_capacity_gate_packed_and_serial_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packed (capacity OK) and serial (capacity miss) paths agree tightly."""
    pytest.importorskip("torch")
    from famex.potentials import torchsim_batch as tsb

    _ensure_sim_state_builder(monkeypatch, tsb)

    atoms_list = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74 + 0.02 * i, 0.0, 0.0]]) for i in range(3)
    ]
    pot_packed = _CapacityAwarePotential()
    pot_serial = _CapacityAwarePotential()
    for atoms in atoms_list:
        atoms.info = {"charge": 0, "spin": 1}

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    packed = tsb.calculate_batch_via_torchsim(pot_packed, [a.copy() for a in atoms_list])
    assert pot_packed.single_calls == 0

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: False)
    serial = tsb.calculate_batch_via_torchsim(pot_serial, [a.copy() for a in atoms_list])
    assert pot_serial.single_calls == 3

    _compare_batch_results(packed, serial, atol=1e-12)
    # Also match the closed-form reference.
    for atoms, result in zip(atoms_list, packed, strict=True):
        energy, forces = _harmonic_energy_forces(atoms)
        assert result["energy"] == pytest.approx(energy, abs=1e-12)
        np.testing.assert_allclose(result["forces"], forces, atol=1e-12, rtol=0.0)


def test_capacity_oom_falls_back_to_serial_matching_packed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OOM fallback serial path matches a successful packed forward."""
    pytest.importorskip("torch")
    from famex.potentials import torchsim_batch as tsb

    _ensure_sim_state_builder(monkeypatch, tsb)

    atoms_list = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.80, 0.1, 0.0]]),
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.90, -0.1, 0.0]]),
    ]
    for atoms in atoms_list:
        atoms.info = {"charge": 0, "spin": 1}

    pot_packed = _CapacityAwarePotential()
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    packed = tsb.calculate_batch_via_torchsim(pot_packed, [a.copy() for a in atoms_list])

    pot_oom = _CapacityAwarePotential()
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)

    def _boom(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(tsb, "forward_energies_forces", _boom)
    serial = tsb.calculate_batch_via_torchsim(pot_oom, [a.copy() for a in atoms_list])
    assert pot_oom.single_calls == 2
    _compare_batch_results(packed, serial, atol=1e-12)


def test_neb_batch_and_serial_force_paths_match() -> None:
    """NEB's first band evaluation agrees for batch vs forced-serial calculators."""
    images_batch = _h2_band(4)
    calc_batch = images_batch[0].calc
    assert isinstance(calc_batch, CountingBatchCalculator)

    images_serial = []
    calc_serial = CountingBatchCalculator()
    calc_serial.supports_batch_evaluation = False
    for atoms in images_batch:
        copy = atoms.copy()
        copy.calc = calc_serial
        images_serial.append(copy)

    e_batch, f_batch, ok_batch = StrategyUtils.calculate_batch_energies_forces(
        images_batch, calc_batch, True
    )
    e_serial, f_serial, ok_serial = StrategyUtils.calculate_batch_energies_forces(
        images_serial, calc_serial, False
    )
    assert ok_batch is True
    assert ok_serial is False
    assert calc_batch.batch_calls == 1
    assert calc_batch.single_calls == 0
    assert calc_serial.batch_calls == 0
    assert calc_serial.single_calls == 4
    assert e_batch == pytest.approx(e_serial, abs=1e-12, rel=0.0)
    for fb, fs in zip(f_batch, f_serial, strict=True):
        np.testing.assert_allclose(fb, fs, atol=1e-12, rtol=0.0)


@pytest.mark.integration
def test_mace_packed_and_capacity_serial_paths_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    # Capacity OK → packed TorchSim path.
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    packed = tsb.calculate_batch_via_torchsim(pot, [atoms_a.copy(), atoms_b.copy()])

    # Capacity miss → serial ASE calculate path (same loaded model).
    pot_serial = MACEPotential(model_name="mace-off-small", device="cpu")
    pot_serial.ensure_loaded()
    pot_serial._torchsim_model = model
    pot_serial._supports_batch_evaluation = True
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: False)
    serial = tsb.calculate_batch_via_torchsim(pot_serial, [atoms_a.copy(), atoms_b.copy()])

    # Float32 tolerance as required by the batching brief.
    atol = float(np.finfo(np.float32).eps) * 64
    for left, right in zip(packed, serial, strict=True):
        assert left["energy"] == pytest.approx(right["energy"], abs=atol, rel=0.0)
        np.testing.assert_allclose(left["forces"], right["forces"], atol=atol, rtol=0.0)

    # Also match a direct serial calculate on the same geometries.
    for atoms, result in zip((atoms_a, atoms_b), packed, strict=True):
        pot.calculate(atoms.copy())
        assert result["energy"] == pytest.approx(float(pot.results["energy"]), abs=atol)
        np.testing.assert_allclose(
            result["forces"],
            pot.results["forces"],
            atol=atol,
            rtol=0.0,
        )


def test_torchsim_convergence_uses_euclidean_l2_norm() -> None:
    """_max_atomic_force_convergence_fn must match ASE Euclidean per-atom fmax."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from famex.potentials.torchsim_batch import _max_atomic_force_convergence_fn

    # Force vector [0.04, 0.04, 0.04] has L_inf=0.04 < 0.05 but L2=0.0693 >= 0.05
    state = SimpleNamespace(
        forces=torch.tensor(
            [[0.04, 0.04, 0.04], [0.01, 0.01, 0.01]],
            dtype=torch.float64,
        ),
        system_idx=torch.tensor([0, 1], dtype=torch.int64),
        n_systems=2,
        device=torch.device("cpu"),
    )
    conv_fn = _max_atomic_force_convergence_fn(0.05)
    flags = conv_fn(state).tolist()
    assert flags == [False, True]


def test_try_optimize_independent_lbfgs_skips_constrained_and_prepares_atoms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ase.constraints import FixAtoms

    from famex.potentials import torchsim_batch as tsb

    prepared: list[int] = []

    class _PrepCalc:
        def get_torchsim_model(self) -> object:
            return object()

        def _prepare_batch_atoms(self, atoms_list: list[Atoms]) -> None:
            prepared.append(len(atoms_list))

    atoms_constrained = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    atoms_constrained.set_constraint(FixAtoms(indices=[0]))
    assert (
        tsb.try_optimize_independent_lbfgs(_PrepCalc(), [atoms_constrained], fmax=0.05, max_steps=5)
        is None
    )
    assert prepared == []

    atoms_free = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    monkeypatch.setattr(
        tsb,
        "optimize_independent_lbfgs",
        lambda _model, al, **_kw: (al, [True], [0]),
    )
    res = tsb.try_optimize_independent_lbfgs(_PrepCalc(), [atoms_free], fmax=0.05, max_steps=5)
    assert res is not None
    assert prepared == [1]


def test_split_forces_by_system_contiguous_empty_and_out_of_order() -> None:
    from famex.potentials.torchsim_batch import _split_forces_by_system

    forces = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    # System 1 has 0 atoms; indices are out of order
    idx = np.array([2, 0, 0], dtype=np.int64)
    parts = _split_forces_by_system(forces, idx, 3)
    assert len(parts) == 3
    np.testing.assert_array_equal(parts[0], np.array([[4, 5, 6], [7, 8, 9]]))
    assert parts[1].shape == (0, 3)
    np.testing.assert_array_equal(parts[2], np.array([[1, 2, 3]]))


def test_calculate_batch_via_torchsim_falls_back_for_unsupported_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from famex.potentials import torchsim_batch as tsb

    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    pot = _CapacityAwarePotential()
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    results = tsb.calculate_batch_via_torchsim(pot, [atoms], properties=["energy", "hessian"])
    assert len(results) == 1
    assert pot.single_calls == 1


def test_try_optimize_independent_lbfgs_skips_active_symmetry_wrapper(
    water_c2v: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from famex.potentials import torchsim_batch as tsb

    sym_active = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    assert sym_active.should_project

    class _ModelCalc(CountingBatchCalculator):
        def get_torchsim_model(self) -> object:
            return object()

    wrapped_active = SymmetryCalculatorWrapper(_ModelCalc(), sym_active)
    assert (
        tsb.try_optimize_independent_lbfgs(wrapped_active, [water_c2v], fmax=0.05, max_steps=5)
        is None
    )

    sym_off = MolecularSymmetry(MolecularSymmetryPolicy(enabled=False), atoms_list=[water_c2v])
    assert not sym_off.should_project
    wrapped_off = SymmetryCalculatorWrapper(_ModelCalc(), sym_off)
    monkeypatch.setattr(
        tsb,
        "optimize_independent_lbfgs",
        lambda _model, al, **_kw: (al, [True], [1]),
    )
    res = tsb.try_optimize_independent_lbfgs(wrapped_off, [water_c2v], fmax=0.05, max_steps=5)
    assert res is not None


def test_optimize_independent_lbfgs_handles_0d_step_tensor_and_ndarray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from famex.potentials import torchsim_batch as tsb

    atoms_list = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.80, 0.0, 0.0]]),
    ]
    for step_value in (torch.tensor(7), np.array(4)):
        fake_state = SimpleNamespace(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [0.0, 0.0, 0.0], [0.80, 0.0, 0.0]],
                dtype=torch.float64,
            ),
            system_idx=torch.tensor([0, 0, 1, 1], dtype=torch.int64),
            forces=torch.zeros((4, 3), dtype=torch.float64),
            n_systems=2,
            device=torch.device("cpu"),
            step=step_value,
        )
        fake_ts = SimpleNamespace(
            Optimizer=SimpleNamespace(lbfgs="lbfgs"),
            optimize=lambda *_a, _s=fake_state, **_k: _s,
        )
        monkeypatch.setattr(tsb, "try_import_torch_sim", lambda _ts=fake_ts: _ts)
        monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
        monkeypatch.setattr(tsb, "atoms_to_sim_state", lambda *_a, _s=fake_state, **_k: _s)

        opt_atoms, converged, steps = tsb.optimize_independent_lbfgs(
            _DeterministicTorchSimModel(),
            atoms_list,
            fmax=0.05,
            max_steps=10,
        )
        assert len(opt_atoms) == 2
        assert converged == [True, True]
        assert steps == [int(step_value.item()), int(step_value.item())]


def test_batch_paths_clear_results_atoms_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from famex.potentials import torchsim_batch as tsb

    _ensure_sim_state_builder(monkeypatch, tsb)

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    pot = _CapacityAwarePotential()
    pot._results_atoms_copy = atoms.copy()

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    tsb.calculate_batch_via_torchsim(pot, [atoms])
    assert pot._results_atoms_copy is None

    pot._results_atoms_copy = atoms.copy()
    tsb.serial_calculate_batch(pot, [atoms])
    assert pot._results_atoms_copy is None

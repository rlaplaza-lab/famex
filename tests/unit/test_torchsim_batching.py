"""Unit tests for TorchSim-style batching call sites (CPU-only, no GPU)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.constraints import FixAtoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.symmetry import (
    MolecularSymmetry,
    MolecularSymmetryPolicy,
    build_symmetry_displacement_set,
)
from famex.constraints.constraints import HarmonicAngleASEConstraint, HarmonicBondASEConstraint
from famex.core.exceptions import ConfigurationError
from famex.io.path_manager import PathManager
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.optimizers.batched_opt import BatchedMLIPEvaluator, relax_batch_unrestrained
from famex.potentials import torchsim_batch as tsb
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
from famex.strategies.neb import NEBOptimizer
from tests.helpers import (
    ConstantForceCalculator,
    CountingBatchCalculator,
    h2_atoms,
    water_simple_atoms,
)

_harmonic_energy_forces = CountingBatchCalculator._eval


def _h2_band(n_images: int = 5) -> list[Atoms]:
    calc = CountingBatchCalculator()
    images = [h2_atoms(0.74 + 0.05 * i) for i in range(n_images)]
    for atoms in images:
        atoms.calc = calc
    return images


def _make_fake_torchsim(*, optimize_state: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        Optimizer=SimpleNamespace(lbfgs="lbfgs"),
        io=SimpleNamespace(
            atoms_to_state=lambda atoms, **_kw: SimpleNamespace(n_systems=len(atoms))
        ),
        optimize=lambda *_a, **_k: optimize_state,
        typing=SimpleNamespace(SystemExtras=SimpleNamespace(CHARGE="charge", SPIN="spin")),
    )


class _DeterministicTorchSimModel:
    """Minimal pure-NumPy TorchSim-like model matching CountingBatchCalculator._eval."""

    def __init__(self) -> None:
        self.device, self.dtype = "cpu", np.float64

    def __call__(self, state: Any) -> dict[str, Any]:
        positions = np.asarray(state.positions, dtype=np.float64)
        system_idx = np.asarray(state.system_idx, dtype=np.int64)
        energies: list[float] = []
        forces = np.zeros_like(positions)
        for system_i in range(int(state.n_systems)):
            mask = system_idx == system_i
            pos = positions[mask]
            energies.append(float(0.05 * np.sum(pos**2)))
            forces[mask] = -0.1 * (pos - pos.mean(axis=0, keepdims=True))
        return {"energy": np.asarray(energies, dtype=np.float64), "forces": forces}


class _CapacityAwarePotential(CountingBatchCalculator):
    def __init__(self) -> None:
        super().__init__()
        self._model = _DeterministicTorchSimModel()

    def get_torchsim_model(self) -> Any:
        return self._model


def _compare_batch_results(
    packed: list[dict[str, Any]], serial: list[dict[str, Any]], *, atol: float = 1e-12
) -> None:
    assert len(packed) == len(serial)
    for left, right in zip(packed, serial, strict=True):
        assert left["energy"] == pytest.approx(right["energy"], abs=atol, rel=0.0)
        np.testing.assert_allclose(left["forces"], right["forces"], atol=atol, rtol=0.0)


def _patch_torchsim(
    monkeypatch: pytest.MonkeyPatch, module: Any = None, *, available: bool | None = None
) -> None:
    if module is not None:
        orig_get = tsb.deps.get
        monkeypatch.setattr(
            tsb.deps, "get", lambda name: module if name == "torch_sim" else orig_get(name)
        )
    if available is not None:
        orig_has = tsb.deps.has
        monkeypatch.setattr(
            tsb.deps, "has", lambda name: available if name == "torch_sim" else orig_has(name)
        )


def _ensure_sim_state_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    def _stub(atoms_list: list[Atoms], device: Any = None, dtype: Any = None, **_kw: Any) -> Any:
        positions = np.concatenate(
            [np.asarray(a.get_positions(), dtype=np.float64) for a in atoms_list],
            axis=0,
        )
        system_idx = np.concatenate(
            [np.full((len(a),), i, dtype=np.int64) for i, a in enumerate(atoms_list)],
            axis=0,
        )
        return SimpleNamespace(
            positions=positions, system_idx=system_idx, n_systems=len(atoms_list), device=device
        )

    monkeypatch.setattr(tsb, "atoms_to_sim_state", _stub)


def test_neb_and_gsm_issue_one_batch_per_iteration() -> None:
    neb_images = _h2_band(5)
    neb_calc = neb_images[0].calc
    assert isinstance(neb_calc, CountingBatchCalculator)
    NEBOptimizer(neb_images, fmax=1e-12, steps=3, spring_constant=1.0).optimize()
    assert neb_calc.batch_calls == 4
    assert neb_calc.single_calls == 0

    gsm_images = _h2_band(5)
    gsm_calc = gsm_images[0].calc
    assert isinstance(gsm_calc, CountingBatchCalculator)
    strategy = MultiStructureGrowingStringStrategy(explorer=None)
    strategy.images, strategy.left_string, strategy.right_string = (
        gsm_images,
        gsm_images[:3],
        gsm_images[3:][::-1],
    )
    strategy.supports_batch = True
    strategy.optimize_perpendicular(fmax=1e-12, max_steps=4)
    assert gsm_calc.batch_calls == 5
    assert gsm_calc.single_calls == 0


def test_symmetry_wrapper_projection_and_reduced_fd(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    assert sym.should_project

    asym_calc = CountingBatchCalculator()
    asym_f = np.array([[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]])
    asym_calc.calculate_batch = lambda atoms_list, properties=None: [  # type: ignore[method-assign]
        {"energy": 0.0, "forces": asym_f.copy()} for _ in atoms_list
    ]
    wrapped_asym = SymmetryCalculatorWrapper(asym_calc, sym)
    assert wrapped_asym.supports_batch_evaluation is True
    forces = np.asarray(wrapped_asym.calculate_batch([water_c2v])[0]["forces"])
    assert abs(float(forces[1, 0] + forces[2, 0])) < 1e-8

    calc = CountingBatchCalculator()
    wrapped = SymmetryCalculatorWrapper(calc, sym)
    water_c2v.calc = wrapped

    displacement_set = build_symmetry_displacement_set(
        water_c2v, delta=1e-3, molecular_symmetry=sym
    )
    assert displacement_set is not None
    n_unique = int(displacement_set.n)
    assert n_unique < 3 * len(water_c2v)
    assert len(displacement_set.plus) == n_unique
    assert len(displacement_set.minus) == n_unique

    hessian = HessianCalculator(
        water_c2v,
        wrapped,
        delta=1e-3,
        method="central",
        richardson=False,
        adaptive_delta=False,
        verbose=0,
    ).calculate_numerical_hessian()
    assert hessian.shape == (9, 9)
    assert calc.eval_count == 2 * n_unique

    calc.eval_count = 0
    batch_hessian = FrequencyAnalysis(
        atoms=water_c2v, calculator=wrapped, verbose=0, delta=1e-3
    ).calculate_hessian(method="batch")
    assert batch_hessian is not None
    assert batch_hessian.shape == (9, 9)
    assert calc.eval_count == 2 * n_unique
    np.testing.assert_allclose(hessian, batch_hessian, atol=1e-8)


def test_capacity_gate_oom_fallback_and_state_clearing(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_sim_state_builder(monkeypatch)

    atoms_list = [h2_atoms(0.74 + 0.02 * i) for i in range(3)]
    for atoms in atoms_list:
        atoms.info = {"charge": 0, "spin": 1}

    pot_packed = _CapacityAwarePotential()
    pot_packed.atoms = atoms_list[0].copy()
    pot_packed.results = {"energy": -99.0}
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    packed = tsb.calculate_batch_via_torchsim(pot_packed, [a.copy() for a in atoms_list])
    assert pot_packed.single_calls == 0
    assert pot_packed.atoms is None
    assert pot_packed.results == {}

    pot_serial = _CapacityAwarePotential()
    pot_serial.atoms = atoms_list[0].copy()
    pot_serial.results = {"energy": -99.0}
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: False)
    serial = tsb.calculate_batch_via_torchsim(pot_serial, [a.copy() for a in atoms_list])
    assert pot_serial.single_calls == 3
    assert pot_serial.atoms is None
    assert pot_serial.results == {}

    _compare_batch_results(packed, serial)
    for atoms, result in zip(atoms_list, packed, strict=True):
        energy, forces = _harmonic_energy_forces(atoms)
        assert result["energy"] == pytest.approx(energy, abs=1e-12)
        np.testing.assert_allclose(result["forces"], forces, atol=1e-12, rtol=0.0)

    pot_oom = _CapacityAwarePotential()
    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    monkeypatch.setattr(
        tsb,
        "forward_energies_forces",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    serial_oom = tsb.calculate_batch_via_torchsim(pot_oom, [a.copy() for a in atoms_list])
    assert pot_oom.single_calls == 3
    _compare_batch_results(packed, serial_oom)


def test_heterogeneous_batch_torchsim(
    monkeypatch: pytest.MonkeyPatch, methane_molecule: Atoms
) -> None:
    _ensure_sim_state_builder(monkeypatch)
    het_atoms = [h2_atoms(0.74), water_simple_atoms(), methane_molecule.copy(), h2_atoms(0.85)]
    for a in het_atoms:
        a.info = {"charge": 0, "spin": 1}

    ts_results = tsb.forward_energies_forces(_DeterministicTorchSimModel(), het_atoms)
    assert len(ts_results) == len(het_atoms)
    for atoms, res in zip(het_atoms, ts_results, strict=True):
        e_exp, f_exp = _harmonic_energy_forces(atoms)
        assert res["energy"] == pytest.approx(e_exp, abs=1e-12)
        assert res["forces"].shape == (len(atoms), 3)
        np.testing.assert_allclose(res["forces"], f_exp, atol=1e-12, rtol=0.0)


def test_fire_step_batch_matches_ase_fire_unclipped_and_clips_per_atom() -> None:
    from ase.optimize import FIRE

    from famex.optimizers.batched_opt import fire_step_batch
    from famex.optimizers.constants import FIRE_DEFAULTS
    from famex.potentials.mock_potential import MockCalculator

    atoms = h2_atoms(1.05)
    atoms.calc = MockCalculator()
    ase_opt = FIRE(atoms, dt=0.05, maxstep=0.5, dtmax=0.5, logfile=None)

    fire_kw: dict[str, Any] = {
        "max_step": 0.5,
        "dtmax": 0.5,
        "dtmin": 1e-4,
        "nmin": int(FIRE_DEFAULTS["nmin"]),
        "finc": float(FIRE_DEFAULTS["finc"]),
        "fdec": float(FIRE_DEFAULTS["fdec"]),
        "astart": float(FIRE_DEFAULTS["astart"]),
        "fa": float(FIRE_DEFAULTS["fa"]),
        "atom_ndim": 3,
    }
    coords = atoms.get_positions().reshape(1, -1).copy()
    v_cur, v_init = np.zeros_like(coords), np.zeros(1, dtype=bool)
    dt_cur = np.array([0.05], dtype=float)
    alpha_cur = np.array([fire_kw["astart"]], dtype=float)
    npos_cur = np.zeros(1, dtype=int)
    for _ in range(5):
        forces = atoms.get_forces().copy()
        ase_opt.step()
        v_cur, dr = fire_step_batch(
            forces.reshape(1, -1), v_cur, v_init, dt_cur, alpha_cur, npos_cur, **fire_kw
        )
        coords = coords + dr
        np.testing.assert_allclose(coords.reshape(-1, 3), atoms.get_positions(), atol=1e-12)

    _, dr_clip = fire_step_batch(
        np.array([[100.0, 0.0, 0.0, 0.0, 1.0, 0.0]]),
        np.zeros((1, 6)),
        np.zeros(1, dtype=bool),
        np.array([0.2]),
        np.array([0.1]),
        np.zeros(1, dtype=int),
        **{**fire_kw, "max_step": 0.1, "dtmax": 1.0},
    )
    assert float(np.linalg.norm(dr_clip.reshape(-1, 3), axis=1).max()) == pytest.approx(
        0.1, rel=1e-12
    )


def test_torchsim_convergence_uses_euclidean_norm_and_int32_system_idx() -> None:
    torch = pytest.importorskip("torch")
    state = SimpleNamespace(
        forces=torch.tensor([[0.04, 0.04, 0.04], [0.01, 0.01, 0.01]], dtype=torch.float64),
        system_idx=torch.tensor([0, 1], dtype=torch.int32),
        n_systems=2,
        device=torch.device("cpu"),
    )
    assert tsb._max_atomic_force_convergence_fn(0.05)(state).tolist() == [False, True]


def test_try_optimize_independent_lbfgs_guards_and_charge_spin_forwarding(
    water_c2v: Atoms, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_configs: list[tsb._BatchChargeSpinConfig] = []

    def _fake_opt(
        _model: Any, atoms_list: list[Atoms], **kw: Any
    ) -> tuple[list[Atoms], list[bool], list[int]]:
        seen_configs.append(kw["charge_spin"])
        return atoms_list, [True] * len(atoms_list), [1] * len(atoms_list)

    monkeypatch.setattr(tsb, "optimize_independent_lbfgs", _fake_opt)

    explicit_calc = SimpleNamespace(
        default_charge=0, default_spin=1, charge=-1, mult=2, get_torchsim_model=object
    )
    h2_fixed = h2_atoms()
    h2_fixed.set_constraint(FixAtoms(indices=[0]))
    assert (
        tsb.try_optimize_independent_lbfgs(explicit_calc, [h2_fixed], fmax=0.05, max_steps=5)
        is None
    )
    assert seen_configs == []

    h2_free = h2_atoms()
    assert (
        tsb.try_optimize_independent_lbfgs(explicit_calc, [h2_free], fmax=0.05, max_steps=5)
        is not None
    )
    assert seen_configs[-1] == tsb._BatchChargeSpinConfig(0, 1, -1, 2, False)
    assert "charge" not in h2_free.info

    default_calc = SimpleNamespace(
        default_charge=-1,
        default_spin=2,
        charge=None,
        mult=None,
        _effective_default_spin=lambda: 2,
        get_torchsim_model=object,
    )
    assert (
        tsb.try_optimize_independent_lbfgs(
            default_calc, [h2_free, h2_free.copy()], fmax=0.05, max_steps=5
        )
        is not None
    )
    assert seen_configs[-1] == tsb._BatchChargeSpinConfig(-1, 2, None, None, False)

    for enabled, expect_some in ((True, False), (False, True)):
        model_calc = CountingBatchCalculator()
        model_calc.get_torchsim_model = object  # type: ignore[attr-defined]
        sym = MolecularSymmetry(MolecularSymmetryPolicy(enabled=enabled), atoms_list=[water_c2v])
        res = tsb.try_optimize_independent_lbfgs(
            SymmetryCalculatorWrapper(model_calc, sym), [water_c2v], fmax=0.05, max_steps=5
        )
        assert (res is not None) is expect_some


def test_unsupported_properties_missing_payloads_and_periodic_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h2 = h2_atoms()

    class _HessianPot(CountingBatchCalculator):
        implemented_properties = ["energy", "forces", "hessian"]

        def get_torchsim_model(self) -> Any:
            return SimpleNamespace(device="cpu", dtype=None)

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if properties and "hessian" in properties and atoms is not None:
                self.results["hessian"] = np.eye(3 * len(atoms), dtype=np.float64)

    pot = _HessianPot()
    assert tsb.calculate_batch_via_torchsim(pot, []) == []
    assert pot.single_calls == 0

    monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
    res = tsb.calculate_batch_via_torchsim(pot, [h2], properties=["energy", "hessian"])
    assert len(res) == 1
    assert "hessian" in res[0]
    assert pot.single_calls == 1

    missing_energy_calc = SimpleNamespace(
        supports_batch_evaluation=True,
        calculate_batch=lambda atoms_list, properties=None: [
            {"forces": np.zeros((len(a), 3))} for a in atoms_list
        ],
    )
    assert tsb.evaluate_atoms_batch_properties([h2], missing_energy_calc) is None

    cfg_calc = SimpleNamespace(
        supports_batch_evaluation=True,
        calculate_batch=lambda *_a, **_k: (_ for _ in ()).throw(ConfigurationError("bad batch")),
    )
    with pytest.raises(ConfigurationError, match="bad batch"):
        tsb.evaluate_atoms_batch_properties([h2], cfg_calc)
    monkeypatch.setattr(
        pot,
        "get_torchsim_model",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected TorchSim build")),
    )
    assert "hessian" in tsb.calculate_batch_via_torchsim(pot, [h2], properties=["hessian"])[0]

    incomplete_pot = SimpleNamespace(atoms=None, results={})
    incomplete_pot.calculate = lambda atoms, props: setattr(
        incomplete_pot, "results", {"energy": -1.0}
    )
    with pytest.raises(ValueError, match="missing requested property 'forces'"):
        tsb.serial_calculate_batch(incomplete_pot, [h2], properties=["energy", "forces"])

    _patch_torchsim(monkeypatch, _make_fake_torchsim())
    periodic = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], pbc=True, cell=[10, 10, 10])
    with pytest.raises(ValueError, match="non-periodic"):
        tsb.atoms_to_sim_state([periodic, h2], device="cpu", dtype=None)

    fake_ts = _make_fake_torchsim()
    monkeypatch.setitem(sys.modules, "torch_sim", fake_ts)
    monkeypatch.setitem(
        sys.modules,
        "torch_sim.autobatching",
        SimpleNamespace(measure_model_memory_forward=lambda *_a, **_k: 1.0),
    )
    monkeypatch.setattr(
        tsb,
        "atoms_to_sim_state",
        lambda *_a, **_k: (_ for _ in ()).throw(ConfigurationError("bad device")),
    )
    with pytest.raises(ConfigurationError, match="bad device"):
        tsb._estimate_single_forward_bytes(SimpleNamespace(device="cuda:0", dtype=None), h2)


def test_batch_and_serial_do_not_double_count_harmonic_constraints(water_c2v: Atoms) -> None:
    def _pair(calc: CountingBatchCalculator) -> list[Atoms]:
        a1, a2 = water_c2v.copy(), water_c2v.copy()
        a2.positions[1, 1] += 0.25
        for img in (a1, a2):
            img.calc = calc
            img.set_constraint(
                [
                    HarmonicBondASEConstraint([0, 1], r0=0.96, k=12.0),
                    HarmonicAngleASEConstraint([1, 0, 2], theta0=float(np.deg2rad(104.5)), k=6.0),
                ]
            )
        return [a1, a2]

    batch_calc = CountingBatchCalculator(supports_batch=True)
    serial_calc = CountingBatchCalculator(supports_batch=False)
    ev_b = BatchedMLIPEvaluator(batch_calc, allow_batch=True)
    e_b, f_b = ev_b.evaluate_strict(_pair(batch_calc))
    ev_s = BatchedMLIPEvaluator(serial_calc, allow_batch=False)
    e_s, f_s = ev_s.evaluate_strict(_pair(serial_calc))
    assert ev_b.supports_batch is True
    assert ev_s.supports_batch is False
    assert batch_calc.batch_calls == 1
    assert batch_calc.single_calls == 0
    assert serial_calc.batch_calls == 0
    assert serial_calc.single_calls == 2
    np.testing.assert_allclose(e_b, e_s, atol=1e-12, rtol=0.0)
    for fb, fs in zip(f_b, f_s, strict=True):
        np.testing.assert_allclose(fb, fs, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(
        PathManager.path_energies(_pair(batch_calc)),
        PathManager.path_energies(_pair(serial_calc)),
        atol=1e-12,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("calc_factory", "expected"),
    [
        (lambda: MagicMock(supports_batch_evaluation=True, calculate_batch=MagicMock()), True),
        (lambda: SimpleNamespace(supports_batch_evaluation=True), False),
        (lambda: SimpleNamespace(calculate_batch=MagicMock()), False),
        (lambda: MagicMock(supports_batch_evaluation=False, calculate_batch=MagicMock()), False),
        (lambda: None, False),
    ],
    ids=["supported", "no_method", "no_flag", "flag_false", "none"],
)
def test_check_batch_support_scenarios(calc_factory: Any, expected: bool) -> None:
    assert tsb.check_calculator_batch_support(calc_factory()) is expected


class TestTorchSimMemoryCapacityAndErrors:
    def test_packed_forward_fits_and_memory_cache_branches(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        h2 = h2_atoms()
        cpu_model = SimpleNamespace(device="cpu", dtype=None)
        assert tsb.packed_forward_fits(cpu_model, []) is True
        assert tsb.packed_forward_fits(cpu_model, [h2]) is True

        class _CudaModel:
            device, dtype = "cuda:0", None

        cuda_model = _CudaModel()
        monkeypatch.setattr(tsb, "free_cuda_memory_bytes", lambda _d: None)
        assert tsb.packed_forward_fits(cuda_model, [h2]) is True

        calls = {"n": 0}
        fake_ab = types.ModuleType("torch_sim.autobatching")
        fake_ab.measure_model_memory_forward = lambda _s, _m: (  # type: ignore[attr-defined]
            calls.__setitem__("n", calls["n"] + 1) or 1.0
        )
        _patch_torchsim(monkeypatch, _make_fake_torchsim())
        monkeypatch.setitem(sys.modules, "torch_sim.autobatching", fake_ab)
        monkeypatch.setattr(tsb, "free_cuda_memory_bytes", lambda _d: int(1.5 * 1024**3))

        assert tsb.packed_forward_fits(cuda_model, [h2, h2.copy()]) is False
        assert calls["n"] == 1
        monkeypatch.setattr(tsb, "free_cuda_memory_bytes", lambda _d: int(10 * 1024**3))
        assert tsb.packed_forward_fits(cuda_model, [h2, h2.copy()]) is True
        assert calls["n"] == 1

        fake_ab.measure_model_memory_forward = lambda *_a: (_ for _ in ()).throw(
            RuntimeError("boom")
        )  # type: ignore[attr-defined]
        assert tsb.packed_forward_fits(_CudaModel(), [h2]) is False

    def test_split_by_system_and_forward_validation_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert tsb._split_by_system(np.zeros((0, 3)), np.zeros(0, dtype=int), 0) == []
        empty_parts = tsb._split_by_system(np.zeros((0, 3)), np.zeros(0, dtype=int), 2)
        assert len(empty_parts) == 2
        assert all(p.shape == (0, 3) for p in empty_parts)

        vals = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
        parts = tsb._split_by_system(vals, np.array([2, 0, 0], dtype=np.int64), 3)
        np.testing.assert_array_equal(parts[0], [[4, 5, 6], [7, 8, 9]])
        assert parts[1].shape == (0, 3)
        np.testing.assert_array_equal(parts[2], [[1, 2, 3]])

        with pytest.raises(ValueError, match="row count"):
            tsb._split_by_system(np.zeros((2, 3)), np.array([0]), 1)
        with pytest.raises(ValueError, match="out-of-range"):
            tsb._split_by_system(np.zeros((2, 3)), np.array([0, 5]), 2)

        h2 = h2_atoms()
        assert tsb.forward_energies_forces(lambda _s: {}, []) == []
        monkeypatch.setattr(
            tsb,
            "atoms_to_sim_state",
            lambda atoms, **_kw: SimpleNamespace(n_systems=len(atoms), system_idx=np.array([0, 0])),
        )
        for output, exc_type, match in (
            ("not-a-dict", TypeError, "expected a dict"),
            ({"energy": np.array([1.0])}, KeyError, "missing requested"),
            (
                {"energy": np.array([1.0, 2.0]), "forces": np.zeros((2, 3))},
                ValueError,
                "Expected 1 energies",
            ),
            ({"energy": np.array([1.0]), "forces": np.zeros((3, 3))}, ValueError, "does not match"),
        ):
            with pytest.raises(exc_type, match=match):
                tsb.forward_energies_forces(lambda _s, _o=output: _o, [h2])

    def test_optimize_lbfgs_torch_tensor_step_counts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        torch = pytest.importorskip("torch")
        atoms_list = [h2_atoms(0.74), h2_atoms(0.80)]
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
            _patch_torchsim(monkeypatch, _make_fake_torchsim(optimize_state=fake_state))
            monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
            monkeypatch.setattr(tsb, "atoms_to_sim_state", lambda *_a, _s=fake_state, **_k: _s)
            opt_atoms, converged, steps = tsb.optimize_independent_lbfgs(
                _DeterministicTorchSimModel(), atoms_list, fmax=0.05, max_steps=10
            )
            assert len(opt_atoms) == 2
            assert converged == [True, True]
            assert steps == [int(step_value.item())] * 2

    def test_optimize_lbfgs_zero_steps_and_mixin_branches(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atoms_list = [h2_atoms(0.74), h2_atoms(0.80)]
        _patch_torchsim(monkeypatch, _make_fake_torchsim())
        monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_kw: False)
        monkeypatch.setattr(
            tsb,
            "forward_energies_forces",
            lambda _m, chunk, **_kw: [{"forces": np.zeros((len(a), 3))} for a in chunk],
        )
        assert tsb.optimize_independent_lbfgs(object(), [], fmax=0.05, max_steps=5) == ([], [], [])
        assert tsb.try_optimize_independent_lbfgs(object(), [], fmax=0.05, max_steps=5) == (
            [],
            [],
            [],
        )
        opt_a, conv, steps = tsb.optimize_independent_lbfgs(
            object(), atoms_list, fmax=0.05, max_steps=0
        )
        assert len(opt_a) == 2
        assert conv == [True, True]
        assert steps == [0, 0]

        for state, expected in (
            (SimpleNamespace(), [5, 6]),
            (SimpleNamespace(n_iter=np.array(4)), [4, 4]),
            (SimpleNamespace(step=[2, 3]), [2, 3]),
            (SimpleNamespace(step=[2]), [5, 6]),
            (SimpleNamespace(n_iter=7), [7, 7]),
        ):
            assert tsb._extract_step_counts(state, 2, [5, 6]) == expected

        class _DummyMixin(tsb.TorchSimBatchMixin):
            backend = "generic"

            def __init__(self, exc: Exception) -> None:
                self._exc = exc
                super().__init__()

            def _build_torchsim_model(self):
                raise self._exc

        _patch_torchsim(monkeypatch, available=True)
        oom_mixin = _DummyMixin(RuntimeError("CUDA out of memory"))
        assert oom_mixin.get_torchsim_model() is None
        assert oom_mixin._torchsim_probe_failed is False

        perm_mixin = _DummyMixin(ValueError("bad wrapper"))
        assert perm_mixin.get_torchsim_model() is None
        assert perm_mixin._torchsim_probe_failed is True
        assert perm_mixin.get_torchsim_model() is None
        assert perm_mixin.supports_batch_evaluation is False


class TestRelaxBatchUnrestrained:
    def test_zero_max_steps_produces_zero_movement(self) -> None:
        calc = ConstantForceCalculator(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]), energy=-1.5)
        items = [h2_atoms(1.0), h2_atoms(1.3)]
        steps_out: list[int] = []

        relaxed, energies, converged, valid = relax_batch_unrestrained(
            items, calc, fmax=0.05, max_steps=0, steps_out=steps_out
        )
        assert steps_out == [0, 0]
        assert valid.tolist() == [True, True]
        assert converged.tolist() == [False, False]
        np.testing.assert_allclose(energies, [-1.5, -1.5])
        for orig, out in zip(items, relaxed, strict=True):
            np.testing.assert_array_equal(out.positions, orig.positions)

    def test_small_max_steps_stops_unconverged_with_exact_step_count(self) -> None:
        calc = ConstantForceCalculator(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]), energy=-1.0)
        items = [h2_atoms(1.0), h2_atoms(1.3)]
        steps_out: list[int] = []

        relaxed, _energies, converged, valid = relax_batch_unrestrained(
            items, calc, fmax=0.05, max_steps=2, steps_out=steps_out
        )
        assert steps_out == [2, 2]
        assert valid.tolist() == [True, True]
        assert converged.tolist() == [False, False]
        for orig, out in zip(items, relaxed, strict=True):
            assert not np.allclose(out.positions, orig.positions)

    def test_small_max_step_caps_per_atom_displacement_on_batched_fire(self) -> None:
        calc = ConstantForceCalculator(
            np.array([[100.0, 0.0, 0.0], [-100.0, 0.0, 0.0]]), energy=-1.0
        )
        items = [h2_atoms(1.0), h2_atoms(1.3)]
        steps_out: list[int] = []

        relaxed, _energies, _converged, valid = relax_batch_unrestrained(
            items, calc, fmax=0.05, max_steps=1, max_step=0.02, steps_out=steps_out
        )
        assert steps_out == [1, 1]
        assert valid.tolist() == [True, True]
        for orig, out in zip(items, relaxed, strict=True):
            atom_disps = np.linalg.norm(out.positions - orig.positions, axis=1)
            assert float(atom_disps.max()) == pytest.approx(0.02, rel=1e-12)
            assert float(atom_disps.max()) <= 0.02 + 1e-12

    def test_max_step_forwarding_and_invalid_max_step_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ensure_sim_state_builder(monkeypatch)
        items = [h2_atoms(0.74), h2_atoms(0.80)]
        pot = _CapacityAwarePotential()
        captured_kwargs: dict[str, Any] = {}

        fake_state = SimpleNamespace(
            positions=np.array(
                [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [0.0, 0.0, 0.0], [0.80, 0.0, 0.0]],
                dtype=np.float64,
            ),
            system_idx=np.array([0, 0, 1, 1], dtype=np.int64),
            forces=np.zeros((4, 3), dtype=np.float64),
            n_systems=2,
            device="cpu",
            step=1,
        )

        def _fake_ts_optimize(*_args: Any, **kwargs: Any) -> Any:
            captured_kwargs.update(kwargs)
            return fake_state

        fake_ts = SimpleNamespace(
            Optimizer=SimpleNamespace(lbfgs="lbfgs"),
            io=SimpleNamespace(
                atoms_to_state=lambda atoms, **_kw: SimpleNamespace(n_systems=len(atoms))
            ),
            optimize=_fake_ts_optimize,
            typing=SimpleNamespace(SystemExtras=SimpleNamespace(CHARGE="charge", SPIN="spin")),
        )
        _patch_torchsim(monkeypatch, fake_ts)
        monkeypatch.setattr(tsb, "packed_forward_fits", lambda *_a, **_k: True)
        monkeypatch.setattr(
            tsb, "_max_atomic_force_convergence_fn", lambda _tol: lambda _state, _last=None: None
        )

        steps_out: list[int] = []
        relaxed, _energies, _converged, valid = relax_batch_unrestrained(
            items, pot, fmax=0.05, max_steps=5, max_step=0.03, steps_out=steps_out
        )
        assert len(relaxed) == 2
        assert valid.tolist() == [True, True]
        assert steps_out == [1, 1]
        assert captured_kwargs["max_step"] == pytest.approx(0.03)

        for bad_max_step in (0.0, -0.1, float("nan")):
            with pytest.raises(ValueError, match="max_step"):
                relax_batch_unrestrained(items, pot, fmax=0.05, max_steps=5, max_step=bad_max_step)
            with pytest.raises(ValueError, match="max_step"):
                tsb.try_optimize_independent_lbfgs(
                    pot, items, fmax=0.05, max_steps=5, max_step=bad_max_step
                )
            with pytest.raises(ValueError, match="max_step"):
                tsb.optimize_independent_lbfgs(
                    pot.get_torchsim_model(),
                    items,
                    fmax=0.05,
                    max_steps=5,
                    max_step=bad_max_step,
                )

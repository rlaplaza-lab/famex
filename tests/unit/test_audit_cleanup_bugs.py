"""Regression tests for audited cleanup / bug fixes."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.ase_integration import can_use_ase
from famex.backends.constants import DEFAULT_ORB_MODEL
from famex.core.calculator_manager import CalculatorManager
from famex.core.explorer import Explorer
from famex.interpolation.strategies import GeodesicInterpolation, LinearInterpolation
from famex.io.reaction_mapping import permute_atoms
from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop
from famex.optimizers.ts_step import TSStepResult
from famex.potentials.base_potential import BasePotential
from famex.potentials.mock_potential import MockCalculator
from famex.strategies import minima as minima_mod
from famex.strategies.minima import LocalMinimaStrategy
from famex.strategies.ts_dhs import MultiStructureTSDHSStrategy


def test_get_effective_model_name_orb_default() -> None:
    manager = CalculatorManager(backend="orb", model_name=None)
    assert manager.get_effective_model_name() == DEFAULT_ORB_MODEL


def test_linear_and_geodesic_reject_npoints_lt_2() -> None:
    start = np.zeros((2, 3))
    end = np.ones((2, 3))
    for strategy in (LinearInterpolation(), GeodesicInterpolation()):
        with pytest.raises(ValueError, match="at least 2 points"):
            strategy.interpolate(start, end, npoints=1)


def test_mock_calculate_rejects_none_atoms() -> None:
    calc = MockCalculator()
    with pytest.raises(ValueError, match="atoms cannot be None"):
        calc.calculate(atoms=None, properties=["energy"])


def test_dhs_attaches_before_ensure_charge_spin(monkeypatch: pytest.MonkeyPatch) -> None:
    left = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    right = left.copy()
    right.positions[1, 0] = 1.2
    calls: list[str] = []

    class _Explorer:
        default_charge = 2
        default_spin = 3

    monkeypatch.setattr(
        "famex.strategies.ts_dhs.PathManager.attach_calculators",
        staticmethod(lambda explorer, structures: calls.append("attach")),
    )
    monkeypatch.setattr(
        "famex.strategies.ts_dhs.StrategyUtils.ensure_charge_spin_info",
        staticmethod(lambda atoms, charge=0, spin=1: calls.append("ensure")),
    )

    def _stop(*_a: object, **_k: object) -> float:
        raise RuntimeError("stop-after-setup")

    monkeypatch.setattr("famex.strategies.ts_dhs._euclidean_distance", _stop)

    with pytest.raises(RuntimeError, match="stop-after-setup"):
        MultiStructureTSDHSStrategy(_Explorer()).run([left, right], steps=1)

    assert calls == ["attach", "ensure", "ensure"]


def test_can_use_ase_rejects_forward() -> None:
    assert can_use_ase("central", richardson=False, adaptive_delta=False)
    assert not can_use_ase("forward", richardson=False, adaptive_delta=False)


def test_explorer_does_not_mutate_caller_kwargs() -> None:
    ts_kwargs: dict[str, object] = {}
    opt_kwargs = {"maxstep": 0.2}
    explorer = Explorer(
        atoms=Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]),
        backend="mock",
        target="ts",
        strategy="local",
        ts_kwargs=ts_kwargs,
        optimizer_kwargs=opt_kwargs,
        force_finite_diff_hessian=True,
    )
    assert "hessian_method" in explorer.ts_kwargs
    assert "hessian_method" not in ts_kwargs
    explorer.optimizer_kwargs["maxstep"] = 0.05
    assert opt_kwargs["maxstep"] == 0.2


def test_cleanup_frequencies_false_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_common(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"optimized_atoms": Atoms("H")}

    monkeypatch.setattr(minima_mod, "_run_local_optimization_common", _fake_common)
    explorer = MagicMock()
    explorer.cleanup_frequencies = True
    LocalMinimaStrategy(explorer).run([Atoms("H")], cleanup_frequencies=False)
    assert captured.get("cleanup_frequencies") is False


def test_resolve_charge_mult_maps_spin_zero() -> None:
    class _Pot(BasePotential):
        def __init__(self) -> None:
            self.charge = None
            self.mult = None
            self.default_charge = 0
            self.default_spin = 1

    atoms = Atoms("H2")
    atoms.info["spin"] = 0
    assert _Pot()._resolve_charge_mult(atoms) == (0, 1)


def test_permute_atoms_reorders_atom_maps() -> None:
    atoms = Atoms("OH", positions=[[0, 0, 0], [1.0, 0, 0]])
    atoms.info["atom_map"] = [10, 20]
    atoms.info["atom_maps"] = [10, 20]
    permuted = permute_atoms(atoms, [1, 0])
    assert permuted.info["atom_map"] == [20, 10]
    assert permuted.info["atom_maps"] == [20, 10]


def test_ts_driver_rejects_poor_quality_step(monkeypatch: pytest.MonkeyPatch) -> None:
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    atoms.calc = MockCalculator()
    x0 = atoms.get_positions().ravel().copy()
    rejected: list[float] = []
    opt = MagicMock()
    opt.nsteps = 0
    opt.converged.return_value = False

    monkeypatch.setattr("famex.optimizers.ts_driver.log_rejected_poor_ts_step", rejected.append)
    monkeypatch.setattr(atoms, "get_potential_energy", lambda: 1.0)
    monkeypatch.setattr(atoms, "get_forces", lambda: np.zeros((1, 3)))

    converged, x_final, _trust, _energy = run_ts_optimization_loop(
        opt,
        x0,
        compute_step=lambda _x: TSStepResult(
            step=np.array([0.2, 0.0, 0.0]),
            predicted_energy_change=-0.01,
            transition_mode=np.array([1.0, 0.0, 0.0]),
        ),
        x_to_positions=lambda x: x.reshape(-1, 3),
        atoms=atoms,
        options=TSDriverOptions(),
        max_steps=1,
        trust_radius=0.1,
        min_trust_radius=0.01,
        max_trust_radius=1.0,
        previous_energy=0.0,
    )
    assert not converged
    assert rejected and rejected[0] < -1.0
    assert np.allclose(x_final, x0)


def test_backend_create_calculator_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    from famex.backends import registry as reg

    calls: list[str] = []

    class FakeRegistry:
        def create_calculator(self, backend: str, **kwargs):
            calls.append(backend)
            return MockCalculator()

    monkeypatch.setattr(reg, "calculator_registry", FakeRegistry())
    monkeypatch.setattr(reg.cache, "get_cached_calculator", lambda **kwargs: None)
    monkeypatch.setattr(reg.cache, "cache_calculator", lambda **kwargs: None)
    calc = reg.create_calculator(
        backend="UMA",
        model_name=None,
        model_path=None,
        device="cpu",
        default_charge=0,
        default_spin=1,
        use_cache=False,
    )
    assert isinstance(calc, MockCalculator)
    assert calls == ["uma"]


def test_multi_frame_loader_uses_last_frame(tmp_path) -> None:
    from ase.io import write

    from famex.core.explorer import Explorer
    from famex.io.structure_load import load_atoms_from_path

    a = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    b = Atoms("He", positions=[[1.0, 0.0, 0.0]])
    path = tmp_path / "traj.xyz"
    write(path, [a, b])
    loaded = load_atoms_from_path(path)
    assert loaded.get_chemical_symbols() == ["He"]

    exp = Explorer.from_file(path, backend="mock")
    assert exp.atoms_list[0].get_chemical_symbols() == ["He"]

    loaded_via_exp = exp.load_structure(path)
    assert loaded_via_exp.get_chemical_symbols() == ["He"]


def test_harmonic_bond_constraint_is_two_sided() -> None:
    from famex.constraints.constraints import HarmonicBondConstraint

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    c = HarmonicBondConstraint([0, 1], h2, force_constant=10.0).to_ase_constraints()[0]

    # Stretched by +0.2 Å
    stretched = h2.copy()
    stretched.positions[1, 0] = 1.2
    f_stretch = np.zeros((2, 3))
    c.adjust_forces(stretched, f_stretch)
    assert c.adjust_potential_energy(stretched) == pytest.approx(0.2)
    assert f_stretch[1, 0] == pytest.approx(-2.0)
    assert f_stretch[0, 0] == pytest.approx(2.0)

    # Compressed by -0.2 Å (must also exert restoring force and positive energy)
    compressed = h2.copy()
    compressed.positions[1, 0] = 0.8
    f_comp = np.zeros((2, 3))
    c.adjust_forces(compressed, f_comp)
    assert c.adjust_potential_energy(compressed) == pytest.approx(0.2)
    assert f_comp[1, 0] == pytest.approx(2.0)
    assert f_comp[0, 0] == pytest.approx(-2.0)


def test_parse_constraints_appends_unique_ase_constraints() -> None:
    from ase.constraints import FixAtoms

    from famex.constraints.parser import parse_constraints

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    c0 = FixAtoms(indices=[0])
    c1 = FixAtoms(indices=[1])
    h2.set_constraint([c0])
    combined = parse_constraints([c1], h2)
    assert combined == [c0, c1]
    # Calling again with c1 must not duplicate it
    combined_again = parse_constraints([c1], h2)
    assert combined_again == [c0, c1]

    with pytest.raises(TypeError, match="Unsupported constraint specification type"):
        parse_constraints(c0, h2)  # type: ignore[arg-type]


def test_explorer_load_structure_refreshes_symmetry() -> None:
    from famex.core.explorer import Explorer

    water = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]])
    chiral = Atoms(
        "CHClFBr",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.09],
            [1.6, 0.0, -0.4],
            [-0.7, 1.2, -0.4],
            [-0.8, -1.5, -0.5],
        ],
    )
    exp = Explorer(water, backend="mock", symmetry=True)
    assert exp.molecular_symmetry.resolved_point_group == "C2v"
    exp.load_structure(chiral)
    assert exp.molecular_symmetry.resolved_point_group == "C1"
    assert exp.calculator_manager.molecular_symmetry is exp.molecular_symmetry


def test_charge_spin_handles_none_values() -> None:
    from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2.info["charge"] = None
    h2.info["spin"] = None
    h2.info["mult"] = 3
    charge, spin = extract_charge_spin_from_atoms(h2, default_charge=0, default_spin=1)
    assert charge == 0
    assert spin == 3
    ensure_atoms_charge_spin(h2, charge, spin, overwrite=False)
    assert h2.info["charge"] == 0
    assert h2.info["spin"] == 3


def test_pop_ml_warnings_refuses_out_of_order() -> None:
    from famex.utils import ml_warnings as mw

    saved_stack = list(mw._runtime_restore_stack)
    saved_state = mw._capture_ml_runtime()
    try:
        mw._runtime_restore_stack.clear()
        outer = mw.push_ml_warnings_context()
        inner = mw.push_ml_warnings_context()
        mw.pop_ml_warnings_context(outer)
        assert mw._runtime_restore_stack[-1] is inner
        mw.pop_ml_warnings_context(inner)
        mw.pop_ml_warnings_context(outer)
        assert mw._runtime_restore_stack == []
    finally:
        mw._runtime_restore_stack[:] = saved_stack
        mw._apply_ml_runtime(saved_state)


def test_suppress_ml_warnings_repeated_and_nested() -> None:
    import warnings

    from famex.utils import ml_warnings as mw

    saved_stack = list(mw._runtime_restore_stack)
    saved_state = mw._capture_ml_runtime()
    saved_configured_quiet = mw._configured_quiet
    saved_pre_quiet_snapshot = mw._pre_quiet_snapshot
    try:
        mw._runtime_restore_stack.clear()
        mw._configured_quiet = None
        mw._pre_quiet_snapshot = None
        warnings.showwarning = mw._original_showwarning

        with mw.suppress_ml_warnings():
            assert warnings.showwarning is mw._quiet_showwarning
            with mw.suppress_ml_warnings():
                assert warnings.showwarning is mw._quiet_showwarning
            # Exiting inner context must remain quiet while inside outer context.
            assert warnings.showwarning is mw._quiet_showwarning
        assert warnings.showwarning is mw._original_showwarning
        assert mw._configured_quiet is None

        # Second call must re-install quiet state rather than no-op.
        with mw.suppress_ml_warnings():
            assert warnings.showwarning is mw._quiet_showwarning
        assert warnings.showwarning is mw._original_showwarning
    finally:
        mw._runtime_restore_stack[:] = saved_stack
        mw._apply_ml_runtime(saved_state)
        mw._configured_quiet = saved_configured_quiet
        mw._pre_quiet_snapshot = saved_pre_quiet_snapshot


def test_path_security_allows_tilde_in_filename() -> None:
    from famex.utils.path_security import has_unsafe_components

    assert has_unsafe_components("molecule~backup.xyz") is False
    assert has_unsafe_components("~/secret.xyz") is True
    assert has_unsafe_components("$HOME/secret.xyz") is True
    assert has_unsafe_components("dir/$VAR/file.xyz") is True
    assert has_unsafe_components("model$PATH.jpt") is True
    assert has_unsafe_components("out_${USER}.xyz") is True


def test_unknown_kwargs_raise_on_neb() -> None:
    from famex.strategies.neb_optimizer import NEBOptimizer

    images = [Atoms("H", positions=[[0.0, 0.0, 0.0]]) for _ in range(3)]
    for atoms in images:
        atoms.calc = MockCalculator()
    with pytest.raises(TypeError, match="Unknown keyword"):
        NEBOptimizer(images=images, not_a_real_kwarg=1)

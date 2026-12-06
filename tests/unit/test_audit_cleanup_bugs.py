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
        verbose=0,
        trust_radius=0.1,
        min_trust_radius=0.01,
        max_trust_radius=1.0,
        previous_energy=0.0,
    )
    assert not converged
    assert rejected and rejected[0] < -1.0
    assert np.allclose(x_final, x0)

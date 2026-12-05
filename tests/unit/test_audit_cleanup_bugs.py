"""Regression tests for audited cleanup / bug fixes."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from famex.backends.constants import DEFAULT_ORB_MODEL
from famex.core.calculator_manager import CalculatorManager
from famex.interpolation.strategies import GeodesicInterpolation, LinearInterpolation
from famex.potentials.mock_potential import MockCalculator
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

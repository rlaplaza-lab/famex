"""Gated integration tests exercising famex.strategies on real PES backends (#63)."""

from __future__ import annotations

import numpy as np
import pytest

from famex.core.explorer import Explorer
from tests.helpers import h2_atoms, requires_backend, water_c2v_atoms


@pytest.mark.integration
@requires_backend("tblite")
def test_tblite_strategies_local_minima_and_path_interpolate() -> None:
    """Exercise LocalMinimaStrategy and path:interpolate on a real GFN2-xTB PES."""
    water = water_c2v_atoms()
    water.positions[1, 0] += 0.08
    exp = Explorer(water, backend="tblite", target="minima", strategy="local", verbose=0)
    res = exp.run(fmax=0.05, steps=40)
    assert exp._resolve_strategy_name() == "minima:local"
    assert res["converged"] is True
    assert res["steps_taken"] >= 1
    assert np.isfinite(float(res["final_energy"]))

    r, p = h2_atoms(0.70), h2_atoms(1.20)
    exp_path = Explorer([r, p], backend="tblite", target="path", strategy="interpolate", verbose=0)
    path_res = exp_path.run(npoints=5)
    assert len(path_res["path"]) == 5


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("pyscf")
def test_pyscf_analytical_hessian_ts_strategy_smoke() -> None:
    """Exercise LocalTSStrategy and MultiStructureTSGuessStrategy wiring with real PySCF Hessian."""
    h2 = h2_atoms(0.74)
    exp_ts = Explorer(
        h2,
        backend="pyscf",
        model_name="b3lyp/sto-3g",
        target="ts",
        strategy="local",
        verbose=0,
    )
    assert exp_ts._resolve_strategy_name() == "ts:local"
    assert exp_ts.explain_run()["valid"] is True

    exp_interp = Explorer(
        [h2_atoms(0.74), h2_atoms(1.20)],
        backend="pyscf",
        model_name="b3lyp/sto-3g",
        target="ts",
        strategy="interpolate",
        verbose=0,
    )
    assert exp_interp._resolve_strategy_name() == "ts:interpolate"
    assert exp_interp.explain_run()["valid"] is True

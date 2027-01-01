"""Unit tests for pure-NumPy improved-tangent NEB forces and FIRE band stepper."""

from __future__ import annotations

import numpy as np
import pytest

from famex.interpolation.band_fire import (
    compute_neb_forces,
    normalize_flat_tangent,
    prepare_band_fire_params,
    run_interior_fire_relaxation,
)
from famex.optimizers.batched_opt import fire_step_batch


def test_prepare_band_fire_params_validation_and_canonical_nmin() -> None:
    with pytest.raises(ValueError, match="ndim must be an integer >= 1"):
        prepare_band_fire_params(ndim=0)

    for bad_kw, match in (({"dt": True}, "dt"), ({"nmin": True}, "nmin")):
        with pytest.raises(ValueError, match=match):
            prepare_band_fire_params(bad_kw)

    kw = {"Nmin": 5, "nmin": 3}
    params = prepare_band_fire_params(kw, ndim=2)
    assert params["nmin"] == 3
    assert params["atom_ndim"] == 2
    assert kw == {"Nmin": 5}


def test_fire_step_batch_downhill_acceleration_and_uphill_reset() -> None:
    v = np.zeros((1, 6), dtype=np.float64)
    v_init = np.array([False])
    kw = prepare_band_fire_params(
        {
            "dt": 0.1,
            "dtmax": 0.5,
            "maxstep": 10.0,
            "nmin": 2,
            "finc": 1.5,
            "fdec": 0.5,
            "astart": 0.2,
            "fa": 0.9,
        }
    )
    dt_arr = np.array([kw.pop("dt")])
    alpha_arr = np.array([kw["astart"]])
    npos_arr = np.array([0])
    downhill_f = np.array([[1.0, 0.0, 0.0, 0.5, 0.0, 0.0]], dtype=np.float64)

    for _ in range(5):
        v, _ = fire_step_batch(downhill_f, v, v_init, dt_arr, alpha_arr, npos_arr, **kw)
    assert float(dt_arr[0]) == pytest.approx(0.15)
    assert float(alpha_arr[0]) == pytest.approx(0.18)
    assert int(npos_arr[0]) == 4

    v, _ = fire_step_batch(-downhill_f, v, v_init, dt_arr, alpha_arr, npos_arr, **kw)
    assert int(npos_arr[0]) == 0
    assert float(alpha_arr[0]) == pytest.approx(0.2)
    assert float(dt_arr[0]) == pytest.approx(0.075)
    np.testing.assert_allclose(v, float(dt_arr[0]) * (-downhill_f))


def test_fire_step_batch_per_atom_maxstep_clipping() -> None:
    clip_kw = prepare_band_fire_params({"dt": 0.2, "maxstep": 0.05})
    dt_clip = np.array([clip_kw.pop("dt")])
    _, clipped = fire_step_batch(
        np.array([[100.0, 0.0, 0.0, 0.0, 50.0, 0.0]]),
        np.zeros((1, 6)),
        np.array([False]),
        dt_clip,
        np.array([clip_kw["astart"]]),
        np.array([0]),
        **clip_kw,
    )
    atom_disps = np.linalg.norm(clipped.reshape(2, 3), axis=1)
    assert float(np.max(atom_disps)) == pytest.approx(0.05)
    assert atom_disps[0] / atom_disps[1] == pytest.approx(2.0)


def test_run_interior_fire_relaxation_zero_step_and_final_step_convergence() -> None:
    reported0: list[int] = []
    converged0 = run_interior_fire_relaxation(
        fmax=0.1,
        max_steps=5,
        interior_forces=lambda: [np.zeros((2, 3))],
        interior_positions=lambda: [np.zeros((2, 3))],
        apply_interior_positions=lambda _p: None,
        on_converged=lambda step, _f: reported0.append(step),
    )
    assert converged0 is True
    assert reported0 == [0]

    evals = {"n": 0}
    reported1: list[tuple[int, float]] = []

    def _forces() -> list[np.ndarray]:
        evals["n"] += 1
        return [np.array([[1.0 if evals["n"] == 1 else 0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])]

    converged1 = run_interior_fire_relaxation(
        fmax=0.05,
        max_steps=1,
        interior_forces=_forces,
        interior_positions=lambda: [np.zeros((2, 3))],
        apply_interior_positions=lambda _p: None,
        on_converged=lambda step, fmax_val: reported1.append((step, fmax_val)),
    )
    assert converged1 is True
    assert evals["n"] == 2
    assert reported1 == [(1, pytest.approx(0.01))]


def test_run_interior_fire_relaxation_converges_and_reports_callbacks() -> None:
    state = [np.array([[1.0, -0.5, 0.25]])]
    iters: list[int] = []
    done: list[tuple[int, float]] = []
    ok = run_interior_fire_relaxation(
        fmax=1e-3,
        max_steps=80,
        interior_forces=lambda: [-2.0 * frame for frame in state],
        interior_positions=lambda: state,
        apply_interior_positions=lambda upd: state.__setitem__(slice(None), upd),
        on_iteration=iters.append,
        on_converged=lambda step, fmax: done.append((step, fmax)),
    )
    assert ok is True
    assert len(iters) > 0
    assert len(done) == 1
    assert done[0][1] < 1e-3
    np.testing.assert_allclose(state[0], 0.0, atol=1e-3)

    state_custom = np.array([[0.1, -0.05, 0.0]], dtype=np.float64)
    ok_custom = run_interior_fire_relaxation(
        fmax=1e-3,
        max_steps=60,
        interior_forces=lambda: [-2.0 * state_custom],
        interior_positions=lambda: [state_custom.copy()],
        apply_interior_positions=lambda new_p: state_custom.__setitem__(slice(None), new_p[0]),
        fire_params=prepare_band_fire_params({"dt": 0.2, "maxstep": 0.1}),
    )
    assert ok_custom is True
    assert np.linalg.norm(state_custom) < 1e-3


def test_run_interior_fire_relaxation_empty_and_non_finite_forces() -> None:
    empty_ok = run_interior_fire_relaxation(
        fmax=1e-2,
        max_steps=5,
        interior_forces=list,
        interior_positions=list,
        apply_interior_positions=lambda _u: None,
    )
    assert empty_ok is False

    with pytest.raises(RuntimeError, match="Non-finite forces"):
        run_interior_fire_relaxation(
            fmax=1e-2,
            max_steps=5,
            interior_forces=lambda: [np.full((1, 3), np.nan)],
            interior_positions=lambda: [np.zeros((1, 3))],
            apply_interior_positions=lambda _u: None,
        )


def test_normalize_flat_tangent_and_compute_neb_forces_non_finite_energies() -> None:
    np.testing.assert_array_equal(normalize_flat_tangent(np.array([1e-14, 0.0, 0.0])), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        compute_neb_forces(
            [np.zeros((2, 3)), np.ones((2, 3)), 2.0 * np.ones((2, 3))],
            [0.0, float("nan"), 0.0],
            [np.zeros((2, 3))] * 3,
            k=1.0,
            climb=True,
        )

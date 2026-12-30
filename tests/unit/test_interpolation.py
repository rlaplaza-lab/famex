"""Unit tests for linear, geodesic, and IDPP interpolation strategies."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.mep.neb import IDPP
from scipy.spatial.distance import cdist

from famex.interpolation.strategies import (
    GeodesicInterpolation,
    IDPPInterpolation,
    LinearInterpolation,
    _separate_overlapping_atoms,
    get_interpolation_strategy,
    idpp_energy_and_forces,
)
from tests.constants import TIGHT_TOL

INTERP_ITERATIVE_TOL = 1e-3


def _bent_triatomic_endpoints() -> tuple[np.ndarray, np.ndarray]:
    start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    end = np.array([[0.0, 0.0, 0.0], [-1.0, 0.4, 0.0], [-0.4, -1.1, 0.0]])
    return start, end


def _interior_distance_rms_error(
    path: list[np.ndarray], start: np.ndarray, end: np.ndarray
) -> float:
    d_start, d_end = cdist(start, start), cdist(end, end)
    tri = np.triu_indices(start.shape[0], k=1)
    sq_errors = []
    for idx in range(1, len(path) - 1):
        alpha = idx / (len(path) - 1)
        diff = cdist(path[idx], path[idx])[tri] - ((1.0 - alpha) * d_start + alpha * d_end)[tri]
        sq_errors.append(float(np.mean(diff * diff)))
    return float(np.sqrt(np.mean(sq_errors)))


class TestInterpolationStrategies:
    def test_linear_continuity_and_system_sizes(self):
        interp = LinearInterpolation()
        start, end = _bent_triatomic_endpoints()
        path = interp.interpolate(start, end, npoints=10)
        assert np.allclose(path[0], start) and np.allclose(path[-1], end)
        for idx, frame in enumerate(path):
            alpha = idx / (len(path) - 1)
            assert np.allclose(frame, (1.0 - alpha) * start + alpha * end)

        path_1 = interp.interpolate(np.zeros((1, 3)), np.ones((1, 3)), npoints=5)
        assert len(path_1) == 5 and path_1[0].shape == (1, 3)

    def test_geodesic_improves_distances_and_refines_coordinates(self):
        start, end = _bent_triatomic_endpoints()
        lin_path = LinearInterpolation().interpolate(start, end, npoints=5)
        geo = GeodesicInterpolation()
        geo_path = geo.interpolate(start, end, npoints=5)
        assert len(geo_path) == 5
        assert geo.last_converged is not None
        assert np.allclose(geo_path[0], start, atol=TIGHT_TOL[1])
        assert np.allclose(geo_path[-1], end, atol=TIGHT_TOL[1])
        assert _interior_distance_rms_error(
            geo_path, start, end
        ) < 0.25 * _interior_distance_rms_error(lin_path, start, end)
        for frame in geo_path[1:-1]:
            dmat = cdist(frame, frame)
            np.fill_diagonal(dmat, np.inf)
            assert float(dmat.min()) > 0.7

        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        refined, converged = GeodesicInterpolation()._refine_coordinates(
            coords.copy(), np.array([[0.0, 2.0], [2.0, 0.0]]), max_iter=5
        )
        assert converged is True
        assert abs(np.linalg.norm(refined[1] - refined[0]) - 2.0) < 1e-6

    def test_idpp_improves_distances_and_handles_180_rot_and_2d(self):
        start, end = _bent_triatomic_endpoints()
        lin_path = LinearInterpolation().interpolate(start, end, npoints=5)
        idpp_path = IDPPInterpolation().interpolate(start, end, npoints=5)
        assert np.allclose(idpp_path[0], start, atol=TIGHT_TOL[1])
        assert np.allclose(idpp_path[-1], end, atol=TIGHT_TOL[1])

        def _total_obj(p: list[np.ndarray]) -> float:
            d0, d1 = cdist(start, start), cdist(end, end)
            return sum(
                idpp_energy_and_forces(p[i], (1 - i / 4.0) * d0 + (i / 4.0) * d1)[0]
                for i in range(1, 4)
            )

        assert _total_obj(idpp_path) < 0.05 * _total_obj(lin_path)

        # 180-degree collinear rotation stays finite and non-overlapping
        rot_s = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        rot_e = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        rot_path = IDPPInterpolation().interpolate(rot_s, rot_e, npoints=5)
        assert all(
            np.isfinite(f).all() and float(np.linalg.norm(f[1] - f[0])) > 0.1 for f in rot_path
        )

        # 2D coordinate support
        s2d = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        e2d = np.array([[0.0, 0.0], [0.0, 1.0], [-1.0, 1.0]])
        p2d = IDPPInterpolation(steps=20).interpolate(s2d, e2d, npoints=5)
        assert len(p2d) == 5 and all(f.shape == (3, 2) and np.isfinite(f).all() for f in p2d)
        assert np.allclose(p2d[0], s2d) and np.allclose(p2d[-1], e2d)

    @pytest.mark.parametrize(
        ("name", "expected_cls"),
        [
            ("linear", LinearInterpolation),
            ("LINEAR", LinearInterpolation),
            ("Linear", LinearInterpolation),
            ("geodesic", GeodesicInterpolation),
            ("idpp", IDPPInterpolation),
        ],
    )
    def test_get_interpolation_strategy(self, name, expected_cls):
        assert isinstance(get_interpolation_strategy(name), expected_cls)

    def test_get_interpolation_strategy_unknown(self):
        with pytest.raises(ValueError, match="Unknown interpolation method"):
            get_interpolation_strategy("unknown_method")

    @pytest.mark.parametrize(
        ("method", "tol"),
        [("linear", 1e-12), ("geodesic", INTERP_ITERATIVE_TOL), ("idpp", 1e-12)],
    )
    def test_all_methods_endpoints_length_and_validation(self, method, tol):
        strategy = get_interpolation_strategy(method)
        start, end = _bent_triatomic_endpoints()
        path = strategy.interpolate(start, end, npoints=7)
        assert len(path) == 7
        assert np.allclose(path[0], start, atol=tol) and np.allclose(path[-1], end, atol=tol)

        for npoints in (3, 5):
            assert (
                len(strategy.interpolate(np.zeros((1, 3)), np.ones((1, 3)), npoints=npoints))
                == npoints
            )

        with pytest.raises(ValueError, match="matching shapes"):
            strategy.interpolate(np.zeros((2, 3)), np.zeros((3, 3)), npoints=4)
        for bad_npoints in (1, 3.5, True):
            with pytest.raises(ValueError, match="npoints must be an integer >= 2"):
                strategy.interpolate(
                    np.zeros((2, 3)),
                    np.ones((2, 3)),
                    npoints=bad_npoints,  # type: ignore[arg-type]
                )

    def test_geodesic_large_system_stays_bounded(self):
        rng = np.random.default_rng(42)
        start = rng.normal(scale=10.0, size=(80, 3))
        end = start + rng.normal(scale=0.3, size=(80, 3))
        path = GeodesicInterpolation().interpolate(start, end, npoints=4)
        assert np.array_equal(path[0], start) and np.array_equal(path[-1], end)
        assert all(np.isfinite(f).all() and float(np.max(np.abs(f - start))) < 5.0 for f in path)

    def test_idpp_energy_forces_match_ase_and_overlap_safety(self):
        rng = np.random.default_rng(42)
        positions = rng.normal(size=(5, 3))
        target = rng.uniform(0.8, 2.5, size=(5, 5))
        target = 0.5 * (target + target.T)
        np.fill_diagonal(target, 0.0)

        atoms = Atoms("H" * 5, positions=positions)
        atoms.calc = IDPP(target, mic=False)
        energy, forces = idpp_energy_and_forces(positions, target)
        assert energy == pytest.approx(atoms.get_potential_energy())
        np.testing.assert_allclose(forces, atoms.get_forces(), atol=1e-12)

        # Overlapping atoms stay bounded
        e_ov, f_ov = idpp_energy_and_forces(
            np.array([[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])
        )
        assert (
            np.isfinite(e_ov)
            and np.all(np.isfinite(f_ov))
            and abs(e_ov) < 1e12
            and float(np.max(np.abs(f_ov))) < 1e12
        )

        # Frozen mask respected by overlap separator
        coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        fmask = np.array([[True, True, True], [True, True, True], [False, False, False]])
        np.testing.assert_array_equal(
            _separate_overlapping_atoms(coords, seed=42, frozen_mask=fmask), coords
        )

        # prepare_band_fire_params validates bools/canonical nmin; run_interior_fire_relaxation relaxes band.
        from famex.interpolation.band_fire import (
            prepare_band_fire_params,
            run_interior_fire_relaxation,
        )

        for bad_kw, match in (({"dt": True}, "dt"), ({"nmin": True}, "nmin")):
            with pytest.raises(ValueError, match=match):
                prepare_band_fire_params(bad_kw)
        kw = {"Nmin": 5, "nmin": 3}
        params = prepare_band_fire_params(kw, ndim=2)
        assert params["nmin"] == 3 and params["atom_ndim"] == 2 and kw == {"Nmin": 5}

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
        assert ok is True and len(iters) > 0 and len(done) == 1 and done[0][1] < 1e-3
        np.testing.assert_allclose(state[0], 0.0, atol=1e-3)
        assert (
            run_interior_fire_relaxation(
                fmax=1e-2,
                max_steps=5,
                interior_forces=list,
                interior_positions=list,
                apply_interior_positions=lambda _u: None,
            )
            is False
        )
        with pytest.raises(RuntimeError, match="Non-finite forces"):
            run_interior_fire_relaxation(
                fmax=1e-2,
                max_steps=5,
                interior_forces=lambda: [np.full((1, 3), np.nan)],
                interior_positions=lambda: [np.zeros((1, 3))],
                apply_interior_positions=lambda _u: None,
            )

    def test_idpp_logs_warning_when_steps_exhausted_without_converging(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        start, end = _bent_triatomic_endpoints()
        idpp = IDPPInterpolation(fmax=1e-6, steps=1)
        lin_path = LinearInterpolation().interpolate(start, end, npoints=5)
        d0, d1 = cdist(start, start), cdist(end, end)
        targets = [(1.0 - i / 4.0) * d0 + (i / 4.0) * d1 for i in range(5)]

        with caplog.at_level(logging.WARNING, logger="famex.interpolation.strategies"):
            converged = idpp._relax_path([frame.copy() for frame in lin_path], targets)
        assert converged is False
        assert any("did not converge" in rec.message for rec in caplog.records)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="famex.interpolation.strategies"):
            path = idpp.interpolate(start, end, npoints=5)
        assert len(path) == 5
        assert idpp.last_converged is False
        assert any("did not converge" in rec.message for rec in caplog.records)

        idpp_conv = IDPPInterpolation()
        assert idpp_conv.last_converged is None
        idpp_conv.interpolate(start, end, npoints=5)
        assert idpp_conv.last_converged is True
        with pytest.raises(ValueError, match="npoints must be an integer >= 2"):
            idpp_conv.interpolate(start, end, npoints=1)
        assert idpp_conv.last_converged is None

    @pytest.mark.parametrize("method", ["linear", "geodesic", "idpp"])
    def test_interpolate_respects_frozen_mask_and_rejects_bad_masks(self, method: str) -> None:
        start, end = _bent_triatomic_endpoints()
        strat = get_interpolation_strategy(method)
        # 1D mask freezing atom 0 (same coordinate in start and end)
        mask_1d = np.array([True, False, False])
        path_1d = strat.interpolate(start, end, npoints=5, frozen_mask=mask_1d)
        for frame in path_1d:
            np.testing.assert_allclose(frame[0], start[0], atol=1e-12)

        # 2D mask freezing atom 0 and z-axis of all atoms
        mask_2d = np.array([[True, True, True], [False, False, True], [False, False, True]])
        path_2d = strat.interpolate(start, end, npoints=5, frozen_mask=mask_2d)
        for frame in path_2d:
            np.testing.assert_allclose(frame[0], start[0], atol=1e-12)
            np.testing.assert_allclose(frame[:, 2], 0.0, atol=1e-12)

        # All-frozen mask keeps every frame finite
        all_frozen = np.ones(start.shape, dtype=bool)
        path_all = strat.interpolate(start, end, npoints=4, frozen_mask=all_frozen)
        assert len(path_all) == 4 and all(np.all(np.isfinite(f)) for f in path_all)

        # Invalid shape or dtype raises ValueError
        with pytest.raises(ValueError, match="frozen_mask"):
            strat.interpolate(start, end, npoints=4, frozen_mask=np.array([True, False]))
        with pytest.raises(ValueError, match="frozen_mask"):
            strat.interpolate(start, end, npoints=4, frozen_mask=np.array([1, 0, 0]))

    def test_path_interpolate_strategy_propagates_non_convergence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ase import Atoms

        from famex.core.explorer import Explorer
        from famex.io.path_manager import PathManager
        from famex.strategies.interpolate import PathInterpolateStrategy

        start, end = _bent_triatomic_endpoints()
        a0, a1 = Atoms("OHH", positions=start), Atoms("OHH", positions=end)
        exp = Explorer([a0, a1], backend="mock", target="path", strategy="interpolate")

        def _non_converged_interp(self, npoints=10, method="idpp"):
            _ = (npoints, method)
            self.last_converged = False
            return list(self.structures)

        monkeypatch.setattr(PathManager, "interpolate", _non_converged_interp)
        res = PathInterpolateStrategy(exp).run([a0, a1], npoints=5, method="idpp")
        assert res["converged"] is False

"""Unit tests for the Growing String Method (DE-GSM) strategy."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from famex.core.explorer import Explorer
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy
from famex.strategies.local import LocalMinimaStrategy, LocalTSStrategy
from tests.constants import QUICK_STEPS_EXTENDED, VERY_LOOSE_FMAX
from tests.helpers import ConstantForceCalculator, QuadraticCalculator, h2_atoms


def _h2_pair(r_start: float = 0.7, r_end: float = 1.5) -> tuple[Atoms, Atoms]:
    return h2_atoms(r_start), h2_atoms(r_end)


def _bare_string(max_nodes: int = 9) -> MultiStructureGrowingStringStrategy:
    """Strategy object with string geometry only; no explorer or calculator."""
    gsm = MultiStructureGrowingStringStrategy(explorer=None)
    gsm.max_nodes = max_nodes
    gsm.sk = 1.0 / max(max_nodes - 1, 1)
    gsm._perp_max_step = 0.05
    return gsm


class TestGrowingStringMethod:
    def test_growing_string_basic_full_growth_and_convergence(self):
        """Regression (Bug 1.1 & 1.2): grows full string on >0.70 Å path and converges."""
        reactant, product = _h2_pair(0.7, 1.8)
        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="growing_string"
        )
        result = explorer.run(
            npoints=8,
            fmax=VERY_LOOSE_FMAX,
            steps=30,
            step_size=0.1,
            distance_threshold=0.05,
            optimize_endpoints=False,
            refine_ts=False,
        )

        assert result["strategy"] == "ts:growing_string"
        assert isinstance(result["optimized_atoms"], Atoms)
        assert len(result["trajectory"]) == 8
        assert len(result["forward_string"]) >= 1
        assert len(result["backward_string"]) >= 1
        assert result["strings_met"] is True
        assert result["converged"] is True

    def test_perp_thresh_defaults_to_fmax_preventing_deadlock(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Regression (Bug 1.2): fmax > 0.05 must not deadlock at 6 nodes due to 0.05 perp_thresh."""
        reactant, product = _h2_pair(0.7, 1.5)
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
            symmetry=False,
        )
        # Constant perpendicular force of 0.25 eV/Å: exceeds 0.05, but is below fmax=0.5.
        calc = ConstantForceCalculator([[0.0, 0.25, 0.0], [0.0, 0.25, 0.0]])
        monkeypatch.setattr(
            explorer,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
        )
        strategy = MultiStructureGrowingStringStrategy(explorer)
        result = strategy.run(
            [reactant, product],
            npoints=8,
            fmax=0.5,
            steps=15,
            optimize_endpoints=False,
            refine_ts=False,
        )
        assert len(result["trajectory"]) == 8
        assert result["strings_met"] is True
        assert result["converged"] is True

    def test_optimize_endpoints_forwards_verbose_and_steps(self):
        """Regression (Bug 1.6): verbose and caller steps are forwarded to LocalMinimaStrategy."""
        reactant, product = _h2_pair()
        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="growing_string", verbose=0
        )
        seen_kwargs: list[dict[str, object]] = []
        orig_run = LocalMinimaStrategy.run

        def _spy_minima_run(self, atoms_list, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return orig_run(self, atoms_list, **kwargs)

        with patch.object(LocalMinimaStrategy, "run", _spy_minima_run):
            MultiStructureGrowingStringStrategy(explorer).run(
                [reactant, product],
                npoints=4,
                steps=7,
                optimize_endpoints=True,
                refine_ts=False,
                verbose=0,
            )
        assert len(seen_kwargs) == 1
        assert seen_kwargs[0]["verbose"] == 0
        assert seen_kwargs[0]["steps"] == 7

    def test_growing_string_validation_and_mock_refinement_rejected(self):
        reactant, product = _h2_pair()
        with pytest.raises(ValueError, match=r"requires multiple structures.*at least 2"):
            Explorer(reactant, backend="mock", target="ts", strategy="growing_string").run()

        mid = h2_atoms(1.0)
        with pytest.raises(ValueError, match="exactly 2 Atoms objects"):
            Explorer(
                [reactant, mid, product], backend="mock", target="ts", strategy="growing_string"
            ).run()

        with pytest.raises(ValueError, match="not suitable for transition state"):
            Explorer(
                [reactant, product], backend="mock", target="ts", strategy="growing_string"
            ).run(
                npoints=8,
                fmax=VERY_LOOSE_FMAX,
                steps=QUICK_STEPS_EXTENDED,
                optimize_endpoints=False,
                refine_ts=True,
            )


class TestGrowingStringGeometry:
    def test_rf_refreshed_after_left_insert_and_right_frontier_advances(self):
        left = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        mid = Atoms("H", positions=[[5.0, 0.0, 0.0]])
        right = Atoms("H", positions=[[10.0, 0.0, 0.0]])
        gsm = _bare_string()
        gsm.left_string, gsm.right_string = [left], [right, mid]
        gsm._set_images_from_strings()

        stale_rf = len(gsm.left_string)
        gsm.left_string.append(gsm.get_new_image(len(gsm.left_string) - 1))
        gsm._set_images_from_strings()
        rf_ind = len(gsm.left_string)
        assert rf_ind == stale_rf + 1
        assert float(gsm.get_new_image(stale_rf).positions[0, 0]) < float(
            gsm.get_new_image(rf_ind).positions[0, 0]
        )

        # Right frontier moves away from product toward left frontier
        reactant = Atoms("H3", positions=[[0.0, 0.0, 0.0], [0.9, 0.2, 0.0], [1.6, 0.8, 0.1]])
        product = Atoms("H3", positions=[[0.2, 1.5, 0.0], [1.1, 1.6, 0.2], [2.0, 1.2, 0.4]])
        gsm2 = _bare_string()
        gsm2.left_string, gsm2.right_string = [reactant], [product]
        gsm2._set_images_from_strings()
        for side in ("left", "right", "right"):
            if side == "left":
                gsm2.left_string.append(gsm2.get_new_image(len(gsm2.left_string) - 1))
            else:
                gsm2.right_string.append(gsm2.get_new_image(len(gsm2.left_string)))
            gsm2._set_images_from_strings()
        first_right, newest, prod_node = (
            gsm2.right_string[1],
            gsm2.right_string[-1],
            gsm2.right_string[0],
        )
        assert np.linalg.norm(newest.positions - prod_node.positions) > np.linalg.norm(
            first_right.positions - prod_node.positions
        )
        assert gsm2.images[len(gsm2.left_string)] is newest

    def test_interior_tangent_blends_chords_and_reparam_anchors_product(self):
        gsm = _bare_string()
        nodes = [
            Atoms("H", positions=[p])
            for p in (
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
                [3.0, 0.0, 0.0],
            )
        ]
        gsm.left_string, gsm.right_string = nodes[:3], [nodes[4], nodes[3]]
        gsm._set_images_from_strings()
        gsm._last_energies = [0.0, 1.0, 0.0, 0.0, 0.0]

        tangent = gsm.get_tangent(1)
        expected = (nodes[2].positions - nodes[0].positions).ravel()
        expected /= np.linalg.norm(expected)
        assert tangent == pytest.approx(expected)

        gsm2 = _bare_string(max_nodes=11)
        r_nodes = [Atoms("H", positions=[[x, 0.0, 0.0]]) for x in (0.0, 1.0, 8.0, 10.0)]
        gsm2.left_string, gsm2.right_string = [r_nodes[0], r_nodes[1]], [r_nodes[3], r_nodes[2]]
        gsm2._set_images_from_strings()
        assert list(gsm2.full_string_image_inds) == [0, 1, 9, 10]
        gsm2.reparam_cart(gsm2.sk * gsm2.full_string_image_inds)
        assert float(r_nodes[1].positions[0, 0]) == pytest.approx(1.0, abs=1e-6)
        assert float(r_nodes[2].positions[0, 0]) == pytest.approx(9.0, abs=1e-6)
        assert float(r_nodes[3].positions[0, 0]) == pytest.approx(10.0)

    def test_optional_none_kwargs_and_local_optimizer_forwarding(self):
        reactant, product = _h2_pair()
        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="growing_string"
        )
        strategy = MultiStructureGrowingStringStrategy(explorer)
        with pytest.raises(ValueError, match="fmax must be positive and finite"):
            strategy.run([reactant, product], npoints=4, steps=1, fmax=None, refine_ts=False)  # type: ignore[arg-type]

        captured: list[dict] = []

        def _fake_ts_run(_self, atoms_list, **kwargs):
            captured.append(dict(kwargs))
            return {
                "optimized_atoms": atoms_list[0].copy(),
                "converged": True,
                "steps_taken": 1,
                "frequency_analysis": {"is_ts": True, "n_imaginary_frequencies": 1},
            }

        init_hess = np.eye(6)
        with (
            patch("famex.strategies.helpers.validate_ts_optimization_setup"),
            patch.object(LocalTSStrategy, "run", _fake_ts_run),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=4,
                steps=2,
                perp_thresh=None,
                ts_refinement_fmax=None,
                ts_refinement_steps=None,
                local_optimizer_name="sella",
                optimize_endpoints=False,
                refine_ts=True,
                verbose=0,
                initial_hessian=init_hess,
                cleanup_frequencies=True,
            )

        assert result["converged"] is True
        assert captured
        assert captured[0]["local_optimizer_name"] == "sella"
        assert captured[0]["verbose"] == 0
        assert captured[0]["cleanup_frequencies"] is True
        np.testing.assert_array_equal(captured[0]["initial_hessian"], init_hess)

    def test_right_frontier_checks_pre_insertion_force_index(self):
        gsm = _bare_string(max_nodes=8)
        gsm.perp_thresh_relaxed = 0.05
        gsm.reparam_check = "rms"
        gsm.reparam_in = 10

        nodes = [Atoms("H", positions=[[float(x), 0.0, 0.0]]) for x in (0.0, 1.0, 4.0, 5.0)]
        gsm.left_string, gsm.right_string = [nodes[0], nodes[1]], [nodes[3], nodes[2]]
        gsm._set_images_from_strings()
        gsm._last_forces = [
            np.array([[0.0, 0.0, 0.0]]),
            np.array([[0.0, 0.001, 0.0]]),
            np.array([[0.0, 10.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0]]),
        ]
        gsm.reparametrize(perp_thresh=0.05, reparam_every=10, reparam_every_full=10)
        assert len(gsm.left_string) == 3
        assert len(gsm.right_string) == 2

    def test_perpendicular_deactivates_node_when_step_shrinks_below_min(self):
        class _AlwaysIncreasingEnergyCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                self.calls += 1
                self.results = {"energy": float(self.calls), "forces": np.array([[0.0, 5.0, 0.0]])}

        gsm = _bare_string()
        gsm.supports_batch = False
        calc = _AlwaysIncreasingEnergyCalc()
        imgs = [Atoms("H", positions=[[float(x), 0.0, 0.0]]) for x in (0.0, 1.0, 2.0)]
        for img in imgs:
            img.calc = calc
        gsm.left_string, gsm.right_string = [imgs[0], imgs[1]], [imgs[2]]
        gsm._set_images_from_strings()

        gsm.optimize_perpendicular(fmax=0.01, max_steps=100)
        assert calc.calls < 20

    def test_initial_growth_max_nodes_two_and_post_growth_reparam(self):
        reactant, product = _h2_pair()
        gsm = _bare_string(max_nodes=2)
        gsm._initialize_growth_strings(reactant, product, reparam_every=2)
        assert len(gsm.images) == 2

        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="growing_string"
        )
        strategy = MultiStructureGrowingStringStrategy(explorer)
        perp_full: list[bool] = []
        reparam_full: list[bool] = []
        orig_opt, orig_rep = strategy.optimize_perpendicular, strategy.reparam_cart

        with (
            patch.object(
                strategy,
                "optimize_perpendicular",
                side_effect=lambda fmax, max_steps=20: (
                    perp_full.append(len(strategy.images) >= strategy.max_nodes),
                    orig_opt(fmax, max_steps=max_steps),
                )[1],
            ),
            patch.object(
                strategy,
                "reparam_cart",
                side_effect=lambda desired: (
                    reparam_full.append(len(strategy.images) >= strategy.max_nodes),
                    orig_rep(desired),
                )[1],
            ),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=4,
                steps=4,
                fmax=1e-9,
                reparam_every=1,
                reparam_every_full=2,
                optimize_endpoints=False,
                refine_ts=False,
            )

        assert any(perp_full)
        assert any(reparam_full)
        assert result["steps_taken"] >= 1

    def test_validate_ts_and_calculate_frequencies_avoids_double_hessian(self):
        reactant, product = _h2_pair()
        explorer = Explorer(
            [reactant, product], backend="mock", target="ts", strategy="growing_string"
        )
        full_freq = {
            "is_ts": True,
            "frequencies": [-200.0, 100.0],
            "thermodynamic_properties": {"free_energy_correction": 0.123},
            "n_imaginary_frequencies": 1,
            "ts_analysis": {"is_transition_state": True, "n_imaginary_frequencies": 1},
        }
        explorer.calculate_frequencies = MagicMock(return_value=full_freq)  # type: ignore[method-assign]
        strategy = MultiStructureGrowingStringStrategy(explorer)
        with patch(
            "famex.strategies.helpers.validate_ts_structure",
            side_effect=AssertionError("validate_ts_structure must not run a second Hessian"),
        ):
            result = strategy.run(
                [reactant, product],
                npoints=4,
                steps=1,
                optimize_endpoints=False,
                refine_ts=False,
                validate_ts=True,
                calculate_frequencies=True,
            )

        explorer.calculate_frequencies.assert_called_once()
        assert result["free_energy_correction"] == pytest.approx(0.123)
        assert result["ts_validation"]["is_transition_state"] is True

    def test_fully_grown_tangent_simultaneous_reparam_and_peak_ranking(self) -> None:
        gs = _bare_string(max_nodes=5)
        imgs = [h2_atoms(x) for x in (0.0, 0.2, 0.9, 1.7, 2.0)]
        for idx, e_val in enumerate((0.0, 0.4, 1.2, 0.5, 0.1)):
            imgs[idx].calc = QuadraticCalculator(k=e_val + 0.1)
        gs.left_string, gs.right_string = [imgs[0], imgs[1], imgs[2]], [imgs[4], imgs[3]]
        gs._set_images_from_strings()
        assert len(gs.images) >= gs.max_nodes

        t2 = gs.get_tangent(2)
        assert np.linalg.norm(t2) == pytest.approx(1.0)
        assert abs(float(t2.reshape(-1, 3)[1, 0])) > 0.99

        gs.reparam_cart(np.linspace(0.0, 1.0, len(gs.images)))
        spacings = [
            float(np.linalg.norm(gs.images[i + 1].positions - gs.images[i].positions))
            for i in range(len(gs.images) - 1)
        ]
        np.testing.assert_allclose(spacings, [0.5, 0.5, 0.5, 0.5], atol=1e-12)
        from famex.io.path_manager import PathManager

        ranked = PathManager.rank_ts_candidate_indices([0.0, 0.9, 0.4, 0.85, 0.1])
        assert (ranked[0][0], ranked[1][0]) == (1, 3)

    def test_unconverged_perp_and_undergrown_strings_report_converged_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fully grown with unconverged perp -> strings_met=True, converged=False; under-grown -> both False."""
        reactant = h2_atoms()
        product = Atoms("H2", positions=[[6.0, 0.0, 0.0], [6.74, 0.0, 0.0]])
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
            symmetry=False,
        )
        calc = ConstantForceCalculator([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        monkeypatch.setattr(
            explorer,
            "_create_and_attach_calculator",
            lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
        )

        res_full = MultiStructureGrowingStringStrategy(explorer).run(
            [reactant, product],
            npoints=5,
            steps=4,
            fmax=0.05,
            distance_threshold=0.05,
            optimize_endpoints=False,
            refine_ts=False,
            require_ts=False,
        )
        assert res_full["strings_met"] is True
        assert res_full["converged"] is False

        res_short = MultiStructureGrowingStringStrategy(explorer).run(
            [reactant, product],
            npoints=10,
            steps=1,
            fmax=0.05,
            perp_thresh_relaxed=0.01,
            distance_threshold=0.05,
            optimize_endpoints=False,
            refine_ts=False,
            require_ts=False,
        )
        assert res_short["strings_met"] is False
        assert res_short["converged"] is False

    def test_gsm_holonomic_tangent_and_perp_max_steps_forwarding(self) -> None:
        from tests.helpers import constrained_ohh_band

        gsm_proj = MultiStructureGrowingStringStrategy(explorer=None)
        gsm_proj.images = constrained_ohh_band(QuadraticCalculator(k=3.0))
        perp_force, _ = gsm_proj._perpendicular_force(1, np.ones((3, 3)), energies=[0.1, 0.5, 0.2])
        np.testing.assert_allclose(perp_force[0], 0.0, atol=1e-13)
        assert abs(float(perp_force[1, 1])) < 1e-11

        r, p = _h2_pair(0.74, 1.30)
        gsm = MultiStructureGrowingStringStrategy(
            Explorer([r, p], backend="mock", cleanup_frequencies=True)
        )
        seen_steps: list[int] = []
        orig_opt = gsm.optimize_perpendicular
        gsm.optimize_perpendicular = lambda fmax, max_steps=20: (  # type: ignore[method-assign]
            seen_steps.append(max_steps),
            orig_opt(fmax, max_steps=max_steps),
        )[1]
        res_gsm = gsm.run(
            [r, p], npoints=4, steps=1, perp_max_steps=3, optimize_endpoints=False, refine_ts=False
        )
        assert seen_steps == [3]
        assert "frequency_analysis" in res_gsm
        assert len(res_gsm["frequency_analysis"]["frequencies"]) == 1

        # Regression: non-LBFGS explorer.optimizer_kwargs must not crash GSM endpoint LBFGS.
        exp_kw = Explorer(
            [r, p],
            backend="mock",
            target="ts",
            strategy="growing_string",
            optimizer_kwargs={"trust_radius": 0.2},
            verbose=0,
        )
        res_ep = MultiStructureGrowingStringStrategy(exp_kw).run(
            [r, p], npoints=4, steps=1, optimize_endpoints=True, refine_ts=False
        )
        assert len(res_ep["trajectory"]) >= 2

        # Regression: right_size==0 produces empty right indices; NaN forces do not falsely converge.
        gs_empty_r = _bare_string(max_nodes=5)
        gs_empty_r.left_string = [r.copy(), p.copy()]
        gs_empty_r.right_string = []
        np.testing.assert_array_equal(gs_empty_r.full_string_image_inds, [0, 1])

        nan_exp = Explorer(
            [r, p], backend="mock", target="ts", strategy="growing_string", symmetry=False
        )
        nan_calc = ConstantForceCalculator(np.full((2, 3), np.nan), energy=0.0)
        nan_exp._create_and_attach_calculator = lambda a, **_kw: (
            setattr(a, "calc", nan_calc) or nan_calc
        )  # type: ignore[method-assign]
        res_nan = MultiStructureGrowingStringStrategy(nan_exp).run(
            [r, p], npoints=4, steps=2, optimize_endpoints=False, refine_ts=False, require_ts=False
        )
        assert res_nan["converged"] is False

    def test_all_nan_interior_energies_raises_runtime_error(self) -> None:
        """All-NaN interior energies raise RuntimeError even when endpoint energies are finite."""

        class _FiniteEndpointsNaNInteriorCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                assert atoms is not None
                dist = float(atoms.get_distance(0, 1))
                if dist <= 0.75 or dist >= 1.45:
                    self.results = {"energy": -1.0, "forces": np.zeros((2, 3), dtype=float)}
                else:
                    self.results = {
                        "energy": float("nan"),
                        "forces": np.full((2, 3), np.nan, dtype=float),
                    }

        reactant, product = _h2_pair(0.7, 1.5)
        explorer = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
            symmetry=False,
        )
        calc = _FiniteEndpointsNaNInteriorCalc()
        explorer._create_and_attach_calculator = lambda a, **_kw: setattr(a, "calc", calc) or calc  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="no finite interior TS candidate energies"):
            MultiStructureGrowingStringStrategy(explorer).run(
                [reactant, product],
                npoints=4,
                steps=2,
                optimize_endpoints=False,
                refine_ts=False,
                require_ts=False,
            )

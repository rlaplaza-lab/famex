"""Unit tests for differentiable SE(3) MLIP rigid docking (minima:dock & --dock-mode mlip)."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

import famex
from famex.cli import main
from famex.dock.potentials import DockingBiasPotential
from famex.dock.rigid_dock import RigidDockConfig, dock_complex_mlip, dock_reaction_mlip
from famex.dock.se3 import RigidBodySystem, so3_exp, super_fibonacci_rotations
from famex.embed.api import embed_smiles
from famex.io.geometry import Geometry
from famex.io.reaction import concatenate_fragments, get_bonds
from famex.io.reaction_align import align_endpoints
from famex.io.reaction_mapping import connected_components
from famex.potentials.mock_potential import MockCalculator
from famex.utils.kabsch import fibonacci_sphere, kabsch_rmsd
from tests.helpers import (
    BatchedMockCalculator,
    assert_central_fd_grad,
    pairwise_distances,
)


def _water_geom(shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Geometry:
    pos = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]) + np.asarray(shift)
    g = Geometry(atoms=["O", "H", "H"], positions=pos, charge=0, mult=1)
    g.info["bonds"] = [[0, 1], [0, 2]]
    return g


@functools.cache
def _cached_pair(r_smi: str, p_smi: str) -> tuple[Geometry, Geometry]:
    return embed_smiles(r_smi, n_conf=1, seed=0)[0], embed_smiles(p_smi, n_conf=1, seed=0)[0]


def _da_raw() -> tuple[Geometry, Geometry]:
    r, p = _cached_pair("C=CC=C.C=C", "C1CCC=CC1")
    return r.copy(), p.copy()


def _sn2_raw() -> tuple[Geometry, Geometry]:
    r, p = _cached_pair("[Cl-].CBr", "CCl.[Br-]")
    return r.copy(), p.copy()


class TestSE3KinematicsAndGradients:
    def test_samplers_produce_unit_vectors_and_proper_rotations(self) -> None:
        dirs = fibonacci_sphere(20)
        assert dirs.shape == (20, 3)
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)

        rots = super_fibonacci_rotations(24)
        assert rots.shape == (24, 3, 3)
        for r in rots:
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
            assert float(np.linalg.det(r)) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize(
        "q_vec",
        [
            np.zeros(6),
            np.array([0.2, -0.3, 0.4, 1e-6, -2e-6, 1.5e-6]),
            np.array([-0.5, 0.8, 0.1, 0.6, -0.4, 0.5]),
            np.array([0.1, 0.2, -0.3, 1.8, -1.2, 0.9]),
        ],
    )
    def test_pullback_grad_matches_central_finite_differences(self, q_vec: np.ndarray) -> None:
        pos0 = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.1, 0.2, -0.1],
                [-0.3, 1.0, 0.4],
                [3.0, 0.5, 0.0],
                [3.9, 1.2, 0.3],
                [2.7, -0.4, 0.8],
            ],
            dtype=np.float64,
        )
        sys_rb = RigidBodySystem(pos0, [[0, 1, 2], [3, 4, 5]])
        rng = np.random.default_rng(42)
        weights = rng.normal(size=(6, 3))
        target = rng.normal(size=(6, 3))

        def _q_energy_grad(q_in: np.ndarray) -> tuple[float, np.ndarray]:
            cart = sys_rb.forward(q_in)
            diff = cart - target
            e = float(0.5 * np.sum((diff * weights) ** 2) + 0.1 * np.sum(cart * weights))
            g_cart = diff * (weights**2) + 0.1 * weights
            return e, sys_rb.pullback_grad(q_in, g_cart)

        assert_central_fd_grad(_q_energy_grad, q_vec, rtol=1e-5, atol=1e-6)

    def test_recenter_preserves_positions_and_smoothly_transports_velocity(self) -> None:
        pos0 = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 1.0, 0.2], [3.2, -0.8, 0.7]]
        )
        sys_rb = RigidBodySystem(pos0, [[0, 1], [2, 3, 4]])
        q = np.array([0.4, -0.2, 0.7, 2.2, -1.1, 0.5], dtype=np.float64)
        v = np.array([0.1, -0.2, 0.3, 0.25, -0.15, 0.1], dtype=np.float64)
        before = sys_rb.forward(q)
        assert sys_rb.recenter_if_needed(q, v) is True
        np.testing.assert_allclose(q, 0.0, atol=1e-12)
        np.testing.assert_allclose(sys_rb.forward(q), before, atol=1e-12)
        assert np.all(np.isfinite(v))
        np.testing.assert_allclose(so3_exp(np.zeros(3)), np.eye(3), atol=1e-12)

    def test_docking_bias_potential_matches_central_finite_differences(self) -> None:
        pos = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.8, 0.4, 0.2], [7.5, 1.0, 0.3]],
            dtype=np.float64,
        )
        ref = pos + np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, -0.1, 0.3], [-0.4, 0.2, -0.1]]
        )
        bias = DockingBiasPotential(
            [6, 6, 6, 6],
            [[0, 1], [2, 3]],
            reactive_pairs=[(0, 3), (1, 2)],
            confinement_radii=[2.5],
            k_confine=1.2,
            reference_positions=ref,
            k_ref_tether=0.3,
        )
        assert_central_fd_grad(bias.energy_grad, pos, rtol=1e-5, atol=1e-5)

        # All-inactive geometry -> zero energy and zero gradient.
        inactive_pos = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        bias_no_tether = DockingBiasPotential(
            [1, 1, 1, 1],
            [[0, 1], [2, 3]],
            reactive_pairs=[(1, 2)],
            reactive_window_scale=(2.0, 5.0),
            confinement_radii=[10.0],
            k_confine=1.0,
        )
        e_inact, g_inact = bias_no_tether.energy_grad(inactive_pos)
        assert e_inact == 0.0
        np.testing.assert_array_equal(g_inact, np.zeros_like(inactive_pos))

        # Global SE(3) invariance when include_ref_tether=False & include_reactive=False delta.
        e_with_rxn, g_with_rxn = bias.energy_grad(
            pos, include_reactive=True, include_ref_tether=False
        )
        e_no_rxn, _g_no_rxn = bias.energy_grad(
            pos, include_reactive=False, include_ref_tether=False
        )
        assert e_with_rxn > e_no_rxn
        rot = so3_exp(np.array([0.3, -0.5, 0.7]))
        pos_rot = pos @ rot.T + np.array([1.2, -3.4, 2.1])
        e_rot, _ = bias.energy_grad(pos_rot, include_reactive=True, include_ref_tether=False)
        assert e_rot == pytest.approx(e_with_rxn, rel=1e-12, abs=1e-12)
        # Stepping along -grad into the well lowers energy.
        e_step, _ = bias.energy_grad(
            pos - 1e-3 * g_with_rxn, include_reactive=True, include_ref_tether=False
        )
        assert e_step < e_with_rxn

    @pytest.mark.parametrize(
        ("positions", "fragments", "match"),
        [
            (np.zeros((2, 2)), [[0], [1]], "shape"),
            (np.zeros((2, 3)), [[0, 1]], "at least 2 fragments"),
            (np.zeros((2, 3)), [[], [1]], "non-empty"),
            (np.zeros((2, 3)), [[0], [5]], "out of range"),
            (np.zeros((2, 3)), [[0], [-1]], "out of range"),
            (np.zeros((3, 3)), [[0, 1], [1, 2]], "disjoint"),
            (np.zeros((3, 3)), [[0, 0], [1, 2]], "duplicate"),
        ],
    )
    def test_rigid_body_system_validation_errors(
        self, positions: np.ndarray, fragments: list[list[int]], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            RigidBodySystem(positions, fragments)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"fragments": [[], [1]]}, "non-empty"),
            ({"fragments": [[0], [-1]]}, "out of range"),
            ({"fragments": [[0], [9]]}, "out of range"),
            ({"fragments": [[0, 1], [1, 2]]}, "disjoint"),
            ({"fragments": [[0, 0], [1, 2]]}, "duplicate"),
            ({"fragments": [[0, 1], [2]], "reactive_pairs": [(0, 5)]}, "out of range"),
            ({"fragments": [[0], [2]], "reactive_pairs": [(0, 1)]}, "unassigned atom"),
            ({"fragments": [[0, 1], [2]], "confinement_radii": [1.0, 2.0]}, "confinement_radii"),
            (
                {"fragments": [[0, 1], [2]], "k_ref_tether": 1.0, "reference_positions": None},
                "k_ref_tether",
            ),
            (
                {
                    "fragments": [[0, 1], [2]],
                    "k_ref_tether": 1.0,
                    "reference_positions": np.zeros((2, 3)),
                },
                "reference_positions shape",
            ),
        ],
    )
    def test_docking_bias_potential_validation_errors(
        self, kwargs: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            DockingBiasPotential([1, 1, 1], **kwargs)

    def test_so3_left_jacobian_small_angle_and_pi(self) -> None:
        from famex.dock.se3 import so3_left_jacobian

        np.testing.assert_allclose(so3_left_jacobian(np.zeros(3)), np.eye(3), atol=1e-12)
        w_lo = np.array([5e-5, 0.0, 0.0])
        w_hi = np.array([2e-4, 0.0, 0.0])
        assert float(np.max(np.abs(so3_left_jacobian(w_lo) - so3_left_jacobian(w_hi)))) < 2e-4

        w_pi = np.array([np.pi, 0.0, 0.0])
        j_pi = so3_left_jacobian(w_pi)
        assert np.all(np.isfinite(j_pi))
        dw = np.array([1e-5, -2e-5, 3e-5])
        lhs = so3_exp(w_pi + dw)
        rhs = so3_exp(j_pi @ dw) @ so3_exp(w_pi)
        np.testing.assert_allclose(lhs, rhs, atol=1e-8)

    @pytest.mark.parametrize(
        ("bad_kw", "match"),
        [
            ({"n_poses": 0}, "n_poses"),
            ({"n_refine": 0}, "n_refine"),
            ({"max_steps": -1}, "max_steps"),
            ({"fmax": 0.0}, "fmax"),
            ({"max_step": -0.1}, "max_step"),
            ({"reactive_window_scale": (2.0, 1.0)}, "reactive_window_scale"),
            ({"k_reactive": -1.0}, "k_reactive"),
            ({"clash_scale": 0.0}, "clash_scale"),
            ({"k_clash": -1.0}, "k_clash"),
            ({"k_confine": -1.0}, "k_confine"),
            ({"confinement_padding": -0.5}, "confinement_padding"),
            ({"k_ref_tether": -0.5}, "k_ref_tether"),
            ({"polish_steps": -1}, "polish_steps"),
            ({"rmsd_tol": -0.1}, "rmsd_tol"),
            ({"seed": -1}, "seed"),
        ],
    )
    def test_rigid_dock_config_validation(self, bad_kw: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            RigidDockConfig(**bad_kw)


class TestMLIPRigidDocking:
    @pytest.mark.parametrize("use_batched", [True, False])
    def test_standalone_complex_docking_preserves_strict_rigidity(self, use_batched: bool) -> None:
        calc: Any = BatchedMockCalculator() if use_batched else MockCalculator()
        assembled = concatenate_fragments(
            [_water_geom((0.0, 0.0, 0.0)), _water_geom((8.0, 0.0, 0.0))]
        )
        orig_d0 = pairwise_distances(assembled.get_positions()[:3])
        orig_d1 = pairwise_distances(assembled.get_positions()[3:6])

        cfg = RigidDockConfig(n_poses=6, n_refine=2, max_steps=15, polish_steps=5, seed=0)
        res = dock_complex_mlip(assembled, calculator=calc, config=cfg)

        assert len(res.poses) >= 1
        assert isinstance(res.converged, bool)
        assert res.best_atoms.info["dock_mode"] == "mlip"
        assert res.interaction_energies is not None
        assert res.fragment_energies is not None
        assert len(res.fragment_energies) == 2
        if use_batched:
            assert calc.batch_calls > 0

        docked_pos = res.best_atoms.get_positions()
        np.testing.assert_allclose(pairwise_distances(docked_pos[:3]), orig_d0, atol=1e-10)
        np.testing.assert_allclose(pairwise_distances(docked_pos[3:6]), orig_d1, atol=1e-10)
        com_dist = float(
            np.linalg.norm(docked_pos[3:6].mean(axis=0) - docked_pos[0:3].mean(axis=0))
        )
        assert com_dist < 6.5

    def test_three_fragment_docking_and_minima_dock_strategy(self, tmp_path: Path) -> None:
        w1, w2, w3 = (
            _water_geom((0.0, 0.0, 0.0)),
            _water_geom((5.0, 0.0, 0.0)),
            _water_geom((10.0, 0.0, 0.0)),
        )
        trimer = concatenate_fragments([w1, w2, w3])
        exp = famex.Explorer(atoms=trimer, backend="mock", target="minima", strategy="dock")
        assert exp.explain_run()["valid"] is True
        res = exp.run(n_poses=5, n_refine=2, steps=15, fmax=5.0, polish_steps=5)
        assert res["converged"] is True
        assert len(res["poses"]) >= 1
        pos = res["optimized_atoms"].get_positions()
        for frag in ([0, 1, 2], [3, 4, 5], [6, 7, 8]):
            np.testing.assert_allclose(
                pairwise_distances(pos[frag]),
                pairwise_distances(trimer.get_positions()[frag]),
                atol=1e-10,
            )

        f1, f2, out_xyz = tmp_path / "w1.xyz", tmp_path / "w2.xyz", tmp_path / "docked.xyz"
        famex.write_geometry(w1, f1)
        famex.write_geometry(w2, f2)
        cli_res = CliRunner().invoke(
            main,
            [
                "minima",
                "--strategy",
                "dock",
                str(f1),
                str(f2),
                "--backend",
                "mock",
                "--n-poses",
                "6",
                "--n-refine",
                "2",
                "--steps",
                "20",
                "--fmax",
                "5.0",
                "--output",
                str(out_xyz),
            ],
        )
        assert cli_res.exit_code == 0, cli_res.output
        assert out_xyz.exists()

    def test_bilateral_reaction_docking_anchors_largest_fragment_and_sorts_indices(self) -> None:
        calc = BatchedMockCalculator()
        r_geom, p_geom = _sn2_raw()

        cfg = RigidDockConfig(n_poses=5, n_refine=2, max_steps=12, polish_steps=5, seed=0)
        aligned = align_endpoints(
            [r_geom, p_geom], dock_mode="mlip", calculator=calc, dock_config=cfg
        )
        assert len(aligned) == 2
        r_docked, p_docked = aligned
        assert list(r_docked.get_chemical_symbols()) == list(p_docked.get_chemical_symbols())
        assert r_docked.info["dock_mode"] == "mlip"
        assert p_docked.info["dock_mode"] == "mlip"
        assert r_docked.info["formed_bonds"]
        assert r_docked.info["broken_bonds"]

        for side in (r_docked, p_docked):
            assert len(connected_components(len(side), get_bonds(side))) == 2

        c_idx = r_docked.get_chemical_symbols().index("C")
        assert float(np.linalg.norm(r_docked.positions[c_idx] - p_docked.positions[c_idx])) < 1.5

    def test_deferred_dock_mode_mlip_in_explorer_and_dry_run(self) -> None:
        r_geom, p_geom = _da_raw()
        aligned = align_endpoints([r_geom, p_geom])

        exp = famex.Explorer(
            atoms=aligned,
            backend="mock",
            target="path",
            strategy="interpolate",
            dock_mode="mlip",
            dock_config=RigidDockConfig(n_poses=4, n_refine=2, max_steps=10, polish_steps=4),
        )
        info = exp.explain_run()
        assert info["valid"] is True
        assert "MLIP-dock" in str(info["notes"])
        assert aligned[0].info.get("dock_mode") != "mlip"

        res = exp.run(npoints=5, method="linear")
        assert res["converged"] is True
        assert exp.atoms_list[0].info.get("dock_mode") == "mlip"

        calc = BatchedMockCalculator()
        direct = dock_reaction_mlip(
            aligned[0],
            aligned[1],
            calculator=calc,
            config=RigidDockConfig(n_poses=4, n_refine=2, max_steps=10, polish_steps=4),
        )
        assert direct.best_atoms.info["dock_mode"] == "mlip"
        assert isinstance(direct.converged, bool)

        # Regression: k_ref_tether aligns reference onto fixed fragment 0's local frame.
        from ase.calculators.calculator import Calculator, all_changes

        class _ZeroCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(
                self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
            ):
                super().calculate(atoms, properties, system_changes)
                self.results = {"energy": 0.0, "forces": np.zeros((len(self.atoms), 3))}

        w_ref = concatenate_fragments([_water_geom((0.0, 0.0, 0.0)), _water_geom((3.5, 0.0, 0.0))])
        rot = so3_exp(np.array([0.8, -0.5, 0.4]))
        w_ref.set_positions(w_ref.get_positions() @ rot.T + np.array([20.0, -15.0, 9.0]))
        w_mob = concatenate_fragments([_water_geom((0.0, 0.0, 0.0)), _water_geom((9.0, 0.0, 0.0))])
        tether_cfg = RigidDockConfig(
            n_poses=4,
            n_refine=2,
            max_steps=60,
            fmax=0.05,
            polish_steps=0,
            k_reactive=0.0,
            k_clash=0.0,
            k_confine=0.0,
            k_ref_tether=20.0,
            seed=0,
        )
        res_tether = dock_reaction_mlip(w_mob, w_ref, calculator=_ZeroCalc(), config=tether_cfg)
        assert res_tether.converged is True
        assert kabsch_rmsd(res_tether.best_atoms.get_positions(), w_ref.get_positions()) < 0.05

    def test_minima_dock_strategy_reaction_endpoints_reactive_pairs_and_relax(self) -> None:
        aligned = align_endpoints(list(_da_raw()))

        exp = famex.Explorer(atoms=aligned, backend="mock", target="minima", strategy="dock")
        res = exp.run(n_poses=4, n_refine=2, steps=10, fmax=5.0, polish_steps=4, relax_docked=True)
        assert res["converged"] is True
        assert len(res["docked_endpoints"]) == 2
        np.testing.assert_allclose(
            res["docked_endpoints"][0].get_positions(), res["optimized_atoms"].get_positions()
        )

        # Product-side multi-fragment (A >> B.C) with relax_docked preserves reactant & updates product.
        rev_aligned = [aligned[1].copy(), aligned[0].copy()]
        orig_rev_r = rev_aligned[0].get_positions().copy()
        exp_rev = famex.Explorer(
            atoms=rev_aligned, backend="mock", target="minima", strategy="dock"
        )
        res_rev = exp_rev.run(
            n_poses=4, n_refine=2, steps=10, fmax=5.0, polish_steps=4, relax_docked=True
        )
        np.testing.assert_allclose(res_rev["docked_endpoints"][0].get_positions(), orig_rev_r)
        np.testing.assert_allclose(
            res_rev["docked_endpoints"][1].get_positions(),
            res_rev["optimized_atoms"].get_positions(),
        )
        for bad_kw, match in (({"steps": True}, "steps"), ({"fmax": True}, "fmax")):
            with pytest.raises(ValueError, match=match):
                exp_rev.run(**bad_kw)

        # Bilateral minima:dock counts pure optimizer steps (never n_screened) and records history (#31, N11).
        sn2_aligned = align_endpoints(list(_sn2_raw()))
        exp_bi = famex.Explorer(atoms=sn2_aligned, backend="mock", target="minima", strategy="dock")
        res_zero = exp_bi.run(n_poses=4, n_refine=2, steps=0, polish_steps=0)
        assert res_zero["n_screened"] == 8 and res_zero["steps_taken"] == 0

        res_bi = exp_bi.run(
            n_poses=4, n_refine=2, steps=5, fmax=5.0, polish_steps=2, record_history=True
        )
        assert res_bi["converged"] is True and len(res_bi["docked_endpoints"]) == 2
        assert res_bi["n_screened"] == 8 and res_bi["n_refined"] >= 2
        assert res_bi["steps_taken"] > 0
        assert len(res_bi["optimization_trajectory"]) >= 2

        res_relax = exp_bi.run(
            n_poses=4,
            n_refine=2,
            steps=5,
            fmax=5.0,
            polish_steps=2,
            relax_docked=True,
            record_history=True,
        )
        assert res_relax["converged"] is True
        assert res_relax["n_screened"] == 8 and res_relax["steps_taken"] >= res_bi["steps_taken"]
        assert len(res_relax["optimization_trajectory"]) >= 1

        pair = concatenate_fragments([_water_geom((0.0, 0.0, 0.0)), _water_geom((5.0, 0.0, 0.0))])
        exp_rxn = famex.Explorer(atoms=pair, backend="mock", target="minima", strategy="dock")
        res_rxn = exp_rxn.run(
            n_poses=4, n_refine=2, steps=10, fmax=5.0, polish_steps=4, reactive_pairs=["0,3"]
        )
        assert res_rxn["converged"] is True

    def test_serial_failure_ionic_isolated_skip_and_batched_rollback(self) -> None:
        from unittest.mock import MagicMock

        from ase import Atoms

        from famex.dock.potentials import DockingBiasPotential
        from famex.dock.rigid_dock import _evaluate_isolated_fragments, _optimize_se3_poses
        from famex.optimizers.batched_opt import BatchedMLIPEvaluator, run_batched_fire

        nacl = Atoms("NaCl", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        assert (
            _evaluate_isolated_fragments(nacl, [[0], [1]], BatchedMLIPEvaluator(MockCalculator()))
            is None
        )

        # Single-fragment dock_reaction_mlip raises RuntimeError on non-finite energy.
        nan_calc = MagicMock(
            supports_batch_evaluation=False,
            get_potential_energy=MagicMock(return_value=float("nan")),
        )
        single = _water_geom()
        with pytest.raises(RuntimeError, match="no finite"):
            dock_reaction_mlip(single, single.copy(), calculator=nan_calc)

        bad_calc = MagicMock(
            supports_batch_evaluation=False,
            get_potential_energy=MagicMock(side_effect=RuntimeError("fail")),
            get_forces=MagicMock(side_effect=RuntimeError("fail")),
        )
        pos = nacl.get_positions()
        _poses, energies, ok, _conv, _steps = _optimize_se3_poses(
            [pos],
            nacl,
            [[0], [1]],
            DockingBiasPotential.with_auto_confinement(pos, [11, 17], [[0], [1]]),
            BatchedMLIPEvaluator(bad_calc, allow_batch=False),
            max_steps=3,
            fmax=0.05,
            max_step=0.2,
            include_reactive=False,
            include_ref_tether=False,
        )
        assert not ok[0] and np.isnan(energies[0])

        pair = concatenate_fragments([_water_geom((0.0, 0.0, 0.0)), _water_geom((4.0, 0.0, 0.0))])
        rb = RigidBodySystem(pair.get_positions(), [[0, 1, 2], [3, 4, 5]])
        orig_pos = rb.forward(rb.zero_coords()).copy()
        calls = {"n": 0, "recentered": 0, "rolled_back": 0}

        def _fail_step1(_idx: np.ndarray, q: np.ndarray):
            calls["n"] += 1
            if calls["n"] == 1:
                # Force=200 with dt=0.1 yields disp=2.0 > pi/2 so recenter_if_needed fires.
                return (
                    np.array([0.0]),
                    np.array([[0.0, 0.0, 0.0, 200.0, 0.0, 0.0]]),
                    np.array([True]),
                )
            return np.array([np.nan]), np.zeros_like(q), np.array([False])

        def _retract(_i: int, q: np.ndarray, v: np.ndarray):
            snap = rb.snapshot()
            if rb.recenter_if_needed(q, v):
                calls["recentered"] += 1
                return snap
            return None

        def _rollback(_i: int, snap) -> None:
            calls["rolled_back"] += 1
            rb.restore(snap)

        res = run_batched_fire(
            [rb.zero_coords()],
            _fail_step1,
            fmax=0.01,
            max_steps=1,
            max_step=3.0,
            per_atom_3d=False,
            retract_fn=_retract,
            rollback_fn=_rollback,
        )
        assert calls["recentered"] == 1 and calls["rolled_back"] == 1
        np.testing.assert_allclose(rb.forward(res.coords[0]), orig_pos, atol=1e-12)

    def test_docking_bias_validation_and_explorer_preflight_order(self, caplog) -> None:
        from unittest.mock import patch

        from ase import Atoms

        from famex.core.exceptions import StrategyNotFoundError

        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

        # Explicit k_ref_tether > 0 in standalone dock_complex_mlip (no reference_positions) fails fast.
        pair = concatenate_fragments([_water_geom((0.0, 0.0, 0.0)), _water_geom((5.0, 0.0, 0.0))])
        with pytest.raises(ValueError, match="k_ref_tether"):
            dock_complex_mlip(
                pair,
                calculator=MockCalculator(),
                config=RigidDockConfig(k_ref_tether=2.0, n_poses=2, n_refine=1, max_steps=3),
            )

        with caplog.at_level("WARNING"):
            DockingBiasPotential([1, 1, 1], [[0, 1], [2]], reactive_pairs=[(0, 1)])
        assert any("intra-fragment" in rec.message.lower() for rec in caplog.records)

        # explain_run() rejects TS-only local_optimizer='rfo' on minima:dock, accepts 'lbfgs'.
        atoms = Atoms("H3", positions=pos)
        exp_dock_rfo = famex.Explorer(
            atoms=atoms, backend="mock", target="minima", strategy="dock", local_optimizer="rfo"
        )
        exp_dock_rfo_info = exp_dock_rfo.explain_run()
        assert exp_dock_rfo_info["valid"] is False
        assert "not supported for target='minima'" in str(exp_dock_rfo_info["notes"])
        exp_dock_lbfgs = famex.Explorer(
            atoms=atoms, backend="mock", target="minima", strategy="dock", local_optimizer="lbfgs"
        )
        assert exp_dock_lbfgs.explain_run()["valid"] is True

        # famex.dock public exports stay trimmed to the 5 docking API symbols.
        import famex.dock as dock_pkg

        assert set(dock_pkg.__all__) == {
            "DockResult",
            "RigidDockConfig",
            "dock_complex_mlip",
            "dock_reaction_mlip",
            "dock_reaction_endpoints_mlip",
        }

        # Explorer.run() must raise StrategyNotFoundError before running MLIP endpoint docking
        exp_bad = famex.Explorer(
            atoms=[atoms.copy(), atoms.copy()],
            backend="mock",
            target="ts",
            strategy="nonexistent_strategy",
            dock_mode="mlip",
        )
        with (
            patch.object(exp_bad, "_maybe_mlip_dock_endpoints") as mock_dock,
            pytest.raises(StrategyNotFoundError, match="No strategy found"),
        ):
            exp_bad.run()
        mock_dock.assert_not_called()

    def test_validate_fragments_partition_quaternion_bias_knobs_and_symmetry_dedup(self) -> None:
        """Cover #43 (partition check), #65 (quaternion_to_rotation_matrix), #35 (bias knobs), #13 (sym dedup)."""
        from famex.dock.se3 import quaternion_to_rotation_matrix, validate_fragments

        # #43: unassigned atoms fail partition validation
        with pytest.raises(ValueError, match="partition all 4 atoms"):
            validate_fragments([[0, 1], [2]], n_atoms=4)
        validate_fragments([[0, 1], [2, 3]], n_atoms=4)

        # #65: quaternion_to_rotation_matrix orthogonality and 90 deg z-rotation (scalar-last x,y,z,w)
        r_id = quaternion_to_rotation_matrix(np.array([0.0, 0.0, 0.0, 1.0]))
        np.testing.assert_allclose(r_id, np.eye(3), atol=1e-12)
        q_z90 = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        r_z90 = quaternion_to_rotation_matrix(q_z90)
        np.testing.assert_allclose(r_z90 @ r_z90.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(r_z90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)

        # #35: bias knobs accepted on RigidDockConfig
        cfg = RigidDockConfig(
            clash_scale=0.6,
            k_clash=15.0,
            k_confine=1.5,
            confinement_padding=3.0,
            n_poses=2,
            n_refine=1,
            max_steps=3,
        )
        assert (cfg.clash_scale, cfg.k_clash, cfg.k_confine, cfg.confinement_padding) == (
            0.6,
            15.0,
            1.5,
            3.0,
        )

        # #13: symmetry-aware dedup collapses swapped identical-fragment poses
        from famex.embed.conformers import compute_heavy_automorphisms, symmetry_aware_rmsd
        from famex.utils.kabsch import greedy_rmsd_dedup

        pair = concatenate_fragments([_water_geom((0.0, 0.0, 0.0)), _water_geom((4.0, 0.0, 0.0))])
        swapped = pair.positions[[3, 4, 5, 0, 1, 2]].copy()
        bonds = [(0, 1), (0, 2), (3, 4), (3, 5)]
        h_idx, auts = compute_heavy_automorphisms(pair.get_chemical_symbols(), bonds)
        kept, n_dup, n_win = greedy_rmsd_dedup(
            [(0.0, pair.positions), (0.0, swapped)],
            lambda a, b: symmetry_aware_rmsd(a[1], b[1], h_idx, auts),
            0.1,
        )
        assert len(kept) == 1 and n_dup == 1 and n_win == 0

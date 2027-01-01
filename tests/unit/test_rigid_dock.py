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
    ConstantForceCalculator,
    assert_central_fd_grad,
    pairwise_distances,
)


def _water_geom(shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Geometry:
    pos = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]) + np.asarray(shift)
    g = Geometry(atoms=["O", "H", "H"], positions=pos, charge=0, mult=1)
    g.info["bonds"] = [[0, 1], [0, 2]]
    return g


def _water_pair(dx: float = 5.0) -> Geometry:
    return concatenate_fragments([_water_geom(), _water_geom((dx, 0.0, 0.0))])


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
        assert sys_rb.recenter_if_needed(q, v) is not None
        assert sys_rb.recenter_if_needed(q, v) is None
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
            positions=pos,
            reactive_pairs=[(0, 3), (1, 2)],
            k_confine=1.2,
            confinement_padding=1.0,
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
            positions=inactive_pos,
            reactive_pairs=[(1, 2)],
            reactive_window_scale=(2.0, 5.0),
            confinement_padding=8.0,
            k_confine=1.0,
        )
        e_inact, g_inact = bias_no_tether.energy_grad(inactive_pos)
        assert e_inact == 0.0
        np.testing.assert_array_equal(g_inact, np.zeros_like(inactive_pos))

        # Global SE(3) invariance when include_ref_tether=False & include_reactive=False delta.
        e_rxn, g_rxn = bias.energy_grad(pos, include_reactive=True, include_ref_tether=False)
        e_no_rxn, _ = bias.energy_grad(pos, include_reactive=False, include_ref_tether=False)
        assert e_rxn > e_no_rxn
        pos_rot = pos @ so3_exp(np.array([0.3, -0.5, 0.7])).T + np.array([1.2, -3.4, 2.1])
        assert bias.energy_grad(pos_rot, include_reactive=True, include_ref_tether=False)[
            0
        ] == pytest.approx(e_rxn, rel=1e-12, abs=1e-12)
        assert (
            bias.energy_grad(pos - 1e-3 * g_rxn, include_reactive=True, include_ref_tether=False)[0]
            < e_rxn
        )

    def test_rigid_body_bias_and_config_validation_errors(self) -> None:
        for positions, fragments, match in (
            (np.zeros((2, 2)), [[0], [1]], "shape"),
            (np.zeros((2, 3)), [[0, 1]], "at least 2 fragments"),
            (np.zeros((2, 3)), [[], [1]], "non-empty"),
            (np.zeros((2, 3)), [[0], [5]], "out of range"),
            (np.zeros((2, 3)), [[0], [-1]], "out of range"),
            (np.zeros((3, 3)), [[0, 1], [1, 2]], "disjoint"),
            (np.zeros((3, 3)), [[0, 0], [1, 2]], "duplicate"),
        ):
            with pytest.raises(ValueError, match=match):
                RigidBodySystem(positions, fragments)

        for frags, extra, match in (
            ([[], [1]], {}, "non-empty"),
            ([[0], [-1]], {}, "out of range"),
            ([[0], [9]], {}, "out of range"),
            ([[0, 1], [1, 2]], {}, "disjoint"),
            ([[0, 0], [1, 2]], {}, "duplicate"),
            ([[0, 1], [2]], {"reactive_pairs": [(0, 5)]}, "out of range"),
            ([[0], [2]], {"reactive_pairs": [(0, 1)]}, "unassigned atom"),
            ([[0, 1], [2]], {"k_ref_tether": 1.0, "reference_positions": None}, "k_ref_tether"),
            (
                [[0, 1], [2]],
                {"k_ref_tether": 1.0, "reference_positions": np.zeros((2, 3))},
                "reference_positions shape",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                DockingBiasPotential([1, 1, 1], frags, **extra)

        bad_cfg: dict[str, Any] = {
            "n_poses": 0,
            "n_refine": 0,
            "max_steps": -1,
            "fmax": 0.0,
            "max_step": -0.1,
            "reactive_window_scale": (2.0, 1.0),
            "k_reactive": -1.0,
            "clash_scale": 0.0,
            "k_clash": -1.0,
            "k_confine": -1.0,
            "confinement_padding": -0.5,
            "k_ref_tether": -0.5,
            "polish_steps": -1,
            "rmsd_tol": -0.1,
            "seed": -1,
        }
        for key, val in bad_cfg.items():
            with pytest.raises(ValueError, match=key):
                RigidDockConfig(**{key: val})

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


class TestMLIPRigidDocking:
    @pytest.mark.parametrize("use_batched", [True, False])
    def test_standalone_complex_docking_preserves_strict_rigidity(self, use_batched: bool) -> None:
        calc: Any = BatchedMockCalculator() if use_batched else MockCalculator()
        assembled = _water_pair(8.0)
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
            f"minima --strategy dock {f1} {f2} --backend mock --n-poses 6 --n-refine 2 --steps 20 --fmax 5.0 --output {out_xyz}".split(),
        )
        assert cli_res.exit_code == 0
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
        w_ref = _water_pair(3.5)
        rot = so3_exp(np.array([0.8, -0.5, 0.4]))
        w_ref.set_positions(w_ref.get_positions() @ rot.T + np.array([20.0, -15.0, 9.0]))
        w_mob = _water_pair(9.0)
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
        res_tether = dock_reaction_mlip(
            w_mob, w_ref, calculator=ConstantForceCalculator(np.zeros((6, 3))), config=tether_cfg
        )
        assert res_tether.converged is True
        assert kabsch_rmsd(res_tether.best_atoms.get_positions(), w_ref.get_positions()) < 0.05

    def test_minima_dock_strategy_reaction_endpoints_reactive_pairs_and_relax(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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

        # Bilateral minima:dock counts pure optimizer steps (never n_screened) and records history.
        sn2_aligned = align_endpoints(list(_sn2_raw()))
        exp_bi = famex.Explorer(atoms=sn2_aligned, backend="mock", target="minima", strategy="dock")
        res_zero = exp_bi.run(n_poses=4, n_refine=2, steps=0, polish_steps=0)
        assert res_zero["n_screened"] == 8
        assert res_zero["steps_taken"] == 0

        res_bi = exp_bi.run(
            n_poses=4, n_refine=2, steps=5, fmax=5.0, polish_steps=2, record_history=True
        )
        assert res_bi["converged"] is True
        assert len(res_bi["docked_endpoints"]) == 2
        assert res_bi["n_screened"] == 8
        assert res_bi["n_refined"] >= 2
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
        assert res_relax["n_screened"] == 8
        assert res_relax["steps_taken"] >= res_bi["steps_taken"]
        assert len(res_relax["optimization_trajectory"]) >= 1

        exp_rxn = famex.Explorer(
            atoms=_water_pair(5.0), backend="mock", target="minima", strategy="dock"
        )
        assert (
            exp_rxn.run(
                n_poses=4, n_refine=2, steps=10, fmax=5.0, polish_steps=4, reactive_pairs=["0,3"]
            )["converged"]
            is True
        )

        # DockMinimaStrategy honors Explorer.dock_config, DockResult.converged, and bilateral relax/stats.
        from ase import Atoms

        from famex.dock.rigid_dock import DockResult
        from famex.strategies.dock import DockMinimaStrategy
        from famex.strategies.local import LocalMinimaStrategy

        dimer = Atoms("H4", positions=[[0, 0, 0], [0.74, 0, 0], [4.0, 0, 0], [4.74, 0, 0]])
        dimer_p = dimer.copy()
        dimer_p.positions[2:, 0] += 0.5
        seen_cfg: list[RigidDockConfig] = []

        def _fake_complex(atoms, *, calculator, reactive_pairs, config):
            seen_cfg.append(config)
            return DockResult(
                atoms.copy(), [atoms.copy()], np.array([-1.0]), None, None, 7, 3, 4, converged=False
            )

        monkeypatch.setattr("famex.strategies.dock.dock_complex_mlip", _fake_complex)
        base_cfg = RigidDockConfig(n_poses=7, n_refine=3, max_steps=19, seed=42)
        exp_cfg = famex.Explorer(
            dimer, backend="mock", target="minima", strategy="dock", dock_config=base_cfg
        )
        res_cfg = DockMinimaStrategy(exp_cfg).run([dimer], fmax=0.03)
        assert len(seen_cfg) == 1
        assert res_cfg["converged"] is False
        c0 = seen_cfg[0]
        assert (c0.n_poses, c0.n_refine, c0.max_steps, c0.seed, c0.fmax) == (
            7,
            3,
            19,
            42,
            pytest.approx(0.03),
        )

        relaxed_r, relaxed_p = dimer.copy(), dimer_p.copy()
        relaxed_r.positions[0, 1], relaxed_p.positions[0, 1] = 0.25, -0.25
        bi_conv, seen_relax_targets = {"flag": False}, []

        def _fake_bilateral(atoms_seq, *, calculator, config, stats_out):
            stats_out.update(
                {"n_screened": 4, "n_refined": 2, "n_opt_steps": 3, "converged": bi_conv["flag"]}
            )
            return [dimer.copy(), dimer_p.copy()]

        def _fake_local_run(self, atoms_list, **_kw):
            seen_relax_targets.append(list(atoms_list))
            return {
                "optimized_atoms": [relaxed_r, relaxed_p],
                "steps_taken": [5, 6],
                "converged": [True, False],
            }

        monkeypatch.setattr("famex.strategies.dock.dock_reaction_endpoints_mlip", _fake_bilateral)
        monkeypatch.setattr(LocalMinimaStrategy, "run", _fake_local_run)
        exp_b2 = famex.Explorer([dimer, dimer_p], backend="mock", target="minima", strategy="dock")
        assert (
            DockMinimaStrategy(exp_b2).run([dimer, dimer_p], relax_docked=False)["converged"]
            is False
        )
        bi_conv["flag"] = True
        assert (
            DockMinimaStrategy(exp_b2).run([dimer, dimer_p], relax_docked=False)["converged"]
            is True
        )
        res_b2 = DockMinimaStrategy(exp_b2).run([dimer, dimer_p], relax_docked=True)
        assert len(seen_relax_targets) == 1
        assert len(seen_relax_targets[0]) == 2
        assert res_b2["converged"] is False
        assert res_b2["steps_taken"] == 14
        np.testing.assert_allclose(res_b2["optimized_atoms"].positions, relaxed_r.positions)
        np.testing.assert_allclose(res_b2["docked_endpoints"][0].positions, relaxed_r.positions)
        np.testing.assert_allclose(res_b2["docked_endpoints"][1].positions, relaxed_p.positions)

    def test_serial_failure_ionic_isolated_skip_and_batched_rollback(self) -> None:
        from unittest.mock import MagicMock

        from ase import Atoms

        from famex.dock.rigid_dock import _DockPipeline, _evaluate_isolated_fragments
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
        bias = DockingBiasPotential([11, 17], [[0], [1]], positions=pos)
        assert bias.confinement_radii is not None
        assert len(bias.confinement_radii) == 1
        pipe = _DockPipeline(
            nacl,
            [[0], [1]],
            calculator=bad_calc,
            reactive_pairs=(),
            reference_positions=None,
            config=RigidDockConfig(fmax=0.05),
        )
        _poses, energies, ok, _conv, _steps = pipe._optimize_se3(
            [pos], max_steps=3, max_step=0.2, include_reactive=False, include_ref_tether=False
        )
        assert not ok[0]
        assert np.isnan(energies[0])

        rb = RigidBodySystem(_water_pair(4.0).get_positions(), [[0, 1, 2], [3, 4, 5]])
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
            snap = rb.recenter_if_needed(q, v)
            if snap is not None:
                calls["recentered"] += 1
            return snap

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
        assert calls["recentered"] == 1
        assert calls["rolled_back"] == 1
        np.testing.assert_allclose(rb.forward(res.coords[0]), orig_pos, atol=1e-12)

    def test_docking_bias_validation_and_explorer_preflight_order(self, caplog) -> None:
        from unittest.mock import patch

        from ase import Atoms

        from famex.core.exceptions import StrategyNotFoundError

        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

        # Explicit k_ref_tether > 0 in standalone dock_complex_mlip (no reference_positions) fails fast.
        with pytest.raises(ValueError, match="k_ref_tether"):
            dock_complex_mlip(
                _water_pair(5.0),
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

    def test_validate_fragments_partition_bias_knobs_and_symmetry_dedup(self) -> None:
        from famex.dock.se3 import validate_fragments
        from famex.embed.conformers import compute_heavy_automorphisms, symmetry_aware_rmsd
        from famex.utils.kabsch import greedy_rmsd_dedup

        with pytest.raises(ValueError, match="partition all 4 atoms"):
            validate_fragments([[0, 1], [2]], n_atoms=4)
        validate_fragments([[0, 1], [2, 3]], n_atoms=4)

        with pytest.raises(ValueError, match="partition all 3 atoms"):
            validate_fragments([], n_atoms=3, min_fragments=0)
        with pytest.raises(ValueError, match="partition all 3 atoms"):
            DockingBiasPotential([1, 1, 1], [])
        assert validate_fragments([], n_atoms=0, min_fragments=0) == ()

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

        pair = _water_pair(4.0)
        swapped = pair.positions[[3, 4, 5, 0, 1, 2]].copy()
        h_idx, auts = compute_heavy_automorphisms(
            pair.get_chemical_symbols(), [(0, 1), (0, 2), (3, 4), (3, 5)]
        )
        kept, n_dup, n_win = greedy_rmsd_dedup(
            [(0.0, pair.positions), (0.0, swapped)],
            lambda a, b: symmetry_aware_rmsd(a[1], b[1], h_idx, auts),
            0.1,
        )
        assert len(kept) == 1 and n_dup == 1 and n_win == 0

        # Regression: H2 docking must not collapse rotated poses to 0 RMSD (uses all-atom RMSD).
        from ase import Atoms

        from famex.dock.rigid_dock import _DockPipeline

        h2_pair = Atoms("H4", positions=[[0, 0, 0], [0.74, 0, 0], [3.0, 0, 0], [3.74, 0, 0]])
        h2_rot = Atoms("H4", positions=[[0, 0, 0], [0.74, 0, 0], [3.0, 0, 0], [3.0, 0.74, 0]])
        pipe = _DockPipeline(
            h2_pair,
            [[0, 1], [2, 3]],
            calculator=MockCalculator(),
            reactive_pairs=(),
            reference_positions=None,
            config=RigidDockConfig(),
        )
        assert pipe._pose_dist(h2_pair.positions, h2_rot.positions) > 0.2

        # Regression: polish_unbiased=False still ranks surviving poses by unbiased MLIP energy.
        res_unpol = dock_complex_mlip(
            pair.copy(),
            calculator=MockCalculator(),
            config=RigidDockConfig(n_poses=2, n_refine=2, max_steps=3, polish_unbiased=False),
        )
        assert len(res_unpol.poses) >= 1
        assert list(res_unpol.energies) == sorted(res_unpol.energies)
        assert (len(kept), n_dup, n_win) == (1, 1, 0)

"""Unit tests for shared batched MLIP optimizer core and DG-free MLIP 2D->3D embedding."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from click.testing import CliRunner

import famex
from famex.cli import main
from famex.embed.api import embed_smiles, smiles_to_atoms
from famex.embed.bounds import expand_ez_lookup
from famex.embed.cleanup import signed_tetrahedral_volume
from famex.embed.mlip_embed import (
    MLIPEmbedConfig,
    embed_with_mlip,
    embed_with_mlip_dry_run,
)
from famex.embed.parse import ChiralCenter, EZBond, parse_smiles
from famex.embed.restraints import (
    GraphRestraintModel,
    check_stereo_preserved,
    check_topology_preserved,
)
from famex.optimizers.batched_opt import (
    BatchedMLIPEvaluator,
    relax_batch_unrestrained,
    run_batched_fire,
)
from famex.potentials.mock_potential import MockCalculator
from tests.helpers import BatchedMockCalculator, assert_central_fd_grad


class TestGraphRestraintModel:
    def test_all_restraint_terms_match_central_finite_differences(self) -> None:
        numbers = [6, 6, 6, 9, 17, 1]
        bonds = [(0, 1), (1, 2), (2, 3), (1, 4), (1, 5)]
        chiral = [ChiralCenter(center=1, neighbors=(0, 2, 4, 5))]
        ez = [EZBond(ligand_a=4, anchor_a=1, anchor_b=2, ligand_b=3, kind="cis")]
        model = GraphRestraintModel(numbers, bonds, chiral=chiral, ez=ez)

        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.3, 0.1, 0.0],
                [3.1, 0.2, 0.1],
                [2.8, 1.3, 0.5],
                [2.2, -0.9, -0.4],
                [2.4, 0.0, -0.9],
            ],
            dtype=np.float64,
        )
        if signed_tetrahedral_volume(coords, 0, 2, 4, 5) > 0.15:
            coords[:, 2] *= -1.0

        assert_central_fd_grad(
            lambda p: model.energy_grad(p, w_topo=1.0, w_stereo=1.0, harmonic_bonds=False),
            coords,
        )
        assert_central_fd_grad(
            lambda p: model.energy_grad(p, w_topo=1.0, w_stereo=1.0, harmonic_bonds=True),
            coords,
        )

    def test_flat_bottom_is_zero_inside_physical_window(self) -> None:
        model = GraphRestraintModel([6, 6], [(0, 1)])
        coords = np.array([[0.0, 0.0, 0.0], [1.54, 0.0, 0.0]], dtype=np.float64)
        e, g = model.energy_grad(coords, w_topo=1.0, w_stereo=1.0, harmonic_bonds=False)
        assert e == 0.0
        np.testing.assert_allclose(g, 0.0, atol=1e-12)

    def test_topology_preservation_handles_organic_extra_and_metal_bonds(self) -> None:
        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        assert check_topology_preserved(h2, [(0, 1)]).preserved

        h2_broken = Atoms("H2", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        res = check_topology_preserved(h2_broken, [(0, 1)])
        assert not res.preserved
        assert res.missing_bonds == ((0, 1),)

        extra_res = check_topology_preserved(h2, [])
        assert not extra_res.preserved
        assert extra_res.extra_bonds == ((0, 1),)

        pt_cl = Atoms("PtCl", positions=[[0.0, 0.0, 0.0], [3.1, 0.0, 0.0]])
        assert check_topology_preserved(pt_cl, [(0, 1)]).preserved

        # Dummy atoms (Z=0) are skipped in topology checks; contradictory E/Z raises ValueError.
        dummy_pair = Atoms("XH", positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
        assert check_topology_preserved(dummy_pair, [(0, 1)]).preserved
        with pytest.raises(ValueError, match="Contradictory E/Z"):
            expand_ez_lookup(
                [
                    EZBond(ligand_a=0, anchor_a=1, anchor_b=2, ligand_b=3, kind="cis"),
                    EZBond(ligand_a=0, anchor_a=1, anchor_b=2, ligand_b=3, kind="trans"),
                ],
                [(1,), (0, 2), (1, 3), (2,)],
            )


class TestBatchedOptCore:
    def test_batched_fire_active_subset_and_nan_isolation(self) -> None:
        targets = np.array([1.0, 1.5, 2.0])
        inits = [
            np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        ]
        step_counter = {"n": 0}

        def _eval(
            active: np.ndarray, x_act: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            step_counter["n"] += 1
            e = np.zeros(active.size)
            f = np.zeros_like(x_act)
            ok = np.ones(active.size, dtype=bool)
            for row, tidx in enumerate(active):
                if tidx == 1 and step_counter["n"] >= 2:
                    e[row] = np.nan
                    ok[row] = False
                    continue
                pos = x_act[row].reshape(2, 3)
                vec = pos[1] - pos[0]
                d = float(np.linalg.norm(vec))
                u = vec / max(d, 1e-8)
                diff = d - float(targets[tidx])
                e[row] = 0.5 * diff * diff
                f_vec = -diff * u
                f[row] = np.concatenate([-f_vec, f_vec])
            return e, f, ok

        res = run_batched_fire(inits, _eval, fmax=1e-3, max_steps=120, max_step=0.2)
        assert res.valid[0]
        assert res.converged[0]
        assert not res.valid[1]
        assert res.valid[2]
        assert res.converged[2]
        assert float(np.linalg.norm(res.coords[0][1] - res.coords[0][0])) == pytest.approx(
            1.0, abs=1e-2
        )
        assert float(np.linalg.norm(res.coords[2][1] - res.coords[2][0])) == pytest.approx(
            2.0, abs=1e-2
        )

    def test_batched_evaluator_and_unrestrained_relax(self) -> None:
        calc = BatchedMockCalculator()
        ev = BatchedMLIPEvaluator(calc)
        assert ev.supports_batch
        mols = [
            Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
            Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        ]
        relaxed, energies, conv, valid = relax_batch_unrestrained(
            mols, calc, fmax=0.05, max_steps=60, evaluator=ev
        )
        assert calc.batch_calls > 0

        # Star-graph trial 0 for H2O / NH3 must not start on a linear/coplanar saddle.
        from famex.embed.mlip_embed import embed_with_mlip_dry_run

        h2o_seed = embed_with_mlip_dry_run("O", seed=0)[0]
        s_h2o = np.linalg.svd(
            h2o_seed.positions - h2o_seed.positions.mean(axis=0), compute_uv=False
        )
        assert s_h2o[1] > 0.1
        nh3_seed = embed_with_mlip_dry_run("N", seed=0)[0]
        s_nh3 = np.linalg.svd(
            nh3_seed.positions - nh3_seed.positions.mean(axis=0), compute_uv=False
        )
        assert s_nh3[2] > 0.05
        assert len(relaxed) == 2
        assert np.all(valid)
        assert np.all(conv)
        assert np.all(np.isfinite(energies))


class TestMLIPDGFreeEmbedding:
    @pytest.mark.parametrize(
        "smiles",
        [
            "[Ar]",
            "[H][H]",
            "C",
            "c1ccccc1",
            r"F/C=C\F",
            "C[C@H](F)Cl",
            "C[C@@H](F)Cl",
            "CCO.O",
            "[Pt-2](Cl)(Cl)(Cl)Cl",
        ],
    )
    def test_dg_free_embed_with_batched_mock(self, smiles: str) -> None:
        calc = BatchedMockCalculator()
        cfg = MLIPEmbedConfig(
            n_trials=2,
            homotopy_steps_stage1=12,
            homotopy_steps_stage2=8,
            polish_steps=12,
        )
        geoms = embed_with_mlip(smiles, calculator=calc, n_conf=1, seed=0, config=cfg)
        assert len(geoms) == 1
        g = geoms[0]
        assert g.info["embedder"] == "mlip"
        assert np.all(np.isfinite(g.get_positions()))
        assert np.isfinite(float(g.info["mlip_energy"]))
        assert calc.batch_calls > 0
        graph = parse_smiles(smiles)
        if graph.chiral or graph.ez:
            stereo_ok, c_bad, ez_bad = check_stereo_preserved(g.get_positions(), graph)
            assert stereo_ok, f"stereo failed for {smiles}: c_bad={c_bad}, ez_bad={ez_bad}"

    def test_api_routing_config_validation_and_explorer_from_smiles_mlip(self) -> None:
        with pytest.raises(ValueError, match="init_mode"):
            MLIPEmbedConfig(init_mode="bogus")  # type: ignore[arg-type]

        calc = BatchedMockCalculator()
        cfg = MLIPEmbedConfig(
            n_trials=2, homotopy_steps_stage1=8, homotopy_steps_stage2=6, polish_steps=8
        )
        geoms = embed_smiles("CCO", n_conf=2, embedder="mlip", calculator=calc, embed_config=cfg)
        assert len(geoms) == 2
        assert geoms[0].info["mlip_energy"] <= geoms[1].info["mlip_energy"] + 1e-8

        single = smiles_to_atoms("CC", embedder="mlip", calculator=calc, embed_config=cfg)
        assert single.info["embedder"] == "mlip"

        exp = famex.Explorer.from_smiles("CC", embedder="mlip", backend="mock", embed_config=cfg)
        assert len(exp.atoms_list) == 1
        assert exp.atoms_list[0].info["embedder"] == "mlip"

    def test_random_init_mode_and_dry_run_skips_mlip_loading(self) -> None:
        calc = MockCalculator()
        cfg = MLIPEmbedConfig(
            n_trials=2,
            init_mode="random",
            homotopy_steps_stage1=10,
            homotopy_steps_stage2=6,
            polish_steps=10,
        )
        geoms = embed_with_mlip("CC", calculator=calc, n_conf=1, config=cfg)
        assert np.all(np.isfinite(geoms[0].get_positions()))

        dry = embed_with_mlip_dry_run("C[C@H](O)CC", n_conf=1)
        assert len(dry) == 1
        assert dry[0].info["embedder"] == "mlip"

        runner = CliRunner()
        res = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                "CCO",
                "--embedder",
                "mlip",
                "--backend",
                "uma",
                "--dry-run",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "Dry-run analysis:" in res.output

        # Multi-fragment explicit spin= raises ValueError rather than silently dropping spin
        with pytest.raises(ValueError, match="disconnected fragments"):
            embed_with_mlip("C.O", calculator=calc, spin=3, config=cfg)
        with pytest.raises(ValueError, match="disconnected fragments"):
            embed_with_mlip_dry_run("C.O", spin=3)

        # Transient single-step NaN in run_batched_fire retries and converges rather than killing trajectory
        step_counter = {"n": 0}

        def _transient_nan_eval(active_idx: np.ndarray, x_act: np.ndarray):
            step_counter["n"] += 1
            if step_counter["n"] == 2:
                return (
                    np.full(len(active_idx), np.nan),
                    np.full_like(x_act, np.nan),
                    np.zeros(len(active_idx), dtype=bool),
                )
            e = 0.5 * np.sum(x_act**2, axis=1)
            f = -x_act
            return e, f, np.ones(len(active_idx), dtype=bool)

        fire_res = run_batched_fire(
            [np.array([[0.5, 0.0, 0.0]])], _transient_nan_eval, fmax=1e-2, max_steps=60
        )
        assert bool(fire_res.valid[0]) is True and bool(fire_res.converged[0]) is True

    def test_monoatomic_failure_nonfinite_topology_and_fire_regressions(self) -> None:
        cfg = MLIPEmbedConfig(
            n_trials=2, homotopy_steps_stage1=10, homotopy_steps_stage2=6, polish_steps=8
        )
        failing_calc = MagicMock(
            supports_batch_evaluation=False,
            get_potential_energy=MagicMock(side_effect=RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="monoatomic"):
            embed_with_mlip("[Ar]", calculator=failing_calc, n_conf=1, config=cfg)

        assert (
            check_topology_preserved(
                Atoms("Ar", positions=[[np.nan, 0.0, 0.0]]), expected_bonds=()
            ).preserved
            is False
        )
        with pytest.raises(ValueError, match="shape"):
            run_batched_fire(
                [np.zeros(4)],
                lambda idx, q: (np.zeros(len(idx)), np.zeros_like(q), np.ones(len(idx), bool)),
                per_atom_3d=True,
            )
        res = run_batched_fire(
            [np.zeros((1, 3))],
            lambda idx, q: (np.zeros(len(idx)), np.full_like(q, 100.0), np.ones(len(idx), bool)),
            fmax=0.01,
            max_steps=1,
            max_step=0.1,
            per_atom_3d=True,
        )
        assert np.linalg.norm(res.coords[0]) == pytest.approx(0.1, abs=1e-12)

    def test_dg_init_mode_spectral_fallback_and_restraint_helpers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cover init_mode='dg', spectral fallback, resolve_ideal_bonds, make_restrained_eval_fn (#56, #65)."""
        from famex.embed.restraints import make_restrained_eval_fn
        from famex.embed.typing import assign_parameters, resolve_ideal_bonds

        calc = BatchedMockCalculator()
        cfg = MLIPEmbedConfig(
            n_trials=2,
            init_mode="dg",
            homotopy_steps_stage1=6,
            homotopy_steps_stage2=4,
            polish_steps=6,
        )
        geoms = embed_with_mlip("CCO", calculator=calc, n_conf=1, seed=0, config=cfg)
        assert len(geoms) == 1 and np.all(np.isfinite(geoms[0].get_positions()))

        # Trigger spectral fallback inside init_mode="dg" when embed_coordinates fails
        monkeypatch.setattr(
            "famex.embed.dgeom.embed_coordinates",
            lambda *_a, **_k: (_ for _ in ()).throw(ValueError("dg failed")),
        )
        geoms_fb = embed_with_mlip("CCO", calculator=calc, n_conf=1, seed=0, config=cfg)
        assert len(geoms_fb) == 1 and np.all(np.isfinite(geoms_fb[0].get_positions()))

        g_co = parse_smiles("CO")
        ideal = resolve_ideal_bonds(g_co, assign_parameters(g_co))
        assert (0, 1) in ideal and 1.1 < ideal[(0, 1)] < 1.8

        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        model = GraphRestraintModel([1, 1], [(0, 1)])
        eval_fn = make_restrained_eval_fn(
            h2, BatchedMLIPEvaluator(calc), model, w_topo=1.0, w_stereo=0.0
        )
        e, f, ok = eval_fn(np.array([0]), h2.get_positions().reshape(1, -1))
        assert e.shape == (1,) and f.shape == (1, 6) and bool(ok[0]) is True

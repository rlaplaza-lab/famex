"""Unit tests for global MLIP conformer search (minima:global)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import famex
from famex.cli import main
from famex.embed.conformers import (
    ConformerConfig,
    compute_heavy_automorphisms,
    generate_conformers,
    identify_rotatable_bonds,
    symmetry_aware_rmsd,
)
from famex.embed.parse import parse_smiles
from famex.io.geometry import Geometry
from tests.helpers import BatchedMockCalculator


class TestRotatableBondsAndSymmetryRMSD:
    def test_rotatable_bonds_organic_cases(self) -> None:
        for smi, include_polar_h, expected in (
            ("CCCC", False, 1),
            ("c1ccccc1", False, 0),
            ("NCCO", True, 3),
        ):
            g = parse_smiles(smi)
            rot = identify_rotatable_bonds(
                g.n_atoms,
                g.elements,
                [(i, j) for i, j, _o in g.bonds],
                bond_orders=g.bond_orders,
                include_polar_h=include_polar_h,
            )
            assert len(rot) == expected

    def test_symmetry_aware_rmsd_recognizes_equivalent_substituent_swap(self) -> None:
        symbols = ["C", "O", "O", "C"]
        bonds = [(0, 1), (0, 2), (0, 3)]
        pos_a = np.array(
            [[0.0, 0.0, 0.0], [1.2, 0.6, 0.0], [1.2, -0.6, 0.0], [-1.5, 0.0, 0.0]],
            dtype=np.float64,
        )
        pos_b = pos_a[[0, 2, 1, 3]].copy()
        heavy_idx, auts = compute_heavy_automorphisms(symbols, bonds)
        assert len(auts) == 2
        assert symmetry_aware_rmsd(pos_a, pos_b, heavy_idx, auts) == pytest.approx(0.0, abs=1e-8)


class TestGlobalConformerSearch:
    def test_generate_conformers_from_smiles_funnel_and_basin_hopping(self, caplog) -> None:
        from ase.calculators.calculator import Calculator, all_changes

        from famex.embed.parse import parse_smiles
        from famex.embed.restraints import GraphRestraintModel, check_topology_preserved

        butane_graph = parse_smiles("CCCC", add_h=True)
        butane_model = GraphRestraintModel.from_molgraph(butane_graph)

        class _TopologyPreservingCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(
                self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
            ):
                super().calculate(atoms, properties, system_changes)
                pos = np.asarray(self.atoms.get_positions(), dtype=np.float64)
                e_t, g_t = butane_model.energy_grad(
                    pos, w_topo=1.0, w_stereo=0.0, harmonic_bonds=True
                )
                # Soft Pauli repulsion wall so non-bonded/geminal H-H pairs stay physical.
                dvec = pos[butane_model.nb_j] - pos[butane_model.nb_i]
                dist = np.linalg.norm(dvec, axis=1)
                mask = dist < 1.6
                if np.any(mask):
                    diff = 1.6 - dist[mask]
                    e_t += float(2.0 * np.sum(diff**2))
                    unit = dvec[mask] / np.maximum(dist[mask], 1e-8)[:, None]
                    f_pair = (4.0 * diff)[:, None] * unit
                    np.add.at(g_t, butane_model.nb_i[mask], f_pair)
                    np.add.at(g_t, butane_model.nb_j[mask], -f_pair)
                self.results = {"energy": float(e_t), "forces": -g_t}

        topo_calc = _TopologyPreservingCalc()
        cfg = ConformerConfig(
            n_conf=3,
            n_init=4,
            seed_method="mlip",
            search_mode="funnel",
            guard_steps=4,
            coarse_steps=10,
            tight_steps=10,
            energy_window=100.0,
            rmsd_tol=0.15,
            energy_tol=0.0,
            seed=0,
        )
        assert ConformerConfig().energy_tol == pytest.approx(0.005)
        with caplog.at_level("WARNING"):
            ens = generate_conformers("CCCC", calculator=topo_calc, config=cfg)
        assert "relaxing filters for fallback" not in caplog.text
        assert ens.n_rejected_topology == 0
        assert 1 <= len(ens.conformers) <= cfg.n_conf
        assert len(ens.conformers) == len(ens.energies) == len(ens.boltzmann_weights)
        assert float(np.sum(ens.boltzmann_weights)) == pytest.approx(1.0, abs=1e-6)
        assert np.all(np.diff(ens.energies) >= -1e-8)
        assert ens.conformers[0].info["conformer_rank"] == 0
        assert ens.conformers[0].info["rel_energy_ev"] == pytest.approx(0.0, abs=1e-12)
        from famex.embed.conformers import _deduplicate_candidates

        bonds = [tuple(b) for b in ens.conformers[0].info["bonds"]]
        for conf in ens.conformers:
            assert check_topology_preserved(conf, bonds) is True
        h_idx, auts = compute_heavy_automorphisms(ens.conformers[0].get_chemical_symbols(), bonds)
        for i in range(len(ens.conformers)):
            for j in range(i + 1, len(ens.conformers)):
                rmsd_ij = symmetry_aware_rmsd(
                    ens.conformers[i].positions, ens.conformers[j].positions, h_idx, auts
                )
                assert rmsd_ij >= cfg.rmsd_tol - 1e-9

        bh_cfg = ConformerConfig(
            n_conf=3,
            n_init=3,
            seed_method="mlip",
            search_mode="basin_hopping",
            guard_steps=4,
            coarse_steps=8,
            tight_steps=8,
            max_basin_rounds=1,
            stall_rounds=1,
            basin_batch_size=2,
            energy_window=100.0,
            rmsd_tol=0.15,
            energy_tol=0.0,
            seed=1,
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            bh_ens = generate_conformers(ens.conformers[0], calculator=topo_calc, config=bh_cfg)
        assert "relaxing filters for fallback" not in caplog.text
        assert bh_ens.n_rejected_topology == 0
        assert 1 <= len(bh_ens.conformers) <= bh_cfg.n_conf
        assert bh_ens.n_generated >= len(bh_ens.conformers)
        for i in range(len(bh_ens.conformers)):
            for j in range(i + 1, len(bh_ens.conformers)):
                rmsd_ij = symmetry_aware_rmsd(
                    bh_ens.conformers[i].positions, bh_ens.conformers[j].positions, h_idx, auts
                )
                assert rmsd_ij >= bh_cfg.rmsd_tol - 1e-9

        # Explicitly verify filter-relaxation fallback and rigid-molecule Cartesian basin-hopping (#51, #56).
        caplog.clear()
        with caplog.at_level("WARNING"):
            fb_ens = generate_conformers(
                ens.conformers[0],
                calculator=BatchedMockCalculator(),
                config=ConformerConfig(
                    n_conf=2,
                    n_init=3,
                    guard_steps=2,
                    coarse_steps=4,
                    tight_steps=2,
                    energy_window=100.0,
                ),
            )
        assert "relaxing filters for fallback" in caplog.text
        assert fb_ens.n_rejected_topology > 0

        rigid_ens = generate_conformers(
            "O",
            calculator=BatchedMockCalculator(),
            config=ConformerConfig(
                n_conf=2,
                n_init=3,
                seed_method="mlip",
                search_mode="basin_hopping",
                guard_steps=1,
                coarse_steps=2,
                tight_steps=2,
                max_basin_rounds=1,
                basin_batch_size=2,
                energy_window=100.0,
            ),
        )
        assert 1 <= len(rigid_ens.conformers) <= 2
        assert np.all(np.isfinite(rigid_ens.energies))
        assert np.all(np.diff(rigid_ens.energies) >= -1e-8)

        # Pin _deduplicate_candidates semantics: energy_tol=0.0 prunes strictly by RMSD;
        # positive energy_tol only merges pairs within BOTH rmsd_tol and energy_tol.
        p0 = ens.conformers[0].positions.copy()
        p1 = p0.copy()
        p1[0, 0] += 0.01  # well below rmsd_tol=0.25
        kept_zero, pruned_zero, _win_zero = _deduplicate_candidates(
            [(0.0, p0), (0.5, p1)],
            heavy_indices=h_idx,
            automorphisms=auts,
            rmsd_tol=0.25,
            energy_tol=0.0,
            energy_window=10.0,
        )
        assert len(kept_zero) == 1
        assert pruned_zero == 1
        kept_pos, pruned_pos, _win_pos = _deduplicate_candidates(
            [(0.0, p0), (0.5, p1)],
            heavy_indices=h_idx,
            automorphisms=auts,
            rmsd_tol=0.25,
            energy_tol=0.05,
            energy_window=10.0,
        )
        assert len(kept_pos) == 2
        assert pruned_pos == 0
        kept_wide, pruned_wide, _win_wide = _deduplicate_candidates(
            [(0.0, p0), (0.5, p1)],
            heavy_indices=h_idx,
            automorphisms=auts,
            rmsd_tol=0.25,
            energy_tol=1.0,
            energy_window=10.0,
        )
        assert len(kept_wide) == 1
        assert pruned_wide == 1

    def test_automorphism_truncation_emits_warning(self, caplog) -> None:
        from famex.embed.conformers import compute_heavy_automorphisms

        # Star graph C(C)4 has 4! = 24 heavy-atom automorphisms; cap at 2 to trigger truncation warning.
        symbols = ["C", "C", "C", "C", "C"]
        bonds = [(0, 1), (0, 2), (0, 3), (0, 4)]
        with caplog.at_level("WARNING"):
            _h, auts = compute_heavy_automorphisms(symbols, bonds, max_automorphisms=2)
        assert len(auts) == 2
        assert any("truncated" in rec.message.lower() for rec in caplog.records)

    def test_generate_conformers_from_3d_atoms_and_explorer_strategy(self, tmp_path: Path) -> None:
        geom = Geometry(
            atoms=["O", "C", "C", "O"],
            positions=[
                [0.0, 0.0, 0.0],
                [1.4, 0.0, 0.0],
                [2.2, 1.3, 0.0],
                [3.5, 1.3, 0.5],
            ],
        )
        exp = famex.Explorer(atoms=geom, backend="mock", target="minima", strategy="global")
        explanation = exp.explain_run()
        assert explanation["valid"] is True
        assert explanation["strategy_key"] == "minima:global"

        res = exp.run(
            n_conf=3, n_init=4, guard_steps=4, coarse_steps=10, steps=10, energy_window=2.0
        )
        assert res["converged"] is True
        assert len(res["conformers"]) >= 1
        assert np.isfinite(float(res["energies"][0]))
        assert float(sum(res["boltzmann_weights"])) == pytest.approx(1.0, abs=1e-6)

        runner = CliRunner()
        dry = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "global",
                "CCO",
                "--embedder",
                "mlip",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert dry.exit_code == 0, dry.output
        assert "Dry-run analysis" in dry.output
        assert "Target: minima" in dry.output
        assert "Strategy: global" in dry.output

        out_xyz = tmp_path / "ethanol_global.xyz"
        run = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "global",
                "CCO",
                "--embedder",
                "mlip",
                "--backend",
                "mock",
                "--n-conf",
                "2",
                "--steps",
                "8",
                "--allow-unconverged",
                "--output",
                str(out_xyz),
            ],
        )
        assert run.exit_code == 0, run.output
        assert out_xyz.exists()

    def test_global_minima_preserves_ez_double_bond_stereo(self) -> None:
        from famex.embed.restraints import check_stereo_preserved

        trans_smi = "F/C=C/F"
        exp = famex.Explorer.from_smiles(
            trans_smi, embedder="mlip", backend="mock", target="minima", strategy="global"
        )
        res = exp.run(n_conf=1, steps=8, fmax=0.2)
        assert check_stereo_preserved(
            res["optimized_atoms"].get_positions(), parse_smiles(trans_smi)
        )

    def test_3d_only_excludes_multiple_bonds_warns_stereo_and_config_validation(
        self, caplog
    ) -> None:
        from ase import Atoms

        from famex.embed.conformers import _perceive_multiple_bond_orders_3d
        from famex.potentials.mock_potential import MockCalculator

        # 3D C=C double bond (~1.34 Å < 0.90 * 1.52) is perceived as order 2.0 and not rotatable.
        but2ene = Atoms(
            "CCCC",
            positions=[
                [0.0, 0.0, 0.0],
                [1.50, 0.0, 0.0],
                [2.17, 1.16, 0.0],  # d(1,2) = 1.34 Å (C=C)
                [3.67, 1.16, 0.0],
            ],
        )
        bonds = [(0, 1), (1, 2), (2, 3)]
        orders = _perceive_multiple_bond_orders_3d(but2ene, bonds)
        assert orders[(1, 2)] == 2.0
        assert orders[(0, 1)] == 1.0
        assert orders[(2, 3)] == 1.0
        assert identify_rotatable_bonds(4, ["C"] * 4, bonds, bond_orders=orders) == []

        with caplog.at_level("WARNING", logger="famex.embed.conformers"):
            generate_conformers(
                but2ene,
                calculator=MockCalculator(),
                config=ConformerConfig(
                    n_conf=1, n_init=2, guard_steps=2, coarse_steps=2, tight_steps=2
                ),
            )
        assert "stereochemistry cannot be enforced" in caplog.text

        for bad_kw, match in (
            ({"n_conf": 0}, "n_conf"),
            ({"n_init": 0}, "n_init"),
            ({"max_tight": 0}, "max_tight"),
            ({"seed_method": "bogus"}, "seed_method"),
            ({"search_mode": "bogus"}, "search_mode"),
            ({"energy_window": -1.0}, "energy_window"),
            ({"rmsd_tol": -0.1}, "rmsd_tol"),
            ({"energy_tol": -0.1}, "energy_tol"),
            ({"temperature": 0.0}, "temperature"),
            ({"coarse_fmax": 0.0}, "coarse_fmax"),
            ({"tight_fmax": 0.0}, "tight_fmax"),
            ({"spin": 0}, "spin"),
            ({"seed": -1}, "seed"),
        ):
            with pytest.raises(ValueError, match=match):
                ConformerConfig(**bad_kw)  # type: ignore[arg-type]

        # Permuted 3D geometry carrying info["smiles"] must not inherit mismatched SMILES bonds.
        from famex.embed.conformers import _prepare_base_inputs
        from famex.io.reaction import get_bonds

        permuted_h2o = Geometry(
            atoms=["H", "O", "H"],
            positions=[[0.96, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        )
        permuted_h2o.info["smiles"] = "O"
        expected_bonds = get_bonds(permuted_h2o)
        _base, _coords, resolved_bonds, recovered_graph = _prepare_base_inputs(
            permuted_h2o,
            calculator=MockCalculator(),
            cfg=ConformerConfig(n_conf=1),
            reseed_from_smiles=False,
        )
        assert resolved_bonds == expected_bonds
        assert recovered_graph is None


def test_conformers_spin_forwarding_energy_window_and_underdelivery(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover spin forwarding on primary/reseed SMILES paths (#14/#56), window count (#42), and warning (#12)."""
    from ase import Atoms

    from famex.embed.conformers import _deduplicate_candidates, _prepare_base_inputs
    from famex.potentials.mock_potential import MockCalculator

    seen_spins: list[int | None] = []
    from famex.embed.api import embed_smiles as real_embed_smiles

    def _spy_embed(smiles: str, **kwargs):
        seen_spins.append(kwargs.get("spin"))
        return real_embed_smiles(smiles, **kwargs)

    monkeypatch.setattr("famex.embed.api.embed_smiles", _spy_embed)
    cfg = ConformerConfig(
        n_conf=2,
        n_init=2,
        seed_method="mlip",
        spin=2,
        guard_steps=2,
        coarse_steps=2,
        tight_steps=2,
        seed=0,
    )
    # Primary SMILES path forwards spin=2
    _prepare_base_inputs("[CH3]", calculator=MockCalculator(), cfg=cfg)
    assert seen_spins == [2]

    # Reseed-from-SMILES path also forwards spin=2
    seed_atoms = real_embed_smiles("[CH3]", n_conf=1, seed=0, spin=2, calculator=MockCalculator())[
        0
    ]
    seed_atoms.info["smiles"] = "[CH3]"
    _prepare_base_inputs(seed_atoms, calculator=MockCalculator(), cfg=cfg, reseed_from_smiles=True)
    assert seen_spins == [2, 2]

    # _deduplicate_candidates tracks energy-window rejections separately (#42)
    a0 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    a1 = Atoms("H2", positions=[[0, 0, 0], [1.20, 0, 0]])
    kept, n_dup, n_win = _deduplicate_candidates(
        [(0.0, a0.get_positions()), (5.0, a1.get_positions())],
        heavy_indices=np.array([0, 1], dtype=np.intp),
        automorphisms=[np.array([0, 1], dtype=np.intp)],
        rmsd_tol=0.1,
        energy_tol=0.0,
        energy_window=1.0,
    )
    assert len(kept) == 1
    assert n_dup == 0
    assert n_win == 1

    # Under-delivery warning when fewer than n_conf unique conformers survive (#12)
    with caplog.at_level("WARNING", logger="famex.embed.conformers"):
        ens = generate_conformers(
            "O",
            calculator=MockCalculator(),
            config=ConformerConfig(
                n_conf=5,
                n_init=2,
                seed_method="mlip",
                guard_steps=2,
                coarse_steps=2,
                tight_steps=2,
                seed=0,
            ),
        )
    assert len(ens.conformers) < 5
    assert "Conformer search returned 1 unique conformer(s)" in caplog.text
    assert "requested up to 5" in caplog.text
    assert ens.n_failed_optimization == 0
    assert ens.n_truncated == 0

    # #42: n_truncated counts candidates dropped by max_tight / n_conf caps (lightweight 3D input).
    chain = Geometry(
        atoms=["O", "C", "C", "O"],
        positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.2, 1.3, 0.0], [3.5, 1.3, 0.5]],
    )
    ens_cap = generate_conformers(
        chain,
        calculator=MockCalculator(),
        config=ConformerConfig(
            n_conf=1,
            n_init=4,
            max_tight=2,
            seed_method="mlip",
            guard_steps=2,
            coarse_steps=2,
            tight_steps=2,
            rmsd_tol=0.0,
            energy_window=100.0,
            seed=0,
        ),
    )
    assert len(ens_cap.conformers) == 1
    assert ens_cap.n_truncated >= 1

    # Multi-fragment SMILES, 3D Geometry, and Atoms with info['mult'] honor explicit spin.
    calc = MockCalculator()
    cfg3 = ConformerConfig(n_conf=1, n_init=1, seed_method="mlip", spin=3, seed=0)
    raw = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    raw.info["mult"] = 1
    for inp in (
        Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]], charge=0, mult=1),
        raw,
    ):
        tpl, _c, _b, _gr = _prepare_base_inputs(inp, calculator=calc, cfg=cfg3)
        assert tpl.mult == 3
        assert tpl.info["spin"] == 3
        assert "mult" not in tpl.info

    # GlobalMinimaStrategy warns when given multiple structures.
    capsys.readouterr()
    exp_multi = famex.Explorer(
        [chain.copy(), chain.copy()], backend="mock", target="minima", strategy="global"
    )
    exp_multi.run(n_conf=1, n_init=2, guard_steps=2, coarse_steps=2, steps=2)
    assert "operates on a single structure; ignoring 1 extra" in capsys.readouterr().err

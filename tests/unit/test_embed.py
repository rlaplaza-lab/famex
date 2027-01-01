"""Tests for RDKit-free SMILES distance-geometry embedding."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase.data import atomic_numbers
from click.testing import CliRunner
from scipy.linalg import orthogonal_procrustes

import famex
from famex.cli import main
from famex.core.file_io import write_atoms_safely
from famex.embed.bounds import _smooth, torsion_distance
from famex.embed.cleanup import (
    UFFModel,
    _improper_planar_energy,
    _nonbonded_energy,
    chiral_volume_energy,
    torsion_energy,
)
from famex.embed.dgeom import _classical_mds, embed_coordinates
from famex.embed.parse import ChiralCenter, EZBond, MolGraph, parse_smiles
from famex.embed.typing import AtomParams, angle_force_constant, assign_parameters, bond_length
from famex.io.geometry import Geometry
from famex.io.reaction import load_structure_or_smiles
from tests.helpers import assert_central_fd_grad, min_geometry_distance


def _symbols(atoms: Geometry) -> list[str]:
    return list(atoms.get_chemical_symbols())


def _dist(atoms: Geometry, i: int, j: int) -> float:
    return float(np.linalg.norm(atoms.positions[i] - atoms.positions[j]))


def _parsed_volume(geom: Geometry, center: int, neighbors: tuple[int, int, int, int]) -> float:
    pos = geom.positions
    a, b, c = neighbors[:3]
    v1 = pos[a] - pos[center]
    v2 = pos[b] - pos[center]
    v3 = pos[c] - pos[center]
    return float(np.dot(v1, np.cross(v2, v3)))


def _mol_graph(
    elements: list[str],
    bond_orders: dict[tuple[int, int], float],
    *,
    chiral: list[ChiralCenter] | None = None,
    ez: list[EZBond] | None = None,
) -> MolGraph:
    n = len(elements)
    return MolGraph(
        elements=elements,
        numbers=[int(atomic_numbers[el]) for el in elements],
        charges=[0] * n,
        aromatic=[False] * n,
        bond_orders=bond_orders,
        chiral=chiral or [],
        ez=ez or [],
        total_charge=0,
        implicit_h=[0] * n,
        atom_maps=[0] * n,
    )


def _assert_numeric_gradient(
    smiles_or_model: str | UFFModel, coords: np.ndarray | None = None
) -> None:
    if isinstance(smiles_or_model, str):
        graph = parse_smiles(smiles_or_model)
        params = assign_parameters(graph)
        coords = embed_coordinates(graph, params, np.random.default_rng(0), deterministic=True)
        model = UFFModel(graph, params)
    else:
        assert coords is not None
        model = smiles_or_model
    assert_central_fd_grad(model.energy_grad, np.asarray(coords, dtype=float).reshape(-1))


class TestUFFParameters:
    def test_single_bond_lengths(self) -> None:
        # Reference UFF bond lengths from Rappé et al., J. Am. Chem. Soc. 1992, 114, 10024
        carbon_sp3 = AtomParams("C_3", 6, 0.757, 109.471, 3.851, 0.105, 1.912, 5.343, 4)
        carbon_ar = AtomParams("C_R", 6, 0.729, 120.0, 3.851, 0.105, 1.912, 5.343, 3)
        alkene = AtomParams("C_2", 6, 0.732, 120.0, 3.851, 0.105, 1.912, 5.343, 3)
        hydrogen = AtomParams("H_", 1, 0.354, 180.0, 2.886, 0.044, 0.712, 4.528, 1)
        oxygen = AtomParams("O_3", 8, 0.658, 104.51, 3.500, 0.060, 2.300, 8.741, 2)
        assert bond_length(carbon_sp3, carbon_sp3, 1.0) == pytest.approx(1.514, abs=1e-4)
        assert bond_length(carbon_ar, carbon_ar, 1.5) == pytest.approx(1.3793, abs=5e-4)
        assert bond_length(alkene, alkene, 2.0) == pytest.approx(1.3288, abs=5e-4)
        assert bond_length(oxygen, hydrogen, 1.0) == pytest.approx(0.9903, abs=5e-4)

    def test_linear_angle_constant(self) -> None:
        linear = angle_force_constant(1.912, 1.912, 1.2, 1.2, 180.0)
        near = angle_force_constant(1.912, 1.912, 1.2, 1.2, 179.0)
        assert linear > 0.0
        assert linear == pytest.approx(175.6259, abs=1e-2)
        assert abs(linear - near) < 1.0

    def test_uff_model_all_terms_match_central_finite_differences(self) -> None:
        """Verify UFFModel.energy_grad against FD across bond/angle/torsion/improper/LJ/chiral."""
        graph = _mol_graph(
            ["F", "C", "C", "C", "H", "Cl", "F", "H", "H"],
            {
                (0, 1): 1.0,
                (1, 2): 2.0,
                (1, 4): 1.0,
                (2, 3): 1.0,
                (2, 8): 1.0,
                (3, 5): 1.0,
                (3, 6): 1.0,
                (3, 7): 1.0,
            },
            chiral=[ChiralCenter(center=3, neighbors=(2, 6, 5, 7))],
            ez=[EZBond(ligand_a=0, anchor_a=1, anchor_b=2, ligand_b=3, kind="trans")],
        )
        model = UFFModel(graph, assign_parameters(graph))
        assert (
            model.bond_i.size,
            model.ang_i.size,
            model.tor_i.size,
            model.imp_c.size,
            model.chi_a.size,
            model.pair_i.size,
            int(np.sum(model.pair_w == 0.5)),
        ) == (8, 12, 4, 2, 1, 16, 10)

        coords = np.array(
            [
                [-0.68, 1.15, 0.18],
                [0.00, 0.00, 0.00],
                [1.36, 0.00, 0.00],
                [2.12, -1.22, 0.35],
                [-0.55, -0.94, -0.10],
                [3.65, -1.35, -0.15],
                [1.60, -2.40, -0.10],
                [2.12, -1.22, 1.45],
                [1.92, 0.93, -0.15],
            ],
            dtype=float,
        )
        scratch = np.zeros_like(coords)
        assert (
            torsion_energy(
                coords,
                scratch,
                model.tor_i,
                model.tor_j,
                model.tor_k,
                model.tor_l,
                model.tor_v2,
                model.tor_v1,
                model.tor_v1_sign,
            )
            > 0.0
        )
        assert (
            _improper_planar_energy(
                coords, scratch, model.imp_c, model.imp_a, model.imp_b, model.imp_d
            )
            > 0.0
        )
        assert (
            chiral_volume_energy(
                coords, scratch, model.chi_a, model.chi_b, model.chi_c, model.chi_d, model.chi_vmin
            )
            > 0.0
        )
        assert (
            _nonbonded_energy(
                coords,
                scratch,
                model.pair_i,
                model.pair_j,
                model.pair_x,
                model.pair_d,
                model.pair_w,
            )
            != 0.0
        )
        _assert_numeric_gradient(model, coords)

    def test_torsion_distances(self) -> None:
        cis = torsion_distance(1.5, 1.34, 1.5, 120.0, 120.0, 0.0)
        trans = torsion_distance(1.5, 1.34, 1.5, 120.0, 120.0, math.pi)
        assert cis == pytest.approx(2.84)
        assert trans == pytest.approx(math.sqrt((1.5 * math.sqrt(3.0)) ** 2 + 2.84**2))

    def test_classical_mds_recovers_points(self) -> None:
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [0.4, 1.2, 0.0],
                [0.2, 0.3, 1.1],
            ]
        )
        dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        embedded = _classical_mds(dist)
        left = embedded - embedded.mean(axis=0)
        right = points - points.mean(axis=0)
        rotation, _scale = orthogonal_procrustes(left, right)
        assert np.allclose(left @ rotation, right, atol=1e-8)

    def test_smoothing_raises_triangle_violation(self) -> None:
        lower = np.zeros((3, 3))
        upper = np.full((3, 3), 10.0)
        np.fill_diagonal(upper, 0.0)
        lower[0, 1] = lower[1, 0] = 4.0
        upper[0, 1] = upper[1, 0] = 4.0
        upper[1, 2] = upper[2, 1] = 1.0
        _smooth(lower, upper)
        assert lower[0, 2] == pytest.approx(3.0)
        assert lower[2, 0] == pytest.approx(3.0)


class TestEmbedMolecules:
    def test_ethanol_and_benzene(self) -> None:
        ethanol = famex.smiles_to_atoms("CCO", seed=1)
        assert isinstance(ethanol, Geometry)
        syms = _symbols(ethanol)
        assert (syms.count("C"), syms.count("O"), syms.count("H")) == (2, 1, 6)
        carbons, oxygen = [i for i, s in enumerate(syms) if s == "C"], syms.index("O")
        assert 1.40 < _dist(ethanol, carbons[0], carbons[1]) < 1.70
        assert 1.25 < min(_dist(ethanol, c, oxygen) for c in carbons) < 1.60
        assert min_geometry_distance(ethanol) > 0.6

        benzene = famex.smiles_to_atoms("c1ccccc1", seed=0)
        assert isinstance(benzene, Geometry)
        b_syms = _symbols(benzene)
        assert (b_syms.count("C"), b_syms.count("H")) == (6, 6)
        b_carbons = [i for i, s in enumerate(b_syms) if s == "C"]
        cc = [
            _dist(benzene, i, j)
            for left, i in enumerate(b_carbons)
            for j in b_carbons[left + 1 :]
            if _dist(benzene, i, j) < 1.7
        ]
        assert len(cc) == 6
        assert all(1.28 < d < 1.55 for d in cc)
        centered = benzene.positions[b_carbons] - benzene.positions[b_carbons].mean(axis=0)
        normal = np.linalg.svd(centered)[2][-1]
        assert float(np.sqrt(np.mean(np.square(centered @ normal)))) < 0.05
        assert min_geometry_distance(benzene) > 0.6

    def test_salt_and_noble_gas(self) -> None:
        salt = famex.smiles_to_atoms("[Na+].[Cl-]", seed=0)
        assert isinstance(salt, Geometry)
        assert salt.charge == 0
        assert len(salt) == 2
        assert 1.8 < _dist(salt, 0, 1) < 6.0
        xenon = famex.smiles_to_atoms("[Xe]", seed=0)
        assert isinstance(xenon, Geometry)
        assert _symbols(xenon) == ["Xe"]

    def test_nickel_carbonyl(self) -> None:
        geom = famex.smiles_to_atoms("[Ni](C#[O])(C#[O])(C#[O])C#[O]", seed=0)
        assert isinstance(geom, Geometry)
        syms = _symbols(geom)
        assert (syms.count("Ni"), syms.count("C"), syms.count("O"), syms.count("H")) == (1, 4, 4, 0)
        ni = syms.index("Ni")
        carbons = [i for i, s in enumerate(syms) if s == "C"]
        oxygens = [i for i, s in enumerate(syms) if s == "O"]
        for c in carbons:
            assert 1.45 < _dist(geom, ni, c) < 2.40
            ox = min(oxygens, key=lambda idx: _dist(geom, c, idx))
            assert 1.00 < _dist(geom, c, ox) < 1.35
            assert float(geom.get_angle(ni, c, ox)) > 150.0
        assert min_geometry_distance(geom) > 0.6

    def test_charge_spin_and_multiple_conformers(self, caplog: pytest.LogCaptureFixture) -> None:
        from famex.embed.conformers import (
            PRE_DEDUP_RMSD,
            compute_heavy_automorphisms,
            symmetry_aware_rmsd,
        )

        # Default add_h=True radical keeps explicit H count without inferring spin.
        methyl = famex.smiles_to_atoms("[CH3]", seed=0)
        assert isinstance(methyl, Geometry)
        assert len(methyl) == 4
        assert methyl.charge == 0
        assert "spin" not in methyl.info
        assert "spin_inferred" not in methyl.info

        # Rigid 3-heavy-atom ethanol collapses to 1 unique heavy-atom conformer and warns.
        with caplog.at_level("WARNING", logger="famex.embed.api"):
            cco_confs = famex.smiles_to_atoms("CCO", n_conf=2, seed=0)
        assert isinstance(cco_confs, list)
        assert len(cco_confs) == 1
        assert len(cco_confs[0]) == 9
        assert min_geometry_distance(cco_confs[0]) > 0.6
        assert "found only 1 unique conformer(s)" in caplog.text

        # Flexible alkane produces >=2 distinct conformers respecting symmetry-aware RMSD.
        conformers = famex.smiles_to_atoms("CCCC", n_conf=3, seed=0)
        assert isinstance(conformers, list)
        assert len(conformers) >= 2
        assert all(
            np.isfinite(c.positions).all() and min_geometry_distance(c) > 0.6 for c in conformers
        )
        bonds = [tuple(b) for b in conformers[0].info["bonds"]]
        h_idx, auts = compute_heavy_automorphisms(conformers[0].get_chemical_symbols(), bonds)
        for i in range(len(conformers)):
            for j in range(i + 1, len(conformers)):
                assert (
                    symmetry_aware_rmsd(
                        conformers[i].positions, conformers[j].positions, h_idx, auts
                    )
                    >= PRE_DEDUP_RMSD - 1e-9
                )
        assert conformers[0].info["bonds"] is not conformers[1].info["bonds"]
        conformers[0].info["bonds"].append([0, len(conformers[0]) - 1])
        assert [0, len(conformers[0]) - 1] not in conformers[1].info["bonds"]

        with pytest.raises(ValueError, match="seed"):
            famex.smiles_to_atoms("O", seed=-1)

    def test_tetrahedral_and_double_bond_stereo(self) -> None:
        counter, clockwise = parse_smiles("[C@H](Br)(Cl)F"), parse_smiles("[C@@H](Br)(Cl)F")
        assert len(counter.chiral) == 1
        assert len(clockwise.chiral) == 1
        emb_at = famex.smiles_to_atoms("[C@H](Br)(Cl)F", seed=1)
        emb_atat = famex.smiles_to_atoms("[C@@H](Br)(Cl)F", seed=1)
        assert isinstance(emb_at, Geometry)
        assert isinstance(emb_atat, Geometry)

        def volume(geom: Geometry) -> float:
            syms = _symbols(geom)
            c, br, cl, fl = (syms.index(el) for el in ("C", "Br", "Cl", "F"))
            p = geom.positions
            return float(np.dot(p[br] - p[c], np.cross(p[cl] - p[c], p[fl] - p[c])))

        # Absolute OpenSMILES signs: looking H->C, Br->Cl->F is CCW for @ (<0) and CW for @@ (>0)
        assert volume(emb_at) < -0.5
        assert volume(emb_atat) > 0.5
        assert _parsed_volume(emb_at, counter.chiral[0].center, counter.chiral[0].neighbors) > 0.0
        assert (
            _parsed_volume(emb_atat, clockwise.chiral[0].center, clockwise.chiral[0].neighbors)
            > 0.0
        )

        trans, cis = parse_smiles(r"F/C=C/F"), parse_smiles(r"F/C=C\F")
        assert trans.ez
        assert trans.ez[0].kind == "trans"
        assert cis.ez
        assert cis.ez[0].kind == "cis"
        trans_g, cis_g = (
            famex.smiles_to_atoms(r"F/C=C/F", seed=0),
            famex.smiles_to_atoms(r"F/C=C\F", seed=0),
        )
        assert isinstance(trans_g, Geometry)
        assert isinstance(cis_g, Geometry)
        f_dist = lambda g: _dist(g, *[i for i, s in enumerate(_symbols(g)) if s == "F"])  # noqa: E731
        assert f_dist(trans_g) > f_dist(cis_g) + 0.4

    def test_three_stereocenters(self) -> None:
        smiles = "C[C@H](F)[C@H](F)[C@H](F)C"
        graph = parse_smiles(smiles)
        geom = famex.smiles_to_atoms(smiles, seed=0)
        assert isinstance(geom, Geometry)
        symbols = _symbols(geom)
        for spec in graph.chiral:
            assert _parsed_volume(geom, spec.center, spec.neighbors) > 0.2
            hydrogens = [nb for nb in spec.neighbors if symbols[nb] == "H"]
            assert hydrogens
            for hydrogen in hydrogens:
                assert 0.95 < _dist(geom, spec.center, hydrogen) < 1.25

    def test_diastereomers_keep_opposite_configuration(self) -> None:
        same = "C[C@H](F)[C@H](F)C"
        other = "C[C@H](F)[C@@H](F)C"
        spec = parse_smiles(same).chiral[1]
        same_geom = famex.smiles_to_atoms(same, seed=0)
        other_geom = famex.smiles_to_atoms(other, seed=0)
        assert isinstance(same_geom, Geometry)
        assert isinstance(other_geom, Geometry)
        assert _parsed_volume(same_geom, spec.center, spec.neighbors) > 0.2
        assert _parsed_volume(other_geom, spec.center, spec.neighbors) < -0.2

    def test_invalid_smiles_and_embedder(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            famex.smiles_to_atoms("[C")
        with pytest.raises(ValueError, match="embedder"):
            famex.smiles_to_atoms("O", embedder="obabel")

    @pytest.mark.parametrize("smiles", ["O", "CCCC", "O=C=O", "[S](F)(F)(F)(F)(F)F"])
    def test_cleanup_gradient(self, smiles: str) -> None:
        _assert_numeric_gradient(smiles)

    def test_parse_rejects_dummy_x_and_caches_are_immutable(self) -> None:
        with pytest.raises(ValueError, match="Unknown element"):
            parse_smiles("[X]")
        graph = parse_smiles("CCO")
        assert isinstance(graph.bonds, tuple)
        assert isinstance(graph.neighbor_lists, tuple)
        assert all(isinstance(nbs, tuple) for nbs in graph.neighbor_lists)

    def test_typing_uses_total_cn_when_add_h_false(self) -> None:
        amine = parse_smiles("CN", add_h=False)
        amine_params = assign_parameters(amine)
        n_idx = amine.elements.index("N")
        assert amine_params[n_idx].name == "N_3"
        assert amine_params[n_idx].cn == 3

        isobutane = parse_smiles("CC(C)C", add_h=False)
        iso_params = assign_parameters(isobutane)
        central = next(i for i, nbs in enumerate(isobutane.neighbor_lists) if len(nbs) == 3)
        assert iso_params[central].name == "C_3"
        assert iso_params[central].cn == 4

    def test_symmetric_spec_volume_responds_to_fourth_ligand(self) -> None:
        from famex.embed.dgeom import _reflect_across_origin_normal, _spec_volume

        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ]
        )
        vol_before = _spec_volume(coords, (1, 2, 3, 4))
        assert vol_before > 0.0
        origin = coords[1]
        normal = np.cross(coords[2] - origin, coords[3] - origin)
        _reflect_across_origin_normal(coords, [4], origin, normal)
        vol_after = _spec_volume(coords, (1, 2, 3, 4))
        assert vol_after < 0.0


class TestEmbedCLI:
    def test_smiles_api_writes_xyz(self, tmp_path) -> None:
        out = tmp_path / "ethanol.xyz"
        geom = famex.smiles_to_atoms("CCO", seed=0)
        write_atoms_safely(geom, out)
        assert out.exists()
        loaded = load_structure_or_smiles(str(out))
        assert len(loaded) == 9

    @pytest.mark.parametrize(
        ("cmd", "expected_code", "needle"),
        [
            (
                "minima --strategy interpolate C --product C --backend mock --dry-run",
                0,
                "Strategy: interpolate",
            ),
            ("minima no_such_molecule.xyz --backend mock --dry-run", 2, "File not found"),
            ("ts --strategy local O --backend aimnet2 --dry-run", 0, "Target: ts"),
            (
                "ts --strategy interpolate O --product C --backend mock --dry-run",
                2,
                "Atom formulas do not match",
            ),
            ("embed O", 2, "No such command"),
            ("fetch water", 2, "No such command"),
        ],
    )
    def test_minima_accepts_smiles_and_rejects_missing_files(
        self, cmd: str, expected_code: int, needle: str
    ) -> None:
        res = CliRunner().invoke(main, cmd.split())
        assert res.exit_code == expected_code, res.output
        assert needle in res.output

    def test_existing_file_is_not_parsed_as_smiles(self, tmp_path) -> None:
        xyz = tmp_path / "water.xyz"
        xyz.write_text("3\ncharge=0 spin=1\nO 0 0 0\nH 0 0 1\nH 0 1 0\n")
        atoms = load_structure_or_smiles(str(xyz))
        assert len(atoms) == 3
        assert atoms.get_chemical_symbols()[0] == "O"

    def test_uff_halogen_radii_table(self) -> None:
        from famex.embed.typing import _load_uff_data

        table = _load_uff_data()[0]
        assert table["F_"]["r"] == pytest.approx(0.668, abs=1e-4)
        assert table["Cl"]["r"] == pytest.approx(1.044, abs=1e-4)
        assert table["Br"]["r"] == pytest.approx(1.192, abs=1e-4)
        assert table["I_"]["r"] == pytest.approx(1.382, abs=1e-4)

    def test_distance_bounds_triangle_inequality_and_embed_min_distance(self) -> None:
        from famex.embed.bounds import distance_bounds

        graph = _mol_graph(
            ["C", "C", "I", "H", "H", "H", "H", "H"],
            {
                (0, 1): 1.0,
                (1, 2): 1.0,
                (0, 3): 1.0,
                (0, 4): 1.0,
                (0, 5): 1.0,
                (1, 6): 1.0,
                (1, 7): 1.0,
            },
        )
        params = assign_parameters(graph)
        lower, upper = distance_bounds(graph, params)
        assert np.all(lower <= upper + 1e-12)
        coords = embed_coordinates(graph, params, np.random.default_rng(0), deterministic=True)
        dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        iu = np.triu_indices(len(coords), k=1)
        assert float(dists[iu].min()) > 0.70


def test_embed_bounds_and_h2_geometry_score() -> None:
    from famex.embed.bounds import distance_bounds
    from famex.embed.dgeom import geometry_score

    h2 = _mol_graph(["H", "H"], {(0, 1): 1.0})
    params = assign_parameters(h2)
    lower, upper = distance_bounds(h2, params)
    assert lower[0, 1] < upper[0, 1]
    assert geometry_score(np.array([[0.0, 0.0, 0.0], [0.708, 0.0, 0.0]]), h2, params) < 0.05


def test_embed_parse_rejects_unsupported_stereo_instead_of_dropping() -> None:
    import sys
    import types
    from types import SimpleNamespace
    from unittest.mock import patch

    class _MockGraph(SimpleNamespace):
        def __getitem__(self, key: int) -> list[int]:
            return self.adj[key]

    fake_pysmiles = types.ModuleType("pysmiles")
    fake_pysmiles.read_smiles = lambda *_a, **_kw: _MockGraph(  # type: ignore[attr-defined]
        nodes={0: {"element": "C", "charge": 0, "hcount": 4, "rs_isomer": "invalid"}},
        edges=lambda data=False: [],
    )
    with (
        patch.dict(sys.modules, {"pysmiles": fake_pysmiles}),
        pytest.raises(ValueError, match="Unsupported non-tetrahedral chiral specification"),
    ):
        parse_smiles("C")

    # Regression: upstream pysmiles puts leading-atom bracket H at index 1 instead of OpenSMILES index 0.
    fake_pysmiles.read_smiles = lambda *_a, **_kw: _MockGraph(  # type: ignore[attr-defined]
        nodes={
            0: {"element": "C", "charge": 0, "_atom_str": "[C@H]", "rs_isomer": (1, 4, 2, 3)},
            1: {"element": "Br", "charge": 0, "_atom_str": "Br"},
            2: {"element": "Cl", "charge": 0, "_atom_str": "Cl"},
            3: {"element": "F", "charge": 0, "_atom_str": "F"},
            4: {"element": "H", "charge": 0},
        },
        adj={0: [1, 2, 3, 4], 1: [0], 2: [0], 3: [0], 4: [0]},
        edges=lambda data=False: [(0, nb, {"order": 1}) for nb in (1, 2, 3, 4)],
    )
    with patch.dict(sys.modules, {"pysmiles": fake_pysmiles}):
        parsed = parse_smiles("[C@H](Br)(Cl)F")
    assert parsed.chiral[0].neighbors == (4, 1, 2, 3)


def test_embed_1_4_nonbonded_included_and_scaled() -> None:
    from famex.embed.bounds import is_planar_pi_bond, torsion_distance

    graph = _mol_graph(["C"] * 4, {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0})
    model = UFFModel(graph, assign_parameters(graph))
    assert list(zip(model.pair_i.tolist(), model.pair_j.tolist(), strict=True)) == [(0, 3)]
    assert model.pair_w.tolist() == [pytest.approx(0.5)]
    assert model.pair_repulsive_only.tolist() == [False]
    assert is_planar_pi_bond(1.5, 92.2, 120.0) is True
    assert is_planar_pi_bond(2.0, 103.2, 120.0) is False
    assert torsion_distance(1.5, 1.5, 1.5, 109.5, 109.5, np.pi) > 3.0


def test_embed_cleanup_intramolecular_vs_intermolecular_pairs() -> None:
    """Intramolecular >=1-6 pairs are not repulsive-only; disconnected pairs are."""
    octane = _mol_graph(["C"] * 8, {(i, i + 1): 1.0 for i in range(7)})
    assert not np.any(UFFModel(octane, assign_parameters(octane)).pair_repulsive_only)
    dimer = _mol_graph(["C", "C"], {})
    assert bool(UFFModel(dimer, assign_parameters(dimer)).pair_repulsive_only[0]) is True


def test_dgeom_signed_tetrahedral_volume_and_pack_fragments_along_x() -> None:
    """Verify pure-NumPy tetrahedral volume orientation and fragment packing without pysmiles."""
    from famex.embed.cleanup import signed_tetrahedral_volume
    from famex.embed.dgeom import pack_fragments_along_x

    tet = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    vol = float(signed_tetrahedral_volume(tet, 1, 2, 3, 0))
    assert abs(vol) == pytest.approx(0.25, rel=1e-12)
    reflected = tet.copy()
    reflected[:, 2] *= -1.0
    assert float(signed_tetrahedral_volume(reflected, 1, 2, 3, 0)) == pytest.approx(-vol, rel=1e-12)

    f1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    f2 = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    packed = pack_fragments_along_x(4, [6, 6, 6, 6], [([0, 1], f1), ([2, 3], f2)])
    assert packed.shape == (4, 3)
    min_inter = min(float(np.linalg.norm(packed[i] - packed[j])) for i in (0, 1) for j in (2, 3))
    assert min_inter >= 2.0


def test_extended_opensmiles_stereo_normalization() -> None:
    """Extended OpenSMILES tetrahedral tags normalize unconditionally (no RDKit required)."""
    from famex.embed.parse import _normalize_extended_stereo_tags

    assert _normalize_extended_stereo_tags("[C@TH1](Br)(Cl)F") == "[C@](Br)(Cl)F"
    assert _normalize_extended_stereo_tags("[C@TH2H](Br)(Cl)F") == "[C@@H](Br)(Cl)F"
    for unsupported in ("[C@AL1]=C=C", "[Pt@SP1](Cl)(Cl)(N)N", "[C@TH3](Br)(Cl)F"):
        with pytest.raises(ValueError, match="Unsupported non-tetrahedral stereo"):
            _normalize_extended_stereo_tags(unsupported)


def _has_rdkit() -> bool:
    import importlib.util

    return importlib.util.find_spec("rdkit") is not None


_RDKIT_PARAM = pytest.param(
    "rdkit",
    marks=pytest.mark.skipif(not _has_rdkit(), reason="rdkit is not installed"),
)


@pytest.mark.parametrize("embedder", ["pysmiles", _RDKIT_PARAM])
def test_embedder_parity_water_charge_repeatability_and_cli(embedder: str) -> None:
    from famex.embed.api import smiles_pair_to_atoms

    water = famex.smiles_to_atoms("O", seed=0, embedder=embedder)
    assert isinstance(water, Geometry)
    assert water.info["embedder"] == embedder
    assert _symbols(water) == ["O", "H", "H"]
    assert (water.charge, water.mult) == (0, 1)
    assert all(0.90 < _dist(water, 0, h) < 1.12 for h in (1, 2))
    assert 95.0 < float(water.get_angle(1, 0, 2)) < 115.0
    assert min_geometry_distance(water) > 0.7

    ammonium = famex.smiles_to_atoms("[NH4+]", seed=0, embedder=embedder)
    assert isinstance(ammonium, Geometry)
    assert len(ammonium) == 5
    assert (ammonium.charge, ammonium.mult) == (1, 1)

    first = famex.smiles_to_atoms("CO", seed=2, embedder=embedder)
    second = famex.smiles_to_atoms("CO", seed=2, embedder=embedder)
    assert isinstance(first, Geometry)
    assert isinstance(second, Geometry)
    np.testing.assert_allclose(first.positions, second.positions)

    radical = famex.smiles_to_atoms("[CH3]", add_h=False, seed=0, embedder=embedder)
    assert isinstance(radical, Geometry)
    assert radical.charge == 0
    assert "spin" not in radical.info
    assert "spin_inferred" not in radical.info

    radical_d = famex.smiles_to_atoms("[CH3]", add_h=False, seed=0, embedder=embedder, spin=2)
    assert isinstance(radical_d, Geometry)
    assert radical_d.mult == 2
    assert radical_d.info["spin"] == 2

    r_geom, p_geom = smiles_pair_to_atoms("CO", "OC", seed=0, embedder=embedder)
    assert _symbols(r_geom) == _symbols(p_geom)
    with pytest.raises(ValueError, match="seed"):
        smiles_pair_to_atoms("CO", "OC", seed=-1, embedder=embedder)

    assert Geometry.from_smiles("O", seed=0, embedder=embedder).info["embedder"] == embedder
    assert (
        len(
            famex.Explorer.from_smiles("O", backend="mock", seed=0, embedder=embedder).atoms_list[0]
        )
        == 3
    )

    res = CliRunner().invoke(
        main,
        [
            "minima",
            "--strategy",
            "local",
            "O",
            "--embedder",
            embedder,
            "--backend",
            "mock",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0
    assert "Dry-run analysis" in res.output


def test_dry_run_non_mlip_warns_and_smiles_pair_supports_dry_run(caplog) -> None:
    from famex.embed.api import smiles_pair_to_atoms

    with caplog.at_level("WARNING", logger="famex.embed.api"):
        geom = famex.smiles_to_atoms("O", seed=0, embedder="pysmiles", dry_run=True)
    assert isinstance(geom, Geometry)
    assert "dry_run=True only applies to embedder='mlip'" in caplog.text

    r_dry, p_dry = smiles_pair_to_atoms("O", "O", embedder="mlip", dry_run=True)
    assert len(r_dry) == 3
    assert len(p_dry) == 3

    bad_cli = CliRunner().invoke(main, ["minima", "O", "--embedder", "obabel", "--dry-run"])
    assert bad_cli.exit_code == 2
    assert "Invalid value for '--embedder'" in bad_cli.output


@pytest.mark.skipif(not _has_rdkit(), reason="rdkit is not installed")
class TestRDKitSpecific:
    def test_rdkit_multi_conformer_embedding(self) -> None:
        confs = famex.smiles_to_atoms("CCCC", n_conf=2, seed=0, embedder="rdkit")
        assert isinstance(confs, list)
        assert len(confs) == 2
        assert all(
            isinstance(c, Geometry) and len(c) == 14 and min_geometry_distance(c) > 0.6
            for c in confs
        )

    def test_nickel_carbonyl_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            famex.smiles_to_atoms("[Ni](C#[O])(C#[O])(C#[O])C#[O]", embedder="rdkit")

    @pytest.mark.parametrize("smiles", ["[Na+].[Cl-]", "C.C", "CC1CO1.O"])
    def test_disconnected_fragments_are_packed_apart(self, smiles: str) -> None:
        from rdkit import Chem

        geom = famex.smiles_to_atoms(smiles, seed=0, embedder="rdkit")
        assert isinstance(geom, Geometry)
        assert np.isfinite(geom.positions).all()
        assert min_geometry_distance(geom) > 0.7
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        frags = [list(f) for f in Chem.GetMolFrags(mol)]
        assert len(frags) == 2
        d_inter = np.linalg.norm(
            geom.positions[frags[0], None, :] - geom.positions[None, frags[1], :],
            axis=2,
        )
        assert float(d_inter.min()) > 1.5

    def test_uff_halogen_bond_lengths_and_angle_force_constants_match_rdkit(self) -> None:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        from famex.embed.typing import AtomParams, _load_uff_data, angle_force_constant, bond_length

        table = _load_uff_data()[0]
        c_param = AtomParams("C_3", 6, **table["C_3"], cn=4)
        for elem, z_num, uff_type in [
            ("F", 9, "F_"),
            ("Cl", 17, "Cl"),
            ("Br", 35, "Br"),
            ("I", 53, "I_"),
        ]:
            mol = Chem.AddHs(Chem.MolFromSmiles(f"C{elem}"))
            AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            params = AllChem.GetUFFBondStretchParams(mol, 0, 1)
            assert params is not None
            x_param = AtomParams(uff_type, z_num, **table[uff_type], cn=1)
            assert bond_length(c_param, x_param, 1.0) == pytest.approx(params[1], abs=0.01)

        cases = [
            ("O", "O_3", 8, "H_", 1, "H_", 1, 1.0, 1.0, (1, 0, 2)),
            ("CCC", "C_3", 6, "C_3", 6, "C_3", 6, 1.0, 1.0, (0, 1, 2)),
            ("C#C", "C_1", 6, "H_", 1, "C_1", 6, 1.0, 3.0, (2, 0, 1)),
        ]
        for smi, t_j, z_j, t_i, z_i, t_k, z_k, bo1, bo2, (a, b, c) in cases:
            mol = Chem.AddHs(Chem.MolFromSmiles(smi))
            AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            rd_params = AllChem.GetUFFAngleBendParams(mol, a, b, c)
            assert rd_params is not None
            pj = AtomParams(t_j, z_j, **table[t_j], cn=2)
            pi = AtomParams(t_i, z_i, **table[t_i], cn=1)
            pk = AtomParams(t_k, z_k, **table[t_k], cn=1)
            r_ij = bond_length(pi, pj, bo1)
            r_jk = bond_length(pj, pk, bo2)
            got = angle_force_constant(pi.zstar, pk.zstar, r_ij, r_jk, pj.theta)
            assert got == pytest.approx(rd_params[0], rel=1e-2)


def test_embed_public_helpers_typing_relax_and_smiles_validation() -> None:
    """Direct coverage for uff_type_name (N/S/P/B/Si), relax_coordinates, validate_smiles_text (#65)."""
    from famex.embed.cleanup import relax_coordinates
    from famex.embed.parse import validate_smiles_text
    from famex.embed.typing import uff_type_name

    for args, expected in (
        (("N", True, [1.5, 1.5], 2, 0), "N_R"),
        (("N", False, [3.0], 1, 0), "N_1"),
        (("N", False, [2.0, 1.0], 2, 0), "N_2"),
        (("N", False, [1.0, 1.0, 1.0], 3, 0), "N_3"),
        (("S", True, [1.5, 1.5], 2, 0), "S_R"),
        (("S", False, [1.0, 1.0], 2, 0), "S_3+2"),
        (("S", False, [2.0, 1.0, 1.0], 3, 0), "S_3+4"),
        (("S", False, [2.0, 2.0, 1.0, 1.0], 4, 0), "S_3+6"),
        (("P", False, [1.0, 1.0, 1.0], 3, 0), "P_3+3"),
        (("P", False, [2.0, 1.0, 1.0], 3, 0), "P_3+5"),
        (("P", False, [1.0] * 5, 5, 0), None),
        (("B", False, [1.0, 1.0, 1.0], 3, 0), "B_2"),
        (("B", False, [1.0] * 4, 4, -1), "B_3"),
        (("Si", False, [1.0] * 4, 4, 0), "Si3"),
        (("Si", False, [1.0] * 3, 3, 0), None),
        (("Fe", False, [1.0] * 4, 4, 0), None),
    ):
        assert uff_type_name(*args) == expected

    graph = parse_smiles("O")
    params = assign_parameters(graph)
    raw = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.0]], dtype=float)
    relaxed = relax_coordinates(raw, graph, params)
    assert relaxed.shape == (3, 3)
    assert np.all(np.isfinite(relaxed))
    assert float(np.linalg.norm(relaxed[1] - relaxed[0])) < 1.2

    assert validate_smiles_text(" CCO ") == "CCO"
    with pytest.raises(ValueError, match="empty"):
        validate_smiles_text("   ")
    with pytest.raises(ValueError, match="exceeds limit"):
        validate_smiles_text("C" * 50, max_atoms=2)


@pytest.mark.parametrize(
    "smiles",
    [
        # All 7 reported ring-closure stereocenter SMILES
        "C[C@@H]1CCOC1",
        "C[C@H]1CCOC1",
        "C[C@@H]1CCCCO1",
        "C[C@@H]1CSCCC1",
        "CC[C@@H]1COCC1",
        "F[C@@H]1CCCCO1",
        "c1ccc([C@@H]2CCOC2)cc1",
        # Non-H ring closure, closing-end stereocenter, explicit [H], multi-ring, disconnected
        "C[C@]1(F)CCOC1",
        "C1CCO[C@H]1F",
        "C[C@]1([H])CCOC1",
        "[C@H]12CC(O2)CC1",
        "C.[C@H](F)(Cl)Br",
        # Acyclic controls and E/Z alkenes
        "F[C@H](Cl)Br",
        "[C@H](F)(Cl)Br",
        r"F/C=C/F",
        r"F/C=C\F",
    ],
)
def test_pysmiles_embed_cip_and_ez_matches_rdkit_2d(smiles: str) -> None:
    """Differential check: pysmiles 3D embedding matches RDKit 2D CIP and E/Z perception."""
    rdkit_chem = pytest.importorskip("rdkit.Chem")

    ref_2d = rdkit_chem.MolFromSmiles(smiles)
    assert ref_2d is not None
    rdkit_chem.AssignStereochemistry(ref_2d, force=True, cleanIt=True)
    expected_cip = dict(rdkit_chem.FindMolChiralCenters(ref_2d, includeUnassigned=False))
    expected_ez = {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b.GetStereo()
        for b in ref_2d.GetBonds()
        if b.GetBondType() == rdkit_chem.BondType.DOUBLE
        and b.GetStereo() != rdkit_chem.BondStereo.STEREONONE
    }
    assert expected_cip or expected_ez

    geom = famex.smiles_to_atoms(smiles, seed=0, embedder="pysmiles")
    assert isinstance(geom, Geometry)
    graph = parse_smiles(smiles, add_h=True)

    bo_map = {
        1.0: rdkit_chem.BondType.SINGLE,
        1.5: rdkit_chem.BondType.AROMATIC,
        2.0: rdkit_chem.BondType.DOUBLE,
        3.0: rdkit_chem.BondType.TRIPLE,
    }
    rw = rdkit_chem.RWMol()
    heavy_idx_to_ordinal: dict[int, int] = {}
    heavy_ordinal = 0
    for idx, (z_num, chg, aro) in enumerate(
        zip(graph.numbers, graph.charges, graph.aromatic, strict=True)
    ):
        atom = rdkit_chem.Atom(int(z_num))
        atom.SetFormalCharge(int(chg))
        atom.SetIsAromatic(bool(aro))
        rw.AddAtom(atom)
        if int(z_num) != 1:
            heavy_idx_to_ordinal[idx] = heavy_ordinal
            heavy_ordinal += 1
    for i, j, bo in graph.bonds:
        rw.AddBond(int(i), int(j), bo_map[bo])

    mol_3d = rw.GetMol()
    conf = rdkit_chem.Conformer(len(geom))
    for idx, xyz in enumerate(geom.positions):
        conf.SetAtomPosition(idx, tuple(float(v) for v in xyz))
    mol_3d.AddConformer(conf, assignId=True)
    rdkit_chem.SanitizeMol(mol_3d)
    rdkit_chem.AssignStereochemistryFrom3D(mol_3d)
    rdkit_chem.DetectBondStereochemistry(mol_3d)
    rdkit_chem.AssignStereochemistry(mol_3d, force=True, cleanIt=True)

    cip_3d_by_heavy = {
        heavy_idx_to_ordinal[idx]: code
        for idx, code in rdkit_chem.FindMolChiralCenters(mol_3d, includeUnassigned=True)
        if idx in heavy_idx_to_ordinal
    }
    for heavy_idx, cip_code in expected_cip.items():
        assert cip_3d_by_heavy.get(heavy_idx) == cip_code

    ez_3d_by_heavy = {
        tuple(
            sorted(
                (
                    heavy_idx_to_ordinal[b.GetBeginAtomIdx()],
                    heavy_idx_to_ordinal[b.GetEndAtomIdx()],
                )
            )
        ): b.GetStereo()
        for b in mol_3d.GetBonds()
        if b.GetBondType() == rdkit_chem.BondType.DOUBLE
        and b.GetBeginAtomIdx() in heavy_idx_to_ordinal
        and b.GetEndAtomIdx() in heavy_idx_to_ordinal
    }
    for bond_pair, ez_stereo in expected_ez.items():
        assert ez_3d_by_heavy.get(bond_pair) == ez_stereo


def test_parse_smiles_explicit_h_ring_closure_add_h_false() -> None:
    """Explicit [H] on ring-closure chiral center folds cleanly to center placeholder when add_h=False."""
    graph = parse_smiles("C[C@]1([H])CCOC1", add_h=False)
    assert len(graph.chiral) == 1
    spec = graph.chiral[0]
    assert spec.center == 1
    assert spec.center in spec.neighbors
    assert len(set(spec.neighbors)) == 4
    assert spec.neighbors == (0, 5, 1, 2)
    assert graph.implicit_h[spec.center] == 1

    # Regression: _reflect_one_center fixes a single inverted center while preserving inner stereocenters.
    from famex.embed.api import embed_smiles
    from famex.embed.dgeom import _reflect_one_center, count_chiral_violations

    multi_graph = parse_smiles("C[C@H](F)[C@@H](Cl)Br")
    assert len(multi_graph.chiral) == 2
    coords = embed_smiles("C[C@H](F)[C@@H](Cl)Br", n_conf=1, seed=0)[0].get_positions()
    assert count_chiral_violations(coords, multi_graph) == 0
    # Invert ONLY the first center's expected sign so 1 of 2 centers is violated, then repair it.
    n0 = multi_graph.chiral[0].neighbors
    flipped_graph = parse_smiles("C[C@@H](F)[C@@H](Cl)Br")
    assert count_chiral_violations(coords, flipped_graph) == 1
    assert _reflect_one_center(
        coords,
        flipped_graph.chiral[0].center,
        flipped_graph.chiral[0].neighbors,
        flipped_graph.neighbor_lists,
        {c.center for c in flipped_graph.chiral},
        flipped_graph,
    )
    assert count_chiral_violations(coords, flipped_graph) == 0
    assert len(n0) == 4

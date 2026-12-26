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
    _chiral_volume_energy,
    _improper_planar_energy,
    _nonbonded_energy,
    _torsion_energy,
    _UFFModel,
)
from famex.embed.dgeom import _classical_mds, embed_coordinates
from famex.embed.parse import ChiralCenter, EZBond, MolGraph, parse_smiles
from famex.embed.typing import AtomParams, angle_force_constant, assign_parameters, bond_length
from famex.io.geometry import Geometry
from famex.io.reaction import load_structure_or_smiles
from tests.helpers import min_geometry_distance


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
    smiles_or_model: str | _UFFModel, coords: np.ndarray | None = None
) -> None:
    if isinstance(smiles_or_model, str):
        graph = parse_smiles(smiles_or_model)
        params = assign_parameters(graph)
        coords = embed_coordinates(graph, params, np.random.default_rng(0), deterministic=True)
        model = _UFFModel(graph, params)
    else:
        assert coords is not None
        model = smiles_or_model
    x = np.asarray(coords, dtype=float).reshape(-1).copy()
    _energy, grad = model.energy_grad(x)
    eps = 1e-6
    numeric = np.zeros_like(grad)
    for index in range(len(x)):
        x[index] += eps
        energy_plus, _g = model.energy_grad(x)
        x[index] -= 2.0 * eps
        energy_minus, _g = model.energy_grad(x)
        x[index] += eps
        numeric[index] = (energy_plus - energy_minus) / (2.0 * eps)
    np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-4)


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
        assert linear == pytest.approx(252.9013, abs=1e-2)
        assert abs(linear - near) < 1.0

    def test_uff_model_all_terms_match_central_finite_differences(self) -> None:
        """Verify _UFFModel.energy_grad against FD across bond/angle/torsion/improper/LJ/chiral."""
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
        model = _UFFModel(graph, assign_parameters(graph))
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
            _torsion_energy(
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
            _chiral_volume_energy(
                coords,
                scratch,
                model.chi_a,
                model.chi_b,
                model.chi_c,
                model.chi_d,
                model.chi_vmin,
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
    @pytest.fixture(autouse=True)
    def _require_pysmiles(self) -> None:
        pytest.importorskip("pysmiles")

    def test_water_geometry(self) -> None:
        geom = famex.smiles_to_atoms("O", seed=0)
        assert isinstance(geom, Geometry)
        assert _symbols(geom) == ["O", "H", "H"]
        assert geom.charge == 0
        assert geom.mult == 1
        hydrogens = [i for i, symbol in enumerate(_symbols(geom)) if symbol == "H"]
        for hydrogen in hydrogens:
            assert 0.90 < _dist(geom, 0, hydrogen) < 1.12
        angle = float(geom.get_angle(hydrogens[0], 0, hydrogens[1]))
        assert 95.0 < angle < 115.0
        assert min_geometry_distance(geom) > 0.7

    def test_ethanol_and_benzene(self) -> None:
        ethanol = famex.smiles_to_atoms("CCO", seed=1)
        assert isinstance(ethanol, Geometry)
        symbols = _symbols(ethanol)
        assert symbols.count("C") == 2
        assert symbols.count("O") == 1
        assert symbols.count("H") == 6
        carbons = [i for i, symbol in enumerate(symbols) if symbol == "C"]
        oxygen = symbols.index("O")
        assert 1.40 < _dist(ethanol, carbons[0], carbons[1]) < 1.70
        carbon_oxygen = min(_dist(ethanol, carbon, oxygen) for carbon in carbons)
        assert 1.25 < carbon_oxygen < 1.60
        assert min_geometry_distance(ethanol) > 0.6

        benzene = famex.smiles_to_atoms("c1ccccc1", seed=0)
        assert isinstance(benzene, Geometry)
        b_symbols = _symbols(benzene)
        assert b_symbols.count("C") == 6
        assert b_symbols.count("H") == 6
        b_carbons = [i for i, symbol in enumerate(b_symbols) if symbol == "C"]
        cc = [
            _dist(benzene, i, j)
            for left, i in enumerate(b_carbons)
            for j in b_carbons[left + 1 :]
            if _dist(benzene, i, j) < 1.7
        ]
        assert len(cc) == 6
        assert all(1.28 < distance < 1.55 for distance in cc)
        coords = benzene.positions[b_carbons]
        centered = coords - coords.mean(axis=0)
        _u, _s, vh = np.linalg.svd(centered)
        normal = vh[-1]
        rms = float(np.sqrt(np.mean(np.square(centered @ normal))))
        assert rms < 0.05
        assert min_geometry_distance(benzene) > 0.6

    def test_salt_and_noble_gas(self) -> None:
        salt = famex.smiles_to_atoms("[Na+].[Cl-]", seed=0)
        assert isinstance(salt, Geometry)
        assert salt.charge == 0
        assert len(salt) == 2
        separation = _dist(salt, 0, 1)
        assert 1.8 < separation < 6.0

        xenon = famex.smiles_to_atoms("[Xe]", seed=0)
        assert isinstance(xenon, Geometry)
        assert _symbols(xenon) == ["Xe"]

    def test_nickel_carbonyl(self) -> None:
        geom = famex.smiles_to_atoms("[Ni](C#[O])(C#[O])(C#[O])C#[O]", seed=0)
        assert isinstance(geom, Geometry)
        symbols = _symbols(geom)
        assert symbols.count("Ni") == 1
        assert symbols.count("C") == 4
        assert symbols.count("O") == 4
        assert "H" not in symbols
        nickel = symbols.index("Ni")
        carbons = [i for i, symbol in enumerate(symbols) if symbol == "C"]
        oxygens = [i for i, symbol in enumerate(symbols) if symbol == "O"]
        for carbon in carbons:
            assert 1.45 < _dist(geom, nickel, carbon) < 2.40
            oxygen = min(oxygens, key=lambda index: _dist(geom, carbon, index))
            assert 1.00 < _dist(geom, carbon, oxygen) < 1.35
            assert float(geom.get_angle(nickel, carbon, oxygen)) > 150.0
        assert min_geometry_distance(geom) > 0.6

    def test_charge_spin_and_multiple_conformers(self) -> None:
        ammonium = famex.smiles_to_atoms("[NH4+]", seed=0)
        assert isinstance(ammonium, Geometry)
        assert ammonium.charge == 1
        assert "spin" not in ammonium.info
        assert "spin_inferred" not in ammonium.info
        assert len(ammonium) == 5

        methyl = famex.smiles_to_atoms("[CH3]", seed=0)
        assert isinstance(methyl, Geometry)
        assert methyl.charge == 0
        assert "spin" not in methyl.info
        assert "spin_inferred" not in methyl.info
        assert len(methyl) == 4

        methyl_doublet = famex.smiles_to_atoms("[CH3]", seed=0, spin=2)
        assert isinstance(methyl_doublet, Geometry)
        assert methyl_doublet.mult == 2
        assert methyl_doublet.info["spin"] == 2

        conformers = famex.smiles_to_atoms("CCO", n_conf=2, seed=0)
        assert isinstance(conformers, list) and len(conformers) == 2
        assert all(
            len(c) == 9 and np.isfinite(c.positions).all() and min_geometry_distance(c) > 0.6
            for c in conformers
        )
        assert not np.allclose(conformers[0].positions, conformers[1].positions)

    def test_tetrahedral_and_double_bond_stereo(self) -> None:
        clockwise = parse_smiles("[C@H](Br)(Cl)F")
        counter = parse_smiles("[C@@H](Br)(Cl)F")
        assert len(clockwise.chiral) == 1
        assert len(counter.chiral) == 1

        embedded_at = famex.smiles_to_atoms("[C@H](Br)(Cl)F", seed=1)
        embedded_at_at = famex.smiles_to_atoms("[C@@H](Br)(Cl)F", seed=1)
        assert isinstance(embedded_at, Geometry)
        assert isinstance(embedded_at_at, Geometry)

        def volume(geom: Geometry) -> float:
            symbols = _symbols(geom)
            center = symbols.index("C")
            bromine = symbols.index("Br")
            chlorine = symbols.index("Cl")
            fluorine = symbols.index("F")
            pos = geom.positions
            v1 = pos[bromine] - pos[center]
            v2 = pos[chlorine] - pos[center]
            v3 = pos[fluorine] - pos[center]
            return float(np.dot(v1, np.cross(v2, v3)))

        assert volume(embedded_at) * volume(embedded_at_at) < 0.0
        assert (
            _parsed_volume(embedded_at, clockwise.chiral[0].center, clockwise.chiral[0].neighbors)
            > 0.0
        )
        assert (
            _parsed_volume(embedded_at_at, counter.chiral[0].center, counter.chiral[0].neighbors)
            > 0.0
        )

        trans = parse_smiles(r"F/C=C/F")
        cis = parse_smiles(r"F/C=C\F")
        assert trans.ez and trans.ez[0].kind == "trans"
        assert cis.ez and cis.ez[0].kind == "cis"
        trans_geom = famex.smiles_to_atoms(r"F/C=C/F", seed=0)
        cis_geom = famex.smiles_to_atoms(r"F/C=C\F", seed=0)
        assert isinstance(trans_geom, Geometry)
        assert isinstance(cis_geom, Geometry)

        def fluorine_distance(geom: Geometry) -> float:
            fluorines = [i for i, symbol in enumerate(_symbols(geom)) if symbol == "F"]
            return _dist(geom, fluorines[0], fluorines[1])

        assert fluorine_distance(trans_geom) > fluorine_distance(cis_geom) + 0.4

    def test_three_stereocenters(self) -> None:
        smiles = "C[C@H](F)[C@H](F)[C@H](F)C"
        graph = parse_smiles(smiles)
        for seed in (0, 1):
            geom = famex.smiles_to_atoms(smiles, seed=seed)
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

    def test_invalid_smiles_and_repeatability(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            famex.smiles_to_atoms("[C")
        first = famex.smiles_to_atoms("CCO", seed=3)
        second = famex.smiles_to_atoms("CCO", seed=3)
        assert isinstance(first, Geometry)
        assert isinstance(second, Geometry)
        assert np.allclose(first.positions, second.positions)

    @pytest.mark.parametrize("smiles", ["O", "CCCC", "O=C=O", "[S](F)(F)(F)(F)(F)F"])
    def test_cleanup_gradient(self, smiles: str) -> None:
        _assert_numeric_gradient(smiles)

    def test_geometry_and_explorer_helpers(self) -> None:
        geom = Geometry.from_smiles("O", seed=0)
        assert len(geom) == 3
        assert geom.info["embedder"] == "pysmiles"
        explorer = famex.Explorer.from_smiles("O", backend="mock", seed=0)
        assert len(explorer.atoms_list[0]) == 3
        with pytest.raises(ValueError, match="embedder"):
            famex.smiles_to_atoms("O", embedder="obabel")

    def test_parse_rejects_dummy_x_and_caches_are_immutable(self) -> None:
        with pytest.raises(ValueError, match="Unknown element"):
            parse_smiles("[X]")
        graph = parse_smiles("CCO")
        assert isinstance(graph.bonds, tuple)
        assert isinstance(graph.neighbor_lists, tuple)
        assert all(isinstance(nbs, tuple) for nbs in graph.neighbor_lists)

    def test_negative_seed_rejected_and_bonds_copied_per_conformer(self) -> None:
        with pytest.raises(ValueError, match="seed"):
            famex.smiles_to_atoms("O", seed=-1)
        conformers = famex.smiles_to_atoms("CCO", n_conf=2, seed=0)
        assert isinstance(conformers, list)
        assert conformers[0].info["bonds"] is not conformers[1].info["bonds"]
        conformers[0].info["bonds"].append([0, 8])
        assert [0, 8] not in conformers[1].info["bonds"]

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
        pytest.importorskip("pysmiles")
        out = tmp_path / "ethanol.xyz"
        geom = famex.smiles_to_atoms("CCO", seed=0)
        write_atoms_safely(geom, out)
        assert out.exists()
        loaded = load_structure_or_smiles(str(out))
        assert len(loaded) == 9

    def test_minima_accepts_smiles_and_rejects_missing_files(self) -> None:
        pytest.importorskip("pysmiles")
        runner = CliRunner()
        dry = runner.invoke(
            main,
            ["minima", "--strategy", "local", "O", "--backend", "mock", "--dry-run"],
        )
        assert dry.exit_code == 0, dry.output
        assert "Target: minima" in dry.output

        interpolated = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "interpolate",
                "CCO",
                "--product",
                "CCO",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert interpolated.exit_code == 0, interpolated.output

        # Same formula, different connectivity: MCS still builds a shared index.
        isomer_pair = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "interpolate",
                "CCO",
                "--product",
                "COC",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert isomer_pair.exit_code == 0, isomer_pair.output

        missing = runner.invoke(
            main,
            ["minima", "no_such_molecule.xyz", "--backend", "mock", "--dry-run"],
        )
        assert missing.exit_code != 0
        assert "File not found" in missing.output

        ts_dry = runner.invoke(
            main,
            ["ts", "--strategy", "local", "O", "--backend", "aimnet2", "--dry-run"],
        )
        assert ts_dry.exit_code == 0, ts_dry.output

        mismatch = runner.invoke(
            main,
            [
                "ts",
                "--strategy",
                "interpolate",
                "O",
                "--product",
                "CCO",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert mismatch.exit_code != 0
        assert "Atom formulas do not match" in mismatch.output

        path = runner.invoke(
            main,
            [
                "path",
                "--strategy",
                "interpolate",
                "CCO",
                "OCC",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert path.exit_code == 0, path.output

        no_embed = runner.invoke(main, ["embed", "CCO"])
        assert no_embed.exit_code != 0
        no_fetch = runner.invoke(main, ["fetch", "water"])
        assert no_fetch.exit_code != 0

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
    from unittest.mock import patch

    from famex.embed.parse import parse_smiles

    class _FakeGraph:
        def __init__(self) -> None:
            self.nodes = {0: {"element": "C", "charge": 0, "hcount": 4, "rs_isomer": "invalid"}}

        def edges(self, data: bool = False):
            return []

    fake_pysmiles = types.ModuleType("pysmiles")
    fake_pysmiles.read_smiles = lambda *_a, **_kw: _FakeGraph()  # type: ignore[attr-defined]
    with (
        patch.dict(sys.modules, {"pysmiles": fake_pysmiles}),
        pytest.raises(ValueError, match="Unsupported or unparseable chiral stereochemistry"),
    ):
        parse_smiles("C")


def test_embed_1_4_nonbonded_included_and_scaled() -> None:
    from famex.embed.bounds import is_planar_pi_bond, torsion_distance

    graph = _mol_graph(["C"] * 4, {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0})
    model = _UFFModel(graph, assign_parameters(graph))
    assert list(zip(model.pair_i.tolist(), model.pair_j.tolist(), strict=True)) == [(0, 3)]
    assert model.pair_w.tolist() == [pytest.approx(0.5)]
    assert model.pair_repulsive_only.tolist() == [False]
    assert is_planar_pi_bond(1.5, 92.2, 120.0) is True
    assert is_planar_pi_bond(2.0, 103.2, 120.0) is False
    assert torsion_distance(1.5, 1.5, 1.5, 109.5, 109.5, np.pi) > 3.0


def test_embed_cleanup_intramolecular_vs_intermolecular_pairs() -> None:
    """Intramolecular >=1-6 pairs are not repulsive-only; disconnected pairs are."""
    octane = _mol_graph(["C"] * 8, {(i, i + 1): 1.0 for i in range(7)})
    assert not np.any(_UFFModel(octane, assign_parameters(octane)).pair_repulsive_only)
    dimer = _mol_graph(["C", "C"], {})
    assert bool(_UFFModel(dimer, assign_parameters(dimer)).pair_repulsive_only[0]) is True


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

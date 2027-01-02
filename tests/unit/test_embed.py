"""Unit tests for SMILES parsing, stereochemistry helpers, and SMILES embedding API."""

from __future__ import annotations

import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner

import famex
from famex.cli import main
from famex.core.file_io import write_atoms_safely
from famex.embed.parse import (
    _normalize_extended_stereo_tags,
    parse_smiles,
    validate_smiles_text,
)
from famex.embed.stereo import (
    count_chiral_violations,
    fix_chirality,
    pack_fragments_along_x,
    signed_tetrahedral_volume,
)
from famex.io.geometry import Geometry
from famex.io.reaction import load_structure_or_smiles
from tests.helpers import BatchedMockCalculator, min_geometry_distance


def _has_rdkit() -> bool:
    return importlib.util.find_spec("rdkit") is not None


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


class TestParseAndStereo:
    def test_parse_smiles_validation_caches_and_extended_stereo(self) -> None:
        assert validate_smiles_text(" CCO ") == "CCO"
        with pytest.raises(ValueError, match="empty"):
            validate_smiles_text("   ")
        with pytest.raises(ValueError, match="exceeds limit"):
            validate_smiles_text("C" * 50, max_atoms=2)

        with pytest.raises(ValueError, match="Unknown element"):
            parse_smiles("[X]")
        graph = parse_smiles("CCO")
        assert isinstance(graph.bonds, tuple)
        assert isinstance(graph.neighbor_lists, tuple)
        assert all(isinstance(nbs, tuple) for nbs in graph.neighbor_lists)

        assert _normalize_extended_stereo_tags("[C@TH1](Br)(Cl)F") == "[C@](Br)(Cl)F"
        assert _normalize_extended_stereo_tags("[C@TH2H](Br)(Cl)F") == "[C@@H](Br)(Cl)F"
        for unsupported in ("[C@AL1]=C=C", "[Pt@SP1](Cl)(Cl)(N)N", "[C@TH3](Br)(Cl)F"):
            with pytest.raises(ValueError, match="Unsupported non-tetrahedral stereo"):
                _normalize_extended_stereo_tags(unsupported)

    def test_parse_rejects_unsupported_stereo_and_fixes_leading_bracket_h(self) -> None:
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

        # Upstream pysmiles puts leading-atom bracket H at index 1 instead of OpenSMILES index 0.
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

    def test_parse_smiles_explicit_h_ring_closure_add_h_false(self) -> None:
        graph = parse_smiles("C[C@]1([H])CCOC1", add_h=False)
        assert len(graph.chiral) == 1
        spec = graph.chiral[0]
        assert spec.center == 1
        assert spec.center in spec.neighbors
        assert len(set(spec.neighbors)) == 4
        assert spec.neighbors == (0, 5, 1, 2)
        assert graph.implicit_h[spec.center] == 1

    def test_signed_volume_fragment_packing_and_chiral_repair(self) -> None:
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
        assert float(signed_tetrahedral_volume(reflected, 1, 2, 3, 0)) == pytest.approx(
            -vol, rel=1e-12
        )

        f1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        f2 = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        packed = pack_fragments_along_x(4, [6, 6, 6, 6], [([0, 1], f1), ([2, 3], f2)])
        assert packed.shape == (4, 3)
        min_inter = min(
            float(np.linalg.norm(packed[i] - packed[j])) for i in (0, 1) for j in (2, 3)
        )
        assert min_inter >= 2.0

        # Repairing a single inverted stereocenter preserves the neighboring center.
        multi_graph = parse_smiles("C[C@H](F)[C@@H](Cl)Br")
        assert len(multi_graph.chiral) == 2
        coords = famex.embed_smiles(
            "C[C@H](F)[C@@H](Cl)Br", n_conf=1, seed=0, embedder="mlip", dry_run=True
        )[0].get_positions()
        assert count_chiral_violations(coords, multi_graph) == 0
        flipped_graph = parse_smiles("C[C@@H](F)[C@@H](Cl)Br")
        assert count_chiral_violations(coords, flipped_graph) == 1
        fix_chirality(coords, flipped_graph)
        assert count_chiral_violations(coords, flipped_graph) == 0


class TestEmbedAPIAndCLI:
    def test_invalid_smiles_embedder_and_seed(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            famex.smiles_to_atoms("[C", backend="mock")
        with pytest.raises(ValueError, match="embedder"):
            famex.smiles_to_atoms("O", embedder="obabel")
        with pytest.raises(ValueError, match="embedder"):
            famex.smiles_to_atoms("O", embedder="pysmiles")
        with pytest.raises(ValueError, match="seed"):
            famex.smiles_to_atoms("O", seed=-1, backend="mock")

    def test_smiles_api_writes_xyz_and_existing_file_wins(self, tmp_path) -> None:
        out = tmp_path / "ethanol.xyz"
        geom = famex.smiles_to_atoms("CCO", seed=0, calculator=BatchedMockCalculator())
        assert isinstance(geom, Geometry)
        assert geom.info["embedder"] == "mlip"
        write_atoms_safely(geom, out)
        assert out.exists()
        loaded = load_structure_or_smiles(str(out))
        assert len(loaded) == 9

        xyz = tmp_path / "water.xyz"
        xyz.write_text("3\ncharge=0 spin=1\nO 0 0 0\nH 0 0 1\nH 0 1 0\n")
        atoms = load_structure_or_smiles(str(xyz))
        assert len(atoms) == 3
        assert atoms.get_chemical_symbols()[0] == "O"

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
            ("minima O --embedder obabel --dry-run", 2, "Invalid value for '--embedder'"),
            ("minima O --embedder pysmiles --dry-run", 2, "Invalid value for '--embedder'"),
        ],
    )
    def test_cli_smiles_and_missing_files(self, cmd: str, expected_code: int, needle: str) -> None:
        res = CliRunner().invoke(main, cmd.split())
        assert res.exit_code == expected_code, res.output
        assert needle in res.output


_RDKIT_PARAM = pytest.param(
    "rdkit",
    marks=pytest.mark.skipif(not _has_rdkit(), reason="rdkit is not installed"),
)


@pytest.mark.parametrize("embedder", ["mlip", _RDKIT_PARAM])
def test_embedder_parity_water_charge_repeatability_and_cli(embedder: str) -> None:
    extra = {"calculator": BatchedMockCalculator()} if embedder == "mlip" else {}

    water = famex.smiles_to_atoms("O", seed=0, embedder=embedder, **extra)
    assert isinstance(water, Geometry)
    assert water.info["embedder"] == embedder
    assert _symbols(water) == ["O", "H", "H"]
    assert (water.charge, water.mult) == (0, 1)
    assert min_geometry_distance(water) > 0.7

    ammonium = famex.smiles_to_atoms("[NH4+]", seed=0, embedder=embedder, **extra)
    assert isinstance(ammonium, Geometry)
    assert len(ammonium) == 5
    assert (ammonium.charge, ammonium.mult) == (1, 1)

    first = famex.smiles_to_atoms("CO", seed=2, embedder=embedder, **extra)
    second = famex.smiles_to_atoms("CO", seed=2, embedder=embedder, **extra)
    assert isinstance(first, Geometry)
    assert isinstance(second, Geometry)
    np.testing.assert_allclose(first.positions, second.positions)

    radical = famex.smiles_to_atoms("[CH3]", add_h=False, seed=0, embedder=embedder, **extra)
    assert isinstance(radical, Geometry)
    assert radical.charge == 0
    assert "spin" not in radical.info
    assert "spin_inferred" not in radical.info

    # [CH3] with add_h=True has 9 electrons (valid doublet spin=2).
    radical_d = famex.smiles_to_atoms("[CH3]", seed=0, embedder=embedder, spin=2, **extra)
    assert isinstance(radical_d, Geometry)
    assert radical_d.mult == 2
    assert radical_d.info["spin"] == 2

    assert (
        Geometry.from_smiles("O", seed=0, embedder=embedder, **extra).info["embedder"] == embedder
    )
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
    assert res.exit_code == 0, res.output
    assert "Dry-run analysis" in res.output


@pytest.mark.skipif(not _has_rdkit(), reason="rdkit is not installed")
class TestRDKitEmbedder:
    def test_dry_run_warns_for_rdkit(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING", logger="famex.embed.api"):
            geom = famex.smiles_to_atoms("O", seed=0, embedder="rdkit", dry_run=True)
        assert isinstance(geom, Geometry)
        assert "dry_run=True only applies to embedder='mlip'" in caplog.text

    def test_ethanol_benzene_salt_and_noble_gas(self) -> None:
        ethanol = famex.smiles_to_atoms("CCO", seed=1, embedder="rdkit")
        assert isinstance(ethanol, Geometry)
        syms = _symbols(ethanol)
        assert (syms.count("C"), syms.count("O"), syms.count("H")) == (2, 1, 6)
        carbons, oxygen = [i for i, s in enumerate(syms) if s == "C"], syms.index("O")
        assert 1.40 < _dist(ethanol, carbons[0], carbons[1]) < 1.70
        assert 1.25 < min(_dist(ethanol, c, oxygen) for c in carbons) < 1.60
        assert min_geometry_distance(ethanol) > 0.6

        benzene = famex.smiles_to_atoms("c1ccccc1", seed=0, embedder="rdkit")
        assert isinstance(benzene, Geometry)
        b_syms = _symbols(benzene)
        assert (b_syms.count("C"), b_syms.count("H")) == (6, 6)
        b_carbons = [i for i, s in enumerate(b_syms) if s == "C"]
        centered = benzene.positions[b_carbons] - benzene.positions[b_carbons].mean(axis=0)
        normal = np.linalg.svd(centered)[2][-1]
        assert float(np.sqrt(np.mean(np.square(centered @ normal)))) < 0.05

        salt = famex.smiles_to_atoms("[Na+].[Cl-]", seed=0, embedder="rdkit")
        assert isinstance(salt, Geometry)
        assert salt.charge == 0
        assert len(salt) == 2
        assert 1.8 < _dist(salt, 0, 1) < 6.0

        xenon = famex.smiles_to_atoms("[Xe]", seed=0, embedder="rdkit")
        assert isinstance(xenon, Geometry)
        assert _symbols(xenon) == ["Xe"]

    def test_tetrahedral_diastereomer_and_ez_stereo(self) -> None:
        counter, clockwise = parse_smiles("[C@H](Br)(Cl)F"), parse_smiles("[C@@H](Br)(Cl)F")
        emb_at = famex.smiles_to_atoms("[C@H](Br)(Cl)F", seed=1, embedder="rdkit")
        emb_atat = famex.smiles_to_atoms("[C@@H](Br)(Cl)F", seed=1, embedder="rdkit")
        assert isinstance(emb_at, Geometry)
        assert isinstance(emb_atat, Geometry)
        assert _parsed_volume(emb_at, counter.chiral[0].center, counter.chiral[0].neighbors) > 0.0
        assert (
            _parsed_volume(emb_atat, clockwise.chiral[0].center, clockwise.chiral[0].neighbors)
            > 0.0
        )

        trans_g = famex.smiles_to_atoms(r"F/C=C/F", seed=0, embedder="rdkit")
        cis_g = famex.smiles_to_atoms(r"F/C=C\F", seed=0, embedder="rdkit")
        assert isinstance(trans_g, Geometry)
        assert isinstance(cis_g, Geometry)
        f_dist = lambda g: _dist(g, *[i for i, s in enumerate(_symbols(g)) if s == "F"])  # noqa: E731
        assert f_dist(trans_g) > f_dist(cis_g) + 0.4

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

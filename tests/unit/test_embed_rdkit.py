"""RDKit ETKDGv3 embedding. Skipped unless the rdkit extra is installed."""

from __future__ import annotations

import numpy as np
import pytest
from click.testing import CliRunner

import famex
from famex.cli import main
from famex.io.geometry import Geometry
from tests.helpers import min_geometry_distance

pytest.importorskip("rdkit")


class TestRDKitEmbedder:
    def test_water_and_ethanol(self) -> None:
        water = famex.smiles_to_atoms("O", seed=0, embedder="rdkit")
        assert isinstance(water, Geometry)
        assert water.info["embedder"] == "rdkit"
        assert list(water.get_chemical_symbols()) == ["O", "H", "H"]
        oh = float(np.linalg.norm(water.positions[0] - water.positions[1]))
        assert 0.9 < oh < 1.15

        ethanol = famex.smiles_to_atoms("CCO", seed=0, embedder="rdkit")
        assert isinstance(ethanol, Geometry)
        assert len(ethanol) == 9
        assert min_geometry_distance(ethanol) > 0.7

    def test_charge_and_repeatability(self) -> None:
        ammonium = famex.smiles_to_atoms("[NH4+]", seed=0, embedder="rdkit")
        assert isinstance(ammonium, Geometry)
        assert len(ammonium) == 5
        assert ammonium.charge == 1
        assert ammonium.mult == 1

        first = famex.smiles_to_atoms("CCO", seed=2, embedder="rdkit")
        second = famex.smiles_to_atoms("CCO", seed=2, embedder="rdkit")
        assert isinstance(first, Geometry)
        assert isinstance(second, Geometry)
        assert np.allclose(first.positions, second.positions)

    def test_multiple_conformers_and_helpers(self) -> None:
        conformers = famex.smiles_to_atoms("CCO", n_conf=2, seed=0, embedder="rdkit")
        assert isinstance(conformers, list) and len(conformers) == 2
        assert all(
            len(geom) == 9
            and np.isfinite(geom.positions).all()
            and min_geometry_distance(geom) > 0.7
            for geom in conformers
        )
        assert not np.allclose(conformers[0].positions, conformers[1].positions)

        geom = Geometry.from_smiles("O", seed=0, embedder="rdkit")
        assert geom.info["embedder"] == "rdkit"
        explorer = famex.Explorer.from_smiles("O", backend="mock", seed=0, embedder="rdkit")
        assert len(explorer.atoms_list[0]) == 3

    def test_nickel_carbonyl_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid SMILES"):
            famex.smiles_to_atoms("[Ni](C#[O])(C#[O])(C#[O])C#[O]", embedder="rdkit")

    @pytest.mark.parametrize("smiles", ["[Na+].[Cl-]", "C.C", "CC1CO1.O"])
    def test_disconnected_fragments_are_packed_apart(self, smiles: str) -> None:
        geom = famex.smiles_to_atoms(smiles, seed=0, embedder="rdkit")
        assert isinstance(geom, Geometry)
        assert np.isfinite(geom.positions).all()
        assert min_geometry_distance(geom) > 0.7
        # Check inter-fragment separation specifically
        from rdkit import Chem

        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        frags = [list(f) for f in Chem.GetMolFrags(mol)]
        assert len(frags) == 2
        d_inter = np.linalg.norm(
            geom.positions[frags[0], None, :] - geom.positions[None, frags[1], :],
            axis=2,
        )
        assert float(d_inter.min()) > 1.5

    def test_add_h_false_radical_multiplicity_and_pair_embedding(self) -> None:
        from famex.embed.api import smiles_pair_to_atoms

        radical = famex.smiles_to_atoms("[CH3]", add_h=False, seed=0, embedder="rdkit")
        assert isinstance(radical, Geometry)
        assert radical.charge == 0
        assert "spin" not in radical.info
        assert "spin_inferred" not in radical.info

        radical_explicit = famex.smiles_to_atoms(
            "[CH3]", add_h=False, seed=0, embedder="rdkit", spin=2
        )
        assert isinstance(radical_explicit, Geometry)
        assert radical_explicit.mult == 2
        assert radical_explicit.info["spin"] == 2

        ammonium = famex.smiles_to_atoms("[NH4+]", add_h=False, seed=0, embedder="rdkit")
        assert isinstance(ammonium, Geometry)
        assert ammonium.charge == 1
        assert "spin" not in ammonium.info

        r_geom, p_geom = smiles_pair_to_atoms("CCO", "OCC", seed=0, embedder="rdkit")
        assert list(r_geom.get_chemical_symbols()) == list(p_geom.get_chemical_symbols())

        with pytest.raises(ValueError, match="seed"):
            smiles_pair_to_atoms("CCO", "OCC", seed=-1, embedder="rdkit")

    def test_uff_halogen_bond_lengths_match_rdkit(self) -> None:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        from famex.embed.typing import AtomParams, _load_uff_data, bond_length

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


class TestRDKitCLI:
    def test_minima_accepts_rdkit_embedder(self) -> None:
        dry = CliRunner().invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                "O",
                "--embedder",
                "rdkit",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert dry.exit_code == 0, dry.output

        bad = CliRunner().invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                "O",
                "--embedder",
                "obabel",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert bad.exit_code != 0

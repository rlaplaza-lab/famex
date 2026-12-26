"""Tests for unified atom-mapped and 3D-aligned SMILES pair embedding."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from click.testing import CliRunner

from famex.cli.cli import main
from famex.embed.api import smiles_pair_to_atoms
from famex.io.geometry import Geometry
from famex.io.reaction import get_bonds, split_reaction_smiles

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pysmiles") is None,
    reason="pysmiles not installed",
)

# 2-Methyloxirane + water → 1,2-propanediol (opening at CH2).
_EPOXIDE_R = "[CH3:1][CH:2]1[CH2:3][O:4]1.[O:5]([H:6])[H:7]"
_EPOXIDE_P = "[CH3:1][CH:2]([O:4][H:6])[CH2:3][O:5][H:7]"
_EPOXIDE_P_SCRAMBLED = "[O:5]([H:7])[CH2:3][CH:2]([CH3:1])[O:4][H:6]"
_EPOXIDE_R_UNMAPPED = "CC1CO1.O"
_EPOXIDE_P_UNMAPPED = "CC(O)CO"
_EPOXIDE_P_UNMAPPED_SCRAMBLED = "OCC(C)O"


def _n_h(geom: Geometry, index: int) -> int:
    symbols = geom.get_chemical_symbols()
    bonds = get_bonds(geom)
    return sum(
        1
        for i, j in bonds
        if (i == index and symbols[j] == "H") or (j == index and symbols[i] == "H")
    )


def _parent_map(geom: Geometry, index: int) -> int:
    symbols = geom.get_chemical_symbols()
    bonds = get_bonds(geom)
    parents = [
        (j if i == index else i)
        for i, j in bonds
        if index in (i, j) and symbols[j if i == index else i] != "H"
    ]
    assert len(parents) == 1
    return int(geom.info["atom_map"][parents[0]])


def _pair_symbols(reactant_smi: str, product_smi: str) -> tuple[Geometry, Geometry, list[str]]:
    r_geom, p_geom = smiles_pair_to_atoms(reactant_smi, product_smi, seed=0)
    r_sym = list(r_geom.get_chemical_symbols())
    p_sym = list(p_geom.get_chemical_symbols())
    assert r_sym == p_sym
    return r_geom, p_geom, r_sym


class TestUnifiedPairMapping:
    def test_explicit_maps_and_unmapped_graph_mapping(self) -> None:
        r_map, p_map, syms = _pair_symbols("[CH3:1][CH2:2][OH:3]", "[OH:3][CH2:2][CH3:1]")
        assert syms.count("C") == 2 and syms.count("O") == 1
        assert r_map.info["atom_map"] == p_map.info["atom_map"]
        assert set(get_bonds(r_map)) == set(get_bonds(p_map))

        r_eth, p_eth, _ = _pair_symbols("CCO", "OCC")
        assert set(get_bonds(r_eth)) == set(get_bonds(p_eth))

        r_iso, p_iso, elements = _pair_symbols("CCO", "COC")
        assert elements.count("C") == 2 and elements.count("O") == 1
        assert len(set(get_bonds(r_iso)) & set(get_bonds(p_iso))) >= 6

    def test_map_and_charge_errors(self) -> None:
        with pytest.raises(ValueError, match="Partial atom maps|non-hydrogen"):
            smiles_pair_to_atoms("[C:1]CO", "[C:1]CO")
        with pytest.raises(ValueError, match="maps C to O"):
            smiles_pair_to_atoms("[C:1][O:2]", "[O:1][C:2]")
        with pytest.raises(ValueError, match="formulas do not match"):
            smiles_pair_to_atoms("O", "C")
        with pytest.raises(ValueError, match="formulas do not match"):
            smiles_pair_to_atoms("[O:1]", "[C:1]")
        with pytest.raises(ValueError, match="Inconsistent explicit charges"):
            smiles_pair_to_atoms("[CH3+]", "[CH3-]")

    def test_diels_alder_maximizes_conserved_bonds_and_docks_3d(self) -> None:
        r_geom, p_geom = smiles_pair_to_atoms("C=CC=C.C=C", "C1CCC=CC1", seed=0)
        assert list(r_geom.symbols) == list(p_geom.symbols)
        r_bonds = set(get_bonds(r_geom))
        p_bonds = set(get_bonds(p_geom))
        symbols = r_geom.get_chemical_symbols()
        conserved_cc = [
            (i, j) for i, j in r_bonds & p_bonds if symbols[i] == "C" and symbols[j] == "C"
        ]
        # Butadiene (3 C-C bonds) + ethene (1 C-C bond) = 4 conserved C-C bonds in cyclohexene!
        assert len(conserved_cc) == 4
        formed_cc = [
            pair
            for pair in r_geom.info["formed_bonds"]
            if symbols[pair[0]] == "C" and symbols[pair[1]] == "C"
        ]
        assert len(formed_cc) == 2
        for i, j in formed_cc:
            dist = float(np.linalg.norm(r_geom.positions[i] - r_geom.positions[j]))
            assert 1.8 <= dist <= 3.5

    def test_substituted_epoxide_opening(self) -> None:
        r_mapped, p_mapped, mapped = _pair_symbols(_EPOXIDE_R, _EPOXIDE_P)
        assert len(mapped) == 13
        assert mapped.count("C") == 3 and mapped.count("O") == 2
        assert r_mapped.info["atom_map"] == p_mapped.info["atom_map"]

        r_unmapped, p_unmapped, mcs = _pair_symbols(
            _EPOXIDE_R_UNMAPPED, _EPOXIDE_P_UNMAPPED_SCRAMBLED
        )
        assert len(mcs) == 13
        # Methyl carbon (CH3) on the reactant must pair with a CH3 on the product.
        for idx, sym in enumerate(mcs):
            if sym == "C" and _n_h(r_unmapped, idx) == 3:
                assert _n_h(p_unmapped, idx) == 3
                break
        else:
            pytest.fail("no methyl carbon found on reactant")

    def test_mapped_migrating_hydrogen_parents(self) -> None:
        reactant, product = smiles_pair_to_atoms(_EPOXIDE_R, _EPOXIDE_P_SCRAMBLED, seed=0)
        idx = reactant.info["atom_map"].index(6)
        assert product.info["atom_map"][idx] == 6
        assert _parent_map(reactant, idx) == 5
        assert _parent_map(product, idx) == 4


class TestEmbedAndCLI:
    def test_embed_pairs(self) -> None:
        mapped_r, mapped_p = smiles_pair_to_atoms(_EPOXIDE_R, _EPOXIDE_P_SCRAMBLED, seed=0)
        assert list(mapped_r.symbols) == list(mapped_p.symbols)
        assert len(mapped_r) == 13
        assert mapped_r.info["atom_map"] == mapped_p.info["atom_map"]
        assert sorted(m for m in mapped_r.info["atom_map"] if m is not None) == list(range(1, 8))

        mcs_r, mcs_p = smiles_pair_to_atoms(
            _EPOXIDE_R_UNMAPPED, _EPOXIDE_P_UNMAPPED_SCRAMBLED, seed=0
        )
        assert list(mcs_r.symbols) == list(mcs_p.symbols)

        rxn_r, rxn_p = smiles_pair_to_atoms("[C:1][O:2]>>[O:2][C:1]")
        assert list(rxn_r.symbols) == list(rxn_p.symbols)
        assert rxn_r.info["atom_map"] == rxn_p.info["atom_map"]

        with pytest.raises(ValueError, match="single string"):
            smiles_pair_to_atoms("[C:1]O>>[C:1]=O", "CCO")

    def test_split_and_path_epoxide(self) -> None:
        assert split_reaction_smiles("[C:1]O>>[C:1]=O") == ("[C:1]O", "[C:1]=O")
        assert split_reaction_smiles("CCO") is None
        with pytest.raises(ValueError, match="non-empty"):
            split_reaction_smiles("CCO>>")

        result = CliRunner().invoke(
            main,
            [
                "path",
                "--strategy",
                "interpolate",
                _EPOXIDE_R_UNMAPPED,
                _EPOXIDE_P_UNMAPPED_SCRAMBLED,
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert result.exit_code == 0, result.output

        reaction = CliRunner().invoke(
            main,
            [
                "path",
                "--strategy",
                "interpolate",
                f"{_EPOXIDE_R_UNMAPPED}>>{_EPOXIDE_P_UNMAPPED}",
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert reaction.exit_code == 0, reaction.output

        mixed = CliRunner().invoke(
            main,
            [
                "path",
                "--strategy",
                "interpolate",
                f"{_EPOXIDE_R_UNMAPPED}>>{_EPOXIDE_P_UNMAPPED}",
                _EPOXIDE_P_UNMAPPED_SCRAMBLED,
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert mixed.exit_code != 0
        assert "single string" in mixed.output

    def test_unmapped_h2_and_proton_hydrogens_pair_via_leftovers(self) -> None:
        r_eth, p_eth, elements = _pair_symbols("C=C.[H][H]", "CC")
        assert elements.count("C") == 2 and elements.count("H") == 6
        assert len(set(get_bonds(r_eth)) & set(get_bonds(p_eth))) == 5

        r_h2, p_h2, h2_elements = _pair_symbols("[H][H]", "[H][H]")
        assert h2_elements == ["H", "H"] and set(get_bonds(r_h2)) == set(get_bonds(p_h2)) == {
            (0, 1)
        }

        r_prot, p_prot, proton_elements = _pair_symbols("O.[H+]", "[OH3+]")
        assert proton_elements.count("O") == 1 and proton_elements.count("H") == 3
        assert len(set(get_bonds(r_prot)) & set(get_bonds(p_prot))) == 2

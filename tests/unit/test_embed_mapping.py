"""Tests for atom-mapped and MCS-aligned SMILES pair embedding."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from famex.cli.cli import main
from famex.embed.api import embed_smiles_pair, smiles_pair_to_atoms
from famex.embed.mapping import AtomMapSpec, shared_atom_orders, split_reaction_smiles
from famex.embed.parse import parse_smiles

pytest.importorskip("pysmiles")

# 2-Methyloxirane + water → 1,2-propanediol (opening at CH2).
_EPOXIDE_R = "[CH3:1][CH:2]1[CH2:3][O:4]1.[O:5]([H:6])[H:7]"
_EPOXIDE_P = "[CH3:1][CH:2]([O:4][H:6])[CH2:3][O:5][H:7]"
_EPOXIDE_P_SCRAMBLED = "[O:5]([H:7])[CH2:3][CH:2]([CH3:1])[O:4][H:6]"
_EPOXIDE_R_UNMAPPED = "CC1CO1.O"
_EPOXIDE_P_UNMAPPED = "CC(O)CO"
_EPOXIDE_P_UNMAPPED_SCRAMBLED = "OCC(C)O"


def _n_h(spec: AtomMapSpec, index: int) -> int:
    return sum(1 for n in spec.neighbors[index] if spec.elements[n] == "H")


def _spec(smiles: str) -> AtomMapSpec:
    return AtomMapSpec.from_mol_graph(parse_smiles(smiles))


def _orders_match(reactant_smi: str, product_smi: str) -> list[str]:
    reactant = _spec(reactant_smi)
    product = _spec(product_smi)
    reactant_order, product_order = shared_atom_orders(reactant, product)
    reactant_elements = [reactant.elements[i] for i in reactant_order]
    assert reactant_elements == [product.elements[i] for i in product_order]
    return reactant_elements


class TestSharedAtomOrders:
    def test_explicit_maps_and_mcs(self) -> None:
        assert _orders_match("[CH3:1][CH2:2][OH:3]", "[OH:3][CH2:2][CH3:1]")[:3] == [
            "C",
            "C",
            "O",
        ]
        _orders_match("CCO", "OCC")
        elements = _orders_match("CCO", "COC")
        assert elements.count("C") == 2 and elements.count("O") == 1

    def test_map_errors(self) -> None:
        with pytest.raises(ValueError, match="heavy atom"):
            shared_atom_orders(_spec("[C:1]CO"), _spec("[C:1]CO"))
        with pytest.raises(ValueError, match="maps C on the reactant to O"):
            shared_atom_orders(_spec("[C:1][O:2]"), _spec("[O:1][C:2]"))
        with pytest.raises(ValueError, match="Element composition differs"):
            shared_atom_orders(_spec("O"), _spec("C"))

    def test_substituted_epoxide_opening(self) -> None:
        mapped = _orders_match(_EPOXIDE_R, _EPOXIDE_P)
        assert len(mapped) == 13
        assert mapped.count("C") == 3 and mapped.count("O") == 2
        assert _orders_match(_EPOXIDE_R, _EPOXIDE_P_SCRAMBLED) == mapped

        mcs = _orders_match(_EPOXIDE_R_UNMAPPED, _EPOXIDE_P_UNMAPPED)
        assert len(mcs) == 13
        assert _orders_match(_EPOXIDE_R_UNMAPPED, _EPOXIDE_P_UNMAPPED_SCRAMBLED) == mcs

        reactant = _spec(_EPOXIDE_R_UNMAPPED)
        product = _spec(_EPOXIDE_P_UNMAPPED_SCRAMBLED)
        reactant_order, product_order = shared_atom_orders(reactant, product)
        # Methyl carbon (CH3) on the reactant must pair with a CH3 on the product.
        for r_index, p_index in zip(reactant_order, product_order, strict=True):
            if reactant.elements[r_index] == "C" and _n_h(reactant, r_index) == 3:
                assert product.elements[p_index] == "C"
                assert _n_h(product, p_index) == 3
                break
        else:
            pytest.fail("no methyl carbon found on reactant")


class TestEmbedAndCLI:
    def test_embed_pairs(self) -> None:
        mapped_r, mapped_p = embed_smiles_pair(_EPOXIDE_R, _EPOXIDE_P_SCRAMBLED, seed=0)
        assert list(mapped_r.symbols) == list(mapped_p.symbols)
        assert len(mapped_r) == 13

        mcs_r, mcs_p = embed_smiles_pair(_EPOXIDE_R_UNMAPPED, _EPOXIDE_P_UNMAPPED_SCRAMBLED, seed=0)
        assert list(mcs_r.symbols) == list(mcs_p.symbols)

        rxn_r, rxn_p = smiles_pair_to_atoms("[C:1][O:2]>>[O:2][C:1]")
        assert list(rxn_r.symbols) == list(rxn_p.symbols)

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

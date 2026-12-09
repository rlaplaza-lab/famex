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


def _parent_map(spec: AtomMapSpec, index: int) -> int:
    parents = [nb for nb in spec.neighbors[index] if spec.elements[nb] != "H"]
    assert len(parents) == 1
    return spec.atom_maps[parents[0]]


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
        with pytest.raises(ValueError, match="Element composition differs"):
            shared_atom_orders(_spec("[O:1]"), _spec("[C:1]"))

    def test_mcs_tied_optimal_mapping_reports_ambiguous_and_respects_budget(self) -> None:
        from famex.embed.mapping import _maximum_common_induced_mapping

        # Two symmetric edges: both ((0,0),(1,1)) and ((0,1),(1,0)) are optimal.
        best, ambiguous = _maximum_common_induced_mapping(
            ["C", "C"],
            [{1}, {0}],
            ["C", "C"],
            [{1}, {0}],
        )
        assert len(best) == 2
        assert ambiguous is True

        # Large disconnected identical graph must terminate quickly within node budget.
        n = 12
        empty_adj: list[set[int]] = [set() for _ in range(n)]
        budget_map, budget_ambiguous = _maximum_common_induced_mapping(
            ["C"] * n,
            empty_adj,
            ["C"] * n,
            empty_adj,
            max_nodes=500,
        )
        assert len(budget_map) == n
        assert budget_ambiguous is True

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

    def test_mapped_migrating_hydrogen_parents(self) -> None:
        reactant = _spec(_EPOXIDE_R)
        product = _spec(_EPOXIDE_P_SCRAMBLED)
        reactant_order, product_order = shared_atom_orders(reactant, product)
        migrating = None
        for r_index, p_index in zip(reactant_order, product_order, strict=True):
            if reactant.atom_maps[r_index] == 6:
                migrating = (r_index, p_index)
                break
        assert migrating is not None
        r_index, p_index = migrating
        assert reactant.atom_maps[r_index] == product.atom_maps[p_index] == 6
        assert _parent_map(reactant, r_index) == 5
        assert _parent_map(product, p_index) == 4


class TestEmbedAndCLI:
    def test_embed_pairs(self) -> None:
        mapped_r, mapped_p = embed_smiles_pair(_EPOXIDE_R, _EPOXIDE_P_SCRAMBLED, seed=0)
        assert list(mapped_r.symbols) == list(mapped_p.symbols)
        assert len(mapped_r) == 13
        assert mapped_r.info["atom_maps"] == mapped_p.info["atom_maps"]
        assert sorted(m for m in mapped_r.info["atom_maps"] if m > 0) == list(range(1, 8))

        mcs_r, mcs_p = embed_smiles_pair(_EPOXIDE_R_UNMAPPED, _EPOXIDE_P_UNMAPPED_SCRAMBLED, seed=0)
        assert list(mcs_r.symbols) == list(mcs_p.symbols)

        rxn_r, rxn_p = smiles_pair_to_atoms("[C:1][O:2]>>[O:2][C:1]")
        assert list(rxn_r.symbols) == list(rxn_p.symbols)
        assert rxn_r.info["atom_maps"] == rxn_p.info["atom_maps"]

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
        # H2 addition to ethene: hydrogens in [H][H] have 0 heavy parents.
        elements = _orders_match("C=C.[H][H]", "CC")
        assert elements.count("C") == 2
        assert elements.count("H") == 6

        # Pure H2 -> H2.
        h2_elements = _orders_match("[H][H]", "[H][H]")
        assert h2_elements == ["H", "H"]

        # Free proton transfer: [H+] has 0 heavy parents.
        proton_elements = _orders_match("O.[H+]", "[OH3+]")
        assert proton_elements.count("O") == 1
        assert proton_elements.count("H") == 3

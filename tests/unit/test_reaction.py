"""Tests for bimolecular assembly and atom mapping."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from click.testing import CliRunner

from famex.cli import main
from famex.cli.cli_helpers import load_path_structures
from famex.core.charge_spin import ensure_atoms_charge_spin
from famex.io.geometry import Geometry
from famex.io.reaction import (
    align_endpoints,
    concatenate_fragments,
    get_bonds,
    load_complex,
    split_reaction_smiles,
)

pytest.importorskip("pysmiles")


def _water(**info: object) -> Atoms:
    atoms = Atoms(
        "OHH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    atoms.info.update(info)
    return atoms


def _max_span(positions: np.ndarray) -> float:
    return float(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2).max())


def _heavy_bonds(atoms: Atoms, pairs) -> set[tuple[int, int]]:
    symbols = atoms.get_chemical_symbols()
    return {tuple(pair) for pair in pairs if symbols[pair[0]] != "H" and symbols[pair[1]] != "H"}


def _assert_no_ch_changes(atoms: Atoms, formed, broken) -> None:
    symbols = atoms.get_chemical_symbols()
    for i, j in list(formed) + list(broken):
        assert {symbols[i], symbols[j]} != {"C", "H"}


def test_split_reaction_smiles() -> None:
    assert split_reaction_smiles("C=C.C=C>>C1CCC1") == ("C=C.C=C", "C1CCC1")
    assert split_reaction_smiles("CCO") is None
    with pytest.raises(ValueError, match="non-empty"):
        split_reaction_smiles("C=C>>")


def test_formula_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="formulas do not match"):
        align_endpoints([Geometry.from_smiles("C"), Geometry.from_smiles("O")])


def test_explicit_atom_map_preserves_hydroxyl_after_rotation() -> None:
    reactant = Geometry.from_smiles("[CH3:1][OH:2]")
    product = Geometry.from_smiles("[OH:2][CH3:1]")
    rng = np.random.default_rng(2)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.0
    product.set_positions(product.get_positions() @ rotation.T + np.array([5.0, -3.0, 2.0]))
    aligned = align_endpoints([reactant, product])
    assert aligned[0].info.get("atom_map") == aligned[1].info.get("atom_map")
    symbols = list(aligned[0].get_chemical_symbols())
    o_idx = symbols.index("O")
    c_idx = symbols.index("C")
    r_bonds = set(get_bonds(aligned[0]))
    p_bonds = set(get_bonds(aligned[1]))
    r_h_on_o = [
        j if i == o_idx else i
        for i, j in r_bonds
        if o_idx in (i, j) and (i if j == o_idx else j) != c_idx
    ]
    assert r_h_on_o == [
        j if i == o_idx else i
        for i, j in p_bonds
        if o_idx in (i, j) and (i if j == o_idx else j) != c_idx
    ]
    assert len(r_h_on_o) == 1 and symbols[r_h_on_o[0]] == "H"
    assert aligned[0].info.get("formed_bonds") == []
    assert aligned[0].info.get("broken_bonds") == []


def test_unmapped_diels_alder_docks_forming_bonds() -> None:
    reactant = Geometry.from_smiles("C=CC=C.C=C")
    product = Geometry.from_smiles("C1CCC=CC1")
    product_span = _max_span(product.positions)
    aligned = align_endpoints([reactant, product])
    assert list(aligned[0].get_chemical_symbols()) == list(aligned[1].get_chemical_symbols())
    formed = _heavy_bonds(aligned[0], aligned[0].info.get("formed_bonds", []))
    assert len(formed) == 2
    assert _heavy_bonds(aligned[0], aligned[0].info.get("broken_bonds", [])) == set()
    symbols = aligned[0].get_chemical_symbols()
    for i, j in formed:
        assert {symbols[i], symbols[j]} == {"C"}
        dist = float(np.linalg.norm(aligned[0].positions[i] - aligned[0].positions[j]))
        assert 0.9 < dist < 2.5
    assert abs(_max_span(aligned[1].positions) - product_span) < 1e-6


@pytest.mark.parametrize(
    ("reactant_smi", "product_smi", "n_formed", "n_broken", "short_side"),
    [
        ("C=O.O", "OC(O)", 1, 0, 0),
        ("OC(O)", "C=O.O", 0, 1, 1),
    ],
)
def test_formaldehyde_hydration_both_directions(
    reactant_smi: str,
    product_smi: str,
    n_formed: int,
    n_broken: int,
    short_side: int,
) -> None:
    reactant = Geometry.from_smiles(reactant_smi)
    product = Geometry.from_smiles(product_smi)
    r_span = _max_span(reactant.positions)
    aligned = align_endpoints([reactant, product])
    formed = aligned[0].info.get("formed_bonds", [])
    broken = aligned[0].info.get("broken_bonds", [])
    heavy_formed = _heavy_bonds(aligned[0], formed)
    heavy_broken = _heavy_bonds(aligned[0], broken)
    assert len(heavy_formed) == n_formed
    assert len(heavy_broken) == n_broken
    _assert_no_ch_changes(aligned[0], formed, broken)
    changed = next(iter(heavy_formed or heavy_broken))
    symbols = aligned[0].get_chemical_symbols()
    assert {symbols[changed[0]], symbols[changed[1]]} == {"C", "O"}
    i, j = changed
    dist = float(
        np.linalg.norm(aligned[short_side].positions[i] - aligned[short_side].positions[j])
    )
    assert 0.9 < dist < 2.0
    if short_side == 1:
        assert abs(_max_span(aligned[0].positions) - r_span) < 1e-6


def test_cyclobutane_dissociation_docks_product_fragments() -> None:
    reactant = Geometry.from_smiles("C1CCC1")
    product = Geometry.from_smiles("C=C.C=C")
    r_span = _max_span(reactant.positions)
    aligned = align_endpoints([reactant, product])
    broken = _heavy_bonds(aligned[0], aligned[0].info.get("broken_bonds", []))
    assert len(broken) == 2
    for i, j in broken:
        dist = float(np.linalg.norm(aligned[1].positions[i] - aligned[1].positions[j]))
        assert 0.9 < dist < 2.5
    assert abs(_max_span(aligned[0].positions) - r_span) < 1e-6


def test_file_geometries_are_not_docked() -> None:
    reactant = _water()
    reactant.info["bonds"] = [[0, 1], [0, 2]]
    product = reactant.copy()
    product.set_positions(product.get_positions() + np.array([1.0, 0.0, 0.0]))
    product.info["bonds"] = [[0, 1], [0, 2]]
    before_r = reactant.get_positions().copy()
    before_p = product.get_positions().copy()
    aligned = align_endpoints([reactant, product])
    assert list(aligned[1].info["endpoint_map"]) == list(range(len(reactant)))
    assert np.allclose(aligned[0].get_positions(), before_r)
    assert np.allclose(aligned[1].get_positions(), before_p)


def test_three_path_frames_are_not_remapped(tmp_path) -> None:
    paths = []
    for shift in (0.0, 1.0, 2.0):
        path = tmp_path / f"frame_{shift}.xyz"
        ase_write(
            str(path),
            Atoms(
                "OHH",
                positions=[
                    [shift, 0.0, 0.0],
                    [shift + 0.96, 0.0, 0.0],
                    [shift - 0.24, 0.93, 0.0],
                ],
            ),
        )
        paths.append(path)
    loaded = load_path_structures(tuple(str(p) for p in paths))
    assert len(loaded) == 3
    for path, atoms in zip(paths, loaded, strict=True):
        expected = ase_read(str(path))
        assert isinstance(expected, Atoms)
        assert np.allclose(atoms.get_positions(), expected.get_positions())


def test_overlapping_xyz_fragments_are_separated() -> None:
    complex_atoms = concatenate_fragments([_water(), _water()], charge=0, spin=1)
    assert len(complex_atoms) == 6
    assert complex_atoms.info.get("assembled_from_fragments") is True
    min_dist = float(
        np.linalg.norm(
            complex_atoms.positions[:3, None, :] - complex_atoms.positions[None, 3:, :],
            axis=2,
        ).min()
    )
    assert min_dist > 1.5


def test_index_aligned_pair_keeps_identity_map() -> None:
    reactant = Geometry.from_smiles("CCO")
    product = reactant.copy()
    product.positions = product.positions + np.array([0.01, 0.0, 0.0])
    aligned = align_endpoints([reactant, product])
    assert list(aligned[1].info["endpoint_map"]) == list(range(len(reactant)))


def test_partial_atom_map_raises() -> None:
    reactant = Geometry.from_smiles("[C:1]O")
    product = Geometry.from_smiles("[C:1]O")
    reactant.info["atom_map"] = [
        1 if sym == "C" else None for sym in reactant.get_chemical_symbols()
    ]
    product.info["atom_map"] = [None] * len(product)
    with pytest.raises(ValueError, match="both reactant and product|Partial atom maps|id sets"):
        align_endpoints([reactant, product])


def test_charge_spin_conflict_raises() -> None:
    reactant = Geometry.from_smiles("CCO")
    product = reactant.copy()
    reactant.info["charge"] = 0
    product.info["charge"] = 1
    with pytest.raises(ValueError, match="Charge mismatch"):
        align_endpoints([reactant, product])


def test_assembled_complex_uses_overall_charge_spin() -> None:
    a = _water()
    b = _water()
    ensure_atoms_charge_spin(a, 0, 1, overwrite=True)
    ensure_atoms_charge_spin(b, 0, 1, overwrite=True)
    complex_atoms = concatenate_fragments([a, b], charge=-1, spin=2)
    assert int(complex_atoms.info["charge"]) == -1
    assert int(complex_atoms.info["spin"]) == 2


def test_load_complex_single_keeps_smiles_charge() -> None:
    atoms = load_complex(["[NH4+]"], charge=0, spin=1)
    assert int(atoms.info["charge"]) == 1


@pytest.mark.parametrize(
    "args",
    [
        [
            "ts",
            "--strategy",
            "interpolate",
            "--dry-run",
            "--backend",
            "mock",
            "C=C.C=C",
            "--product",
            "C1CCC1",
        ],
        ["path", "--strategy", "interpolate", "--dry-run", "--backend", "mock", "[CH3].[OH]>>CO"],
        ["ts", "--strategy", "interpolate", "--dry-run", "--backend", "mock", "C1CCC1>>C=C.C=C"],
    ],
)
def test_cli_reaction_dry_run(args: list[str]) -> None:
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output


def test_get_bonds_perceives_water() -> None:
    bonds = get_bonds(_water())
    assert (0, 1) in bonds and (0, 2) in bonds

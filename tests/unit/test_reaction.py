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
from famex.io.reaction_mapping import (
    connected_components,
    conserved_components,
    permute_atoms,
    solve_mapping,
    subfragment_rmsd,
)
from famex.utils.kabsch import kabsch_rmsd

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


def _dist(atoms: Atoms, i: int, j: int) -> float:
    return float(np.linalg.norm(atoms.positions[i] - atoms.positions[j]))


def _pairwise(positions: np.ndarray, idxs: list[int]) -> np.ndarray:
    pos = positions[np.asarray(idxs, dtype=int)]
    return np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)


def _proper_rotation(seed: int) -> np.ndarray:
    rotation, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.0
    return rotation


def _assert_docked(
    reactant_smi: str,
    product_smi: str,
    *,
    mobile: int,
    n_formed: int,
    n_broken: int,
    formed_elems: set[frozenset[str]] | None = None,
    broken_elems: set[frozenset[str]] | None = None,
    forbid_ch: bool = False,
    min_pieces: int | None = None,
    contact_atol: float = 0.2,
) -> list[Atoms]:
    """Align endpoints and check bond changes, contact matching, and piece rigidity."""
    reactant = Geometry.from_smiles(reactant_smi)
    product = Geometry.from_smiles(product_smi)
    mapping = solve_mapping(reactant, product)
    reordered = permute_atoms(product, mapping)
    undocked = reactant.copy() if mobile == 0 else reordered
    fixed_span = _max_span((product if mobile == 0 else reactant).positions)
    n = len(reactant)
    pieces = conserved_components(n, list(range(n)), get_bonds(reactant), get_bonds(reordered))
    if min_pieces is not None:
        assert len(pieces) >= min_pieces
        assert len(pieces) > len(connected_components(n, get_bonds(reactant)))

    aligned = align_endpoints([reactant, product])
    formed = _heavy_bonds(aligned[0], aligned[0].info.get("formed_bonds", []))
    broken = _heavy_bonds(aligned[0], aligned[0].info.get("broken_bonds", []))
    assert len(formed) == n_formed and len(broken) == n_broken
    symbols = aligned[0].get_chemical_symbols()
    if forbid_ch:
        for i, j in formed | broken:
            assert {symbols[i], symbols[j]} != {"C", "H"}
    if formed_elems is not None:
        assert {frozenset({symbols[i], symbols[j]}) for i, j in formed} == formed_elems
    if broken_elems is not None:
        assert {frozenset({symbols[i], symbols[j]}) for i, j in broken} == broken_elems

    docked, reference = aligned[mobile], aligned[1 - mobile]
    for i, j in formed | broken:
        undocked_d = _dist(undocked, i, j)
        docked_d = _dist(docked, i, j)
        ref_d = _dist(reference, i, j)
        assert abs(docked_d - ref_d) < contact_atol
        # Undocked contact still disagrees with the intact side; docking closes the gap.
        if ref_d < 2.0:
            assert undocked_d > 2.5
        else:
            assert undocked_d < 2.0

    for piece in pieces:
        if len(piece) < 2:
            continue
        assert np.allclose(
            _pairwise(docked.positions, piece),
            _pairwise(undocked.positions, piece),
            atol=1e-6,
        )
    assert abs(_max_span(reference.positions) - fixed_span) < 1e-6
    return aligned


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
    product.set_positions(
        product.get_positions() @ _proper_rotation(2).T + np.array([5.0, -3.0, 2.0])
    )
    aligned = align_endpoints([reactant, product])
    assert aligned[0].info.get("atom_map") == aligned[1].info.get("atom_map")
    symbols = list(aligned[0].get_chemical_symbols())
    o_idx, c_idx = symbols.index("O"), symbols.index("C")

    def h_on_o(bonds: set[tuple[int, int]]) -> list[int]:
        return [
            j if i == o_idx else i
            for i, j in bonds
            if o_idx in (i, j) and (i if j == o_idx else j) != c_idx
        ]

    r_h = h_on_o(set(get_bonds(aligned[0])))
    assert r_h == h_on_o(set(get_bonds(aligned[1])))
    assert len(r_h) == 1 and symbols[r_h[0]] == "H"
    assert aligned[0].info.get("formed_bonds") == []
    assert aligned[0].info.get("broken_bonds") == []


def test_unmapped_diels_alder_docks_forming_bonds() -> None:
    _assert_docked(
        "C=CC=C.C=C",
        "C1CCC=CC1",
        mobile=0,
        n_formed=2,
        n_broken=0,
        formed_elems={frozenset({"C"})},
    )


@pytest.mark.parametrize(
    ("reactant_smi", "product_smi", "n_formed", "n_broken", "mobile"),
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
    mobile: int,
) -> None:
    _assert_docked(
        reactant_smi,
        product_smi,
        mobile=mobile,
        n_formed=n_formed,
        n_broken=n_broken,
        formed_elems={frozenset({"C", "O"})} if n_formed else set(),
        broken_elems={frozenset({"C", "O"})} if n_broken else set(),
        forbid_ch=True,
    )


def test_cyclobutane_dissociation_docks_product_fragments() -> None:
    _assert_docked(
        "C1CCC1",
        "C=C.C=C",
        mobile=1,
        n_formed=0,
        n_broken=2,
        broken_elems={frozenset({"C"})},
        contact_atol=0.05,
    )


def test_substitution_docks_conserved_subfragments() -> None:
    _assert_docked(
        "CCl.O",
        "CO.Cl",
        mobile=0,
        n_formed=1,
        n_broken=1,
        formed_elems={frozenset({"C", "O"})},
        broken_elems={frozenset({"C", "Cl"})},
        min_pieces=2,
        contact_atol=0.05,
    )


def test_claisen_rearrangement_docks_conserved_subfragments() -> None:
    _assert_docked(
        "C=COCC=C",
        "C=CCCC=O",
        mobile=0,
        n_formed=1,
        n_broken=1,
        formed_elems={frozenset({"C"})},
        broken_elems={frozenset({"C", "O"})},
        min_pieces=2,
    )


def test_rigid_copy_preserves_pairwise_distances() -> None:
    reactant = Geometry.from_smiles("CCO")
    product = reactant.copy()
    product.set_positions(
        product.get_positions() @ _proper_rotation(7).T + np.array([4.0, -1.0, 2.5])
    )
    before_r, before_p = reactant.get_positions().copy(), product.get_positions().copy()
    n = len(reactant)
    assert (
        len(conserved_components(n, list(range(n)), get_bonds(reactant), get_bonds(product))) == 1
    )
    aligned = align_endpoints([reactant, product])
    assert np.allclose(
        _pairwise(aligned[0].positions, list(range(n))), _pairwise(before_r, list(range(n)))
    )
    assert np.allclose(
        _pairwise(aligned[1].positions, list(range(n))), _pairwise(before_p, list(range(n)))
    )
    assert aligned[0].info.get("formed_bonds") == []
    assert aligned[0].info.get("broken_bonds") == []


def test_conserved_components_and_subfragment_rmsd() -> None:
    reactant = Atoms(
        "CCHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [-0.3, 0.9, 0.0],
            [-0.3, -0.5, 0.8],
            [1.8, 0.9, 0.0],
            [1.8, -0.5, 0.8],
        ],
    )
    reactant.info["bonds"] = [[0, 1], [0, 2], [0, 3], [1, 4], [1, 5]]
    product = reactant.copy()
    product.info["bonds"] = [[0, 2], [0, 3], [1, 4], [1, 5]]
    pieces = conserved_components(6, list(range(6)), get_bonds(reactant), get_bonds(product))
    assert {frozenset(p) for p in pieces} == {frozenset({0, 2, 3}), frozenset({1, 4, 5})}

    same = Geometry.from_smiles("CCO")
    other = same.copy()
    other.set_positions(other.get_positions() @ _proper_rotation(3).T + np.array([1.0, 2.0, -0.5]))
    identity = list(range(len(same)))
    heavy = [i for i, s in enumerate(same.get_chemical_symbols()) if s != "H"]
    assert (
        abs(
            subfragment_rmsd(
                identity,
                get_bonds(same),
                get_bonds(other),
                same.get_positions(),
                other.get_positions(),
                atom_indices=heavy,
            )
            - kabsch_rmsd(same.get_positions()[heavy], other.get_positions()[heavy])
        )
        < 1e-9
    )


def test_file_geometries_are_not_docked() -> None:
    reactant = _water()
    reactant.info["bonds"] = [[0, 1], [0, 2]]
    product = reactant.copy()
    product.set_positions(product.get_positions() + np.array([1.0, 0.0, 0.0]))
    product.info["bonds"] = [[0, 1], [0, 2]]
    before_r, before_p = reactant.get_positions().copy(), product.get_positions().copy()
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
    reactant.charge = 0
    product.charge = 1
    reactant.info["charge"] = 0
    product.info["charge"] = 1
    with pytest.raises(ValueError, match="Charge mismatch"):
        align_endpoints([reactant, product])


def test_assembled_complex_uses_overall_charge_spin() -> None:
    a, b = _water(), _water()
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


def test_reconcile_charge_spin_when_one_side_omits_metadata() -> None:
    reactant = Geometry(
        atoms=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        charge=1,
        mult=2,
    )
    reactant.info["charge"] = 1
    reactant.info["spin"] = 2
    product = _water()
    assert "charge" not in product.info and "spin" not in product.info

    aligned = align_endpoints([reactant, product])
    for atoms in aligned:
        assert int(atoms.info["charge"]) == 1
        assert int(atoms.info["spin"]) == 2
        if hasattr(atoms, "charge"):
            assert atoms.charge == 1
            assert atoms.mult == 2


def test_dock_fragments_preserves_reference_centroid() -> None:
    from famex.io.reaction_align import dock_fragments

    ref = _water()
    shift = np.array([10.0, 20.0, 30.0])
    ref.set_positions(ref.get_positions() + shift)
    mobile = _water()
    mobile.set_positions(mobile.get_positions() @ _proper_rotation(4).T)

    docked = dock_fragments(mobile, ref)
    assert np.allclose(
        docked.get_positions().mean(axis=0), ref.get_positions().mean(axis=0), atol=0.1
    )


def test_file_reactant_with_smiles_product_docks_product() -> None:
    reactant = Geometry.from_smiles("CCO")
    reactant.info.pop("embedder", None)  # simulate file-loaded geometry
    reactant.set_positions(reactant.get_positions() + np.array([12.0, -5.0, 3.0]))
    before_r = reactant.get_positions().copy()

    product = Geometry.from_smiles("OCC")
    aligned = align_endpoints([reactant, product])
    assert np.allclose(aligned[0].get_positions(), before_r)
    assert np.linalg.norm(aligned[1].get_positions().mean(axis=0) - before_r.mean(axis=0)) < 1.0


def test_hydrogen_counts_ignores_h_h_bonds_and_perceive_bonds_guards_dummy() -> None:
    from famex.io.reaction_assemble import perceive_bonds
    from famex.io.reaction_mapping import hydrogen_counts

    assert hydrogen_counts(["H", "H"], [(0, 1)]) == [0, 0]
    assert hydrogen_counts(["C", "H", "H"], [(0, 1), (1, 2)]) == [1, 0, 0]

    dummy = Atoms("XH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    assert perceive_bonds(dummy) == []


def test_solve_mapping_h_shift_tautomerization_not_blocked_by_hcount() -> None:
    # Reactant: C0(H3)-C1(H1)-O2(H0), C3(H2) detached; heavy bond 0-1, 1-2.
    # Product:  C0(H2)-C1(H1)-O2(H0), C3(H3) detached; heavy bond 0-1, 1-2,
    # plus C0-O2 bond in reactant vs C0-C1 in both — specifically construct a
    # graph where (symbol, hcount) multisets match {(C,3):1, (C,2):1, (O,0):1}
    # yet preserving the C-O bond requires C0(H3)->C0'(H2) and C2(H2)->C2'(H3).
    r = Atoms(
        "CCOHHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [-0.5, 0.9, 0.0],
            [-0.5, -0.9, 0.0],
            [-0.5, 0.0, 0.9],
            [4.5, 0.9, 0.0],
            [4.5, -0.9, 0.0],
        ],
    )
    r.info["bonds"] = [[0, 2], [0, 3], [0, 4], [0, 5], [1, 6], [1, 7]]
    p = Atoms(
        "CCOHHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [-0.5, 0.9, 0.0],
            [-0.5, -0.9, 0.0],
            [4.5, 0.0, 0.9],
            [4.5, 0.9, 0.0],
            [4.5, -0.9, 0.0],
        ],
    )
    # In product, C0 has 2 H's and is still bonded to O2; C1 has 3 H's and is detached.
    p.info["bonds"] = [[0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]
    # Add an extra broken heavy bond so max_possible_heavy = 1 while hcount-restricted
    # search maps C0(H3)->C1'(H3) (0 heavy bonds conserved!) whereas element search
    # maps C0->C0' (1 heavy bond conserved!).
    mapping = solve_mapping(r, p)
    assert mapping[0] == 0 and mapping[1] == 1 and mapping[2] == 2


def test_component_gap_radii_uses_vdw_scaling() -> None:
    from famex.io.reaction_assemble import _component_gap_radii

    # Carbon vdW radius is 1.7 Å -> 1.6 * 1.7 = 2.72 Å (not clamped to 2.0 Å).
    cc_gap = _component_gap_radii(["C"], ["C"])
    assert cc_gap == pytest.approx(2.72, abs=0.05)
    # Larger heavy atoms get larger gaps than smaller atoms.
    ii_gap = _component_gap_radii(["I"], ["I"])
    assert ii_gap > cc_gap
    # Unknown symbol falls back cleanly to 1.5 Å -> 1.6 * 1.5 = 2.4 Å.
    assert _component_gap_radii(["X"], ["X"]) == pytest.approx(2.4, abs=1e-6)


def test_align_endpoints_three_structures_reconciles_charge_spin_in_one_pass() -> None:
    r = _water()
    mid = _water()
    p = _water()
    p.info["charge"] = 1
    p.info["spin"] = 2

    aligned = align_endpoints([r, mid, p])
    assert len(aligned) == 3
    for atoms in aligned:
        assert int(atoms.info["charge"]) == 1
        assert int(atoms.info["spin"]) == 2

    p_conflict = _water()
    p_conflict.info["charge"] = -1
    with pytest.raises(ValueError, match="Charge mismatch"):
        align_endpoints([r, p, p_conflict])

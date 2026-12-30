"""Tests for bimolecular assembly, Option A rigid-molecule docking, and atom mapping."""

from __future__ import annotations

import functools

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
    concatenate_fragments,
    get_bonds,
    load_complex,
)
from famex.io.reaction_align import align_endpoints
from famex.io.reaction_mapping import (
    connected_components,
    conserved_components,
    permute_atoms,
    solve_mapping,
    subfragment_rmsd,
)
from famex.utils.kabsch import kabsch_rmsd
from tests.helpers import h2_atoms, pairwise_distances, random_proper_rotation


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


@functools.cache
def _cached_smiles(smi: str) -> Geometry:
    return Geometry.from_smiles(smi)


def _smiles_copy(smi: str) -> Geometry:
    return _cached_smiles(smi).copy()


def _proper_rotation(seed: int) -> np.ndarray:
    return random_proper_rotation(np.random.default_rng(seed))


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
) -> list[Atoms]:
    """Align endpoints and verify bond changes, rigid intact molecules, and pre-reactive contacts."""
    reactant = _smiles_copy(reactant_smi)
    product = _smiles_copy(product_smi)
    fixed_span = _max_span((product if mobile == 0 else reactant).positions)
    n = len(reactant)

    aligned = align_endpoints([reactant, product])
    mapping = list(aligned[1].info["endpoint_map"])
    reordered = permute_atoms(product, mapping)
    undocked = reactant.copy() if mobile == 0 else reordered
    pieces = conserved_components(n, list(range(n)), get_bonds(reactant), get_bonds(reordered))
    if min_pieces is not None:
        assert len(pieces) >= min_pieces
        assert len(pieces) > len(connected_components(n, get_bonds(reactant)))
    formed = _heavy_bonds(aligned[0], aligned[0].info["formed_bonds"])
    broken = _heavy_bonds(aligned[0], aligned[0].info["broken_bonds"])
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
    undocked_ref = reordered if mobile == 0 else reactant.copy()
    ref_mols = connected_components(n, list(get_bonds(reference)))

    sides_to_check = [(docked, undocked)]
    if len(ref_mols) >= 2:
        sides_to_check.append((reference, undocked_ref))

    for side, orig in sides_to_check:
        side_mols = connected_components(n, list(get_bonds(side)))
        mol_of = {atom: mol_idx for mol_idx, mol in enumerate(side_mols) for atom in mol}

        # Option A invariant 1: Every intact covalent molecule is transformed strictly as a rigid body.
        for mol in side_mols:
            if len(mol) < 2:
                continue
            assert np.allclose(
                pairwise_distances(side.positions[mol]),
                pairwise_distances(orig.positions[mol]),
                atol=1e-6,
            )

        # Option A invariant 2: Inter-molecular reactive contacts sit at pre-reactive vdW distances.
        for i, j in formed | broken:
            if mol_of[i] != mol_of[j]:
                side_d = _dist(side, i, j)
                assert 1.8 <= side_d <= 3.6, (
                    f"Expected pre-reactive contact in [1.8, 3.6] Å for {(i, j)}, got {side_d:.3f} Å"
                )

        # Option A invariant 3: No inter-molecular steric clashes across distinct molecules.
        for left_idx, mol_a in enumerate(side_mols):
            for mol_b in side_mols[left_idx + 1 :]:
                inter = np.linalg.norm(
                    side.positions[mol_a, None, :] - side.positions[None, mol_b, :],
                    axis=2,
                )
                assert float(inter.min()) >= 1.45 - 1e-9

    # Option A invariant 4: Distinct chemical endpoints never collapse onto zero RMSD.
    assert kabsch_rmsd(aligned[0].positions, aligned[1].positions) > 0.3
    if len(ref_mols) < 2:
        assert abs(_max_span(reference.positions) - fixed_span) < 1e-6
    return aligned


def test_explicit_atom_map_preserves_hydroxyl_after_rotation() -> None:
    reactant = Geometry.from_smiles("[CH3:1][OH:2]")
    product = Geometry.from_smiles("[OH:2][CH3:1]")
    product.set_positions(
        product.get_positions() @ _proper_rotation(2).T + np.array([5.0, -3.0, 2.0])
    )
    aligned = align_endpoints([reactant, product])
    assert aligned[0].info["atom_map"] is not None
    assert aligned[0].info["atom_map"] == aligned[1].info["atom_map"]
    assert {1, 2}.issubset(set(aligned[0].info["atom_map"]))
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
    assert aligned[0].info["formed_bonds"] == []
    assert aligned[0].info["broken_bonds"] == []


@pytest.mark.parametrize(
    ("r_smi", "p_smi", "mobile", "n_f", "n_b", "formed", "broken", "extra"),
    [
        ("C=O.O", "OC(O)", 0, 1, 0, {frozenset({"C", "O"})}, set(), {"forbid_ch": True}),
        ("OC(O)", "C=O.O", 1, 0, 1, set(), {frozenset({"C", "O"})}, {"forbid_ch": True}),
        ("C1CCC1", "C=C.C=C", 1, 0, 2, None, {frozenset({"C"})}, {}),
        (
            "CCl.O",
            "CO.Cl",
            0,
            1,
            1,
            {frozenset({"C", "O"})},
            {frozenset({"C", "Cl"})},
            {"min_pieces": 2},
        ),
        (
            "C=COCC=C",
            "C=CCCC=O",
            0,
            1,
            1,
            {frozenset({"C"})},
            {frozenset({"C", "O"})},
            {"min_pieces": 2},
        ),
    ],
    ids=["hydration_fwd", "hydration_rev", "cyclobutane", "substitution", "claisen"],
)
def test_docked_reactions(
    r_smi: str,
    p_smi: str,
    mobile: int,
    n_f: int,
    n_b: int,
    formed: set[frozenset[str]] | None,
    broken: set[frozenset[str]] | None,
    extra: dict[str, object],
) -> None:
    _assert_docked(
        r_smi,
        p_smi,
        mobile=mobile,
        n_formed=n_f,
        n_broken=n_b,
        formed_elems=formed,
        broken_elems=broken,
        **extra,  # type: ignore[arg-type]
    )


def test_rigid_copy_preserves_pairwise_distances() -> None:
    reactant = _smiles_copy("CCO")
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
    assert np.allclose(pairwise_distances(aligned[0].positions), pairwise_distances(before_r))
    assert np.allclose(pairwise_distances(aligned[1].positions), pairwise_distances(before_p))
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

    same = Atoms(
        "CCOHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.10, 1.25, 0.0],
            [-0.5, 0.9, 0.0],
            [-0.5, -0.5, 0.8],
            [2.9, 1.25, 0.4],
        ],
    )
    same.info["bonds"] = [[0, 1], [1, 2], [0, 3], [0, 4], [2, 5]]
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


def test_align_endpoints_file_identity_charge_and_three_structures() -> None:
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

    # Index-aligned SMILES copy keeps identity map.
    eth = _smiles_copy("CCO")
    eth_p = eth.copy()
    eth_p.positions = eth_p.positions + np.array([0.01, 0.0, 0.0])
    assert list(align_endpoints([eth, eth_p])[1].info["endpoint_map"]) == list(range(len(eth)))

    # File-loaded reactant + SMILES product docks the product.
    eth_file = _smiles_copy("CCO")
    eth_file.info.pop("embedder", None)
    eth_file.set_positions(eth_file.get_positions() + np.array([12.0, -5.0, 3.0]))
    eth_file_before = eth_file.get_positions().copy()
    al_mix = align_endpoints([eth_file, _smiles_copy("OCC")])
    assert np.allclose(al_mix[0].get_positions(), eth_file_before)
    assert (
        np.linalg.norm(al_mix[1].get_positions().mean(axis=0) - eth_file_before.mean(axis=0)) < 1.0
    )

    # Charge conflict raises; 3-structure alignment reconciles charge/spin in one pass.
    r_c, p_c = _water(), _water()
    r_c.charge, p_c.charge = 0, 1
    r_c.info["charge"], p_c.info["charge"] = 0, 1
    with pytest.raises(ValueError, match="Inconsistent explicit charges"):
        align_endpoints([r_c, p_c])

    r3 = Geometry(
        atoms=["O", "H", "H"], positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    )
    mid3, p3 = _water(), _water(charge=1, spin=2)
    aligned3 = align_endpoints([r3, mid3, p3])
    assert len(aligned3) == 3 and isinstance(aligned3[0], Geometry)
    assert (aligned3[0].charge, aligned3[0].mult) == (1, 2)
    assert all((int(a.info["charge"]), int(a.info["spin"])) == (1, 2) for a in aligned3)
    with pytest.raises(ValueError, match="Inconsistent explicit charges"):
        align_endpoints([r3, p3, _water(charge=-1)])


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


def test_complex_assembly_charges_spins_and_bare_string_guards() -> None:
    from famex.core.explorer import Explorer
    from famex.io.reaction import load_reaction_endpoints

    complex_atoms = concatenate_fragments([_water(), _water()], charge=0, spin=1)
    assert len(complex_atoms) == 6 and complex_atoms.info.get("assembled_from_fragments") is True
    min_dist = float(
        np.linalg.norm(
            complex_atoms.positions[:3, None, :] - complex_atoms.positions[None, 3:, :], axis=2
        ).min()
    )
    assert min_dist > 1.5

    a, b = _water(), _water()
    ensure_atoms_charge_spin(a, 1, 2, overwrite=True)
    ensure_atoms_charge_spin(b, -2, 2, overwrite=True)
    with pytest.raises(ValueError, match="Cannot infer total spin multiplicity"):
        concatenate_fragments([a, b])
    explicit_spin = concatenate_fragments([a, b], spin=3)
    assert (int(explicit_spin.info["charge"]), int(explicit_spin.info["spin"])) == (-1, 3)
    overridden = concatenate_fragments([a, b], charge=0, spin=1)
    assert (int(overridden.info["charge"]), int(overridden.info["spin"])) == (0, 1)

    s1, s2 = _water(), _water()
    ensure_atoms_charge_spin(s1, 1, 1, overwrite=True)
    ensure_atoms_charge_spin(s2, -1, 1, overwrite=True)
    singlet_sum = concatenate_fragments([s1, s2])
    assert (int(singlet_sum.info["charge"]), int(singlet_sum.info["spin"])) == (0, 1)

    # SMILES fragments sum formal charges and never infer spin; single keeps charge unless overridden.
    for frags, expected_q in (
        (["[NH4+]", "[Cl-]"], 0),
        (["[NH4+]", "[NH4+]"], 2),
        (["[CH3]", "[OH]"], 0),
    ):
        cplx = load_complex(frags)
        assert int(cplx.info["charge"]) == expected_q and "spin" not in cplx.info
    assert int(load_complex(["[NH4+]"], charge=0, spin=1).info["charge"]) == 1
    assert (
        int(load_complex(["[NH4+]"], charge=0, spin=1, overwrite_charge=True).info["charge"]) == 0
    )

    with pytest.raises(TypeError, match="not a bare string"):
        load_complex("CCO")
    with pytest.raises(TypeError, match="not a bare string"):
        load_reaction_endpoints("CCO", "OCC")

    exp = Explorer.from_reaction("[CH3+].O>>C[OH2+]", backend="mock", target="path", strategy="neb")
    assert exp.atoms_list[0].info["charge"] == 1 and exp.atoms_list[1].info["charge"] == 1


@pytest.mark.parametrize(
    "args",
    [
        [
            "ts",
            "--strategy",
            "interpolate",
            "--dry-run",
            "--backend",
            "aimnet2",
            "C=O.O",
            "--product",
            "OC(O)",
        ],
        ["path", "--strategy", "interpolate", "--dry-run", "--backend", "mock", "[CH3].[OH]>>CO"],
        ["ts", "--strategy", "interpolate", "--dry-run", "--backend", "aimnet2", "OC(O)>>C=O.O"],
    ],
)
def test_cli_reaction_dry_run(args: list[str]) -> None:
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "Dry-run analysis" in result.output


def test_bond_perception_vdw_gap_dock_centroid_and_smiles_guards() -> None:
    import errno
    from unittest.mock import patch

    from famex.io.reaction import fragment_vdw_gap, load_structure_or_smiles, perceive_bonds
    from famex.io.reaction_align import dock_fragments, required_shift_along_direction
    from famex.io.reaction_mapping import (
        _aligned_product_positions_per_component,
        hydrogen_counts,
    )
    from famex.io.reaction_smiles import (
        forbid_multi_arg_reaction_smiles,
        forbid_reaction_smiles_single_loader,
        split_reaction_smiles,
    )

    bonds = get_bonds(_water())
    assert (0, 1) in bonds and (0, 2) in bonds
    assert hydrogen_counts(["H", "H"], [(0, 1)]) == [0, 0]
    assert hydrogen_counts(["C", "H", "H"], [(0, 1), (1, 2)]) == [1, 0, 0]
    assert perceive_bonds(Atoms("XH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])) == []

    periodic = Atoms(
        "H2", positions=[[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]], cell=[10.0, 10.0, 10.0], pbc=True
    )
    non_periodic = Atoms(
        "H2", positions=[[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]], cell=[10.0, 10.0, 10.0], pbc=False
    )
    with pytest.raises(ValueError, match="non-periodic"):
        perceive_bonds(periodic)
    assert perceive_bonds(non_periodic) == []

    cc_gap = fragment_vdw_gap([6], [6])
    assert cc_gap == pytest.approx(2.72, abs=1e-6) and fragment_vdw_gap([53], [53]) > cc_gap
    assert fragment_vdw_gap([0], [0]) == pytest.approx(2.4, abs=1e-6)

    ref, mobile = _water(), _water()
    ref.set_positions(ref.get_positions() + np.array([10.0, 20.0, 30.0]))
    mobile.set_positions(mobile.get_positions() @ _proper_rotation(4).T)
    docked = dock_fragments(mobile, ref)
    np.testing.assert_allclose(
        docked.get_positions().mean(axis=0), ref.get_positions().mean(axis=0), atol=1e-10
    )

    # Trailing guest clearance along direction.
    anchor_pos, guest_pos = np.array([[0.0, 0.0, 0.0]]), np.array([[-0.3, 0.0, 0.0]])
    shift = required_shift_along_direction(
        anchor_pos, [0], guest_pos, [1], np.array([1.0, 0.0, 0.0]), np.array([0.75, 0.75]), set()
    )
    assert float(
        np.linalg.norm(guest_pos[0] + shift * np.array([1.0, 0.0, 0.0]) - anchor_pos[0])
    ) >= (2.025 - 1e-6)

    # Rodrigues roll filters product hydrogens symmetrically.
    r_pos = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-0.5, 0.9, 0.0], [4.0, 0.0, 0.0]])
    p_pos = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-0.5, 0.0, 0.9], [-0.5, -1.4, 0.0]])
    aligned_p = _aligned_product_positions_per_component(
        mapping=[0, 1, 2, 3],
        r_symbols=["C", "C", "H", "O"],
        p_symbols=["C", "C", "H", "O"],
        r_bonds=[(0, 1), (0, 2)],
        p_bonds=[(0, 1), (0, 2), (0, 3)],
        r_pos=r_pos,
        p_pos=p_pos,
    )
    assert aligned_p[2, 1] > 0.7 and abs(aligned_p[2, 2]) < 0.3

    # Long SMILES ENAMETOOLONG falls back to SMILES embedding; non-suppressed EACCES raises ValueError.
    with (
        patch(
            "famex.utils.path_security.Path.is_file",
            side_effect=OSError(errno.ENAMETOOLONG, "too long"),
        ),
        patch("famex.embed.api.smiles_to_atoms", return_value=h2_atoms()) as mock_smiles,
    ):
        assert len(load_structure_or_smiles("C" * 300)) == 2
    mock_smiles.assert_called_once()
    with (
        patch(
            "famex.utils.path_security.Path.is_file",
            side_effect=OSError(errno.EACCES, "denied"),
        ),
        pytest.raises(ValueError, match="Cannot read"),
    ):
        load_structure_or_smiles("denied.xyz")

    # Reaction SMILES helpers & dative arrow handling.
    forbid_multi_arg_reaction_smiles(("C", "O"))
    with pytest.raises(ValueError, match="single string"):
        forbid_multi_arg_reaction_smiles(("C>>O", "extra"))
    forbid_reaction_smiles_single_loader("CCO")
    with pytest.raises(ValueError, match="reaction SMILES"):
        forbid_reaction_smiles_single_loader("C>>O")
    assert split_reaction_smiles("[NH3]->[BH3]") is None
    assert split_reaction_smiles("[NH3]->[BH3]>>N#B") == ("[NH3]->[BH3]", "N#B")
    assert split_reaction_smiles("[NH3].[BH3]>>[NH3]->[BH3]") == ("[NH3].[BH3]", "[NH3]->[BH3]")
    with pytest.raises(ValueError, match="agent/reagent syntax"):
        split_reaction_smiles("A>B>C")
    with pytest.raises(ValueError, match="exactly one '>>'"):
        split_reaction_smiles("A>B>>C")


def test_solve_mapping_h_shift_tautomerization_not_blocked_by_hcount() -> None:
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
    p.info["bonds"] = [[0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]
    mapping = solve_mapping(r, p)
    assert mapping[0] == 0 and mapping[1] == 1 and mapping[2] == 2


def test_permute_atoms_and_cli_default_charge_override(tmp_path) -> None:
    from famex.io.xyz_io import read_xyz_with_metadata, write_xyz_with_metadata

    atoms = Atoms("OH", positions=[[0, 0, 0], [1.0, 0, 0]])
    atoms.info["atom_map"] = [10, 20]
    assert permute_atoms(atoms, [1, 0]).info["atom_map"] == [20, 10]

    r_xyz = tmp_path / "r.xyz"
    a = Atoms("He", positions=[[0.0, 0.0, 0.0]])
    a.info = {"charge": 1, "spin": 2}
    write_xyz_with_metadata(a, str(r_xyz))
    runner = CliRunner()
    res_implicit = runner.invoke(
        main, ["minima", str(r_xyz), "--backend", "mock", "--no-symmetry", "--steps", "1"]
    )
    assert res_implicit.exit_code == 0, res_implicit.output
    out_implicit = read_xyz_with_metadata(str(r_xyz.with_suffix(".minima.xyz")))
    assert not isinstance(out_implicit, list) and out_implicit.info["charge"] == 1

    res_explicit = runner.invoke(
        main,
        [
            "minima",
            str(r_xyz),
            "--backend",
            "mock",
            "--no-symmetry",
            "--steps",
            "1",
            "--default-charge",
            "0",
            "--default-spin",
            "1",
        ],
    )
    assert res_explicit.exit_code == 0, res_explicit.output
    out_explicit = read_xyz_with_metadata(str(r_xyz.with_suffix(".minima.xyz")))
    assert not isinstance(out_explicit, list) and out_explicit.info["charge"] == 0


def test_pre_indexed_degenerate_sn2_preserves_identity_order_by_default() -> None:
    """Non-dockable 3D Cl- + CH3Cl -> ClCH3 + Cl- keeps identity map unless remap=True."""
    reactant = Atoms(
        ["Cl", "C", "Cl", "H", "H", "H"],
        positions=[
            [-3.20, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.78, 0.0, 0.0],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.515, 0.892],
            [-0.36, -0.515, -0.892],
        ],
    )
    reactant.info = {"charge": -1, "spin": 1}

    product = Atoms(
        ["Cl", "C", "Cl", "H", "H", "H"],
        positions=[
            [-1.78, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [3.20, 0.0, 0.0],
            [0.36, 1.03, 0.0],
            [0.36, -0.515, 0.892],
            [0.36, -0.515, -0.892],
        ],
    )
    product.info = {"charge": -1, "spin": 1}

    r_default, p_default = align_endpoints([reactant, product])
    assert p_default.info["endpoint_map"] == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(p_default.get_positions(), product.get_positions())
    assert r_default.info["formed_bonds"] == [[0, 1]]
    assert r_default.info["broken_bonds"] == [[1, 2]]

    # When remap=True is explicitly requested, graph solver finds the 0-bond-change Cl swap
    _r_remap, p_remap = align_endpoints([reactant, product], remap=True)
    assert p_remap.info["endpoint_map"][0] == 2
    assert p_remap.info["endpoint_map"][2] == 0


def test_substitution_reaction_keeps_molecules_rigid_and_separated() -> None:
    from famex.io.reaction_align import dock_fragments

    reactant = Atoms(
        ["Cl", "H", "Br"],
        positions=[[8.0, 2.0, -3.0], [0.0, 0.0, 0.0], [1.42, 0.0, 0.0]],
    )
    reactant.info["bonds"] = np.array([[1, 2]], dtype=np.int64)
    reactant.info["assembled_from_fragments"] = True

    product = Atoms(
        ["Cl", "H", "Br"],
        positions=[[0.0, 0.0, 0.0], [1.28, 0.0, 0.0], [3.5, 0.0, 0.0]],
    )
    product.info["bonds"] = np.array([[0, 1]], dtype=np.int64)
    product.info["assembled_from_fragments"] = True

    r_aligned, p_aligned = align_endpoints([reactant, product])
    assert r_aligned.get_distance(1, 2) == pytest.approx(1.42, abs=1e-6)
    assert p_aligned.get_distance(0, 1) == pytest.approx(1.28, abs=1e-6)
    # Cl(0) is docked from ~8.8 Å into a tight pre-reactive contact with H(1).
    assert 1.8 <= r_aligned.get_distance(0, 1) <= 3.0

    # Docking a far-apart product onto the aligned reactant pulls Br(2) into a tight contact too.
    far_product = product.copy()
    far_product.positions[2] = [-7.0, 4.0, 1.0]
    p_docked = dock_fragments(far_product, r_aligned)
    assert p_docked.get_distance(0, 1) == pytest.approx(1.28, abs=1e-6)
    assert 1.8 <= p_docked.get_distance(1, 2) <= 3.0


class TestMultiFragmentDockingAndAlignEndpoints:
    """Pure-ASE tests for multi-fragment rigid docking and endpoint alignment (no pysmiles needed)."""

    def test_dock_fragments_bimolecular_reactive_and_spectator_clearance(self) -> None:
        from famex.io.reaction_align import (
            align_endpoints,
            dock_fragments,
            required_shift_along_direction,
        )

        # Reference product: bonded C-C-O-H chain + spectator He (6 atoms, 1 reactive + 1 spectator)
        ref = Atoms(
            "CCOHHH",
            positions=[
                [0.0, 0.0, 0.0],  # C0
                [1.50, 0.0, 0.0],  # C1
                [2.90, 0.0, 0.0],  # O2 (bonded to C1 in product)
                [3.40, 0.80, 0.0],  # H3 (on O2)
                [-0.50, 0.90, 0.0],  # H4 (on C0)
                [0.0, 3.50, 0.0],  # H5 (spectator far away)
            ],
        )
        ref.info["bonds"] = [[0, 1], [1, 2], [2, 3], [0, 4]]

        # Mobile reactant: C0-C1-H4 fragment, O2-H3 fragment (unbonded to C1, overlapping), H5 spectator
        mobile = Atoms(
            "CCOHHH",
            positions=[
                [10.0, 5.0, 0.0],
                [11.50, 5.0, 0.0],
                [
                    10.0,
                    5.0,
                    0.0,
                ],  # deliberately placed right on top of C0 to force steric clearance!
                [10.50, 5.80, 0.0],
                [9.50, 5.90, 0.0],
                [10.0, 5.0, 0.0],  # spectator also overlapping C0!
            ],
        )
        mobile.info["bonds"] = [[0, 1], [0, 4], [2, 3]]
        mobile.info["embedder"] = "test"

        docked = dock_fragments(mobile, ref)
        # Centroid matches reference
        np.testing.assert_allclose(
            docked.positions.mean(axis=0), ref.positions.mean(axis=0), atol=1e-10
        )
        # Intramolecular bond lengths preserved rigidly
        assert docked.get_distance(0, 1) == pytest.approx(1.50, abs=1e-10)
        assert docked.get_distance(2, 3) == pytest.approx(mobile.get_distance(2, 3), abs=1e-10)
        # Inter-fragment steric clashes resolved (all inter-fragment distances >= 1.45 Å)
        for i in (0, 1, 4):
            for j in (2, 3, 5):
                assert docked.get_distance(i, j) >= 1.45 - 1e-9

        # Single-atom & zero-atom / mismatch / periodic guards
        assert len(dock_fragments(Atoms(), Atoms())) == 0
        with pytest.raises(ValueError, match="index-matched"):
            dock_fragments(Atoms("H"), Atoms("HH"))
        periodic = h2_atoms()
        periodic.set_cell([10, 10, 10])
        periodic.set_pbc(True)
        with pytest.raises(ValueError, match="non-periodic"):
            dock_fragments(periodic, h2_atoms())
        with pytest.raises(ValueError, match="non-periodic"):
            align_endpoints([periodic, h2_atoms()])

        # Edge cases in required_shift_along_direction
        assert (
            required_shift_along_direction(
                np.zeros((1, 3)), [0], np.zeros((1, 3)), [1], np.zeros(3), np.ones(2), set()
            )
            == 0.0
        )

        # align_endpoints with len < 2 and 3 dockable structures
        assert len(align_endpoints([ref])) == 1
        mid = mobile.copy()
        aligned3 = align_endpoints([mobile, mid, ref])
        assert len(aligned3) == 3
        assert aligned3[0].info["formed_bonds"] == [[1, 2]]
        assert aligned3[0].info["broken_bonds"] == []

    def test_dock_fragments_1_and_2_heavy_atom_cores(self) -> None:
        from famex.io.reaction_align import dock_fragments

        # 1-heavy-atom core: O-H + H (water formation)
        ref = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
        ref.info["bonds"] = [[0, 1], [0, 2]]
        mob = Atoms("OHH", positions=[[5.0, 5.0, 0.0], [5.0, 5.96, 0.0], [8.0, 8.0, 0.0]])
        mob.info["bonds"] = [[0, 1]]
        docked = dock_fragments(mob, ref)
        assert docked.get_distance(0, 1) == pytest.approx(0.96, abs=1e-10)
        assert docked.get_distance(0, 2) >= 1.65 - 1e-9


def test_reaction_mapping_helpers_and_atom_map_edge_cases() -> None:
    """Direct tests for conserved_bonds, bond_changes, assign_hydrogens, and mapping_from_atom_maps."""
    from famex.io.reaction_mapping import (
        assign_hydrogens,
        bond_changes,
        check_same_formula,
        conserved_bonds,
        mapping_from_atom_maps,
    )

    check_same_formula(["C", "H", "H"], ["H", "C", "H"])
    with pytest.raises(ValueError, match="formula"):
        check_same_formula(["C", "H"], ["O", "H"])

    # Reactant-to-product index mapping
    r_bonds = [(0, 1), (1, 2)]
    p_bonds = [(0, 1), (1, 2)]
    mapping = [1, 0, 2]
    assert conserved_bonds(mapping, r_bonds, set(p_bonds)) == 1
    formed, broken = bond_changes(mapping, r_bonds, p_bonds)
    assert formed == [(0, 2)] and broken == [(1, 2)]
    for bad_map in ([-1, 0, 1], [0, 0, 2], [0, 1, 5], [True, 0, 2]):
        with pytest.raises(ValueError, match="mapping"):
            bond_changes(bad_map, r_bonds, p_bonds)

    # mapping_from_atom_maps: complete mapping & error branches
    r_atoms = Atoms("COHH", positions=[[0, 0, 0], [1.4, 0, 0], [-0.5, 0.9, 0], [1.9, 0.9, 0]])
    p_atoms = Atoms("OCHH", positions=[[1.4, 0, 0], [0, 0, 0], [1.9, 0.9, 0], [-0.5, 0.9, 0]])
    r_b = [(0, 1), (0, 2), (1, 3)]
    p_b = [(0, 1), (0, 2), (1, 3)]
    mapped = mapping_from_atom_maps(
        r_atoms, p_atoms, [1, 2, None, None], [2, 1, None, None], r_b, p_b
    )
    assert mapped == [1, 0, 3, 2]

    with pytest.raises(ValueError, match="Duplicate"):
        mapping_from_atom_maps(r_atoms, p_atoms, [1, 1, None, None], [2, 1, None, None], r_b, p_b)
    with pytest.raises(ValueError, match="differ"):
        mapping_from_atom_maps(r_atoms, p_atoms, [1, 2, None, None], [1, 3, None, None], r_b, p_b)
    with pytest.raises(ValueError, match="empty on both sides"):
        mapping_from_atom_maps(r_atoms, p_atoms, [None] * 4, [None] * 4, r_b, p_b)
    with pytest.raises(ValueError, match="maps C to O"):
        mapping_from_atom_maps(r_atoms, p_atoms, [1, 2, None, None], [1, 2, None, None], r_b, p_b)
    with pytest.raises(ValueError, match="every non-hydrogen atom"):
        mapping_from_atom_maps(
            r_atoms, p_atoms, [1, None, None, None], [None, 1, None, None], r_b, p_b
        )

    # assign_hydrogens matches hydrogens by parent heavy atom and proximity
    h_map = [1, 0, -1, -1]
    assign_hydrogens(
        h_map,
        {0, 1},
        ["C", "O", "H", "H"],
        ["O", "C", "H", "H"],
        r_b,
        p_b,
        r_atoms.positions,
        p_atoms.positions,
    )
    assert h_map == [1, 0, 3, 2]

    # Single-token open-shell SMILES forwards spin into MLIP embedding
    ch3 = load_complex(
        ["[CH3]"],
        embedder="mlip",
        spin=2,
        overwrite_spin=True,
        embed_kwargs={"backend": "mock"},
    )
    assert len(ch3) == 4 and ch3.info["spin"] == 2


def test_reaction_regressions_and_public_api_coverage(tmp_path) -> None:
    """Regressions for #7-#11, #15, #37-#40, #65, #93 across famex.io.reaction*."""
    from ase.constraints import FixAtoms

    from famex.dock.rigid_dock import dock_reaction_endpoints_mlip
    from famex.io.reaction import (
        concatenate_fragments,
        covalent_radius_for_z,
        formula,
        get_atom_map,
        load_reaction_endpoints,
        normalize_bonds,
        perceive_bonds,
        split_fragment_token,
    )
    from famex.io.reaction_align import (
        align_endpoints,
        dock_fragments,
        normalize_dock_mode,
        order_fragments_largest_first,
    )
    from famex.io.reaction_mapping import (
        adjacency_lists,
        bond_changes,
        mapping_from_atom_maps,
        subfragment_rmsd,
    )
    from famex.io.reaction_smiles import (
        forbid_reaction_smiles_with_product,
        is_reaction_smiles,
    )
    from famex.potentials.mock_potential import MockCalculator

    # #7, #8: dock_fragments checks length & element compatibility before empty early return
    with pytest.raises(ValueError, match="index-matched"):
        dock_fragments(Atoms(), Atoms("H"))
    with pytest.raises(ValueError, match="same elements|chemical|element|mismatch"):
        dock_fragments(
            Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]]),
            Atoms("NC", positions=[[0, 0, 0], [1.2, 0, 0]]),
        )

    # #9: mapping_from_atom_maps validates formula equality
    with pytest.raises(ValueError, match="formula"):
        mapping_from_atom_maps(
            Atoms("CH4", positions=np.zeros((5, 3))),
            Atoms("CH3", positions=np.zeros((4, 3))),
            [1, None, None, None, None],
            [1, None, None, None],
            [],
            [],
        )

    # #10, #93: concatenate_fragments offsets constraints, preserves matching info, warns on conflicts
    f1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    f1.set_constraint(FixAtoms(indices=[0]))
    f1.info["bonds"] = [[1, 0], [0, 1]]
    f1.info["shared_meta"] = "keep"
    f1.info["tag"] = "A"
    f1.info["pubchem_cid"] = 783
    f1.info["potential_energy"] = -1.5
    f2 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    f2.set_constraint(FixAtoms(indices=[1]))
    f2.info["shared_meta"] = "keep"
    f2.info["tag"] = "B"
    f2.info["pubchem_cid"] = 783
    f2.info["potential_energy"] = -1.5
    combined = concatenate_fragments([f1, f2])
    frozen = sorted(int(i) for c in combined.constraints for i in c.get_indices())
    assert frozen == [0, 3]
    assert combined.info["shared_meta"] == "keep"
    assert "tag" not in combined.info
    assert "pubchem_cid" not in combined.info
    assert "potential_energy" not in combined.info
    single = concatenate_fragments([f1])
    assert single.info["bonds"] == [[0, 1]]

    # #11: non-finite positions raise ValueError instead of returning no bonds
    nan_atoms = Atoms("C2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        perceive_bonds(nan_atoms)

    # #15: dock_mode="mlip" without calculator raises ValueError
    h2a, h2b = h2_atoms(0.74), h2_atoms(1.2)
    with pytest.raises(ValueError, match="calculator"):
        align_endpoints([h2a, h2b], dock_mode="mlip", calculator=None)

    # #37: subfragment_rmsd returns NaN on empty input
    assert np.isnan(subfragment_rmsd([], [], [], np.zeros((0, 3)), np.zeros((0, 3))))

    # #38: normalize_bonds rejects flat int list with ValueError (not TypeError)
    with pytest.raises(ValueError, match="pair of atom indices"):
        normalize_bonds([0, 1])  # type: ignore[arg-type]
    assert normalize_bonds([(1, 0), (0, 1)]) == [(0, 1)]

    # #39: order_fragments_largest_first rejects empty component
    with pytest.raises(ValueError, match="non-empty"):
        order_fragments_largest_first(["C"], [[], [0]])
    assert order_fragments_largest_first(["C", "C", "O"], [[2], [0, 1]]) == [[0, 1], [2]]

    # #40: get_atom_map rejects 0 and negative values (unmapped must be None)
    a_map = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    a_map.info["atom_map"] = [None, 2]
    assert get_atom_map(a_map) == [None, 2]
    for bad_map in ([0, 2], [-1, 2]):
        a_map.info["atom_map"] = bad_map
        with pytest.raises(ValueError, match="Invalid atom-map"):
            get_atom_map(a_map)

    # #93: bond_changes bounds-checks bond indices
    with pytest.raises(ValueError, match="outside 0..1"):
        bond_changes([0, 1], [(0, 5)], [])

    # #65: direct coverage of untested public IO helpers
    assert split_fragment_token("a.xyz::b.xyz") == ["a.xyz", "b.xyz"]
    assert split_fragment_token("O.C") == ["O.C"]
    with pytest.raises(ValueError, match="Empty fragment"):
        split_fragment_token("a.xyz::")
    assert formula(["H", "O", "H"]) == "H2O"
    assert covalent_radius_for_z(6) > 0.5
    assert adjacency_lists(3, [(0, 1), (1, 2)]) == [[1], [0, 2], [1]]
    assert is_reaction_smiles("O>>O") is True and is_reaction_smiles("O") is False
    forbid_reaction_smiles_with_product(has_reaction_smiles=False, product_tokens=["O"])
    with pytest.raises(ValueError, match="Do not combine"):
        forbid_reaction_smiles_with_product(has_reaction_smiles=True, product_tokens=["O"])
    assert normalize_dock_mode("MLIP") == "mlip"
    with pytest.raises(ValueError, match="Unknown dock_mode"):
        normalize_dock_mode("bogus")

    # dock_reaction_endpoints_mlip with 3 endpoints and stats_out
    stats: dict[str, int] = {}
    docked3 = dock_reaction_endpoints_mlip(
        [h2a.copy(), h2_atoms(0.95), h2b.copy()],
        calculator=MockCalculator(),
        stats_out=stats,
    )
    assert len(docked3) == 3 and "n_opt_steps" in stats

    # load_reaction_endpoints return values
    r_xyz, p_xyz = tmp_path / "r.xyz", tmp_path / "p.xyz"
    h2a.write(str(r_xyz))
    h2b.write(str(p_xyz))
    ep_r, ep_p = load_reaction_endpoints([str(r_xyz)], [str(p_xyz)])
    assert len(ep_r) == 2 and len(ep_p) == 2

"""Tests for multi-fragment assembly, atom mapping, and 3D endpoint alignment."""

from __future__ import annotations

import errno
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from click.testing import CliRunner

from famex.cli import main
from famex.cli.cli_helpers import load_path_structures
from famex.core.charge_spin import set_explicit_charge_spin
from famex.io.geometry import Geometry
from famex.io.reaction import (
    concatenate_fragments,
    covalent_radius_for_z,
    formula,
    fragment_vdw_gap,
    get_atom_map,
    get_bonds,
    load_complex,
    load_reaction_endpoints,
    load_structure_or_smiles,
    normalize_bonds,
    perceive_bonds,
    split_fragment_token,
)
from famex.io.reaction_align import align_endpoints
from famex.io.reaction_mapping import (
    _aligned_product_positions_per_component,
    adjacency_lists,
    assign_hydrogens,
    bond_changes,
    check_same_formula,
    conserved_bonds,
    conserved_components,
    hydrogen_counts,
    mapping_from_atom_maps,
    permute_atoms,
    solve_mapping,
    subfragment_rmsd,
)
from famex.utils.kabsch import kabsch_rmsd
from tests.helpers import h2_atoms, pairwise_distances, random_proper_rotation, water_simple_atoms


def _water(**info: object) -> Atoms:
    atoms = water_simple_atoms()
    atoms.info.update(info)
    return atoms


def _proper_rotation(seed: int) -> np.ndarray:
    return random_proper_rotation(np.random.default_rng(seed))


def test_explicit_atom_map_preserves_hydroxyl_after_rotation() -> None:
    reactant = Atoms(
        "COHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.43, 0.0, 0.0],
            [-0.4, 1.0, 0.0],
            [-0.4, -0.5, 0.87],
            [-0.4, -0.5, -0.87],
            [1.8, 0.9, 0.0],
        ],
    )
    reactant.info["bonds"] = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5]]
    reactant.info["atom_map"] = [1, 2, None, None, None, None]

    # Permute product atoms and rotate/translate rigidly.
    perm = [1, 0, 5, 2, 3, 4]
    product = permute_atoms(reactant, perm)
    product.set_positions(
        product.get_positions() @ _proper_rotation(2).T + np.array([5.0, -3.0, 2.0])
    )

    aligned = align_endpoints([reactant, product])
    assert aligned[0].info["atom_map"] == aligned[1].info["atom_map"]
    assert {1, 2}.issubset(set(aligned[0].info["atom_map"]))
    symbols = list(aligned[0].get_chemical_symbols())
    o_idx, c_idx = symbols.index("O"), symbols.index("C")
    h_on_o = lambda bonds: [  # noqa: E731
        j if i == o_idx else i
        for i, j in bonds
        if o_idx in (i, j) and (i if j == o_idx else j) != c_idx
    ]
    r_h = h_on_o(set(get_bonds(aligned[0])))
    assert r_h == h_on_o(set(get_bonds(aligned[1])))
    assert len(r_h) == 1
    assert symbols[r_h[0]] == "H"
    assert aligned[0].info["formed_bonds"] == []
    assert aligned[0].info["broken_bonds"] == []


def test_rigid_copy_preserves_pairwise_distances() -> None:
    reactant = _water(bonds=[[0, 1], [0, 2]])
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
            [0, 0, 0],
            [1.5, 0, 0],
            [-0.3, 0.9, 0],
            [-0.3, -0.5, 0.8],
            [1.8, 0.9, 0],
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
            [0, 0, 0],
            [1.52, 0, 0],
            [2.1, 1.25, 0],
            [-0.5, 0.9, 0],
            [-0.5, -0.5, 0.8],
            [2.9, 1.25, 0.4],
        ],
    )
    same.info["bonds"] = [[0, 1], [1, 2], [0, 3], [0, 4], [2, 5]]
    other = same.copy()
    other.set_positions(other.get_positions() @ _proper_rotation(3).T + np.array([1.0, 2.0, -0.5]))
    heavy = [i for i, s in enumerate(same.get_chemical_symbols()) if s != "H"]
    assert (
        abs(
            subfragment_rmsd(
                list(range(len(same))),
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


def test_align_endpoints_identity_charge_and_three_structures() -> None:
    reactant = _water(bonds=[[0, 1], [0, 2]])
    product = reactant.copy()
    product.set_positions(product.get_positions() + np.array([1.0, 0.0, 0.0]))
    before_r, before_p = reactant.get_positions().copy(), product.get_positions().copy()
    aligned = align_endpoints([reactant, product])
    assert list(aligned[1].info["endpoint_map"]) == list(range(len(reactant)))
    assert np.allclose(aligned[0].get_positions(), before_r)
    assert np.allclose(aligned[1].get_positions(), before_p)
    assert len(align_endpoints([reactant])) == 1

    # Periodic atoms rejected.
    periodic = h2_atoms()
    periodic.set_cell([10, 10, 10])
    periodic.set_pbc(True)
    with pytest.raises(ValueError, match="non-periodic"):
        align_endpoints([periodic, h2_atoms()])

    # Charge conflict raises; 3-structure alignment reconciles charge/spin in one pass.
    r_c, p_c = _water(), _water()
    r_c.info["charge"], p_c.info["charge"] = 0, 1
    with pytest.raises(ValueError, match="Inconsistent explicit charges"):
        align_endpoints([r_c, p_c])

    r3 = Geometry(
        atoms=["O", "H", "H"], positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    )
    mid3, p3 = _water(), _water(charge=1, spin=2)
    aligned3 = align_endpoints([r3, mid3, p3])
    assert len(aligned3) == 3
    assert isinstance(aligned3[0], Geometry)
    assert (aligned3[0].charge, aligned3[0].mult) == (1, 2)
    assert all((int(a.info["charge"]), int(a.info["spin"])) == (1, 2) for a in aligned3)
    with pytest.raises(ValueError, match="Inconsistent explicit charges"):
        align_endpoints([r3, p3, _water(charge=-1)])


def test_three_path_frames_are_not_remapped(tmp_path) -> None:
    paths = []
    for shift in (0.0, 1.0, 2.0):
        path = tmp_path / f"frame_{shift}.xyz"
        frame = _water()
        frame.positions[:, 0] += shift
        ase_write(str(path), frame)
        paths.append(path)
    loaded = load_path_structures(tuple(str(p) for p in paths))
    assert len(loaded) == 3
    for path, atoms in zip(paths, loaded, strict=True):
        expected = ase_read(str(path))
        assert isinstance(expected, Atoms)
        assert np.allclose(atoms.get_positions(), expected.get_positions())


def test_complex_assembly_charges_spins_and_bare_string_guards() -> None:
    from famex.core.explorer import Explorer

    complex_atoms = concatenate_fragments([_water(), _water()], charge=0, spin=1)
    assert len(complex_atoms) == 6
    assert complex_atoms.info.get("assembled_from_fragments") is True
    min_dist = float(
        np.linalg.norm(
            complex_atoms.positions[:3, None, :] - complex_atoms.positions[None, 3:, :], axis=2
        ).min()
    )
    assert min_dist > 1.5

    a, b = _water(), _water()
    set_explicit_charge_spin(a, charge=1, spin=2)
    set_explicit_charge_spin(b, charge=-2, spin=2)
    with pytest.raises(ValueError, match="Cannot infer total spin multiplicity"):
        concatenate_fragments([a, b])
    explicit_spin = concatenate_fragments([a, b], spin=3)
    assert (int(explicit_spin.info["charge"]), int(explicit_spin.info["spin"])) == (-1, 3)
    overridden = concatenate_fragments([a, b], charge=0, spin=1)
    assert (int(overridden.info["charge"]), int(overridden.info["spin"])) == (0, 1)

    s1, s2 = _water(), _water()
    set_explicit_charge_spin(s1, charge=1, spin=1)
    set_explicit_charge_spin(s2, charge=-1, spin=1)
    singlet_sum = concatenate_fragments([s1, s2])
    assert (int(singlet_sum.info["charge"]), int(singlet_sum.info["spin"])) == (0, 1)

    # SMILES fragments sum formal charges and never infer spin; single keeps charge unless overridden.
    mock_kw = {"backend": "mock"}
    for frags, expected_q, kw in (
        (["[NH4+]", "[Cl-]"], 0, mock_kw),
        (["[NH4+]", "[NH4+]"], 2, mock_kw),
        (["[CH3]", "[OH]"], 0, {"dry_run": True}),
    ):
        cplx = load_complex(frags, embed_kwargs=kw)
        assert int(cplx.info["charge"]) == expected_q
        assert "spin" not in cplx.info
    assert int(load_complex(["[NH4+]"], charge=0, spin=1, embed_kwargs=mock_kw).info["charge"]) == 1
    assert (
        int(
            load_complex(
                ["[NH4+]"], charge=0, spin=1, overwrite_charge=True, embed_kwargs=mock_kw
            ).info["charge"]
        )
        == 0
    )

    with pytest.raises(TypeError, match="not a bare string"):
        load_complex("CCO")
    with pytest.raises(TypeError, match="not a bare string"):
        load_reaction_endpoints("CCO", "OCC")

    # Explorer.from_reaction preserves explicit input charges instead of overwriting with defaults.
    exp = Explorer.from_reaction(
        ["[CH3+]", "O"], ["C[OH2+]"], backend="mock", target="path", strategy="neb"
    )
    assert exp.atoms_list[0].info["charge"] == 1
    assert exp.atoms_list[1].info["charge"] == 1


def test_bond_perception_vdw_gap_and_smiles_guards() -> None:
    bonds = get_bonds(_water())
    assert (0, 1) in bonds
    assert (0, 2) in bonds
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
    assert cc_gap == pytest.approx(2.72, abs=1e-6)
    assert fragment_vdw_gap([53], [53]) > cc_gap
    assert fragment_vdw_gap([0], [0]) == pytest.approx(2.4, abs=1e-6)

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
    assert aligned_p[2, 1] > 0.7
    assert abs(aligned_p[2, 2]) < 0.3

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

    # Reaction SMILES (R>>P) is explicitly rejected.
    with pytest.raises(ValueError, match="reaction SMILES"):
        load_structure_or_smiles("C>>O")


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
    p = r.copy()
    p.positions[5, 0] = 4.5
    p.info["bonds"] = [[0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]
    mapping = solve_mapping(r, p)
    assert mapping[:3] == [0, 1, 2]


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
    assert not isinstance(out_implicit, list)
    assert out_implicit.info["charge"] == 1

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
    assert not isinstance(out_explicit, list)
    assert out_explicit.info["charge"] == 0


def test_pre_indexed_degenerate_sn2_preserves_identity_order_by_default() -> None:
    """3D Cl- + CH3Cl -> ClCH3 + Cl- keeps identity map unless remap=True."""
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
    product = reactant.copy()
    product.positions[:, 0] = [-1.78, 0.0, 3.20, 0.36, 0.36, 0.36]

    r_default, p_default = align_endpoints([reactant, product])
    assert p_default.info["endpoint_map"] == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(p_default.get_positions(), product.get_positions())
    assert r_default.info["formed_bonds"] == [[0, 1]]
    assert r_default.info["broken_bonds"] == [[1, 2]]

    # When remap=True is explicitly requested, graph solver finds the 0-bond-change Cl swap
    _r_remap, p_remap = align_endpoints([reactant, product], remap=True)
    assert (p_remap.info["endpoint_map"][0], p_remap.info["endpoint_map"][2]) == (2, 0)


def test_reaction_mapping_helpers_and_atom_map_edge_cases() -> None:
    """Direct tests for conserved_bonds, bond_changes, assign_hydrogens, and mapping_from_atom_maps."""
    check_same_formula(["C", "H", "H"], ["H", "C", "H"])
    with pytest.raises(ValueError, match="formula"):
        check_same_formula(["C", "H"], ["O", "H"])

    # Reactant-to-product index mapping
    r_bonds = [(0, 1), (1, 2)]
    p_bonds = [(0, 1), (1, 2)]
    mapping = [1, 0, 2]
    assert conserved_bonds(mapping, r_bonds, set(p_bonds)) == 1
    formed, broken = bond_changes(mapping, r_bonds, p_bonds)
    assert formed == [(0, 2)]
    assert broken == [(1, 2)]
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
    with pytest.raises(ValueError, match="formula"):
        mapping_from_atom_maps(
            Atoms("CH4", positions=np.zeros((5, 3))),
            Atoms("CH3", positions=np.zeros((4, 3))),
            [1, None, None, None, None],
            [1, None, None, None],
            [],
            [],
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
    assert len(ch3) == 4
    assert ch3.info["spin"] == 2


def test_reaction_regressions_and_public_api_coverage(tmp_path) -> None:
    """Regressions for concatenation, endpoint alignment, bond normalization, and IO helpers."""
    f1, f2 = h2_atoms(), h2_atoms()
    f1.set_constraint(FixAtoms(indices=[0]))
    f1.info.update(
        {
            "bonds": [[1, 0], [0, 1]],
            "shared_meta": "keep",
            "tag": "A",
            "pubchem_cid": 783,
            "potential_energy": -1.5,
        }
    )
    f2.set_constraint(FixAtoms(indices=[1]))
    f2.info.update(
        {"shared_meta": "keep", "tag": "B", "pubchem_cid": 783, "potential_energy": -1.5}
    )
    combined = concatenate_fragments([f1, f2])
    assert sorted(int(i) for c in combined.constraints for i in c.get_indices()) == [0, 3]
    assert combined.info["shared_meta"] == "keep"
    assert not ({"tag", "pubchem_cid", "potential_energy"} & set(combined.info))
    assert concatenate_fragments([f1]).info["bonds"] == [[0, 1]]

    with pytest.raises(ValueError, match="non-finite"):
        perceive_bonds(Atoms("C2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]))
    assert np.isnan(subfragment_rmsd([], [], [], np.zeros((0, 3)), np.zeros((0, 3))))
    with pytest.raises(ValueError, match="pair of atom indices"):
        normalize_bonds([0, 1])  # type: ignore[arg-type]
    assert normalize_bonds([(1, 0), (0, 1)]) == [(0, 1)]

    a_map = h2_atoms()
    a_map.info["atom_map"] = [None, 2]
    assert get_atom_map(a_map) == [None, 2]
    for bad_map in ([0, 2], [-1, 2]):
        a_map.info["atom_map"] = bad_map
        with pytest.raises(ValueError, match="Invalid atom-map"):
            get_atom_map(a_map)
    with pytest.raises(ValueError, match="out of range 0..1"):
        bond_changes([0, 1], [(0, 5)], [])

    assert split_fragment_token("a.xyz::b.xyz") == ["a.xyz", "b.xyz"]
    assert split_fragment_token("O.C") == ["O.C"]
    with pytest.raises(ValueError, match="Empty fragment"):
        split_fragment_token("a.xyz::")
    assert formula(["H", "O", "H"]) == "H2O"
    assert covalent_radius_for_z(6) == pytest.approx(0.76, abs=0.05)
    assert adjacency_lists(3, [(0, 1), (1, 2)]) == [[1], [0, 2], [1]]

    h2a, h2b = h2_atoms(0.74), h2_atoms(1.2)
    r_xyz, p_xyz = tmp_path / "r.xyz", tmp_path / "p.xyz"
    h2a.write(str(r_xyz))
    h2b.write(str(p_xyz))
    ep_r, ep_p = load_reaction_endpoints([str(r_xyz)], [str(p_xyz)])
    assert len(ep_r) == 2
    assert len(ep_p) == 2


def test_three_endpoint_bond_changes_in_align_endpoints() -> None:
    """align_endpoints tags r/p with overall r->p changes and intermediate with r->mid."""
    reactant = Atoms("COS", positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [5.0, 0.0, 0.0]])
    reactant.info["bonds"] = [[0, 1]]

    mid = Atoms("COS", positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.8, 0.0]])
    mid.info["bonds"] = [[0, 1], [0, 2]]

    product = Atoms("COS", positions=[[-4.0, 0.0, 0.0], [1.4, 0.0, 0.0], [3.1, 0.0, 0.0]])
    product.info["bonds"] = [[1, 2]]

    aligned = align_endpoints([reactant, mid, product])
    assert len(aligned) == 3
    assert aligned[0].info["formed_bonds"] == [[1, 2]]
    assert aligned[0].info["broken_bonds"] == [[0, 1]]
    assert aligned[2].info["formed_bonds"] == [[1, 2]]
    assert aligned[2].info["broken_bonds"] == [[0, 1]]
    assert aligned[1].info["formed_bonds"] == [[0, 2]]
    assert aligned[1].info["broken_bonds"] == []

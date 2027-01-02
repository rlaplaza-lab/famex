from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import atomic_masses

from famex.analysis.physics_constants import DEUTERIUM_MASS_AMU, TRITIUM_MASS_AMU
from famex.io.geometry import Geometry, read_gaussian_input, read_geometry, write_geometry


class TestGeometryInitialization:
    def test_geometry_init_variants(self):
        h2_pos = [[0, 0, 0], [0.74, 0, 0]]
        h2o_pos = [[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]]
        for kwargs, expected_symbols, expected_pos, expected_cm in (
            ({"atoms": ["H", "H"], "positions": h2_pos}, ["H", "H"], h2_pos, (0, 1)),
            ({"atoms": "HH", "positions": h2_pos}, ["H", "H"], h2_pos, (0, 1)),
            ({"atoms": "He", "positions": [[0, 0, 0]]}, ["He"], [[0, 0, 0]], (0, 1)),
            ({"atoms": "H2O", "positions": h2o_pos}, ["H", "H", "O"], h2o_pos, (0, 1)),
            (
                {"atoms": ["H", "H"], "positions": h2_pos, "charge": 1, "mult": 2},
                ["H", "H"],
                h2_pos,
                (1, 2),
            ),
            ({}, [], None, (0, 1)),
        ):
            geom = Geometry(**kwargs)
            assert list(geom.get_chemical_symbols()) == expected_symbols
            assert (geom.charge, geom.mult) == expected_cm
            if expected_pos is not None:
                np.testing.assert_allclose(geom.get_positions(), expected_pos)

    def test_geometry_from_ase_atoms_override_and_missing_coords(self):
        atoms = Atoms("H2")
        atoms.info.update({"charge": 1, "spin": 3})
        inherited = Geometry(ase_atoms=atoms)
        assert (inherited.charge, inherited.mult) == (1, 3)

        overridden = Geometry(ase_atoms=atoms, charge=0, mult=1)
        assert (overridden.charge, overridden.mult) == (0, 1)
        assert overridden._charge_explicit is True
        assert overridden._mult_explicit is True

        bad_charge = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        bad_charge.info["charge"] = "abc"
        with pytest.raises(ValueError, match="Invalid charge"):
            Geometry(ase_atoms=bad_charge)
        overridden_bad = Geometry(ase_atoms=bad_charge, charge=1)
        assert overridden_bad.charge == 1
        assert overridden_bad.info["charge"] == 1

        conflict_spin = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        conflict_spin.info.update({"spin": 1, "mult": 3})
        with pytest.raises(ValueError, match="Conflicting spin"):
            Geometry(ase_atoms=conflict_spin)

        with pytest.raises(ValueError, match="Must provide 'positions'"):
            Geometry(atoms=["H", "H"])

        # info dict charge/spin syncs attributes when charge/mult kwargs are omitted.
        from_info = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [0.74, 0, 0]],
            info={"charge": -1, "spin": 2},
        )
        assert (from_info.charge, from_info.mult) == (-1, 2)
        assert from_info._charge_explicit is True
        assert from_info._mult_explicit is True

    def test_geometry_hydrogen_isotopes_dysprosium_and_explicit_masses(self):
        pos3 = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
        pos5 = [[float(i), 0.0, 0.0] for i in range(5)]

        d2o = Geometry("D2O", positions=pos3)
        assert list(d2o.get_chemical_symbols()) == ["H", "H", "O"]
        np.testing.assert_allclose(
            d2o.get_masses(), [DEUTERIUM_MASS_AMU, DEUTERIUM_MASS_AMU, atomic_masses[8]]
        )

        hdo = Geometry(["D", "H", "O"], positions=pos3)
        assert list(hdo.get_chemical_symbols()) == ["H", "H", "O"]
        np.testing.assert_allclose(
            hdo.get_masses(), [DEUTERIUM_MASS_AMU, atomic_masses[1], atomic_masses[8]]
        )

        t2o = Geometry("T2O", positions=pos3)
        assert list(t2o.get_chemical_symbols()) == ["H", "H", "O"]
        np.testing.assert_allclose(
            t2o.get_masses(), [TRITIUM_MASS_AMU, TRITIUM_MASS_AMU, atomic_masses[8]]
        )

        dy2o3 = Geometry("Dy2O3", positions=pos5)
        assert list(dy2o3.get_chemical_symbols()) == ["Dy", "Dy", "O", "O", "O"]
        np.testing.assert_allclose(
            dy2o3.get_masses(),
            [
                atomic_masses[66],
                atomic_masses[66],
                atomic_masses[8],
                atomic_masses[8],
                atomic_masses[8],
            ],
        )

        custom_masses = [1.5, 2.5, 16.0]
        d2o_explicit = Geometry("D2O", positions=pos3, masses=custom_masses)
        assert list(d2o_explicit.get_chemical_symbols()) == ["H", "H", "O"]
        np.testing.assert_allclose(d2o_explicit.get_masses(), custom_masses)


class TestGeometryProperties:
    def test_energy_and_forces_properties(self):
        from unittest.mock import MagicMock

        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [1, 0, 0]])
        assert geom.energy is None
        assert geom.get_forces() is None
        geom.energy = -2.0
        assert geom.energy == -2.0

        mock_forces = np.array([[0.1, 0, 0], [-0.1, 0, 0]])
        mock_calc = MagicMock()
        mock_calc.get_potential_energy.return_value = -1.0
        mock_calc.get_forces.return_value = mock_forces
        geom.calc = mock_calc
        assert geom.energy == -1.0
        assert np.allclose(geom.get_forces(), mock_forces)
        with pytest.raises(ValueError, match="Cannot manually set energy"):
            geom.energy = -3.0

        mock_calc.get_potential_energy.side_effect = ValueError("Error")
        with pytest.raises(ValueError, match="Error"):
            _ = geom.energy

        str_repr = str(
            Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]], charge=1, mult=2)
        )
        assert all(tok in str_repr for tok in ("Geometry", "2 atoms", "charge=1", "mult=2"))


class TestGeometryMethods:
    def test_copy_preserves_state_modified_charge_mult_and_deepcopies_info(self):
        base = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        base.info.update({"charge": 0, "spin": 1, "bonds": [[0, 1]]})
        geom = Geometry(ase_atoms=base)
        geom.charge, geom.mult, geom.energy = 1, 2, -1.0
        geom.set_constraint(FixAtoms(indices=[0]))
        geom._forces = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
        geom.set_tags([1, 2])
        geom.set_momenta([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])

        copied = geom.copy()
        assert (copied.charge, copied.mult, copied.energy) == (1, 2, -1.0)
        assert np.allclose(copied.get_positions(), geom.get_positions())
        assert len(copied.constraints) == 1
        assert copied._forces is not None
        assert copied._forces is not geom._forces
        assert np.array_equal(copied.get_tags(), geom.get_tags())
        assert np.allclose(copied.get_momenta(), geom.get_momenta())

        # Mutating copy never leaks back to original or source Atoms.
        copied.charge = 2
        copied._forces[0, 0] = 9.0
        copied.info["bonds"].append([1, 0])
        assert geom.charge == 1
        assert geom._forces[0, 0] == pytest.approx(0.1)
        assert geom.info["bonds"] == [[0, 1]]
        assert base.info["bonds"] == [[0, 1]]

        # Geometry.with_positions() preserves explicit charge/mult and bond metadata.
        geom.charge, geom.mult = 2, 3
        shifted = geom.with_positions(geom.get_positions() + np.array([1.0, 0.0, 0.0]))
        assert (shifted.charge, shifted.mult) == (2, 3)
        assert shifted._charge_explicit is True
        assert shifted._mult_explicit is True
        assert shifted.info["bonds"] == [[0, 1]]

    def test_reorder_atoms(self):
        geom = Geometry(atoms=["O", "C"], positions=[[0, 0, 0], [1.2, 0, 0]], charge=0, mult=1)
        geom.info["atom_map"] = [2, 1]
        reordered = geom.reorder_atoms([1, 0])
        assert reordered.get_chemical_symbols() == ["C", "O"]
        assert reordered.info["atom_map"] == [1, 2]
        assert geom.get_chemical_symbols() == ["O", "C"]

        class _OpaqueConstraint:
            def adjust_positions(self, atoms: Atoms, _newpositions: np.ndarray) -> None:
                _ = (atoms, _newpositions)

            def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
                _ = (atoms, forces)

            def copy(self) -> _OpaqueConstraint:
                return _OpaqueConstraint()

        geom.set_constraint(_OpaqueConstraint())
        with pytest.raises(ValueError, match="Cannot remap constraint"):
            geom.reorder_atoms([1, 0])

    def test_reorder_atoms_mismatched_atom_map_and_unhandled_info_warning(
        self, caplog: pytest.LogCaptureFixture
    ):
        geom_bad_map = Geometry(
            atoms=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
        )
        geom_bad_map.info["atom_map"] = [0, 1]
        with pytest.raises(ValueError, match="atom_map must be a sequence of length 3"):
            geom_bad_map.reorder_atoms([1, 0, 2])

        geom_warn = Geometry(
            atoms=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
        )
        geom_warn.info["custom_list"] = [10, 20, 30]
        geom_warn.info["custom_arr"] = np.array([1.0, 2.0, 3.0])

        # Identity permutation should not emit a warning.
        with caplog.at_level(logging.WARNING, logger="famex.io.geometry"):
            geom_warn.reorder_atoms([0, 1, 2])
        assert caplog.records == []

        # Non-trivial permutation warns about unhandled length-n_atoms sequence/ndarray info keys.
        with caplog.at_level(logging.WARNING, logger="famex.io.geometry"):
            reordered = geom_warn.reorder_atoms([2, 0, 1])
        assert len(caplog.records) == 1
        warning_msg = caplog.records[0].getMessage()
        assert "custom_arr" in warning_msg
        assert "custom_list" in warning_msg
        assert "without reordering" in warning_msg
        assert reordered.info["custom_list"] == [10, 20, 30]


class TestReadGeometry:
    @pytest.mark.parametrize("as_str", [True, False])
    def test_read_geometry_xyz_str_and_path(self, water_molecule, tmp_path, as_str):
        test_file = tmp_path / "test.xyz"
        water_molecule.write(str(test_file))
        geom = read_geometry(str(test_file) if as_str else test_file)
        assert isinstance(geom, Geometry)
        assert list(geom.get_chemical_symbols()) == list(water_molecule.get_chemical_symbols())
        np.testing.assert_allclose(geom.get_positions(), water_molecule.get_positions(), atol=1e-6)

    def test_read_geometry_multi_frame_defaults_to_last(self, tmp_path):
        test_file = tmp_path / "multi.xyz"
        test_file.write_text(
            "2\ncharge=0 spin=1\nH 0 0 0\nH 0 0 0.74\n2\ncharge=1 spin=2\nH 0 0 0\nH 0 0 0.80\n",
            encoding="utf-8",
        )
        geom = read_geometry(test_file)
        assert isinstance(geom, Geometry)
        assert (geom.charge, geom.mult) == (1, 2)
        np.testing.assert_allclose(geom.get_positions(), [[0, 0, 0], [0, 0, 0.80]], atol=1e-6)

    def test_read_geometry_nonexistent_file(self):
        with pytest.raises(FileNotFoundError, match="nonexistent_file.xyz|No such file|not found"):
            read_geometry("nonexistent_file.xyz")

    def test_write_and_read_geometry_xyz_metadata_roundtrip(self, water_molecule, tmp_path):
        geom_in = Geometry(ase_atoms=water_molecule.copy(), charge=1, mult=2)
        out = tmp_path / "test.xyz"
        write_geometry(geom_in, out)
        loaded = read_geometry(str(out))
        assert isinstance(loaded, Geometry)
        assert (loaded.charge, loaded.mult) == (1, 2)
        assert loaded.info["charge"] == 1
        assert loaded.info["spin"] == 2
        np.testing.assert_allclose(
            loaded.get_positions(), water_molecule.get_positions(), atol=1e-6
        )


class TestWriteGeometry:
    def test_write_geometry_nested_atoms_format_xyz_and_unsafe_path(
        self, water_molecule, tmp_path: Path
    ):
        from famex.io.xyz_io import read_xyz_with_metadata

        h2 = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]], charge=0, mult=1)
        nested = tmp_path / "nested" / "out.xyz"
        write_geometry(h2, nested)
        loaded_h2 = read_geometry(nested)
        assert isinstance(loaded_h2, Geometry)
        assert list(loaded_h2.get_chemical_symbols()) == [
            "H",
            "H",
        ]
        np.testing.assert_allclose(loaded_h2.get_positions(), h2.get_positions())

        atoms = water_molecule.copy()
        atoms_out = tmp_path / "atoms.xyz"
        write_geometry(atoms, atoms_out)
        loaded_atoms = read_geometry(atoms_out)
        assert isinstance(loaded_atoms, Geometry)
        assert list(loaded_atoms.get_chemical_symbols()) == list(atoms.get_chemical_symbols())
        np.testing.assert_allclose(loaded_atoms.get_positions(), atoms.get_positions())

        geom_fmt = Geometry(ase_atoms=water_molecule.copy(), charge=-1, mult=2)
        fmt_out = tmp_path / "geom_fmt.xyz"
        write_geometry(geom_fmt, str(fmt_out), format="xyz")
        loaded_fmt = read_xyz_with_metadata(str(fmt_out))
        assert isinstance(loaded_fmt, Atoms)
        assert loaded_fmt.info["charge"] == -1
        assert loaded_fmt.info["spin"] == 2

        with pytest.raises(ValueError, match="Unsafe output path"):
            write_geometry(h2, "../unsafe.xyz")


class TestReadGaussianInput:
    @pytest.mark.parametrize(
        ("content", "exp_job", "exp_cm", "exp_len"),
        [
            (
                "# opt\n\nTitle\n\n0 1\nC 0 0 0\nH 1 0 0\nH 0 1 0\nH 0 0 1\n\n",
                "minimize",
                (0, 1),
                4,
            ),
            ("# opt=ts\n\nTitle\n\n0 1\nH 0 0 0\nH 1 0 0\n\n", "transition_state", (0, 1), 2),
            (
                "# opt\n\ntitle line is not charge\n0 1\nH 0 0 0\nH 0 0 0.74\n",
                "minimize",
                (0, 1),
                2,
            ),
            ("# opt\n\nTitle\n\n1 2\nH 0 0 0\nH 1 0 0\n\n", "minimize", (1, 2), 2),
            (
                "#p opt b3lyp/6-31g(d)\n\nReaction step title\n1 2\nstill title\n\n"
                "-1 2\n6 0.0 0.0 0.0\n1 0.0 0.0 1.09\n\n",
                "minimize",
                (-1, 2),
                2,
            ),
            (
                "#p b3lyp/6-31g(d) opt=(saddle=1)\n\nTS job\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "transition_state",
                (0, 1),
                2,
            ),
        ],
    )
    def test_read_gaussian_input_valid_variants(
        self, tmp_path: Path, content: str, exp_job: str, exp_cm: tuple[int, int], exp_len: int
    ):
        gjf = tmp_path / "job.gjf"
        gjf.write_text(content, encoding="utf-8")
        geom, job_type = read_gaussian_input(gjf)
        assert isinstance(geom, Geometry)
        assert job_type == exp_job
        assert (geom.charge, geom.mult, len(geom)) == (*exp_cm, exp_len)

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            ("Title\n\n0 1\nH 0.0 0.0 0.0\n\n", "Route section"),
            ("# opt\n\nTitle\n\n0 1\n\n", "No atomic coordinates"),
            ("# opt\n\ntitle\n\n0 1\nH 0.0 0.0 0.0\nH bad_coord 0.0\n\n", "Malformed Gaussian"),
        ],
    )
    def test_read_gaussian_input_errors(self, tmp_path: Path, content: str, match: str):
        gjf = tmp_path / "bad.gjf"
        gjf.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            read_gaussian_input(gjf)

    def test_read_gaussian_input_multiline_route_opt_ts_freeze_and_trailing_text(
        self, tmp_path: Path
    ):
        content = """#p b3lyp/6-31g(d)
opt=(ts,calcfc,noeigen)

Transition state with freeze flags

-1 2
C 0 0.0 0.0 0.0
H -1 0.0 0.0 1.09
some trailing four words

"""
        gjf = tmp_path / "ts.gjf"
        gjf.write_text(content, encoding="utf-8")

        geom, job_type = read_gaussian_input(gjf)
        assert job_type == "transition_state"
        assert (geom.charge, geom.mult) == (-1, 2)
        assert list(geom.get_chemical_symbols()) == ["C", "H"]
        assert np.allclose(geom.get_positions(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.09]])
        assert len(geom.constraints) == 1
        assert isinstance(geom.constraints[0], FixAtoms)
        assert list(geom.constraints[0].get_indices()) == [1]

    def test_structure_load_strips_whitespace_and_extra_suffixes(self, tmp_path):
        from famex.io.reaction import load_structure_or_smiles

        xyz = tmp_path / "h2.xyz"
        xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        loaded = load_structure_or_smiles(f"  {xyz}  ")
        assert len(loaded) == 2

        for missing in ("  missing.extxyz  ", "missing.traj", "missing.mol2"):
            with pytest.raises(ValueError, match="File not found"):
                load_structure_or_smiles(missing)

    def test_gaussian_route_word_boundary_and_extxyz_forces(self, tmp_path):
        from famex.io.geometry import _classify_gaussian_route
        from famex.io.xyz_io import read_xyz_with_metadata, write_xyz_with_metadata

        assert (
            _classify_gaussian_route("# b3lyp/def2svp polar=optrot", require_opt_route=False)
            == "single_point"
        )

        # _forces on Geometry must survive write/read round-trips.
        extxyz = tmp_path / "forces_input.xyz"
        extxyz.write_text(
            '2\nProperties=species:S:1:pos:R:3 charge=2 spin=3 pbc="F F F"\n'
            "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
            encoding="utf-8",
        )
        loaded = read_xyz_with_metadata(extxyz)
        assert isinstance(loaded, Geometry)
        assert (loaded.charge, loaded.mult) == (2, 3)

        loaded._forces = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]])
        out_xyz = tmp_path / "roundtrip_forces.xyz"
        write_xyz_with_metadata(loaded, out_xyz)
        reloaded = read_xyz_with_metadata(out_xyz)
        assert isinstance(reloaded, Geometry)
        assert reloaded._forces is not None
        np.testing.assert_allclose(reloaded._forces, loaded._forces, atol=1e-8)

    def test_reorder_atoms_strips_cell_preserves_arrays_deep_info_and_rejects_pbc(self):
        cell = np.diag([10.0, 11.0, 12.0])
        with pytest.raises(ValueError, match="non-periodic"):
            Geometry(
                atoms=["O", "H", "H"],
                positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
                cell=cell,
                pbc=[True, False, True],
            )
        geom = Geometry(
            atoms=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
            charge=1,
            mult=2,
            cell=cell,
        )
        np.testing.assert_allclose(geom.get_cell().array, 0.0, atol=1e-15)
        geom.set_tags([10, 20, 30])
        geom.info["nested"] = {"k": [1, 2]}
        geom.info["bonds"] = [[0, 1], [0, 2]]
        geom.info["endpoint_map"] = [0, 1, 2]

        reordered = geom.reorder_atoms([2, 0, 1])
        assert list(reordered.get_chemical_symbols()) == ["H", "O", "H"]
        np.testing.assert_allclose(reordered.get_cell().array, 0.0, atol=1e-15)
        assert not any(reordered.get_pbc())
        assert list(reordered.get_tags()) == [30, 10, 20]
        assert reordered.info["bonds"] == [[0, 1], [1, 2]]
        assert "endpoint_map" not in reordered.info
        reordered.info["nested"]["k"].append(3)
        assert geom.info["nested"]["k"] == [1, 2]

        # Post-init mutation to pbc=True must be rejected by copy() and reorder_atoms()
        geom.set_pbc(True)
        with pytest.raises(ValueError, match="non-periodic"):
            geom.copy()
        with pytest.raises(ValueError, match="non-periodic"):
            geom.reorder_atoms([0, 1, 2])


def test_geometry_reorder_atoms_remaps_fix_internals_and_harmonic_bond() -> None:
    """Remap FixInternals (bonds, angles_deg) and HarmonicBondASEConstraint under ASE >= 3.26."""
    from ase.constraints import FixInternals

    from famex.constraints import HarmonicBondASEConstraint

    geom = Geometry(
        atoms=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    r01 = float(geom.get_distance(0, 1))
    r02 = float(geom.get_distance(0, 2))
    ang102 = float(geom.get_angle(1, 0, 2))

    fix_int = FixInternals(bonds=[[r01, [0, 1]]], angles_deg=[[ang102, [1, 0, 2]]], mic=True)
    harm_bond = HarmonicBondASEConstraint(indices=[0, 2], r0=r02, k=4.0)
    geom.set_constraint([harm_bond, fix_int])

    reordered = geom.reorder_atoms([2, 0, 1])
    assert reordered.get_chemical_symbols() == ["H", "O", "H"]
    reordered_hb = next(
        c for c in reordered.constraints if isinstance(c, HarmonicBondASEConstraint)
    )
    reordered_fi = next(c for c in reordered.constraints if isinstance(c, FixInternals))
    assert list(reordered_hb.indices) == [1, 0]
    assert reordered_hb.adjust_potential_energy(reordered) == pytest.approx(0.0, abs=1e-14)
    fi_kwargs = reordered_fi.todict()["kwargs"]
    assert fi_kwargs["mic"] is True
    assert fi_kwargs["bonds"][0][1] == [1, 2]
    assert fi_kwargs["bonds"][0][0] == pytest.approx(r01)
    assert fi_kwargs["angles_deg"][0][1] == [2, 1, 0]
    assert fi_kwargs["angles_deg"][0][0] == pytest.approx(ang102)


def test_read_gaussian_input_symbols_freeze_flags_title_and_higher_saddle(tmp_path: Path) -> None:
    """Normalize lowercase symbols, honor -1 freeze flags, skip '1 2' title, reject saddle=2."""
    from ase.constraints import FixAtoms

    from famex.io.geometry import _parse_gaussian_input

    gjf_min = tmp_path / "methane_frozen.gjf"
    gjf_min.write_text(
        "#p b3lyp/6-31g(d) opt\n\n1 2\n\n0 1\n"
        "c  -1   0.000000   0.000000   0.000000\n"
        "h   0   1.089000   0.000000   0.000000\n"
        "h  -1  -0.363000   1.027000   0.000000\n"
        "h   0  -0.363000  -0.513500   0.889400\n"
        "h   0  -0.363000  -0.513500  -0.889400\n\n",
        encoding="utf-8",
    )
    geom, job_type = read_gaussian_input(gjf_min)
    assert job_type == "minimize"
    assert (geom.charge, geom.mult) == (0, 1)
    assert (geom.info["charge"], geom.info["spin"]) == (0, 1)
    assert geom.get_chemical_symbols() == ["C", "H", "H", "H", "H"]
    assert len(geom.constraints) == 1
    assert isinstance(geom.constraints[0], FixAtoms)
    assert list(geom.constraints[0].get_indices()) == [0, 2]

    gjf_saddle0 = tmp_path / "min_saddle0.gjf"
    gjf_saddle0.write_text(
        "#p b3lyp/6-31g(d) opt=(saddle=0)\n\nZero saddle order\n\n0 1\n"
        "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n",
        encoding="utf-8",
    )
    _, job_saddle0 = read_gaussian_input(gjf_saddle0)
    assert job_saddle0 == "minimize"

    gjf_saddle2 = tmp_path / "second_order_saddle.gjf"
    gjf_saddle2.write_text(
        "#p b3lyp/6-31g(d) opt=(saddle=2,calcfc)\n\nHigher-order saddle test\n\n0 1\n"
        "O   0.000000   0.000000   0.000000\n"
        "H   0.000000   0.757000   0.586000\n"
        "H   0.000000  -0.757000   0.586000\n\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="saddle=2"):
        read_gaussian_input(gjf_saddle2)
    parsed_geom, non_opt_job = _parse_gaussian_input(gjf_saddle2, require_opt_route=False)
    assert non_opt_job == "saddle_2"
    loaded_geom = read_geometry(gjf_saddle2)
    assert isinstance(loaded_geom, Geometry)
    assert len(loaded_geom) == len(parsed_geom) == 3


def test_remap_constraints_fallback_paths() -> None:
    """Cover FixCom, scalar/array fallback remapping, and empty-index IndexError skipping."""
    from ase.constraints import FixBondLengths, FixCartesian, FixCom

    from famex.constraints import remap_constraints

    class _StubConstraint:
        def __init__(self, attr: str, value: object, shuffle_err: Exception | None = None) -> None:
            setattr(self, attr, value.copy() if isinstance(value, np.ndarray) else value)
            self._attr, self._shuffle_err = attr, shuffle_err
            if shuffle_err is not None:
                self.index_shuffle = self._do_shuffle  # type: ignore[method-assign]

        def _do_shuffle(self, _atoms: Atoms, _ind: list[int]) -> None:
            assert self._shuffle_err is not None
            raise self._shuffle_err

        def copy(self) -> _StubConstraint:
            return _StubConstraint(self._attr, getattr(self, self._attr), self._shuffle_err)

    # order=[2, 0, 1] -> inverse: old 0->1, old 1->2, old 2->0
    order, inverse = [2, 0, 1], [1, 2, 0]
    atoms = Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
    remapped, skipped = remap_constraints(
        [
            FixCom(),
            FixCartesian(0, mask=[True, False, True]),
            _StubConstraint("index", 2, NotImplementedError()),
            _StubConstraint("indices", np.array([0, 2])),
            _StubConstraint("index", np.array([], dtype=int), IndexError("empty")),
        ],
        lambda i: inverse[i],
        order_list=order,
        atoms=atoms,
        allow_fix_com=True,
    )
    assert skipped == []
    assert len(remapped) == 4
    assert isinstance(remapped[0], FixCom)
    assert isinstance(remapped[1], FixCartesian)
    assert list(remapped[1].get_indices()) == [1]
    assert remapped[2].index == 0
    assert isinstance(remapped[3].indices, np.ndarray)
    assert remapped[3].indices.tolist() == [1, 0]

    # FixBondLengths remaps pairs without relying on index_shuffle.
    remapped_fbl, skipped_fbl = remap_constraints([FixBondLengths([(0, 2)])], lambda i: inverse[i])
    assert skipped_fbl == []
    assert [tuple(int(x) for x in p) for p in remapped_fbl[0].pairs] == [(1, 0)]

    with pytest.raises(ValueError, match="Cannot remap constraint"):
        remap_constraints(
            [_StubConstraint("index", 0, IndexError("bad scalar"))],
            lambda i: inverse[i],
            order_list=order,
            atoms=atoms,
            allow_fix_com=True,
        )

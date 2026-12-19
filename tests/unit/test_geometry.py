from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from famex.io.geometry import Geometry, read_gaussian_input, read_geometry, write_geometry


class TestGeometryInitialization:
    def test_geometry_from_atoms_and_positions(self):
        atoms = ["H", "H"]
        positions = [[0, 0, 0], [0.74, 0, 0]]

        geom = Geometry(atoms=atoms, positions=positions)

        assert len(geom) == 2
        assert geom.charge == 0
        assert geom.mult == 1

    def test_geometry_from_atoms_string(self):
        geom = Geometry(atoms="HH", positions=[[0, 0, 0], [0.74, 0, 0]])

        assert len(geom) == 2
        assert list(geom.get_chemical_symbols()) == ["H", "H"]

        helium = Geometry(atoms="He", positions=[[0, 0, 0]])
        assert list(helium.get_chemical_symbols()) == ["He"]

        water = Geometry(atoms="H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        assert list(water.get_chemical_symbols()) == ["H", "H", "O"]

    def test_geometry_from_coords_flat(self):
        atoms = ["H", "H"]
        coords = [0, 0, 0, 0.74, 0, 0]  # Flat array

        geom = Geometry(atoms=atoms, coords=coords)

        assert len(geom) == 2
        positions = geom.get_positions()
        assert positions.shape == (2, 3)

    def test_geometry_from_ase_atoms(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.info["charge"] = 1
        atoms.info["spin"] = 2

        geom = Geometry(ase_atoms=atoms)

        assert len(geom) == len(atoms)
        assert geom.charge == 1
        assert geom.mult == 2

    def test_geometry_with_charge_mult(self):
        geom = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [0.74, 0, 0]],
            charge=1,
            mult=2,
        )

        assert geom.charge == 1
        assert geom.mult == 2

    def test_geometry_from_ase_atoms_extracts_charge_spin(self):
        atoms = Atoms("H2")
        atoms.info["charge"] = 1
        atoms.info["spin"] = 3

        geom = Geometry(ase_atoms=atoms)

        assert geom.charge == 1
        assert geom.mult == 3

    def test_geometry_from_ase_atoms_with_constructor_override(self):
        """Bug #4 regression: explicit charge=0 / mult=1 overrides atoms.info; None inherits info."""
        atoms = Atoms("H2")
        atoms.info["charge"] = 1
        atoms.info["spin"] = 3

        inherited = Geometry(ase_atoms=atoms)
        assert inherited.charge == 1
        assert inherited.mult == 3

        overridden = Geometry(ase_atoms=atoms, charge=0, mult=1)
        assert overridden.charge == 0
        assert overridden.mult == 1
        assert overridden._charge_explicit is True
        assert overridden._mult_explicit is True

    def test_geometry_raises_error_without_coords_or_positions(self):
        with pytest.raises(ValueError, match="Must provide either"):
            Geometry(atoms=["H", "H"])

    def test_geometry_empty_initialization(self):
        geom = Geometry()

        assert len(geom) == 0
        assert geom.charge == 0
        assert geom.mult == 1


class TestGeometryProperties:
    def test_coords3d_property(self):
        geom = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [1, 0, 0]],
        )

        coords = geom.coords3d
        assert coords.shape == (2, 3)
        assert np.allclose(coords, [[0, 0, 0], [1, 0, 0]])

    def test_coords3d_setter(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [1, 0, 0]])

        new_coords = np.array([[2, 0, 0], [3, 0, 0]])
        geom.coords3d = new_coords

        assert np.allclose(geom.get_positions(), new_coords)

    def test_coords_property_flat(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [1, 0, 0]])

        coords = geom.coords
        assert coords.shape == (6,)
        assert np.allclose(coords, [0, 0, 0, 1, 0, 0])

    def test_coords_setter(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [1, 0, 0]])

        flat_coords = [2, 0, 0, 3, 0, 0]
        geom.coords = flat_coords

        positions = geom.get_positions()
        assert np.allclose(positions, [[2, 0, 0], [3, 0, 0]])

    def test_energy_property_with_calculator(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])

        # Mock calculator - ASE's get_potential_energy calls calc.calculate()
        # then calc.get_potential_energy()
        from unittest.mock import MagicMock

        mock_calc = MagicMock()
        mock_calc.get_potential_energy.return_value = -1.0
        mock_calc.calculate.return_value = None

        geom.calc = mock_calc

        # Energy should come from calculator
        energy = geom.energy
        assert geom.calc is not None
        assert energy == -1.0

    def test_energy_property_without_calculator(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])

        # No calculator, should return None
        assert geom.energy is None

        # Set energy directly
        geom.energy = -2.0
        assert geom.energy == -2.0

    def test_energy_property_propagates_calculator_error(self):
        from unittest.mock import MagicMock

        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])

        mock_calc = MagicMock()
        mock_calc.get_potential_energy.side_effect = ValueError("Error")
        mock_calc.calculate.return_value = None

        geom.calc = mock_calc
        geom.energy = -3.0

        with pytest.raises(ValueError, match="Error"):
            _ = geom.energy

    def test_get_forces_with_calculator(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])

        # Mock calculator - ASE's get_forces calls calc.calculate() then calc.get_forces()
        from unittest.mock import MagicMock

        mock_forces = np.array([[0.1, 0, 0], [-0.1, 0, 0]])
        mock_calc = MagicMock()
        mock_calc.get_forces.return_value = mock_forces
        mock_calc.calculate.return_value = None

        geom.calc = mock_calc

        forces = geom.get_forces()
        assert geom.calc is not None
        assert np.allclose(forces, mock_forces)

    def test_get_forces_without_calculator(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])

        forces = geom.get_forces()
        assert forces is None


class TestGeometryMethods:
    def test_copy(self):
        from ase.constraints import FixAtoms

        geom = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [0.74, 0, 0]],
            charge=1,
            mult=2,
        )
        geom.energy = -1.0
        geom.set_constraint(FixAtoms(indices=[0]))
        geom._forces = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])

        geom.set_tags([1, 2])
        geom.set_momenta([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
        geom_copy = geom.copy()

        assert geom_copy.charge == geom.charge
        assert geom_copy.mult == geom.mult
        assert geom_copy.energy == geom.energy
        assert np.allclose(geom_copy.get_positions(), geom.get_positions())
        assert len(geom_copy.constraints) == 1
        assert geom_copy._forces is not None
        assert geom_copy._forces is not geom._forces
        assert np.array_equal(geom_copy.get_tags(), geom.get_tags())
        assert np.allclose(geom_copy.get_momenta(), geom.get_momenta())

        # Modify copy and verify original unchanged
        geom_copy.charge = 2
        geom_copy._forces[0, 0] = 9.0
        assert geom.charge == 1
        assert geom._forces[0, 0] == pytest.approx(0.1)

    def test_copy_preserves_modified_charge_mult_and_deepcopies_info(self):
        base = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        base.info["charge"] = 0
        base.info["spin"] = 1
        base.info["bonds"] = [[0, 1]]

        geom = Geometry(ase_atoms=base)
        geom.charge = 2
        geom.mult = 3
        copied = geom.copy()

        assert copied.charge == 2
        assert copied.mult == 3
        copied.info["bonds"].append([1, 0])
        assert geom.info["bonds"] == [[0, 1]]
        assert base.info["bonds"] == [[0, 1]]

    def test_reorder_atoms(self):
        geom = Geometry(
            atoms=["O", "C"],
            positions=[[0, 0, 0], [1.2, 0, 0]],
            charge=0,
            mult=1,
        )
        geom.info["atom_maps"] = [2, 1]
        reordered = geom.reorder_atoms([1, 0])
        assert reordered.get_chemical_symbols() == ["C", "O"]
        assert reordered.info["atom_maps"] == [1, 2]
        assert geom.get_chemical_symbols() == ["O", "C"]


class TestGeometryStringRepresentation:
    def test_str_representation(self):
        geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]], charge=1, mult=2)

        str_repr = str(geom)
        assert "Geometry" in str_repr
        assert "2 atoms" in str_repr or "atoms" in str_repr
        assert "charge=1" in str_repr
        assert "mult=2" in str_repr


class TestReadGeometry:
    def test_read_geometry_xyz(self, water_molecule, tmp_path):
        atoms = water_molecule

        test_file = tmp_path / "test.xyz"
        atoms.write(str(test_file))

        geom = read_geometry(str(test_file))

        assert isinstance(geom, Geometry)
        assert len(geom) == len(atoms)

    def test_read_geometry_accepts_path(self, water_molecule, tmp_path):
        test_file = tmp_path / "path_arg.xyz"
        water_molecule.write(str(test_file))
        geom = read_geometry(test_file)
        assert isinstance(geom, Geometry)
        assert len(geom) == len(water_molecule)

    def test_read_geometry_multi_frame_defaults_to_last(self, tmp_path):
        xyz_content = """2
charge=0 spin=1
H  0.0  0.0  0.0
H  0.0  0.0  0.74
2
charge=1 spin=2
H  0.0  0.0  0.0
H  0.0  0.0  0.80
"""
        test_file = tmp_path / "multi.xyz"
        test_file.write_text(xyz_content, encoding="utf-8")
        geom = read_geometry(test_file)
        assert isinstance(geom, Geometry)
        assert geom.charge == 1

    def test_read_geometry_nonexistent_file(self):
        with pytest.raises((FileNotFoundError, OSError)):
            read_geometry("nonexistent_file.xyz")

    def test_read_geometry_xyz_with_metadata(self, water_molecule, tmp_path):
        geom_in = Geometry(ase_atoms=water_molecule.copy(), charge=1, mult=2)

        test_file = tmp_path / "test.xyz"
        write_geometry(geom_in, str(test_file))

        geom = read_geometry(str(test_file))
        assert isinstance(geom, Geometry)
        assert geom.charge == 1
        assert geom.mult == 2
        assert geom.info["charge"] == 1
        assert geom.info["spin"] == 2


class TestWriteGeometry:
    def test_write_geometry_xyz(self):
        geom = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [0.74, 0, 0]],
            charge=1,
            mult=2,
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name

        try:
            write_geometry(geom, temp_path)

            assert Path(temp_path).exists()

            # Read it back
            loaded = read_geometry(temp_path)
            assert len(loaded) == len(geom)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_write_geometry_nested_path(self, tmp_path):
        geom = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [0.74, 0, 0]],
            charge=0,
            mult=1,
        )
        out = tmp_path / "nested" / "out.xyz"
        write_geometry(geom, out)
        assert out.exists()

    def test_write_geometry_rejects_unsafe_path(self):
        geom = Geometry(
            atoms=["H", "H"],
            positions=[[0, 0, 0], [0.74, 0, 0]],
            charge=0,
            mult=1,
        )
        with pytest.raises(ValueError, match="Unsafe output path"):
            write_geometry(geom, "../unsafe.xyz")

    def test_write_geometry_ase_atoms(self, water_molecule):
        atoms = water_molecule.copy()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name

        try:
            write_geometry(atoms, temp_path)

            assert Path(temp_path).exists()
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestReadGaussianInput:
    def test_read_gaussian_input_minimize(self):
        content = """# opt

Title

0 1
C 0.0 0.0 0.0
H 1.0 0.0 0.0
H 0.0 1.0 0.0
H 0.0 0.0 1.0

"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".com", delete=False) as f:
            temp_path = f.name
            f.write(content)

        try:
            geom, job_type = read_gaussian_input(temp_path)

            assert isinstance(geom, Geometry)
            assert job_type == "minimize"
            assert geom.charge == 0
            assert geom.mult == 1
            assert len(geom) == 4
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_gaussian_input_transition_state(self):
        content = """# opt=ts

Title

0 1
H 0.0 0.0 0.0
H 1.0 0.0 0.0

"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".gjf", delete=False) as f:
            temp_path = f.name
            f.write(content)

        try:
            geom, job_type = read_gaussian_input(temp_path)

            assert isinstance(geom, Geometry)
            assert job_type == "transition_state"
            assert len(geom) == 2
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_gaussian_input_without_blank_after_title(self):
        content = """# opt

title line is not charge
0 1
H 0.0 0.0 0.0
H 0.0 0.0 0.74
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".gjf", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            geom, job_type = read_gaussian_input(temp_path)
            assert job_type == "minimize"
            assert geom.charge == 0
            assert geom.mult == 1
            assert len(geom) == 2
        finally:
            Path(temp_path).unlink()

    def test_read_gaussian_input_with_charge_mult(self):
        content = """# opt

Title

1 2
H 0.0 0.0 0.0
H 1.0 0.0 0.0

"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".com", delete=False) as f:
            temp_path = f.name
            f.write(content)

        try:
            geom, job_type = read_gaussian_input(temp_path)

            assert job_type == "minimize"
            assert geom.charge == 1
            assert geom.mult == 2
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_gaussian_input_no_route_line(self):
        content = """Title

0 1
H 0.0 0.0 0.0

"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".com", delete=False) as f:
            temp_path = f.name
            f.write(content)

        try:
            with pytest.raises(ValueError, match="Route section"):
                read_gaussian_input(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_gaussian_input_no_coordinates(self):
        content = """# opt

Title

0 1

"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".com", delete=False) as f:
            temp_path = f.name
            f.write(content)

        try:
            with pytest.raises(ValueError, match="No atomic coordinates"):
                read_gaussian_input(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_read_gaussian_input_multiline_route_opt_ts_freeze_and_trailing_text(self, tmp_path):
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
        assert geom.charge == -1
        assert geom.mult == 2
        assert list(geom.get_chemical_symbols()) == ["C", "H"]
        assert np.allclose(geom.get_positions(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.09]])

    def test_structure_load_strips_whitespace_and_extra_suffixes(self, tmp_path):
        from famex.io.structure_load import load_structure_or_smiles

        xyz = tmp_path / "h2.xyz"
        xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        loaded = load_structure_or_smiles(f"  {xyz}  ")
        assert len(loaded) == 2

        for missing in ("  missing.extxyz  ", "missing.traj", "missing.mol2"):
            with pytest.raises(ValueError, match="File not found"):
                load_structure_or_smiles(missing)

    def test_read_gaussian_input_multiline_title_and_atomic_numbers(self, tmp_path):
        content = """#p opt b3lyp/6-31g(d)

Reaction step title
1 2
still part of title

-1 2
6 0.0 0.0 0.0
1 0.0 0.0 1.09

"""
        gjf = tmp_path / "atomic_nums.gjf"
        gjf.write_text(content, encoding="utf-8")

        geom, job_type = read_gaussian_input(gjf)
        assert job_type == "minimize"
        assert geom.charge == -1
        assert geom.mult == 2
        assert list(geom.get_chemical_symbols()) == ["C", "H"]
        assert np.allclose(geom.get_positions(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.09]])

    def test_reorder_atoms_preserves_cell_pbc_arrays_and_deep_info(self):
        cell = np.diag([10.0, 11.0, 12.0])
        geom = Geometry(
            atoms=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
            charge=1,
            mult=2,
            cell=cell,
            pbc=[True, False, True],
        )
        geom.set_tags([10, 20, 30])
        geom.info["nested"] = {"k": [1, 2]}
        geom.info["bonds"] = [[0, 1], [0, 2]]

        reordered = geom.reorder_atoms([2, 0, 1])
        assert list(reordered.get_chemical_symbols()) == ["H", "O", "H"]
        assert np.allclose(reordered.get_cell().array, cell)
        assert list(reordered.get_pbc()) == [True, False, True]
        assert list(reordered.get_tags()) == [30, 10, 20]
        assert reordered.info["bonds"] == [[0, 1], [1, 2]]
        reordered.info["nested"]["k"].append(3)
        assert geom.info["nested"]["k"] == [1, 2]

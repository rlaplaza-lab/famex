from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixInternals, Hookean

from famex.constraints.constraints import (
    FAMEXConstraintManager,
    FixedAtomsConstraint,
    FixInternalsConstraint,
    HarmonicAngleConstraint,
    HarmonicBondConstraint,
    HarmonicPositionConstraint,
    parse_constraint_string,
)
from famex.constraints.parser import parse_constraints
from famex.potentials.mock_potential import MockCalculator


@pytest.fixture
def constraint_manager(h2o_molecule):
    return FAMEXConstraintManager(h2o_molecule)


class TestConstraintManager:
    def test_initialization(self, constraint_manager: FAMEXConstraintManager):
        assert len(constraint_manager.constraints) == 0

    @pytest.mark.parametrize("atom_indices", [[0], [1], [2], [0, 2]])
    def test_add_fixed_atoms(self, constraint_manager: FAMEXConstraintManager, atom_indices):
        constraint_manager.add_fixed_atoms(atom_indices)
        assert len(constraint_manager.constraints) == 1
        assert isinstance(constraint_manager.constraints[0], FixedAtomsConstraint)

        info = constraint_manager.get_constraint_info()
        assert info["fixed_atoms"] == atom_indices

    @pytest.mark.parametrize(
        ("atoms", "force_constant"), [([0, 1], 5.0), ([1, 2], 3.0), ([0, 2], 2.5)]
    )
    def test_add_harmonic_bond_constraint(
        self,
        constraint_manager: FAMEXConstraintManager,
        atoms,
        force_constant,
    ):
        constraint_manager.add_harmonic_constraint("bond", atoms, force_constant)
        assert len(constraint_manager.constraints) == 1
        assert isinstance(constraint_manager.constraints[0], HarmonicBondConstraint)

        info = constraint_manager.get_constraint_info()
        assert len(info["harmonic_constraints"]) == 1
        hc = info["harmonic_constraints"][0]
        assert hc["type"] == "bond"
        assert hc["atoms"] == atoms
        assert hc["force_constant"] == force_constant

    @pytest.mark.parametrize(("atoms", "force_constant"), [([1, 0, 2], 2.0), ([0, 1, 2], 1.5)])
    def test_add_harmonic_angle_constraint(
        self,
        constraint_manager: FAMEXConstraintManager,
        atoms,
        force_constant,
    ):
        constraint_manager.add_harmonic_constraint("angle", atoms, force_constant)
        assert len(constraint_manager.constraints) == 1
        assert isinstance(constraint_manager.constraints[0], HarmonicAngleConstraint)

    @pytest.mark.parametrize(
        ("constraint_type", "atoms", "target_value"),
        [
            ("bond", [0, 1], 1.2),
            ("angle", [1, 0, 2], 104.5),
            ("dihedral", [0, 1, 2, 3], 180.0),
        ],
    )
    def test_add_fixinternals_constraint(
        self,
        constraint_manager: FAMEXConstraintManager,
        constraint_type,
        atoms,
        target_value,
    ):
        constraint_manager.add_fixinternals_constraint(constraint_type, atoms, target_value)
        assert len(constraint_manager.constraints) == 1
        assert isinstance(constraint_manager.constraints[0], FixInternalsConstraint)
        info = constraint_manager.get_constraint_info()
        assert len(info["fixinternals_constraints"]) == 1
        assert info["fixinternals_constraints"][0]["type"] == constraint_type
        assert info["fixinternals_constraints"][0]["atoms"] == atoms
        assert info["fixinternals_constraints"][0]["target_value"] == target_value

    def test_invalid_constraint_type(self, constraint_manager: FAMEXConstraintManager):
        with pytest.raises(ValueError):
            constraint_manager.add_harmonic_constraint("invalid", [0, 1])


class TestConstraintParsing:
    def test_parse_fixed_atoms(self, h2o_molecule):
        test_cases = [("fix 0", [0]), ("fix 0,2", [0, 2])]
        for constraint_string, expected_atoms in test_cases:
            cm = parse_constraint_string(constraint_string, h2o_molecule)
            info = cm.get_constraint_info()
            assert info["fixed_atoms"] == expected_atoms

    def test_parse_harmonic_constraints(self, h2o_molecule):
        test_cases = [
            ("harmonic_bond 0,1 k=5.0", "bond", [0, 1], 5.0),
            ("harmonic_bond 0,2 k=2.5", "bond", [0, 2], 2.5),
        ]
        for constraint_string, expected_type, expected_atoms, expected_k in test_cases:
            cm = parse_constraint_string(constraint_string, h2o_molecule)
            info = cm.get_constraint_info()
            hc = info["harmonic_constraints"][0]
            assert hc["type"] == expected_type
            assert hc["atoms"] == expected_atoms
            assert hc["force_constant"] == expected_k

    def test_parse_fixinternals_constraints(self, h2o_molecule):
        four_atom = Atoms(
            "H2O2",
            positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.4, 0.0], [2.0, 1.4, 0.5]],
        )
        test_cases = [
            ("fixinternals_bond 0,1 value=1.2", "bond", [0, 1], 1.2),
            ("fixinternals_angle 1,0,2 value=104.5", "angle", [1, 0, 2], 104.5),
            ("fixinternals_dihedral 0,1,2,3 value=180.0", "dihedral", [0, 1, 2, 3], 180.0),
        ]
        for constraint_string, expected_type, expected_atoms, expected_val in test_cases:
            cm = parse_constraint_string(constraint_string, four_atom)
            info = cm.get_constraint_info()
            assert len(info["fixinternals_constraints"]) == 1
            parsed = info["fixinternals_constraints"][0]
            assert parsed["type"] == expected_type
            assert parsed["atoms"] == expected_atoms
            assert parsed["target_value"] == expected_val

    def test_multiple_fixinternals_combined_into_single_constraint(self, h2o_molecule):
        cm = parse_constraint_string(
            "fixinternals_bond 0,1 value=1.0; fixinternals_bond 0,2 value=1.0",
            h2o_molecule,
        )
        atoms = h2o_molecule.copy()
        applied = cm.apply_constraints(atoms)
        assert len(applied) == 1
        assert isinstance(applied[0], FixInternals)

    def test_parse_constraint_string_rejects_bad_tokens_k_and_indices(self, h2o_molecule):
        with pytest.raises(ValueError, match="Unknown option"):
            parse_constraint_string("fixinternals_bond 0,1 val=1.5", h2o_molecule)
        with pytest.raises(ValueError, match="Force constant must be positive"):
            parse_constraint_string("harmonic_bond 0,1 k=-5.0", h2o_molecule)
        with pytest.raises(ValueError, match="out of range"):
            parse_constraint_string("fix 0,5", h2o_molecule)

    def test_parse_constraint_string_validates_fixinternals_values(self):
        four_atom = Atoms(
            "H2O2",
            positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.4, 0.0], [2.0, 1.4, 0.5]],
        )
        with pytest.raises(ValueError, match="must be finite"):
            parse_constraint_string("fixinternals_bond 0,1 value=nan", four_atom)
        with pytest.raises(ValueError, match="must be finite"):
            parse_constraint_string("fixinternals_angle 0,1,2 value=inf", four_atom)
        with pytest.raises(ValueError, match="must be positive"):
            parse_constraint_string("fixinternals_bond 0,1 value=0.0", four_atom)
        with pytest.raises(ValueError, match="must be positive"):
            parse_constraint_string("fixinternals_bond 0,1 value=-1.2", four_atom)

        # Negative dihedral angles are physically valid.
        cm = parse_constraint_string("fixinternals_dihedral 0,1,2,3 value=-60.0", four_atom)
        assert cm.get_constraint_info()["fixinternals_constraints"][0]["target_value"] == -60.0


class TestHarmonicConstraintInternals:
    def test_bond_reference_calculation(self, h2o_molecule):
        c = HarmonicBondConstraint([0, 1], h2o_molecule, 5.0)
        expected = np.linalg.norm(h2o_molecule.positions[1] - h2o_molecule.positions[0])
        assert abs(c.reference_value - expected) < 1e-10

    def test_bond_reference_uses_mic_for_periodic_cells(self):
        periodic = Atoms(
            "H2",
            positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        c = HarmonicBondConstraint([0, 1], periodic, 10.0)
        assert c.reference_value == pytest.approx(0.4, abs=1e-12)
        ase_c = c.to_ase_constraints()[0]
        assert ase_c.adjust_potential_energy(periodic) == pytest.approx(0.0, abs=1e-12)

    def test_angle_reference_validation(self, h2o_molecule):
        with pytest.raises(ValueError):
            HarmonicAngleConstraint([0, 1], h2o_molecule, 2.0)

    def test_position_constraint_emits_hookean(self, h2o_molecule):
        ase_constraints = HarmonicPositionConstraint(
            [0, 2], h2o_molecule, 10.0
        ).to_ase_constraints()
        assert len(ase_constraints) == 2
        assert all(isinstance(ac, Hookean) for ac in ase_constraints)

    def test_angle_constraint_adjusts_forces(self, h2o_molecule):
        constraint = HarmonicAngleConstraint([1, 0, 2], h2o_molecule, 5.0).to_ase_constraints()[0]
        atoms = h2o_molecule.copy()
        positions = atoms.get_positions()
        positions[2] = positions[0] + np.array([0.2, 1.4, 0.3])
        atoms.set_positions(positions)
        forces = np.zeros_like(positions)
        constraint.adjust_forces(atoms, forces)
        assert np.linalg.norm(forces) > 0.0

        # Central finite-difference verification: adjust_forces == -grad(adjust_potential_energy)
        eps = 1e-6
        fd_forces = np.zeros_like(positions)
        for atom_idx in range(len(atoms)):
            for axis in range(3):
                pos_plus = positions.copy()
                pos_plus[atom_idx, axis] += eps
                atoms.set_positions(pos_plus)
                e_plus = constraint.adjust_potential_energy(atoms)

                pos_minus = positions.copy()
                pos_minus[atom_idx, axis] -= eps
                atoms.set_positions(pos_minus)
                e_minus = constraint.adjust_potential_energy(atoms)

                fd_forces[atom_idx, axis] = -(e_plus - e_minus) / (2.0 * eps)
        atoms.set_positions(positions)
        np.testing.assert_allclose(forces, fd_forces, atol=1e-5, rtol=1e-5)

    def test_angle_constraint_adjust_potential_energy(self, h2o_molecule):
        wrapper = HarmonicAngleConstraint([1, 0, 2], h2o_molecule, 5.0)
        constraint = wrapper.to_ase_constraints()[0]

        atoms = h2o_molecule.copy()
        positions = atoms.get_positions()
        positions[2] = positions[0] + np.array([0.0, 1.5, 0.0])
        atoms.set_positions(positions)

        i, j, k = constraint.indices
        r1 = positions[i] - positions[j]
        r2 = positions[k] - positions[j]
        cos_theta = float(
            np.clip(np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1.0, 1.0)
        )
        theta = float(np.arccos(cos_theta))
        expected = 0.5 * constraint.k * (theta - constraint.theta0) ** 2

        energy = constraint.adjust_potential_energy(atoms)
        assert abs(energy - expected) < 1e-12
        assert energy > 0.0

        atoms.calc = MockCalculator()
        bare_energy = atoms.get_potential_energy()
        atoms.set_constraint(constraint)
        assert abs(atoms.get_potential_energy() - (bare_energy + energy)) < 1e-10


class TestFixInternalsConstraint:
    def test_initialization_valid(self):
        constraint = FixInternalsConstraint("bond", [0, 1], 1.5)
        assert constraint.constraint_type == "bond"
        assert constraint.atom_indices == [0, 1]
        assert constraint.target_value == 1.5

    def test_initialization_invalid_type(self):
        with pytest.raises(ValueError, match="Unknown FixInternals constraint type"):
            FixInternalsConstraint("invalid_type", [0, 1], 1.0)

    @pytest.mark.parametrize(
        ("ctype", "indices"),
        [
            ("bond", [0, 1, 2]),
            ("angle", [0, 1]),
            ("dihedral", [0, 1, 2]),
        ],
    )
    def test_initialization_invalid_atom_count(self, ctype, indices):
        with pytest.raises(ValueError, match="requires exactly"):
            FixInternalsConstraint(ctype, indices, 1.0)

    def test_to_ase_constraints_bond(self):
        constraint = FixInternalsConstraint("bond", [0, 1], 1.2)
        ase_constraints = constraint.to_ase_constraints()
        assert len(ase_constraints) == 1
        assert isinstance(ase_constraints[0], FixInternals)

    def test_to_ase_constraints_angle(self):
        constraint = FixInternalsConstraint("angle", [0, 1, 2], 104.5)
        ase_constraints = constraint.to_ase_constraints()
        assert len(ase_constraints) == 1
        assert isinstance(ase_constraints[0], FixInternals)

    def test_parse_invalid(self, h2o_molecule):
        with pytest.raises(ValueError):
            parse_constraint_string("invalid 0,1", h2o_molecule)


class TestParseConstraintsFunction:
    """Tests for famex.constraints.parser.parse_constraints()."""

    def test_parse_constraints_string(self, h2o_molecule):
        """Test string input (works via parse_constraint_string)."""
        constraints = parse_constraints("fix 0", h2o_molecule)
        assert len(constraints) == 1

    def test_parse_constraints_list_of_strings(self, h2o_molecule):
        """Test list of constraint strings."""
        constraints = parse_constraints(["fix 0", "harmonic_bond 1,2 k=5.0"], h2o_molecule)
        # Should combine and parse both constraints
        assert len(constraints) >= 1

    def test_parse_constraints_list_of_ase_constraints(self, h2o_molecule):
        """Test passing pre-made ASE constraints."""
        from ase.constraints import FixAtoms

        ase_constraints = [FixAtoms(indices=[0, 1])]
        result = parse_constraints(ase_constraints, h2o_molecule)

        assert len(result) == 1
        assert isinstance(result[0], FixAtoms)

    def test_parse_constraints_invalid_list_item(self, h2o_molecule):
        """Test error for unsupported list items."""
        with pytest.raises(ValueError, match="Unsupported constraint specification"):
            parse_constraints([123, "fix 0"], h2o_molecule)

    def test_parse_constraints_dict_not_implemented(self, h2o_molecule):
        """Test that dict input raises NotImplementedError."""
        with pytest.raises(NotImplementedError, match="not yet implemented"):
            parse_constraints({"fix": [0, 1]}, h2o_molecule)

    def test_parse_constraints_verbose_output(self, h2o_molecule, famex_caplog):
        """Test verbose logging reaches caplog after setup_famex_logging."""
        with famex_caplog.at_level("INFO", logger="famex.constraints.parser"):
            result = parse_constraints("fix 0; harmonic_bond 1,2 k=5.0", h2o_molecule, verbose=1)

        assert result is not None
        assert "Applied constraints" in famex_caplog.text

    def test_parse_constraints_quiet_mode(self, h2o_molecule, caplog):
        """Test that verbose=0 doesn't log."""
        parse_constraints("fix 0", h2o_molecule, verbose=0)
        assert "Applied constraints" not in caplog.text

    def test_constraint_idempotence_across_multi_structure_strategies(self):
        from famex.core.explorer import Explorer

        reactant = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
        product = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])

        minima_exp = Explorer(
            [reactant, product],
            backend="mock",
            target="minima",
            strategy="interpolate",
            constraints="harmonic_bond 0,1 k=5.0",
        )
        minima_res = minima_exp.run(npoints=3, steps=2, fmax=0.5)
        for img in minima_res["optimized_atoms"]:
            assert len(img.constraints) == 1

        gsm_exp = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
            constraints="harmonic_bond 0,1 k=5.0",
        )
        gsm_res = gsm_exp.run(
            npoints=5,
            steps=3,
            fmax=0.5,
            optimize_endpoints=True,
            refine_ts=False,
        )
        for img in gsm_res["trajectory"]:
            assert len(img.constraints) == 1
        assert len(gsm_res["optimized_atoms"].constraints) == 1

    def test_harmonic_constraint_copy_preserves_manager_token_idempotency(self, water_c2v):
        """Bug #2 regression: HarmonicBondASEConstraint/HarmonicAngleASEConstraint copy manager token."""
        from unittest.mock import MagicMock

        from ase.constraints import FixAtoms

        from famex.constraints.constraints import HarmonicBondConstraint
        from famex.constraints.parser import parse_constraints
        from famex.core.constraint_manager import ConstraintManager

        # Two-sided harmonic bond force/energy check
        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        bond_c = HarmonicBondConstraint([0, 1], h2, force_constant=10.0).to_ase_constraints()[0]
        for disp, expected_fx in ((0.2, -2.0), (-0.2, 2.0)):
            trial = h2.copy()
            trial.positions[1, 0] = 1.0 + disp
            forces = np.zeros((2, 3))
            bond_c.adjust_forces(trial, forces)
            assert bond_c.adjust_potential_energy(trial) == pytest.approx(0.2)
            assert forces[1, 0] == pytest.approx(expected_fx)

        # parse_constraints deduplication and TypeError
        c0 = FixAtoms(indices=[0])
        c1 = FixAtoms(indices=[1])
        h2.set_constraint([c0])
        assert parse_constraints([c1], h2) == [c0, c1]
        assert parse_constraints([c1], h2) == [c0, c1]
        with pytest.raises(TypeError, match="Unsupported constraint specification type"):
            parse_constraints(c0, h2)  # type: ignore[arg-type]

        # ConstraintManager idempotency across atoms.copy() for harmonic bond & angle constraints
        manager = ConstraintManager(
            constraints_spec="harmonic_bond 0,1 k=5.0; harmonic_angle 1,0,2 k=3.0"
        )
        atoms = water_c2v.copy()
        first = manager.apply_constraints(atoms)
        assert len(first) == 2

        copied = atoms.copy()
        reapplied = manager.apply_constraints(copied)
        assert len(reapplied) == 2
        assert len(copied.constraints) == 2

        # User constraint preservation across spec updates
        atoms_u = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        user_c = MagicMock(name="user_c")
        user_c.adjust_positions = MagicMock()
        atoms_u.set_constraint([user_c])
        mc1 = MagicMock(name="mc1", adjust_positions=MagicMock())
        mc2 = MagicMock(name="mc2", adjust_positions=MagicMock())
        mgr_u = ConstraintManager(constraints_spec=[mc1])
        assert mgr_u.apply_constraints(atoms_u) == [user_c, mc1]
        assert mgr_u.apply_constraints(atoms_u) == [user_c, mc1]
        mgr_u.constraints_spec = [mc2]
        assert mgr_u.apply_constraints(atoms_u) == [user_c, mc2]

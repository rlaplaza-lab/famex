from __future__ import annotations

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixInternals, Hookean

from famex.constraints import (
    HarmonicAngleASEConstraint,
    HarmonicBondASEConstraint,
    is_external_lab_tether,
    parse_constraints,
)
from famex.constraints.constraints import linear_frozen_mask
from famex.core.constraint_manager import ConstraintManager
from famex.potentials.mock_potential import MockCalculator


class TestConstraintParsing:
    @pytest.mark.parametrize(("spec", "expected"), [("fix 0", [0]), ("fix 0,2", [0, 2])])
    def test_parse_fixed_atoms(self, h2o_molecule: Atoms, spec: str, expected: list[int]) -> None:
        constraints = parse_constraints(spec, h2o_molecule.copy())
        assert len(constraints) == 1
        assert isinstance(constraints[0], FixAtoms)
        assert list(constraints[0].get_indices()) == expected

    @pytest.mark.parametrize(
        ("spec", "expected_atoms", "expected_k"),
        [
            ("harmonic_bond 0,1 k=5.0", [0, 1], 5.0),
            ("harmonic_bond 0,2 k=2.5", [0, 2], 2.5),
        ],
    )
    def test_parse_harmonic_bond(
        self, h2o_molecule: Atoms, spec: str, expected_atoms: list[int], expected_k: float
    ) -> None:
        constraints = parse_constraints(spec, h2o_molecule.copy())
        assert len(constraints) == 1
        c = constraints[0]
        assert isinstance(c, HarmonicBondASEConstraint)
        assert list(c.indices) == expected_atoms
        assert c.k == expected_k

    def test_parse_fixinternals_constraints(self) -> None:
        four_atom = Atoms(
            "H2O2",
            positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.4, 0.0], [2.0, 1.4, 0.5]],
        )
        for spec in (
            "fixinternals_bond 0,1 value=1.2",
            "fixinternals_angle 1,0,2 value=104.5",
            "fixinternals_dihedral 0,1,2,3 value=180.0",
            "fixinternals_dihedral 0,1,2,3 value=-60.0",
        ):
            constraints = parse_constraints(spec, four_atom.copy())
            assert len(constraints) == 1
            assert isinstance(constraints[0], FixInternals)

    def test_multiple_fixinternals_combined_into_single_constraint(
        self, h2o_molecule: Atoms
    ) -> None:
        applied = parse_constraints(
            "fixinternals_bond 0,1 value=1.0; fixinternals_bond 0,2 value=1.0",
            h2o_molecule.copy(),
        )
        assert len(applied) == 1
        assert isinstance(applied[0], FixInternals)

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            ("fixinternals_bond 0,1 val=1.5", "Unknown option"),
            ("harmonic_bond 0,1 k=-5.0", "Force constant must be positive"),
            ("harmonic_bond 0,1 k=5.0 k=2.0", "Duplicate option"),
            ("fixinternals_bond 0,1 value=1.0 value=1.2", "Duplicate option"),
            ("fix 0,5", "out of range"),
            ("invalid 0,1", "Unknown constraint type"),
        ],
    )
    def test_parse_rejects_bad_tokens_duplicates_k_and_indices(
        self, h2o_molecule: Atoms, spec: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            parse_constraints(spec, h2o_molecule.copy())

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            ("fixinternals_bond 0,1 value=nan", "must be finite"),
            ("fixinternals_angle 0,1,2 value=inf", "must be finite"),
            ("fixinternals_bond 0,1 value=0.0", "must be positive"),
            ("fixinternals_bond 0,1 value=-1.2", "must be positive"),
            ("fixinternals_bond 0,1,2 value=1.0", "requires exactly"),
            ("fixinternals_angle 0,1 value=90.0", "requires exactly"),
            ("fixinternals_dihedral 0,1,2 value=90.0", "requires exactly"),
        ],
    )
    def test_parse_validates_fixinternals_values_and_arity(self, spec: str, match: str) -> None:
        four_atom = Atoms(
            "H2O2",
            positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.4, 0.0], [2.0, 1.4, 0.5]],
        )
        with pytest.raises(ValueError, match=match):
            parse_constraints(spec, four_atom.copy())


class TestHarmonicConstraintInternals:
    def test_bond_reference_calculation(self, h2o_molecule: Atoms) -> None:
        atoms = h2o_molecule.copy()
        c = parse_constraints("harmonic_bond 0,1 k=5.0", atoms)[0]
        assert isinstance(c, HarmonicBondASEConstraint)
        expected = float(np.linalg.norm(atoms.positions[1] - atoms.positions[0]))
        assert abs(c.r0 - expected) < 1e-10

    def test_harmonic_bond_rejects_periodic_cells(self) -> None:
        periodic = Atoms(
            "H2",
            positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        with pytest.raises(ValueError, match="non-periodic"):
            parse_constraints("harmonic_bond 0,1 k=10.0", periodic)

    def test_angle_reference_validation_and_position_hookean(self, h2o_molecule: Atoms) -> None:
        with pytest.raises(ValueError, match="requires exactly 3"):
            parse_constraints("harmonic_angle 0,1 k=2.0", h2o_molecule.copy())

        ase_constraints = parse_constraints("harmonic_position 0,2 k=10.0", h2o_molecule.copy())
        assert len(ase_constraints) == 2
        assert all(isinstance(ac, Hookean) for ac in ase_constraints)

    def test_angle_constraint_forces_energy_and_near_linear(self, h2o_molecule: Atoms) -> None:
        atoms = h2o_molecule.copy()
        constraint = parse_constraints("harmonic_angle 1,0,2 k=5.0", atoms)[0]
        assert isinstance(constraint, HarmonicAngleASEConstraint)
        positions = atoms.get_positions()
        positions[2] = positions[0] + np.array([0.2, 1.4, 0.3])
        atoms.set_positions(positions)
        forces = np.zeros_like(positions)
        constraint.adjust_forces(atoms, forces)
        assert np.linalg.norm(forces) > 0.0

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

        # Analytic energy matches 0.5*k*(theta - theta0)^2 and adds to calculator energy.
        atoms.set_constraint([])
        i, j, k = constraint.indices
        r1 = positions[i] - positions[j]
        r2 = positions[k] - positions[j]
        cos_theta = float(
            np.clip(np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1.0, 1.0)
        )
        expected = 0.5 * constraint.k * (float(np.arccos(cos_theta)) - constraint.theta0) ** 2
        energy = constraint.adjust_potential_energy(atoms)
        assert energy == pytest.approx(expected, abs=1e-12)
        atoms.calc = MockCalculator()
        bare_energy = atoms.get_potential_energy()
        atoms.set_constraint(constraint)
        assert atoms.get_potential_energy() == pytest.approx(bare_energy + energy, abs=1e-10)

        # Near-linear geometry (theta ~ pi) triggers perpendicular kick with zero net force.
        linear = Atoms("OCO", positions=[[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        bent_target = HarmonicAngleASEConstraint([0, 1, 2], theta0=np.pi / 2, k=4.0)
        f_kick = np.zeros((3, 3))
        bent_target.adjust_forces(linear, f_kick)
        assert np.all(np.isfinite(f_kick)) and np.linalg.norm(f_kick) > 0.0
        np.testing.assert_allclose(f_kick.sum(axis=0), 0.0, atol=1e-12)

        # Already at linear equilibrium -> no spurious kick.
        linear_target = HarmonicAngleASEConstraint([0, 1, 2], theta0=np.pi, k=4.0)
        f_eq = np.zeros((3, 3))
        linear_target.adjust_forces(linear, f_eq)
        np.testing.assert_allclose(f_eq, 0.0, atol=1e-12)

    def test_harmonic_index_shuffle(self, h2o_molecule: Atoms) -> None:
        bond = HarmonicBondASEConstraint([0, 2], r0=1.0, k=5.0)
        bond.index_shuffle(h2o_molecule, [2, 1, 0])
        assert bond.indices == [2, 0]

        angle = HarmonicAngleASEConstraint([1, 0, 2], theta0=1.8, k=5.0)
        angle.index_shuffle(h2o_molecule, [2, 0, 1])
        assert angle.indices == [2, 1, 0]


class TestParseConstraintsFunction:
    def test_parse_constraints_input_types(self, h2o_molecule: Atoms) -> None:
        assert len(parse_constraints("fix 0", h2o_molecule.copy())) == 1
        assert (
            len(parse_constraints(["fix 0", "harmonic_bond 1,2 k=5.0"], h2o_molecule.copy())) == 2
        )
        res = parse_constraints([FixAtoms(indices=[0, 1])], h2o_molecule.copy())
        assert len(res) == 1 and isinstance(res[0], FixAtoms)

        with pytest.raises(ValueError, match="Unsupported constraint specification"):
            parse_constraints([123, "fix 0"], h2o_molecule.copy())  # type: ignore[list-item]
        with pytest.raises(TypeError, match="Unsupported constraint specification type: dict"):
            parse_constraints({"fix": [0, 1]}, h2o_molecule.copy())  # type: ignore[arg-type]

    def test_parse_constraints_verbose_and_quiet_modes(
        self, h2o_molecule: Atoms, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("INFO", logger="famex.constraints.constraints"):
            result = parse_constraints(
                "fix 0; harmonic_bond 1,2 k=5.0", h2o_molecule.copy(), verbose=1
            )
        assert result is not None
        assert "Applied constraints" in caplog.text

        caplog.clear()
        with caplog.at_level("INFO", logger="famex.constraints.constraints"):
            parse_constraints("fix 0", h2o_molecule.copy(), verbose=0)
        assert "Applied constraints" not in caplog.text

    def test_constraint_idempotence_across_multi_structure_strategies(self) -> None:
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

    def test_harmonic_constraint_copy_preserves_manager_token_idempotency(
        self, water_c2v: Atoms
    ) -> None:
        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        bond_c = HarmonicBondASEConstraint([0, 1], r0=1.0, k=10.0)
        for disp, expected_fx in ((0.2, -2.0), (-0.2, 2.0)):
            trial = h2.copy()
            trial.positions[1, 0] = 1.0 + disp
            forces = np.zeros((2, 3))
            bond_c.adjust_forces(trial, forces)
            assert bond_c.adjust_potential_energy(trial) == pytest.approx(0.2)
            assert forces[1, 0] == pytest.approx(expected_fx)

        c0, c1 = FixAtoms(indices=[0]), FixAtoms(indices=[1])
        h2.set_constraint([c0])
        assert parse_constraints([c1], h2) == [c0, c1]
        assert parse_constraints([c1], h2) == [c0, c1]
        with pytest.raises(TypeError, match="Unsupported constraint specification type"):
            parse_constraints(c0, h2)  # type: ignore[arg-type]

        manager = ConstraintManager(
            constraints_spec="harmonic_bond 0,1 k=5.0; harmonic_angle 1,0,2 k=3.0"
        )
        atoms = water_c2v.copy()
        assert len(manager.apply_constraints(atoms)) == 2
        copied = atoms.copy()
        assert len(manager.apply_constraints(copied)) == 2
        assert len(copied.constraints) == 2

        atoms_u = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        user_c = MagicMock(name="user_c", adjust_positions=MagicMock())
        atoms_u.set_constraint([user_c])
        mc1 = MagicMock(name="mc1", adjust_positions=MagicMock())
        mc2 = MagicMock(name="mc2", adjust_positions=MagicMock())
        mgr_u = ConstraintManager(constraints_spec=[mc1])
        assert mgr_u.apply_constraints(atoms_u) == [user_c, mc1]
        assert mgr_u.apply_constraints(atoms_u) == [user_c, mc1]
        mgr_u.constraints_spec = [mc2]
        assert mgr_u.apply_constraints(atoms_u) == [user_c, mc2]


def test_constraint_manager_rollback_none_stripping_and_duplicate_signature() -> None:
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    user_fix = FixAtoms(indices=[0])
    atoms.set_constraint([user_fix])

    mgr = ConstraintManager("fix 0")
    mgr.apply_constraints(atoms)
    assert len(atoms.constraints) == 2

    # Rollback on invalid spec preserves existing user + managed constraints.
    prev_constraints = list(atoms.constraints)
    mgr.constraints_spec = "unknown_type 0"
    with pytest.raises(ValueError, match="Unknown constraint type"):
        mgr.apply_constraints(atoms)
    assert atoms.constraints == prev_constraints

    # Setting constraints_spec=None strips managed constraints while preserving user constraints.
    mgr.constraints_spec = None
    remaining = mgr.apply_constraints(atoms)
    assert remaining == [user_fix] and atoms.constraints == [user_fix]

    # Duplicate signature across copy.
    mgr2 = ConstraintManager("fix 0")
    mgr2.apply_constraints(atoms)
    copied = atoms.copy()
    mgr2.apply_constraints(copied)
    assert len(copied.constraints) == 2

    ConstraintManager("fix 1").apply_constraints(copied)
    fix_sets = [sorted(int(i) for i in c.get_indices()) for c in copied.constraints]
    assert [0] in fix_sets and [1] in fix_sets


def test_hookean_two_atom_spring_is_not_lab_tether() -> None:
    from famex.analysis.frequency import FrequencyAnalysis

    pair_spring = Hookean(a1=0, a2=1, rt=1.0, k=10.0)
    point_tether = Hookean(a1=0, a2=[0.0, 0.0, 0.0], k=10.0)
    plane_tether = Hookean(a1=0, a2=(0.0, 0.0, 1.0, 0.0), k=10.0)

    assert is_external_lab_tether(pair_spring) is False
    assert is_external_lab_tether(point_tether) is True
    assert is_external_lab_tether(plane_tether) is True

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2.set_constraint(pair_spring)
    assert (
        FrequencyAnalysis(
            h2, calculator=MockCalculator(), respect_constraints=True, verbose=0
        )._has_lab_tether
        is False
    )

    h2_tethered = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2_tethered.set_constraint(point_tether)
    assert (
        FrequencyAnalysis(
            h2_tethered, calculator=MockCalculator(), respect_constraints=True, verbose=0
        )._has_lab_tether
        is True
    )


def test_constraints_unit_warnings_dihedral_range_and_angle_validation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    water = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    with pytest.raises(ValueError, match="harmonic_angle"):
        parse_constraints("fixinternals_angle 1,0,2 value=180.0", water.copy())

    with caplog.at_level(logging.WARNING, logger="famex.constraints"):
        parse_constraints("fixinternals_angle 1,0,2 value=1.8", water.copy())
    assert any("degrees" in rec.getMessage().lower() for rec in caplog.records)

    parse_constraints("fixinternals_angle 1,0,2 value=104.5", water)
    assert any(isinstance(c, FixInternals) for c in water.constraints)
    assert not any(isinstance(c, FixAtoms) for c in water.constraints)

    h2o2 = Atoms("H2O2", positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    with pytest.raises(ValueError, match=r"-360.*360"):
        parse_constraints("fixinternals_dihedral 0,1,2,3 value=500.0", h2o2)


def test_fixinternals_dedup_conflict_and_cartesian_freeze_ordering() -> None:
    water = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    parse_constraints(
        "fix 0; fixinternals_bond 0,1 value=0.96; fixinternals_bond 1,0 value=0.96; "
        "harmonic_bond 0,2 k=10.0",
        water,
    )
    assert [type(c).__name__ for c in water.constraints] == [
        "HarmonicBondASEConstraint",
        "FixInternals",
        "FixAtoms",
    ]

    with pytest.raises(ValueError, match="Conflicting FixInternals"):
        parse_constraints(
            "fixinternals_bond 0,1 value=0.96; fixinternals_bond 1,0 value=1.20",
            water.copy(),
        )


def test_shuffle_constraint_indices_python_bool_list() -> None:
    from famex.constraints.constraints import _shuffle_constraint_indices

    assert _shuffle_constraint_indices([0, 2], n_atoms=3, ind=[True, False, True]) == [0, 1]

    mgr = ConstraintManager("harmonic_position 0 k=10.0")
    s1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    s2 = Atoms("H2", positions=[[1.0, 0.0, 0.0], [1.74, 0.0, 0.0]])
    mgr.apply_constraints(s1)
    mgr.apply_constraints(s2)
    s1_copy = s1.copy()
    mgr.apply_constraints(s1_copy)
    assert len(s1_copy.constraints) == 1


def test_constraint_manager_anchor_idempotency_spec_tokens_and_large_coord_mask(
    water_c2v: Atoms, h2_equilibrium_molecule: Atoms
) -> None:
    """Retain Hookean anchor, hash tokens structurally, and probe frozen masks at 1e14 Å."""
    water = water_c2v.copy()
    orig_anchor = water.positions[0].copy()
    cm = ConstraintManager("harmonic_position 0 k=5.0; fix 1")
    cm.apply_constraints(water)

    copied = water.copy()
    displacement = np.array([0.25, -0.15, 0.10], dtype=np.float64)
    copied.positions[0] += displacement
    cm.apply_constraints(copied)

    hookeans = [c for c in copied.constraints if isinstance(c, Hookean)]
    fixed = [c for c in copied.constraints if isinstance(c, FixAtoms)]
    assert len(hookeans) == 1 and len(fixed) == 1
    assert list(fixed[0].get_indices()) == [1]
    np.testing.assert_allclose(hookeans[0].todict()["kwargs"]["a2"], orig_anchor, atol=1e-9)
    forces = np.zeros((3, 3), dtype=np.float64)
    hookeans[0].adjust_forces(copied, forces)
    np.testing.assert_allclose(forces[0], -5.0 * displacement, atol=1e-12)

    cm_tok = ConstraintManager([FixAtoms(indices=[0])])
    tok_a = cm_tok._spec_token()
    cm_tok.constraints_spec = [FixAtoms(indices=[0])]
    assert cm_tok._spec_token() == tok_a
    cm_tok.constraints_spec = [FixAtoms(indices=[1])]
    assert cm_tok._spec_token() != tok_a

    # Negative FixAtoms indices + FixCartesian mask at 1e14 Å coordinates.
    h2_c = h2_equilibrium_molecule.copy()
    h2_c.positions += 1e14
    h2_c.set_constraint([FixAtoms(indices=[-1]), FixCartesian(0, mask=(True, False, False))])
    assert list(np.flatnonzero(linear_frozen_mask(h2_c).ravel())) == [0, 3, 4, 5]


def test_holonomic_projections_force_constraints_and_harmonic_bond_fd_forces() -> None:
    from ase.constraints import FixBondLengths

    from famex.constraints import (
        apply_ase_energy_constraints,
        apply_ase_force_constraints,
        has_nonlinear_holonomic_constraints,
        project_holonomic_perpendicular_force,
        project_holonomic_tangent,
    )

    atoms = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    hb = HarmonicBondASEConstraint(indices=[0, 1], r0=0.8, k=12.0)
    atoms.set_constraint(hb)
    assert has_nonlinear_holonomic_constraints(atoms) is False
    assert apply_ase_energy_constraints(atoms, 1.0) == pytest.approx(1.0 + 0.5 * 12.0 * 0.2**2)

    # Verify HarmonicBondASEConstraint forces match central-FD energy gradient to <1e-9
    f_analytic = apply_ase_force_constraints(atoms, np.zeros((3, 3)))
    delta = 1e-6
    f_fd = np.zeros((3, 3))
    for i in range(3):
        for c in range(3):
            p_plus = atoms.copy()
            p_plus.positions[i, c] += delta
            p_minus = atoms.copy()
            p_minus.positions[i, c] -= delta
            f_fd[i, c] = -(
                hb.adjust_potential_energy(p_plus) - hb.adjust_potential_energy(p_minus)
            ) / (2.0 * delta)
    np.testing.assert_allclose(f_analytic, f_fd, atol=1e-9)

    atoms.set_constraint([FixAtoms(indices=[0]), FixInternals(bonds=[[1.0, [0, 1]]])])
    assert has_nonlinear_holonomic_constraints(atoms) is True
    atoms_fix = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    atoms_fix.set_constraint(FixAtoms(indices=[0]))
    zero_t = project_holonomic_tangent(
        atoms_fix, np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    np.testing.assert_allclose(zero_t, 0.0, atol=1e-12)

    h2_fb = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    h2_fb.set_constraint(FixBondLengths([(0, 1)]))
    np.testing.assert_allclose(
        project_holonomic_tangent(h2_fb, np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
        0.0,
        atol=1e-12,
    )

    t_vec = project_holonomic_tangent(
        atoms_fix, np.array([1.0, 2.0, 3.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert float(np.linalg.norm(t_vec)) == pytest.approx(1.0, abs=1e-12)
    assert t_vec[4] == pytest.approx(1.0, abs=1e-12)
    perp_f = project_holonomic_perpendicular_force(
        atoms_fix,
        np.array([[1.0, 1.0, 1.0], [2.0, 3.0, 4.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    np.testing.assert_allclose(perp_f[0], 0.0, atol=1e-12)
    assert perp_f[1, 0] == pytest.approx(2.0, abs=1e-12)
    assert abs(perp_f[1, 1]) < 1e-12
    assert perp_f[1, 2] == pytest.approx(4.0, abs=1e-12)

    # Regression: ConstraintManager must not short-circuit on a partial subset match.
    from famex.core.constraint_manager import ConstraintManager

    mgr = ConstraintManager("fix 0; fix 1")
    a1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mgr.apply_constraints(a1)
    a2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    a2.set_constraint(FixAtoms(indices=[0]))
    applied = mgr.apply_constraints(a2)
    assert len(applied) == 2 and {int(c.get_indices()[0]) for c in applied} == {0, 1}

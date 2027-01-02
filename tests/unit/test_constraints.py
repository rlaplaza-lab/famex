from __future__ import annotations

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import (
    FixAtoms,
    FixBondLengths,
    FixCartesian,
    FixInternals,
    Hookean,
    dict2constraint,
)

from famex.constraints import (
    HarmonicAngleASEConstraint,
    HarmonicBondASEConstraint,
    is_external_lab_tether,
    parse_constraints,
)
from famex.constraints.constraints import linear_frozen_mask
from famex.core.constraint_manager import ConstraintManager
from famex.potentials.mock_potential import MockCalculator
from tests.helpers import assert_central_fd_grad, h2_atoms, water_simple_atoms


def _h2o2() -> Atoms:
    return Atoms(
        "H2O2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.4, 0.0], [2.0, 1.4, 0.5]],
    )


class TestConstraintParsing:
    @pytest.mark.parametrize(
        ("spec", "expected_cls", "expected_indices", "expected_k"),
        [
            ("fix 0", FixAtoms, [0], None),
            ("fix 0,2", FixAtoms, [0, 2], None),
            ("harmonic_bond 0,1 k=5.0", HarmonicBondASEConstraint, [0, 1], 5.0),
            ("harmonic_bond 0,2 k=2.5", HarmonicBondASEConstraint, [0, 2], 2.5),
        ],
    )
    def test_parse_fixed_and_harmonic_bond(
        self,
        h2o_molecule: Atoms,
        spec: str,
        expected_cls: type,
        expected_indices: list[int],
        expected_k: float | None,
    ) -> None:
        constraints = parse_constraints(spec, h2o_molecule.copy())
        assert len(constraints) == 1
        assert isinstance(constraints[0], expected_cls)
        c = constraints[0]
        actual = list(c.get_indices()) if isinstance(c, FixAtoms) else list(c.indices)
        assert actual == expected_indices
        if expected_k is not None:
            assert c.k == expected_k

    def test_parse_fixinternals_constraints(self, h2o_molecule: Atoms) -> None:
        for spec in (
            "fixinternals_bond 0,1 value=1.2",
            "fixinternals_angle 1,0,2 value=104.5",
            "fixinternals_dihedral 0,1,2,3 value=180.0",
            "fixinternals_dihedral 0,1,2,3 value=-60.0",
        ):
            constraints = parse_constraints(spec, _h2o2())
            assert len(constraints) == 1
            assert isinstance(constraints[0], FixInternals)

        combined = parse_constraints(
            "fixinternals_bond 0,1 value=1.0; fixinternals_bond 0,2 value=1.0",
            h2o_molecule.copy(),
        )
        assert len(combined) == 1
        assert isinstance(combined[0], FixInternals)

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            ("fixinternals_bond 0,1 val=1.5", "Unknown option"),
            ("harmonic_bond 0,1 k=-5.0", "Force constant must be positive"),
            ("harmonic_bond 0,1 k=5.0 k=2.0", "Duplicate option"),
            ("fixinternals_bond 0,1 value=1.0 value=1.2", "Duplicate option"),
            ("fix 0,5", "out of range"),
            ("invalid 0,1", "Unknown constraint type"),
            ("fixinternals_bond 0,1 value=nan", "must be finite"),
            ("fixinternals_angle 0,1,2 value=inf", "must be finite"),
            ("fixinternals_bond 0,1 value=0.0", "must be positive"),
            ("fixinternals_bond 0,1 value=-1.2", "must be positive"),
            ("fixinternals_bond 0,1,2 value=1.0", "requires exactly"),
            ("fixinternals_angle 0,1 value=90.0", "requires exactly"),
            ("fixinternals_dihedral 0,1,2 value=90.0", "requires exactly"),
            ("harmonic_angle 0,1 k=2.0", "requires exactly 3"),
            ("fixinternals_dihedral 0,1,2,3 value=500.0", r"-360.*360"),
        ],
    )
    def test_parse_constraints_rejects_invalid_specs(self, spec: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_constraints(spec, _h2o2())


class TestHarmonicConstraintInternals:
    def test_bond_reference_periodic_rejection_position_hookean_and_shuffle(
        self, h2o_molecule: Atoms
    ) -> None:
        atoms = h2o_molecule.copy()
        c = parse_constraints("harmonic_bond 0,1 k=5.0", atoms)[0]
        assert isinstance(c, HarmonicBondASEConstraint)
        assert abs(c.r0 - float(np.linalg.norm(atoms.positions[1] - atoms.positions[0]))) < 1e-10

        periodic = Atoms(
            "H2",
            positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        with pytest.raises(ValueError, match="non-periodic"):
            parse_constraints("harmonic_bond 0,1 k=10.0", periodic)

        ase_constraints = parse_constraints("harmonic_position 0,2 k=10.0", h2o_molecule.copy())
        assert len(ase_constraints) == 2
        assert all(isinstance(ac, Hookean) for ac in ase_constraints)

        bond = HarmonicBondASEConstraint([0, 2], r0=1.0, k=5.0)
        bond.index_shuffle(h2o_molecule, [2, 1, 0])
        assert bond.indices == [2, 0]

        angle = HarmonicAngleASEConstraint([1, 0, 2], theta0=1.8, k=5.0)
        angle.index_shuffle(h2o_molecule, [2, 0, 1])
        assert angle.indices == [2, 1, 0]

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

        def _angle_energy_grad(pos: np.ndarray) -> tuple[float, np.ndarray]:
            work = atoms.copy()
            work.set_positions(pos)
            f = np.zeros_like(pos)
            constraint.adjust_forces(work, f)
            return float(constraint.adjust_potential_energy(work)), -f

        assert_central_fd_grad(_angle_energy_grad, positions, rtol=1e-5, atol=1e-5)

        atoms.set_constraint([])
        i, j, k = constraint.indices
        r1, r2 = positions[i] - positions[j], positions[k] - positions[j]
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

        linear = Atoms("OCO", positions=[[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        folded = Atoms("OCO", positions=[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        bent_target = HarmonicAngleASEConstraint([0, 1, 2], theta0=np.pi / 2, k=4.0)
        for geom in (linear, folded):
            f_kick = np.zeros((3, 3))
            bent_target.adjust_forces(geom, f_kick)
            assert np.all(np.isfinite(f_kick))
            assert np.linalg.norm(f_kick) > 0.0
            np.testing.assert_allclose(f_kick.sum(axis=0), 0.0, atol=1e-12)
            stepped = geom.copy()
            stepped.positions += 1e-2 * f_kick / np.linalg.norm(f_kick)
            assert bent_target.adjust_potential_energy(
                stepped
            ) < bent_target.adjust_potential_energy(geom)

        linear_target = HarmonicAngleASEConstraint([0, 1, 2], theta0=np.pi, k=4.0)
        f_eq = np.zeros((3, 3))
        linear_target.adjust_forces(linear, f_eq)
        np.testing.assert_allclose(f_eq, 0.0, atol=1e-12)


class TestParseConstraintsFunction:
    def test_parse_constraints_input_types_and_logging(
        self, h2o_molecule: Atoms, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert len(parse_constraints("fix 0", h2o_molecule.copy())) == 1
        assert (
            len(parse_constraints(["fix 0", "harmonic_bond 1,2 k=5.0"], h2o_molecule.copy())) == 2
        )
        res = parse_constraints([FixAtoms(indices=[0, 1])], h2o_molecule.copy())
        assert len(res) == 1
        assert isinstance(res[0], FixAtoms)

        with pytest.raises(ValueError, match="Unsupported constraint specification"):
            parse_constraints([123, "fix 0"], h2o_molecule.copy())  # type: ignore[list-item]
        with pytest.raises(TypeError, match="Unsupported constraint specification type: dict"):
            parse_constraints({"fix": [0, 1]}, h2o_molecule.copy())  # type: ignore[arg-type]

        with caplog.at_level("INFO", logger="famex.constraints.constraints"):
            result = parse_constraints(
                "fix 0; harmonic_bond 1,2 k=5.0", h2o_molecule.copy(), verbose=1
            )
        assert [type(c) for c in result] == [HarmonicBondASEConstraint, FixAtoms]
        assert "Applied constraints" in caplog.text

        caplog.clear()
        with caplog.at_level("INFO", logger="famex.constraints.constraints"):
            result_quiet = parse_constraints("fix 0", h2o_molecule.copy(), verbose=0)
        assert len(result_quiet) == 1
        assert isinstance(result_quiet[0], FixAtoms)
        assert "Applied constraints" not in caplog.text

    def test_constraint_idempotence_across_multi_structure_strategies(self) -> None:
        from famex.core.explorer import Explorer

        reactant, product = h2_atoms(0.7), h2_atoms(1.4)
        minima_res = Explorer(
            [reactant, product],
            backend="mock",
            target="minima",
            strategy="interpolate",
            constraints="harmonic_bond 0,1 k=5.0",
        ).run(npoints=3, steps=2, fmax=0.5)
        assert all(len(img.constraints) == 1 for img in minima_res["optimized_atoms"])

        gsm_res = Explorer(
            [reactant, product],
            backend="mock",
            target="ts",
            strategy="growing_string",
            constraints="harmonic_bond 0,1 k=5.0",
        ).run(npoints=5, steps=3, fmax=0.5, optimize_endpoints=True, refine_ts=False)
        assert all(len(img.constraints) == 1 for img in gsm_res["trajectory"])
        assert len(gsm_res["optimized_atoms"].constraints) == 1

    def test_harmonic_constraint_copy_preserves_manager_token_idempotency(
        self, water_c2v: Atoms
    ) -> None:
        h2 = h2_atoms(1.0)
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

        atoms_u = h2_atoms()
        user_c = MagicMock(name="user_c", adjust_positions=MagicMock())
        atoms_u.set_constraint([user_c])
        mc1 = MagicMock(name="mc1", adjust_positions=MagicMock())
        mc2 = MagicMock(name="mc2", adjust_positions=MagicMock())
        mgr_u = ConstraintManager(constraints_spec=[mc1])
        applied1 = mgr_u.apply_constraints(atoms_u)
        assert len(applied1) == 2
        assert applied1[0] is user_c
        assert applied1[1] is not mc1
        assert mgr_u.apply_constraints(atoms_u) == applied1
        mgr_u.constraints_spec = [mc2]
        applied2 = mgr_u.apply_constraints(atoms_u)
        assert len(applied2) == 2
        assert applied2[0] is user_c
        assert applied2[1] is not applied1[1]
        assert applied2[1] is not mc2


def test_constraint_manager_rollback_none_stripping_and_duplicate_signature() -> None:
    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    user_fix = FixAtoms(indices=[0])
    atoms.set_constraint([user_fix])

    mgr = ConstraintManager("fix 0")
    mgr.apply_constraints(atoms)
    assert len(atoms.constraints) == 2

    prev_constraints = list(atoms.constraints)
    mgr.constraints_spec = "unknown_type 0"
    with pytest.raises(ValueError, match="Unknown constraint type"):
        mgr.apply_constraints(atoms)
    assert atoms.constraints == prev_constraints

    mgr.constraints_spec = None
    assert mgr.apply_constraints(atoms) == [user_fix]
    assert atoms.constraints == [user_fix]

    mgr2 = ConstraintManager("fix 0")
    mgr2.apply_constraints(atoms)
    copied = atoms.copy()
    mgr2.apply_constraints(copied)
    assert len(copied.constraints) == 2

    ConstraintManager("fix 1").apply_constraints(copied)
    fix_sets = [sorted(int(i) for i in c.get_indices()) for c in copied.constraints]
    assert [0] in fix_sets
    assert [1] in fix_sets

    shared_fix = FixAtoms(indices=[0])
    atoms_a, atoms_b, atoms_c = h2_atoms(), h2_atoms(), h2_atoms()
    atoms_a.set_constraint([shared_fix])
    atoms_c.set_constraint([shared_fix])
    shared_mgr = ConstraintManager([shared_fix])
    assert len(shared_mgr.apply_constraints(atoms_a)) == 2
    assert not getattr(shared_fix, "_famex_managed", False)
    shared_mgr.apply_constraints(atoms_b)
    assert ConstraintManager(None).apply_constraints(atoms_c) == [shared_fix]
    shared_mgr.constraints_spec = None
    assert shared_mgr.apply_constraints(atoms_a) == [shared_fix]

    # >32 token eviction must not double managed constraints on re-apply.
    cm_evict = ConstraintManager("fix 0")
    atoms_cm = Atoms("H40", positions=[[float(i), 0.0, 0.0] for i in range(40)])
    cm_evict.apply_constraints(atoms_cm)
    atoms_cm.set_constraint([dict2constraint(c.todict()) for c in atoms_cm.constraints])
    for idx in range(1, 36):
        cm_evict.constraints_spec = f"fix {idx}"
        cm_evict.apply_constraints(atoms_cm)
    cm_evict.constraints_spec = "fix 0"
    cm_evict.apply_constraints(atoms_cm)
    assert len(atoms_cm.constraints) == 1


def test_hookean_two_atom_spring_is_not_lab_tether() -> None:
    from famex.analysis.frequency import FrequencyAnalysis

    pair_spring = Hookean(a1=0, a2=1, rt=1.0, k=10.0)
    point_tether = Hookean(a1=0, a2=[0.0, 0.0, 0.0], k=10.0)
    plane_tether = Hookean(a1=0, a2=(0.0, 0.0, 1.0, 0.0), k=10.0)

    assert is_external_lab_tether(pair_spring) is False
    assert is_external_lab_tether(point_tether) is True
    assert is_external_lab_tether(plane_tether) is True

    for constraint, expected in ((pair_spring, False), (point_tether, True)):
        h2 = h2_atoms()
        h2.set_constraint(constraint)
        assert (
            FrequencyAnalysis(
                h2, calculator=MockCalculator(), respect_constraints=True, verbose=0
            )._has_lab_tether
            is expected
        )


def test_fixinternals_warnings_dedup_conflict_and_ordering(
    caplog: pytest.LogCaptureFixture,
) -> None:
    water = water_simple_atoms()
    with pytest.raises(ValueError, match="harmonic_angle"):
        parse_constraints("fixinternals_angle 1,0,2 value=180.0", water.copy())

    with caplog.at_level(logging.WARNING, logger="famex.constraints"):
        parse_constraints("fixinternals_angle 1,0,2 value=1.8", water.copy())
    assert any("degrees" in rec.getMessage().lower() for rec in caplog.records)

    w_ang = water_simple_atoms()
    parse_constraints("fixinternals_angle 1,0,2 value=104.5", w_ang)
    assert any(isinstance(c, FixInternals) for c in w_ang.constraints)
    assert not any(isinstance(c, FixAtoms) for c in w_ang.constraints)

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
            water_simple_atoms(),
        )


def test_shuffle_constraint_indices_python_bool_list() -> None:
    from famex.constraints.constraints import _shuffle_constraint_indices
    from famex.utils.validation import validate_unique_index_list

    assert _shuffle_constraint_indices([0, 2], n_atoms=3, ind=[True, False, True]) == [0, 1]
    with pytest.raises(ValueError, match="entries must be integers"):
        validate_unique_index_list([np.bool_(True)], None, name="Atom", allow_empty=True)
    for bad_seq in ("", "01", b"01"):
        with pytest.raises(ValueError, match="sequence of integer indices"):
            validate_unique_index_list(bad_seq, None, name="Atom", allow_empty=True)

    mgr = ConstraintManager("harmonic_position 0 k=10.0")
    s1 = h2_atoms()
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
    assert len(hookeans) == 1
    assert len(fixed) == 1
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

    def _hb_energy_grad(pos: np.ndarray) -> tuple[float, np.ndarray]:
        work = atoms.copy()
        work.set_positions(pos)
        return float(hb.adjust_potential_energy(work)), -apply_ase_force_constraints(
            work, np.zeros((3, 3))
        )

    assert_central_fd_grad(_hb_energy_grad, atoms.get_positions(), rtol=1e-9, atol=1e-9)

    atoms.set_constraint([FixAtoms(indices=[0]), FixInternals(bonds=[[1.0, [0, 1]]])])
    assert has_nonlinear_holonomic_constraints(atoms) is True
    atoms_fix = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    atoms_fix.set_constraint(FixAtoms(indices=[0]))
    zero_t = project_holonomic_tangent(
        atoms_fix, np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    np.testing.assert_allclose(zero_t, 0.0, atol=1e-12)

    h2_fb = h2_atoms(1.0)
    h2_fb.set_constraint(FixBondLengths([(0, 1)]))
    np.testing.assert_allclose(
        project_holonomic_tangent(h2_fb, np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
        0.0,
        atol=1e-12,
    )

    # Unequal masses: geometric tangent projection must remove pure bond stretch (not mass-weighted).
    hf_fb = Atoms("HF", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    hf_fb.set_constraint(FixBondLengths([(0, 1)]))
    np.testing.assert_allclose(
        project_holonomic_tangent(hf_fb, np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
        0.0,
        atol=1e-12,
    )

    # Single-angle FixInternals evaluated at a linear (180 deg) geometry must not produce NaN.
    linear_co2 = Atoms("OCO", positions=[[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]])
    linear_co2.set_constraint(FixInternals(angles_deg=[[120.0, [0, 1, 2]]]))
    f_proj = apply_ase_force_constraints(
        linear_co2, np.array([[0.1, 0.2, 0.0], [0.0, -0.4, 0.0], [-0.1, 0.2, 0.0]])
    )
    assert np.all(np.isfinite(f_proj))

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

    mgr = ConstraintManager("fix 0; fix 1")
    a1, a2 = h2_atoms(1.0), h2_atoms(1.0)
    mgr.apply_constraints(a1)
    a2.set_constraint(FixAtoms(indices=[0]))
    applied = mgr.apply_constraints(a2)
    assert len(applied) == 2
    assert {int(i) for c in applied for i in c.get_indices()} == {0, 1}


def test_harmonic_canonical_dedup_conflict_rollback_and_public_exports() -> None:
    from famex.constraints import (
        CONSTRAINT_TANGENT_NORM_FLOOR,
        MANAGED_CONSTRAINT_ATTR,
        MANAGED_CONSTRAINT_TOKEN_ATTR,
        SOFT_CONSTRAINT_TYPES,
        apply_holonomic_force_constraints,
        clone_constraint,
        has_external_lab_tether,
        is_nonlinear_holonomic_constraint,
        order_constraints_soft_first,
    )

    w = water_simple_atoms()
    for dedup_spec, expected_len, conflict_spec, err_match in (
        (
            "harmonic_bond 0,1 k=5.0; harmonic_bond 1,0 k=5.0",
            1,
            "harmonic_bond 0,1 k=5.0; harmonic_bond 1,0 k=9.0",
            "Conflicting harmonic_bond",
        ),
        (
            "harmonic_angle 1,0,2 k=3.0; harmonic_angle 2,0,1 k=3.0",
            1,
            "harmonic_angle 1,0,2 k=3.0; harmonic_angle 2,0,1 k=6.0",
            "Conflicting harmonic_angle",
        ),
        (
            "harmonic_position 0,1 k=4.0; harmonic_position 1 k=4.0",
            2,
            "harmonic_position 0 k=4.0; harmonic_position 0 k=8.0",
            "Conflicting harmonic_position",
        ),
    ):
        assert len(parse_constraints(dedup_spec, w.copy())) == expected_len
        with pytest.raises(ValueError, match=err_match):
            parse_constraints(conflict_spec, w.copy())

    u_atoms = h2_atoms(1.0)
    user_fix = FixAtoms(indices=[0])
    u_atoms.set_constraint([user_fix])
    cm = ConstraintManager("fix 0")
    cm.apply_constraints(h2_atoms(1.0))
    with pytest.raises(ValueError, match="Unknown constraint type"):
        cm.set_spec_for_atoms("bogus 0", [u_atoms])
    assert not getattr(user_fix, MANAGED_CONSTRAINT_ATTR, False)
    assert u_atoms.constraints == [user_fix]
    ConstraintManager(None).apply_constraints(u_atoms)
    assert u_atoms.constraints == [user_fix]

    assert CONSTRAINT_TANGENT_NORM_FLOOR > 0.0
    assert isinstance(MANAGED_CONSTRAINT_ATTR, str)
    assert isinstance(MANAGED_CONSTRAINT_TOKEN_ATTR, str)
    assert HarmonicBondASEConstraint in SOFT_CONSTRAINT_TYPES
    hb = HarmonicBondASEConstraint([0, 1], r0=1.0, k=5.0)
    hk = Hookean(a1=0, a2=(0.0, 0.0, 0.0), k=5.0, rt=0.0)
    fa = FixAtoms(indices=[0])
    fi = FixInternals(bonds=[[1.0, [0, 1]]])
    assert is_nonlinear_holonomic_constraint(fi) is True
    assert is_nonlinear_holonomic_constraint(fa) is False
    assert has_external_lab_tether([hk]) is True
    assert has_external_lab_tether([hb]) is False
    assert order_constraints_soft_first([fa, hb]) == [hb, fa]
    setattr(hb, MANAGED_CONSTRAINT_ATTR, True)
    setattr(hb, MANAGED_CONSTRAINT_TOKEN_ATTR, ("tok",))
    cloned_kept = clone_constraint(hb, preserve_managed_tags=True)
    assert getattr(cloned_kept, MANAGED_CONSTRAINT_ATTR) is True
    assert getattr(cloned_kept, MANAGED_CONSTRAINT_TOKEN_ATTR) == ("tok",)
    cloned_stripped = clone_constraint(hb, preserve_managed_tags=False)
    assert not hasattr(cloned_stripped, MANAGED_CONSTRAINT_ATTR)
    assert not hasattr(cloned_stripped, MANAGED_CONSTRAINT_TOKEN_ATTR)

    # Zero-mass dummy atom with FixBondLengths must not divide by zero during force projection.
    dummy_pair = Atoms("XH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    dummy_pair.set_constraint(FixBondLengths([[0, 1]]))
    f_dummy = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]])
    apply_holonomic_force_constraints(dummy_pair, f_dummy)
    assert np.all(np.isfinite(f_dummy))

    w_hol = water_simple_atoms()
    w_hol.set_constraint([fa, hb])
    f_hol = np.ones((3, 3))
    apply_holonomic_force_constraints(w_hol, f_hol)
    np.testing.assert_allclose(f_hol[0], 0.0)
    np.testing.assert_allclose(f_hol[1], 1.0)


@pytest.mark.parametrize(
    "spec",
    [
        "fix 0",
        "harmonic_position 0 k=4.0",
        "harmonic_bond 0,1 k=5.0",
        "harmonic_angle 0,1,2 k=3.0",
        "fixinternals_bond 0,1",
        "fixinternals_angle 0,1,2",
        "fixinternals_dihedral 0,1,2,3",
    ],
)
def test_all_seven_cli_constraint_types_numerical_force_projection(spec: str) -> None:
    """Numerical force-projection & soft-restraint check across all 7 CLI constraint types."""
    from famex.constraints import apply_ase_force_constraints, apply_holonomic_force_constraints

    atoms = Atoms(
        "C4",
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0], [2.2, 1.8, 1.3]],
    )
    parse_constraints(spec, atoms)
    atoms.positions[0] += np.array([0.08, -0.05, 0.03])
    atoms.positions[3] += np.array([-0.04, 0.06, -0.07])

    raw_f = np.array(
        [[1.2, -0.7, 0.5], [-0.4, 1.1, -0.9], [0.8, -0.3, 0.6], [-1.6, -0.1, -0.2]],
        dtype=float,
    )
    ase_f = apply_ase_force_constraints(atoms, raw_f)
    holo_f = raw_f.copy()
    apply_holonomic_force_constraints(atoms, holo_f)

    if spec.startswith("harmonic_"):
        np.testing.assert_allclose(holo_f, raw_f, atol=1e-12)
        assert float(np.linalg.norm(ase_f - raw_f)) > 1e-3
    else:
        np.testing.assert_allclose(ase_f, holo_f, atol=1e-12)
        again = holo_f.copy()
        apply_holonomic_force_constraints(atoms, again)
        np.testing.assert_allclose(again, holo_f, atol=1e-12)
        if spec == "fix 0":
            np.testing.assert_allclose(holo_f[0], 0.0, atol=1e-12)
            np.testing.assert_allclose(holo_f[1:], raw_f[1:], atol=1e-12)
        elif spec == "fixinternals_bond 0,1":
            u = atoms.positions[1] - atoms.positions[0]
            u /= np.linalg.norm(u)
            assert abs(float(np.dot(holo_f[1] - holo_f[0], u))) < 1e-10
        else:
            assert float(np.linalg.norm(holo_f - raw_f)) > 1e-6


def test_repeated_fix_specs_merge_and_multi_freeze_fast_path() -> None:
    """Repeated fix specs emit a single FixAtoms; multi-freeze skips alternating sweep."""
    from famex.constraints import apply_holonomic_force_constraints

    atoms = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    parsed = parse_constraints("fix 0; fix 0; fix 2", atoms)
    assert len(parsed) == 1
    assert isinstance(parsed[0], FixAtoms)
    assert parsed[0].get_indices().tolist() == [0, 2]
    parsed_again = parse_constraints("fix 0", atoms)
    assert len(parsed_again) == 1
    assert parsed_again[0].get_indices().tolist() == [0, 2]

    atoms.set_constraint([FixAtoms(indices=[0]), FixCartesian(1, mask=[True, False, True])])
    f = np.ones((3, 3), dtype=float)
    apply_holonomic_force_constraints(atoms, f)
    np.testing.assert_allclose(f[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(f[1], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(f[2], [1.0, 1.0, 1.0])


def test_constraint_manager_preserves_user_fix_atoms_across_lifecycle() -> None:
    """User-owned FixAtoms([0]) survives fresh apply, spec change, None, and clear-then-readd."""
    from famex.constraints import MANAGED_CONSTRAINT_ATTR

    mgr = ConstraintManager("fix 0")
    other = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    mgr.apply_constraints(other)

    # Fresh Atoms with user-owned FixAtoms([0]) after applying to another structure.
    fresh = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    user_fix = FixAtoms(indices=[0])
    fresh.set_constraint([user_fix])
    mgr.apply_constraints(fresh)
    assert user_fix in fresh.constraints
    assert getattr(user_fix, MANAGED_CONSTRAINT_ATTR, False) is False

    # Spec replacement must keep user-owned FixAtoms([0]) untouched.
    mgr.constraints_spec = "fix 1"
    mgr.apply_constraints(fresh)
    assert user_fix in fresh.constraints
    assert getattr(user_fix, MANAGED_CONSTRAINT_ATTR, False) is False
    assert len(fresh.constraints) == 2
    assert {int(i) for c in fresh.constraints for i in c.get_indices()} == {0, 1}

    mgr.set_spec_for_atoms("fix 2", [fresh])
    assert user_fix in fresh.constraints
    assert getattr(user_fix, MANAGED_CONSTRAINT_ATTR, False) is False
    assert {int(i) for c in fresh.constraints for i in c.get_indices()} == {0, 2}

    # constraints_spec=None strips managed constraints without touching user-owned FixAtoms([0]).
    fresh_unmanaged = Atoms("H3", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    user_fix_unmanaged = FixAtoms(indices=[0])
    fresh_unmanaged.set_constraint([user_fix_unmanaged])
    assert ConstraintManager(None).apply_constraints(fresh_unmanaged) == [user_fix_unmanaged]
    assert fresh_unmanaged.constraints == [user_fix_unmanaged]

    mgr.constraints_spec = None
    assert mgr.apply_constraints(fresh) == [user_fix]
    assert fresh.constraints == [user_fix]

    # Clear-then-readd preserves user-owned FixAtoms([0]) across reapplication and second clear.
    mgr.constraints_spec = "fix 0"
    mgr.apply_constraints(fresh)
    assert user_fix in fresh.constraints
    assert getattr(user_fix, MANAGED_CONSTRAINT_ATTR, False) is False
    assert len(fresh.constraints) == 2

    mgr.constraints_spec = None
    assert mgr.apply_constraints(fresh) == [user_fix]
    assert fresh.constraints == [user_fix]


def test_apply_holonomic_force_constraints_coupled_solvers_and_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify exact <1e-12 coupled holonomic projections, idempotence, and max-sweep warning."""
    import math

    from ase.constraints import FixBondLengths, FixCom

    from famex.constraints import apply_holonomic_force_constraints

    def _assert_projected_and_idempotent(atoms: Atoms, raw_forces: np.ndarray) -> np.ndarray:
        projected = raw_forces.copy()
        apply_holonomic_force_constraints(atoms, projected)
        for constraint in atoms.constraints:
            check = projected.copy()
            constraint.adjust_forces(atoms, check)
            assert float(np.max(np.abs(check - projected))) < 1e-12
        again = projected.copy()
        apply_holonomic_force_constraints(atoms, again)
        assert float(np.max(np.abs(again - projected))) < 1e-12
        return projected

    # 1. FixAtoms + FixInternals on HOOH.
    hooh = _h2o2()
    d01 = float(hooh.get_distance(0, 1))
    d12 = float(hooh.get_distance(1, 2))
    ang012 = float(hooh.get_angle(0, 1, 2))
    dih0123 = float(hooh.get_dihedral(0, 1, 2, 3))
    hooh.set_constraint(
        [
            FixAtoms(indices=[0]),
            FixInternals(
                bonds=[[d01, [0, 1]], [d12, [1, 2]]],
                angles_deg=[[ang012, [0, 1, 2]]],
                dihedrals_deg=[[dih0123, [0, 1, 2, 3]]],
            ),
        ]
    )
    f_hooh = np.array(
        [[1.3, -0.7, 0.5], [-0.9, 1.1, -0.4], [0.6, -1.2, 0.8], [-0.5, 0.3, -1.1]],
        dtype=float,
    )
    proj_hooh = _assert_projected_and_idempotent(hooh, f_hooh)
    assert float(np.max(np.abs(proj_hooh[0]))) < 1e-12

    # 2. FixAtoms + FixInternals on acute-angle H2O (30 deg).
    theta = math.radians(30.0)
    acute_h2o = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [0.96 * math.cos(theta), 0.96 * math.sin(theta), 0.0],
        ],
    )
    acute_h2o.set_constraint(
        [
            FixAtoms(indices=[1]),
            FixInternals(
                bonds=[[0.96, [0, 1]], [0.96, [0, 2]]],
                angles_deg=[[30.0, [1, 0, 2]]],
            ),
        ]
    )
    f_acute = np.array([[1.2, -0.8, 0.4], [-0.6, 0.9, -0.3], [0.5, 1.1, -0.7]], dtype=float)
    proj_acute = _assert_projected_and_idempotent(acute_h2o, f_acute)
    assert float(np.max(np.abs(proj_acute[1]))) < 1e-12

    # 3. FixInternals + FixCom on HOOH.
    hooh_com = _h2o2()
    hooh_com.set_constraint(
        [
            FixInternals(bonds=[[d01, [0, 1]]], angles_deg=[[ang012, [0, 1, 2]]]),
            FixCom(),
        ]
    )
    proj_com = _assert_projected_and_idempotent(hooh_com, f_hooh)
    assert float(np.max(np.abs(np.sum(proj_com, axis=0)))) < 1e-12

    # 4. FixBondLengths + FixAtoms on HOOH.
    hooh_bl = _h2o2()
    hooh_bl.set_constraint([FixBondLengths([(0, 1), (1, 2)]), FixAtoms(indices=[0])])
    proj_bl = _assert_projected_and_idempotent(hooh_bl, f_hooh)
    assert float(np.max(np.abs(proj_bl[0]))) < 1e-12
    masses = hooh_bl.get_masses()
    for a, b in ((0, 1), (1, 2)):
        rel_acc = proj_bl[a] / masses[a] - proj_bl[b] / masses[b]
        bond_vec = hooh_bl.positions[a] - hooh_bl.positions[b]
        assert abs(float(np.dot(rel_acc, bond_vec))) < 1e-12

    # 5. Non-converging custom holonomic constraints emit WARNING on max sweeps.
    class _FlippingHolo:
        def __init__(self, col: int) -> None:
            self._col = col

        def adjust_forces(self, _atoms: Atoms, forces: np.ndarray) -> None:
            forces[0, self._col] = -forces[0, self._col]

    nonconv = h2_atoms()
    nonconv.set_constraint([_FlippingHolo(0), _FlippingHolo(1)])
    with caplog.at_level(logging.WARNING, logger="famex.constraints.constraints"):
        apply_holonomic_force_constraints(nonconv, np.ones((2, 3), dtype=float))
    assert any(
        rec.levelname == "WARNING" and "did not converge" in rec.getMessage()
        for rec in caplog.records
    )


def test_holonomic_dof_exhaustion_emits_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Exhausting all 3N DOFs via FixAtoms + FixInternals emits warnings on setup and projection."""
    from famex.constraints import apply_holonomic_force_constraints

    hooh = Atoms(
        "H2O2",
        positions=[
            [0.0, 0.0, 0.0],
            [1.45, 0.0, 0.0],
            [-0.25, 0.93, 0.0],
            [1.70, -0.35, 0.86],
        ],
    )
    # 4 atoms -> 12 DOFs; FixAtoms([0, 1]) (6 DOFs) + FixInternals (6 TR + 1 dihedral) = rank 12.
    with caplog.at_level(logging.WARNING, logger="famex.constraints.constraints"):
        parse_constraints("fix 0,1; fixinternals_dihedral 2,0,1,3", hooh, verbose=0)
    assert any(
        rec.levelname == "WARNING" and "zero free degrees of freedom" in rec.getMessage()
        for rec in caplog.records
    )

    # Direct ASE attachment bypassing parse_constraints also warns on exact projection.
    caplog.clear()
    direct = hooh.copy()
    direct.set_constraint(
        [
            FixAtoms(indices=[0, 1]),
            FixInternals(dihedrals_deg=[[direct.get_dihedral(2, 0, 1, 3), [2, 0, 1, 3]]]),
        ]
    )
    forces = np.array(
        [[0.5, -0.4, 0.2], [-0.3, 0.6, -0.1], [0.7, 0.3, -0.5], [-0.2, -0.4, 0.8]], dtype=float
    )
    with caplog.at_level(logging.WARNING, logger="famex.constraints.constraints"):
        apply_holonomic_force_constraints(direct, forces)
    assert float(np.linalg.norm(forces)) < 1e-13
    assert any(
        rec.levelname == "WARNING" and "zero free degrees of freedom" in rec.getMessage()
        for rec in caplog.records
    )

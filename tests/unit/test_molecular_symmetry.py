"""Tests for libmolsymm 2.0 force/Hessian projection wiring."""

from __future__ import annotations

import molsymm
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from famex.analysis.hessian import HessianCalculator
from famex.analysis.symmetry import (
    MolecularSymmetry,
    MolecularSymmetryPolicy,
    SymmetryHandler,
    _principal_axis_lab,
    endpoints_share_point_group_axis,
    unwrap_symmetry_calculator,
)
from famex.analysis.symmetry_fd import (
    build_symmetry_displacement_set,
    evaluate_symmetry_reduced_hessian,
)
from famex.core.explorer import Explorer
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper


@pytest.fixture
def near_c2v_water() -> Atoms:
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.001, 0.7572, -0.4692],
            [-0.001, -0.7572, -0.4692],
        ],
    )


@pytest.fixture
def methane_td() -> Atoms:
    return Atoms(
        "CHHHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.6276, 0.6276, 0.6276],
            [-0.6276, -0.6276, 0.6276],
            [-0.6276, 0.6276, -0.6276],
            [0.6276, -0.6276, -0.6276],
        ],
    )


def test_auto_detects_c2v_without_moving_atoms(water_c2v: Atoms) -> None:
    original = water_c2v.get_positions().copy()
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    assert sym.resolved_point_group == "C2v"
    assert sym.should_project is True
    np.testing.assert_allclose(water_c2v.get_positions(), original)


def test_auto_projects_asymmetric_forces(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    forces = np.array(
        [[0.0, 0.0, 0.1], [0.05, 0.02, -0.05], [0.0, -0.02, -0.05]],
        dtype=np.float64,
    )
    projected = sym.project_forces(water_c2v, forces)
    assert abs(float(projected[1, 0] + projected[2, 0])) < 1e-8
    assert abs(float(projected[1, 0] - projected[2, 0])) < 1e-8
    assert np.linalg.norm(projected - forces) > 1e-6


def test_user_point_group_projects_geometry(near_c2v_water: Atoms) -> None:
    before = near_c2v_water.get_positions().copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-2),
        atoms_list=[near_c2v_water],
    )
    assert sym.resolved_point_group == "C2v"
    assert sym.should_project is True
    assert np.linalg.norm(near_c2v_water.get_positions() - before) > 0.0


def test_user_point_group_mismatch_raises(water_c2v: Atoms) -> None:
    with pytest.raises(ValueError, match="not compatible with point group 'Td'"):
        MolecularSymmetry(
            MolecularSymmetryPolicy(point_group="Td"),
            atoms_list=[water_c2v],
        )


def test_symmetry_disabled_passthrough(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(enabled=False),
        atoms_list=[water_c2v],
    )
    assert sym.should_project is False
    forces = np.arange(9, dtype=np.float64).reshape(3, 3)
    np.testing.assert_allclose(sym.project_forces(water_c2v, forces), forces)


def test_principal_axis_follows_rotated_water(water_c2v: Atoms) -> None:
    rotated = water_c2v.copy()
    rotated.rotate(90, "x")
    analysis = molsymm.analyze(
        np.asarray(rotated.get_atomic_numbers()),
        rotated.get_positions(),
        primary=1e-3,
    )
    assert str(analysis.point_group) == "C2v"
    axis = _principal_axis_lab(rotated, analysis)
    assert axis is not None
    expected = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    assert abs(float(np.dot(axis, expected))) > 0.99


def test_endpoints_compatible_same_water(water_c2v: Atoms) -> None:
    other = water_c2v.copy()
    other.translate([1.0, 0.0, 0.0])
    assert endpoints_share_point_group_axis(water_c2v, other) is True


def test_endpoints_incompatible_water_and_methane(water_c2v: Atoms, methane_td: Atoms) -> None:
    assert endpoints_share_point_group_axis(water_c2v, methane_td) is False


def test_path_symmetry_requires_shared_axis(water_c2v: Atoms) -> None:
    aligned = MolecularSymmetry(
        MolecularSymmetryPolicy(),
        atoms_list=[water_c2v, water_c2v.copy()],
        is_path=True,
    )
    assert aligned.should_project is True

    rotated = water_c2v.copy()
    rotated.rotate(90, "x")
    assert endpoints_share_point_group_axis(water_c2v, rotated) is False
    mismatched = MolecularSymmetry(
        MolecularSymmetryPolicy(),
        atoms_list=[water_c2v, rotated],
        is_path=True,
    )
    assert mismatched.should_project is False


def test_explorer_wrapper_projects_forces(water_c2v: Atoms) -> None:
    explorer = Explorer(water_c2v.copy(), backend="mock", symmetry=True, verbose=0)
    atoms = explorer.atoms_list[0]
    explorer._create_and_attach_calculator(atoms)
    assert isinstance(atoms.calc, SymmetryCalculatorWrapper)
    assert explorer.molecular_symmetry.resolved_point_group == "C2v"

    atoms.calc = SymmetryCalculatorWrapper(EMT(), explorer.molecular_symmetry)
    forces = atoms.get_forces()
    assert abs(float(forces[1, 0] + forces[2, 0])) < 1e-5


def test_explorer_symmetry_false_skips_wrapper(water_c2v: Atoms) -> None:
    explorer = Explorer(water_c2v.copy(), backend="mock", symmetry=False, verbose=0)
    atoms = explorer.atoms_list[0]
    explorer._create_and_attach_calculator(atoms)
    assert not isinstance(atoms.calc, SymmetryCalculatorWrapper)
    assert explorer.molecular_symmetry.should_project is False


def test_symmetry_reduced_fd_hessian_has_positive_sign_and_matches_cartesian(
    water_c2v: Atoms,
) -> None:
    """Regression: symmetry-reduced FD Hessian must match +H_fd (not -H_fd)."""
    atoms_raw = water_c2v.copy()
    raw_calc = EMT()
    atoms_raw.calc = raw_calc
    h_cartesian = HessianCalculator(
        atoms_raw, raw_calc, delta=0.005, verbose=0
    ).calculate_numerical_hessian()

    atoms_sym = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-3),
        atoms_list=[atoms_sym],
    )
    wrapped = SymmetryCalculatorWrapper(EMT(), sym)
    atoms_sym.calc = wrapped
    h_sym = HessianCalculator(
        atoms_sym, wrapped, delta=0.005, verbose=0
    ).calculate_numerical_hessian()

    expected = sym.project_hessian(atoms_raw, h_cartesian)
    np.testing.assert_allclose(h_sym, expected, atol=1e-2, rtol=1e-2)
    # Verify sign is definitely +H, not -H (trace/diagonal should match sign)
    assert float(np.sum(h_sym * expected)) > 0.0


def test_fd_hessian_unwraps_symmetry_wrapper_for_displaced_evals(water_c2v: Atoms) -> None:
    """Regression: explicit point-group wrapper must not crash on 5point/ASE FD displacements."""
    atoms = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-4),
        atoms_list=[atoms],
    )
    wrapped = SymmetryCalculatorWrapper(EMT(), sym)
    atoms.calc = wrapped

    # 5-point FD skips symmetry_fd and runs displaced Cartesian evaluations directly
    h_5pt_wrapped = HessianCalculator(
        atoms, wrapped, delta=0.005, method="5point", verbose=0
    ).calculate_numerical_hessian()
    h_5pt_raw = HessianCalculator(
        water_c2v.copy(), EMT(), delta=0.005, method="5point", verbose=0
    ).calculate_numerical_hessian()
    np.testing.assert_allclose(
        h_5pt_wrapped,
        sym.project_hessian(water_c2v, h_5pt_raw),
        atol=1e-5,
        rtol=1e-5,
    )


def test_molecular_symmetry_init_does_not_mutate_first_structure_on_failure(
    near_c2v_water: Atoms,
) -> None:
    first = near_c2v_water.copy()
    before = first.get_positions().copy()
    incompatible = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.5, 0.0]])
    with pytest.raises(ValueError, match="not compatible"):
        MolecularSymmetry(
            MolecularSymmetryPolicy(point_group="C2v", primary=1e-2),
            atoms_list=[first, incompatible],
        )
    np.testing.assert_allclose(first.get_positions(), before)


def test_symmetry_handler_validation_and_strip() -> None:
    handler = SymmetryHandler(point_group="  C2v  ")
    assert handler.point_group == "C2v"
    assert handler.symmetry_number == 2

    for bad_sigma in (0, -2, True, False):
        with pytest.raises(ValueError, match="positive integer"):
            SymmetryHandler(symmetry_number=bad_sigma)  # type: ignore[arg-type]


def test_unwrap_symmetry_calculator_handles_wrappers_and_mocks(water_c2v: Atoms) -> None:
    from unittest.mock import MagicMock

    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    raw = EMT()
    wrapped = SymmetryCalculatorWrapper(raw, sym)
    assert unwrap_symmetry_calculator(wrapped) is raw

    mock_calc = MagicMock()
    assert unwrap_symmetry_calculator(mock_calc) is mock_calc


def test_build_symmetry_displacement_set_returns_none_when_subgroup_fails(
    water_c2v: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    sym.resolved_point_group = "NonExistentGroup"
    ds = build_symmetry_displacement_set(water_c2v, delta=0.005, molecular_symmetry=sym)
    assert ds is None


def test_evaluate_symmetry_reduced_hessian_batch_validation(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    ds = build_symmetry_displacement_set(water_c2v, delta=0.005, molecular_symmetry=sym)
    assert ds is not None

    seen_properties: list[list[str] | None] = []

    class _ShortBatchCalc:
        def calculate_batch(self, atoms_list, properties=None):
            seen_properties.append(properties)
            return [{"forces": np.zeros((len(water_c2v), 3))}]

    with pytest.raises(RuntimeError, match="expected"):
        evaluate_symmetry_reduced_hessian(
            water_c2v, ds, calculator=_ShortBatchCalc(), batch=True, molecular_symmetry=sym
        )
    assert seen_properties == [["forces"]]

    class _MissingForcesBatchCalc:
        def calculate_batch(self, atoms_list, properties=None):
            return [{} for _ in atoms_list]

    with pytest.raises(RuntimeError, match="Missing forces"):
        evaluate_symmetry_reduced_hessian(
            water_c2v, ds, calculator=_MissingForcesBatchCalc(), batch=True, molecular_symmetry=sym
        )

    class _NanForcesBatchCalc:
        def calculate_batch(self, atoms_list, properties=None):
            return [{"forces": np.full((len(water_c2v), 3), np.nan)} for _ in atoms_list]

    with pytest.raises(RuntimeError, match="non-finite"):
        evaluate_symmetry_reduced_hessian(
            water_c2v, ds, calculator=_NanForcesBatchCalc(), batch=True, molecular_symmetry=sym
        )


def test_subset_indices_skip_symmetry_projection_without_crash(water_c2v: Atoms) -> None:
    from famex.analysis.frequency import FrequencyAnalysis
    from famex.analysis.hessian_energy import EnergyBasedHessianCalculator

    atoms_sym = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-3),
        atoms_list=[atoms_sym],
    )
    wrapped = SymmetryCalculatorWrapper(EMT(), sym)

    h_raw = HessianCalculator(
        water_c2v.copy(), EMT(), delta=0.005, indices=[0, 1], verbose=0
    ).calculate_numerical_hessian()

    h_ase_sym = HessianCalculator(
        atoms_sym.copy(), wrapped, delta=0.005, indices=[0, 1], verbose=0
    ).calculate_numerical_hessian()
    assert h_ase_sym.shape == (6, 6)
    np.testing.assert_allclose(h_ase_sym, h_raw, atol=1e-6, rtol=1e-6)

    h_5pt_sym = HessianCalculator(
        atoms_sym.copy(), wrapped, delta=0.005, method="5point", indices=[0, 1], verbose=0
    ).calculate_numerical_hessian()
    h_5pt_raw = HessianCalculator(
        water_c2v.copy(), EMT(), delta=0.005, method="5point", indices=[0, 1], verbose=0
    ).calculate_numerical_hessian()
    assert h_5pt_sym.shape == (6, 6)
    np.testing.assert_allclose(h_5pt_sym, h_5pt_raw, atol=1e-6, rtol=1e-6)

    h_energy_sym = EnergyBasedHessianCalculator(
        atoms_sym.copy(), wrapped, delta=0.005, indices=[0, 1], verbose=0
    ).calculate_energy_hessian()
    assert h_energy_sym.shape == (6, 6)
    np.testing.assert_allclose(h_energy_sym, h_raw, atol=1e-2, rtol=1e-2)

    class _BatchEMT(EMT):
        supports_batch_evaluation = True

        def calculate_batch(self, atoms_list, properties=None):
            out = []
            for at in atoms_list:
                c = at.copy()
                c.calc = EMT()
                out.append({"forces": c.get_forces()})
            return out

    wrapped_batch = SymmetryCalculatorWrapper(_BatchEMT(), sym)
    fa_batch = FrequencyAnalysis(
        atoms_sym.copy(), wrapped_batch, delta=0.005, indices=[0, 1], verbose=0
    )
    h_batch_sym = fa_batch.calculate_hessian(method="batch")
    assert h_batch_sym is not None and h_batch_sym.shape == (6, 6)
    np.testing.assert_allclose(h_batch_sym, h_raw, atol=1e-6, rtol=1e-6)


def test_permuted_full_indices_apply_symmetry_projection_in_canonical_order(
    water_c2v: Atoms,
) -> None:
    atoms_sym = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-3),
        atoms_list=[atoms_sym],
    )
    wrapped = SymmetryCalculatorWrapper(EMT(), sym)

    h_canon = HessianCalculator(
        atoms_sym.copy(), wrapped, delta=0.005, method="5point", indices=[0, 1, 2], verbose=0
    ).calculate_numerical_hessian()

    perm_atoms = [2, 0, 1]
    h_perm = HessianCalculator(
        atoms_sym.copy(), wrapped, delta=0.005, method="5point", indices=perm_atoms, verbose=0
    ).calculate_numerical_hessian()

    coord_perm = [3 * a + c for a in perm_atoms for c in range(3)]
    np.testing.assert_allclose(h_perm, h_canon[np.ix_(coord_perm, coord_perm)], atol=1e-8)


def test_rejected_path_symmetry_does_not_mutate_user_geometry(near_c2v_water: Atoms) -> None:
    img0 = near_c2v_water.copy()
    img1 = near_c2v_water.copy()
    img1.rotate(90, "x")
    pos0_before = img0.get_positions().copy()
    pos1_before = img1.get_positions().copy()

    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-2),
        atoms_list=[img0, img1],
        is_path=True,
    )
    assert sym.should_project is False
    np.testing.assert_allclose(img0.get_positions(), pos0_before)
    np.testing.assert_allclose(img1.get_positions(), pos1_before)


def test_symmetry_fd_unconstrained_under_fix_atoms(water_c2v: Atoms) -> None:
    from ase.constraints import FixAtoms

    atoms_free = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-3),
        atoms_list=[atoms_free],
    )
    ds = build_symmetry_displacement_set(atoms_free, delta=0.005, molecular_symmetry=sym)
    assert ds is not None
    h_free = evaluate_symmetry_reduced_hessian(
        atoms_free, ds, calculator=EMT(), batch=False, molecular_symmetry=sym
    )

    atoms_fixed = atoms_free.copy()
    atoms_fixed.set_constraint(FixAtoms(indices=[0, 1]))
    h_fixed = evaluate_symmetry_reduced_hessian(
        atoms_fixed, ds, calculator=EMT(), batch=False, molecular_symmetry=sym
    )
    np.testing.assert_allclose(h_fixed, h_free, atol=1e-10, rtol=1e-10)


def test_explorer_load_structure_refreshes_symmetry(water_c2v: Atoms) -> None:
    chiral = Atoms(
        "CHClFBr",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.09],
            [1.6, 0.0, -0.4],
            [-0.7, 1.2, -0.4],
            [-0.8, -1.5, -0.5],
        ],
    )
    exp = Explorer(water_c2v.copy(), backend="mock", symmetry=True)
    assert exp.molecular_symmetry.resolved_point_group == "C2v"
    exp.load_structure(chiral)
    assert exp.molecular_symmetry.resolved_point_group == "C1"
    assert exp.calculator_manager.molecular_symmetry is exp.molecular_symmetry

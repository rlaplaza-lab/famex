"""Tests for libmolsymm force/Hessian projection wiring."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import EnergyBasedHessianCalculator, HessianCalculator
from famex.analysis.symmetry import (
    MolecularSymmetry,
    MolecularSymmetryPolicy,
    build_symmetry_displacement_set,
    detect_symmetry_from_atoms,
    endpoints_share_point_group_axis,
    evaluate_symmetry_reduced_hessian,
    get_point_group_symmetry_number,
    resolve_symmetry,
    unwrap_symmetry_calculator,
)
from famex.core.explorer import Explorer
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from tests.helpers import BatchEMTCalculator, ConstantForceCalculator, h2_atoms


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
    assert detect_symmetry_from_atoms(near_c2v_water, primary=1e-6) == (2, "C2v")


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


def test_endpoints_share_point_group_axis_rejects_rotated_and_mismatched(
    water_c2v: Atoms, methane_molecule: Atoms
) -> None:
    translated = water_c2v.copy()
    translated.translate([1.0, 0.0, 0.0])
    assert endpoints_share_point_group_axis(water_c2v, translated) is True
    assert endpoints_share_point_group_axis(water_c2v, methane_molecule) is False

    # Rotated C2v, D2h, and Cs endpoints must be rejected (not fooled by convex blend).
    rotated_water = water_c2v.copy()
    rotated_water.rotate(90, "x")
    assert endpoints_share_point_group_axis(water_c2v, rotated_water) is False

    ch2f2 = Atoms(
        "CH2F2",
        positions=[[0, 0, 0], [0.6, 0, 0.9], [-0.6, 0, 0.9], [0, 0.8, -0.9], [0, -0.8, -0.9]],
    )
    for angle in (45, 90):
        rot = ch2f2.copy()
        rot.rotate(angle, "z")
        assert endpoints_share_point_group_axis(ch2f2, rot) is False

    eth = Atoms(
        "C2H4",
        positions=[
            [0, 0, 0.67],
            [0, 0, -0.67],
            [0.92, 0, 1.23],
            [-0.92, 0, 1.23],
            [0.92, 0, -1.23],
            [-0.92, 0, -1.23],
        ],
    )
    eth_rot = eth.copy()
    eth_rot.rotate(90, "x")
    assert endpoints_share_point_group_axis(eth, eth_rot) is False
    eth_stretched = eth.copy()
    eth_stretched.positions[:, 2] *= 1.15
    assert endpoints_share_point_group_axis(eth, eth_stretched) is True

    ch2clf = Atoms(
        "CH2ClF",
        positions=[[0, 0, 0], [0.6, 0.9, 0], [0.6, -0.9, 0], [-1.5, 0, 0.5], [0.5, 0, -1.2]],
    )
    ch2clf_rot = ch2clf.copy()
    ch2clf_rot.rotate(90, "z")
    assert endpoints_share_point_group_axis(ch2clf, ch2clf_rot) is False

    assert (
        MolecularSymmetry(
            MolecularSymmetryPolicy(), atoms_list=[water_c2v, water_c2v.copy()], is_path=True
        ).should_project
        is True
    )
    assert (
        MolecularSymmetry(
            MolecularSymmetryPolicy(), atoms_list=[water_c2v, rotated_water], is_path=True
        ).should_project
        is False
    )


def test_explorer_wrapper_projects_forces_and_4d_hessian(water_c2v: Atoms) -> None:
    explorer = Explorer(water_c2v.copy(), backend="mock", symmetry=True, verbose=0)
    atoms = explorer.atoms_list[0]
    explorer._create_and_attach_calculator(atoms)
    assert isinstance(atoms.calc, SymmetryCalculatorWrapper)
    assert explorer.molecular_symmetry.resolved_point_group == "C2v"

    asym_forces = np.array([[0.0, 0.0, 0.1], [0.5, 0.2, -0.05], [0.0, -0.2, -0.05]])
    raw = ConstantForceCalculator(asym_forces)
    atoms.calc = SymmetryCalculatorWrapper(raw, explorer.molecular_symmetry)
    forces = atoms.get_forces()
    assert not np.allclose(forces, asym_forces)
    np.testing.assert_allclose(
        forces, explorer.molecular_symmetry.project_forces(atoms, asym_forces)
    )

    # 4D (N, 3, N, 3) Hessian returned by underlying calculator is coerced and projected cleanly.
    raw_h4 = np.arange(81, dtype=float).reshape(3, 3, 3, 3)
    raw.get_hessian = lambda _a=None: raw_h4  # type: ignore[method-assign]
    proj_h = atoms.calc.get_hessian(atoms)
    assert proj_h.shape == (9, 9)
    np.testing.assert_allclose(
        proj_h, explorer.molecular_symmetry.project_hessian(atoms, raw_h4.reshape(9, 9))
    )


def test_explorer_symmetry_false_skips_wrapper(water_c2v: Atoms) -> None:
    explorer = Explorer(water_c2v.copy(), backend="mock", symmetry=False, verbose=0)
    atoms = explorer.atoms_list[0]
    explorer._create_and_attach_calculator(atoms)
    assert not isinstance(atoms.calc, SymmetryCalculatorWrapper)
    assert explorer.molecular_symmetry.should_project is False


def test_symmetry_reduced_fd_hessian_has_positive_sign_and_matches_cartesian(
    water_c2v: Atoms,
) -> None:
    """Regression: symmetry-reduced FD Hessian matches +H_fd with fewer force evaluations."""
    counts = {"raw": 0, "sym": 0}

    def _counting_emt(key: str) -> EMT:
        calc = EMT()
        orig = calc.get_forces

        def _wrapped(atoms=None):
            counts[key] += 1
            return orig(atoms)

        calc.get_forces = _wrapped  # type: ignore[method-assign]
        return calc

    raw_calc = _counting_emt("raw")
    h_cartesian = HessianCalculator(
        water_c2v.copy(), raw_calc, delta=0.005, verbose=0
    ).calculate_numerical_hessian()

    atoms_sym = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-3), atoms_list=[atoms_sym]
    )
    wrapped = SymmetryCalculatorWrapper(_counting_emt("sym"), sym)
    h_sym = HessianCalculator(
        atoms_sym, wrapped, delta=0.005, verbose=0
    ).calculate_numerical_hessian()

    assert counts["sym"] < counts["raw"]
    expected = sym.project_hessian(water_c2v, h_cartesian)
    np.testing.assert_allclose(h_sym, expected, atol=1e-2, rtol=1e-2)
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


def test_resolve_symmetry_validation_and_strip() -> None:
    assert resolve_symmetry(point_group="  C2v  ") == (2, "C2v")

    for bad_sigma in (0, -2, True, False):
        with pytest.raises(ValueError, match="positive integer"):
            resolve_symmetry(symmetry_number=bad_sigma)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown point group"):
        resolve_symmetry(point_group="invalid")
    with pytest.raises(ValueError, match="Unknown point group"):
        resolve_symmetry(symmetry_number=2, point_group="invalid")


def test_unwrap_symmetry_calculator_handles_wrappers_and_mocks(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    raw = EMT()
    wrapped = SymmetryCalculatorWrapper(raw, sym)
    assert unwrap_symmetry_calculator(wrapped) is raw

    mock_calc = MagicMock()
    assert unwrap_symmetry_calculator(mock_calc) is mock_calc


def test_build_symmetry_displacement_set_at_step_and_subgroup_failure(
    water_c2v: Atoms,
) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    ds = build_symmetry_displacement_set(water_c2v, delta=0.005, molecular_symmetry=sym)
    assert ds is not None
    ds_half = ds.at_step(0.0025)
    assert ds_half is not None
    assert ds_half.n == ds.n

    sym.resolved_point_group = "NonExistentGroup"
    assert build_symmetry_displacement_set(water_c2v, delta=0.005, molecular_symmetry=sym) is None


def test_evaluate_symmetry_reduced_hessian_batch_validation(water_c2v: Atoms) -> None:
    sym = MolecularSymmetry(MolecularSymmetryPolicy(), atoms_list=[water_c2v])
    ds = build_symmetry_displacement_set(water_c2v, delta=0.005, molecular_symmetry=sym)
    assert ds is not None
    h_ref = evaluate_symmetry_reduced_hessian(
        water_c2v, ds, calculator=EMT(), batch=False, molecular_symmetry=sym
    )

    # Malformed batch payloads (wrong length or missing forces) fall back to serial EMT cleanly.
    class _FallbackBatchCalc(EMT):
        supports_batch_evaluation = True

        def __init__(self, factory) -> None:
            super().__init__()
            self._factory = factory
            self.seen_properties: list[list[str] | None] = []

        def calculate_batch(self, atoms_list, properties=None):
            self.seen_properties.append(list(properties) if properties is not None else None)
            return self._factory(atoms_list, len(water_c2v))

    for bad_factory in (
        lambda atoms_list, n: [{"forces": np.zeros((n, 3))}],
        lambda atoms_list, _n: [{} for _ in atoms_list],
    ):
        calc_fb = _FallbackBatchCalc(bad_factory)
        h_fb = evaluate_symmetry_reduced_hessian(
            water_c2v, ds, calculator=calc_fb, batch=True, molecular_symmetry=sym
        )
        assert calc_fb.seen_properties == [["forces"]]
        np.testing.assert_allclose(h_fb, h_ref, atol=1e-10, rtol=1e-10)

    # Non-finite forces returned by batch evaluation raise RuntimeError immediately.
    class _NanBatchCalc:
        supports_batch_evaluation = True

        def calculate_batch(self, atoms_list, properties=None):
            return [{"forces": np.full((len(water_c2v), 3), np.nan)} for _ in atoms_list]

    with pytest.raises(RuntimeError, match="non-finite"):
        evaluate_symmetry_reduced_hessian(
            water_c2v, ds, calculator=_NanBatchCalc(), batch=True, molecular_symmetry=sym
        )


@pytest.mark.parametrize(
    ("mode", "tol"),
    [("central", 1e-6), ("5point", 1e-6), ("energy", 1e-2), ("batch", 1e-6)],
)
def test_subset_indices_skip_symmetry_projection_without_crash(
    water_c2v: Atoms, mode: str, tol: float
) -> None:
    atoms_sym = water_c2v.copy()
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-3),
        atoms_list=[atoms_sym],
    )
    base_method = "5point" if mode == "5point" else "central"
    h_ref = HessianCalculator(
        water_c2v.copy(), EMT(), delta=0.005, method=base_method, indices=[0, 1], verbose=0
    ).calculate_numerical_hessian()

    if mode == "energy":
        h_sym = EnergyBasedHessianCalculator(
            atoms_sym.copy(),
            SymmetryCalculatorWrapper(EMT(), sym),
            delta=0.005,
            indices=[0, 1],
            verbose=0,
        ).calculate_energy_hessian()
    elif mode == "batch":
        h_sym = FrequencyAnalysis(
            atoms_sym.copy(),
            SymmetryCalculatorWrapper(BatchEMTCalculator(), sym),
            delta=0.005,
            indices=[0, 1],
            verbose=0,
        ).calculate_hessian(method="batch")
    else:
        h_sym = HessianCalculator(
            atoms_sym.copy(),
            SymmetryCalculatorWrapper(EMT(), sym),
            delta=0.005,
            method=mode,
            indices=[0, 1],
            verbose=0,
        ).calculate_numerical_hessian()

    assert h_sym is not None
    assert h_sym.shape == (6, 6)
    np.testing.assert_allclose(h_sym, h_ref, atol=tol, rtol=tol)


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


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("C1v", "Cs"), ("c1h", "Cs"), ("S1", "Cs"), ("S2", "Ci")],
)
def test_schoenflies_aliases_canonicalize(alias: str, canonical: str) -> None:
    assert get_point_group_symmetry_number(alias) == 1
    assert resolve_symmetry(point_group=alias) == (1, canonical)


def test_isotope_symmetry_breaking_and_linear_endpoints(water_c2v: Atoms) -> None:
    hdo = water_c2v.copy()
    masses = hdo.get_masses()
    masses[2] = 2.01410177811
    hdo.set_masses(masses)
    assert detect_symmetry_from_atoms(hdo, distinguish_isotopes=True) == (1, "Cs")
    assert detect_symmetry_from_atoms(hdo, distinguish_isotopes=False) == (2, "C2v")

    h2_a, h2_b, h2_rot = h2_atoms(0.74, axis="z"), h2_atoms(0.80, axis="z"), h2_atoms(0.74)
    assert endpoints_share_point_group_axis(h2_a, h2_b) is True
    assert endpoints_share_point_group_axis(h2_a, h2_rot) is False


def test_symmetry_rolls_back_constrained_failure_and_midrun_deactivation(water_c2v: Atoms) -> None:
    """Constrained symmetrization failure rolls back positions; _symmetrize failure resets C1."""
    water = water_c2v.copy()
    water.positions[1, 1] += 2e-3
    orig_pos = water.positions.copy()
    water.set_constraint(FixAtoms(indices=[1]))
    sym = MolecularSymmetry(
        MolecularSymmetryPolicy(point_group="C2v", primary=1e-2), atoms_list=[water]
    )
    assert (sym.resolved_point_group, sym.symmetry_number, sym.should_project) == ("C1", 1, False)
    np.testing.assert_allclose(water.positions, orig_pos)

    auto_sym = MolecularSymmetry(MolecularSymmetryPolicy(primary=1e-4), atoms_list=[water_c2v])
    assert auto_sym.active is True
    assert auto_sym.resolved_point_group == "C2v"
    broken = water_c2v.copy()
    broken.positions[1] += [0.4, 0.3, -0.2]
    forces = np.ones((3, 3), dtype=np.float64)
    np.testing.assert_allclose(auto_sym.project_forces(broken, forces), forces)
    assert (auto_sym.active, auto_sym.resolved_point_group, auto_sym.symmetry_number) == (
        False,
        "C1",
        1,
    )


def test_point_group_symmetry_numbers_and_resolver(
    caplog: pytest.LogCaptureFixture, water_c2v: Atoms
) -> None:
    import logging

    from famex.analysis.symmetry import logger as symmetry_logger

    # fmt: off
    expected = {
        "C1": 1, "Cs": 1, "Ci": 1, "C2v": 2, "C3": 3, "C3v": 3, "C6v": 6,
        "C2h": 2, "C4h": 4, "D2": 4, "D3": 6, "D2h": 4, "D3h": 6, "D6h": 12,
        "D3d": 6, "D6d": 12, "S4": 2, "S6": 3, "S8": 4, "T": 12, "Th": 12,
        "Td": 12, "O": 24, "Oh": 24, "I": 60, "Ih": 60, "Cinfv": 1, "Dinfh": 2,
    }
    # fmt: on
    for pg, sigma in expected.items():
        assert get_point_group_symmetry_number(pg) == sigma
    with pytest.raises(ValueError, match="Unknown point group"):
        get_point_group_symmetry_number("unknown")

    with caplog.at_level(logging.WARNING, logger=symmetry_logger.name):
        assert resolve_symmetry() == (1, "C1")
    assert "C1 symmetry" in caplog.text
    assert resolve_symmetry(symmetry_number=12)[0] == 12
    assert resolve_symmetry(point_group="C2v") == (2, "C2v")
    assert resolve_symmetry(point_group="c2v") == (2, "C2v")
    assert resolve_symmetry(point_group="Dinfh") == (2, "Dinfh")
    assert resolve_symmetry(point_group="d∞h") == (2, "Dinfh")
    assert detect_symmetry_from_atoms(water_c2v) == (2, "C2v")
    assert resolve_symmetry(atoms=water_c2v) == (2, "C2v")


def test_noisy_methane_and_tolerance_dependent_water_symmetry(
    near_c2v_water: Atoms,
) -> None:
    """Default 0.05 A thermo tolerance detects Td on noisy CH4; tolerance toggles near-C2v H2O."""
    import math

    c = 1.087 / math.sqrt(3.0)
    noisy_ch4 = Atoms(
        "CH4",
        positions=[
            [0.0, 0.0, 0.0],
            [c, c, c],
            [c, -c, -c],
            [-c, c, -c],
            [-c, -c, c],
        ],
    )
    rng = np.random.default_rng(42)
    noisy_ch4.positions += rng.normal(scale=1e-3, size=noisy_ch4.positions.shape)
    assert resolve_symmetry(atoms=noisy_ch4) == (12, "Td")

    perturbed = near_c2v_water.copy()
    perturbed.positions[1, 1] += 0.003
    assert resolve_symmetry(atoms=perturbed, symmetry_tolerance=1e-5) == (1, "Cs")
    assert resolve_symmetry(atoms=perturbed, symmetry_tolerance=1e-2) == (2, "C2v")


def test_order_mismatch_fallback_emits_warning_and_returns_c1(
    water_c2v: Atoms,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inconsistent molsymm group order triggers _analyze_validated None and C1 warning fallback."""
    import logging
    from types import SimpleNamespace

    import molsymm

    from famex.analysis.symmetry import _analyze_validated
    from famex.analysis.symmetry import logger as symmetry_logger

    bad_analysis = SimpleNamespace(point_group="C2v", order=2, symmetry_number=2)
    monkeypatch.setattr(molsymm, "analyze", lambda *_a, **_kw: bad_analysis)

    assert _analyze_validated(water_c2v) is None
    with caplog.at_level(logging.WARNING, logger=symmetry_logger.name):
        sigma, pg = detect_symmetry_from_atoms(water_c2v)
    assert sigma == 1
    assert pg == "C1"
    assert any(
        rec.levelname == "WARNING" and "inconsistent point-group order" in rec.getMessage()
        for rec in caplog.records
    )


def test_thermo_symmetry_tolerance_noise_and_asymmetry_boundaries() -> None:
    """Pin realistic noise recovery and asymmetry-rejection regimes of 0.05 Å thermo default."""
    from ase.build import molecule

    from famex.analysis.physics_constants import DEFAULT_THERMO_SYMMETRY_TOLERANCE

    assert np.isclose(DEFAULT_THERMO_SYMMETRY_TOLERANCE, 0.05)

    # Realistic optimization noise (1e-3 to 5e-3 Å) recovers exact point groups under default 0.05 Å.
    for name, expected in (
        ("CH4", (12, "Td")),
        ("C6H6", (12, "D6h")),
        ("NH3", (3, "C3v")),
        ("H2O", (2, "C2v")),
    ):
        for noise in (1e-3, 5e-3):
            atoms = molecule(name)
            atoms.positions = atoms.positions + np.random.default_rng(42).normal(
                0.0, noise, atoms.positions.shape
            )
            assert resolve_symmetry(atoms=atoms) == expected

    # Genuine asymmetry larger than 0.05 Å is rejected (returns Cs, sigma=1).
    asym_large = Atoms(
        "OH2", positions=[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.817, 0.586, 0.0]]
    )
    assert resolve_symmetry(atoms=asym_large) == (1, "Cs")

    # Weak asymmetry inside the 0.05 Å window (0.04 Å) merges to C2v at default 0.05 Å
    # and is cleanly distinguished as Cs when tightening symmetry_tolerance=0.01 Å.
    asym_weak = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.797, 0.586, 0.0]])
    assert resolve_symmetry(atoms=asym_weak) == (2, "C2v")
    assert resolve_symmetry(atoms=asym_weak, symmetry_tolerance=0.01) == (1, "Cs")

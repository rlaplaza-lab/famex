"""Tests for analysis utility functions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import Hookean

from famex.analysis.utils import (
    compute_soft_constraint_hessian,
    embed_sub_hessian,
    get_calculator_property,
    has_calculator_property,
    validate_hessian,
    validate_indices,
)
from famex.constraints import HarmonicAngleASEConstraint
from famex.utils.hessian_ops import build_translation_rotation_basis, project_hessian


class TestValidateIndices:
    """Tests for validate_indices function."""

    @pytest.mark.parametrize(("raw", "expected"), [(None, [0, 1, 2]), ([0, 2], [0, 2])])
    def test_valid_indices(self, water_molecule, raw, expected):
        result = validate_indices(water_molecule, raw)
        assert result == expected
        if isinstance(raw, list):
            raw.append(1)
            assert result == expected

    @pytest.mark.parametrize(
        ("bad_indices", "match"),
        [
            ([], "non-empty"),
            ("not_a_list", "non-empty"),
            ([0, 1, 0], "duplicate"),
            ([-1], "outside 0..2"),
            ([3], "outside 0..2"),
            ([True], "integers"),
            ([False, 1], "integers"),
            ([0.5], "integers"),
        ],
    )
    def test_invalid_indices_raise(self, water_molecule, bad_indices, match):
        with pytest.raises(ValueError, match=match):
            validate_indices(water_molecule, bad_indices)

    def test_error_message_contains_invalid_indices(self, water_molecule):
        with pytest.raises(ValueError, match="index 5 is outside 0..2"):
            validate_indices(water_molecule, [0, 5, 10])


class TestGetCalculatorProperty:
    """Tests for get_calculator_property function."""

    @pytest.mark.parametrize("interface", ["implemented_properties", "get_"])
    @pytest.mark.parametrize("with_atoms", [False, True])
    def test_getter_interfaces(self, interface: str, with_atoms: bool):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]) if with_atoms else None
        calculator = MagicMock(spec=[])
        mock_fn = MagicMock(return_value="test_hessian")
        if interface == "implemented_properties":
            calculator.implemented_properties = ["hessian", "energy"]
            calculator.get_property = mock_fn
            expected_args = ("hessian", atoms) if with_atoms else ("hessian",)
        else:
            calculator.get_hessian = mock_fn
            expected_args = (atoms,) if with_atoms else ()

        assert get_calculator_property(calculator, "hessian", atoms=atoms) == "test_hessian"
        mock_fn.assert_called_once_with(*expected_args)

    def test_priority_order(self):
        calculator = MagicMock(spec=[])
        calculator.implemented_properties = ["hessian"]
        calculator.get_property = MagicMock(return_value="from_implemented")
        calculator.get_hessian = MagicMock(return_value="from_get_method")

        assert get_calculator_property(calculator, "hessian") == "from_implemented"
        calculator.get_property.assert_called_once()
        calculator.get_hessian.assert_not_called()

    def test_not_found_raises_or_returns_default(self):
        calculator = MagicMock(spec=[])
        calculator.calculate_hessian = MagicMock(return_value="ignored")
        assert has_calculator_property(calculator, "hessian") is False
        with pytest.raises(AttributeError, match="does not support property"):
            get_calculator_property(calculator, "hessian")
        assert get_calculator_property(calculator, "hessian", default="fallback") == "fallback"
        assert get_calculator_property(calculator, "hessian", default=None) is None


class TestHasCalculatorProperty:
    """Tests for has_calculator_property function."""

    @pytest.mark.parametrize(
        ("setup", "expected"),
        [
            (
                {"implemented_properties": ["hessian", "energy"], "get_property": MagicMock()},
                {"hessian": True, "energy": True, "forces": False},
            ),
            ({"implemented_properties": ["hessian"]}, {"hessian": False}),
            ({"get_hessian": MagicMock()}, {"hessian": True, "energy": False}),
            ({}, {"hessian": False, "energy": False}),
            (
                {
                    "implemented_properties": ["hessian"],
                    "get_property": MagicMock(),
                    "get_energy": MagicMock(),
                },
                {"hessian": True, "energy": True, "forces": False},
            ),
        ],
    )
    def test_property_detection(self, setup: dict[str, object], expected: dict[str, bool]):
        calculator = SimpleNamespace(**setup)
        for prop, flag in expected.items():
            assert has_calculator_property(calculator, prop) is flag

    def test_non_callable_and_non_iterable_guards(self):
        broken = SimpleNamespace(
            implemented_properties=None, get_property="not_callable", get_hessian=42
        )
        assert has_calculator_property(broken, "hessian") is False
        assert get_calculator_property(broken, "hessian", default="fallback") == "fallback"
        with pytest.raises(AttributeError, match="does not support property"):
            get_calculator_property(broken, "hessian")

        str_calc = SimpleNamespace(
            implemented_properties="hessian", get_property=lambda name, atoms=None: name
        )
        assert has_calculator_property(str_calc, "hessian") is False
        assert has_calculator_property(str_calc, "h") is False

        no_gp = SimpleNamespace(implemented_properties=["hessian"], get_property=None)
        assert has_calculator_property(no_gp, "hessian") is False


class TestValidateHessian:
    """Tests for validate_hessian function."""

    def test_validate_hessian_valid_and_slightly_asymmetric(self):
        hessian = np.eye(9) * 2.0
        res = validate_hessian(hessian)
        assert (res["is_valid"], res["is_symmetric"], res["has_nan"], res["has_inf"]) == (
            True,
            True,
            False,
            False,
        )
        assert res["shape"] == (9, 9)
        assert res["condition_number"] == pytest.approx(1.0, abs=1e-12)

        within_tol = hessian.copy()
        within_tol[0, 1] = 5e-6
        assert validate_hessian(within_tol, warn_on_issues=False)["is_symmetric"] is True

        slightly_asym = hessian.copy()
        slightly_asym[0, 1] = 5e-5
        asym_res = validate_hessian(slightly_asym, warn_on_issues=False)
        assert asym_res["is_symmetric"] is False
        assert asym_res["is_valid"] is False

        # check_conditioning=False skips eigendecomposition but still catches asymmetry
        no_cond = validate_hessian(slightly_asym, warn_on_issues=False, check_conditioning=False)
        assert (no_cond["is_symmetric"], no_cond["is_valid"], no_cond["is_well_conditioned"]) == (
            False,
            False,
            True,
        )

    @pytest.mark.parametrize(
        "bad",
        [np.zeros((9, 6)), np.zeros(9), np.zeros((3, 3, 3)), np.zeros((0, 0))],
    )
    def test_validate_hessian_invalid_shapes(self, bad: np.ndarray):
        results = validate_hessian(bad, warn_on_issues=False)
        assert results["is_valid"] is False
        assert results["shape"] == bad.shape

    @pytest.mark.parametrize(
        ("bad_val", "expected_nan", "expected_inf"),
        [(np.nan, True, False), (np.inf, False, True)],
    )
    def test_validate_hessian_with_nan_and_inf(
        self, bad_val: float, expected_nan: bool, expected_inf: bool
    ):
        h = np.eye(9) * 2.0
        h[0, 0] = bad_val
        res = validate_hessian(h, warn_on_issues=False)
        assert res["is_valid"] is False
        assert res["has_nan"] is expected_nan
        assert res["has_inf"] is expected_inf

    def test_validate_hessian_asymmetric_ill_conditioned_and_zero_eig(self):
        h_asym = np.eye(9) * 2.0
        h_asym[0, 1] = 0.1
        res_asym = validate_hessian(h_asym, tolerance_symmetry=1e-3, warn_on_issues=False)
        assert (bool(res_asym["is_symmetric"]), bool(res_asym["is_valid"])) == (False, False)
        assert res_asym["max_asymmetry"] == pytest.approx(0.1, abs=1e-12)

        h_ill = np.eye(9)
        h_ill[0, 0], h_ill[1, 1] = 1e20, 1e-20
        res_ill = validate_hessian(h_ill, max_condition_number=1e18, warn_on_issues=False)
        assert res_ill["condition_number"] > 1e18
        assert (res_ill["is_well_conditioned"], res_ill["is_valid"]) == (False, False)

        with patch("famex.analysis.utils.logger") as mock_logger:
            res_z = validate_hessian(np.zeros((9, 9)), warn_on_issues=True)
            assert "no non-zero vibrational eigenvalues" in str(mock_logger.warning.call_args[0][0])
        assert (res_z["is_valid"], res_z["has_nan"], res_z["has_inf"]) == (False, False, False)
        assert res_z["condition_number"] == float("inf")

    def test_validate_hessian_noise_and_warnings(self):
        hessian = np.eye(9) * 2.0
        res = validate_hessian(
            hessian, estimated_noise=0.02, force_noise_estimate=0.002, warn_on_issues=False
        )
        assert (bool(res["is_valid"]), res["estimated_noise"], res["force_noise_estimate"]) == (
            True,
            0.02,
            0.002,
        )

        h_asym = np.eye(9)
        h_asym[0, 1] = 0.1
        with patch("famex.analysis.utils.logger") as mock_logger:
            assert bool(validate_hessian(h_asym, tolerance_symmetry=1e-3)["is_symmetric"]) is False
            assert mock_logger.warning.called
            mock_logger.reset_mock()
            validate_hessian(hessian, warn_on_issues=False)
            mock_logger.warning.assert_not_called()

        for kwargs, expected_substr in (
            ({"estimated_noise": 0.02}, "noise"),
            ({"force_noise_estimate": 0.002}, "force noise"),
        ):
            with patch("famex.analysis.utils.logger") as mock_logger:
                validate_hessian(hessian, warn_on_issues=True, **kwargs)
                logged = " ".join(
                    str(c.args[0]).lower() for c in mock_logger.warning.call_args_list
                )
                assert expected_substr in logged

    def test_projected_condition_number_and_empty_vibrational_subspace(self):
        positions = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
        masses = np.array([16.0, 1.0, 1.0])
        hessian = project_hessian(
            np.eye(9) * 2.0, build_translation_rotation_basis(positions, masses)
        )
        assert validate_hessian(hessian, warn_on_issues=False)["condition_number"] > 1e10

        with patch("famex.analysis.utils.logger") as mock_logger:
            res_proj = validate_hessian(
                hessian, positions=positions, masses=masses, warn_on_issues=True
            )
            res_atom = validate_hessian(
                np.zeros((3, 3)),
                positions=np.zeros((1, 3)),
                masses=np.ones(1),
                warn_on_issues=True,
            )
            mock_logger.warning.assert_not_called()
        assert res_proj["condition_number"] == pytest.approx(1.0, abs=1e-10)
        assert bool(res_proj["is_valid"]) is True
        assert res_atom["condition_number"] == 0.0
        assert bool(res_atom["is_valid"]) is True


def test_embed_sub_hessian_and_compute_soft_constraint_hessian() -> None:
    sub = np.arange(1.0, 10.0).reshape(3, 3)
    full = embed_sub_hessian(sub, [1], n_atoms=3)
    assert full.shape == (9, 9)
    np.testing.assert_allclose(full[3:6, 3:6], sub)
    assert float(np.sum(np.abs(full[:3, :]))) == 0.0

    # Hookean + HarmonicAngleASEConstraint soft Hessians, full and partial indices
    water = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]])
    assert compute_soft_constraint_hessian(water) is None
    water.set_constraint(
        [
            Hookean(a1=0, a2=(0.0, 0.0, 0.0), k=6.0, rt=0.0),
            HarmonicAngleASEConstraint(indices=[1, 0, 2], theta0=float(np.pi / 2.0), k=4.0),
        ]
    )
    h_full = compute_soft_constraint_hessian(water)
    assert h_full is not None
    assert h_full.shape == (9, 9)
    np.testing.assert_allclose(h_full, h_full.T, atol=1e-10)
    assert h_full[0, 0] > 6.0

    h_partial = compute_soft_constraint_hessian(water, indices=[0, 1])
    assert h_partial is not None
    assert h_partial.shape == (6, 6)
    np.testing.assert_allclose(h_partial, h_full[:6, :6], atol=1e-10)
    h_empty = compute_soft_constraint_hessian(water, indices=[])
    assert h_empty is not None
    assert h_empty.shape == (0, 0)


def test_analysis_utils_public_helpers_and_exports() -> None:
    """Direct tests for famex.analysis.utils exported helpers (#58, #76)."""
    from ase.constraints import FixAtoms

    import famex.analysis.utils as au
    from famex.constraints import HarmonicBondASEConstraint
    from famex.optimizers.batched_opt import BatchedMLIPEvaluator

    for name in (
        "CopyableCalculator",
        "atom_indices_to_dofs",
        "unconstrained_atoms_copy",
        "displaced_atoms",
        "validate_adaptive_delta_params",
        "assemble_hessian_with_soft_constraints",
    ):
        assert name in au.__all__

    np.testing.assert_array_equal(au.atom_indices_to_dofs([0, 2]), [0, 1, 2, 6, 7, 8])

    water = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]])
    water.set_constraint(FixAtoms(indices=[0]))
    free = au.unconstrained_atoms_copy(water, positions=water.positions + 1.0)
    assert free.constraints == []
    np.testing.assert_allclose(free.positions, water.positions + 1.0)

    disp = au.displaced_atoms(water, 1, 2, 0.05)
    assert disp.constraints == []
    assert disp.positions[1, 2] == pytest.approx(0.05)
    assert water.positions[1, 2] == pytest.approx(0.0)

    assert au.validate_adaptive_delta_params((1e-4, 1e-2), 1e-3, 5) == (1e-4, 1e-2)
    with pytest.raises(ValueError, match="expected 2-element"):
        au.validate_adaptive_delta_params((1e-4,), 1e-3, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Richardson pairing"):
        au.validate_adaptive_delta_params((1e-2, 1.5e-2), 1e-3, 5)

    assert BatchedMLIPEvaluator(MagicMock()).evaluate_forces([]) == []
    batch_calc = MagicMock(supports_batch_evaluation=True)
    batch_calc.calculate_batch.side_effect = lambda imgs, properties: [
        {"forces": np.ones((len(a), 3))} for a in imgs
    ]
    forces = BatchedMLIPEvaluator(batch_calc, chunk_size=1).evaluate_forces([free, water])
    assert len(forces) == 2
    assert batch_calc.calculate_batch.call_count == 2
    np.testing.assert_allclose(forces[0], np.ones((3, 3)))
    np.testing.assert_allclose(
        forces[1], np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    )

    bad_calc = MagicMock(
        supports_batch_evaluation=True,
        calculate_batch=MagicMock(return_value=[{"forces": np.full((3, 3), np.nan)}]),
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        BatchedMLIPEvaluator(bad_calc).evaluate_forces([water])

    copy_calc = SimpleNamespace(
        get_forces=lambda atoms=None: np.zeros((1, 3)),
        get_potential_energy=lambda atoms=None, force_consistent=False: 0.0,
        copy=lambda: copy_calc,
    )
    assert isinstance(copy_calc, au.CopyableCalculator)

    # assemble_hessian_with_soft_constraints symmetrizes last after adding soft constraint Hessian
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2.set_constraint(HarmonicBondASEConstraint([0, 1], r0=0.74, k=6.0))
    raw_asym = np.eye(6)
    raw_asym[0, 1] = 0.2
    assembled = au.assemble_hessian_with_soft_constraints(h2, raw_asym)
    np.testing.assert_allclose(assembled, assembled.T, atol=1e-14)
    assert assembled[0, 1] == pytest.approx(0.1)
    assert assembled[0, 0] == pytest.approx(7.0, rel=1e-6)

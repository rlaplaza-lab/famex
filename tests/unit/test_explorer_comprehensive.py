from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.io import write as ase_write

import famex
from famex.core.charge_spin import extract_charge_spin_from_atoms as _extract_charge_spin
from famex.core.exceptions import StrategyNotFoundError
from famex.core.explorer import Explorer, compute_needs_hessian
from famex.core.registry import REGISTRY
from famex.io.structure_load import load_atoms_from_path
from famex.utils.validation import BackendError
from tests.constants import LOOSE_FMAX, QUICK_STEPS, VERY_LOOSE_FMAX
from tests.helpers import StandardTestAssertions


class TestExplorerInitialization:
    @pytest.mark.parametrize(
        ("atoms_input", "expected_length", "expected_index"),
        [
            ("single", 1, 0),
            ("list", 2, None),
        ],
    )
    def test_init_with_atoms(self, water_molecule, atoms_input, expected_length, expected_index):
        atoms = water_molecule
        if atoms_input == "single":
            input_atoms = atoms
        else:
            atoms2 = water_molecule.copy()
            input_atoms = [atoms, atoms2]

        explorer = Explorer(input_atoms, backend="mock")

        assert len(explorer.atoms_list) == expected_length
        assert explorer.backend == "mock"
        if expected_index is not None:
            assert explorer.atoms_list[expected_index] == atoms

    @pytest.mark.parametrize(
        ("target", "strategy", "expected_target", "expected_strategy", "expected_key"),
        [
            ("", "", "", "", "minima:local"),
            ("minima", "local", "minima", "local", "minima:local"),
            ("ts", "local", "ts", "local", "ts:local"),
            ("  minima  ", "  local  ", "minima", "local", "minima:local"),
        ],
    )
    def test_init_with_target_strategy(
        self,
        water_molecule,
        target,
        strategy,
        expected_target,
        expected_strategy,
        expected_key,
    ):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock", target=target, strategy=strategy)

        assert explorer.target == expected_target
        assert explorer.strategy == expected_strategy
        assert explorer.explain_run()["strategy_key"] == expected_key

    @pytest.mark.parametrize(
        ("incomplete_target", "incomplete_strategy"),
        [
            ("minima", ""),
            ("", "local"),
        ],
    )
    def test_init_with_incomplete_target_strategy_raises_on_resolve(
        self,
        water_molecule,
        incomplete_target,
        incomplete_strategy,
    ):
        explorer = Explorer(
            water_molecule.copy(),
            backend="mock",
            target=incomplete_target,
            strategy=incomplete_strategy,
        )
        with pytest.raises(ValueError, match="Incomplete strategy selection"):
            explorer.explain_run()

    def test_point_group_projection_does_not_mutate_caller_atoms(self, water_c2v):
        caller_atoms = water_c2v.copy()
        caller_atoms.positions[1, 1] += 0.01
        caller_before = caller_atoms.positions.copy()

        explorer = Explorer(
            caller_atoms,
            backend="mock",
            point_group="C2v",
            symmetry_tolerance=0.05,
        )

        np.testing.assert_array_equal(caller_atoms.positions, caller_before)
        assert explorer.atoms_list[0] is not caller_atoms
        assert not np.allclose(explorer.atoms_list[0].positions, caller_before, atol=1e-6)

    @pytest.mark.parametrize(
        ("profile", "has_profiler"),
        [(False, False), (True, True)],
    )
    def test_init_with_profile(self, water_molecule, profile, has_profiler):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock", profile=profile)

        if has_profiler:
            assert explorer.profiler is not None
        else:
            assert explorer.profiler is None

    def test_init_with_defaults(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")

        assert explorer.target == "minima"
        assert explorer.strategy == "local"
        assert explorer.default_charge == 0
        assert explorer.default_spin == 1
        assert explorer.verbose == 1
        assert explorer.profiler is None

    def test_init_with_constraints_and_optimizer_kwargs(self, water_molecule):
        atoms = water_molecule
        optimizer_kwargs = {"maxstep": 0.1}
        explorer = Explorer(
            atoms,
            backend="mock",
            constraints="fix 0",
            optimizer_kwargs=optimizer_kwargs,
        )

        assert explorer.constraint_manager.constraints_spec == "fix 0"
        assert explorer.optimizer_kwargs == optimizer_kwargs


class TestExplorerListStrategies:
    def test_list_strategies_all(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        strategies = explorer.list_strategies()

        assert isinstance(strategies, dict)
        assert len(strategies) > 0

        # Check structure of returned dictionary
        for name, metadata in strategies.items():
            assert isinstance(name, str)
            assert isinstance(metadata, dict)
            assert "description" in metadata

    def test_list_strategies_filtered(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        strategies = explorer.list_strategies(kind="minima")

        assert isinstance(strategies, dict)
        assert len(strategies) > 0
        # Registered names use "minima:..." ; aliases may omit the prefix.
        for name in strategies:
            assert "ts:" not in name and "path:" not in name


class TestExplorerExplainRun:
    @pytest.mark.parametrize(
        ("target", "strategy", "expected_target"),
        [
            ("minima", "local", "minima"),
            ("ts", "local", "ts"),
            ("path", "neb", "path"),
        ],
    )
    def test_explain_run_strategies(self, water_molecule, target, strategy, expected_target):
        atoms = water_molecule.copy()
        if target == "path":
            atoms = [atoms, water_molecule.copy()]
        explorer = Explorer(atoms, backend="mock", target=target, strategy=strategy)

        explanation = explorer.explain_run()

        assert isinstance(explanation, dict)
        assert "valid" in explanation
        assert explanation["target"] == expected_target
        if target == "path":
            assert explanation["strategy"] == "neb" or "neb" in str(explanation["strategy"]).lower()

    def test_explain_run_invalid_backend(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="nonexistent_backend")

        # Strategy resolution does not require a live backend calculator.
        explanation = explorer.explain_run()
        assert explanation["valid"] is True

    def test_explain_run_invalid_strategy(self, water_molecule):
        from famex.core.exceptions import StrategyNotFoundError

        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock", target="minima", strategy="nonexistent")

        with pytest.raises(StrategyNotFoundError):
            explorer.explain_run()


class TestExplorerErrorHandling:
    def test_empty_atoms_list_raises_error(self):
        # Explorer initialization doesn't validate empty list immediately
        # Error would occur during run() when strategy tries to access atoms
        explorer = Explorer([], backend="mock")
        # Error occurs during run, not init
        with pytest.raises((ValueError, IndexError)):
            explorer.run()

    def test_run_with_invalid_backend(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="nonexistent_backend_xyz123")

        with pytest.raises((BackendError, ValueError, KeyError)):
            explorer.run(steps=QUICK_STEPS)

    def test_run_path_strategy_requires_multiple_structures(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock", target="path", strategy="neb")

        # Should raise error or handle gracefully
        with pytest.raises((ValueError, KeyError)):
            explorer.run(steps=QUICK_STEPS)

    def test_invalid_device_handled_gracefully(self, water_molecule):
        atoms = water_molecule.copy()
        with pytest.raises(ValueError, match="Unknown device"):
            Explorer(atoms, backend="mock", device="invalid_device")

    def test_constraints_parsing_error(self, water_molecule):
        atoms = water_molecule.copy()

        explorer = Explorer(atoms, backend="mock", constraints="invalid_constraint_string")
        assert explorer.constraint_manager.constraints_spec == "invalid_constraint_string"

        with pytest.raises(ValueError, match="Invalid constraint specification"):
            explorer._apply_constraints(atoms.copy())
        with pytest.raises(ValueError, match="Invalid constraint specification"):
            explorer.run(steps=QUICK_STEPS)

    def test_strategy_not_found_error(self, water_molecule):
        from famex.core.exceptions import StrategyNotFoundError

        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock", target="minima", strategy="nonexistent_strategy")

        with pytest.raises(StrategyNotFoundError):
            explorer.explain_run()


class TestExtractChargeSpin:
    @pytest.mark.parametrize(
        (
            "comment",
            "charge_attr",
            "mult_attr",
            "info_dict",
            "default_charge",
            "default_spin",
            "expected_charge",
            "expected_spin",
        ),
        [
            ("charge=1 spin=3", None, None, {}, 0, 1, 1, 3),
            ("charge=2", None, None, {}, 0, 1, 2, 1),
            (None, 2, 3, {}, 0, 1, 2, 3),
            (None, None, None, {"charge": 3, "spin": 4}, 0, 1, 3, 4),
            ("charge=5 spin=6", 10, 20, {}, 0, 1, 10, 20),  # attrs beat comment
            ("charge=5 spin=6", None, None, {"charge": 3, "spin": 4}, 0, 1, 3, 4),  # info wins
            (None, 7, 8, {"charge": 9, "spin": 10}, 0, 1, 7, 8),  # attributes win
            ("charge=invalid", 11, 12, {}, 0, 1, 11, 12),  # Invalid comment falls back
            (None, None, None, {}, 99, 88, 99, 88),  # Uses defaults
        ],
        ids=[
            "full_comment",
            "partial_comment",
            "attributes",
            "info_dict",
            "attr_beats_comment",
            "info_beats_comment",
            "attr_priority",
            "invalid_comment",
            "defaults",
        ],
    )
    def test_extract_charge_spin_variations(
        self,
        water_molecule,
        comment,
        charge_attr,
        mult_attr,
        info_dict,
        default_charge,
        default_spin,
        expected_charge,
        expected_spin,
    ):
        atoms = water_molecule.copy()

        if comment:
            atoms.info = {"comment": comment}
        if charge_attr is not None:
            atoms.charge = charge_attr
        if mult_attr is not None:
            atoms.mult = mult_attr
        if info_dict:
            if atoms.info is None:
                atoms.info = {}
            atoms.info.update(info_dict)

        charge, spin = _extract_charge_spin(
            atoms, default_charge=default_charge, default_spin=default_spin
        )

        assert charge == expected_charge
        assert spin == expected_spin

    def test_extract_with_invalid_attribute_types(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.charge = "invalid"
        atoms.mult = None

        charge, spin = _extract_charge_spin(atoms, default_charge=0, default_spin=1)

        assert charge == 0
        assert spin == 1

    def test_extract_with_none_info(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.info = None

        charge, spin = _extract_charge_spin(atoms, default_charge=50, default_spin=51)

        assert charge == 50
        assert spin == 51

    def test_comment_sets_presence_flags(self, water_molecule):
        """XYZ comment charge/spin must count as present (no false defaults warning)."""
        atoms = water_molecule.copy()
        atoms.info = {"comment": "charge=-1 spin=2"}
        charge, spin, charge_present, spin_present = _extract_charge_spin(
            atoms, default_charge=0, default_spin=1, return_presence=True
        )
        assert charge == -1
        assert spin == 2
        assert charge_present is True
        assert spin_present is True

    def test_calculator_manager_valid_spin_does_not_mask_invalid_charge(self, h2_molecule):
        explorer = Explorer(h2_molecule.copy(), backend="mock")
        bad_charge_atoms = h2_molecule.copy()
        bad_charge_atoms.info = {"charge": "invalid", "spin": 2}
        with pytest.raises(ValueError, match="Invalid charge value"):
            explorer._create_and_attach_calculator(bad_charge_atoms)

        bad_spin_atoms = h2_molecule.copy()
        bad_spin_atoms.info = {"charge": 1, "spin": "invalid"}
        with pytest.raises(ValueError, match="Invalid spin value"):
            explorer._create_and_attach_calculator(bad_spin_atoms)

    def test_comment_partial_presence(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.info = {"comment": "charge=3"}
        _charge, _spin, charge_present, spin_present = _extract_charge_spin(
            atoms, return_presence=True
        )
        assert charge_present is True
        assert spin_present is False


class TestExplorerRun:
    def test_run_basic_minima(self, h2_molecule):
        atoms = h2_molecule
        explorer = Explorer(atoms, backend="mock", target="minima", strategy="local")

        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        StandardTestAssertions.assert_optimization_result(result)

    def test_run_with_steps_limit(self, h2_molecule):
        atoms = h2_molecule
        explorer = Explorer(atoms, backend="mock", target="minima")

        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        StandardTestAssertions.assert_optimization_result(result)
        # Steps should be limited
        if "steps_taken" in result:
            assert result["steps_taken"] <= 2

    def test_run_with_custom_runner(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")

        def custom_runner(atoms_list, **kwargs):
            return {
                "optimized_atoms": atoms_list[0],
                "strategy": "custom",
                "converged": True,
            }

        result = explorer.run(runner=custom_runner)

        StandardTestAssertions.assert_optimization_result(result)
        assert result["strategy"] == "custom"
        assert result["converged"] is True

    def test_run_with_custom_runner_returns_atoms(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")

        def custom_runner(atoms_list, **kwargs):
            return atoms_list[0]

        result = explorer.run(runner=custom_runner)

        # Custom runner returning Atoms gets wrapped without 'converged' key
        # Check basic structure manually since converged key is optional for custom runners
        StandardTestAssertions.assert_optimization_result(
            result, expected_keys=["optimized_atoms", "strategy"]
        )
        assert result["strategy"] == "custom"

    def test_run_with_invalid_strategy_name(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock", target="invalid", strategy="nonexistent")

        with pytest.raises(StrategyNotFoundError):
            explorer.run()

    def test_run_with_calculate_frequencies(self, h2_molecule):
        atoms = h2_molecule
        explorer = Explorer(atoms, backend="mock", target="minima", strategy="local")

        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX, calculate_frequencies=True)

        StandardTestAssertions.assert_optimization_result(result)
        assert "frequency_analysis" in result
        freq_analysis = result["frequency_analysis"]
        assert "frequencies" in freq_analysis
        assert "is_minimum" in freq_analysis or "is_minimum" in result

    def test_run_with_frequency_calculation_failure(self, h2_molecule):
        atoms = h2_molecule
        explorer = Explorer(atoms, backend="mock", target="minima", strategy="local")

        # Frequency calculation might fail but optimization should still complete
        with patch("famex.analysis.frequency.FrequencyAnalysis") as mock_freq:
            mock_freq.side_effect = Exception("Frequency calc failed")
            # This will raise, but the test verifies error handling exists
            with pytest.raises(Exception, match="Frequency calc failed"):
                explorer.run(steps=QUICK_STEPS, fmax=VERY_LOOSE_FMAX, calculate_frequencies=True)

    def test_run_defaults_to_minima_local(self, h2_molecule):
        atoms = h2_molecule
        explorer = Explorer(atoms, backend="mock", target="", strategy="")

        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        StandardTestAssertions.assert_optimization_result(result)


class TestExplorerFromFile:
    @pytest.mark.parametrize(
        ("kwargs", "assertions"),
        [
            ({}, lambda e: len(e.atoms_list) == 1 and len(e.atoms_list[0]) == 3),
            ({"target": "ts"}, lambda e: e.backend == "mock" and e.target == "ts"),
        ],
        ids=["basic", "custom_target"],
    )
    def test_from_file_variations(self, water_molecule, kwargs, assertions):
        atoms = water_molecule.copy()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name
            atoms.write(temp_path)

        try:
            explorer = Explorer.from_file(temp_path, backend="mock", **kwargs)
            assert assertions(explorer)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_from_file_nonexistent_file(self):
        with pytest.raises((FileNotFoundError, OSError)):
            Explorer.from_file("nonexistent_file.xyz", backend="mock")

    def test_from_file_with_list_return(self, water_molecule):
        atoms = water_molecule.copy()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name
            atoms.write(temp_path)

        try:
            # Mock read_geometry to return a list
            with patch("famex.core.explorer.read_geometry", return_value=[atoms, atoms]):
                explorer = Explorer.from_file(temp_path, backend="mock")

                assert len(explorer.atoms_list) == 1
                assert explorer.atoms_list[0] == atoms
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_from_file_with_all_options(self, water_molecule):
        atoms = water_molecule.copy()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name
            atoms.write(temp_path)

        try:
            explorer = Explorer.from_file(
                temp_path,
                backend="mock",
                model_name="test_model",
                device="cpu",
                default_charge=1,
                default_spin=2,
                verbose=2,
                profile=True,
                target="ts",
            )

            assert explorer.backend == "mock"
            assert explorer.model_name == "test_model"
            assert explorer.device == "cpu"
            assert explorer.default_charge == 1
            assert explorer.default_spin == 2
            assert explorer.verbose == 2
            assert explorer.profiler is not None
            assert explorer.target == "ts"
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestExplorerLoadStructure:
    def test_load_structure_from_file(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name
            atoms.write(temp_path)

        try:
            loaded = explorer.load_structure(temp_path)

            assert len(loaded) == 3
            assert len(explorer.atoms_list) == 1
            assert explorer.atoms_list[0] == loaded
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_structure_from_atoms(self, water_molecule, h2_molecule):
        atoms1 = water_molecule.copy()
        atoms2 = h2_molecule.copy()
        explorer = Explorer(atoms1, backend="mock")

        loaded = explorer.load_structure(atoms2)

        assert loaded == atoms2
        assert len(explorer.atoms_list) == 1
        assert explorer.atoms_list[0] == atoms2

    def test_load_structure_handles_list(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name
            atoms.write(temp_path)

        try:
            with patch("famex.core.explorer.read_geometry", return_value=[atoms, atoms]):
                loaded = explorer.load_structure(temp_path)

                assert loaded == atoms
                assert len(explorer.atoms_list) == 1
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestExplorerCalculateFrequencies:
    def test_calculate_frequencies_basic(self, h2_molecule):
        atoms = h2_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        results = explorer.calculate_frequencies()

        assert "frequencies" in results
        assert "all_frequencies" in results
        assert "normal_modes" in results
        assert "zero_point_energy" in results
        assert "thermodynamic_properties" in results
        assert "is_ts" in results
        assert "is_minimum" in results

    def test_calculate_frequencies_with_explicit_atoms(self, h2_molecule, water_molecule):
        atoms1 = h2_molecule.copy()
        atoms2 = water_molecule.copy()
        explorer = Explorer(atoms1, backend="mock")

        results = explorer.calculate_frequencies(atoms=atoms2)

        assert "frequencies" in results
        assert results["n_atoms"] == len(atoms2)

    def test_calculate_frequencies_with_indices(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        results = explorer.calculate_frequencies(indices=[0, 1])

        assert "frequencies" in results
        assert results["indices"] == [0, 1]

    def test_calculate_frequencies_without_hessian(self, h2_molecule):
        atoms = h2_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        results = explorer.calculate_frequencies(save_hessian=False)

        assert "frequencies" in results
        assert "hessian" not in results

    def test_calculate_frequencies_no_atoms_raises_error(self):
        explorer = Explorer([], backend="mock")

        with pytest.raises(RuntimeError, match="No structure available"):
            explorer.calculate_frequencies()

    def test_calculate_frequencies_with_custom_temperature(self, h2_molecule):
        atoms = h2_molecule.copy()
        explorer = Explorer(atoms, backend="mock")

        results = explorer.calculate_frequencies(temperature=500.0)

        assert results["temperature"] == 500.0
        assert "thermodynamic_properties" in results

    def test_calculate_frequencies_passes_open_shell_multiplicity(self, h2_molecule):
        import math

        from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV

        atoms = h2_molecule.copy()
        atoms.info["spin"] = 3
        explorer = Explorer(atoms, backend="mock", default_spin=1)

        results = explorer.calculate_frequencies()
        thermo = results["thermodynamic_properties"]
        expected_ev = GAS_CONSTANT * math.log(3) * J_PER_MOL_TO_EV
        assert thermo["entropy_elec"] == pytest.approx(expected_ev)


class TestExplorerSaveMethods:
    @pytest.mark.parametrize(
        ("method_name", "suffix", "test_data_fixture"),
        [
            ("save_structure", ".xyz", "water_molecule"),
            ("save_structure", ".json", "water_molecule"),
            ("save_trajectory", ".xyz", "water_molecule"),
        ],
        ids=["save_structure_xyz", "save_structure_json", "save_trajectory"],
    )
    def test_save_methods(self, request, method_name, suffix, test_data_fixture):
        test_data_fixture_obj = request.getfixturevalue(test_data_fixture)
        if method_name == "save_trajectory":
            test_data = [test_data_fixture_obj.copy(), test_data_fixture_obj.copy()]
            explorer = Explorer(test_data, backend="mock")
            trajectory = test_data
        else:
            test_data = test_data_fixture_obj.copy()
            explorer = Explorer(test_data, backend="mock")
            trajectory = None

        with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as f:
            temp_path = f.name

        try:
            if method_name == "save_trajectory":
                explorer.save_trajectory(trajectory, temp_path)
            else:
                explorer.save_structure(test_data, temp_path)

            assert Path(temp_path).exists()
            if suffix == ".xyz" and method_name == "save_structure":
                loaded = famex.read_geometry(temp_path)
                assert len(loaded) == len(test_data)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    @pytest.mark.parametrize(
        ("method_name", "patch_target"),
        [
            # Patch where write_xyz_with_metadata is imported in file_io module
            # so error handling still works and converts OSError to RuntimeError
            ("save_structure", "famex.core.file_io.write_xyz_with_metadata"),
            ("save_trajectory", "famex.core.file_io.write_xyz_with_metadata"),
        ],
        ids=["structure_error", "trajectory_error"],
    )
    def test_save_methods_error_handling(self, water_molecule, method_name, patch_target):
        atoms = water_molecule.copy()
        explorer = Explorer([atoms] if method_name == "save_trajectory" else atoms, backend="mock")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_path = f.name

        try:
            with (
                patch(patch_target, side_effect=OSError("Write failed")),
                pytest.raises(RuntimeError, match="Failed to save"),
            ):
                if method_name == "save_trajectory":
                    explorer.save_trajectory([atoms, atoms], temp_path)
                else:
                    explorer.save_structure(atoms, temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_calculate_frequencies_normalizes_uppercase_method(self, h2_molecule):
        explorer = Explorer(h2_molecule.copy(), backend="mock")
        results = explorer.calculate_frequencies(method="  FINITE_DIFFERENCES  ")
        assert results["method_used"] == "finite_differences"

    def test_needs_hessian_respects_local_optimizer_and_require_ts_overrides(self, h2_molecule):
        explorer = Explorer(
            h2_molecule.copy(), backend="mock", target="minima", local_optimizer="lbfgs"
        )
        assert explorer._needs_hessian() is False
        assert explorer._needs_hessian(local_optimizer_name="trust-krylov") is True
        assert (
            explorer._needs_hessian(local_optimizer_name="trust-krylov", require_ts=True) is False
        )
        assert explorer._needs_hessian(local_optimizer_name="rfo", require_ts=True) is True
        assert explorer._needs_hessian(local_optimizer_name="default", require_ts=True) is True

    def test_save_trajectory_clean_atoms_fallback(self, water_molecule, tmp_path):
        atoms = water_molecule.copy()
        atoms.info = {"charge": 0, "spin": 1}
        explorer = Explorer([atoms], backend="mock")
        temp_path = tmp_path / "traj.json"

        call_count = 0

        def failing_write(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("Unserializable metadata")
            temp_path.write_text("{}", encoding="utf-8")

        with patch("famex.core.file_io.write", side_effect=failing_write):
            explorer.save_trajectory([atoms], temp_path, format="json")

        assert call_count == 2
        assert temp_path.exists()


class TestExplorerEffectiveMethods:
    @pytest.mark.parametrize(
        ("target", "local_optimizer", "expected_optimizer"),
        [
            ("minima", "default", "lbfgs"),
            ("ts", "default", "rfo"),
            (None, "bfgs", "bfgs"),
        ],
        ids=["minima_default", "ts_default", "explicit"],
    )
    def test_get_effective_optimizer(
        self, water_molecule, target, local_optimizer, expected_optimizer
    ):
        atoms = water_molecule.copy()
        kwargs = (
            {"target": target, "local_optimizer": local_optimizer}
            if target
            else {"local_optimizer": local_optimizer}
        )
        explorer = Explorer(atoms, backend="mock", **kwargs)
        assert explorer._get_effective_optimizer() == expected_optimizer


class TestExplorerProfilerIntegration:
    def test_run_with_profiler(self, h2_molecule):
        atoms = h2_molecule.copy()
        explorer = Explorer(atoms, backend="mock", profile=True)

        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        assert explorer.profiler is not None
        StandardTestAssertions.assert_optimization_result(result)

    def test_profiler_attached_to_strategy(self, h2_molecule):
        atoms = h2_molecule.copy()
        explorer = Explorer(atoms, backend="mock", profile=True, target="minima", strategy="local")

        # Profiler should be available
        assert explorer.profiler is not None


class TestExplorerChargeSpinHandling:
    def test_calculate_frequencies_sets_charge_spin_in_info(self, h2_molecule):
        atoms = h2_molecule.copy()
        # Remove calculator
        atoms.calc = None
        explorer = Explorer(atoms, backend="mock", default_charge=2, default_spin=3)

        results = explorer.calculate_frequencies()

        # Should have set charge/spin in info
        assert atoms.info is not None
        assert atoms.info.get("charge") == 2
        assert atoms.info.get("spin") == 3
        assert "frequencies" in results

    def test_strategy_rejects_conflicting_explicit_endpoint_charges(self) -> None:
        a1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        a2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]])
        a1.info = {"charge": 0, "spin": 1}
        a2.info = {"charge": -1, "spin": 1}
        exp = Explorer([a1, a2], backend="mock", target="path", strategy="interpolate")
        with pytest.raises(ValueError, match="Inconsistent explicit charges"):
            exp.run(npoints=5)


class TestComputeAndExplorerNeedsHessian:
    @pytest.mark.parametrize(
        ("target", "optimizer", "freqs", "cleanup", "expected"),
        [
            ("minima", "trust-krylov", False, False, True),
            ("minima", "trust-exact", False, False, True),
            ("minima", "trust-ncg", False, False, True),
            ("minima", "newton-cg", False, False, True),
            ("minima", "lbfgs", False, False, False),
            ("minima", "bfgs", False, False, False),
            ("minima", "fire", False, False, False),
            ("minima", "lbfgs", True, False, True),
            ("minima", "lbfgs", False, True, True),
            ("ts", "trust-krylov", False, False, False),
            ("ts", "trust-ncg", False, False, False),
            ("ts", "trust-exact", False, False, True),
            ("ts", "rfo", False, False, True),
            ("ts", "rational-function", False, False, True),
            ("ts", "sella-analytical", False, False, True),
            ("ts", "sella", False, False, False),
            ("ts", "trust-krylov", True, False, True),
        ],
    )
    def test_compute_needs_hessian_matrix(self, target, optimizer, freqs, cleanup, expected):
        assert (
            compute_needs_hessian(
                target,
                optimizer,
                calculate_frequencies=freqs,
                cleanup_frequencies=cleanup,
            )
            is expected
        )

    def test_explorer_needs_hessian_and_forwarding(self, h2_molecule):
        exp_tk = Explorer(
            h2_molecule.copy(), backend="mock", target="minima", local_optimizer="trust-krylov"
        )
        assert exp_tk._needs_hessian() is True

        exp_ts_tk = Explorer(
            h2_molecule.copy(), backend="mock", target="ts", local_optimizer="trust-krylov"
        )
        assert exp_ts_tk._needs_hessian() is False

        exp_ts_def = Explorer(h2_molecule.copy(), backend="mock", target="ts")
        assert exp_ts_def._needs_hessian() is True

        atoms = h2_molecule.copy()
        with patch.object(
            exp_tk.calculator_manager,
            "create_and_attach_calculator",
            return_value=MagicMock(),
        ) as mock_create:
            exp_tk._create_and_attach_calculator(atoms, needs_hessian=True)
            mock_create.assert_called_once_with(atoms, needs_hessian=True)


class TestExplorerStrategySelectionAndLoadingRegressions:
    @pytest.mark.parametrize(
        ("strategy_name", "expected_target", "expected_strategy", "expected_requires_multiple"),
        [
            ("minima:local", "minima", "local", False),
            ("minima:interpolate", "minima", "interpolate", True),
            ("ts:local", "ts", "local", False),
            ("ts:interpolate", "ts", "interpolate", True),
            ("ts:cineb", "ts", "cineb", True),
            ("ts:growing_string", "ts", "growing_string", True),
            ("ts:dhs", "ts", "dhs", True),
            ("path:neb", "path", "neb", True),
            ("path:cineb", "path", "cineb", True),
            ("path:interpolate", "path", "interpolate", True),
            ("path:irc", "path", "irc", False),
        ],
    )
    def test_registered_strategy_metadata(
        self,
        strategy_name,
        expected_target,
        expected_strategy,
        expected_requires_multiple,
    ):
        import famex.strategies  # noqa: F401

        metadata = REGISTRY.get(strategy_name).metadata
        assert metadata.name == strategy_name == f"{expected_target}:{expected_strategy}"
        assert metadata.target == expected_target
        assert metadata.strategy == expected_strategy
        assert metadata.requires_multiple_structures == expected_requires_multiple

    @pytest.mark.parametrize(
        ("alias", "expected_target", "expected_strategy"),
        [
            ("neb", "path", "neb"),
            ("cineb", "path", "cineb"),
            ("minima", "minima", "local"),
            ("growing_string", "ts", "growing_string"),
            ("gsm", "ts", "growing_string"),
            ("dhs", "ts", "dhs"),
        ],
    )
    def test_strategy_aliases_and_explain_run(self, alias, expected_target, expected_strategy):
        import famex.strategies  # noqa: F401

        assert REGISTRY.get(alias).metadata.name == f"{expected_target}:{expected_strategy}"
        structures = (
            [Atoms("H2"), Atoms("H2")]
            if expected_strategy in {"neb", "cineb", "growing_string", "dhs"}
            else Atoms("H2")
        )
        backend = "aimnet2" if expected_target == "ts" else "mock"
        exp = Explorer(
            structures, backend=backend, target=expected_target, strategy=expected_strategy
        )
        explanation = exp.explain_run()
        assert explanation["valid"] is True
        assert explanation["strategy_key"] == f"{expected_target}:{expected_strategy}"
        if expected_target == "ts":
            mock_exp = Explorer(
                structures, backend="mock", target=expected_target, strategy=expected_strategy
            )
            assert mock_exp.explain_run()["valid"] is False

    def test_invalid_strategy_and_ts_mock_rejection(self, water_dissociation_ts_guess):
        exp_invalid = Explorer(
            Atoms("H2"), backend="mock", target="invalid", strategy="nonexistent"
        )
        with pytest.raises(StrategyNotFoundError):
            exp_invalid.explain_run()
        with pytest.raises(StrategyNotFoundError, match="No strategy found"):
            exp_invalid.run()

        ts_exp = Explorer(
            water_dissociation_ts_guess.copy(), backend="mock", target="ts", strategy="local"
        )
        with pytest.raises(ValueError, match="not suitable"):
            ts_exp.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)

    def test_explorer_does_not_mutate_caller_kwargs(self) -> None:
        ts_kwargs: dict[str, object] = {}
        opt_kwargs = {"maxstep": 0.2}
        explorer = Explorer(
            atoms=Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]),
            backend="mock",
            target="ts",
            strategy="local",
            ts_kwargs=ts_kwargs,
            optimizer_kwargs=opt_kwargs,
            force_finite_diff_hessian=True,
        )
        assert "hessian_method" in explorer.ts_kwargs
        assert "hessian_method" not in ts_kwargs
        explorer.optimizer_kwargs["maxstep"] = 0.05
        assert opt_kwargs["maxstep"] == 0.2

    def test_multi_frame_loader_uses_last_frame_and_warns(self, tmp_path, famex_caplog):
        a = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        b = Atoms("He", positions=[[1.0, 0.0, 0.0]])
        path = tmp_path / "traj.xyz"
        ase_write(path, [a, b])

        with (
            patch("famex.core.explorer.read_geometry", return_value=[a, b]),
            famex_caplog.at_level("WARNING", logger="famex.core.explorer"),
        ):
            exp = Explorer.from_file(path, backend="mock", symmetry=False)
        assert exp.atoms_list[0].get_chemical_symbols() == ["He"]
        assert any("using the last frame only" in rec.message for rec in famex_caplog.records)

        assert load_atoms_from_path(path).get_chemical_symbols() == ["He"]
        exp_xyz = Explorer.from_file(path, backend="mock", symmetry=False)
        assert exp_xyz.atoms_list[0].get_chemical_symbols() == ["He"]
        assert exp_xyz.load_structure(path).get_chemical_symbols() == ["He"]

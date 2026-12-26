from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.io import write as ase_write

from famex.core.exceptions import BackendError, StrategyNotFoundError
from famex.core.explorer import Explorer, compute_needs_hessian
from famex.core.registry import REGISTRY
from famex.io.reaction import load_atoms_from_path
from tests.constants import LOOSE_FMAX, QUICK_STEPS, VERY_LOOSE_FMAX
from tests.helpers import StandardTestAssertions, StatefulDummyBasePotential


class TestExplorerInitialization:
    @pytest.mark.parametrize(
        ("atoms_input", "expected_length", "expected_index"),
        [
            ("single", 1, 0),
            ("list", 2, None),
        ],
    )
    def test_init_with_atoms(self, water_molecule, atoms_input, expected_length, expected_index):
        input_atoms = (
            water_molecule if atoms_input == "single" else [water_molecule, water_molecule.copy()]
        )
        explorer = Explorer(input_atoms, backend="mock")

        assert len(explorer.atoms_list) == expected_length
        assert explorer.backend == "mock"
        if expected_index is not None:
            assert explorer.atoms_list[expected_index] == water_molecule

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
        explorer = Explorer(water_molecule, backend="mock", target=target, strategy=strategy)

        assert explorer.target == expected_target
        assert explorer.strategy == expected_strategy
        assert explorer.explain_run()["strategy_key"] == expected_key

    @pytest.mark.parametrize(
        ("incomplete_target", "incomplete_strategy"),
        [("minima", ""), ("", "local")],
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

    @pytest.mark.parametrize("profile", [False, True])
    def test_init_defaults_and_profile(self, water_molecule, profile):
        explorer = Explorer(water_molecule, backend="  mock  ", profile=profile)

        assert explorer.backend == "mock"
        assert explorer.calculator_manager.backend == "mock"
        assert explorer.target == "minima"
        assert explorer.strategy == "local"
        assert explorer.default_charge == 0
        assert explorer.default_spin == 1
        assert explorer.verbose == 1
        assert (explorer.profiler is not None) is profile

        explorer.backend = "  mock  "
        assert explorer.backend == "mock"

    def test_init_with_constraints_and_optimizer_kwargs(self, water_molecule):
        optimizer_kwargs = {"maxstep": 0.1}
        explorer = Explorer(
            water_molecule,
            backend="mock",
            constraints="fix 0",
            optimizer_kwargs=optimizer_kwargs,
        )

        assert explorer.constraint_manager.constraints_spec == "fix 0"
        assert explorer.optimizer_kwargs == optimizer_kwargs


class TestExplorerListStrategies:
    def test_list_strategies_all_and_filtered(self, water_molecule):
        explorer = Explorer(water_molecule.copy(), backend="mock")

        all_strategies = explorer.list_strategies()
        assert {"minima:local", "minima:interpolate", "ts:local", "path:neb", "path:irc"} <= set(
            all_strategies
        )
        assert all("description" in metadata for metadata in all_strategies.values())

        minima_strategies = explorer.list_strategies(kind="minima")
        assert {"minima:local", "minima:interpolate"} <= set(minima_strategies)
        assert all("ts:" not in n and "path:" not in n for n in minima_strategies)
        assert (
            Explorer(
                water_molecule.copy(), backend="mock", target="path", strategy="irc"
            ).get_effective_optimizer()
            == "lbfgs"
        )


class TestExplorerExplainRun:
    def test_explain_run_invalid_backend(self, water_molecule):
        explorer = Explorer(water_molecule.copy(), backend="nonexistent_backend")
        # Strategy resolution does not require a live backend calculator.
        assert explorer.explain_run()["valid"] is True


class TestExplorerErrorHandling:
    def test_empty_atoms_list_raises_error(self):
        explorer = Explorer([], backend="mock")
        with pytest.raises(ValueError, match="No atoms provided"):
            explorer.run()

    def test_run_with_invalid_backend(self, water_molecule):
        explorer = Explorer(water_molecule.copy(), backend="nonexistent_backend_xyz123")
        with pytest.raises(BackendError):
            explorer.run(steps=QUICK_STEPS)

    def test_run_path_strategy_requires_multiple_structures(self, water_molecule):
        explorer = Explorer(water_molecule.copy(), backend="mock", target="path", strategy="neb")
        with pytest.raises(ValueError, match="requires multiple structures"):
            explorer.run(steps=QUICK_STEPS)

    def test_invalid_device_handled_gracefully(self, water_molecule):
        with pytest.raises(ValueError, match="Unknown device"):
            Explorer(water_molecule.copy(), backend="mock", device="invalid_device")

    def test_constraints_parsing_error_and_setter_rollback(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock", constraints="invalid_constraint_string")
        assert explorer.constraint_manager.constraints_spec == "invalid_constraint_string"

        with pytest.raises(ValueError, match="Invalid constraint specification"):
            explorer.apply_constraints(atoms.copy())
        with pytest.raises(ValueError, match="Invalid constraint specification"):
            explorer.run(steps=QUICK_STEPS)

        # Setter rolls back both constraints_spec and atoms.constraints on invalid spec.
        good = Explorer(water_molecule.copy(), backend="mock", symmetry=False)
        good.constraints = "fix 0"
        prev_constraints = list(good.atoms_list[0].constraints)
        assert len(prev_constraints) == 1

        with pytest.raises(ValueError, match="Unknown constraint type"):
            good.constraints = "bogus 0"
        assert good.constraints == "fix 0"
        assert good.atoms_list[0].constraints == prev_constraints


class TestExplorerRun:
    def test_run_with_steps_limit(self, h2_molecule):
        init_pos = h2_molecule.get_positions().copy()
        explorer = Explorer(h2_molecule, backend="mock", target="minima")
        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        StandardTestAssertions.assert_optimization_result(result, min_steps=1)
        assert result["steps_taken"] <= QUICK_STEPS
        assert not np.allclose(result["optimized_atoms"].get_positions(), init_pos)

    def test_run_with_custom_runner(self, water_molecule):
        explorer = Explorer(water_molecule, backend="mock")

        result_dict = explorer.run(
            runner=lambda atoms_list, **_kw: {
                "optimized_atoms": atoms_list[0],
                "strategy": "custom",
                "converged": True,
            }
        )
        StandardTestAssertions.assert_optimization_result(result_dict)
        assert result_dict["strategy"] == "custom" and result_dict["converged"] is True

        result_atoms = explorer.run(runner=lambda atoms_list, **_kw: atoms_list[0])
        StandardTestAssertions.assert_optimization_result(
            result_atoms, expected_keys=["optimized_atoms", "strategy"]
        )
        assert result_atoms["strategy"] == "custom"

    def test_run_with_calculate_frequencies(self, h2_molecule):
        explorer = Explorer(h2_molecule, backend="mock", target="minima", strategy="local")
        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX, calculate_frequencies=True)

        StandardTestAssertions.assert_optimization_result(result, min_steps=1)
        freq_analysis = result["frequency_analysis"]
        StandardTestAssertions.assert_frequencies_valid(
            freq_analysis["frequencies"], expected_count=1
        )
        assert isinstance(freq_analysis["is_minimum"], bool)
        assert np.isfinite(result["free_energy_correction"])

    def test_profiler_wrapped_calculator_stays_managed_for_hessian_upgrade(self, h2_molecule):
        from famex.analysis.symmetry import unwrap_symmetry_calculator
        from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper
        from famex.utils.profiler import PerformanceProfiler

        explorer = Explorer(h2_molecule.copy(), backend="mock", profile=True)
        atoms = h2_molecule.copy()
        raw = explorer._create_and_attach_calculator(atoms, needs_hessian=False)
        inner = unwrap_symmetry_calculator(raw)
        inner.needs_hessian = False
        atoms.calc = ProfilerCalculatorWrapper(atoms.calc, PerformanceProfiler())
        assert explorer.calculator_manager.is_managed_calculator(atoms.calc) is True
        with patch("famex.backends.cache.evict_cached_calculator") as mock_evict:
            explorer._ensure_calculator_for_hessian(atoms, want_hessian_calc=True)
        mock_evict.assert_called_once()
        assert mock_evict.call_args.args[0] is inner

    def test_run_with_frequency_calculation_failure(self, h2_molecule):
        explorer = Explorer(h2_molecule, backend="mock", target="minima", strategy="local")
        with patch("famex.analysis.frequency.FrequencyAnalysis") as mock_freq:
            mock_freq.side_effect = RuntimeError("Frequency calc failed")
            with pytest.raises(RuntimeError, match="Frequency calc failed"):
                explorer.run(steps=QUICK_STEPS, fmax=VERY_LOOSE_FMAX, calculate_frequencies=True)


class TestExplorerFromFileAndLoadStructure:
    def test_from_file_defaults_options_and_missing(self, water_molecule, tmp_path):
        temp_path = tmp_path / "mol.xyz"
        water_molecule.copy().write(str(temp_path))

        basic = Explorer.from_file(temp_path, backend="mock")
        assert len(basic.atoms_list) == 1 and len(basic.atoms_list[0]) == 3

        configured = Explorer.from_file(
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
        assert configured.backend == "mock"
        assert configured.model_name == "test_model"
        assert configured.device == "cpu"
        assert (configured.default_charge, configured.default_spin) == (1, 2)
        assert configured.verbose == 2
        assert configured.profiler is not None
        assert configured.target == "ts"

        with pytest.raises(FileNotFoundError):
            Explorer.from_file("nonexistent_file.xyz", backend="mock")

    def test_load_structure_from_file_and_atoms(self, water_molecule, h2_molecule, tmp_path):
        temp_path = tmp_path / "mol.xyz"
        water_molecule.copy().write(str(temp_path))
        explorer = Explorer(water_molecule.copy(), backend="mock")

        loaded_file = explorer.load_structure(temp_path)
        assert len(loaded_file) == 3 and explorer.atoms_list == [loaded_file]

        loaded_atoms = explorer.load_structure(h2_molecule.copy())
        assert loaded_atoms == h2_molecule and explorer.atoms_list == [loaded_atoms]


class TestExplorerCalculateFrequencies:
    def test_calculate_frequencies_basic_and_options(self, h2_molecule, water_molecule):
        explorer = Explorer(h2_molecule.copy(), backend="mock")

        results = explorer.calculate_frequencies(temperature=500.0)
        assert len(results["frequencies"]) == 1
        assert "all_frequencies" in results
        assert np.asarray(results["normal_modes"]).shape == (6, 1)
        assert results["zero_point_energy"] > 0.0
        assert results["temperature"] == 500.0
        assert results["thermodynamic_properties"]["temperature"] == 500.0
        assert "is_ts" in results and "is_minimum" in results

        no_hess = explorer.calculate_frequencies(save_hessian=False)
        assert "hessian" not in no_hess

        explicit = explorer.calculate_frequencies(atoms=water_molecule.copy())
        assert explicit["n_atoms"] == len(water_molecule)

        partial = Explorer(water_molecule.copy(), backend="mock").calculate_frequencies(
            indices=[0, 1]
        )
        assert len(partial["frequencies"]) == 6
        assert partial["indices"] == [0, 1]

    def test_calculate_frequencies_rejects_empty_periodic_and_invalid_info(self, h2_molecule):
        with pytest.raises(RuntimeError, match="No structure available"):
            Explorer([], backend="mock").calculate_frequencies()

        explorer = Explorer(h2_molecule.copy(), backend="mock")
        periodic = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10], pbc=True)
        with pytest.raises(ValueError, match="non-periodic"):
            explorer.calculate_frequencies(atoms=periodic)

        bad_info = h2_molecule.copy()
        bad_info.info["charge"] = "invalid"
        with pytest.raises(ValueError, match="Invalid charge"):
            explorer.calculate_frequencies(atoms=bad_info)

    def test_calculate_frequencies_passes_open_shell_multiplicity(self, h2_molecule):
        import math

        from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV

        atoms = h2_molecule.copy()
        atoms.info["spin"] = 3
        explorer = Explorer(atoms, backend="mock", default_spin=1)

        results = explorer.calculate_frequencies()
        expected_ev = GAS_CONSTANT * math.log(3) * J_PER_MOL_TO_EV
        assert results["thermodynamic_properties"]["entropy_elec"] == pytest.approx(expected_ev)

    def test_calculate_frequencies_normalizes_uppercase_method(self, h2_molecule):
        explorer = Explorer(h2_molecule.copy(), backend="mock")
        results = explorer.calculate_frequencies(method="  FINITE_DIFFERENCES  ")
        assert results["method_used"] == "finite_differences"

    def test_calculate_frequencies_applies_explorer_constraints_without_run(self, water_molecule):
        atoms = water_molecule.copy()
        explorer = Explorer(atoms, backend="mock", constraints="fix 0", symmetry=False)
        assert not atoms.constraints
        explorer.calculate_frequencies()
        assert len(atoms.constraints) == 1

    def test_calculate_frequencies_upgrades_hessian_incapable_managed_calc(self, h2_molecule):
        atoms = h2_molecule.copy()
        explorer = Explorer(atoms, backend="mock", symmetry=False)
        calc = explorer._create_and_attach_calculator(atoms, needs_hessian=False)
        calc.needs_hessian = False
        with patch.object(
            explorer,
            "_create_and_attach_calculator",
            wraps=explorer._create_and_attach_calculator,
        ) as spy_attach:
            explorer.calculate_frequencies()
            spy_attach.assert_called_once_with(
                atoms,
                needs_hessian=True,
                molecular_symmetry=explorer.molecular_symmetry,
                use_manager_symmetry=False,
            )


def test_explorer_save_methods_delegate_to_file_io(water_molecule, tmp_path):
    atoms = water_molecule.copy()
    traj = [atoms, atoms.copy()]
    explorer = Explorer(atoms, backend="mock")
    struct_path = tmp_path / "out.xyz"
    traj_path = tmp_path / "traj.xyz"

    with (
        patch("famex.core.explorer.write_atoms_safely") as mock_write_atoms,
        patch("famex.core.explorer.write_trajectory_safely") as mock_write_traj,
    ):
        explorer.save_structure(atoms, struct_path, format="xyz")
        explorer.save_trajectory(traj, traj_path, format="json")

    mock_write_atoms.assert_called_once_with(atoms, struct_path, "xyz")
    mock_write_traj.assert_called_once_with(traj, traj_path, "json")

    explorer.save_structure(atoms, struct_path)
    assert struct_path.exists()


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
        kwargs = (
            {"target": target, "local_optimizer": local_optimizer}
            if target
            else {"local_optimizer": local_optimizer}
        )
        explorer = Explorer(water_molecule, backend="mock", **kwargs)
        assert explorer.get_effective_optimizer() == expected_optimizer


class TestExplorerProfilerIntegration:
    def test_run_with_profiler(self, h2_molecule):
        explorer = Explorer(
            h2_molecule.copy(), backend="mock", profile=True, target="minima", strategy="local"
        )
        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        assert explorer.profiler is not None
        StandardTestAssertions.assert_optimization_result(result)
        assert sum(result["performance"]["calculator_calls"].values()) > 0
        assert len(result["performance"]["timings"]) > 0


class TestExplorerChargeSpinHandling:
    def test_calculate_frequencies_sets_charge_spin_in_info(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.calc = None
        explorer = Explorer(atoms, backend="mock", default_charge=2, default_spin=3)

        results = explorer.calculate_frequencies()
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
        assert (
            Explorer(
                h2_molecule.copy(), backend="mock", target="ts", local_optimizer="trust-krylov"
            )._needs_hessian()
            is False
        )
        assert Explorer(h2_molecule.copy(), backend="mock", target="ts")._needs_hessian() is True
        exp_min = Explorer(
            h2_molecule.copy(), backend="mock", target="minima", local_optimizer="lbfgs"
        )
        assert exp_min._needs_hessian() is False
        assert exp_min._needs_hessian(local_optimizer_name="trust-krylov") is True
        exp_ts = Explorer(h2_molecule.copy(), backend="mock", target="ts", local_optimizer="sella")
        assert exp_ts._needs_hessian(local_optimizer_name="trust-krylov") is False
        assert exp_ts._needs_hessian(local_optimizer_name="rfo") is True
        assert exp_ts._needs_hessian(local_optimizer_name="default") is True

        atoms = h2_molecule.copy()
        with patch.object(
            exp_tk.calculator_manager,
            "create_and_attach_calculator",
            return_value=MagicMock(),
        ) as mock_create:
            exp_tk._create_and_attach_calculator(atoms, needs_hessian=True)
            mock_create.assert_called_once_with(
                atoms,
                needs_hessian=True,
                molecular_symmetry=None,
                use_manager_symmetry=True,
            )

    def test_force_finite_diff_hessian_propagates_to_ts_strategies(self, h2_molecule):
        from famex.strategies.helpers import build_optimizer_kwargs

        exp = Explorer(
            [h2_molecule.copy(), h2_molecule.copy()],
            backend="mock",
            target="ts",
            strategy="dhs",
            force_finite_diff_hessian=True,
        )
        assert (
            build_optimizer_kwargs("rfo", exp, target="ts")["hessian_method"]
            == "finite_differences"
        )
        assert "hessian_method" not in build_optimizer_kwargs("sella", exp, target="ts")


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
        from famex.strategies.helpers import build_optimizer_kwargs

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
        prepared = build_optimizer_kwargs("rfo", explorer, target="ts")
        assert prepared["hessian_method"] == "finite_differences"
        assert "hessian_method" not in ts_kwargs
        explorer.ts_kwargs["trust_radius"] = 0.05
        assert "trust_radius" not in ts_kwargs
        explorer.optimizer_kwargs["maxstep"] = 0.05
        assert opt_kwargs["maxstep"] == 0.2

    def test_multi_frame_loader_uses_last_frame_and_warns(self, tmp_path, caplog):
        a = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        b = Atoms("He", positions=[[1.0, 0.0, 0.0]])
        path = tmp_path / "traj.xyz"
        ase_write(path, [a, b])

        with (
            patch("famex.core.explorer.read_geometry", return_value=[a, b]),
            caplog.at_level("WARNING", logger="famex.core.explorer"),
        ):
            exp = Explorer.from_file(path, backend="mock", symmetry=False)
        assert exp.atoms_list[0].get_chemical_symbols() == ["He"]
        assert any("using the last frame only" in rec.message for rec in caplog.records)

        assert load_atoms_from_path(path).get_chemical_symbols() == ["He"]
        exp_xyz = Explorer.from_file(path, backend="mock", symmetry=False)
        assert exp_xyz.atoms_list[0].get_chemical_symbols() == ["He"]
        assert exp_xyz.load_structure(path).get_chemical_symbols() == ["He"]


def test_calculate_frequencies_uses_local_symmetry_not_explorer_symmetry() -> None:
    from famex.analysis.frequency import FrequencyAnalysis

    class _StopAfterInitError(Exception):
        pass

    h2_primary = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    h2_other = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]])
    exp = Explorer(h2_primary, backend="mock", symmetry=False)

    fake_local_sym = MagicMock(
        name="local_sym", should_project=True, active=False, point_group="D*h"
    )
    exp.molecular_symmetry = MagicMock(name="explorer_sym", should_project=True)

    seen_calcs: list[object] = []

    def _spy_freq_init(_self, atoms: Atoms, calculator=None, **_kwargs):
        _ = atoms
        seen_calcs.append(calculator)
        raise _StopAfterInitError

    with (
        patch("famex.core.explorer.MolecularSymmetry", return_value=fake_local_sym) as mock_ms,
        patch.object(FrequencyAnalysis, "__init__", _spy_freq_init),
        pytest.raises(_StopAfterInitError),
    ):
        exp.calculate_frequencies(h2_other)

    mock_ms.assert_called_once()
    assert len(seen_calcs) == 1
    assert getattr(seen_calcs[0], "molecular_symmetry", None) is fake_local_sym
    assert h2_other.calc is None


def test_ensure_calculator_for_hessian_evicts_before_attaching() -> None:
    from famex.potentials.mock_potential import MockCalculator

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    exp = Explorer(h2, backend="mock")
    old_calc = MockCalculator()
    old_calc.needs_hessian = False  # type: ignore[attr-defined]
    exp.calculator_manager._created_calculators.add(old_calc)
    h2.calc = old_calc
    events: list[str] = []

    def _evict(c) -> int:
        events.append("evict")
        assert c is old_calc
        return 1

    def _attach(a: Atoms, *, needs_hessian: bool = False, **_kw):
        events.append(f"attach:{needs_hessian}")
        new_calc = MockCalculator()
        a.calc = new_calc
        return new_calc

    with (
        patch("famex.backends.cache.evict_cached_calculator", side_effect=_evict),
        patch.object(exp, "_create_and_attach_calculator", side_effect=_attach),
    ):
        exp._ensure_calculator_for_hessian(h2)
    assert events == ["evict", "attach:True"]

    # Uncached CUDA calculator must still release CUDA cache.
    uncached_calc = MockCalculator()
    uncached_calc.needs_hessian = False  # type: ignore[attr-defined]
    uncached_calc.device = "cuda:0"  # type: ignore[attr-defined]
    exp._device = "cuda:0"
    exp.calculator_manager._created_calculators.add(uncached_calc)
    h2.calc = uncached_calc
    with (
        patch("famex.backends.cache.evict_cached_calculator", return_value=0),
        patch("famex.utils.device.release_cuda_cache") as mock_release,
        patch.object(exp, "_create_and_attach_calculator", side_effect=_attach),
    ):
        exp._ensure_calculator_for_hessian(h2)
    mock_release.assert_called_once()


def test_explorer_setters_preserve_or_recreate_profiler() -> None:
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    exp = Explorer(h2, backend="mock", profile=True)
    orig_profiler = exp.profiler
    assert orig_profiler is not None

    exp.backend = "mock"
    assert exp.profiler is orig_profiler

    with patch("famex.core.explorer.resolve_backend_device", return_value="cuda:0"):
        exp.device = "cuda:0"
    assert exp.profiler is not None and exp.profiler is not orig_profiler
    assert exp.profiler._device_index == 0


def test_calculator_manager_reuse_and_explorer_default_charge_spin_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid pinning charge/mult, propagate default updates, and assign UMA non-omol spin=0."""
    import famex.core.calculator_manager as cm_mod
    from famex.backends.registry import calculator_registry
    from famex.core.calculator_manager import CalculatorManager

    monkeypatch.setitem(calculator_registry._registry, "dummy_bp", StatefulDummyBasePotential)
    mgr = CalculatorManager(backend="dummy_bp", device="cpu", verbose=0)

    neutral = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    cation = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    cation.info.update({"charge": 1, "spin": 2})

    calc_neutral = mgr.create_and_attach_calculator(neutral)
    assert calc_neutral.charge is None and calc_neutral.mult is None
    e_neutral = neutral.get_potential_energy()
    calc_cation = mgr.create_and_attach_calculator(cation)
    assert calc_cation is calc_neutral
    e_cation = cation.get_potential_energy()
    assert e_cation - e_neutral == pytest.approx(0.25)
    assert calc_neutral.observed_charge_spin == [(0, 1), (1, 2)]

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    exp = Explorer(h2, backend="dummy_bp", device="cpu", symmetry=False, verbose=0)
    managed = exp.atoms_list[0]
    exp._create_and_attach_calculator(managed)
    e0 = managed.get_potential_energy()
    exp.default_charge = 1
    exp.default_spin = 2
    assert managed.calc is None
    calc2 = exp._create_and_attach_calculator(managed)
    e1 = managed.get_potential_energy()
    assert (calc2.default_charge, calc2.default_spin) == (1, 2)
    assert (managed.info["charge"], managed.info["spin"]) == (1, 2)
    assert e1 - e0 == pytest.approx(0.25)

    smiles_like = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    smiles_like.info["charge"] = 0
    uma_omat_mgr = CalculatorManager(
        backend="uma", device="cpu", default_charge=0, default_spin=0, task_name="omat", verbose=0
    )
    monkeypatch.setattr(
        cm_mod,
        "create_calculator",
        lambda **_kw: StatefulDummyBasePotential(default_charge=0, default_spin=0),
    )
    uma_omat_mgr.create_and_attach_calculator(smiles_like)
    assert (smiles_like.info["charge"], smiles_like.info["spin"]) == (0, 0)

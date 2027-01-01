from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write as ase_write

from famex.core.exceptions import BackendError, StrategyNotFoundError
from famex.core.explorer import Explorer, compute_needs_hessian
from famex.core.registry import REGISTRY
from famex.io.reaction import load_atoms_from_path
from famex.strategies.local import build_optimizer_kwargs
from tests.constants import (
    LOOSE_FMAX,
    QUICK_STEPS,
    SI_GAS_CONSTANT,
    SI_J_PER_MOL_TO_EV,
    VERY_LOOSE_FMAX,
)
from tests.helpers import (
    StandardTestAssertions,
    StatefulDummyBasePotential,
    h2_atoms,
    probe_initial_energy,
)


class TestExplorerInitialization:
    def test_init_atoms_targets_defaults_and_profile(self, water_molecule):
        single = Explorer(water_molecule, backend="mock")
        assert len(single.atoms_list) == 1
        assert single.atoms_list[0] == water_molecule
        assert (
            len(Explorer([water_molecule, water_molecule.copy()], backend="mock").atoms_list) == 2
        )

        for target, strategy, exp_t, exp_s, exp_key in (
            ("", "", "", "", "minima:local"),
            ("minima", "local", "minima", "local", "minima:local"),
            ("ts", "local", "ts", "local", "ts:local"),
            ("  minima  ", "  local  ", "minima", "local", "minima:local"),
        ):
            exp = Explorer(water_molecule, backend="mock", target=target, strategy=strategy)
            assert (exp.target, exp.strategy) == (exp_t, exp_s)
            assert exp.explain_run()["strategy_key"] == exp_key

        for inc_t, inc_s in (("minima", ""), ("", "local")):
            exp = Explorer(water_molecule.copy(), backend="mock", target=inc_t, strategy=inc_s)
            with pytest.raises(ValueError, match="Incomplete strategy selection"):
                exp.explain_run()

        for profile in (False, True):
            exp = Explorer(water_molecule, backend="  mock  ", profile=profile)
            assert exp.backend == "mock"
            assert exp.calculator_manager.backend == "mock"
            assert (exp.target, exp.strategy) == ("minima", "local")
            assert (exp.default_charge, exp.default_spin, exp.verbose) == (0, 1, 1)
            assert (exp.profiler is not None) is profile
            exp.backend = "  mock  "
            assert exp.backend == "mock"

    def test_point_group_projection_does_not_mutate_caller_atoms(self, water_c2v):
        caller_atoms = water_c2v.copy()
        caller_atoms.positions[1, 1] += 0.01
        caller_before = caller_atoms.positions.copy()

        explorer = Explorer(
            caller_atoms, backend="mock", point_group="C2v", symmetry_tolerance=0.05
        )
        np.testing.assert_array_equal(caller_atoms.positions, caller_before)
        assert explorer.atoms_list[0] is not caller_atoms
        assert not np.allclose(explorer.atoms_list[0].positions, caller_before, atol=1e-6)

    def test_init_with_constraints_strategies_and_effective_optimizer(self, water_molecule):
        optimizer_kwargs = {"maxstep": 0.1}
        explorer = Explorer(
            water_molecule,
            backend="mock",
            constraints="fix 0",
            optimizer_kwargs=optimizer_kwargs,
        )
        assert explorer.constraint_manager.constraints_spec == "fix 0"
        assert explorer.optimizer_kwargs == optimizer_kwargs

        all_strategies = explorer.list_strategies()
        assert {"minima:local", "minima:interpolate", "ts:local", "path:neb", "path:irc"} <= set(
            all_strategies
        )
        assert all("description" in metadata for metadata in all_strategies.values())
        assert "local:minima" not in all_strategies
        assert "minima" in all_strategies["minima:local"]["aliases"]
        assert "local:minima" not in all_strategies["minima:local"]["aliases"]
        assert "minima:conformers" not in all_strategies["minima:global"]["aliases"]
        minima_strategies = explorer.list_strategies(kind="minima")
        assert minima_strategies == explorer.list_strategies(kind=" MINIMA ")
        assert {"minima:local", "minima:interpolate"} <= set(minima_strategies)
        assert all("ts:" not in n and "path:" not in n for n in minima_strategies)
        with pytest.raises(ValueError, match="Unknown strategy kind"):
            explorer.list_strategies(kind="bogus")

        for kwargs, expected_opt in (
            ({"target": "path", "strategy": "irc"}, "lbfgs"),
            ({"target": "minima", "local_optimizer": "default"}, "lbfgs"),
            ({"target": "ts", "local_optimizer": "default"}, "rfo"),
            ({"local_optimizer": "bfgs"}, "bfgs"),
        ):
            assert (
                Explorer(water_molecule.copy(), backend="mock", **kwargs).get_effective_optimizer()
                == expected_opt
            )


class TestExplorerExplainRun:
    def test_explain_run_invalid_backend_holonomic_and_dock_notes(self, water_molecule):
        bad_backend_info = Explorer(
            water_molecule.copy(), backend="nonexistent_backend"
        ).explain_run()
        assert bad_backend_info["valid"] is False
        assert "Unknown backend" in str(bad_backend_info["notes"])

        holo_info = Explorer(
            water_molecule.copy(),
            backend="mock",
            local_optimizer="trust-krylov",
            constraints=["fixinternals_bond 0,1"],
        ).explain_run()
        assert holo_info["valid"] is False
        assert "fixinternals" in str(holo_info["notes"]).lower()

        bad_str_info = Explorer(
            water_molecule.copy(),
            backend="mock",
            local_optimizer="trust-krylov",
            constraints="fixbondlength 0,1",
        ).explain_run()
        assert bad_str_info["valid"] is False
        assert "invalid constraints" in str(bad_str_info["notes"]).lower()
        assert "holonomic" not in str(bad_str_info["notes"]).lower()

        dock_info = Explorer(
            [water_molecule.copy(), water_molecule.copy()],
            backend="mock",
            target="minima",
            strategy="dock",
            dock_mode="mlip",
        ).explain_run()
        assert dock_info["valid"] is True
        assert "MLIP-dock" not in str(dock_info["notes"])

        # explain_run() must not mutate ConstraintManager or strip user FixAtoms afterwards.
        user_atoms = water_molecule.copy()
        user_fix = FixAtoms(indices=[0])
        user_atoms.set_constraint([user_fix])
        exp_user = Explorer(user_atoms, backend="mock", constraints="fix 0", symmetry=False)
        before_applied = dict(exp_user.constraint_manager._applied_by_atoms)
        assert exp_user.explain_run()["valid"] is True
        assert exp_user.constraint_manager._applied_by_atoms == before_applied
        exp_user.constraints = None
        assert user_atoms.constraints == [user_fix]


class TestExplorerErrorHandling:
    def test_validation_and_run_errors(self, water_molecule):
        with pytest.raises(ValueError, match="No atoms provided"):
            Explorer([], backend="mock").run()
        with pytest.raises(BackendError, match="Unknown backend|nonexistent_backend_xyz123"):
            Explorer(water_molecule.copy(), backend="nonexistent_backend_xyz123").run(
                steps=QUICK_STEPS
            )
        with pytest.raises(ValueError, match="requires multiple structures"):
            Explorer(water_molecule.copy(), backend="mock", target="path", strategy="neb").run(
                steps=QUICK_STEPS
            )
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
        initial_energy = probe_initial_energy(explorer, h2_molecule)
        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)

        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=False, min_steps=1, initial_energy=initial_energy
        )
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
        StandardTestAssertions.assert_optimization_result(
            result_dict, expect_converged=True, min_steps=0
        )
        assert result_dict["strategy"] == "custom"

        result_atoms = explorer.run(runner=lambda atoms_list, **_kw: atoms_list[0])
        StandardTestAssertions.assert_optimization_result(
            result_atoms, expected_keys=["optimized_atoms", "strategy"], min_steps=0
        )
        assert result_atoms["strategy"] == "custom"

    def test_run_with_calculate_frequencies(self, h2_molecule):
        explorer = Explorer(h2_molecule, backend="mock", target="minima", strategy="local")
        initial_energy = probe_initial_energy(explorer, h2_molecule)
        result = explorer.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX, calculate_frequencies=True)

        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=False, min_steps=1, initial_energy=initial_energy
        )
        freq_analysis = result["frequency_analysis"]
        StandardTestAssertions.assert_frequencies_valid(
            freq_analysis["frequencies"], expected_count=1, expected_imaginary=0
        )
        assert result["is_minimum"] is True
        assert freq_analysis["is_minimum"] is True
        assert result["free_energy_correction"] == pytest.approx(
            freq_analysis["thermodynamic_properties"]["free_energy_correction"]
        )

    def test_run_with_frequency_calculation_failure_and_profiler(self, h2_molecule):
        explorer = Explorer(h2_molecule, backend="mock", target="minima", strategy="local")
        with patch("famex.analysis.frequency.FrequencyAnalysis") as mock_freq:
            mock_freq.side_effect = RuntimeError("Frequency calc failed")
            with pytest.raises(RuntimeError, match="Frequency calc failed"):
                explorer.run(steps=QUICK_STEPS, fmax=VERY_LOOSE_FMAX, calculate_frequencies=True)

        prof_exp = Explorer(
            h2_molecule.copy(), backend="mock", profile=True, target="minima", strategy="local"
        )
        initial_energy = probe_initial_energy(prof_exp, h2_molecule)
        result = prof_exp.run(steps=QUICK_STEPS, fmax=LOOSE_FMAX)
        assert prof_exp.profiler is not None
        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=False, min_steps=1, initial_energy=initial_energy
        )
        assert sum(result["performance"]["calculator_calls"].values()) > 0
        assert len(result["performance"]["timings"]) > 0


def test_from_file_and_load_structure(water_molecule, h2_molecule, tmp_path):
    temp_path = tmp_path / "mol.xyz"
    water_molecule.copy().write(str(temp_path))

    basic = Explorer.from_file(temp_path, backend="mock")
    assert len(basic.atoms_list) == 1
    assert len(basic.atoms_list[0]) == 3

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
    assert (configured.backend, configured.model_name, configured.device, configured.target) == (
        "mock",
        "test_model",
        "cpu",
        "ts",
    )
    assert (configured.default_charge, configured.default_spin, configured.verbose) == (1, 2, 2)
    assert configured.profiler is not None

    with pytest.raises(FileNotFoundError, match="nonexistent_file.xyz|No such file|not found"):
        Explorer.from_file("nonexistent_file.xyz", backend="mock")

    loaded_file = basic.load_structure(temp_path)
    assert len(loaded_file) == 3
    assert basic.atoms_list == [loaded_file]
    loaded_atoms = basic.load_structure(h2_molecule.copy())
    assert loaded_atoms == h2_molecule
    assert basic.atoms_list == [loaded_atoms]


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
        assert "is_ts" in results
        assert "is_minimum" in results
        assert "hessian" not in explorer.calculate_frequencies(save_hessian=False)
        assert explorer.calculate_frequencies(atoms=water_molecule.copy())["n_atoms"] == len(
            water_molecule
        )
        assert (
            explorer.calculate_frequencies(method="  FINITE_DIFFERENCES  ")["method_used"]
            == "finite_differences"
        )

        partial = Explorer(water_molecule.copy(), backend="mock").calculate_frequencies(
            indices=[0, 1]
        )
        assert len(partial["frequencies"]) == 6
        assert partial["indices"] == [0, 1]

        # Open-shell spin multiplicity flows into electronic entropy without mutating caller atoms.
        open_h2 = h2_molecule.copy()
        open_h2.info["spin"] = 3
        open_res = Explorer(open_h2, backend="mock", default_spin=1).calculate_frequencies()
        expected_elec_s = SI_GAS_CONSTANT * math.log(3) * SI_J_PER_MOL_TO_EV
        assert open_res["thermodynamic_properties"]["entropy_elec"] == pytest.approx(
            expected_elec_s, rel=1e-5
        )
        default_water = water_molecule.copy()
        default_water.calc = None
        def_res = Explorer(
            default_water, backend="mock", default_charge=2, default_spin=3
        ).calculate_frequencies()
        assert "charge" not in default_water.info
        assert "spin" not in default_water.info
        assert default_water.calc is None
        assert def_res["thermodynamic_properties"]["entropy_elec"] == pytest.approx(
            expected_elec_s, rel=1e-5
        )

        # Applies Explorer constraints on an internal clone without mutating caller-owned Atoms.
        c_water0, c_water1 = water_molecule.copy(), water_molecule.copy()
        c_exp = Explorer([c_water0, c_water1], backend="mock", constraints="fix 0", symmetry=False)
        assert not c_water0.constraints
        assert not c_water1.constraints
        res0, res1 = c_exp.calculate_frequencies(c_water0), c_exp.calculate_frequencies(c_water1)
        assert not c_water0.constraints
        assert not c_water1.constraints
        assert res0["indices"] == [1, 2]
        assert res1["indices"] == [1, 2]
        assert np.asarray(res0["hessian"]).shape == (6, 6)
        assert np.asarray(res1["hessian"]).shape == (6, 6)

        # Upgrades Hessian-incapable managed calculator on the working clone.
        up_h2 = h2_molecule.copy()
        up_exp = Explorer(up_h2, backend="mock", symmetry=False)
        calc = up_exp._create_and_attach_calculator(up_h2, needs_hessian=False)
        calc.needs_hessian = False
        with patch.object(
            up_exp,
            "_create_and_attach_calculator",
            wraps=up_exp._create_and_attach_calculator,
        ) as spy_attach:
            up_exp.calculate_frequencies()
            spy_attach.assert_called_once()
            assert spy_attach.call_args.args[0] is not up_h2
            assert spy_attach.call_args.kwargs == {
                "needs_hessian": True,
                "molecular_symmetry": up_exp.molecular_symmetry,
                "use_manager_symmetry": False,
            }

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


def test_explorer_save_methods_and_vibrational_modes(water_molecule, tmp_path):
    atoms = water_molecule.copy()
    traj = [atoms, atoms.copy()]
    explorer = Explorer(atoms, backend="mock", symmetry=False)
    struct_path, traj_path, out_dir = (
        tmp_path / "out.xyz",
        tmp_path / "traj.xyz",
        tmp_path / "modes",
    )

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

    freq_result = {"frequencies": [1000.0], "normal_modes": np.zeros((9, 1))}
    explicit_atoms = h2_atoms()
    with patch("famex.io.modes.write_vibrational_modes", return_value=["mode_0.xyz"]) as mock_write:
        written = explorer.save_vibrational_modes(
            freq_result,
            out_dir,
            atoms=explicit_atoms,
            which="imaginary",
            mode_indices=[0],
            amplitude=0.25,
            nframes=12,
        )
        assert written == ["mode_0.xyz"]
        mock_write.assert_called_once_with(
            explicit_atoms,
            freq_result,
            out_dir,
            which="imaginary",
            mode_indices=[0],
            amplitude=0.25,
            nframes=12,
        )
        mock_write.reset_mock()
        explorer.save_vibrational_modes(freq_result, out_dir)
        assert mock_write.call_args.args[0] is explorer.atoms_list[0]

    with pytest.raises(RuntimeError, match="No structure available"):
        Explorer([], backend="mock").save_vibrational_modes(freq_result, out_dir)


def test_strategy_rejects_conflicting_explicit_endpoint_charges() -> None:
    a1, a2 = h2_atoms(0.74), h2_atoms(1.10)
    a1.info, a2.info = {"charge": 0, "spin": 1}, {"charge": -1, "spin": 1}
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
            ("ts", "sella-analytical", False, False, True),
            ("ts", "sella", False, False, False),
            ("ts", "trust-krylov", True, False, True),
        ],
    )
    def test_compute_needs_hessian_matrix(self, target, optimizer, freqs, cleanup, expected):
        assert (
            compute_needs_hessian(
                target, optimizer, calculate_frequencies=freqs, cleanup_frequencies=cleanup
            )
            is expected
        )

    def test_explorer_needs_hessian_and_forwarding(self, h2_molecule):
        for target, init_opt, override_opt, expected in (
            ("minima", "trust-krylov", None, True),
            ("ts", "trust-krylov", None, False),
            ("ts", "default", None, True),
            ("minima", "lbfgs", None, False),
            ("minima", "lbfgs", "trust-krylov", True),
            ("ts", "sella", "trust-krylov", False),
            ("ts", "sella", "rfo", True),
            ("ts", "sella", "default", True),
        ):
            exp = Explorer(
                h2_molecule.copy(), backend="mock", target=target, local_optimizer=init_opt
            )
            kw = {"local_optimizer_name": override_opt} if override_opt is not None else {}
            assert exp._needs_hessian(**kw) is expected

        exp_tk = Explorer(
            h2_molecule.copy(), backend="mock", target="minima", local_optimizer="trust-krylov"
        )
        atoms = h2_molecule.copy()
        with patch.object(
            exp_tk.calculator_manager, "create_and_attach_calculator", return_value=MagicMock()
        ) as mock_create:
            exp_tk._create_and_attach_calculator(atoms, needs_hessian=True)
            mock_create.assert_called_once_with(
                atoms, needs_hessian=True, molecular_symmetry=None, use_manager_symmetry=True
            )

    def test_force_finite_diff_hessian_and_non_mutation_of_caller_kwargs(self, h2_molecule) -> None:
        ts_kwargs: dict[str, object] = {}
        opt_kwargs = {"maxstep": 0.2}
        exp = Explorer(
            [h2_molecule.copy(), h2_molecule.copy()],
            backend="mock",
            target="ts",
            strategy="dhs",
            ts_kwargs=ts_kwargs,
            optimizer_kwargs=opt_kwargs,
            force_finite_diff_hessian=True,
        )
        assert build_optimizer_kwargs("rfo", exp, target="ts")["hessian_method"] == (
            "finite_differences"
        )
        assert "hessian_method" not in build_optimizer_kwargs("sella", exp, target="ts")
        assert "hessian_method" not in ts_kwargs
        exp.ts_kwargs["trust_radius"] = 0.05
        assert "trust_radius" not in ts_kwargs
        exp.optimizer_kwargs["maxstep"] = 0.05
        assert opt_kwargs["maxstep"] == 0.2


class TestExplorerStrategySelectionAndLoadingRegressions:
    def test_registered_strategy_metadata_and_aliases(self):
        import famex.strategies  # noqa: F401

        for strategy_name, exp_t, exp_s, exp_multi in (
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
        ):
            metadata = REGISTRY.get(strategy_name).metadata
            assert metadata.name == strategy_name == f"{exp_t}:{exp_s}"
            assert (metadata.target, metadata.strategy) == (exp_t, exp_s)
            assert metadata.requires_multiple_structures == exp_multi

        for alias, exp_t, exp_s in (
            ("neb", "path", "neb"),
            ("cineb", "path", "cineb"),
            ("minima", "minima", "local"),
            ("growing_string", "ts", "growing_string"),
            ("gsm", "ts", "growing_string"),
            ("dhs", "ts", "dhs"),
        ):
            assert REGISTRY.get(alias).metadata.name == f"{exp_t}:{exp_s}"
            structures = (
                [Atoms("H2"), Atoms("H2")]
                if exp_s in {"neb", "cineb", "growing_string", "dhs"}
                else Atoms("H2")
            )
            backend = "aimnet2" if exp_t == "ts" else "mock"
            explanation = Explorer(
                structures, backend=backend, target=exp_t, strategy=exp_s
            ).explain_run()
            assert explanation["valid"] is True
            assert explanation["strategy_key"] == f"{exp_t}:{exp_s}"
            if exp_t == "ts":
                assert (
                    Explorer(
                        structures, backend="mock", target=exp_t, strategy=exp_s
                    ).explain_run()["valid"]
                    is False
                )

    def test_invalid_strategy_and_ts_mock_rejection(self, water_dissociation_ts_guess):
        exp_invalid = Explorer(
            Atoms("H2"), backend="mock", target="invalid", strategy="nonexistent"
        )
        with pytest.raises(StrategyNotFoundError, match="No strategy found"):
            exp_invalid.explain_run()
        with pytest.raises(StrategyNotFoundError, match="No strategy found"):
            exp_invalid.run()

        ts_exp = Explorer(
            water_dissociation_ts_guess.copy(), backend="mock", target="ts", strategy="local"
        )
        with pytest.raises(ValueError, match="not suitable"):
            ts_exp.run(fmax=LOOSE_FMAX, steps=QUICK_STEPS)

    def test_multi_frame_loader_uses_last_frame_and_warns(self, tmp_path, caplog):
        a, b = Atoms("H", positions=[[0.0, 0.0, 0.0]]), Atoms("He", positions=[[1.0, 0.0, 0.0]])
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

    h2_primary, h2_other = h2_atoms(0.74), h2_atoms(1.10)
    exp = Explorer(h2_primary, backend="mock", symmetry=False)
    fake_local_sym = MagicMock(
        name="local_sym", should_project=True, active=False, point_group="D*h"
    )
    exp.molecular_symmetry = MagicMock(name="explorer_sym", should_project=True)
    seen_calcs: list[object] = []

    def _spy_freq_init(_self, atoms: Atoms, calculator=None, **_kwargs):
        _ = atoms
        seen_calcs.append(calculator)
        raise _StopAfterInitError("stop after init")

    with (
        patch("famex.analysis.symmetry.MolecularSymmetry", return_value=fake_local_sym) as mock_ms,
        patch.object(FrequencyAnalysis, "__init__", _spy_freq_init),
        pytest.raises(_StopAfterInitError, match="stop after init"),
    ):
        exp.calculate_frequencies(h2_other)

    mock_ms.assert_called_once()
    assert len(seen_calcs) == 1
    assert getattr(seen_calcs[0], "molecular_symmetry", None) is fake_local_sym
    assert h2_other.calc is None


def test_ensure_calculator_for_hessian_evicts_and_handles_wrappers() -> None:
    from famex.analysis.symmetry import unwrap_symmetry_calculator
    from famex.optimizers.ase_wrappers import ProfilerCalculatorWrapper
    from famex.potentials.mock_potential import MockCalculator
    from famex.utils.profiler import PerformanceProfiler

    # Profiler-wrapped managed calculator stays recognized and upgrades cleanly.
    h2_prof = h2_atoms()
    exp_prof = Explorer(h2_prof.copy(), backend="mock", profile=True)
    raw = exp_prof._create_and_attach_calculator(h2_prof, needs_hessian=False)
    inner = unwrap_symmetry_calculator(raw)
    inner.needs_hessian = False
    h2_prof.calc = ProfilerCalculatorWrapper(h2_prof.calc, PerformanceProfiler())
    assert exp_prof.calculator_manager.is_managed_calculator(h2_prof.calc) is True
    with patch("famex.backends.cache.evict_cached_calculator") as mock_evict_prof:
        exp_prof._ensure_calculator_for_hessian(h2_prof, want_hessian_calc=True)
    mock_evict_prof.assert_called_once_with(inner)

    # Ordering: BasePotential calls _release_for_reload() (evict + CUDA release) before attach.
    h2 = h2_atoms()
    exp = Explorer(h2, backend="mock")
    old_calc = MockCalculator()
    old_calc.needs_hessian = False  # type: ignore[attr-defined]
    exp.calculator_manager._created_calculators.add(old_calc)
    h2.calc = old_calc
    events: list[str] = []

    def _evict(c, **_kw) -> int:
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

    # Uncached CUDA BasePotential releases CUDA cache via _release_for_reload().
    uncached_calc = MockCalculator()
    uncached_calc.needs_hessian = False  # type: ignore[attr-defined]
    uncached_calc.device = "cuda:0"
    exp._device = "cuda:0"
    exp.calculator_manager._created_calculators.add(uncached_calc)
    h2.calc = uncached_calc
    with (
        patch("famex.backends.cache.evict_cached_calculator", return_value=0),
        patch("famex.potentials.base_potential.release_cuda_cache") as mock_bp_release,
        patch.object(exp, "_create_and_attach_calculator", side_effect=_attach),
    ):
        exp._ensure_calculator_for_hessian(h2)
    mock_bp_release.assert_called_once()

    # Non-BasePotential CUDA calculator evicts first, then releases CUDA cache after dropping refs.
    class _PlainCudaCalc:
        needs_hessian = False
        device = "cuda:0"

    plain_calc = _PlainCudaCalc()
    exp.calculator_manager._created_calculators.add(plain_calc)
    h2.calc = plain_calc  # type: ignore[assignment]
    plain_events: list[str] = []
    with (
        patch(
            "famex.backends.cache.evict_cached_calculator",
            side_effect=lambda _c: plain_events.append("evict") or 0,
        ) as mock_plain_evict,
        patch(
            "famex.utils.device.release_cuda_cache",
            side_effect=lambda **_kw: plain_events.append("cuda_release"),
        ) as mock_plain_release,
        patch.object(exp, "_create_and_attach_calculator", side_effect=_attach),
    ):
        exp._ensure_calculator_for_hessian(h2)
    mock_plain_evict.assert_called_once_with(plain_calc)
    mock_plain_release.assert_called_once_with(run_gc=True)
    assert plain_events == ["evict", "cuda_release"]


def test_explorer_setters_preserve_or_recreate_profiler() -> None:
    exp = Explorer(h2_atoms(), backend="mock", profile=True)
    orig_profiler = exp.profiler
    assert orig_profiler is not None

    exp.backend = "mock"
    assert exp.profiler is orig_profiler

    with patch("famex.core.explorer.resolve_backend_device", return_value="cuda:0"):
        exp.device = "cuda:0"
    assert exp.profiler is not None
    assert exp.profiler is not orig_profiler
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

    neutral, cation = h2_atoms(), h2_atoms()
    cation.info.update({"charge": 1, "spin": 2})

    calc_neutral = mgr.create_and_attach_calculator(neutral)
    assert calc_neutral.charge is None
    assert calc_neutral.mult is None
    e_neutral = neutral.get_potential_energy()
    assert mgr.create_and_attach_calculator(cation) is calc_neutral
    assert cation.get_potential_energy() - e_neutral == pytest.approx(0.25)
    assert calc_neutral.observed_charge_spin == [(0, 1), (1, 2)]

    exp = Explorer(h2_atoms(), backend="dummy_bp", device="cpu", symmetry=False, verbose=0)
    managed = exp.atoms_list[0]
    exp._create_and_attach_calculator(managed)
    e0 = managed.get_potential_energy()
    exp.default_charge, exp.default_spin = 1, 2
    assert managed.calc is None
    calc2 = exp._create_and_attach_calculator(managed)
    assert (calc2.default_charge, calc2.default_spin) == (1, 2)
    assert (managed.info["charge"], managed.info["spin"]) == (1, 2)
    assert managed.get_potential_energy() - e0 == pytest.approx(0.25)

    smiles_like = h2_atoms()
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


def test_explorer_validation_setters_and_batch_frequencies() -> None:
    for kw, match in (
        ({"default_charge": True}, "default_charge"),
        ({"default_spin": False}, "default_spin"),
        ({"default_spin": -1}, "default_spin"),
    ):
        with pytest.raises(ValueError, match=match):
            Explorer(h2_atoms(), backend="mock", **kw)  # type: ignore[arg-type]

    exp = Explorer(h2_atoms(), backend="mock", symmetry=False, verbose=1)
    managed = exp.atoms_list[0]
    for attr, value in (
        ("model_name", "custom-model"),
        ("task_name", "omat"),
        ("dftd3_functional", "pbe"),
    ):
        exp._create_and_attach_calculator(managed)
        setattr(exp, attr, value)
        assert getattr(exp, attr) == value
        assert managed.calc is None
    exp.model_path = None
    assert exp.model_path is None
    with pytest.raises(ValueError, match="verbose"):
        exp.verbose = -1
    assert exp.verbose == 1
    exp.verbose = 0
    assert exp.verbose == 0

    exp_batch = Explorer(h2_atoms(), backend="mock", symmetry=False)
    atoms_b = exp_batch.atoms_list[0]
    raw_b = exp_batch._create_and_attach_calculator(atoms_b, needs_hessian=False)
    raw_b.needs_hessian = False
    with (
        patch("famex.backends.cache.evict_cached_calculator") as mock_evict,
        patch(
            "famex.analysis.hessian.HessianCalculator.calculate_batch_hessian",
            return_value=np.eye(6),
        ),
    ):
        assert "frequencies" in exp_batch.calculate_frequencies(atoms_b, method="batch")
    mock_evict.assert_not_called()


def test_empty_atoms_rejected_at_construction_load_validate_and_explain() -> None:
    from famex.strategies.local import LocalMinimaStrategy

    with pytest.raises(ValueError, match="at least one atom"):
        Explorer(Atoms(), backend="mock")

    with pytest.raises(ValueError, match="at least one atom"):
        Explorer([Atoms()], backend="mock")

    explorer = Explorer(h2_atoms(), backend="mock", symmetry=False)
    with pytest.raises(ValueError, match="has no atoms|at least one atom"):
        explorer.load_structure(Atoms())

    strategy = LocalMinimaStrategy(explorer)
    with pytest.raises(ValueError, match="at least one atom"):
        strategy.validate_inputs([Atoms()])

    explorer.atoms_list = [Atoms()]
    explanation = explorer.explain_run()
    assert explanation["valid"] is False
    assert "Structure contains no atoms" in str(explanation["notes"])

    empty_list_explorer = Explorer([], backend="mock")
    assert empty_list_explorer.atoms_list == []
    empty_explanation = empty_list_explorer.explain_run()
    assert empty_explanation["valid"] is False
    assert "No structures loaded" in str(empty_explanation["notes"])

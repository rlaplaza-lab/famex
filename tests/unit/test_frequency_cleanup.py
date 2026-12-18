"""Tests for post-optimization frequency cleanup."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, Hookean

from famex.strategies.frequency_cleanup import (
    _apply_perturbation,
    _perturb_along_modes,
    _perturb_random,
    _resolve_cleanup_settings,
    _select_modes_to_follow,
    default_cleanup_optimizer_name,
    prepare_minima_hessian_optimizer_kwargs,
    relevant_imaginary_count,
    run_frequency_cleanup,
    stationary_point_is_clean,
    target_imaginary_count,
)
from tests.helpers import HarmonicCalculator


class TestFrequencyCleanupHelpers:
    def test_default_cleanup_optimizer_name(self):
        assert default_cleanup_optimizer_name("minima") == "trust-krylov"
        assert default_cleanup_optimizer_name("ts") == "rfo"

    def test_minima_cleanup_settings_prefer_optimizer_kwargs(self):
        explorer = MagicMock()
        explorer.optimizer_kwargs = {
            "cleanup_frequency_max_attempts": 5,
            "cleanup_frequency_steps": 50,
        }
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 1,
            "cleanup_frequency_steps": 2,
            "cleanup_frequency_optimizer": "bfgs",
        }
        optimizer, attempts, steps = _resolve_cleanup_settings(explorer, "minima")
        assert attempts == 5
        assert steps == 50
        # optimizer key only in ts_kwargs → fall back
        assert optimizer == "bfgs"

    def test_prepare_minima_hessian_optimizer_kwargs_for_trust_krylov(self):
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.force_finite_diff_hessian = False

        kwargs = prepare_minima_hessian_optimizer_kwargs("trust-krylov", explorer)

        assert kwargs["hessian_method"] == "auto"
        assert kwargs["hessian_update_freq"] == 1
        assert kwargs["use_bfgs_update"] is False
        assert kwargs["trust_radius"] == 1.0
        assert kwargs["max_trust_radius"] == 10.0

    def test_target_imaginary_count(self):
        assert target_imaginary_count("minima") == 0
        assert target_imaginary_count("ts") == 1

    def test_stationary_point_is_clean(self):
        assert stationary_point_is_clean({"is_minimum": True}, "minima")
        assert not stationary_point_is_clean({"is_minimum": False}, "minima")
        assert stationary_point_is_clean({"is_ts": True}, "ts")
        assert not stationary_point_is_clean({"is_ts": False}, "ts")

    def test_relevant_imaginary_count(self):
        minima_freq = {
            "minima_analysis": {"n_significant_imaginary_frequencies": 2},
        }
        ts_freq = {
            "ts_analysis": {"n_imaginary_frequencies": 1},
        }
        assert relevant_imaginary_count(minima_freq, "minima") == 2
        assert relevant_imaginary_count(ts_freq, "ts") == 1


class TestSelectModesToFollow:
    def test_minima_follows_all_imaginary(self):
        frequencies = np.array([-200.0, -120.0, 300.0, 450.0])
        assert _select_modes_to_follow(frequencies, "minima") == [0, 1]

    def test_minima_clean_returns_empty(self):
        frequencies = np.array([100.0, 200.0, 300.0])
        assert _select_modes_to_follow(frequencies, "minima") == []

    def test_ts_keeps_reaction_mode_removes_extras(self):
        # -500 is the most negative (reaction coordinate); -150 is the extra to remove.
        frequencies = np.array([-500.0, -150.0, 300.0])
        assert _select_modes_to_follow(frequencies, "ts") == [1]

    def test_ts_collapsed_follows_softest_real_mode(self):
        frequencies = np.array([80.0, 400.0, 250.0])
        assert _select_modes_to_follow(frequencies, "ts") == [0]

    def test_ts_single_imaginary_is_clean(self):
        frequencies = np.array([-300.0, 200.0, 400.0])
        assert _select_modes_to_follow(frequencies, "ts") == []


class TestPerturbations:
    def _two_atom_system(self):
        return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])

    def test_perturb_along_modes_moves_geometry(self):
        atoms = self._two_atom_system()
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0])
        frequency_result = {
            "frequencies": [-250.0],
            "normal_modes": mode.reshape(6, 1).tolist(),
        }
        start = atoms.positions.copy()
        applied = _perturb_along_modes(
            atoms, frequency_result, "minima", amplitude=0.1, rng=np.random.default_rng(0)
        )
        assert applied is True
        assert not np.allclose(atoms.positions, start)

    def test_perturb_along_modes_supports_subset_indices(self):
        atoms = Atoms("H3", positions=[[0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
        frequency_result = {
            "frequencies": [-250.0],
            "normal_modes": np.array([[0.0], [0.0], [1.0]]).tolist(),
            "indices": [1],
        }
        start = atoms.positions.copy()
        applied = _perturb_along_modes(
            atoms, frequency_result, "minima", amplitude=0.1, rng=np.random.default_rng(0)
        )
        assert applied is True
        assert np.allclose(atoms.positions[0], start[0])
        assert not np.allclose(atoms.positions[1], start[1])

    def test_perturb_along_modes_bails_on_unmapped_subset(self):
        atoms = self._two_atom_system()
        frequency_result = {
            "frequencies": [-250.0],
            "normal_modes": np.array([[0.0], [0.0], [1.0]]).tolist(),
            "indices": [0, 1],
        }
        applied = _perturb_along_modes(
            atoms, frequency_result, "minima", amplitude=0.1, rng=np.random.default_rng(0)
        )
        assert applied is False

    def test_perturb_along_modes_clean_ts_returns_false(self):
        atoms = self._two_atom_system()
        mode = np.eye(6)[:, :1]
        frequency_result = {
            "frequencies": [-300.0],
            "normal_modes": mode.tolist(),
        }
        # Single imaginary mode => TS already clean => nothing to follow.
        applied = _perturb_along_modes(
            atoms, frequency_result, "ts", amplitude=0.1, rng=np.random.default_rng(0)
        )
        assert applied is False

    def test_perturb_random_moves_geometry(self):
        atoms = self._two_atom_system()
        start = atoms.positions.copy()
        _perturb_random(atoms, amplitude=0.1, rng=np.random.default_rng(0))
        assert not np.allclose(atoms.positions, start)

    def test_perturbation_respects_fixed_atoms(self):
        atoms = self._two_atom_system()
        atoms.set_constraint(FixAtoms(indices=[0]))
        start = atoms.positions.copy()
        _perturb_random(atoms, amplitude=0.2, rng=np.random.default_rng(1))
        # Fixed atom must not move; free atom should.
        assert np.allclose(atoms.positions[0], start[0])
        assert not np.allclose(atoms.positions[1], start[1])

    def test_mode_perturbation_respects_fixed_atoms(self):
        atoms = self._two_atom_system()
        atoms.set_constraint(FixAtoms(indices=[0]))
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0])
        frequency_result = {
            "frequencies": [-250.0],
            "normal_modes": mode.reshape(6, 1).tolist(),
        }
        start = atoms.positions.copy()
        applied = _perturb_along_modes(
            atoms, frequency_result, "minima", amplitude=0.1, rng=np.random.default_rng(0)
        )
        assert applied is True
        assert np.allclose(atoms.positions[0], start[0])
        assert not np.allclose(atoms.positions[1], start[1])

    def test_apply_perturbation_respects_hookean_constraint(self):
        atoms = self._two_atom_system()
        atoms.set_constraint(Hookean(a1=0, a2=1, k=5.0, rt=0.1))
        initial_bond = float(np.linalg.norm(atoms.positions[1] - atoms.positions[0]))
        _perturb_random(atoms, amplitude=0.05, rng=np.random.default_rng(2))
        final_bond = float(np.linalg.norm(atoms.positions[1] - atoms.positions[0]))
        assert abs(final_bond - initial_bond) <= 0.1 + 1e-6

    def test_apply_perturbation_prefers_mode_then_random(self):
        atoms = self._two_atom_system()
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0])
        mode_result = {
            "frequencies": [-250.0],
            "normal_modes": mode.reshape(6, 1).tolist(),
        }
        assert (
            _apply_perturbation(
                atoms, mode_result, "minima", amplitude=0.1, rng=np.random.default_rng(0)
            )
            == "mode"
        )

        atoms2 = self._two_atom_system()
        empty_result: dict = {"frequencies": [], "normal_modes": []}
        assert (
            _apply_perturbation(
                atoms2, empty_result, "minima", amplitude=0.1, rng=np.random.default_rng(0)
            )
            == "random"
        )


class TestRunFrequencyCleanup:
    def test_skips_when_already_clean(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        explorer = MagicMock()
        explorer.calculate_frequencies.return_value = {
            "is_minimum": True,
            "minima_analysis": {"n_significant_imaginary_frequencies": 0},
        }
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {}

        _, freq_result, cleanup_steps, summary = run_frequency_cleanup(
            atoms,
            explorer,
            target="minima",
            fmax=0.05,
            temperature=298.15,
            verbose=0,
            prepare_optimizer_kwargs=lambda _name, _explorer: {},
            prepare_frequency_kwargs=None,
        )

        assert freq_result["is_minimum"] is True
        assert cleanup_steps == 0
        assert summary["skipped"] is True
        explorer.calculate_frequencies.assert_called_once()

    def test_runs_cleanup_from_current_geometry(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 1,
            "cleanup_frequency_steps": 2,
        }
        explorer.calculate_frequencies.side_effect = [
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
            },
            {
                "is_minimum": True,
                "minima_analysis": {"n_significant_imaginary_frequencies": 0},
            },
        ]

        initial_positions = atoms.positions.copy()
        with patch(
            "famex.strategies.frequency_cleanup._get_local_optimizer_class"
        ) as mock_get_optimizer:
            mock_optimizer = MagicMock()
            mock_optimizer.return_value.run.return_value = True
            mock_optimizer.return_value.get_number_of_steps.return_value = 2
            mock_get_optimizer.return_value = mock_optimizer

            result_atoms, freq_result, cleanup_steps, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _name, _explorer: {},
                prepare_frequency_kwargs=None,
            )

        assert result_atoms is atoms
        assert atoms.positions.shape == initial_positions.shape
        mock_optimizer.assert_called_once_with(atoms, verbose=0)
        assert cleanup_steps >= 0
        assert summary["is_clean"] is True
        assert freq_result["is_minimum"] is True
        assert explorer.calculate_frequencies.call_count == 2

    def test_perturbs_geometry_between_attempts(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 2,
            "cleanup_frequency_steps": 2,
        }
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0]).reshape(6, 1).tolist()
        # Stays dirty after attempt 1 (forces a perturbation before attempt 2),
        # then becomes clean.
        explorer.calculate_frequencies.side_effect = [
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
                "frequencies": [-250.0],
                "normal_modes": mode,
            },
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
                "frequencies": [-250.0],
                "normal_modes": mode,
            },
            {
                "is_minimum": True,
                "minima_analysis": {"n_significant_imaginary_frequencies": 0},
                "frequencies": [250.0],
                "normal_modes": mode,
            },
        ]

        positions_before_attempt2 = {}
        call_count = {"n": 0}

        def fake_optimizer_factory(_atoms, **_kwargs):
            opt = MagicMock()
            opt.run.return_value = True
            opt.get_number_of_steps.return_value = 1

            def record_run(*_args, **_kwargs):
                call_count["n"] += 1
                if call_count["n"] == 2:
                    positions_before_attempt2["pos"] = _atoms.positions.copy()
                return True

            opt.run.side_effect = record_run
            return opt

        with patch(
            "famex.strategies.frequency_cleanup._get_local_optimizer_class"
        ) as mock_get_optimizer:
            mock_get_optimizer.return_value = fake_optimizer_factory

            start = atoms.positions.copy()
            _, _, _, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _name, _explorer: {},
                prepare_frequency_kwargs=None,
            )

        # Two optimization attempts ran, and a mode-following perturbation was
        # applied before the second attempt (geometry changed between them).
        assert len(summary["attempts"]) == 2
        assert summary["attempts"][0]["perturbation"] is None
        assert summary["attempts"][1]["perturbation"] == "mode"
        assert "pos" in positions_before_attempt2
        assert not np.allclose(positions_before_attempt2["pos"], start)

    def test_perturb_along_modes_false_when_only_fixed_atoms_move(self):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        atoms.set_constraint(FixAtoms(indices=[0]))
        # Mode has non-zero amplitude ONLY on fixed atom 0.
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).reshape(6, 1).tolist()
        freq_res = {"frequencies": [-250.0], "normal_modes": mode}
        assert (
            _perturb_along_modes(
                atoms, freq_res, "minima", amplitude=0.1, rng=np.random.default_rng(0)
            )
            is False
        )
        # _apply_perturbation must therefore fall back to random kick on free atom 1.
        start = atoms.positions.copy()
        kind = _apply_perturbation(
            atoms, freq_res, "minima", amplitude=0.1, rng=np.random.default_rng(0)
        )
        assert kind == "random"
        assert np.allclose(atoms.positions[0], start[0])
        assert not np.allclose(atoms.positions[1], start[1])

    def test_skips_redundant_hessian_on_attempt_1_zero_steps(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 2,
            "cleanup_frequency_steps": 2,
        }
        explorer.calculate_frequencies.side_effect = [
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
            },
            {
                "is_minimum": True,
                "minima_analysis": {"n_significant_imaginary_frequencies": 0},
            },
        ]

        steps_seq = [0, 2]

        def _fake_opt_factory(_atoms, **_kwargs):
            opt = MagicMock()
            opt.run.return_value = True
            opt.get_number_of_steps.return_value = steps_seq.pop(0)
            return opt

        with patch(
            "famex.strategies.frequency_cleanup._get_local_optimizer_class",
            return_value=_fake_opt_factory,
        ):
            _, freq_result, total_steps, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _n, _e: {},
                prepare_frequency_kwargs=None,
            )

        # Only 2 frequency calls total (initial + after attempt 2), NOT 3.
        assert explorer.calculate_frequencies.call_count == 2
        assert total_steps == 2
        assert freq_result["is_minimum"] is True
        assert summary["is_clean"] is True

    def test_keeps_best_attempt_and_drops_initial_hessian_on_retry(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 2,
            "cleanup_frequency_steps": 2,
        }
        # Initial: 3 imag -> attempt 1: 1 imag (best!) -> attempt 2: 2 imag (worse!)
        explorer.calculate_frequencies.side_effect = [
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 3},
            },
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
            },
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 2},
            },
        ]
        seen_init_hess: list[bool] = []
        attempt1_pos: dict[str, np.ndarray] = {}
        call_idx = {"n": 0}

        def _fake_opt_factory(target_atoms, **kwargs):
            seen_init_hess.append("initial_hessian" in kwargs)
            opt = MagicMock()
            opt.get_number_of_steps.return_value = 1

            def _run(*_a, **_k):
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    pos = target_atoms.positions.copy()
                    pos[1, 0] += 0.25
                    target_atoms.set_positions(pos)
                    attempt1_pos["pos"] = pos.copy()
                else:
                    pos = target_atoms.positions.copy()
                    pos[1, 0] += 0.75
                    target_atoms.set_positions(pos)
                return True

            opt.run.side_effect = _run
            return opt

        with patch(
            "famex.strategies.frequency_cleanup._get_local_optimizer_class",
            return_value=_fake_opt_factory,
        ):
            res_atoms, freq_result, _, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _n, _e: {"initial_hessian": np.eye(6)},
                prepare_frequency_kwargs=None,
            )

        assert res_atoms is atoms
        assert seen_init_hess == [True, False]
        assert summary["final_imaginary_count"] == 1
        assert freq_result["minima_analysis"]["n_significant_imaginary_frequencies"] == 1
        np.testing.assert_allclose(atoms.positions, attempt1_pos["pos"])

    def test_resets_to_best_geometry_before_retry_when_attempt_worsens(
        self, h2_equilibrium_molecule
    ):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        initial_pos = atoms.positions.copy()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 2,
            "cleanup_frequency_steps": 2,
        }
        # Initial: 1 imag -> attempt 1 worsens to 3 imag -> attempt 2 should start from initial (1 imag)
        explorer.calculate_frequencies.side_effect = [
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
            },
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 3},
            },
            {
                "is_minimum": True,
                "minima_analysis": {"n_significant_imaginary_frequencies": 0},
            },
        ]
        call_idx = {"n": 0}
        retry_start_pos: dict[str, np.ndarray] = {}

        def _fake_opt_factory(target_atoms, **_kwargs):
            opt = MagicMock()
            opt.get_number_of_steps.return_value = 1
            opt.converged.return_value = True

            def _run(*_a, **_k):
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    # Move far away on attempt 1 (which worsens imag count).
                    target_atoms.set_positions(
                        initial_pos + np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
                    )
                return True

            opt.run.side_effect = _run
            return opt

        def _spy_perturb(target_atoms, freq_res, target, amplitude, rng):
            retry_start_pos["pos"] = target_atoms.positions.copy()
            return "random"

        with (
            patch(
                "famex.strategies.frequency_cleanup._get_local_optimizer_class",
                return_value=_fake_opt_factory,
            ),
            patch(
                "famex.strategies.frequency_cleanup._apply_perturbation",
                side_effect=_spy_perturb,
            ),
        ):
            _, _, _, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _n, _e: {},
                prepare_frequency_kwargs=None,
            )

        assert summary["is_clean"] is True
        assert summary["attempts"][1]["n_imaginary_before"] == 1
        np.testing.assert_allclose(retry_start_pos["pos"], initial_pos)

    def test_zero_step_attempt_records_best_converged_consistently(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = HarmonicCalculator()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 1,
            "cleanup_frequency_steps": 2,
        }
        explorer.calculate_frequencies.return_value = {
            "is_minimum": False,
            "minima_analysis": {"n_significant_imaginary_frequencies": 1},
        }

        def _fake_opt_factory(_atoms, **_kwargs):
            opt = MagicMock()
            opt.run.return_value = True
            opt.get_number_of_steps.return_value = 0
            opt.converged.return_value = True
            return opt

        with patch(
            "famex.strategies.frequency_cleanup._get_local_optimizer_class",
            return_value=_fake_opt_factory,
        ):
            _, _, _, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _n, _e: {},
                prepare_frequency_kwargs=None,
            )

        assert summary["is_clean"] is False
        assert summary["converged"] is True

    def test_perturbs_before_attempt_1_when_already_force_converged(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        # k=0.01 -> max force = 0.0074 <= fmax=0.05, so already_force_converged is True
        atoms.calc = HarmonicCalculator(k=0.01)
        start_pos = atoms.positions.copy()
        explorer = MagicMock()
        explorer.optimizer_kwargs = {}
        explorer.ts_kwargs = {
            "cleanup_frequency_max_attempts": 1,
            "cleanup_frequency_steps": 2,
        }
        mode = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0]).reshape(6, 1).tolist()
        explorer.calculate_frequencies.side_effect = [
            {
                "is_minimum": False,
                "minima_analysis": {"n_significant_imaginary_frequencies": 1},
                "frequencies": [-250.0],
                "normal_modes": mode,
            },
            {
                "is_minimum": True,
                "minima_analysis": {"n_significant_imaginary_frequencies": 0},
                "frequencies": [250.0],
                "normal_modes": mode,
            },
        ]

        seen_pos: dict[str, np.ndarray] = {}

        def _fake_opt_factory(target_atoms, **_kwargs):
            seen_pos["pos"] = target_atoms.positions.copy()
            opt = MagicMock()
            opt.run.return_value = True
            opt.get_number_of_steps.return_value = 2
            opt.converged.return_value = True
            return opt

        with patch(
            "famex.strategies.frequency_cleanup._get_local_optimizer_class",
            return_value=_fake_opt_factory,
        ):
            _, _, total_steps, summary = run_frequency_cleanup(
                atoms,
                explorer,
                target="minima",
                fmax=0.05,
                temperature=298.15,
                verbose=0,
                prepare_optimizer_kwargs=lambda _n, _e: {},
                prepare_frequency_kwargs=None,
            )

        assert summary["is_clean"] is True
        assert total_steps == 2
        assert summary["attempts"][0]["perturbation"] == "mode"
        assert not np.allclose(seen_pos["pos"], start_pos)

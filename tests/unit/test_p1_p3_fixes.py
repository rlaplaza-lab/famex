"""Targeted regression tests for P1 efficiency and P3 bug fixes."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.core.constraint_manager import ConstraintManager
from famex.core.explorer import Explorer
from famex.strategies.helpers import refine_ts_guess_workflow


class TestSetHessianHonored:
    def test_ensure_calculated_does_not_overwrite_set_hessian(self, water_molecule):
        atoms = water_molecule.copy()
        atoms.calc = MagicMock()
        freq = FrequencyAnalysis(atoms=atoms, calculator=atoms.calc, verbose=0)
        custom = np.eye(3 * len(atoms), dtype=np.float64) * 2.5
        freq.set_hessian(custom)

        called = False
        original = freq.calculate_hessian

        def _guarded(*args, **kwargs):
            nonlocal called
            called = True
            return original(*args, **kwargs)

        freq.calculate_hessian = _guarded  # type: ignore[method-assign]
        freqs = freq.get_frequencies()
        assert called is False
        np.testing.assert_allclose(freq._hessian, custom)
        assert isinstance(freqs, np.ndarray)
        assert freqs.ndim == 1
        assert freqs.size > 0


class TestConstraintManagerIdentityCache:
    def test_cache_key_uses_atoms_identity(self):
        atoms_a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        atoms_b = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        c1 = MagicMock(name="c1")
        c1.adjust_positions = MagicMock()
        c2 = MagicMock(name="c2")
        c2.adjust_positions = MagicMock()

        manager = ConstraintManager(constraints_spec=[c1], cache_parsed=True)
        first = manager.apply_constraints(atoms_a)
        manager.constraints_spec = [c2]
        second_same = manager.apply_constraints(atoms_a)
        third_other = manager.apply_constraints(atoms_b)

        assert first[0] is c1
        assert second_same[0] is c1
        assert third_other[0] is c2


class TestExplorerFromFileWarning:
    def test_from_file_warns_on_multi_frame(self, water_molecule, famex_caplog):
        first = water_molecule.copy()
        last = water_molecule.copy()
        last.positions[0, 0] += 0.5
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as handle:
            temp_path = handle.name
            first.write(temp_path)
        try:
            with (
                patch("famex.core.explorer.read_geometry", return_value=[first, last]),
                famex_caplog.at_level("WARNING", logger="famex.core.explorer"),
            ):
                explorer = Explorer.from_file(temp_path, backend="mock")
            assert len(explorer.atoms_list) == 1
            np.testing.assert_allclose(explorer.atoms_list[0].positions, last.positions)
            assert any("using the last frame only" in rec.message for rec in famex_caplog.records)
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestRefineTsGuessReusesFrequencies:
    def test_refine_skips_validate_when_frequencies_present(self):
        ts_guess = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])
        strategy = MagicMock()
        strategy.explorer = MagicMock()
        strategy.prepare_result.side_effect = lambda atoms, **kw: {
            "optimized_atoms": atoms,
            **kw,
        }
        fake_ts = {
            "optimized_atoms": ts_guess,
            "steps_taken": 1,
            "converged": True,
            "frequency_analysis": {
                "is_ts": True,
                "n_imaginary_frequencies": 1,
                "ts_analysis": {
                    "is_transition_state": True,
                    "n_imaginary_frequencies": 1,
                },
            },
        }

        with pytest.MonkeyPatch.context() as mp:
            from famex.strategies import helpers as helpers_mod
            from famex.strategies import ts as ts_mod

            class _FakeLocalTS:
                def __init__(self, explorer):
                    self.explorer = explorer

                def run(self, *_args, **_kwargs):
                    return fake_ts

            def _boom(*_a, **_k):
                raise AssertionError("validate_ts_structure should not run")

            mp.setattr(ts_mod, "LocalTSStrategy", _FakeLocalTS)
            mp.setattr(helpers_mod, "validate_ts_structure", _boom)

            result = refine_ts_guess_workflow(
                strategy,
                ts_guess,
                fmax=0.05,
                steps=10,
                local_optimizer_name="rfo",
                calculate_frequencies=True,
                validate_ts=True,
                ts_run_kwargs={},
            )

        assert result["ts_validation"]["is_transition_state"] is True

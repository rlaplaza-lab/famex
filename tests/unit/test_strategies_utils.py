"""Tests for strategy utility functions."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms

from famex.strategies.utils import StrategyUtils


class TestStrategyUtils:
    """Tests for StrategyUtils class."""

    def test_ensure_charge_spin_info_with_info(self, h2_equilibrium_molecule):
        """Test ensure_charge_spin_info when atoms.info exists."""
        atoms = h2_equilibrium_molecule.copy()
        atoms.info = {}

        StrategyUtils.ensure_charge_spin_info(atoms, charge=0, spin=1)

        assert atoms.info["charge"] == 0
        assert atoms.info["spin"] == 1

    def test_ensure_charge_spin_info_preserves_existing(self, h2_equilibrium_molecule):
        """Test ensure_charge_spin_info preserves existing values."""
        atoms = h2_equilibrium_molecule.copy()
        atoms.info = {"charge": 2, "spin": 3}

        StrategyUtils.ensure_charge_spin_info(atoms, charge=0, spin=1)

        assert atoms.info["charge"] == 2  # Preserved
        assert atoms.info["spin"] == 3  # Preserved

    def test_ensure_charge_spin_info_no_info(self, h2_equilibrium_molecule):
        """Test ensure_charge_spin_info when atoms.info doesn't exist."""
        atoms = h2_equilibrium_molecule.copy()
        # Remove info attribute if it exists
        if hasattr(atoms, "info"):
            delattr(atoms, "info")

        # Should not raise error
        StrategyUtils.ensure_charge_spin_info(atoms, charge=0, spin=1)

    def test_get_step_count_from_nsteps_attr(self):
        """Test get_step_count when optimizer has nsteps attribute."""
        optimizer = MagicMock(spec=["nsteps"])
        optimizer.nsteps = 5

        result = StrategyUtils.get_step_count(optimizer)

        assert result == 5

    def test_get_step_count_from_get_number_of_steps(self):
        """Test get_step_count when optimizer has get_number_of_steps method."""
        optimizer = MagicMock()
        optimizer.get_number_of_steps.return_value = 10

        result = StrategyUtils.get_step_count(optimizer)

        assert result == 10
        optimizer.get_number_of_steps.assert_called_once()

    def test_get_step_count_float_conversion(self):
        """Test get_step_count converts float nsteps to int."""
        optimizer = MagicMock(spec=["nsteps"])
        optimizer.nsteps = 5.0

        result = StrategyUtils.get_step_count(optimizer)

        assert result == 5
        assert isinstance(result, int)

    def test_get_step_count_none(self):
        """Test get_step_count returns None when not available."""
        optimizer = MagicMock(spec=[])

        result = StrategyUtils.get_step_count(optimizer)

        assert result is None

    def test_get_convergence_status_callable_no_args(self, h2_equilibrium_molecule):
        """Test get_convergence_status with callable converged that takes no args."""
        atoms = h2_equilibrium_molecule.copy()
        optimizer = MagicMock()
        optimizer.converged = MagicMock(return_value=True)

        result = StrategyUtils.get_convergence_status(optimizer, atoms)

        assert result is True
        optimizer.converged.assert_called_once()

    def test_get_convergence_status_callable_with_args(self, h2_equilibrium_molecule):
        """Test get_convergence_status with callable converged that needs forces."""
        atoms = h2_equilibrium_molecule.copy()
        atoms.calc = MagicMock()
        atoms.calc.get_forces.return_value = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

        optimizer = MagicMock()

        def converged_func(*args):
            if len(args) == 0:
                raise TypeError("needs argument")
            return True

        optimizer.converged = converged_func

        result = StrategyUtils.get_convergence_status(optimizer, atoms)

        assert isinstance(result, bool)
        assert result is True

    def test_get_convergence_status_non_callable(self, h2_equilibrium_molecule):
        """Test get_convergence_status with non-callable converged attribute."""
        atoms = h2_equilibrium_molecule.copy()
        optimizer = MagicMock()
        optimizer.converged = True

        result = StrategyUtils.get_convergence_status(optimizer, atoms)

        assert result is True

    def test_get_convergence_status_no_converged(self, h2_equilibrium_molecule):
        """Test get_convergence_status when converged attribute doesn't exist."""
        atoms = h2_equilibrium_molecule.copy()
        optimizer = MagicMock()
        del optimizer.converged

        result = StrategyUtils.get_convergence_status(optimizer, atoms)

        assert result is False

    @pytest.mark.parametrize(
        ("scenario", "expected_result"),
        [
            ("supports_batch", True),
            ("no_calculate_batch", False),
            ("no_supports_attr", False),
            ("supports_false", False),
            ("none_calculator", False),
        ],
        ids=[
            "supports_batch",
            "no_calculate_batch",
            "no_supports_attr",
            "supports_false",
            "none_calculator",
        ],
    )
    def test_check_batch_support_scenarios(self, scenario, expected_result):
        """Test check_batch_support with various calculator configurations."""
        if scenario == "supports_batch":
            calculator = MagicMock()
            calculator.supports_batch_evaluation = True
            calculator.calculate_batch = MagicMock()
        elif scenario == "no_calculate_batch":
            calculator = MagicMock()
            calculator.supports_batch_evaluation = True
            del calculator.calculate_batch
        elif scenario == "no_supports_attr":
            calculator = MagicMock()
            calculator.calculate_batch = MagicMock()
            del calculator.supports_batch_evaluation
        elif scenario == "supports_false":
            calculator = MagicMock()
            calculator.supports_batch_evaluation = False
            calculator.calculate_batch = MagicMock()
        elif scenario == "none_calculator":
            calculator = None
        else:
            pytest.fail(f"Unknown scenario: {scenario}")

        result = StrategyUtils.check_batch_support(calculator)
        assert result is expected_result

    def test_calculate_batch_energies_forces_batch_success(self, mock_backend):
        """Test calculate_batch_energies_forces with successful batch calculation."""
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
        atoms1.calc = mock_backend
        atoms2.calc = mock_backend

        path = [atoms1, atoms2]
        calculator = MagicMock()
        calculator.calculate_batch.return_value = [
            {"energy": 1.0, "forces": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])},
            {"energy": 1.1, "forces": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])},
        ]

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            path, calculator, True
        )

        assert len(energies) == 2
        assert len(forces_list) == 2
        assert energies[0] == 1.0
        assert energies[1] == 1.1
        assert batch_ok is True

    def test_calculate_batch_energies_forces_batch_matches_serial(self, mock_backend):
        """Batch and serial StrategyUtils paths return the same energies/forces."""
        from ase.calculators.calculator import Calculator, all_changes

        class TwinPathCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.supports_batch_evaluation = True
                self.batch_calls = 0
                self.single_calls = 0

            def _eval(self, atoms: Atoms) -> dict[str, object]:
                energy = 0.05 * float(np.sum(atoms.positions**2))
                forces = -0.1 * (atoms.positions - np.mean(atoms.positions, axis=0, keepdims=True))
                return {"energy": energy, "forces": np.asarray(forces, dtype=float)}

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                self.single_calls += 1
                assert atoms is not None
                self.results = self._eval(atoms)

            def calculate_batch(self, atoms_list, properties=None):
                self.batch_calls += 1
                return [self._eval(atoms) for atoms in atoms_list]

        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
        calc_batch = TwinPathCalc()
        calc_serial = TwinPathCalc()
        calc_serial.supports_batch_evaluation = False
        path_batch = [atoms1.copy(), atoms2.copy()]
        path_serial = [atoms1.copy(), atoms2.copy()]
        for atoms in path_batch:
            atoms.calc = calc_batch
        for atoms in path_serial:
            atoms.calc = calc_serial

        e_b, f_b, ok_b = StrategyUtils.calculate_batch_energies_forces(path_batch, calc_batch, True)
        e_s, f_s, ok_s = StrategyUtils.calculate_batch_energies_forces(
            path_serial, calc_serial, False
        )
        assert ok_b is True and ok_s is False
        assert calc_batch.batch_calls == 1 and calc_batch.single_calls == 0
        # Serial path calls get_potential_energy + get_forces per image.
        assert calc_serial.batch_calls == 0 and calc_serial.single_calls == 4
        assert e_b == pytest.approx(e_s, abs=1e-12, rel=0.0)
        for fb, fs in zip(f_b, f_s, strict=True):
            np.testing.assert_allclose(fb, fs, atol=1e-12, rtol=0.0)

    def test_calculate_batch_energies_forces_batch_fallback(self, mock_backend):
        """Test calculate_batch_energies_forces falls back to individual calculations."""
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
        atoms1.calc = mock_backend
        atoms2.calc = mock_backend

        path = [atoms1, atoms2]
        calculator = MagicMock()
        calculator.calculate_batch.side_effect = RuntimeError("Batch failed")

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            path, calculator, True
        )

        assert len(energies) == 2
        assert len(forces_list) == 2
        assert batch_ok is False

    def test_calculate_batch_energies_forces_clears_partial_batch(self, mock_backend):
        """Partial batch appends must be cleared before individual fallback."""
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
        atoms1.calc = mock_backend
        atoms2.calc = mock_backend

        path = [atoms1, atoms2]
        calculator = MagicMock()

        class _PartialResults:
            def __iter__(self):
                yield {"energy": 1.0, "forces": np.zeros((2, 3))}
                raise RuntimeError("mid-batch failure")

        calculator.calculate_batch.return_value = _PartialResults()

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            path, calculator, True
        )

        assert len(energies) == 2
        assert len(forces_list) == 2
        assert batch_ok is False

    def test_calculate_batch_energies_forces_no_batch(self, mock_backend):
        """Test calculate_batch_energies_forces without batch support."""
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
        atoms1.calc = mock_backend
        atoms2.calc = mock_backend

        path = [atoms1, atoms2]
        calculator = MagicMock()

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            path, calculator, False
        )

        assert len(energies) == 2
        assert len(forces_list) == 2
        assert batch_ok is False

    def test_calculate_batch_energies_forces_length_mismatch_falls_back(self, mock_backend):
        """Mismatched batch length must trigger serial fallback."""
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
        atoms1.calc = mock_backend
        atoms2.calc = mock_backend

        calculator = MagicMock()
        calculator.calculate_batch.return_value = [
            {"energy": 1.0, "forces": np.zeros((2, 3))},
        ]

        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            [atoms1, atoms2], calculator, True
        )
        assert batch_ok is False
        assert len(energies) == 2
        assert len(forces_list) == 2

    def test_calculate_batch_energies_forces_serial_calls_forces_before_energy(self):
        """Serial fallback must request forces before energy to avoid duplicate ML passes."""
        call_order: list[str] = []

        class _OrderAtoms(Atoms):
            def get_forces(self, *args, **kwargs):
                call_order.append("forces")
                return np.zeros((len(self), 3))

            def get_potential_energy(self, *args, **kwargs):
                call_order.append("energy")
                return -1.0

        atoms = _OrderAtoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            [atoms], None, False
        )
        assert batch_ok is False
        assert energies == [-1.0]
        assert len(forces_list) == 1
        assert call_order == ["forces", "energy"]

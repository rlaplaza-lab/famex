"""Shared test helpers, molecule factories, and reference calculators for FAMEX tests."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from tests.constants import HARMONIC_TOL


class MoleculeFactory:
    @staticmethod
    def get_h2_stretched() -> Atoms:
        """H2 molecule with stretched bond (equilibrium ~0.74 Å)."""
        return Atoms(["H", "H"], positions=[[0, 0, 0], [2.0, 0, 0]])

    @staticmethod
    def get_water_distorted() -> Atoms:
        """Water molecule with distorted geometry."""
        return Atoms(
            ["O", "H", "H"],
            positions=[
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [-0.3, 1.3, 0.0],
            ],
        )

    @staticmethod
    def get_methane_equilibrium() -> Atoms:
        """Methane molecule with equilibrium tetrahedral geometry (C-H ~1.087 Å)."""
        return Atoms(
            ["C", "H", "H", "H", "H"],
            positions=[
                [0.0000000000, 0.0000000000, 0.0000000000],
                [1.0870000000, 0.0000000000, 0.0000000000],
                [-0.3623333220, -1.0248334322, -0.0000000000],
                [-0.3623333220, 0.5124167161, -0.8875317869],
                [-0.3623333220, 0.5124167161, 0.8875317869],
            ],
        )

    @staticmethod
    def get_water_c2v() -> Atoms:
        """C2v water geometry centered on the z principal axis."""
        return Atoms(
            "OHH",
            positions=[
                [0.0, 0.0, 0.1173],
                [0.0, 0.7572, -0.4692],
                [0.0, -0.7572, -0.4692],
            ],
        )

    @staticmethod
    def get_water_dissociation_ts_guess() -> Atoms:
        """Water dissociation TS guess (H2O -> H + OH)."""
        return Atoms(
            "H2O",
            positions=[
                [0.0, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [-0.5, 0.8, 0.0],
            ],
        )

    @staticmethod
    def get_h2_equilibrium() -> Atoms:
        """H2 molecule at equilibrium geometry (bond length ~0.74 Å)."""
        return Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

    @staticmethod
    def get_h2o_equilibrium() -> Atoms:
        """Water molecule at equilibrium geometry (from ase.build)."""
        from ase.build import molecule

        return molecule("H2O")

    @staticmethod
    def get_perturbed_molecule(base: Atoms, seed: int = 42, magnitude: float = 0.05) -> Atoms:
        """Create a perturbed version of a molecule for optimization tests."""
        atoms = base.copy()
        rng = np.random.RandomState(seed)
        atoms.positions += rng.normal(0, magnitude, atoms.positions.shape)
        return atoms


def get_available_backends(include_mock: bool = False) -> list[str]:
    """Get list of backends that are actually available for testing."""
    from famex.backends.availability import get_available_backends as get_famex_backends

    return get_famex_backends(include_mock=include_mock)


class ResultHandler:
    @staticmethod
    def process_result(result: Any, backend: str) -> dict[str, Any]:
        """Process optimization result and return standardized dictionary with atoms and metadata."""
        _ = backend
        if isinstance(result, list) and len(result) > 0:
            if isinstance(result[0], dict):
                strategy_result = result[0]
            else:
                strategy_result = {
                    "optimized_atoms": result,
                    "steps_taken": None,
                    "converged": True,
                    "strategy": "neb_or_cineb",
                }
        else:
            strategy_result = result

        assert isinstance(strategy_result, dict), (
            f"Expected dict result, got {type(strategy_result)}"
        )
        assert "optimized_atoms" in strategy_result, "Missing 'optimized_atoms' in result"
        return strategy_result


class StandardTestAssertions:
    @staticmethod
    def assert_optimization_result(result: Any, expected_keys: Sequence[str] | None = None) -> None:
        """Assert that optimization result has expected structure."""
        assert isinstance(result, dict), "Result should be a dict"

        if expected_keys is None:
            expected_keys = ["converged", "optimized_atoms", "strategy"]

        for key in expected_keys:
            assert key in result, f"Missing key '{key}' in optimization result"

        if "converged" in expected_keys:
            converged = result["converged"]
            assert isinstance(converged, bool | list) or converged in (True, False), (
                "converged should be boolean"
            )

        optimized_atoms = result["optimized_atoms"]
        if isinstance(optimized_atoms, list):
            for atoms in optimized_atoms:
                assert isinstance(atoms, Atoms), "optimized_atoms should be Atoms object(s)"
        else:
            assert isinstance(optimized_atoms, Atoms), "optimized_atoms should be Atoms object"

        if "steps_taken" in result:
            steps_taken = result["steps_taken"]
            if steps_taken is not None:
                if isinstance(steps_taken, list):
                    for steps in steps_taken:
                        assert isinstance(steps, int), "steps_taken should be integer(s) or None"
                        assert steps >= 0, "steps_taken should be non-negative"
                else:
                    assert isinstance(steps_taken, int), "steps_taken should be integer or None"
                    assert steps_taken >= 0, "steps_taken should be non-negative"

    @staticmethod
    def assert_reasonable_geometry(atoms: Atoms | list[Atoms], backend: str = "mock") -> None:
        """Assert that molecular geometry is physically reasonable."""
        atoms_to_check = [atoms[0], atoms[-1]] if isinstance(atoms, list) else [atoms]

        for atoms_frame in atoms_to_check:
            from ase.geometry import get_distances

            distances = get_distances(atoms_frame.get_positions())[1]
            n_atoms = len(atoms_frame)
            for i in range(n_atoms):
                distances[i, i] = float("inf")

            min_distance = distances.min()
            threshold = 0.1 if backend == "mock" else 0.5
            assert min_distance > threshold, f"Atoms too close: {min_distance:.3f} Å"

    @staticmethod
    def assert_energy_reasonable(energy: float, backend: str = "mock") -> None:
        """Assert that energy is reasonable."""
        assert np.isfinite(energy), f"Energy should be finite, got {energy}"
        if backend != "mock":
            assert -1000 < energy < 1000, f"Energy out of reasonable range: {energy:.3f} eV"

    @staticmethod
    def assert_forces_reasonable(forces: np.ndarray, backend: str = "mock") -> None:
        """Assert that forces are reasonable."""
        assert np.all(np.isfinite(forces)), "Forces should be finite"
        if backend != "mock":
            max_force = abs(forces).max()
            assert max_force < 100, f"Maximum force too large: {max_force:.3f} eV/Å"

    @staticmethod
    def assert_hessian_valid(
        hessian: np.ndarray, expected_shape: tuple[int, int] | None = None
    ) -> None:
        """Assert that Hessian matrix is valid."""
        assert len(hessian.shape) == 2, f"Hessian should be 2D, got shape {hessian.shape}"
        assert hessian.shape[0] == hessian.shape[1], "Hessian should be square"
        if expected_shape is not None:
            assert hessian.shape == expected_shape, (
                f"Expected shape {expected_shape}, got {hessian.shape}"
            )
        assert np.allclose(hessian, hessian.T, rtol=HARMONIC_TOL[0], atol=HARMONIC_TOL[1]), (
            "Hessian should be symmetric"
        )
        assert np.all(np.isfinite(hessian)), "Hessian should be finite"

    @staticmethod
    def assert_frequencies_valid(frequencies: Any, expected_count: int | None = None) -> None:
        """Assert that frequency array is valid."""
        arr = np.asarray(frequencies)
        if expected_count is not None:
            assert len(arr) == expected_count, (
                f"Expected {expected_count} frequencies, got {len(arr)}"
            )
        assert np.all(np.isfinite(arr)), "Frequencies should be finite"


def assert_error_contains(error: Any, text: str) -> None:
    """Assert that error message contains expected text (case-insensitive)."""
    error_msg = str(error) if not isinstance(error, str) else error
    assert text.lower() in error_msg.lower(), (
        f"Expected error message to contain '{text}', but got: {error_msg}"
    )


class BackendTestWarning(UserWarning):
    pass


class BackendTestRunner:
    @staticmethod
    def run_with_warnings(
        test_func: Any,
        backends: list[str] | None = None,
        include_mock: bool = False,
        **test_kwargs: Any,
    ) -> dict[str, dict[str, Any]]:
        """Run a test function across multiple backends with warning-based error handling."""
        available_backends = (
            get_available_backends(include_mock=include_mock) if backends is None else backends
        )
        results: dict[str, dict[str, Any]] = {}
        for backend in available_backends:
            try:
                result = test_func(backend=backend, **test_kwargs)
                results[backend] = {"success": True, "result": result}
            except Exception as e:
                warnings.warn(
                    f"Backend '{backend}' failed: {e!s}", BackendTestWarning, stacklevel=2
                )
                results[backend] = {"success": False, "error": str(e)}
        return results

    @staticmethod
    def assert_backend_results(
        results: dict[str, dict[str, Any]], min_successful: int = 1
    ) -> tuple[list[str], list[str]]:
        """Assert that at least a minimum number of backends succeeded."""
        successful = [b for b, r in results.items() if r["success"]]
        failed = [b for b, r in results.items() if not r["success"]]
        if len(successful) < min_successful:
            error_summary = "\n".join(
                f"  {b}: {r['error']}" for b, r in results.items() if not r["success"]
            )
            pytest.fail(
                f"Not enough backends succeeded. Required: {min_successful}, "
                f"Got: {len(successful)}\nFailed backends:\n{error_summary}",
            )
        return successful, failed


def parametrize_backends(
    backends: list[str] | None = None,
    include_mock: bool = False,
    ids: list[str] | None = None,
) -> pytest.MarkDecorator:
    """Create a pytest parametrize marker for backend testing."""
    resolved = get_available_backends(include_mock=include_mock) if backends is None else backends
    return pytest.mark.parametrize("backend", resolved, ids=resolved if ids is None else ids)


def requires_backend(backend_name: str) -> pytest.MarkDecorator:
    """Create a pytest marker to skip test if backend is not available."""
    from famex.backends.availability import is_backend_available

    return pytest.mark.skipif(
        not is_backend_available(backend_name),
        reason=f"{backend_name} backend not available",
    )


class NoisyCalculator:
    def __init__(self, noise_level: float = 0.0, seed: int = 0) -> None:
        self.noise_level = noise_level
        self._rng = np.random.default_rng(seed)
        self.atoms: Atoms | None = None

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        forces = -1.0 * target.positions
        if self.noise_level > 0:
            forces = forces + self._rng.normal(0.0, self.noise_level, forces.shape)
        return np.asarray(forces, dtype=np.float64)

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> float:
        _ = force_consistent
        target = self.atoms if atoms is None else atoms
        assert target is not None
        return float(0.5 * np.sum(target.positions**2))


class HarmonicCalculator:
    def __init__(self, k: float = 1.0) -> None:
        self.k = k
        self.atoms: Atoms | None = None

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        return np.asarray(-self.k * target.positions, dtype=np.float64)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        return self.k * np.eye(3 * len(target))

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> float:
        _ = force_consistent
        target = self.atoms if atoms is None else atoms
        assert target is not None
        return float(0.5 * self.k * np.sum(target.positions**2))


class QuadraticCalculator(Calculator):
    """Exact ASE quadratic calculator supporting isotropic ``k`` or per-DOF ``curvatures``."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        curvatures: Sequence[float] | np.ndarray | None = None,
        *,
        k: float = 1.0,
    ) -> None:
        super().__init__()
        self._curvatures = None if curvatures is None else np.asarray(curvatures, dtype=np.float64)
        self.k = float(k)
        self.call_counts: dict[str, int] = {"energy": 0, "forces": 0, "hessian": 0}

    def _dof_curvatures(self, n_dof: int) -> np.ndarray:
        if self._curvatures is not None:
            return self._curvatures
        return np.full(n_dof, self.k, dtype=np.float64)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)
        assert self.atoms is not None
        x = self.atoms.get_positions().ravel()
        k_vec = self._dof_curvatures(len(x))
        for prop in props:
            if prop in self.call_counts:
                self.call_counts[prop] += 1
        self.results = {
            "energy": float(0.5 * np.dot(k_vec * x, x)),
            "forces": (-k_vec * x).reshape(-1, 3),
            "hessian": np.diag(k_vec),
        }

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        self.calculate(target, properties=["energy", "forces", "hessian"])
        k_vec = self._dof_curvatures(3 * len(target))
        return np.diag(k_vec).copy()


class BatchEMTCalculator(EMT):
    """EMT calculator exposing FAMEX ``calculate_batch`` for batch evaluation tests."""

    supports_batch_evaluation = True

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        props = set(properties or ("energy", "forces"))
        out: list[dict[str, Any]] = []
        for at in atoms_list:
            clone = at.copy()
            clone.set_constraint([])
            clone.calc = EMT()
            entry: dict[str, Any] = {}
            if "energy" in props:
                entry["energy"] = float(clone.get_potential_energy())
            if "forces" in props:
                entry["forces"] = np.asarray(clone.get_forces(), dtype=np.float64)
            out.append(entry)
        return out


def min_geometry_distance(atoms: Any) -> float:
    """Minimum pairwise distance for objects exposing a ``positions`` array."""
    pos = np.asarray(atoms.positions, dtype=float)
    delta = pos[:, None, :] - pos[None, :, :]
    dmat = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    return float(dmat.min())

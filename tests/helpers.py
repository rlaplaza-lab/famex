"""Shared test helpers, molecule factories, and reference calculators for FAMEX tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from famex.potentials.base_potential import BasePotential
from tests.constants import IMAGINARY_MODE_THRESHOLD_CM, TIGHT_TOL


def h2_atoms(bond: float = 0.74, *, axis: str = "x", centered: bool = False) -> Atoms:
    """Diatomic H2 geometry along ``axis`` ('x', 'y', or 'z') with given bond length."""
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    pos = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    if centered:
        half = 0.5 * float(bond)
        pos[0][idx] = half
        pos[1][idx] = -half
    else:
        pos[1][idx] = float(bond)
    return Atoms("H2", positions=pos)


def water_simple_atoms() -> Atoms:
    """Return a simple planar water geometry in canonical ``OHH`` atom order (O at origin)."""
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
        ],
    )


def constrained_ohh_band(calc: Any, r_bond: float = 1.0) -> list[Atoms]:
    """Build a 3-image OHH band with FixAtoms([0]) + FixInternals bond(0, 1) constraints."""
    from ase.constraints import FixAtoms, FixInternals

    images: list[Atoms] = []
    for theta in (0.0, 0.5 * np.pi, np.pi):
        img = Atoms(
            "OHH",
            positions=[
                [0.0, 0.0, 0.0],
                [r_bond * float(np.cos(theta)), r_bond * float(np.sin(theta)), 0.0],
                [0.0, 0.0, 1.2 + 0.2 * theta],
            ],
        )
        img.set_constraint([FixAtoms(indices=[0]), FixInternals(bonds=[[r_bond, [0, 1]]])])
        img.calc = calc
        images.append(img)
    return images


def water_c2v_atoms() -> Atoms:
    """C2v water geometry centered on the z principal axis."""
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ],
    )


def pairwise_distances(pos: np.ndarray) -> np.ndarray:
    """Upper-triangular pairwise Euclidean distances for ``(N, 3)`` coordinates."""
    diff = pos[:, None, :] - pos[None, :, :]
    iu = np.triu_indices(len(pos), k=1)
    return np.linalg.norm(diff[iu], axis=-1)


def random_proper_rotation(rng: np.random.Generator) -> np.ndarray:
    """Sample a random proper 3D rotation matrix (det = +1)."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def probe_initial_energy(explorer: Any, atoms: Atoms) -> float:
    """Evaluate the starting potential energy on a non-mutating copy via ``explorer``."""
    probe = atoms.copy()
    explorer._create_and_attach_calculator(probe, needs_hessian=False)
    return float(probe.get_potential_energy())


class StandardTestAssertions:
    @staticmethod
    def assert_optimization_result(
        result: Any,
        expected_keys: Sequence[str] | None = None,
        *,
        expect_converged: bool | None = None,
        min_steps: int,
        initial_energy: float | None = None,
    ) -> None:
        """Assert that optimization result has expected structure and progress."""
        assert isinstance(result, dict), "Result should be a dict"

        if expected_keys is None:
            expected_keys = ["converged", "optimized_atoms", "strategy"]

        for key in expected_keys:
            assert key in result, f"Missing key '{key}' in optimization result"

        if "converged" in expected_keys:
            converged = result["converged"]
            assert isinstance(converged, bool) or (
                isinstance(converged, list)
                and len(converged) > 0
                and all(isinstance(item, bool) for item in converged)
            ), "converged should be boolean or non-empty list of booleans"
            if expect_converged is not None:
                flags = converged if isinstance(converged, list) else [converged]
                assert all(flag is expect_converged for flag in flags), (
                    f"Expected converged={expect_converged}, got {converged}"
                )

        optimized_atoms = result["optimized_atoms"]
        if isinstance(optimized_atoms, list):
            for atoms in optimized_atoms:
                assert isinstance(atoms, Atoms), "optimized_atoms should be Atoms object(s)"
        else:
            assert isinstance(optimized_atoms, Atoms), "optimized_atoms should be Atoms object"

        if min_steps > 0:
            assert result.get("steps_taken") is not None, (
                f"Expected steps_taken >= {min_steps}, got {result.get('steps_taken')!r}"
            )
        if "steps_taken" in result:
            steps_taken = result["steps_taken"]
            if steps_taken is not None:
                counts = steps_taken if isinstance(steps_taken, list) else [steps_taken]
                for steps in counts:
                    assert isinstance(steps, int), "steps_taken should be integer(s) or None"
                    assert steps >= min_steps, f"steps_taken {steps} < {min_steps}"

        if initial_energy is not None:
            assert isinstance(optimized_atoms, Atoms), (
                "initial_energy assertion requires single optimized_atoms"
            )
            final_energy = float(optimized_atoms.get_potential_energy())
            assert np.isfinite(final_energy), f"Non-finite final energy: {final_energy}"
            assert final_energy <= float(initial_energy) + 1e-12, (
                f"Optimization energy increased: {initial_energy:.6f} -> {final_energy:.6f} eV"
            )

    @staticmethod
    def assert_reasonable_geometry(
        atoms: Atoms | list[Atoms],
        backend: str = "mock",
        *,
        min_distance: float = 0.6,
    ) -> None:
        """Assert that molecular geometry is physically reasonable across all frames."""
        _ = backend
        frames = atoms if isinstance(atoms, list) else [atoms]
        for atoms_frame in frames:
            dist = min_geometry_distance(atoms_frame)
            assert dist > min_distance, (
                f"Atoms too close: {dist:.3f} Å (floor {min_distance:.2f} Å)"
            )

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
        assert np.allclose(hessian, hessian.T, rtol=TIGHT_TOL[0], atol=TIGHT_TOL[1]), (
            "Hessian should be symmetric"
        )
        assert np.all(np.isfinite(hessian)), "Hessian should be finite"

    @staticmethod
    def assert_frequencies_valid(
        frequencies: Any,
        expected_count: int | None = None,
        *,
        expected_imaginary: int | None = None,
        max_imaginary: int | None = None,
        imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
        max_abs_cm1: float = 20_000.0,
    ) -> None:
        """Assert that signed cm⁻¹ frequency array is finite, unit-sane, and meets imaginary policy."""
        arr = np.asarray(frequencies, dtype=float)
        assert arr.ndim == 1, f"Expected 1D frequency array, got shape {arr.shape}"
        if expected_count is not None:
            assert len(arr) == expected_count, (
                f"Expected {expected_count} frequencies, got {len(arr)}"
            )
        assert np.all(np.isfinite(arr)), "Frequencies should be finite"
        assert np.all(np.abs(arr) <= max_abs_cm1), (
            f"Frequencies exceed plausible cm^-1 range ({max_abs_cm1}): {arr}"
        )
        n_imag = int(np.sum(arr < -float(imag_threshold)))
        if expected_imaginary is not None:
            assert n_imag == expected_imaginary, (
                f"Expected {expected_imaginary} imaginary mode(s) < -{imag_threshold:g} cm^-1, "
                f"got {n_imag} ({arr.tolist()})"
            )
        if max_imaginary is not None:
            assert n_imag <= max_imaginary, (
                f"Expected at most {max_imaginary} imaginary mode(s) < -{imag_threshold:g} cm^-1, "
                f"got {n_imag} ({arr.tolist()})"
            )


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


class QuadraticCalculator(Calculator):
    """Exact ASE quadratic calculator supporting isotropic ``k`` or per-DOF ``curvatures``."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        curvatures: Sequence[float] | np.ndarray | None = None,
        *,
        k: float = 1.0,
        origin: Sequence[Sequence[float]] | np.ndarray | None = None,
        include_hessian: bool = True,
        fail_hessian: bool = False,
    ) -> None:
        super().__init__()
        self._curvatures = None if curvatures is None else np.asarray(curvatures, dtype=np.float64)
        self._origin = None if origin is None else np.asarray(origin, dtype=np.float64)
        self.k = float(k)
        self._fail_hessian = fail_hessian
        self.implemented_properties = (
            ["energy", "forces", "hessian"] if include_hessian else ["energy", "forces"]
        )
        if not include_hessian:
            self.get_hessian = None  # type: ignore[method-assign]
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
        pos = self.atoms.get_positions()
        disp = (pos - self._origin) if self._origin is not None else pos
        x = disp.ravel()
        k_vec = self._dof_curvatures(len(x))
        for prop in props:
            if prop in self.call_counts:
                self.call_counts[prop] += 1
        self.results = {
            "energy": float(0.5 * np.dot(k_vec * x, x)),
            "forces": (-k_vec * x).reshape(-1, 3),
        }
        if "hessian" in self.implemented_properties:
            if self._fail_hessian and "hessian" in props:
                raise RuntimeError("analytical hessian failed")
            self.results["hessian"] = np.diag(k_vec)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        if self._fail_hessian:
            raise RuntimeError("analytical hessian failed")
        target = self.atoms if atoms is None else atoms
        assert target is not None
        self.calculate(target, properties=["energy", "forces", "hessian"])
        k_vec = self._dof_curvatures(3 * len(target))
        return np.diag(k_vec).copy()


class ConstantForceCalculator(Calculator):
    """Minimal ASE calculator returning constant energy and forces."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, forces: np.ndarray | Sequence[Sequence[float]], energy: float = 0.0) -> None:
        super().__init__()
        self._forces = np.asarray(forces, dtype=np.float64)
        self._energy = float(energy)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes or all_changes)
        self.results = {"energy": self._energy, "forces": self._forces.copy()}


def _build_batch_entry(
    props: set[str],
    energy: float | None = None,
    forces: np.ndarray | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    if "energy" in props and energy is not None:
        entry["energy"] = float(energy)
    if "forces" in props and forces is not None:
        entry["forces"] = np.asarray(forces, dtype=np.float64)
    return entry


class CountingBatchCalculator(Calculator):
    """Harmonic ASE calculator with ``calculate_batch`` and serial/batch call counters."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, *, supports_batch: bool = True) -> None:
        super().__init__()
        self.supports_batch_evaluation = supports_batch
        self.batch_calls = 0
        self.single_calls = 0
        self.eval_count = 0

    @staticmethod
    def _eval(atoms: Atoms) -> tuple[float, np.ndarray]:
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        centered = pos - pos.mean(axis=0, keepdims=True)
        return float(0.05 * np.sum(pos**2)), (-0.1 * centered)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        del properties, system_changes
        self.single_calls += 1
        self.eval_count += 1
        if atoms is None:
            raise ValueError("atoms required")
        self.atoms = atoms
        energy, forces = self._eval(atoms)
        self.results = {"energy": energy, "forces": forces}

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        self.batch_calls += 1
        self.eval_count += len(atoms_list)
        props = set(properties or ("energy", "forces"))
        out = [_build_batch_entry(props, *self._eval(atoms)) for atoms in atoms_list]
        self.atoms = None
        self.results = {}
        return out


class BatchEMTCalculator(EMT):
    """EMT calculator exposing FAMEX ``calculate_batch`` for batch evaluation tests."""

    supports_batch_evaluation = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batch_calls = 0
        self.batch_sizes: list[int] = []
        self.seen_properties: list[tuple[str, ...]] = []

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        self.batch_calls += 1
        self.batch_sizes.append(len(atoms_list))
        self.seen_properties.append(tuple(properties or ("energy", "forces")))
        props = set(properties or ("energy", "forces"))
        out: list[dict[str, Any]] = []
        for at in atoms_list:
            clone = at.copy()
            clone.set_constraint([])
            clone.calc = EMT()
            out.append(
                _build_batch_entry(
                    props,
                    clone.get_potential_energy() if "energy" in props else None,
                    clone.get_forces() if "forces" in props else None,
                )
            )
        return out


def min_geometry_distance(atoms: Any) -> float:
    """Minimum pairwise distance for objects exposing a ``positions`` array."""
    dists = pairwise_distances(np.asarray(atoms.positions, dtype=float))
    return float(dists.min()) if dists.size else float("inf")


class CHDoubleWellCalculator(Calculator):
    """Exact rotationally invariant bond double-well calculator for a 2-atom molecule.

    Potential: ``V(r) = -0.5*k*(r - r_ts)^2 + 0.25*beta*(r - r_ts)^4`` with a
    first-order saddle at ``r = r_ts`` (E = 0) and symmetric minima at
    ``r = r_ts ± sqrt(k / beta)`` (E = -k^2 / (4*beta)).
    """

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(self, r_ts: float = 1.5, k: float = 4.0, beta: float = 16.0) -> None:
        super().__init__()
        self.r_ts = float(r_ts)
        self.k = float(k)
        self.beta = float(beta)
        self.evaluated_energies: list[float] = []

    def _bond_terms(self, positions: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        d_vec = np.asarray(positions[1] - positions[0], dtype=np.float64)
        dist = float(np.linalg.norm(d_vec))
        unit = d_vec / dist
        s_val = dist - self.r_ts
        energy = -0.5 * self.k * s_val**2 + 0.25 * self.beta * s_val**4
        dv_dr = -self.k * s_val + self.beta * s_val**3
        d2v_dr2 = -self.k + 3.0 * self.beta * s_val**2

        forces = np.zeros((2, 3), dtype=np.float64)
        forces[0] = dv_dr * unit
        forces[1] = -dv_dr * unit

        proj = np.outer(unit, unit)
        k_block = d2v_dr2 * proj + (dv_dr / dist) * (np.eye(3, dtype=np.float64) - proj)
        hessian = np.block([[k_block, -k_block], [-k_block, k_block]])
        return float(energy), forces, np.asarray(hessian, dtype=np.float64)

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
        energy, forces, hessian = self._bond_terms(self.atoms.get_positions())
        self.evaluated_energies.append(energy)
        self.results = {"energy": energy, "forces": forces, "hessian": hessian}

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        _energy, _forces, hessian = self._bond_terms(target.get_positions())
        return hessian


class FakeTensor:
    """Minimal PyTorch-like tensor stub exposing ``detach().cpu().numpy()``."""

    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data, dtype=np.float64)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class ResettableBackendStub:
    """Minimal wrapped calculator stub tracking ``reset()`` invocations."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class StatefulDummyBasePotential(BasePotential):
    """Lightweight BasePotential subclass for testing charge/spin state and Hessian caching."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("device", "cpu")
        super().__init__(implemented_properties=["energy", "forces", "hessian"], **kwargs)
        self._calc: ResettableBackendStub | None = None
        self.observed_charge_spin: list[tuple[int, int]] = []

    def _load_calculator(self) -> None:
        self._calc = ResettableBackendStub()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        del system_changes
        cm = self._begin_calculate(atoms)
        target = self._require_atoms()
        assert cm is not None
        self.observed_charge_spin.append(cm)
        props = set(properties or self.implemented_properties)
        x_vec = target.get_positions().ravel()
        updates: dict[str, object] = {}
        if "energy" in props or "free_energy" in props:
            e = float(0.5 * np.dot(x_vec, x_vec) + 0.25 * cm[0])
            if "energy" in props:
                updates["energy"] = e
            if "free_energy" in props:
                updates["free_energy"] = e
        if "forces" in props:
            updates["forces"] = (-x_vec).reshape(-1, 3)
        if "hessian" in props:
            updates["hessian"] = 2.0 * np.eye(len(x_vec), dtype=np.float64)
        self._record_results(target, **updates)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        target, cached, _cm = self._prepare_hessian_request(atoms)
        if cached is not None:
            return cached
        self.calculate(target, properties=["hessian"])
        return np.asarray(self.results["hessian"], dtype=np.float64).copy()


class BatchedMockCalculator(Calculator):
    """MockCalculator wrapper advertising native ``calculate_batch`` for batched path tests."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, **kwargs: Any) -> None:
        from famex.potentials.mock_potential import MockCalculator

        super().__init__()
        self._inner = MockCalculator(**kwargs)
        self.batch_calls = 0

    @property
    def supports_batch_evaluation(self) -> bool:
        return True

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        self._inner.calculate(atoms, properties, system_changes)
        self.results = dict(self._inner.results)

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        self.batch_calls += 1
        props_list = list(properties) if properties is not None else ["energy", "forces"]
        props = set(props_list)
        out: list[dict[str, Any]] = []
        for atoms in atoms_list:
            self._inner.calculate(atoms.copy(), properties=props_list)
            out.append(
                _build_batch_entry(
                    props,
                    self._inner.results.get("energy"),
                    self._inner.results.get("forces").copy()
                    if "forces" in self._inner.results
                    else None,
                )
            )
        return out


def assert_central_fd_grad(
    fn: Any,
    x0: np.ndarray,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """Verify analytical gradient returned by ``fn(x) -> (energy, grad)`` against central FD."""
    x = np.asarray(x0, dtype=np.float64).copy()
    _e0, grad = fn(x)
    grad_flat = np.asarray(grad, dtype=np.float64).reshape(-1)
    x_flat = x.reshape(-1)
    numeric = np.zeros_like(grad_flat)
    for idx in range(x_flat.size):
        x_flat[idx] += eps
        e_p, _ = fn(x_flat.reshape(x.shape))
        x_flat[idx] -= 2.0 * eps
        e_m, _ = fn(x_flat.reshape(x.shape))
        x_flat[idx] += eps
        numeric[idx] = (e_p - e_m) / (2.0 * eps)
    np.testing.assert_allclose(grad_flat, numeric, rtol=rtol, atol=atol)

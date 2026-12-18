"""Tests for NEB forces against ASE improvedtangent reference."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB

from famex.strategies.neb_optimizer import (
    NEBOptimizer,
    compute_neb_forces,
    energy_weighted_spring_constants,
)


def _make_band(
    n: int = 5,
    natoms: int = 3,
    seed: int = 0,
    energies: list[float] | None = None,
) -> tuple[list[Atoms], list[float], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    if energies is None:
        energies = [float(0.1 * i + 0.05 * (i - (n - 1) / 2) ** 2) for i in range(n)]
    images: list[Atoms] = []
    forces: list[np.ndarray] = []
    for i in range(n):
        pos = rng.normal(size=(natoms, 3)) + np.array([0.4 * i, 0.0, 0.0])
        f = rng.normal(size=(natoms, 3))
        atoms = Atoms("H" * natoms, positions=pos)
        atoms.calc = SinglePointCalculator(atoms, energy=energies[i], forces=f)
        images.append(atoms)
        forces.append(f.copy())
    return images, list(energies), forces


class TestNEBForcesMatchASE:
    def test_uniform_k_no_climb(self):
        images, energies, forces = _make_band()
        k = 0.1
        ase_neb = NEB(
            images,
            k=k,
            climb=False,
            method="improvedtangent",
            allow_shared_calculator=True,
        )
        ase_forces = ase_neb.get_forces()
        positions = [a.positions for a in images]
        our_forces, climbing = compute_neb_forces(positions, energies, forces, k=k, climb=False)
        our_interior = np.concatenate([f.ravel() for f in our_forces[1:-1]]).reshape(-1, 3)
        assert climbing is None
        np.testing.assert_allclose(our_interior, ase_forces, atol=1e-12)

    def test_climb_matches_ase(self):
        energies = [0.0, 0.4, 1.2, 0.5, 0.1]
        images, energies, forces = _make_band(energies=energies)
        k = 0.1
        ase_neb = NEB(
            images,
            k=k,
            climb=True,
            method="improvedtangent",
            allow_shared_calculator=True,
        )
        ase_forces = ase_neb.get_forces()
        positions = [a.positions for a in images]
        our_forces, climbing = compute_neb_forces(positions, energies, forces, k=k, climb=True)
        our_interior = np.concatenate([f.ravel() for f in our_forces[1:-1]]).reshape(-1, 3)
        assert climbing == ase_neb.imax
        np.testing.assert_allclose(our_interior, ase_forces, atol=1e-12)

    def test_per_spring_k_array(self):
        images, energies, forces = _make_band()
        k_list = [0.05, 0.1, 0.2, 0.15]
        ase_neb = NEB(
            images,
            k=k_list,
            climb=False,
            method="improvedtangent",
            allow_shared_calculator=True,
        )
        ase_forces = ase_neb.get_forces()
        positions = [a.positions for a in images]
        our_forces, _ = compute_neb_forces(positions, energies, forces, k=k_list, climb=False)
        our_interior = np.concatenate([f.ravel() for f in our_forces[1:-1]]).reshape(-1, 3)
        np.testing.assert_allclose(our_interior, ase_forces, atol=1e-12)

    def test_endpoints_fixed_zero_force(self):
        images, energies, forces = _make_band()
        positions = [a.positions for a in images]
        our_forces, _ = compute_neb_forces(positions, energies, forces, k=0.1, climb=False)
        np.testing.assert_allclose(our_forces[0], 0.0)
        np.testing.assert_allclose(our_forces[-1], 0.0)

    def test_energy_weighted_spring_constants(self):
        energies = [0.0, 0.5, 1.5, 0.6, 0.1]
        k_u, k_l = 5.0, 0.5
        k = energy_weighted_spring_constants(energies, k_u=k_u, k_l=k_l)
        assert len(k) == 4
        # Highest-energy spring (around image 2) should be stiffest
        assert k[1] == pytest.approx(k_u)
        assert k[2] == pytest.approx(k_u)
        assert k[0] < k_u
        assert k[3] < k_u

    def test_neb_optimizer_uses_energy_weighted_k_when_climb(self):
        energies = [0.0, 0.5, 1.5, 0.6, 0.1]
        images, energies, forces = _make_band(energies=energies)
        opt = NEBOptimizer(images, spring_constant=5.0, climb=True, fmax=1.0, steps=1)
        k = opt.get_spring_constants(energies)
        expected = energy_weighted_spring_constants(energies, k_u=5.0, k_l=0.5)
        np.testing.assert_allclose(k, expected)
        # Uniform when climb is False
        opt_plain = NEBOptimizer(images, spring_constant=5.0, climb=False, fmax=1.0, steps=1)
        k_plain = opt_plain.get_spring_constants(energies)
        np.testing.assert_allclose(k_plain, 5.0)


class TestNEBConvergenceFlag:
    def test_optimize_reports_exhausted_steps(self):
        from ase.calculators.calculator import Calculator, all_changes

        class _ConstForceCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                assert atoms is not None
                self.results = {
                    "energy": 0.0,
                    "forces": np.ones((len(atoms), 3)),
                }

        images, _, _ = _make_band()
        for atoms in images:
            atoms.calc = _ConstForceCalc()
        _optimized, converged = NEBOptimizer(images, fmax=1e-8, steps=1).optimize()
        assert converged is False

    def test_strategy_reports_exhausted_steps(self):
        from famex.core.explorer import Explorer
        from famex.strategies.neb import MultiStructureNEBStrategy

        reactant = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        product = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])
        explorer = Explorer([reactant, product], backend="mock", target="path", strategy="neb")
        result = MultiStructureNEBStrategy(explorer).run(
            [reactant, product],
            npoints=3,
            steps=1,
            fmax=1e-8,
        )
        assert result["converged"] is False

    def test_neb_optimizer_validates_minimum_images(self):
        images, _, _ = _make_band(n=3)
        with pytest.raises(ValueError, match="at least 3 images"):
            NEBOptimizer(images[:2])

    def test_neb_optimizer_respects_fixed_atom_constraints(self):
        from ase.calculators.calculator import Calculator, all_changes
        from ase.constraints import FixAtoms

        class _ConstForceCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                assert atoms is not None
                self.results = {
                    "energy": 0.5,
                    "forces": np.ones((len(atoms), 3)),
                }

        images, _, _ = _make_band(n=4, natoms=3)
        for img in images:
            img.set_constraint(FixAtoms(indices=[0]))
            img.calc = _ConstForceCalc()
        opt = NEBOptimizer(images, fmax=1e-6, steps=2)
        neb_forces = opt.compute_forces([0.0, 0.5, 0.5, 0.0], [np.ones((3, 3))] * 4)
        for interior_f in neb_forces[1:-1]:
            np.testing.assert_allclose(interior_f[0], 0.0)

        initial_atom0 = [img.positions[0].copy() for img in opt.images]
        optimized, _ = opt.optimize()
        for img, start_pos in zip(optimized, initial_atom0, strict=True):
            np.testing.assert_allclose(img.positions[0], start_pos)

    def test_neb_optimizer_evaluates_endpoints_once(self):
        from ase.calculators.calculator import Calculator, all_changes

        class _CountingSerialCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.eval_positions: list[np.ndarray] = []

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                assert atoms is not None
                self.eval_positions.append(atoms.positions.copy())
                self.results = {
                    "energy": float(np.sum(atoms.positions**2)),
                    "forces": -0.5 * atoms.positions,
                }

        images = [
            Atoms(
                "H2",
                positions=[[0.0, 0.0, 0.0], [0.7 + 0.2 * i, 0.4 if i in (1, 2) else 0.0, 0.0]],
            )
            for i in range(4)
        ]
        endpoint_calcs = [_CountingSerialCalc(), _CountingSerialCalc()]
        interior_calcs = [_CountingSerialCalc(), _CountingSerialCalc()]
        images[0].calc = endpoint_calcs[0]
        images[1].calc = interior_calcs[0]
        images[2].calc = interior_calcs[1]
        images[3].calc = endpoint_calcs[1]

        NEBOptimizer(images, fmax=1e-12, steps=3).optimize()
        assert len(endpoint_calcs[0].eval_positions) == 1
        assert len(endpoint_calcs[1].eval_positions) == 1
        # 3 evaluations before each FIRE step + 1 final evaluation after the last step.
        assert len(interior_calcs[0].eval_positions) == 4
        assert len(interior_calcs[1].eval_positions) == 4

    def test_fire_relaxation_reports_zero_steps_when_already_converged(self):
        from famex.strategies.neb_optimizer import _FIREBandStepper, run_interior_fire_relaxation

        reported: list[int] = []
        converged = run_interior_fire_relaxation(
            _FIREBandStepper(),
            fmax=0.1,
            max_steps=5,
            interior_forces=lambda: [np.zeros((2, 3))],
            interior_positions_flat=lambda: np.zeros(6),
            apply_interior_positions_flat=lambda _p: None,
            on_converged=lambda step, _f: reported.append(step),
        )
        assert converged is True
        assert reported == [0]

    def test_neb_optimizer_does_not_double_apply_additive_restraints(self):
        from ase.constraints import FixAtoms, Hookean

        from famex.constraints.constraints import HarmonicBondASEConstraint

        images, energies, true_forces = _make_band(n=4, natoms=3, seed=7)
        for img in images:
            img.set_constraint(
                [
                    FixAtoms(indices=[0]),
                    HarmonicBondASEConstraint([1, 2], r0=0.5, k=20.0),
                    Hookean(a1=2, a2=(0.0, 0.0, 0.0), k=15.0, rt=0.0),
                ]
            )

        opt = NEBOptimizer(images, spring_constant=1.0, climb=False, fmax=0.05, steps=1)
        expected_forces, _ = compute_neb_forces(
            [img.positions for img in opt.images],
            energies,
            true_forces,
            k=opt.get_spring_constants(energies),
            climb=False,
        )
        # Only holonomic FixAtoms should be re-applied after NEB projection.
        for i in range(1, len(expected_forces) - 1):
            expected_forces[i][0] = 0.0

        actual_forces = opt.compute_forces(energies, true_forces)
        for i in range(1, len(actual_forces) - 1):
            np.testing.assert_allclose(actual_forces[i], expected_forces[i], atol=1e-12)

    def test_neb_optimizer_evaluates_after_final_step_for_convergence(self):
        from famex.strategies.neb_optimizer import _FIREBandStepper, run_interior_fire_relaxation

        evals = {"n": 0}
        reported: list[tuple[int, float]] = []

        def _forces() -> list[np.ndarray]:
            evals["n"] += 1
            if evals["n"] == 1:
                return [np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])]
            return [np.array([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])]

        converged = run_interior_fire_relaxation(
            _FIREBandStepper(),
            fmax=0.05,
            max_steps=1,
            interior_forces=_forces,
            interior_positions_flat=lambda: np.zeros(6),
            apply_interior_positions_flat=lambda _p: None,
            on_converged=lambda step, fmax_val: reported.append((step, fmax_val)),
        )
        assert converged is True
        assert evals["n"] == 2
        assert reported == [(1, pytest.approx(0.01))]

    def test_unknown_kwargs_raise_on_neb(self):
        from famex.potentials.mock_potential import MockCalculator

        images = [Atoms("H", positions=[[0.0, 0.0, 0.0]]) for _ in range(3)]
        for atoms in images:
            atoms.calc = MockCalculator()
        with pytest.raises(TypeError, match="Unknown keyword"):
            NEBOptimizer(images=images, not_a_real_kwarg=1)

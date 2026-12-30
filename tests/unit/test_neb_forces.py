"""Tests for NEB forces against ASE improvedtangent reference and FIRE band stepper."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, Hookean
from ase.mep import NEB

from famex.constraints import project_holonomic_tangent
from famex.constraints.constraints import HarmonicBondASEConstraint
from famex.core.explorer import Explorer
from famex.interpolation.band_fire import (
    compute_neb_forces,
    energy_weighted_spring_constants,
    normalize_flat_tangent,
    prepare_band_fire_params,
    run_interior_fire_relaxation,
)
from famex.optimizers.batched_opt import fire_step_batch
from famex.potentials.mock_potential import MockCalculator
from famex.strategies.neb import MultiStructureNEBStrategy, NEBOptimizer
from tests.helpers import ConstantForceCalculator, QuadraticCalculator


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
    @pytest.mark.parametrize(
        ("k", "climb", "energies"),
        [
            (0.1, False, None),
            (0.1, True, [0.0, 0.4, 1.2, 0.5, 0.1]),
            ([0.05, 0.1, 0.2, 0.15], False, None),
        ],
        ids=["uniform_k", "climb", "per_spring_k"],
    )
    def test_neb_forces_match_ase(self, k, climb, energies):
        images, energies_out, forces = _make_band(energies=energies)
        ase_neb = NEB(
            images, k=k, climb=climb, method="improvedtangent", allow_shared_calculator=True
        )
        ase_forces = ase_neb.get_forces()
        our_forces, climbing = compute_neb_forces(
            [a.positions for a in images], energies_out, forces, k=k, climb=climb
        )
        our_interior = np.concatenate([f.ravel() for f in our_forces[1:-1]]).reshape(-1, 3)
        assert climbing == (ase_neb.imax if climb else None)
        np.testing.assert_allclose(our_interior, ase_forces, atol=1e-12)
        np.testing.assert_allclose(our_forces[0], 0.0)
        np.testing.assert_allclose(our_forces[-1], 0.0)

    def test_energy_weighted_spring_constants(self):
        energies = [0.0, 0.5, 1.5, 0.6, 0.1]
        k = energy_weighted_spring_constants(energies, k_u=5.0, k_l=0.5)
        assert len(k) == 4 and k[1] == pytest.approx(5.0) and k[2] == pytest.approx(5.0)
        assert k[0] < 5.0 and k[3] < 5.0

        images, energies, _ = _make_band(energies=energies)
        opt_ci = NEBOptimizer(images, spring_constant=5.0, climb=True, fmax=1.0, steps=1)
        np.testing.assert_allclose(opt_ci.get_spring_constants(energies), k)
        opt_plain = NEBOptimizer(images, spring_constant=5.0, climb=False, fmax=1.0, steps=1)
        np.testing.assert_allclose(opt_plain.get_spring_constants(energies), 5.0)


class TestNEBOptimizerAndFIRE:
    def test_exhausted_steps_and_validation(self):
        images, _, _ = _make_band()
        for atoms in images:
            atoms.calc = ConstantForceCalculator(np.ones((len(atoms), 3)), energy=0.0)
        _, converged = NEBOptimizer(images, fmax=1e-8, steps=1).optimize()
        assert converged is False

        with pytest.raises(ValueError, match="at least 3 images"):
            NEBOptimizer(images[:2])

        imgs_kw = [Atoms("H", positions=[[0.0, 0.0, 0.0]]) for _ in range(3)]
        for a in imgs_kw:
            a.calc = MockCalculator()
        with pytest.raises(TypeError, match="Unknown keyword"):
            NEBOptimizer(images=imgs_kw, not_a_real_kwarg=1)

        reactant = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        product = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])
        res = MultiStructureNEBStrategy(
            Explorer([reactant, product], backend="mock", target="path", strategy="neb")
        ).run([reactant, product], npoints=3, steps=1, fmax=1e-8)
        assert res["converged"] is False

    def test_constraints_and_no_double_apply_additive_restraints(self):
        images, energies, true_forces = _make_band(n=4, natoms=3, seed=7)
        for img in images:
            img.set_constraint(
                [
                    FixAtoms(indices=[0]),
                    HarmonicBondASEConstraint([1, 2], r0=0.5, k=20.0),
                    Hookean(a1=2, a2=(0.0, 0.0, 0.0), k=15.0, rt=0.0),
                ]
            )
            img.calc = ConstantForceCalculator(np.ones((len(img), 3)), energy=0.5)

        opt = NEBOptimizer(images, spring_constant=1.0, climb=False, fmax=0.05, steps=2)
        projected_true = [f.copy() for f in true_forces]
        for i in range(1, len(projected_true) - 1):
            projected_true[i][0] = 0.0
        expected_forces, _ = compute_neb_forces(
            [img.positions for img in opt.images],
            energies,
            projected_true,
            k=opt.get_spring_constants(energies),
            climb=False,
            tangent_projector=lambda i, tau: project_holonomic_tangent(opt.images[i], tau),
        )
        for i in range(1, len(expected_forces) - 1):
            expected_forces[i][0] = 0.0
        actual_forces = opt.compute_forces(energies, true_forces)
        for i in range(1, len(actual_forces) - 1):
            np.testing.assert_allclose(actual_forces[i], expected_forces[i], atol=1e-12)

        initial_atom0 = [img.positions[0].copy() for img in opt.images]
        optimized, _ = opt.optimize()
        for img, start_pos in zip(optimized, initial_atom0, strict=True):
            np.testing.assert_allclose(img.positions[0], start_pos)

    def test_evaluates_endpoints_once(self):
        class _CountingSerialCalc(Calculator):
            implemented_properties = ["energy", "forces"]

            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                self.calls += 1
                assert atoms is not None
                self.results = {
                    "energy": float(np.sum(atoms.positions**2)),
                    "forces": -0.5 * atoms.positions,
                }

        images = [
            Atoms(
                "H2", positions=[[0.0, 0.0, 0.0], [0.7 + 0.2 * i, 0.4 if i in (1, 2) else 0.0, 0.0]]
            )
            for i in range(4)
        ]
        calcs = [_CountingSerialCalc() for _ in range(4)]
        for img, c in zip(images, calcs, strict=True):
            img.calc = c

        NEBOptimizer(images, fmax=1e-12, steps=3).optimize()
        assert [c.calls for c in calcs] == [1, 4, 4, 1]

    def test_fire_relaxation_zero_step_and_final_step_convergence(self):
        reported0: list[int] = []
        assert run_interior_fire_relaxation(
            fmax=0.1,
            max_steps=5,
            interior_forces=lambda: [np.zeros((2, 3))],
            interior_positions=lambda: [np.zeros((2, 3))],
            apply_interior_positions=lambda _p: None,
            on_converged=lambda step, _f: reported0.append(step),
        )
        assert reported0 == [0]

        evals = {"n": 0}
        reported1: list[tuple[int, float]] = []

        def _forces() -> list[np.ndarray]:
            evals["n"] += 1
            return [np.array([[1.0 if evals["n"] == 1 else 0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])]

        assert run_interior_fire_relaxation(
            fmax=0.05,
            max_steps=1,
            interior_forces=_forces,
            interior_positions=lambda: [np.zeros((2, 3))],
            apply_interior_positions=lambda _p: None,
            on_converged=lambda step, fmax_val: reported1.append((step, fmax_val)),
        )
        assert evals["n"] == 2 and reported1 == [(1, pytest.approx(0.01))]

    def test_band_fire_stepper_edge_cases_and_holonomic_tangent_projection(self):
        with pytest.raises(ValueError, match="ndim must be an integer >= 1"):
            prepare_band_fire_params(ndim=0)

        v = np.zeros((1, 6), dtype=np.float64)
        v_init = np.array([False])
        kw = prepare_band_fire_params(
            {
                "dt": 0.1,
                "dtmax": 0.5,
                "maxstep": 10.0,
                "nmin": 2,
                "finc": 1.5,
                "fdec": 0.5,
                "astart": 0.2,
                "fa": 0.9,
            }
        )
        dt_arr, alpha_arr, npos_arr = (
            np.array([kw.pop("dt")]),
            np.array([kw["astart"]]),
            np.array([0]),
        )
        downhill_f = np.array([[1.0, 0.0, 0.0, 0.5, 0.0, 0.0]], dtype=np.float64)
        for _ in range(5):
            v, _ = fire_step_batch(downhill_f, v, v_init, dt_arr, alpha_arr, npos_arr, **kw)
        assert (
            float(dt_arr[0]) == pytest.approx(0.15)
            and float(alpha_arr[0]) == pytest.approx(0.18)
            and int(npos_arr[0]) == 4
        )

        v, _ = fire_step_batch(-downhill_f, v, v_init, dt_arr, alpha_arr, npos_arr, **kw)
        assert (
            int(npos_arr[0]) == 0
            and float(alpha_arr[0]) == pytest.approx(0.2)
            and float(dt_arr[0]) == pytest.approx(0.075)
        )
        np.testing.assert_allclose(v, float(dt_arr[0]) * (-downhill_f))

        clip_kw = prepare_band_fire_params({"dt": 0.2, "maxstep": 0.05})
        dt_clip = np.array([clip_kw.pop("dt")])
        _, clipped = fire_step_batch(
            np.array([[100.0, 0.0, 0.0, 0.0, 50.0, 0.0]]),
            np.zeros((1, 6)),
            np.array([False]),
            dt_clip,
            np.array([clip_kw["astart"]]),
            np.array([0]),
            **clip_kw,
        )
        atom_disps = np.linalg.norm(clipped.reshape(2, 3), axis=1)
        assert float(np.max(atom_disps)) == pytest.approx(0.05) and atom_disps[0] / atom_disps[
            1
        ] == pytest.approx(2.0)

        state = np.array([[0.1, -0.05, 0.0]], dtype=np.float64)
        assert run_interior_fire_relaxation(
            fmax=1e-3,
            max_steps=60,
            interior_forces=lambda: [-2.0 * state],
            interior_positions=lambda: [state.copy()],
            apply_interior_positions=lambda new_p: state.__setitem__(slice(None), new_p[0]),
            fire_params=prepare_band_fire_params({"dt": 0.2, "maxstep": 0.1}),
        )
        assert np.linalg.norm(state) < 1e-3

        np.testing.assert_array_equal(
            normalize_flat_tangent(np.array([1e-14, 0.0, 0.0])), np.zeros(3)
        )
        with pytest.raises(ValueError, match="finite"):
            compute_neb_forces(
                [np.zeros((2, 3)), np.ones((2, 3)), 2.0 * np.ones((2, 3))],
                [0.0, float("nan"), 0.0],
                [np.zeros((2, 3))] * 3,
                k=1.0,
                climb=True,
            )

        from tests.helpers import constrained_ohh_band

        calc = QuadraticCalculator(k=3.0)
        images = constrained_ohh_band(calc)
        neb_forces = NEBOptimizer(images, climb=True, spring_constant=1.0).compute_forces(
            [0.1, 0.5, 0.2], [np.ones((3, 3))] * 3
        )
        np.testing.assert_allclose(neb_forces[1][0], 0.0, atol=1e-13)
        assert abs(float(neb_forces[1][1, 1])) < 1e-11

        # Regression: CI-NEB projects tangent under FixAtoms even without FixInternals.
        lin_imgs = [
            Atoms("H2", positions=[[x, 0.0, 0.0], [0.5 * x, 0.0, 0.0]]) for x in (0.0, 1.0, 2.0)
        ]
        for img in lin_imgs:
            img.set_constraint(FixAtoms(indices=[0]))
            img.calc = calc
        lin_forces = NEBOptimizer(lin_imgs, climb=True, spring_constant=1.0).compute_forces(
            [0.0, 1.0, 0.0], [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])] * 3
        )
        np.testing.assert_allclose(lin_forces[1][0], 0.0, atol=1e-13)
        assert float(lin_forces[1][1, 0]) == pytest.approx(-1.0, abs=1e-12)

    def test_cineb_converges_to_exact_2d_double_well_saddle(self):
        class _DoubleWell2D(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(
                self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
            ):
                super().calculate(atoms, list(properties), system_changes)
                assert self.atoms is not None
                x, y, z = self.atoms.positions[0]
                self.results = {
                    "energy": float((x**2 - 1.0) ** 2 + 2.0 * (y**2 + z**2)),
                    "forces": np.array([[-4.0 * x * (x**2 - 1.0), -4.0 * y, -4.0 * z]]),
                }

        xs = np.linspace(-1.0, 1.0, 7)
        images = []
        for idx, x_val in enumerate(xs):
            img = Atoms("H", positions=[[float(x_val), 0.25 * float(np.sin(np.pi * idx / 6)), 0.0]])
            img.calc = _DoubleWell2D()
            images.append(img)

        neb = NEBOptimizer(images, spring_constant=2.0, climb=True, fmax=1e-4, steps=400)
        _, converged = neb.optimize()
        assert converged is True and neb.climbing_image is not None
        ci = neb.images[neb.climbing_image]
        np.testing.assert_allclose(ci.positions[0], [0.0, 0.0, 0.0], atol=1e-3)
        assert float(ci.get_potential_energy()) == pytest.approx(1.0, abs=1e-5)

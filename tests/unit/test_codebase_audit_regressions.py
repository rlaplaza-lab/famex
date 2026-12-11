"""Regression tests for codebase-wide audit bug fixes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from click.testing import CliRunner

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian_energy import EnergyBasedHessianCalculator
from famex.cli import main
from famex.constraints.constraints import HarmonicBondASEConstraint
from famex.core.explorer import Explorer
from famex.io.reaction_align import align_endpoints
from famex.io.reaction_assemble import concatenate_fragments
from famex.optimizers.rfo_optimizer import RFOTransitionState
from famex.optimizers.scipy_optimizers import TrustExact
from famex.potentials.base_potential import BasePotential
from famex.strategies.growing_string import MultiStructureGrowingStringStrategy


class _AnisotropicQuadraticCalc(Calculator):
    """Exact quadratic calculator supporting saddle or minimum Hessians."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(self, curvatures: np.ndarray) -> None:
        super().__init__()
        self._curvatures = np.asarray(curvatures, dtype=np.float64)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        super().calculate(
            atoms,
            properties or ["energy", "forces"],
            all_changes if system_changes is None else system_changes,
        )
        assert self.atoms is not None
        x = self.atoms.get_positions().ravel()
        k = self._curvatures
        self.results = {
            "energy": float(0.5 * np.dot(k * x, x)),
            "forces": (-k * x).reshape(-1, 3),
            "hessian": np.diag(k),
        }

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        self.calculate(target, properties=["energy", "forces", "hessian"])
        return np.diag(self._curvatures).copy()


class TestFragmentChargeSpinSummation:
    def test_concatenate_fragments_sums_charges_and_unpaired_electrons_unless_overridden(
        self,
    ) -> None:
        f1 = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        f1.info = {"charge": 1, "spin": 1}
        f2 = Atoms("H", positions=[[2.0, 0.0, 0.0]])
        f2.info = {"charge": -2, "spin": 2}
        f3 = Atoms("H", positions=[[4.0, 0.0, 0.0]])
        f3.info = {"charge": 0, "spin": 2}

        combined = concatenate_fragments([f1, f2, f3])
        assert combined.info["charge"] == -1
        # Unpaired electrons: 0 + 1 + 1 = 2 -> multiplicity 3
        assert combined.info["spin"] == 3

        overridden = concatenate_fragments([f1, f2, f3], charge=0, spin=1)
        assert overridden.info["charge"] == 0
        assert overridden.info["spin"] == 1

    def test_explorer_from_reaction_preserves_summed_charges_and_cli_respects_explicit_override(
        self, tmp_path: Any
    ) -> None:
        pytest.importorskip("pysmiles")
        exp = Explorer.from_reaction(
            "[CH3+].O>>C[OH2+]", backend="mock", target="path", strategy="neb"
        )
        assert exp.atoms_list[0].info["charge"] == 1
        assert exp.atoms_list[1].info["charge"] == 1

        # CLI without --default-charge keeps summed +1; explicit --default-charge overrides
        r_xyz = tmp_path / "r.xyz"
        a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        a.info = {"charge": 1, "spin": 1}
        from famex.io.xyz_io import write_xyz_with_metadata

        write_xyz_with_metadata(a, str(r_xyz))
        runner = CliRunner()
        res_implicit = runner.invoke(
            main,
            ["minima", str(r_xyz), "--backend", "mock", "--steps", "1"],
        )
        assert res_implicit.exit_code == 0, res_implicit.output
        from famex.io.xyz_io import read_xyz_with_metadata

        out_implicit = read_xyz_with_metadata(str(r_xyz.with_suffix(".minima.xyz")))
        assert not isinstance(out_implicit, list)
        assert out_implicit.info["charge"] == 1

        res_explicit = runner.invoke(
            main,
            [
                "minima",
                str(r_xyz),
                "--backend",
                "mock",
                "--steps",
                "1",
                "--default-charge",
                "-1",
            ],
        )
        assert res_explicit.exit_code == 0, res_explicit.output
        out_explicit = read_xyz_with_metadata(str(r_xyz.with_suffix(".minima.xyz")))
        assert not isinstance(out_explicit, list)
        assert out_explicit.info["charge"] == -1


class TestRigidMoleculeDocking:
    def test_substitution_reaction_keeps_molecules_rigid_and_separated(self) -> None:
        # Cl- + CH3Br -> CH3Cl + Br- (simplified 3-atom collinear S_N2 model: Cl + H-Br -> Cl-H + Br)
        reactant = Atoms(
            ["Cl", "H", "Br"],
            positions=[[8.0, 2.0, -3.0], [0.0, 0.0, 0.0], [1.42, 0.0, 0.0]],
        )
        reactant.info["bonds"] = np.array([[1, 2]], dtype=np.int64)
        reactant.info["dock"] = True

        product = Atoms(
            ["Cl", "H", "Br"],
            positions=[[0.0, 0.0, 0.0], [1.28, 0.0, 0.0], [-7.0, 4.0, 1.0]],
        )
        product.info["bonds"] = np.array([[0, 1]], dtype=np.int64)
        product.info["dock"] = True

        r_aligned, p_aligned = align_endpoints([reactant, product])
        # Intact covalent bonds must remain strictly unstretched (rigid-molecule transform)
        assert r_aligned.get_distance(1, 2) == pytest.approx(1.42, abs=1e-6)
        assert p_aligned.get_distance(0, 1) == pytest.approx(1.28, abs=1e-6)
        # Pre-reactive / post-reactive non-bonded approach must NOT collapse onto bonded length
        assert r_aligned.get_distance(0, 1) > 2.2
        assert p_aligned.get_distance(1, 2) > 2.2
        # Endpoints must remain geometrically distinct (non-zero RMSD)
        rmsd = float(
            np.sqrt(np.mean(np.sum((r_aligned.positions - p_aligned.positions) ** 2, axis=1)))
        )
        assert rmsd > 0.3


class TestConstrainedDenseOptimizers:
    def test_rfo_and_scipy_respect_fix_atoms_and_soft_harmonic_springs(self) -> None:
        # 2 atoms (6 DOF): atom 0 fixed via FixAtoms, atom 1 has 1 negative & 2 positive curvatures for TS
        curvatures = np.array([2.0, 2.0, 2.0, -1.5, 2.5, 3.0])
        atoms_ts = Atoms("H2", positions=[[0.4, -0.3, 0.2], [0.25, -0.2, 0.15]])
        atoms_ts.calc = _AnisotropicQuadraticCalc(curvatures)
        atoms_ts.set_constraint(FixAtoms(indices=[0]))
        frozen_pos0 = atoms_ts.positions[0].copy()

        rfo = RFOTransitionState(atoms_ts, hessian_method="direct", verbose=0)
        assert rfo.run(fmax=1e-4, steps=30) is True
        np.testing.assert_allclose(atoms_ts.positions[0], frozen_pos0, atol=1e-12)
        np.testing.assert_allclose(atoms_ts.positions[1], np.zeros(3), atol=1e-4)

        # Minima TrustExact with soft HarmonicBondASEConstraint shifts equilibrium bond length
        atoms_min = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        atoms_min.calc = _AnisotropicQuadraticCalc(np.ones(6) * 2.0)
        atoms_min.set_constraint(
            [
                FixAtoms(indices=[0]),
                HarmonicBondASEConstraint([0, 1], r0=1.5, k=8.0),
            ]
        )
        opt = TrustExact(atoms_min, hessian_method="direct", verbose=0)
        assert opt.run(fmax=1e-4, steps=40) is True
        # Balance between isotropic potential 2*r and spring 8*(r - 1.5) => 10*r = 12 => r = 1.2
        assert atoms_min.get_distance(0, 1) == pytest.approx(1.2, abs=1e-4)
        np.testing.assert_allclose(atoms_min.positions[0], np.zeros(3), atol=1e-12)


class TestAnalysisAndPotentialFixes:
    def test_energy_fd_hessian_diagonal_is_exact_on_quadratic_surface(self) -> None:
        curvatures = np.array([1.2, 2.4, 3.6, 0.8, 1.9, 4.1])
        atoms = Atoms("H2", positions=[[0.1, -0.2, 0.3], [-0.4, 0.25, -0.15]])
        calc = _AnisotropicQuadraticCalc(curvatures)
        atoms.calc = calc
        h_fd = EnergyBasedHessianCalculator(atoms, calc, delta=1e-3).calculate_energy_hessian()
        np.testing.assert_allclose(h_fd, np.diag(curvatures), atol=1e-6)

    def test_partial_hessian_frequency_analysis_keeps_all_3k_subspace_modes(self) -> None:
        curvatures = np.array([4.0, 4.0, 4.0, 9.0, 9.0, 9.0, 16.0, 16.0, 16.0])
        atoms = Atoms(
            "OH2",
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        )
        calc = _AnisotropicQuadraticCalc(curvatures)
        fa = FrequencyAnalysis(atoms, calc, indices=[1, 2], verbose=0)
        fa.calculate_hessian(method="direct")
        vib_freqs = fa.get_frequencies()
        # Partial Hessian on 2 atoms has 3*2 = 6 localized modes (no rigid-body T/R projection!)
        assert len(vib_freqs) == 6
        assert np.all(vib_freqs > 100.0)

    def test_base_potential_invalidates_cached_results_when_charge_or_spin_changes(self) -> None:
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        atoms.info = {"charge": 0, "spin": 1}
        pot = BasePotential()
        pot._record_results(atoms, energy=-1.0)
        assert pot.get_property("energy", atoms, allow_calculation=False) == pytest.approx(-1.0)

        atoms.info["charge"] = 1
        assert pot.get_property("energy", atoms, allow_calculation=False) is None

    def test_strategy_rejects_conflicting_explicit_endpoint_charges(self) -> None:
        a1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        a2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]])
        a1.info = {"charge": 0, "spin": 1}
        a2.info = {"charge": -1, "spin": 1}
        exp = Explorer([a1, a2], backend="mock", target="path", strategy="interpolate")
        with pytest.raises(ValueError, match="Inconsistent explicit charges"):
            exp.run(npoints=5)


class TestGrowingStringAuditFixes:
    def test_fully_grown_tangent_and_simultaneous_reparam_and_peak_ranking(self) -> None:
        gs = MultiStructureGrowingStringStrategy(explorer=None)
        gs.max_nodes = 5
        gs.sk = 1.0 / (gs.max_nodes - 1)
        imgs = [
            Atoms("H2", positions=[[0.0, 0.0, 0.0], [float(x), 0.0, 0.0]])
            for x in (0.0, 0.2, 0.9, 1.7, 2.0)
        ]
        for idx, e_val in enumerate((0.0, 0.4, 1.2, 0.5, 0.1)):
            imgs[idx].calc = _AnisotropicQuadraticCalc(np.ones(6) * (e_val + 0.1))
        gs.left_string = [imgs[0], imgs[1], imgs[2]]
        # right_string is stored product-first: [product, ..., frontier]
        gs.right_string = [imgs[4], imgs[3]]
        gs._set_images_from_strings()
        assert gs.fully_grown is True

        # Fully grown tangent at frontier node 2 must use interior neighbors (not growth frontier tangent)
        t2 = gs.get_tangent(2)
        assert np.linalg.norm(t2) == pytest.approx(1.0)
        assert abs(float(t2.reshape(-1, 3)[1, 0])) > 0.99

        # Simultaneous reparametrization must produce equal chord spacings along the polyline
        gs.reparam_cart(np.linspace(0.0, 1.0, len(gs.images)))
        spacings = [
            float(np.linalg.norm(gs.images[i + 1].positions - gs.images[i].positions))
            for i in range(len(gs.images) - 1)
        ]
        np.testing.assert_allclose(spacings, [0.5, 0.5, 0.5, 0.5], atol=1e-12)

        # Peak ranking prioritizes true interior local maxima across all interior nodes 1..n-2
        energies = [0.0, 0.9, 0.4, 0.85, 0.1]
        ranked = gs._rank_ts_guess_candidates(gs.images, energies)
        assert ranked[0][0] == 1
        assert ranked[1][0] == 3

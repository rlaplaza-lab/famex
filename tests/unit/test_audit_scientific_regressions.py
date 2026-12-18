"""Unit regressions for scientific fixes across Hessians, TS steps, IRC, and thermochemistry."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV
from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.analysis.thermodynamics import ThermodynamicProperties
from famex.constraints import HarmonicBondASEConstraint
from famex.core.explorer import Explorer
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.optimizers.hessian_optimizer_base import HessianOptimizerBase
from famex.optimizers.ts_driver import TSDriverOptions, run_ts_optimization_loop
from famex.optimizers.ts_step import (
    TSStepResult,
    compute_step_quality,
    make_atoms_hessp,
    select_transition_mode,
)
from famex.strategies.frequency_cleanup import (
    prepare_minima_hessian_optimizer_kwargs,
    run_frequency_cleanup,
)
from famex.strategies.irc import LocalIRCStrategy
from famex.strategies.minima import LocalMinimaStrategy
from famex.strategies.ts_dhs import distance_constrained_minimize
from famex.utils.hessian_ops import (
    build_translation_rotation_basis,
    frequencies_from_hessian,
    project_gradient,
)
from tests.helpers import MoleculeFactory, QuadraticCalculator


class _CHDoubleWellCalculator(Calculator):
    """Exact rotationally invariant bond double-well calculator for a 2-atom molecule."""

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


class _CubicAnharmonicCalculator(Calculator):
    """Analytical quadratic-plus-cubic force calculator for central-FD hessp tests."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        stiffness: np.ndarray,
        cubic_coeff: float = 2.5,
        cubic_dofs: tuple[int, ...] = (0, 1),
        x_ref: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.stiffness = np.asarray(stiffness, dtype=np.float64)
        self.cubic_coeff = float(cubic_coeff)
        self.cubic_dofs = cubic_dofs
        self.x_ref = None if x_ref is None else np.asarray(x_ref, dtype=np.float64).ravel()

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
        x_raw = self.atoms.get_positions().ravel()
        dx = x_raw if self.x_ref is None else (x_raw - self.x_ref)

        energy = 0.5 * float(dx @ (self.stiffness @ dx))
        grad = self.stiffness @ dx
        for dof in self.cubic_dofs:
            energy += self.cubic_coeff * float(dx[dof] ** 3)
            grad[dof] += 3.0 * self.cubic_coeff * float(dx[dof] ** 2)

        self.results = {
            "energy": float(energy),
            "forces": (-grad).reshape(-1, 3),
        }


def _build_noisy_co2_spring_hessian(k_stretch: float = 15.0, k_bend: float = 2.0) -> np.ndarray:
    """Construct a 9x9 stretch+degenerate-bend spring Hessian for O-C-O along x."""
    u_s1 = np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u_s2 = np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    u_by = np.array([0.0, 1.0, 0.0, 0.0, -2.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    u_bz = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -2.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return k_stretch * (np.outer(u_s1, u_s1) + np.outer(u_s2, u_s2)) + k_bend * (
        np.outer(u_by, u_by) + np.outer(u_bz, u_bz)
    )


def test_linear_tr_basis_and_noisy_co2_frequencies() -> None:
    """Preserve 5 TR columns and all 4 CO2 vibrational modes under 1e-8 A transverse noise."""
    single = Atoms("He", positions=[[0.0, 0.0, 0.0]])
    h2_noisy = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 1e-8, 0.0]])
    co2_noisy = Atoms(
        "OCO",
        positions=[[-1.16, 0.0, 0.0], [0.0, 1e-8, 0.0], [1.16, 0.0, 0.0]],
    )
    water = MoleculeFactory.get_water_c2v()

    assert build_translation_rotation_basis(single.positions, single.get_masses()).shape == (3, 3)
    assert build_translation_rotation_basis(h2_noisy.positions, h2_noisy.get_masses()).shape == (
        6,
        5,
    )
    assert build_translation_rotation_basis(co2_noisy.positions, co2_noisy.get_masses()).shape == (
        9,
        5,
    )
    assert build_translation_rotation_basis(water.positions, water.get_masses()).shape == (9, 6)

    spring_h = _build_noisy_co2_spring_hessian()
    all_freqs, _modes = frequencies_from_hessian(spring_h, co2_noisy)
    sorted_all = np.sort(all_freqs)
    assert np.all(np.abs(sorted_all[:5]) < 1e-3)
    vib_from_spring = sorted_all[5:]
    assert len(vib_from_spring) == 4
    assert np.all(vib_from_spring > 400.0)
    assert vib_from_spring[0] == pytest.approx(vib_from_spring[1], abs=1e-4)

    fa = FrequencyAnalysis(co2_noisy, QuadraticCalculator(k=1.0), verbose=0)
    assert fa.nfree == 5
    fa.set_hessian(spring_h)
    fa_freqs = np.sort(fa.get_frequencies())
    assert len(fa_freqs) == 4
    assert np.all(fa_freqs > 400.0)
    assert fa_freqs[0] == pytest.approx(fa_freqs[1], abs=1e-4)


def test_partial_indices_skip_global_tr_projection() -> None:
    """Skip global TR projection when frequencies_from_hessian analyzes a subset of atoms."""
    water = MoleculeFactory.get_water_c2v()
    sub_hessian = 5.0 * np.eye(3, dtype=np.float64)
    freqs, modes = frequencies_from_hessian(sub_hessian, water, indices=[0])
    assert freqs.shape == (3,)
    assert modes.shape == (3, 3)
    assert np.all(freqs > 200.0)
    assert np.allclose(freqs, freqs[0], rtol=1e-12, atol=1e-12)


def test_partial_fixatoms_ts_basis_and_constrained_forces() -> None:
    """Project residual rigid rotations on invariant PES, keep lab DOFs on external fields."""
    from famex.potentials.mock_potential import MockCalculator

    # 1) Rotationally invariant molecular PES: 1 fixed atom leaves 3 zero-torque rigid rotations
    #    (rank 3 + 3 = 6); 2 fixed atoms leave 1 axial rigid rotation (rank 6 + 1 = 7).
    water_inv_one = MoleculeFactory.get_water_c2v()
    water_inv_one.positions[1, 1] += 0.08
    water_inv_one.calc = MockCalculator()
    water_inv_one.set_constraint(
        [
            FixAtoms(indices=[0]),
            HarmonicBondASEConstraint(indices=[0, 1], r0=1.5, k=10.0),
        ]
    )
    opt_inv_one = HessianOptimizerBase(
        water_inv_one, method="trust-exact", ts_search=True, verbose=0
    )
    basis_inv_one = opt_inv_one._get_ts_basis()
    assert basis_inv_one.shape == (9, 6)
    assert np.allclose(basis_inv_one.T @ basis_inv_one, np.eye(6), atol=1e-12)
    rel_to_o = water_inv_one.get_positions() - water_inv_one.positions[0]
    for axis in np.eye(3):
        rigid_rot = np.cross(axis, rel_to_o).ravel()
        assert np.linalg.norm(project_gradient(rigid_rot, basis_inv_one)) < 1e-12

    cf_one = opt_inv_one._constrained_forces()
    assert np.allclose(cf_one[0], 0.0, atol=1e-14)
    assert np.linalg.norm(cf_one[1]) > 0.1

    water_inv_two = MoleculeFactory.get_water_c2v()
    water_inv_two.positions[2, 2] -= 0.08
    water_inv_two.calc = MockCalculator()
    water_inv_two.set_constraint(FixAtoms(indices=[0, 1]))
    opt_inv_two = HessianOptimizerBase(
        water_inv_two, method="trust-exact", ts_search=True, verbose=0
    )
    basis_inv_two = opt_inv_two._get_ts_basis()
    assert basis_inv_two.shape == (9, 7)
    assert np.allclose(basis_inv_two.T @ basis_inv_two, np.eye(7), atol=1e-12)

    # 2) Non-rotationally-invariant external lab-frame field (anisotropic QuadraticCalculator):
    #    non-zero torque keeps free Cartesian DOFs active (rank 3).
    water_ext = MoleculeFactory.get_water_c2v()
    water_ext.calc = QuadraticCalculator(np.arange(1.0, 10.0, dtype=np.float64))
    water_ext.set_constraint(FixAtoms(indices=[0]))
    opt_ext = HessianOptimizerBase(water_ext, method="trust-exact", ts_search=True, verbose=0)
    assert opt_ext._get_ts_basis().shape == (9, 3)


def test_irc_mass_weighting_and_overshoot_rejection_on_heteronuclear_saddle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact mass-weighted TS kick, H/C normal-mode ratio, and overshoot rejection."""
    ts_atoms = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    calc = _CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
    explorer = Explorer(
        ts_atoms,
        backend="mock",
        device="cpu",
        target="path",
        strategy="irc",
        symmetry=False,
        verbose=0,
    )

    def _attach_analytical(atoms: Atoms, **_kwargs: Any) -> Calculator:
        atoms.calc = calc
        return calc

    monkeypatch.setattr(explorer, "_create_and_attach_calculator", _attach_analytical)

    step_size = 0.38
    strategy = LocalIRCStrategy(explorer=explorer)
    result = strategy.run(
        [ts_atoms],
        fmax=0.01,
        steps=25,
        step_size=step_size,
        direction="both",
        validate_ts=True,
        verbose=0,
    )
    assert result["converged"] is True

    masses = ts_atoms.get_masses()
    first_fwd = result["forward_path"][0]
    disp = first_fwd.get_positions() - ts_atoms.get_positions()
    mw_norm_sq = float(np.sum(masses[:, None] * disp**2))
    assert mw_norm_sq == pytest.approx(step_size**2, rel=1e-10, abs=1e-12)
    assert np.allclose(masses @ disp, np.zeros(3), atol=1e-12)

    hc_disp_ratio = abs(float(disp[1, 0])) / abs(float(disp[0, 0]))
    assert hc_disp_ratio == pytest.approx(float(masses[0] / masses[1]), rel=1e-10)

    # step_size=0.38 triggers an uphill trial evaluation (> +0.2 eV) that IRC must reject.
    assert max(calc.evaluated_energies) > 0.2

    ts_energy = 0.0
    for branch_key in ("forward_path", "backward_path"):
        branch = result[branch_key]
        energies = [ts_energy, *[float(frame.info["energy"]) for frame in branch]]
        diffs = np.diff(energies)
        assert np.all(diffs <= 1e-6), f"Non-monotonic IRC energies in {branch_key}: {energies}"
        assert energies[-1] == pytest.approx(-0.25, abs=1e-4)

    dists = [
        float(result["forward_path"][-1].get_distance(0, 1)),
        float(result["backward_path"][-1].get_distance(0, 1)),
    ]
    assert sorted(dists) == pytest.approx([1.0, 2.0], abs=1e-3)


def test_irc_and_minima_strategies_reject_rfo_optimizer() -> None:
    """Raise ValueError when saddle optimizer 'rfo' is passed to IRC or minima strategies."""
    water = MoleculeFactory.get_water_c2v()
    explorer = Explorer(water, backend="mock", device="cpu", symmetry=False, verbose=0)

    with pytest.raises(ValueError, match="saddle-point"):
        LocalIRCStrategy(explorer=explorer).run([water], local_optimizer_name="rfo")

    with pytest.raises(ValueError, match="saddle-point"):
        LocalMinimaStrategy(explorer=explorer).run([water], local_optimizer_name="rfo")


def test_make_atoms_hessp_central_fd_linearity_and_symmetry_wrapper() -> None:
    """Ensure central-FD hessp(-v) == -hessp(v) on cubic potentials and respects symmetry."""
    water = MoleculeFactory.get_water_c2v()
    x0 = water.get_positions().ravel().copy()
    diag_curv = np.linspace(1.5, 5.5, len(x0))
    stiffness = np.diag(diag_curv)
    stiffness[0, 4] = stiffness[4, 0] = 0.35

    calc = _CubicAnharmonicCalculator(
        stiffness=stiffness,
        cubic_coeff=3.0,
        cubic_dofs=(0, 1, 4),
        x_ref=x0,
    )
    water.calc = calc
    hessp = make_atoms_hessp(water, x0, lambda vec: vec.reshape(-1, 3), delta=1e-3)

    rng = np.random.default_rng(7)
    vec = rng.standard_normal(len(x0))
    hv_pos = hessp(vec)
    hv_neg = hessp(-vec)
    assert np.max(np.abs(hv_neg + hv_pos)) < 1e-10
    assert np.allclose(hv_pos, stiffness @ vec, rtol=1e-7, atol=1e-7)

    # Wrap a C2v cubic calculator in SymmetryCalculatorWrapper and verify antisymmetric B2
    # displacements are NOT zeroed during unwrapped central-FD force evaluations.
    water_sym = MoleculeFactory.get_water_c2v()
    x_sym = water_sym.get_positions().ravel().copy()
    sym_stiffness = 4.0 * np.eye(len(x_sym), dtype=np.float64)
    sym_cubic_calc = _CubicAnharmonicCalculator(
        stiffness=sym_stiffness,
        cubic_coeff=0.0,
        cubic_dofs=(),
        x_ref=x_sym,
    )
    mol_sym = MolecularSymmetry(
        MolecularSymmetryPolicy(enabled=True, point_group="C2v"),
        atoms_list=[water_sym],
    )
    assert mol_sym.should_project is True
    water_sym.calc = SymmetryCalculatorWrapper(sym_cubic_calc, mol_sym)

    hessp_sym = make_atoms_hessp(water_sym, x_sym, lambda v: v.reshape(-1, 3), delta=1e-3)
    b2_vec = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    hv_b2 = hessp_sym(b2_vec)
    assert np.linalg.norm(hv_b2) > 1.0
    assert np.max(np.abs(hessp_sym(-b2_vec) + hv_b2)) < 1e-10


def test_compute_step_quality_and_select_transition_mode_regressions() -> None:
    """Avoid catastrophic cancellation in step quality and recover negative mode on low overlap."""
    assert compute_step_quality(2e-6, 1e-9) == 1.0
    assert compute_step_quality(5e-4, 1e-9) < 0.0

    eigenvalues = np.array([-2.5, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    eigenvectors = np.eye(6, dtype=np.float64)
    # Largest overlap is with positive mode 1 (~0.461 < 0.5), so mode selection must
    # switch back to the negative-curvature mode 0 (-2.5).
    low_overlap_prev = np.array([0.10, 0.46, 0.44, 0.44, 0.44, 0.44], dtype=np.float64)
    tv_idx, mode, omega = select_transition_mode(eigenvalues, eigenvectors, low_overlap_prev)
    assert tv_idx == 0
    assert omega == pytest.approx(-2.5)
    assert np.allclose(np.abs(mode), eigenvectors[:, 0])

    # When overlap with positive mode 1 exceeds 0.5, mode-following stays on mode 1.
    high_overlap_prev = np.array([0.10, 0.95, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tv_idx_keep, _mode_keep, omega_keep = select_transition_mode(
        eigenvalues, eigenvectors, high_overlap_prev
    )
    assert tv_idx_keep == 1
    assert omega_keep == pytest.approx(1.0)


def test_ts_driver_survives_single_rejection_at_min_trust_radius() -> None:
    """Continue past a single rejected step at min_trust_radius when max rejections is 3."""
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    atoms.calc = QuadraticCalculator(k=2.0)
    opt = HessianOptimizerBase(atoms, method="trust-exact", ts_search=True, verbose=0)
    opt.fmax = 1e-3

    x0 = atoms.get_positions().ravel().copy()
    init_energy = float(atoms.get_potential_energy())
    calls = 0

    def _compute_step(x: np.ndarray) -> TSStepResult:
        nonlocal calls
        calls += 1
        mode = np.zeros_like(x)
        mode[3] = 1.0
        if calls == 1:
            # Step increases energy against negative prediction -> quality < -1.0 (reject).
            bad_step = np.zeros_like(x)
            bad_step[3] = 0.5
            return TSStepResult(
                step=bad_step,
                predicted_energy_change=-0.1,
                transition_mode=mode,
            )
        # Second attempt jumps straight to the zero-force origin.
        good_step = -x
        return TSStepResult(
            step=good_step,
            predicted_energy_change=-init_energy,
            transition_mode=mode,
        )

    converged, x_final, final_trust, _prev_e = run_ts_optimization_loop(
        opt,
        x0,
        compute_step=_compute_step,
        x_to_positions=lambda v: v.reshape(-1, 3),
        atoms=atoms,
        options=TSDriverOptions(),
        max_steps=5,
        trust_radius=1e-3,
        min_trust_radius=1e-3,
        max_trust_radius=0.2,
        previous_energy=init_energy,
        max_consecutive_rejections=3,
    )
    assert calls == 2
    assert converged is True
    assert opt.nsteps == 1
    assert final_trust >= 1e-3
    assert np.allclose(x_final, 0.0, atol=1e-12)


def test_frequency_analysis_preserves_caller_calc_and_honors_constraints() -> None:
    """Keep caller atoms.calc/positions untouched, restrict FixAtoms indices, and add springs."""
    water = MoleculeFactory.get_water_c2v()
    orig_pos = water.get_positions().copy()
    orig_calc = QuadraticCalculator(k=1.0)
    other_calc = QuadraticCalculator(k=4.0)
    water.calc = orig_calc
    water.set_constraint(FixAtoms(indices=[0]))

    fa = FrequencyAnalysis(water, other_calc, verbose=0, respect_constraints=True)
    assert water.calc is orig_calc
    assert fa.atoms.calc is other_calc
    assert np.allclose(water.get_positions(), orig_pos, atol=1e-15)
    assert len(water.constraints) == 1
    assert fa.indices == [1, 2]
    assert fa.nfree == 0
    hessian_sub = fa.require_hessian(method="direct")
    assert hessian_sub.shape == (6, 6)
    assert len(fa.get_frequencies()) == 6

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    base_calc = QuadraticCalculator(k=1.0)
    h2.set_constraint(HarmonicBondASEConstraint(indices=[0, 1], r0=0.74, k=10.0))

    fa_without_soft = FrequencyAnalysis(h2, base_calc, verbose=0, include_soft_constraints=False)
    fa_with_soft = FrequencyAnalysis(h2, base_calc, verbose=0, include_soft_constraints=True)
    h_off = fa_without_soft.require_hessian(method="direct")
    h_on = fa_with_soft.require_hessian(method="direct")
    assert h_on[0, 0] - h_off[0, 0] == pytest.approx(10.0, rel=1e-6)
    assert fa_with_soft.get_frequencies()[0] > 2.5 * fa_without_soft.get_frequencies()[0]


def test_frequency_cleanup_perturbs_attempt_one_when_already_force_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturb on attempt 1 with max_attempts=1 when starting on a force-converged saddle."""
    saddle_atoms = Atoms("CH", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    calc = _CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)
    saddle_atoms.calc = calc

    explorer = Explorer(
        saddle_atoms,
        backend="mock",
        device="cpu",
        optimizer_kwargs={
            "cleanup_frequency_max_attempts": 1,
            "cleanup_frequency_steps": 40,
        },
        symmetry=False,
        verbose=0,
    )
    monkeypatch.setattr(
        explorer,
        "_create_and_attach_calculator",
        lambda atoms, **_kw: setattr(atoms, "calc", calc) or calc,
    )

    working = saddle_atoms.copy()
    working.calc = calc
    cleaned_atoms, freq_res, steps_taken, summary = run_frequency_cleanup(
        working,
        explorer,
        target="minima",
        fmax=0.01,
        temperature=298.15,
        verbose=0,
        prepare_optimizer_kwargs=prepare_minima_hessian_optimizer_kwargs,
        prepare_frequency_kwargs=None,
    )

    assert summary["skipped"] is False
    assert len(summary["attempts"]) == 1
    assert summary["attempts"][0]["perturbation"] == "mode"
    assert summary["attempts"][0]["steps"] > 0
    assert steps_taken > 0
    assert summary["is_clean"] is True
    assert freq_res["is_minimum"] is True
    assert abs(float(cleaned_atoms.get_distance(0, 1)) - 1.5) == pytest.approx(0.5, abs=1e-2)


def test_thermochemistry_zpe_consistency_and_explorer_symmetry_spin_zero() -> None:
    """Report identical ZPE across QH methods, detect C2v sigma=2, and accept spin=0."""
    water = MoleculeFactory.get_water_c2v()
    freqs = np.array([65.0, 520.0, 1595.0, 3657.0], dtype=np.float64)

    results_by_method = {
        method: ThermodynamicProperties(
            freqs,
            water,
            temperature=298.15,
            method=method,
            freq_cutoff=100.0,
        ).calculate_complete_thermodynamics(energy=-10.0)
        for method in ("rrho", "truhlar", "grimme")
    }
    rrho = results_by_method["rrho"]
    truhlar = results_by_method["truhlar"]
    grimme = results_by_method["grimme"]

    assert rrho["zpe"] > 0.3
    assert truhlar["zpe"] == pytest.approx(rrho["zpe"], rel=1e-14)
    assert grimme["zpe"] == pytest.approx(0.0, abs=1e-15)
    for report in (rrho, truhlar, grimme):
        assert report["contributions"]["zero_point"] == pytest.approx(report["zpe"], rel=1e-14)
        assert report["contributions"]["vibrational"]["enthalpy"] == pytest.approx(
            report["enthalpy_vib"], rel=1e-14
        )
    assert truhlar["enthalpy_vib"] == pytest.approx(rrho["enthalpy_vib"], rel=1e-14)
    assert grimme["zpe"] + grimme["enthalpy_vib"] > 0.3

    # At freq_cutoff=0.0, Grimme damping is identically 1 so zpe + enthalpy_vib matches RRHO.
    zero_cutoff = [
        r["zpe"] + r["enthalpy_vib"]
        for r in (
            ThermodynamicProperties(
                freqs,
                water,
                temperature=298.15,
                method=method,
                freq_cutoff=0.0,
            ).calculate_complete_thermodynamics(energy=-10.0)
            for method in ("rrho", "truhlar", "grimme")
        )
    ]
    assert zero_cutoff[1] == pytest.approx(zero_cutoff[0], rel=1e-14)
    assert zero_cutoff[2] == pytest.approx(zero_cutoff[0], rel=1e-14)

    # Explorer(..., symmetry=False).calculate_frequencies() still detects C2v sigma=2 for thermo.
    res_sym_off = Explorer(
        water.copy(),
        backend="mock",
        device="cpu",
        symmetry=False,
        verbose=0,
    ).calculate_frequencies()
    thermo_off = res_sym_off["thermodynamic_properties"]
    ref_sigma2 = ThermodynamicProperties(
        np.asarray(thermo_off["frequencies_cm_1"], dtype=np.float64),
        water,
        temperature=res_sym_off["temperature"],
        symmetry_number=2,
    ).calculate_complete_thermodynamics(energy=thermo_off["energy"])
    ref_sigma1 = ThermodynamicProperties(
        np.asarray(thermo_off["frequencies_cm_1"], dtype=np.float64),
        water,
        temperature=res_sym_off["temperature"],
        symmetry_number=1,
    ).calculate_complete_thermodynamics(energy=thermo_off["energy"])

    assert thermo_off["entropy_rot"] == pytest.approx(ref_sigma2["entropy_rot"], rel=1e-12)
    expected_delta_s_rot = GAS_CONSTANT * J_PER_MOL_TO_EV * float(np.log(2.0))
    assert ref_sigma1["entropy_rot"] - thermo_off["entropy_rot"] == pytest.approx(
        expected_delta_s_rot, rel=1e-12
    )

    # FairChem UMA materials/catalysis convention: spin=0 must not raise ValueError.
    water_spin0 = water.copy()
    water_spin0.info["spin"] = 0
    res_spin0 = Explorer(
        water_spin0,
        backend="mock",
        device="cpu",
        symmetry=False,
        verbose=0,
    ).calculate_frequencies()
    assert res_spin0["thermodynamic_properties"]["entropy_elec"] == pytest.approx(0.0, abs=1e-15)


def test_dhs_distance_constrained_minimize_preserves_sphere_with_fixatoms() -> None:
    """Keep frozen atom fixed and maintain exact Euclidean distance to pivot in DHS micro-steps."""
    pivot = Atoms(
        "OHH",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    moving = Atoms(
        "OHH",
        positions=[[0.3, 0.0, 0.0], [1.0, 0.6, 0.0], [0.0, -0.4, 0.3]],
    )
    frozen_pos = moving.positions[0].copy()
    initial_free_pos = moving.positions[1:].copy()
    moving.set_constraint(FixAtoms(indices=[0]))
    moving.calc = QuadraticCalculator(k=2.0)

    target_dist = float(np.linalg.norm(moving.positions - pivot.positions))
    ok = distance_constrained_minimize(moving, pivot, fmax=1e-3, max_steps=80, trust_radius=0.1)
    assert ok is True
    assert not np.allclose(moving.positions[1:], initial_free_pos)
    assert np.allclose(moving.positions[0], frozen_pos, atol=1e-14)
    assert float(np.linalg.norm(moving.positions - pivot.positions)) == pytest.approx(
        target_dist, rel=1e-10
    )

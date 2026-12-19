"""Unit regressions for charge/spin precedence, BasePotential, constraints, I/O, and helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms, FixInternals, Hookean

from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.backends import mace_compat
from famex.backends.mace_compat import (
    MACE_BUILT_E3NN_VERSION,
    format_mace_e3nn_conflict_message,
    is_mace_e3nn_error,
)
from famex.backends.registry import calculator_registry
from famex.constraints import HarmonicBondASEConstraint
from famex.core.calculator_manager import CalculatorManager
from famex.core.charge_spin import extract_charge_spin_from_atoms
from famex.core.constraint_manager import ConstraintManager
from famex.interpolation.band_fire import (
    _FIREBandStepper,
    energy_weighted_spring_constants,
    run_interior_fire_relaxation,
)
from famex.io.geometry import (
    Geometry,
    _parse_gaussian_input,
    read_gaussian_input,
    read_geometry,
)
from famex.io.reaction_smiles import split_reaction_smiles
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.optimizers.constants import NEB_LOWER_SPRING_RATIO
from famex.potentials.base_potential import BasePotential
from famex.strategies.kwargs_policy import (
    IRC_RUN_KEYS,
    inject_initial_hessian,
    pick_pass_through_kwargs,
    reject_unknown_kwargs,
    take_allowed_kwargs,
)
from tests.helpers import MoleculeFactory


class _ResettableBackendStub:
    """Minimal backend stub tracking reset() invocations without heavy dependencies."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class _DummyBasePotential(BasePotential):
    """Lightweight BasePotential subclass for testing caching, reset, and charge/spin state."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("device", "cpu")
        super().__init__(
            implemented_properties=["energy", "forces", "hessian"],
            **kwargs,
        )
        self._calc: _ResettableBackendStub | None = None
        self.observed_charge_spin: list[tuple[int, int]] = []

    def _load_calculator(self) -> None:
        self._calc = _ResettableBackendStub()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        target = self._require_atoms()
        charge_mult = self._prepare_atoms_charge_spin(target)
        self.observed_charge_spin.append(charge_mult)

        props = set(properties or self.implemented_properties)
        x_vec = target.get_positions().ravel()
        updates: dict[str, Any] = {}
        if "energy" in props:
            updates["energy"] = float(0.5 * np.dot(x_vec, x_vec) + 0.25 * charge_mult[0])
        if "forces" in props:
            updates["forces"] = (-x_vec).reshape(-1, 3)
        if "hessian" in props:
            updates["hessian"] = 2.0 * np.eye(len(x_vec), dtype=np.float64)
        self._record_results(target, **updates)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        target = self.atoms if atoms is None else atoms
        assert target is not None
        cached = self._get_cached_hessian(target)
        if cached is not None:
            return cached
        self.calculate(target, properties=["hessian"])
        return np.asarray(self.results["hessian"], dtype=np.float64).copy()


def test_charge_spin_precedence_overrides_stale_xyz_comment() -> None:
    """Resolve (-1, 2) over stale info['comment'] = 'charge=0 spin=1' on Geometry and Atoms."""
    raw_for_geom = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    raw_for_geom.info["comment"] = "charge=0 spin=1"
    geom = Geometry(ase_atoms=raw_for_geom)
    assert (geom.charge, geom.mult) == (0, 1)

    geom.charge = -1
    geom.mult = 2
    assert extract_charge_spin_from_atoms(geom) == (-1, 2)

    mgr = CalculatorManager(backend="mock", device="cpu", verbose=0)
    mgr.create_and_attach_calculator(geom)
    assert (geom.info["charge"], geom.info["spin"]) == (-1, 2)

    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    atoms.info["comment"] = "charge=0 spin=1"
    atoms.info["charge"] = -1
    atoms.info["spin"] = 2
    assert extract_charge_spin_from_atoms(atoms) == (-1, 2)

    mgr.create_and_attach_calculator(atoms)
    assert (atoms.info["charge"], atoms.info["spin"]) == (-1, 2)


def test_calculator_manager_does_not_pin_charge_spin_and_reuses_cached_calculator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid pinning calc.charge/mult so neutral and cationic structures share one calculator."""
    monkeypatch.setitem(calculator_registry._registry, "dummy_bp", _DummyBasePotential)
    mgr = CalculatorManager(backend="dummy_bp", device="cpu", verbose=0)

    neutral = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    cation = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    cation.info.update({"charge": 1, "spin": 2})

    calc_neutral = mgr.create_and_attach_calculator(neutral)
    assert calc_neutral.charge is None
    assert calc_neutral.mult is None
    energy_neutral = neutral.get_potential_energy()
    assert (neutral.info["charge"], neutral.info["spin"]) == (0, 1)

    calc_cation = mgr.create_and_attach_calculator(cation)
    assert calc_cation is calc_neutral
    energy_cation = cation.get_potential_energy()
    assert (cation.info["charge"], cation.info["spin"]) == (1, 2)
    assert energy_cation - energy_neutral == pytest.approx(0.25)
    assert calc_neutral.observed_charge_spin == [(0, 1), (1, 2)]


def test_base_potential_spin_aliases_symmetry_reset_and_hessian_cache() -> None:
    """Verify BasePotential Calculator inheritance, spin aliases, reset(), and Hessian caching."""
    assert issubclass(BasePotential, Calculator)

    pot_spin = _DummyBasePotential(spin=2)
    pot_mult = _DummyBasePotential(multiplicity=3)
    pot_consistent = _DummyBasePotential(mult=2, spin=2, multiplicity=2)
    assert isinstance(pot_spin, Calculator)
    assert pot_spin.mult == 2
    assert pot_mult.mult == 3
    assert pot_consistent.mult == 2

    with pytest.raises(ValueError, match="Conflicting spin values"):
        _DummyBasePotential(mult=1, spin=3)

    water = MoleculeFactory.get_water_c2v()
    pot = _DummyBasePotential()
    energy = pot.get_potential_energy(water)
    forces = pot.get_forces(water)
    assert pot.calculation_required(water, ["energy", "forces"]) is False
    assert pot.calculation_required(water, ["hessian"]) is True

    # Computing only ["hessian"] at the same geometry must preserve cached energy and forces.
    pot.calculate(water, properties=["hessian"])
    assert pot.calculation_required(water, ["hessian"]) is False
    assert pot.calculation_required(water, ["energy", "forces", "hessian"]) is False
    assert pot.results["energy"] == pytest.approx(energy)
    assert np.allclose(pot.results["forces"], forces)
    assert pot.results["hessian"].shape == (9, 9)

    mol_sym = MolecularSymmetry(
        MolecularSymmetryPolicy(enabled=True, point_group="C2v"),
        atoms_list=[water],
    )
    wrapped = SymmetryCalculatorWrapper(pot, mol_sym)
    _ = wrapped.get_forces(water)
    assert "forces" in wrapped.results
    assert pot._calc is not None
    reset_before = pot._calc.reset_calls

    wrapped.reset()
    assert wrapped.results == {}
    assert pot.results == {}
    assert pot._calc.reset_calls == reset_before + 1


def test_constraint_manager_idempotent_across_atoms_copy_and_displacement() -> None:
    """Retain a single Hookean anchored at original reference position after atoms.copy()."""
    water = MoleculeFactory.get_water_c2v()
    orig_anchor = water.positions[0].copy()

    cm = ConstraintManager("harmonic_position 0 k=5.0; fix 1")
    cm.apply_constraints(water)

    copied = water.copy()
    displacement = np.array([0.25, -0.15, 0.10], dtype=np.float64)
    copied.positions[0] += displacement
    cm.apply_constraints(copied)

    hookeans = [c for c in copied.constraints if isinstance(c, Hookean)]
    fixed = [c for c in copied.constraints if isinstance(c, FixAtoms)]
    assert len(hookeans) == 1
    assert len(fixed) == 1
    assert list(fixed[0].get_indices()) == [1]

    hookean_dict = hookeans[0].todict()
    assert np.allclose(hookean_dict["kwargs"]["a2"], orig_anchor, atol=1e-9)

    forces = np.zeros((3, 3), dtype=np.float64)
    hookeans[0].adjust_forces(copied, forces)
    assert np.allclose(forces[0], -5.0 * displacement, atol=1e-12)


def test_geometry_reorder_atoms_remaps_fix_internals_and_harmonic_bond() -> None:
    """Remap FixInternals (bonds, angles_deg) and HarmonicBondASEConstraint under ASE >= 3.26."""
    geom = Geometry(
        atoms=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    r01 = float(geom.get_distance(0, 1))
    r02 = float(geom.get_distance(0, 2))
    ang102 = float(geom.get_angle(1, 0, 2))

    fix_int = FixInternals(
        bonds=[[r01, [0, 1]]],
        angles_deg=[[ang102, [1, 0, 2]]],
    )
    harm_bond = HarmonicBondASEConstraint(indices=[0, 2], r0=r02, k=4.0)
    geom.set_constraint([harm_bond, fix_int])

    # order[new] = old -> [2, 0, 1] maps old 0->1, old 1->2, old 2->0.
    reordered = geom.reorder_atoms([2, 0, 1])
    assert reordered.get_chemical_symbols() == ["H", "O", "H"]

    reordered_hb = next(
        c for c in reordered.constraints if isinstance(c, HarmonicBondASEConstraint)
    )
    reordered_fi = next(c for c in reordered.constraints if isinstance(c, FixInternals))

    assert list(reordered_hb.indices) == [1, 0]
    assert reordered_hb.adjust_potential_energy(reordered) == pytest.approx(0.0, abs=1e-14)

    fi_kwargs = reordered_fi.todict()["kwargs"]
    assert fi_kwargs["bonds"][0][1] == [1, 2]
    assert fi_kwargs["bonds"][0][0] == pytest.approx(r01)
    if "angles_deg" in fi_kwargs:
        assert fi_kwargs["angles_deg"][0][1] == [2, 1, 0]
        assert fi_kwargs["angles_deg"][0][0] == pytest.approx(ang102)
    else:
        assert fi_kwargs["angles"][0][1] == [2, 1, 0]
        assert float(np.degrees(fi_kwargs["angles"][0][0])) == pytest.approx(ang102)


def test_read_gaussian_input_symbols_freeze_flags_title_and_higher_saddle(
    tmp_path: Path,
) -> None:
    """Normalize lowercase symbols, honor -1 freeze flags, skip '1 2' title, reject saddle=2."""
    gjf_min = tmp_path / "methane_frozen.gjf"
    gjf_min.write_text(
        "#p b3lyp/6-31g(d) opt\n"
        "\n"
        "1 2\n"
        "\n"
        "0 1\n"
        "c  -1   0.000000   0.000000   0.000000\n"
        "h   0   1.089000   0.000000   0.000000\n"
        "h  -1  -0.363000   1.027000   0.000000\n"
        "h   0  -0.363000  -0.513500   0.889400\n"
        "h   0  -0.363000  -0.513500  -0.889400\n"
        "\n",
        encoding="utf-8",
    )
    geom, job_type = read_gaussian_input(gjf_min)
    assert job_type == "minimize"
    assert (geom.charge, geom.mult) == (0, 1)
    assert (geom.info["charge"], geom.info["spin"]) == (0, 1)
    assert geom.get_chemical_symbols() == ["C", "H", "H", "H", "H"]
    assert len(geom.constraints) == 1
    assert isinstance(geom.constraints[0], FixAtoms)
    assert list(geom.constraints[0].get_indices()) == [0, 2]

    gjf_saddle2 = tmp_path / "second_order_saddle.gjf"
    gjf_saddle2.write_text(
        "#p b3lyp/6-31g(d) opt=(saddle=2,calcfc)\n"
        "\n"
        "Higher-order saddle test\n"
        "\n"
        "0 1\n"
        "O   0.000000   0.000000   0.000000\n"
        "H   0.000000   0.757000   0.586000\n"
        "H   0.000000  -0.757000   0.586000\n"
        "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="saddle=2"):
        read_gaussian_input(gjf_saddle2)

    parsed_geom, non_opt_job = _parse_gaussian_input(gjf_saddle2, require_opt_route=False)
    assert non_opt_job == "saddle_2"
    assert non_opt_job != "transition_state"
    loaded_geom = read_geometry(gjf_saddle2)
    assert isinstance(loaded_geom, Geometry)
    assert len(loaded_geom) == len(parsed_geom) == 3

    gjf_saddle1 = tmp_path / "first_order_saddle.gjf"
    gjf_saddle1.write_text(
        "#p b3lyp/6-31g(d) opt=(saddle=1)\n\nTS job\n\n0 1\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n\n",
        encoding="utf-8",
    )
    _geom_ts, ts_job = read_gaussian_input(gjf_saddle1)
    assert ts_job == "transition_state"


def test_kwargs_policy_direct_unit_coverage() -> None:
    """Cover take_allowed_kwargs, reject_unknown_kwargs, pick_pass_through, and initial_hessian."""
    raw = {
        "verbose": 0,
        "imag_threshold": 35.0,
        "calculate_frequencies": True,  # in EXPLORER_INJECTED_KEYS -> ignored, not returned
        "record_history": False,  # in EXPLORER_INJECTED_KEYS -> ignored, not returned
    }
    picked = pick_pass_through_kwargs({**raw, "extra_key": 99}, IRC_RUN_KEYS)
    assert picked == {"verbose": 0, "imag_threshold": 35.0}

    reject_unknown_kwargs(raw, IRC_RUN_KEYS, context="path:irc")
    taken = take_allowed_kwargs(raw, IRC_RUN_KEYS, context="path:irc")
    assert taken == {"verbose": 0, "imag_threshold": 35.0}

    with pytest.raises(TypeError, match="Unknown keyword arguments for path:irc"):
        take_allowed_kwargs({**raw, "unexpected_flag": True}, IRC_RUN_KEYS, context="path:irc")

    with pytest.raises(TypeError, match="calculate_frequencies"):
        reject_unknown_kwargs(raw, IRC_RUN_KEYS, context="strict", ignore=frozenset())

    hess = np.eye(6, dtype=np.float64)
    explorer_with_h = SimpleNamespace(initial_hessian=hess)
    explorer_without_h = SimpleNamespace(initial_hessian=None)
    allowed_opts = frozenset({"rfo", "trust-krylov"})

    kwargs_case: dict[str, Any] = {}
    inject_initial_hessian(
        kwargs_case,
        explorer_with_h,
        optimizer_name="RFO",
        allowed_optimizers=allowed_opts,
    )
    assert kwargs_case["initial_hessian"] is hess

    kwargs_disallowed: dict[str, Any] = {}
    inject_initial_hessian(
        kwargs_disallowed,
        explorer_with_h,
        optimizer_name="LBFGS",
        allowed_optimizers=allowed_opts,
    )
    assert "initial_hessian" not in kwargs_disallowed

    existing_h = 3.0 * np.eye(6, dtype=np.float64)
    kwargs_existing: dict[str, Any] = {"initial_hessian": existing_h}
    inject_initial_hessian(
        kwargs_existing,
        explorer_with_h,
        optimizer_name="trust-krylov",
        allowed_optimizers=allowed_opts,
    )
    assert kwargs_existing["initial_hessian"] is existing_h

    kwargs_none: dict[str, Any] = {}
    inject_initial_hessian(kwargs_none, explorer_without_h)
    assert "initial_hessian" not in kwargs_none


def test_band_fire_stepper_and_energy_weighted_springs() -> None:
    """Test _FIREBandStepper acceleration, uphill reset, maxstep clipping, and ORCA springs."""
    with pytest.raises(ValueError, match="ndim must be >= 1"):
        _FIREBandStepper(ndim=0)

    stepper = _FIREBandStepper(
        dt=0.1,
        dtmax=0.5,
        maxstep=10.0,
        nmin=2,
        finc=1.5,
        fdec=0.5,
        astart=0.2,
        fa=0.9,
    )
    pos = np.zeros((2, 3), dtype=np.float64)
    downhill_f = np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    # Step 1 initializes v=0 -> v = dt * f (nsteps stays 0).
    # Steps 2 and 3 have v.f > 0 -> nsteps becomes 1, then 2.
    # Step 4 sees nsteps == 2 (not > nmin), increments nsteps to 3.
    # Step 5 sees nsteps == 3 > nmin -> increases dt by finc and damps a by fa.
    for _ in range(5):
        pos = stepper.step(pos, downhill_f).reshape(2, 3)

    assert stepper.dt == pytest.approx(0.15)
    assert stepper.a == pytest.approx(0.2 * 0.9)
    assert stepper.nsteps == 4

    # Reversing force triggers P <= 0 -> resets velocity before Euler kick, shrinks dt, resets a.
    uphill_f = -downhill_f
    _ = stepper.step(pos, uphill_f)
    assert stepper.nsteps == 0
    assert stepper.a == pytest.approx(0.2)
    assert stepper.dt == pytest.approx(0.075)
    assert stepper.v is not None
    assert np.allclose(stepper.v, stepper.dt * uphill_f)

    # Single-atom maxstep clipping caps largest per-atom displacement to maxstep.
    clip_stepper = _FIREBandStepper(dt=0.2, maxstep=0.05)
    origin = np.zeros((2, 3), dtype=np.float64)
    large_forces = np.array([[100.0, 0.0, 0.0], [0.0, 50.0, 0.0]], dtype=np.float64)
    clipped_pos = clip_stepper.step(origin, large_forces).reshape(2, 3)
    atom_disps = np.linalg.norm(clipped_pos - origin, axis=1)
    assert float(np.max(atom_disps)) == pytest.approx(0.05)
    assert atom_disps[0] / atom_disps[1] == pytest.approx(2.0)

    # Interior relaxation loop converges a simple harmonic interior image cleanly.
    state = np.array([0.1, -0.05, 0.0], dtype=np.float64)
    converged = run_interior_fire_relaxation(
        _FIREBandStepper(dt=0.2, maxstep=0.1),
        fmax=1e-3,
        max_steps=60,
        interior_forces=lambda: [(-2.0 * state).reshape(1, 3)],
        interior_positions_flat=lambda: state.copy(),
        apply_interior_positions_flat=lambda new_p: state.__setitem__(slice(None), new_p),
    )
    assert converged is True
    assert np.linalg.norm(state) < 1e-3

    # ORCA energy-weighted spring constants.
    assert energy_weighted_spring_constants([0.0], k_u=1.0).size == 0
    springs = energy_weighted_spring_constants([0.0, 0.5, 3.0, 2.0, 1.0], k_u=1.0, k_l=0.2)
    # e_ref = max(0.0, 1.0) = 1.0, e_max = 3.0:
    # pair (0,1): max=0.5 <= 1.0 -> k_l=0.2
    # pair (1,2): max=3.0 == e_max -> k_u=1.0
    # pair (2,3): max=3.0 == e_max -> k_u=1.0
    # pair (3,4): max=2.0 -> alpha=(3-2)/(3-1)=0.5 -> 0.5*1.0 + 0.5*0.2 = 0.6
    assert np.allclose(springs, [0.2, 1.0, 1.0, 0.6])
    default_springs = energy_weighted_spring_constants([0.0, 0.0, 0.0], k_u=2.0)
    assert np.allclose(default_springs, 2.0 * NEB_LOWER_SPRING_RATIO)


def test_mace_compat_error_detection_and_message_formatting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover is_mace_e3nn_error and format_mace_e3nn_conflict_message(hessian=True/False)."""
    assert is_mace_e3nn_error(RuntimeError("AttributeError: '_compiled_main' missing")) is True

    monkeypatch.setattr(mace_compat, "get_e3nn_version", lambda: "0.5.1")
    monkeypatch.setattr(mace_compat, "mace_accepts_installed_e3nn", lambda _v=None: False)
    assert is_mace_e3nn_error(ValueError("too many values to unpack (expected 2)")) is True
    assert is_mace_e3nn_error(RuntimeError("The size of tensor a (3) != tensor size (5)")) is True
    assert is_mace_e3nn_error(RuntimeError("unrelated network timeout")) is False

    msg_default = format_mace_e3nn_conflict_message(RuntimeError("unpack failure"), hessian=False)
    assert MACE_BUILT_E3NN_VERSION in msg_default
    assert "0.5.1" in msg_default
    assert "Use UMA backend instead" in msg_default
    assert "unpack failure" in msg_default

    msg_hessian = format_mace_e3nn_conflict_message(RuntimeError("hessian failure"), hessian=True)
    assert "force_finite_diff_hessian=True" in msg_hessian
    assert "--force-finite-diff-hessian" in msg_hessian
    assert "Use UMA backend instead" not in msg_hessian

    monkeypatch.setattr(mace_compat, "get_e3nn_version", lambda: MACE_BUILT_E3NN_VERSION)
    monkeypatch.setattr(mace_compat, "mace_accepts_installed_e3nn", lambda _v=None: True)
    assert is_mace_e3nn_error(ValueError("too many values to unpack")) is False


def test_split_reaction_smiles_valid_dative_and_invalid_cases() -> None:
    """Verify split_reaction_smiles for A.B>>C, dative '->' bonds, and malformed reactions."""
    assert split_reaction_smiles("CCO") is None
    assert split_reaction_smiles("[NH3]->[BH3]") is None
    assert split_reaction_smiles("  C=C.Br >> CCBr  ") == ("C=C.Br", "CCBr")
    assert split_reaction_smiles("[NH3]->[BH3]>>N#B") == ("[NH3]->[BH3]", "N#B")
    assert split_reaction_smiles("[NH3].[BH3]>>[NH3]->[BH3]") == (
        "[NH3].[BH3]",
        "[NH3]->[BH3]",
    )

    with pytest.raises(ValueError, match="agent/reagent syntax"):
        split_reaction_smiles("A>B>C")

    with pytest.raises(ValueError, match="non-empty reactant and product"):
        split_reaction_smiles("A>>")

    with pytest.raises(ValueError, match="non-empty reactant and product"):
        split_reaction_smiles(">>C")

    with pytest.raises(ValueError, match="exactly one '>>'"):
        split_reaction_smiles("A>>B>>C")

    with pytest.raises(ValueError, match="exactly one '>>'"):
        split_reaction_smiles("A>B>>C")


def test_base_potential_and_auxiliary_calculators_reset_on_electronic_state_change() -> None:
    """Reset wrapped ASE _calc and SO3LR/UMA auxiliary calculators when (charge, mult) changes."""
    from famex.potentials.so3lr_potential import SO3LRPotential
    from famex.potentials.uma_potential import UMAPotential

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    pot = _DummyBasePotential()
    e_neutral = pot.get_potential_energy(h2)
    assert pot._calc is not None
    assert pot._calc.reset_calls == 0

    # Mutate electronic state in-place at identical geometry -> must reset wrapped _calc.
    h2.info["charge"] = 1
    h2.info["spin"] = 2
    e_cation = pot.get_potential_energy(h2)
    assert e_cation - e_neutral == pytest.approx(0.25)
    assert pot._calc.reset_calls == 1

    # Re-evaluating at identical geometry and same (1, 2) state must hit cache without extra reset.
    assert pot.get_potential_energy(h2) == pytest.approx(e_cation)
    assert pot._calc.reset_calls == 1

    # Direct pot.calculate(...) path also resets wrapped _calc when charge/mult flips back.
    h2.info["charge"] = 0
    h2.info["spin"] = 1
    pot.calculate(h2, properties=["energy"])
    assert pot._calc.reset_calls == 2

    # SO3LRPotential._reset_backend_calculators resets primary + periodic + Hessian sub-calculators.
    so3lr = object.__new__(SO3LRPotential)
    so3lr._calc = _ResettableBackendStub()
    so3lr._calc_periodic = _ResettableBackendStub()
    so3lr._hessian_calc = _ResettableBackendStub()
    so3lr._hessian_calc_periodic = _ResettableBackendStub()
    so3lr._reset_backend_calculators()
    for sub in (
        so3lr._calc,
        so3lr._calc_periodic,
        so3lr._hessian_calc,
        so3lr._hessian_calc_periodic,
    ):
        assert sub.reset_calls == 1

    # UMAPotential._reset_backend_calculators resets _calc, _fairchem_calc, and _d3_only_calc.
    uma = object.__new__(UMAPotential)
    uma._calc = _ResettableBackendStub()
    uma._fairchem_calc = _ResettableBackendStub()
    uma._d3_only_calc = _ResettableBackendStub()
    uma._reset_backend_calculators()
    for sub in (uma._calc, uma._fairchem_calc, uma._d3_only_calc):
        assert sub.reset_calls == 1


def test_explorer_default_charge_spin_updates_and_uma_non_omol_inferred_spin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate Explorer.default_charge/spin updates and ignore inferred spin for UMA non-omol."""
    from famex.core.explorer import Explorer

    monkeypatch.setitem(calculator_registry._registry, "dummy_bp", _DummyBasePotential)
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    exp = Explorer(h2, backend="dummy_bp", device="cpu", symmetry=False, verbose=0)
    managed_atoms = exp.atoms_list[0]

    exp._create_and_attach_calculator(managed_atoms)
    e0 = managed_atoms.get_potential_energy()
    assert (managed_atoms.info["charge"], managed_atoms.info["spin"]) == (0, 1)

    # Updating Explorer defaults after default stamping must take effect on subsequent attachment.
    exp.default_charge = 1
    exp.default_spin = 2
    assert managed_atoms.calc is None
    calc2 = exp._create_and_attach_calculator(managed_atoms)
    e1 = managed_atoms.get_potential_energy()
    assert (calc2.default_charge, calc2.default_spin) == (1, 2)
    assert (managed_atoms.info["charge"], managed_atoms.info["spin"]) == (1, 2)
    assert e1 - e0 == pytest.approx(0.25)

    # SMILES/PubChem inferred spin (spin=1, spin_inferred=True) must yield to UMA non-omol spin=0.
    smiles_like = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    smiles_like.info.update({"charge": 0, "spin": 1, "spin_inferred": True})
    uma_omat_mgr = CalculatorManager(
        backend="uma",
        device="cpu",
        default_charge=0,
        default_spin=0,
        task_name="omat",
        verbose=0,
    )
    import famex.core.calculator_manager as cm_mod

    monkeypatch.setattr(
        cm_mod,
        "create_calculator",
        lambda **_kw: _DummyBasePotential(default_charge=0, default_spin=0),
    )
    uma_omat_mgr.create_and_attach_calculator(smiles_like)
    assert smiles_like.info["charge"] == 0
    assert smiles_like.info["spin"] == 0


def test_streaming_http_enforces_max_bytes_without_buffering_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stream chunks in O(1) RAM without populating _content and abort on max_bytes overflow."""
    import requests

    from famex.core.exceptions import DownloadError
    from famex.io import http as http_mod

    monkeypatch.setattr(
        http_mod,
        "validate_https_public_url",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        http_mod,
        "_validate_http_url",
        lambda *_a, **_kw: None,
    )

    def _build_streaming_response(chunks: list[bytes]) -> tuple[requests.Response, list[bool]]:
        closed = [False]
        resp = requests.Response()
        resp.status_code = 200
        resp.headers["Content-Type"] = "application/octet-stream"

        def _iter_content(chunk_size: int = 65536):
            _ = chunk_size
            yield from chunks

        def _close() -> None:
            closed[0] = True

        resp.iter_content = _iter_content  # type: ignore[method-assign]
        resp.close = _close  # type: ignore[method-assign]
        return resp, closed

    class _FakeSession:
        def __init__(self, resp: requests.Response) -> None:
            self.resp = resp
            self.last_stream_arg: bool | None = None
            self.session_closed = False

        def get(self, _url: str, **kwargs: Any) -> requests.Response:
            self.last_stream_arg = kwargs.get("stream")
            return self.resp

        def close(self) -> None:
            self.session_closed = True

    ok_resp, ok_closed = _build_streaming_response([b"abcd", b"efgh"])
    ok_session = _FakeSession(ok_resp)
    monkeypatch.setattr(http_mod, "create_session", lambda **_kw: ok_session)

    streamed = http_mod.get_https_with_redirects(
        "https://models.example.org/weights.pt",
        max_bytes=16,
        context_label="unit-test-weights",
        stream=True,
    )
    assert ok_session.last_stream_arg is True
    # Session must stay open until caller finishes consuming chunks and closes response.
    assert ok_session.session_closed is False
    assert streamed._content is False
    collected = b"".join(streamed.iter_content(chunk_size=4))
    assert collected == b"abcdefgh"
    assert streamed._content is False
    streamed.close()
    assert ok_closed[0] is True
    assert ok_session.session_closed is True

    over_resp, over_closed = _build_streaming_response([b"12345", b"67890"])
    over_session = _FakeSession(over_resp)
    monkeypatch.setattr(http_mod, "create_session", lambda **_kw: over_session)
    capped = http_mod.get_https_with_redirects(
        "https://models.example.org/oversized.pt",
        max_bytes=8,
        context_label="unit-test-oversized",
        stream=True,
    )
    it = capped.iter_content(chunk_size=4)
    assert next(it) == b"12345"
    with pytest.raises(DownloadError, match="exceeds maximum allowed size"):
        next(it)
    assert over_closed[0] is True


def test_multithreaded_suppress_ml_warnings_and_nested_tblite_suppression() -> None:
    """Keep sys.stderr valid across out-of-order threads and support nested tblite suppression."""
    import io
    import sys
    import threading

    from famex.potentials.tblite_potential import suppress_tblite_output
    from famex.utils.ml_warnings import suppress_ml_warnings

    real_stderr = io.StringIO()
    saved_stderr = sys.stderr
    t1_entered = threading.Event()
    t2_entered = threading.Event()
    t1_can_exit = threading.Event()
    t2_can_exit = threading.Event()
    errors: list[BaseException] = []

    def _worker_one() -> None:
        try:
            with suppress_ml_warnings() as cap1:
                assert sys.stderr.writable() is True
                assert isinstance(sys.stderr.encoding, str)
                with pytest.raises(io.UnsupportedOperation):
                    sys.stderr.fileno()
                t1_entered.set()
                t2_entered.wait(timeout=5.0)
                sys.stderr.write("NumExpr defaulting to 8 threads\n")
                sys.stderr.write("legitimate warning from worker 1\n")
                t1_can_exit.wait(timeout=5.0)
            assert any("legitimate warning from worker 1" in msg for msg in cap1)
        except BaseException as exc:
            errors.append(exc)

    def _worker_two() -> None:
        try:
            t1_entered.wait(timeout=5.0)
            with suppress_ml_warnings() as cap2:
                t2_entered.set()
                # Thread 1 exits BEFORE Thread 2 (out-of-order exit!).
                t1_can_exit.set()
                t2_can_exit.wait(timeout=5.0)
                sys.stderr.write("cuequivariance unavailable\n")
                sys.stderr.write("legitimate warning from worker 2\n")
            assert any("legitimate warning from worker 2" in msg for msg in cap2)
        except BaseException as exc:
            errors.append(exc)

    try:
        sys.stderr = real_stderr
        t1 = threading.Thread(target=_worker_one)
        t2 = threading.Thread(target=_worker_two)
        t1.start()
        t2.start()
        t2_entered.wait(timeout=5.0)
        t1.join(timeout=5.0)
        # While t2 is still active after t1 exited, sys.stderr must still be the active filter.
        assert sys.stderr is not real_stderr
        t2_can_exit.set()
        t2.join(timeout=5.0)
        assert not errors, f"Worker thread errors: {errors!r}"
        assert sys.stderr is real_stderr
        rendered = real_stderr.getvalue()
        assert "NumExpr defaulting to" not in rendered
        assert "cuequivariance" not in rendered
        assert "legitimate warning from worker 1" in rendered
        assert "legitimate warning from worker 2" in rendered
    finally:
        sys.stderr = saved_stderr

    # Nested suppress_tblite_output() on the same thread must not deadlock or corrupt depth.
    with suppress_tblite_output(), suppress_tblite_output():
        pass


def test_validate_output_path_rejects_symlinked_parent_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject writing output files through a symlinked immediate parent directory."""
    from famex.utils.path_security import PathSecurityError, validate_output_path

    work_dir = tmp_path / "work"
    outside_dir = tmp_path / "outside"
    work_dir.mkdir()
    outside_dir.mkdir()
    symlink_dir = work_dir / "linked_out"
    symlink_dir.symlink_to(outside_dir, target_is_directory=True)

    # Absolute path through symlinked parent directory.
    with pytest.raises(PathSecurityError, match="symlinked directory"):
        validate_output_path(symlink_dir / "result.xyz")

    # Relative path inside work_dir through symlinked parent directory.
    monkeypatch.chdir(work_dir)
    with pytest.raises(PathSecurityError, match="symlinked directory"):
        validate_output_path(Path("linked_out/result.xyz"))

    safe_dir = work_dir / "real_subdir"
    safe_dir.mkdir()
    assert validate_output_path(Path("real_subdir/result.xyz")) == Path("real_subdir/result.xyz")


def test_torchsim_falls_back_to_serial_when_system_extras_map_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back cleanly to serial_calculate_batch when older torch-sim lacks system_extras_map."""
    from famex.potentials import torchsim_batch

    class _LegacyTorchSimIO:
        @staticmethod
        def atoms_to_state(atoms_list: list[Atoms], device: Any = None, dtype: Any = None) -> Any:
            _ = (atoms_list, device, dtype)
            raise AssertionError("atoms_to_state must not be called without system_extras_map")

    fake_ts = SimpleNamespace(io=_LegacyTorchSimIO())
    monkeypatch.setattr(torchsim_batch, "try_import_torch_sim", lambda: fake_ts)
    monkeypatch.setattr(torchsim_batch, "torch_sim_available", lambda: True)
    monkeypatch.setattr(torchsim_batch, "packed_forward_fits", lambda *_a, **_kw: True)

    pot = _DummyBasePotential()
    fake_model = SimpleNamespace(device="cpu", dtype=None)
    pot.get_torchsim_model = lambda: fake_model  # type: ignore[attr-defined]

    neutral = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    cation = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    cation.info.update({"charge": 1, "spin": 2})

    batch_out = torchsim_batch.calculate_batch_via_torchsim(
        pot,
        [neutral, cation],
        properties=["energy", "forces"],
    )
    assert len(batch_out) == 2
    assert batch_out[1]["energy"] - batch_out[0]["energy"] == pytest.approx(0.25)
    assert pot.observed_charge_spin == [(0, 1), (1, 2)]

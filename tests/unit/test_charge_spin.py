"""Unit tests for famex.core.charge_spin precedence, parity, reconciliation, and UMA task defaults."""

from __future__ import annotations

import pytest
from ase import Atoms

from famex.backends.registry import calculator_registry, create_calculator
from famex.core.calculator_manager import CalculatorManager
from famex.core.charge_spin import (
    apply_charge_spin_override,
    copy_atoms_preserving_charge_spin,
    effective_uma_default_spin,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
    normalize_uma_task_name,
    reconcile_electronic_states,
    resolve_charge_and_spin,
    resolve_spin_alias_kwargs,
    set_explicit_charge_spin,
    validate_atoms_info_charge_spin,
    validate_electron_spin_parity,
)
from famex.io.geometry import Geometry
from tests.helpers import h2_atoms


class TestExtractChargeSpin:
    @pytest.mark.parametrize(
        (
            "comment",
            "charge_attr",
            "mult_attr",
            "info_dict",
            "default_charge",
            "default_spin",
            "expected",
        ),
        [
            ("charge=1 spin=3", None, None, {}, 0, 1, (1, 3)),
            ("charge=2", None, None, {}, 0, 1, (2, 1)),
            (None, 2, 3, {}, 0, 1, (2, 3)),
            (None, None, None, {"charge": 3, "spin": 4}, 0, 1, (3, 4)),
            ("charge=5 spin=6", 10, 20, {}, 0, 1, (10, 20)),
            ("charge=5 spin=6", None, None, {"charge": 3, "spin": 4}, 0, 1, (3, 4)),
            (None, 7, 8, {"charge": 9, "spin": 10}, 0, 1, (7, 8)),
            ("charge=invalid", 11, 12, {}, 0, 1, (11, 12)),
            (None, None, None, {}, 99, 88, (99, 88)),
        ],
        ids=[
            "full_comment",
            "partial_comment",
            "attributes",
            "info_dict",
            "attr_beats_comment",
            "info_beats_comment",
            "attr_priority",
            "invalid_comment",
            "defaults",
        ],
    )
    def test_extract_charge_spin_precedence(
        self,
        water_molecule: Atoms,
        comment: str | None,
        charge_attr: int | None,
        mult_attr: int | None,
        info_dict: dict[str, int],
        default_charge: int,
        default_spin: int,
        expected: tuple[int, int],
    ) -> None:
        atoms = water_molecule.copy()
        if comment:
            atoms.info = {"comment": comment}
        if charge_attr is not None:
            atoms.charge = charge_attr
        if mult_attr is not None:
            atoms.mult = mult_attr
        if info_dict:
            atoms.info.update(info_dict)

        assert (
            extract_charge_spin_from_atoms(
                atoms, default_charge=default_charge, default_spin=default_spin
            )
            == expected
        )

    def test_extract_edge_cases_and_comment_presence(self, water_molecule: Atoms) -> None:
        atoms = water_molecule.copy()
        atoms.charge = "invalid"
        atoms.mult = None
        assert extract_charge_spin_from_atoms(atoms, default_charge=0, default_spin=1) == (0, 1)

        none_info = water_molecule.copy()
        none_info.info = None
        assert extract_charge_spin_from_atoms(none_info, default_charge=50, default_spin=51) == (
            50,
            51,
        )

        commented = water_molecule.copy()
        commented.info = {"comment": "charge=-1 spin=2"}
        assert extract_charge_spin_from_atoms(commented, return_presence=True) == (
            -1,
            2,
            True,
            True,
        )

        partial = water_molecule.copy()
        partial.info = {"comment": "charge=3"}
        assert extract_charge_spin_from_atoms(partial, return_presence=True) == (3, 1, True, False)


def test_charge_spin_precedence_overrides_stale_xyz_comment() -> None:
    """Resolve (0, 2) over stale info['comment'] = 'charge=-1 spin=1' on Geometry and Atoms."""
    raw_for_geom = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    raw_for_geom.info["comment"] = "charge=-1 spin=1"
    geom = Geometry(ase_atoms=raw_for_geom)
    assert (geom.charge, geom.mult) == (-1, 1)

    geom.charge = 0
    geom.mult = 2
    assert extract_charge_spin_from_atoms(geom) == (0, 2)

    mgr = CalculatorManager(backend="mock", device="cpu", verbose=0)
    mgr.create_and_attach_calculator(geom)
    assert (geom.info["charge"], geom.info["spin"]) == (0, 2)

    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    atoms.info["comment"] = "charge=-1 spin=1"
    atoms.info["charge"] = 0
    atoms.info["spin"] = 2
    assert extract_charge_spin_from_atoms(atoms) == (0, 2)

    mgr.create_and_attach_calculator(atoms)
    assert (atoms.info["charge"], atoms.info["spin"]) == (0, 2)


def test_charge_spin_no_inference_and_strict_parity(
    h2_equilibrium_molecule: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never infer charge from initial_charges or spin from parity; raise on mismatch or alias conflict."""
    from famex.potentials.base_potential import BasePotential

    class _MinPot(BasePotential):
        def _load_calculator(self) -> None:
            return None

    h2 = h2_equilibrium_molecule.copy()
    h2.set_initial_charges([0.0, 0.0])
    assert extract_charge_spin_from_atoms(h2, default_charge=1, default_spin=2) == (1, 2)
    h2.set_initial_charges([1.0, 0.0])
    assert extract_charge_spin_from_atoms(h2, default_charge=0, default_spin=1) == (0, 1)

    h2._mult_explicit = True  # type: ignore[attr-defined]
    ensure_atoms_charge_spin(h2, charge=0, spin=0, overwrite=True)
    assert h2.info["spin"] == 0
    assert h2._mult_explicit is False

    assert resolve_charge_and_spin(h2, default_charge=0, default_spin=0, allow_zero_spin=True) == (
        0,
        0,
    )
    assert resolve_charge_and_spin(explicit_charge=0, explicit_spin=0, allow_zero_spin=True) == (
        0,
        0,
    )
    with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
        resolve_charge_and_spin(h2, default_charge=0, default_spin=1, allow_zero_spin=False)

    rad = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="incompatible with spin multiplicity 1"):
        resolve_charge_and_spin(rad, default_charge=0, default_spin=1, allow_zero_spin=False)
    assert resolve_charge_and_spin(
        rad, default_charge=0, default_spin=2, allow_zero_spin=False
    ) == (0, 2)

    with pytest.raises(ValueError, match="Invalid spin"):
        resolve_spin_alias_kwargs({"spin": True})

    bad_bool = h2_equilibrium_molecule.copy()
    bad_bool.info["mult"] = True
    with pytest.raises(ValueError, match="Invalid mult"):
        validate_atoms_info_charge_spin(bad_bool)

    monkeypatch.setitem(calculator_registry._registry, "min_cs_bp", _MinPot)
    create_calculator("min_cs_bp", device="cpu", mult=1, use_cache=True)
    with pytest.raises(ValueError, match="Conflicting spin values"):
        create_calculator("min_cs_bp", device="cpu", mult=1, spin=3, use_cache=True)


def test_validate_electron_spin_parity_edge_cases() -> None:
    """Validate negative electron counts, impossible high multiplicities, and 0-electron H+."""
    h_atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    validate_electron_spin_parity(h_atom, charge=1, spin=1)
    with pytest.raises(ValueError, match="exceeds total electron count"):
        validate_electron_spin_parity(h_atom, charge=1, spin=2)
    with pytest.raises(ValueError, match="exceeds total electron count"):
        validate_electron_spin_parity(h_atom, charge=1, spin=3)
    with pytest.raises(ValueError, match="negative electron count"):
        validate_electron_spin_parity(h_atom, charge=2, spin=1)
    with pytest.raises(ValueError, match="exceeds total electron count"):
        validate_electron_spin_parity(h_atom, charge=0, spin=4)

    assert resolve_charge_and_spin(
        h_atom, explicit_charge=0, explicit_spin=0, allow_zero_spin=True
    ) == (0, 0)
    with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
        resolve_charge_and_spin(h_atom, explicit_charge=0, explicit_spin=0, allow_zero_spin=False)


def test_uma_task_name_reconcile_and_apply_override() -> None:
    """Verify UMA task normalization, reconciliation validation, and charge/spin override."""
    assert normalize_uma_task_name(None) == "omol"
    assert normalize_uma_task_name("  OMAT ") == "omat"
    assert effective_uma_default_spin("omol", 1) == 1
    assert effective_uma_default_spin("omat", 1) == 0
    assert effective_uma_default_spin("omat", 2) == 2

    a1, a2 = h2_atoms(), h2_atoms(1.10)
    set_explicit_charge_spin(a1, charge=1, spin=2)
    assert reconcile_electronic_states([a1, a2]) == (1, 2, True, True)

    set_explicit_charge_spin(a2, charge=-1, spin=2)
    with pytest.raises(ValueError, match="charge"):
        reconcile_electronic_states([a1, a2])

    bad_info = h2_atoms()
    bad_info.info = {"charge": "not-an-int"}
    with pytest.raises(ValueError, match="Invalid charge"):
        reconcile_electronic_states([bad_info, a1])

    conflict_alias = h2_atoms()
    conflict_alias.info = {"spin": 1, "mult": 3}
    with pytest.raises(ValueError, match="Conflicting spin values"):
        reconcile_electronic_states([conflict_alias, a1])

    # apply_charge_spin_override: fill absent, preserve existing unless overwrite=True, no-op on None
    target = h2_atoms()
    apply_charge_spin_override(target)
    assert target.info == {}
    apply_charge_spin_override(target, charge=1, spin=2)
    assert (target.info["charge"], target.info["spin"]) == (1, 2)
    apply_charge_spin_override(
        target, charge=-1, spin=4, overwrite_charge=False, overwrite_spin=False
    )
    assert (target.info["charge"], target.info["spin"]) == (1, 2)
    apply_charge_spin_override(
        target, charge=-1, spin=4, overwrite_charge=True, overwrite_spin=True
    )
    assert (target.info["charge"], target.info["spin"]) == (-1, 4)

    # Regression: omitting charge (None) with overwrite_charge=True must not stamp charge=0.
    spin_only = h2_atoms()
    spin_only.info["spin"] = 3
    apply_charge_spin_override(
        spin_only, charge=None, spin=2, overwrite_charge=True, overwrite_spin=False
    )
    assert spin_only.info == {"spin": 3}


def test_calculator_manager_charge_spin_validation_and_warnings(
    h2_molecule: Atoms, caplog: pytest.LogCaptureFixture
) -> None:
    """Validate atoms.info errors aren't masked and warn on non-singlet default_spin fallback."""
    mgr = CalculatorManager(
        backend="mock", device="cpu", default_charge=0, default_spin=3, verbose=0
    )
    bad_charge = h2_molecule.copy()
    bad_charge.info = {"charge": "invalid", "spin": 2}
    with pytest.raises(ValueError, match="Invalid charge value"):
        mgr.create_and_attach_calculator(bad_charge)

    bad_spin = h2_molecule.copy()
    bad_spin.info = {"charge": 1, "spin": "invalid"}
    with pytest.raises(ValueError, match="Invalid spin value"):
        mgr.create_and_attach_calculator(bad_spin)

    with caplog.at_level("WARNING", logger="famex.core.calculator_manager"):
        mgr.create_and_attach_calculator(h2_atoms())
    assert any("spin=3" in rec.message for rec in caplog.records)

    # Regression: explicit non-zero charge with omitted standard singlet spin must not emit WARNING.
    caplog.clear()
    mgr_std = CalculatorManager(
        backend="mock", device="cpu", default_charge=0, default_spin=1, verbose=0
    )
    heh_plus = Atoms("HeH", positions=[[0.0, 0.0, 0.0], [0.77, 0.0, 0.0]])
    heh_plus.info["charge"] = 1
    with caplog.at_level("WARNING", logger="famex.core.calculator_manager"):
        mgr_std.create_and_attach_calculator(heh_plus)
    assert not caplog.records

    # Regression: user-set mult alias overrides FAMEX-stamped default spin without conflict.
    h2_stamped = h2_atoms()
    mgr_std.create_and_attach_calculator(h2_stamped)
    h2_stamped.info["mult"] = 3
    assert resolve_charge_and_spin(h2_stamped) == (0, 3)

    # Regression: ensure_atoms_charge_spin(..., overwrite=False) preserves mult alias & validates it.
    h2_alias = h2_atoms()
    h2_alias.info = {"mult": 3}
    ensure_atoms_charge_spin(h2_alias, charge=0, spin=1, overwrite=False)
    assert h2_alias.info["spin"] == 3
    assert "mult" not in h2_alias.info

    h2_bad_alias = h2_atoms()
    h2_bad_alias.info = {"mult": "garbage"}
    with pytest.raises(ValueError, match="Invalid mult value"):
        ensure_atoms_charge_spin(h2_bad_alias, charge=0, spin=1, overwrite=False)

    # Regression: negative spin rejected by parity check; mult alias overrides FAMEX-stamped spin.
    with pytest.raises(ValueError, match="Spin multiplicity must be >= 0"):
        validate_electron_spin_parity(Atoms("H2"), charge=0, spin=-2)
    h2_stamped_override = h2_atoms()
    mgr_std.create_and_attach_calculator(h2_stamped_override)
    h2_stamped_override.info["mult"] = 3
    ensure_atoms_charge_spin(h2_stamped_override, charge=0, spin=1, overwrite=False)
    assert h2_stamped_override.info["spin"] == 3
    assert "mult" not in h2_stamped_override.info

    # Regression: DEBUG log on standard defaults (structure 0) must not suppress WARNING on
    # non-standard defaults (structure 1).
    caplog.clear()
    mgr_mixed = CalculatorManager(
        backend="mock", device="cpu", default_charge=0, default_spin=3, verbose=0
    )
    s0 = h2_atoms()
    s0.info["spin"] = 1  # only charge defaults to standard 0 -> DEBUG
    s1 = h2_atoms()
    s1.info["charge"] = 0  # only spin defaults to non-standard 3 -> WARNING
    with caplog.at_level("DEBUG", logger="famex.core.calculator_manager"):
        mgr_mixed.create_and_attach_calculator(s0)
        assert any(r.levelname == "DEBUG" and "charge=0" in r.message for r in caplog.records)
        assert not any(r.levelname == "WARNING" for r in caplog.records)
        mgr_mixed.create_and_attach_calculator(s1)
    assert any(r.levelname == "WARNING" and "spin=3" in r.message for r in caplog.records)


def test_copy_atoms_preserving_charge_spin() -> None:
    """Preserve explicit charge/mult attrs, info independence, calc flag, and Geometry subclass."""
    from famex.potentials.mock_potential import MockCalculator

    calc = MockCalculator()
    plain = h2_atoms()
    plain.charge = 1  # type: ignore[attr-defined]
    plain.mult = 2  # type: ignore[attr-defined]
    plain._charge_explicit = True  # type: ignore[attr-defined]
    plain._mult_explicit = True  # type: ignore[attr-defined]
    plain.info["tag"] = "orig"
    plain.calc = calc

    copied = copy_atoms_preserving_charge_spin(plain)
    assert type(copied) is Atoms
    assert copied.calc is None
    assert copied.charge == 1  # type: ignore[attr-defined]
    assert copied.mult == 2  # type: ignore[attr-defined]
    assert copied._charge_explicit is True  # type: ignore[attr-defined]
    assert copied._mult_explicit is True  # type: ignore[attr-defined]
    assert copied.info is not plain.info
    copied.info["tag"] = "mutated"
    assert plain.info["tag"] == "orig"

    copied_with_calc = copy_atoms_preserving_charge_spin(plain, copy_calc=True)
    assert type(copied_with_calc) is Atoms
    assert copied_with_calc.calc is calc
    assert copied_with_calc.charge == 1  # type: ignore[attr-defined]
    assert copied_with_calc.mult == 2  # type: ignore[attr-defined]

    geom = Geometry(ase_atoms=h2_atoms())
    geom.charge = -1
    geom.mult = 3
    geom.info["marker"] = "geom_orig"
    geom.calc = calc

    geom_copy = copy_atoms_preserving_charge_spin(geom)
    assert isinstance(geom_copy, Geometry)
    assert geom_copy.calc is None
    assert geom_copy.charge == -1
    assert geom_copy.mult == 3
    assert geom_copy._charge_explicit is True
    assert geom_copy._mult_explicit is True
    assert geom_copy.info is not geom.info
    geom_copy.info["marker"] = "geom_mutated"
    assert geom.info["marker"] == "geom_orig"

    geom_copy_calc = copy_atoms_preserving_charge_spin(geom, copy_calc=True)
    assert isinstance(geom_copy_calc, Geometry)
    assert geom_copy_calc.calc is calc
    assert geom_copy_calc.charge == -1
    assert geom_copy_calc.mult == 3

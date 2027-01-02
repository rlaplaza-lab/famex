"""Charge and spin extraction utilities for FAMEX Explorer."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, NamedTuple, overload

import numpy as np
from ase import Atoms

from famex.backends.constants import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY, DEFAULT_UMA_TASK
from famex.io.xyz_io import parse_xyz_comment
from famex.utils.validation import optional_int, require_int

DEFAULT_STAMPED_CHARGE_KEY = "_famex_default_charge_val"
DEFAULT_STAMPED_SPIN_KEY = "_famex_default_spin_val"
SPIN_ALIAS_KEYS: tuple[str, ...] = ("spin", "mult", "multiplicity")


class _FieldSpec(NamedTuple):
    info_key: str
    attr_name: str
    explicit_flag: str
    stamped_key: str
    alt_keys: tuple[str, ...]
    min_attr_val: int | None


_FIELD_SPECS: tuple[_FieldSpec, ...] = (
    _FieldSpec("charge", "charge", "_charge_explicit", DEFAULT_STAMPED_CHARGE_KEY, (), None),
    _FieldSpec("spin", "mult", "_mult_explicit", DEFAULT_STAMPED_SPIN_KEY, SPIN_ALIAS_KEYS[1:], 1),
)


def _resolve_spin_aliases(
    items: Iterable[tuple[str, Any]],
    *,
    context: str = "",
) -> int | None:
    suffix = f" in {context}" if context else ""
    first: tuple[str, int] | None = None
    for key, val in items:
        if val is None:
            continue
        parsed = optional_int(val)
        if parsed is None:
            raise ValueError(f"Invalid {key} value{suffix}: {val!r}")
        if first is None:
            first = (key, parsed)
        elif parsed != first[1]:
            raise ValueError(
                f"Conflicting spin values{suffix}: {first[0]}={first[1]}, {key}={parsed}"
            )
    return first[1] if first is not None else None


def resolve_spin_alias_kwargs(
    kwargs: dict[str, Any],
    *,
    existing_mult: int | None = None,
) -> int | None:
    """Resolve mutually consistent ``mult``/``spin``/``multiplicity`` keyword aliases."""
    return _resolve_spin_aliases(
        (("mult", existing_mult), *((k, kwargs.get(k)) for k in SPIN_ALIAS_KEYS))
    )


def normalize_uma_task_name(task_name: str | None) -> str:
    """Normalize a UMA task name, defaulting empty/blank inputs to ``DEFAULT_UMA_TASK``."""
    return (task_name or "").strip().lower() or DEFAULT_UMA_TASK


def effective_uma_default_spin(task_name: str | None, default_spin: int) -> int:
    """Return effective default spin for UMA tasks (non-``omol`` heads default ``1 -> 0``)."""
    if (
        normalize_uma_task_name(task_name) == DEFAULT_UMA_TASK
        or default_spin != DEFAULT_MULTIPLICITY
    ):
        return default_spin
    return 0


def validate_electron_spin_parity(atoms: Atoms, charge: int, spin: int) -> None:
    """Raise ``ValueError`` when ``(charge, spin)`` violates molecular electron parity."""
    if spin < 0:
        raise ValueError(f"Spin multiplicity must be >= 0, got {spin}")
    if spin == 0 or len(atoms) == 0:
        return
    numbers = atoms.get_atomic_numbers()
    if bool(np.any(numbers <= 0)):
        return
    n_electrons = int(np.sum(numbers)) - int(charge)
    unpaired = int(spin) - 1
    if n_electrons < 0:
        raise ValueError(f"Charge {charge} leaves a negative electron count ({n_electrons})")
    if n_electrons < unpaired:
        raise ValueError(
            f"Spin multiplicity {spin} ({unpaired} unpaired electrons) exceeds total "
            f"electron count ({n_electrons}) at charge {charge}"
        )
    if (n_electrons - unpaired) % 2 != 0:
        expected_parity = "even (2, 4, ...)" if n_electrons % 2 == 1 else "odd (1, 3, ...)"
        raise ValueError(
            f"Charge {charge} gives {n_electrons} electrons, which is incompatible with "
            f"spin multiplicity {spin} (expected {expected_parity} multiplicity)"
        )


def _read_info_field(
    info: dict[str, Any],
    spec: _FieldSpec,
    *,
    strict: bool = True,
    ignore_stamped: bool = False,
) -> int | None:
    """Read (and optionally validate) a charge/spin field from ``atoms.info``."""
    raw_primary = info.get(spec.info_key)
    parsed_primary = optional_int(raw_primary) if raw_primary is not None else None
    if strict and raw_primary is not None and parsed_primary is None:
        raise ValueError(f"Invalid {spec.info_key} value in atoms.info: {raw_primary!r}")
    stamped = info.get(spec.stamped_key)
    primary_is_stamped = (
        stamped is not None and parsed_primary is not None and parsed_primary == stamped
    )
    if spec.alt_keys:
        keys = spec.alt_keys if primary_is_stamped else (spec.info_key, *spec.alt_keys)
        if strict:
            val = _resolve_spin_aliases(((k, info.get(k)) for k in keys), context="atoms.info")
        else:
            val = next((p for k in keys if (p := optional_int(info.get(k))) is not None), None)
        if val is not None:
            return val
    return None if (ignore_stamped and primary_is_stamped) else parsed_primary


def validate_atoms_info_charge_spin(
    atoms: Atoms,
    *,
    check_charge: bool = True,
    check_spin: bool = True,
) -> None:
    """Raise ``ValueError`` if ``atoms.info`` carries invalid or conflicting charge/spin values."""
    info = getattr(atoms, "info", None)
    if not isinstance(info, dict):
        return
    for spec, enabled in zip(_FIELD_SPECS, (check_charge, check_spin), strict=True):
        if enabled:
            _read_info_field(info, spec, strict=True)


@overload
def extract_charge_spin_from_atoms(
    atoms: Atoms,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    *,
    return_presence: Literal[False] = False,
    include_comment: bool = True,
    strict: bool = True,
) -> tuple[int, int]: ...


@overload
def extract_charge_spin_from_atoms(
    atoms: Atoms,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    *,
    return_presence: Literal[True],
    include_comment: bool = True,
    strict: bool = True,
) -> tuple[int, int, bool, bool]: ...


def extract_charge_spin_from_atoms(
    atoms: Atoms,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    *,
    return_presence: bool = False,
    include_comment: bool = True,
    strict: bool = True,
) -> tuple[int, int] | tuple[int, int, bool, bool]:
    """Extract charge/spin. Precedence: explicit attrs -> info -> XYZ comment -> defaults."""
    info = getattr(atoms, "info", None)
    info_dict = info if isinstance(info, dict) else None
    comment_meta = (
        parse_xyz_comment(comment)
        if include_comment
        and info_dict is not None
        and isinstance(comment := info_dict.get("comment", ""), str)
        and comment
        else {}
    )
    vals: list[int | None] = []
    for spec in _FIELD_SPECS:
        info_val = (
            _read_info_field(info_dict, spec, strict=strict, ignore_stamped=True)
            if info_dict is not None
            else None
        )
        cur = (
            optional_int(getattr(atoms, spec.attr_name))
            if hasattr(atoms, spec.attr_name) and getattr(atoms, spec.explicit_flag, True)
            else None
        )
        if cur is None:
            cur = info_val
        if cur is None and spec.info_key in comment_meta:
            cur = optional_int(comment_meta[spec.info_key])
        vals.append(cur)

    resolved_charge = default_charge if vals[0] is None else vals[0]
    resolved_spin = default_spin if vals[1] is None else vals[1]
    if return_presence:
        return resolved_charge, resolved_spin, vals[0] is not None, vals[1] is not None
    return resolved_charge, resolved_spin


@overload
def resolve_charge_and_spin(
    atoms: Atoms | None = None,
    *,
    explicit_charge: Any = None,
    explicit_spin: Any = None,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    allow_zero_spin: bool = False,
    task_label: str | None = None,
    return_presence: Literal[False] = False,
) -> tuple[int, int]: ...


@overload
def resolve_charge_and_spin(
    atoms: Atoms | None = None,
    *,
    explicit_charge: Any = None,
    explicit_spin: Any = None,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    allow_zero_spin: bool = False,
    task_label: str | None = None,
    return_presence: Literal[True],
) -> tuple[int, int, bool, bool]: ...


def resolve_charge_and_spin(
    atoms: Atoms | None = None,
    *,
    explicit_charge: Any = None,
    explicit_spin: Any = None,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    allow_zero_spin: bool = False,
    task_label: str | None = None,
    return_presence: bool = False,
) -> tuple[int, int] | tuple[int, int, bool, bool]:
    """Resolve ``(charge, spin)`` from explicit settings, ``atoms``, and neutral-singlet defaults."""
    if atoms is not None:
        atoms_charge, atoms_spin, c_pres, s_pres = extract_charge_spin_from_atoms(
            atoms,
            default_charge=default_charge,
            default_spin=default_spin,
            return_presence=True,
        )
    else:
        atoms_charge, atoms_spin, c_pres, s_pres = default_charge, default_spin, False, False

    parsed_charge = optional_int(explicit_charge) if explicit_charge is not None else None
    if explicit_charge is not None and parsed_charge is None:
        raise ValueError(f"Invalid charge value: {explicit_charge!r}")
    parsed_spin = optional_int(explicit_spin) if explicit_spin is not None else None
    if explicit_spin is not None and parsed_spin is None:
        raise ValueError(f"Invalid spin multiplicity value: {explicit_spin!r}")

    resolved_charge = parsed_charge if parsed_charge is not None else atoms_charge
    resolved_spin = parsed_spin if parsed_spin is not None else atoms_spin

    min_spin = 0 if allow_zero_spin else 1
    if resolved_spin < min_spin:
        if task_label is not None:
            raise ValueError(f"Invalid spin multiplicity {resolved_spin} for task {task_label!r}")
        raise ValueError(f"Spin multiplicity must be >= {min_spin}, got {resolved_spin}")
    if atoms is not None and resolved_spin >= 1:
        validate_electron_spin_parity(atoms, resolved_charge, resolved_spin)

    if return_presence:
        return resolved_charge, resolved_spin, c_pres, s_pres
    return resolved_charge, resolved_spin


def _write_field(
    atoms: Atoms,
    spec: _FieldSpec,
    value: int,
    *,
    write_attr: bool,
    write_info: bool,
) -> None:
    has_explicit = hasattr(atoms, spec.explicit_flag)
    wrote_attr, must_write_info = False, write_info
    if write_attr and (has_explicit or hasattr(atoms, spec.attr_name)):
        if not has_explicit or spec.min_attr_val is None or value >= spec.min_attr_val:
            try:
                setattr(atoms, spec.attr_name, value)
                wrote_attr = True
            except AttributeError:
                pass
        else:
            must_write_info = True
            setattr(atoms, spec.explicit_flag, False)
            wrote_attr = True
    if must_write_info or not wrote_attr or not has_explicit or type(atoms) is Atoms:
        atoms.info[spec.info_key] = value
        for alt in spec.alt_keys:
            atoms.info.pop(alt, None)


def apply_charge_spin_override(
    atoms: Atoms,
    *,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
) -> None:
    """Apply optional charge/spin defaults or explicit overrides to ``atoms``."""
    if charge is None and spin is None:
        return
    _, _, c_pres, s_pres = extract_charge_spin_from_atoms(atoms, return_presence=True)
    new_c = (
        require_int("charge", charge)
        if charge is not None and (overwrite_charge or not c_pres)
        else None
    )
    new_s = (
        require_int("spin", spin) if spin is not None and (overwrite_spin or not s_pres) else None
    )
    if new_c is not None or new_s is not None:
        set_explicit_charge_spin(atoms, charge=new_c, spin=new_s)


def copy_atoms_preserving_charge_spin(atoms: Atoms, *, copy_calc: bool = False) -> Atoms:
    """Copy ``atoms`` while preserving plain-``Atoms`` charge/mult attributes."""
    copied: Atoms = atoms.copy()
    if copy_calc and atoms.calc is not None:
        copied.calc = atoms.calc
    own_dict = getattr(atoms, "__dict__", {})
    copied_dict = getattr(copied, "__dict__", {})
    for spec in _FIELD_SPECS:
        for attr in (spec.attr_name, spec.explicit_flag):
            if attr in own_dict and attr not in copied_dict:
                setattr(copied, attr, getattr(atoms, attr))
    return copied


def set_explicit_charge_spin(
    atoms: Atoms,
    *,
    charge: int | None = None,
    spin: int | None = None,
) -> None:
    """Attach explicit integer ``charge`` and/or ``spin`` without stamping omitted fields."""
    if charge is None and spin is None:
        return
    if getattr(atoms, "info", None) is None:
        atoms.info = {}
    for spec, raw in zip(_FIELD_SPECS, (charge, spin), strict=True):
        if raw is None:
            continue
        atoms.info.pop(spec.stamped_key, None)
        _write_field(
            atoms, spec, require_int(spec.info_key, raw), write_attr=True, write_info=False
        )


def sync_atoms_charge_spin(
    atoms: Atoms,
    charge: int,
    spin: int,
    *,
    charge_present: bool,
    spin_present: bool,
    force_charge: bool = False,
    force_spin: bool = False,
) -> None:
    """Synchronize resolved ``(charge, spin)`` onto ``atoms.info`` and track default stamps."""
    if getattr(atoms, "info", None) is None:
        atoms.info = {}
    info: dict[str, Any] = atoms.info
    for spec, raw_val, present, forced in zip(
        _FIELD_SPECS,
        (charge, spin),
        (charge_present, spin_present),
        (force_charge, force_spin),
        strict=True,
    ):
        val = require_int(spec.info_key, raw_val)
        stamped_key = spec.stamped_key
        explicit = forced or present
        wrote_default = False
        if explicit or stamped_key in info:
            _write_field(atoms, spec, val, write_attr=explicit, write_info=True)
            wrote_default = not explicit
        else:
            existing = _read_info_field(info, spec, strict=True)
            if existing is None:
                _write_field(atoms, spec, val, write_attr=False, write_info=True)
                wrote_default = True
            else:
                info[spec.info_key] = existing
                for alt in spec.alt_keys:
                    info.pop(alt, None)
        if explicit:
            info.pop(stamped_key, None)
        elif wrote_default:
            info[stamped_key] = val


def reconcile_electronic_states(
    atoms_list: Sequence[Atoms],
    labels: Sequence[str] | None = None,
) -> tuple[int | None, int | None, bool, bool]:
    """Validate & reconcile explicit ``(charge, spin)`` across multiple structures."""
    names = (
        list(labels) if labels is not None else [f"structure {i}" for i in range(len(atoms_list))]
    )
    refs: list[tuple[str, int] | None] = [None, None]
    meta = (("explicit charges", "charge"), ("explicit spin multiplicities", "spin"))
    for name, atoms in zip(names, atoms_list, strict=True):
        charge, spin, c_pres, s_pres = extract_charge_spin_from_atoms(atoms, return_presence=True)
        for idx, (val, present) in enumerate(((charge, c_pres), (spin, s_pres))):
            if not present:
                continue
            ref = refs[idx]
            if ref is None:
                refs[idx] = (name, val)
            elif val != ref[1]:
                raise ValueError(
                    f"Inconsistent {meta[idx][0]} across input structures: "
                    f"{ref[0]} has {meta[idx][1]}={ref[1]}, {name} has {meta[idx][1]}={val}"
                )
    return (
        refs[0][1] if refs[0] is not None else None,
        refs[1][1] if refs[1] is not None else None,
        refs[0] is not None,
        refs[1] is not None,
    )

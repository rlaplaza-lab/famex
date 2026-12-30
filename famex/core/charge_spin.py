"""Charge and spin extraction utilities for FAMEX Explorer."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, overload

import numpy as np
from ase import Atoms

from famex.backends.constants import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY, DEFAULT_UMA_TASK
from famex.io.xyz_io import parse_xyz_comment
from famex.utils.validation import optional_int, require_int

DEFAULT_STAMPED_CHARGE_KEY = "_famex_default_charge_val"
DEFAULT_STAMPED_SPIN_KEY = "_famex_default_spin_val"

# Field tuples: info_key, attr_name, explicit_flag, stamped_key, alt_keys, min_attr_val
_FIELD_SPECS: tuple[tuple[str, str, str, str, tuple[str, ...], int | None], ...] = (
    ("charge", "charge", "_charge_explicit", DEFAULT_STAMPED_CHARGE_KEY, (), None),
    ("spin", "mult", "_mult_explicit", DEFAULT_STAMPED_SPIN_KEY, ("mult", "multiplicity"), 1),
)


def resolve_spin_aliases(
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
    return resolve_spin_aliases(
        (("mult", existing_mult), *((k, kwargs.get(k)) for k in ("mult", "spin", "multiplicity")))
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
    """Raise ``ValueError`` when ``(charge, spin)`` violates molecular electron parity.

    ``spin == 0`` is permitted (FairChem UMA materials/catalysis task heads),
    and structures containing dummy/unknown atomic numbers (``Z <= 0``) are skipped.
    """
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
    spec: tuple[str, str, str, str, tuple[str, ...], int | None],
) -> int | None:
    """Validate and read a charge/spin field from ``atoms.info`` with alias/stamped-default handling."""
    info_key, _, _, stamped_key, alt_keys, _ = spec
    raw_primary = info.get(info_key)
    if alt_keys:
        stamped = info.get(stamped_key)
        parsed_primary = optional_int(raw_primary) if raw_primary is not None else None
        primary_is_stamped = (
            stamped is not None and parsed_primary is not None and parsed_primary == stamped
        )
        keys = alt_keys if primary_is_stamped else (info_key, *alt_keys)
        existing = resolve_spin_aliases(((k, info.get(k)) for k in keys), context="atoms.info")
        return parsed_primary if existing is None and primary_is_stamped else existing
    if raw_primary is None:
        return None
    existing = optional_int(raw_primary)
    if existing is None:
        raise ValueError(f"Invalid {info_key} value in atoms.info: {raw_primary!r}")
    return existing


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
            _read_info_field(info, spec)


def _read_charge_spin_sources(
    atoms: Atoms,
    *,
    include_comment: bool = True,
) -> tuple[int | None, int | None, bool, bool]:
    """Read explicit charge/spin values from attrs, ``atoms.info``, and XYZ comment."""
    info = getattr(atoms, "info", None)
    info_dict = info if isinstance(info, dict) else None
    comment_meta: dict[str, Any] = {}
    if include_comment and info_dict is not None:
        comment = info_dict.get("comment", "")
        if isinstance(comment, str) and comment:
            comment_meta = parse_xyz_comment(comment)

    vals: list[int | None] = []
    pres: list[bool] = []
    for info_key, attr_name, explicit_flag, stamped_key, alt_keys, _ in _FIELD_SPECS:
        cur: int | None = None
        if hasattr(atoms, attr_name) and getattr(atoms, explicit_flag, True):
            cur = optional_int(getattr(atoms, attr_name))
        if cur is None and info_dict is not None:
            stamped = info_dict.get(stamped_key)
            if info_key in info_dict:
                parsed = optional_int(info_dict.get(info_key))
                if parsed is not None and (stamped is None or parsed != stamped):
                    cur = parsed
            if cur is None:
                for alt in alt_keys:
                    if (
                        alt in info_dict
                        and (parsed := optional_int(info_dict.get(alt))) is not None
                    ):
                        cur = parsed
                        break
        if cur is None and info_key in comment_meta:
            cur = optional_int(comment_meta[info_key])
        vals.append(cur)
        pres.append(cur is not None)
    return vals[0], vals[1], pres[0], pres[1]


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
    """Extract charge/spin. Precedence: explicit attrs -> info -> XYZ comment -> defaults.

    When ``strict=True`` (default), validates ``atoms.info`` charge/spin values and
    alias consistency before reading.
    """
    if strict:
        validate_atoms_info_charge_spin(atoms)
    charge, spin, charge_present, spin_present = _read_charge_spin_sources(
        atoms, include_comment=include_comment
    )
    resolved_charge = default_charge if charge is None else charge
    resolved_spin = default_spin if spin is None else spin
    if return_presence:
        return resolved_charge, resolved_spin, charge_present, spin_present
    return resolved_charge, resolved_spin


def validate_resolved_spin_and_parity(
    atoms: Atoms | None,
    charge: int,
    spin: int,
    *,
    allow_zero_spin: bool = False,
    task_label: str | None = None,
) -> None:
    """Validate minimum spin multiplicity and molecular electron/spin parity."""
    min_spin = 0 if allow_zero_spin else 1
    if spin < min_spin:
        if task_label is not None:
            raise ValueError(f"Invalid spin multiplicity {spin} for task {task_label!r}")
        raise ValueError(f"Spin multiplicity must be >= {min_spin}, got {spin}")
    if atoms is not None and spin >= 1:
        validate_electron_spin_parity(atoms, charge, spin)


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

    validate_resolved_spin_and_parity(
        atoms,
        resolved_charge,
        resolved_spin,
        allow_zero_spin=allow_zero_spin,
        task_label=task_label,
    )
    if return_presence:
        return resolved_charge, resolved_spin, c_pres, s_pres
    return resolved_charge, resolved_spin


def _write_field(
    atoms: Atoms,
    spec: tuple[str, str, str, str, tuple[str, ...], int | None],
    value: int,
    *,
    write_attr: bool,
    write_info: bool,
) -> None:
    info_key, attr_name, explicit_flag, _, alt_keys, min_attr_val = spec
    has_explicit = hasattr(atoms, explicit_flag)
    wrote_attr = False
    must_write_info = write_info
    if write_attr and (has_explicit or hasattr(atoms, attr_name)):
        if not has_explicit or min_attr_val is None or value >= min_attr_val:
            try:
                setattr(atoms, attr_name, value)
                wrote_attr = True
            except AttributeError:
                pass
        else:
            must_write_info = True
            setattr(atoms, explicit_flag, False)
            wrote_attr = True
    # Only Geometry keeps atoms.info synced via its property setters; plain Atoms needs info synced.
    if must_write_info or not wrote_attr or not has_explicit or type(atoms) is Atoms:
        atoms.info[info_key] = value
        for alt in alt_keys:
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
    _ext_c, _ext_s, c_pres, s_pres = extract_charge_spin_from_atoms(atoms, return_presence=True)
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


def copy_atoms_preserving_charge_spin(
    atoms: Atoms,
    *,
    copy_calc: bool = False,
) -> Atoms:
    """Copy ``atoms`` while preserving plain-``Atoms`` charge/mult attributes."""
    copied: Atoms = atoms.copy()
    if copy_calc and atoms.calc is not None:
        copied.calc = atoms.calc
    own_dict = getattr(atoms, "__dict__", {})
    copied_dict = getattr(copied, "__dict__", {})
    for spec in _FIELD_SPECS:
        for attr in (spec[1], spec[2]):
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
        atoms.info.pop(spec[3], None)
        _write_field(atoms, spec, require_int(spec[0], raw), write_attr=True, write_info=False)


def ensure_atoms_charge_spin(
    atoms: Atoms,
    charge: int = DEFAULT_CHARGE,
    spin: int = DEFAULT_MULTIPLICITY,
    *,
    overwrite: bool = False,
    overwrite_charge: bool | None = None,
    overwrite_spin: bool | None = None,
    write_attr_charge: bool | None = None,
    write_attr_spin: bool | None = None,
) -> None:
    """Ensure integer charge/spin on ``atoms.info``; raise on invalid values."""
    if getattr(atoms, "info", None) is None:
        atoms.info = {}
    info: dict[str, Any] = atoms.info
    flags = (
        overwrite if overwrite_charge is None else overwrite_charge,
        overwrite if overwrite_spin is None else overwrite_spin,
    )
    attr_flags = (
        flags[0] if write_attr_charge is None else write_attr_charge,
        flags[1] if write_attr_spin is None else write_attr_spin,
    )
    for spec, val, should_overwrite, should_write_attr in zip(
        _FIELD_SPECS, (charge, spin), flags, attr_flags, strict=True
    ):
        info_key, _, _, _, alt_keys, _ = spec
        if should_overwrite:
            _write_field(atoms, spec, int(val), write_attr=should_write_attr, write_info=True)
            continue
        existing = _read_info_field(info, spec)
        if existing is None:
            _write_field(atoms, spec, int(val), write_attr=should_write_attr, write_info=True)
        else:
            info[info_key] = existing
            for alt in alt_keys:
                info.pop(alt, None)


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
    info = getattr(atoms, "info", None)
    has_stamped = (
        isinstance(info, dict) and DEFAULT_STAMPED_CHARGE_KEY in info,
        isinstance(info, dict) and DEFAULT_STAMPED_SPIN_KEY in info,
    )
    ensure_atoms_charge_spin(
        atoms,
        charge,
        spin,
        overwrite_charge=force_charge or charge_present or has_stamped[0],
        overwrite_spin=force_spin or spin_present or has_stamped[1],
        write_attr_charge=force_charge or charge_present,
        write_attr_spin=force_spin or spin_present,
    )
    for spec, val, present, forced in zip(
        _FIELD_SPECS,
        (charge, spin),
        (charge_present, spin_present),
        (force_charge, force_spin),
        strict=True,
    ):
        if not present and not forced:
            atoms.info[spec[3]] = int(val)
        else:
            atoms.info.pop(spec[3], None)


def reconcile_electronic_states(
    atoms_list: Sequence[Atoms],
    labels: Sequence[str] | None = None,
) -> tuple[int | None, int | None, bool, bool]:
    """Validate & reconcile explicit ``(charge, spin)`` across multiple structures."""
    names = (
        list(labels) if labels is not None else [f"structure {i}" for i in range(len(atoms_list))]
    )
    refs: list[tuple[str, int] | None] = [None, None]
    field_meta = (
        ("explicit charges", "charge"),
        ("explicit spin multiplicities", "spin"),
    )

    for name, atoms in zip(names, atoms_list, strict=True):
        charge, spin, charge_present, spin_present = extract_charge_spin_from_atoms(
            atoms, return_presence=True
        )
        for idx, (val, present) in enumerate(((charge, charge_present), (spin, spin_present))):
            if not present:
                continue
            ref = refs[idx]
            if ref is None:
                refs[idx] = (name, val)
            elif val != ref[1]:
                label_desc, key_name = field_meta[idx]
                raise ValueError(
                    f"Inconsistent {label_desc} across input structures: "
                    f"{ref[0]} has {key_name}={ref[1]}, {name} has {key_name}={val}"
                )

    return (
        refs[0][1] if refs[0] is not None else None,
        refs[1][1] if refs[1] is not None else None,
        refs[0] is not None,
        refs[1] is not None,
    )

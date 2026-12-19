"""Charge and spin extraction utilities for FAMEX Explorer."""

from __future__ import annotations

from typing import Any, Literal, overload

import numpy as np
from ase import Atoms

from famex.io.xyz_io import parse_xyz_comment
from famex.utils.hessian_ops import optional_int

DEFAULT_CHARGE: int = 0
DEFAULT_MULTIPLICITY: int = 1
DEFAULT_STAMPED_CHARGE_KEY = "_famex_default_charge_val"
DEFAULT_STAMPED_SPIN_KEY = "_famex_default_spin_val"


def effective_uma_default_spin(task_name: str | None, default_spin: int) -> int:
    """Return effective default spin for UMA tasks (non-``omol`` heads default ``1 -> 0``)."""
    from famex.backends.constants import DEFAULT_UMA_TASK

    normalized_task = (task_name or DEFAULT_UMA_TASK).strip().lower()
    if normalized_task == DEFAULT_UMA_TASK or default_spin != DEFAULT_MULTIPLICITY:
        return default_spin
    return 0


def multiplicity_from_electron_count(n_electrons: int) -> int:
    """Odd electron count → 2, else 1."""
    return 2 if int(n_electrons) % 2 else 1


def check_electron_spin_parity(atoms: Atoms, charge: int, spin: int) -> str | None:
    """Return a diagnostic message if ``(charge, spin)`` violates molecular electron parity.

    ``spin == 0`` is permitted (used by FairChem UMA materials/catalysis task heads),
    and structures containing dummy/unknown atomic numbers (``Z <= 0``) are skipped.
    """
    if spin <= 0 or len(atoms) == 0:
        return None
    numbers = [int(z) for z in atoms.get_atomic_numbers()]
    if any(z <= 0 for z in numbers):
        return None
    n_electrons = sum(numbers) - int(charge)
    unpaired = int(spin) - 1
    if n_electrons < 0:
        return f"Charge {charge} leaves a negative electron count ({n_electrons})"
    if n_electrons < unpaired:
        return (
            f"Spin multiplicity {spin} ({unpaired} unpaired electrons) exceeds total "
            f"electron count ({n_electrons}) at charge {charge}"
        )
    if (n_electrons - unpaired) % 2 != 0:
        expected_parity = "even (2, 4, ...)" if n_electrons % 2 == 1 else "odd (1, 3, ...)"
        return (
            f"Charge {charge} gives {n_electrons} electrons, which is incompatible with "
            f"spin multiplicity {spin} (expected {expected_parity} multiplicity)"
        )
    return None


def _apply_source(
    current: int | None,
    present: bool,
    raw: Any,
    *,
    prefer_existing: bool,
) -> tuple[int | None, bool]:
    parsed = optional_int(raw)
    if parsed is None:
        return current, present
    if prefer_existing and current is not None:
        return current, True
    return parsed, True


def _read_charge_spin_sources(
    atoms: Atoms,
    *,
    include_comment: bool = True,
    ignore_inferred_spin: bool = False,
) -> tuple[int | None, int | None, bool, bool]:
    """Values and presence flags from explicit attrs, ``atoms.info``, XYZ comment, then charges."""
    charge: int | None = None
    spin: int | None = None
    charge_present = False
    spin_present = False

    info = getattr(atoms, "info", None)
    spin_is_inferred = isinstance(info, dict) and info.get("spin_inferred") is True

    if hasattr(atoms, "charge") and getattr(atoms, "_charge_explicit", True):
        charge, charge_present = _apply_source(
            charge, charge_present, atoms.charge, prefer_existing=False
        )
    if (
        hasattr(atoms, "mult")
        and getattr(atoms, "_mult_explicit", True)
        and not (ignore_inferred_spin and spin_is_inferred)
    ):
        spin, spin_present = _apply_source(spin, spin_present, atoms.mult, prefer_existing=False)

    if isinstance(info, dict):
        stamped_charge = info.get(DEFAULT_STAMPED_CHARGE_KEY)
        if "charge" in info and (
            stamped_charge is None or optional_int(info.get("charge")) != stamped_charge
        ):
            charge, charge_present = _apply_source(
                charge, charge_present, info.get("charge"), prefer_existing=True
            )
        stamped_spin = info.get(DEFAULT_STAMPED_SPIN_KEY)
        if (
            "spin" in info
            and not (ignore_inferred_spin and spin_is_inferred)
            and (stamped_spin is None or optional_int(info.get("spin")) != stamped_spin)
        ):
            spin, spin_present = _apply_source(
                spin, spin_present, info.get("spin"), prefer_existing=True
            )
        if not (ignore_inferred_spin and spin_is_inferred):
            for alt_key in ("mult", "multiplicity"):
                if not spin_present and alt_key in info:
                    spin, spin_present = _apply_source(
                        spin, spin_present, info.get(alt_key), prefer_existing=True
                    )

    if include_comment and isinstance(info, dict):
        comment = info.get("comment", "")
        if isinstance(comment, str) and comment:
            metadata = parse_xyz_comment(comment)
            if "charge" in metadata:
                charge, charge_present = _apply_source(
                    charge, charge_present, metadata["charge"], prefer_existing=True
                )
            if "spin" in metadata:
                spin, spin_present = _apply_source(
                    spin, spin_present, metadata["spin"], prefer_existing=True
                )

    if not charge_present and hasattr(atoms, "has") and atoms.has("initial_charges"):
        try:
            total_initial_charge = float(np.sum(atoms.get_initial_charges()))
        except (TypeError, ValueError):
            total_initial_charge = 0.0
        if np.isfinite(total_initial_charge):
            rounded_charge = round(total_initial_charge)
            if rounded_charge != 0:
                charge = rounded_charge
                charge_present = True

    return charge, spin, charge_present, spin_present


@overload
def extract_charge_spin_from_atoms(
    atoms: Atoms,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    *,
    return_presence: Literal[False] = False,
    include_comment: bool = True,
    ignore_inferred_spin: bool = False,
) -> tuple[int, int]: ...


@overload
def extract_charge_spin_from_atoms(
    atoms: Atoms,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    *,
    return_presence: Literal[True],
    include_comment: bool = True,
    ignore_inferred_spin: bool = False,
) -> tuple[int, int, bool, bool]: ...


def extract_charge_spin_from_atoms(
    atoms: Atoms,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    *,
    return_presence: bool = False,
    include_comment: bool = True,
    ignore_inferred_spin: bool = False,
) -> tuple[int, int] | tuple[int, int, bool, bool]:
    """Extract charge/spin. Precedence: explicit attrs → info → XYZ comment → initial_charges."""
    charge, spin, charge_present, spin_present = _read_charge_spin_sources(
        atoms,
        include_comment=include_comment,
        ignore_inferred_spin=ignore_inferred_spin,
    )
    if charge is None:
        charge = default_charge
    if spin is None:
        spin = default_spin
    if return_presence:
        return charge, spin, charge_present, spin_present
    return charge, spin


def resolve_charge_and_spin(
    atoms: Atoms | None = None,
    *,
    explicit_charge: Any = None,
    explicit_spin: Any = None,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
    allow_zero_spin: bool = False,
    coerce_zero_spin_to_one: bool = True,
    task_label: str | None = None,
    ignore_inferred_spin: bool = False,
) -> tuple[int, int]:
    """Resolve ``(charge, spin)`` from explicit calculator settings, ``atoms``, and defaults."""
    if atoms is not None:
        atoms_charge, atoms_spin, _c_pres, s_pres = extract_charge_spin_from_atoms(
            atoms,
            default_charge=default_charge,
            default_spin=default_spin,
            return_presence=True,
            ignore_inferred_spin=ignore_inferred_spin,
        )
        if not s_pres:
            atoms_spin = default_spin
    else:
        atoms_charge, atoms_spin = default_charge, default_spin

    parsed_charge = optional_int(explicit_charge) if explicit_charge is not None else None
    if explicit_charge is not None and parsed_charge is None:
        raise ValueError(f"Invalid charge value: {explicit_charge!r}")
    parsed_spin = optional_int(explicit_spin) if explicit_spin is not None else None
    if explicit_spin is not None and parsed_spin is None:
        raise ValueError(f"Invalid spin multiplicity value: {explicit_spin!r}")

    resolved_charge = parsed_charge if parsed_charge is not None else atoms_charge
    resolved_spin = parsed_spin if parsed_spin is not None else atoms_spin

    if coerce_zero_spin_to_one and resolved_spin == 0:
        resolved_spin = DEFAULT_MULTIPLICITY
    min_spin = 0 if allow_zero_spin else 1
    if resolved_spin < min_spin:
        if task_label is not None:
            raise ValueError(f"Invalid spin multiplicity {resolved_spin} for task {task_label!r}")
        raise ValueError(f"Spin multiplicity must be >= 1, got {resolved_spin}")
    return resolved_charge, resolved_spin


def ensure_atoms_charge_spin(
    atoms: Atoms,
    charge: int = DEFAULT_CHARGE,
    spin: int = DEFAULT_MULTIPLICITY,
    *,
    overwrite: bool = False,
    overwrite_charge: bool | None = None,
    overwrite_spin: bool | None = None,
) -> None:
    """Ensure integer charge/spin on ``atoms.info``; raise on invalid values."""
    if getattr(atoms, "info", None) is None:
        atoms.info = {}
    info: dict[str, Any] = atoms.info

    should_overwrite_charge = overwrite if overwrite_charge is None else overwrite_charge
    should_overwrite_spin = overwrite if overwrite_spin is None else overwrite_spin

    if should_overwrite_charge or "charge" not in info or info.get("charge") is None:
        info["charge"] = int(charge)
    else:
        parsed = optional_int(info.get("charge"))
        if parsed is None:
            raise ValueError(f"Invalid charge value in atoms.info: {info.get('charge')!r}")
        info["charge"] = parsed

    if should_overwrite_spin or "spin" not in info or info.get("spin") is None:
        info["spin"] = int(spin)
    else:
        parsed = optional_int(info.get("spin"))
        if parsed is None:
            raise ValueError(f"Invalid spin value in atoms.info: {info.get('spin')!r}")
        info["spin"] = parsed


def sync_atoms_charge_spin(
    atoms: Atoms,
    charge: int,
    spin: int,
    *,
    charge_present: bool,
    spin_present: bool,
    force_charge: bool = False,
    force_spin: bool = False,
    ignore_inferred_spin: bool = False,
) -> None:
    """Synchronize resolved ``(charge, spin)`` onto ``atoms.info`` and track default stamps."""
    info = getattr(atoms, "info", None)
    has_stamped_c = isinstance(info, dict) and DEFAULT_STAMPED_CHARGE_KEY in info
    has_stamped_s = isinstance(info, dict) and DEFAULT_STAMPED_SPIN_KEY in info
    has_inferred_s = (
        ignore_inferred_spin and isinstance(info, dict) and info.get("spin_inferred") is True
    )
    ensure_atoms_charge_spin(
        atoms,
        charge,
        spin,
        overwrite_charge=force_charge or charge_present or has_stamped_c,
        overwrite_spin=force_spin or spin_present or has_stamped_s or has_inferred_s,
    )
    if not charge_present and not force_charge:
        atoms.info[DEFAULT_STAMPED_CHARGE_KEY] = int(charge)
    else:
        atoms.info.pop(DEFAULT_STAMPED_CHARGE_KEY, None)
    if not spin_present and not force_spin:
        atoms.info[DEFAULT_STAMPED_SPIN_KEY] = int(spin)
    else:
        atoms.info.pop(DEFAULT_STAMPED_SPIN_KEY, None)

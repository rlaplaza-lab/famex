"""Constraint management for FAMEX Explorer."""

from __future__ import annotations

import contextlib
import math
import weakref
from collections import Counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixConstraint

from famex.constraints.constraints import (
    CONSTRAINT_TARGET_EQ_TOL,
    MANAGED_CONSTRAINT_ATTR,
    MANAGED_CONSTRAINT_TOKEN_ATTR,
    clone_constraint,
    order_constraints_soft_first,
    parse_constraints,
)

# Match CONSTRAINT_TARGET_EQ_TOL precision for constraint signatures.
_SIG_FLOAT_DECIMALS = round(-math.log10(CONSTRAINT_TARGET_EQ_TOL))
_MISSING = object()
_TAG_ATTRS = (MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR)


def _snapshot_managed_tags(constraints: list[Any]) -> list[tuple[Any, tuple[Any, Any]]]:
    return [
        (c, (getattr(c, _TAG_ATTRS[0], _MISSING), getattr(c, _TAG_ATTRS[1], _MISSING)))
        for c in constraints
    ]


def _restore_managed_tags(snapshot: list[tuple[Any, tuple[Any, Any]]]) -> None:
    for c, vals in snapshot:
        for attr, val in zip(_TAG_ATTRS, vals, strict=True):
            with contextlib.suppress(AttributeError, TypeError):
                delattr(c, attr) if val is _MISSING else setattr(c, attr, val)


def _clone_constraint_spec(
    spec: str | list[Any],
) -> str | list[Any]:
    if not isinstance(spec, list):
        return spec
    seen: set[int] = set()
    cloned: list[Any] = []
    for item in spec:
        if hasattr(item, "adjust_positions"):
            item_id = id(item)
            if item_id in seen:
                continue
            seen.add(item_id)
            cloned.append(clone_constraint(item, preserve_managed_tags=False))
        else:
            cloned.append(item)
    return cloned


def _freeze_signature_value(value: Any) -> Any:
    if value is None or isinstance(value, str | bytes):
        return value
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        fval = float(value)
        return repr(fval) if not np.isfinite(fval) else round(fval, _SIG_FLOAT_DECIMALS)
    if isinstance(value, np.ndarray):
        return tuple(_freeze_signature_value(x) for x in value.ravel().tolist())
    if isinstance(value, list | tuple):
        return tuple(_freeze_signature_value(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_signature_value(v)) for k, v in value.items()))
    raise TypeError(f"Unfreezable constraint value: {type(value).__name__}")


def _constraint_signature(constraint: Any) -> tuple[Any, ...] | None:
    """Return a hashable structural signature for ASE constraints surviving ``atoms.copy()``."""
    todict_fn = getattr(constraint, "todict", None)
    if not callable(todict_fn):
        return None
    try:
        raw = todict_fn()
        if not isinstance(raw, dict) or "name" not in raw:
            return None
        return (type(constraint), _freeze_signature_value(raw))
    except (NotImplementedError, AttributeError, TypeError, ValueError, KeyError):
        return None


def is_managed_constraint(constraint: Any) -> bool:
    return getattr(constraint, MANAGED_CONSTRAINT_ATTR, False) is True


def _tag_managed(constraint: Any, token: tuple[Any, ...] | None) -> None:
    with contextlib.suppress(AttributeError):
        setattr(constraint, MANAGED_CONSTRAINT_ATTR, True)
        setattr(constraint, MANAGED_CONSTRAINT_TOKEN_ATTR, token)


class ConstraintManager:
    """Manages constraint parsing and application for Explorer."""

    def __init__(
        self,
        constraints_spec: str | list[str] | list[FixConstraint] | None = None,
    ) -> None:
        self._spec_generation = 0
        self._cached_spec_token: tuple[Any, ...] | None = None
        self._constraints_spec: str | list[str] | list[FixConstraint] | None = None
        self.constraints_spec = constraints_spec
        # Per-Atoms applied managed-constraint state keyed by id(atoms) with a weakref
        # guard/finalizer (ase.Atoms defines __eq__ without __hash__): maps id(atoms) to
        # ``(atoms_ref, spec_token, sig_counts, expected_count)``.
        self._expected_count_by_token: dict[tuple[Any, ...], int] = {}
        self._applied_by_atoms: dict[
            int, tuple[weakref.ref[Atoms], tuple[Any, ...], Counter[tuple[Any, ...]], int]
        ] = {}

    def _get_applied(
        self, atoms: Atoms
    ) -> tuple[tuple[Any, ...], Counter[tuple[Any, ...]], int] | None:
        entry = self._applied_by_atoms.get(id(atoms))
        if entry is None:
            return None
        ref, token, sigs, count = entry
        if ref() is not atoms:
            return None
        return token, sigs, count

    def _set_applied(
        self,
        atoms: Atoms,
        token: tuple[Any, ...],
        sigs: Counter[tuple[Any, ...]],
        count: int,
    ) -> None:
        atom_id = id(atoms)

        def _cleanup(_ref: weakref.ref[Atoms]) -> None:
            existing = self._applied_by_atoms.get(atom_id)
            if existing is not None and existing[0] is _ref:
                self._applied_by_atoms.pop(atom_id, None)

        self._applied_by_atoms[atom_id] = (weakref.ref(atoms, _cleanup), token, sigs, count)

    def _pop_applied(self, atoms: Atoms) -> None:
        entry = self._applied_by_atoms.get(id(atoms))
        if entry is not None and entry[0]() is atoms:
            self._applied_by_atoms.pop(id(atoms), None)

    @property
    def constraints_spec(self) -> str | list[str] | list[FixConstraint] | None:
        return self._constraints_spec

    @constraints_spec.setter
    def constraints_spec(self, value: str | list[str] | list[FixConstraint] | None) -> None:
        self._constraints_spec = None if value is None else _clone_constraint_spec(value)
        self._spec_generation += 1
        self._cached_spec_token = None

    def reset_history(self) -> None:
        """Clear remembered per-structure managed constraint records."""
        self._applied_by_atoms.clear()

    def set_spec_for_atoms(
        self,
        spec: str | list[str] | list[FixConstraint] | None,
        atoms_list: list[Atoms],
    ) -> None:
        """Atomically update ``constraints_spec`` and apply it to ``atoms_list`` with rollback."""
        prev_spec, prev_gen = self._constraints_spec, self._spec_generation
        prev_constraints = [list(a.constraints) for a in atoms_list]
        prev_tags = [_snapshot_managed_tags(cs) for cs in prev_constraints]
        prev_applied = [self._get_applied(a) for a in atoms_list]
        self.constraints_spec = spec
        try:
            for atoms in atoms_list:
                self.apply_constraints(atoms)
        except BaseException:
            self._constraints_spec = prev_spec
            self._spec_generation = prev_gen
            self._cached_spec_token = None
            for atoms, prev, tag_snap, applied in zip(
                atoms_list, prev_constraints, prev_tags, prev_applied, strict=True
            ):
                _restore_managed_tags(tag_snap)
                atoms.set_constraint(prev)
                if applied is None:
                    self._pop_applied(atoms)
                else:
                    self._set_applied(atoms, applied[0], applied[1], applied[2])
            raise

    def _spec_token(self) -> tuple[Any, ...]:
        if self._cached_spec_token is not None:
            return self._cached_spec_token
        spec = self._constraints_spec
        if isinstance(spec, str):
            token: tuple[Any, ...] = (id(self), "str", spec)
        elif isinstance(spec, list):
            items = tuple(
                ("str", item)
                if isinstance(item, str)
                else (
                    ("sig", sig)
                    if (sig := _constraint_signature(item)) is not None
                    else ("gen", self._spec_generation, idx)
                )
                for idx, item in enumerate(spec)
            )
            token = (id(self), "list", items)
        else:
            token = (id(self), "other", self._spec_generation)
        self._cached_spec_token = token
        return token

    def _rehydrate_copied_managed_tags(
        self, atoms: Atoms, existing: list[Any], active_token: tuple[Any, ...] | None
    ) -> None:
        """Re-tag managed constraints on ``atoms`` that lost custom attributes (e.g. dict2constraint).

        Only consults the currently active managed-constraint record for this exact ``atoms``
        instance, so user-owned constraints on fresh or previously cleared structures are never
        mistaken for managed constraints.
        """
        recorded = self._get_applied(atoms)
        if recorded is None:
            return
        recorded_token, recorded_sigs, _ = recorded
        remaining = Counter(recorded_sigs)
        for constraint in existing:
            if (
                is_managed_constraint(constraint)
                and (sig := _constraint_signature(constraint))
                and remaining.get(sig, 0) > 0
            ):
                remaining[sig] -= 1
        if not +remaining:
            return
        target_token = recorded_token if active_token == recorded_token else None
        for constraint in reversed(existing):
            if is_managed_constraint(constraint) or not (sig := _constraint_signature(constraint)):
                continue
            if remaining.get(sig, 0) > 0:
                remaining[sig] -= 1
                _tag_managed(constraint, target_token)

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply Explorer-managed constraints idempotently while preserving initial references."""
        existing = list(atoms.constraints)
        existing_tags = _snapshot_managed_tags(existing)
        if self.constraints_spec is None:
            self._rehydrate_copied_managed_tags(atoms, existing, None)
            self._pop_applied(atoms)
            if any(is_managed_constraint(c) for c in existing):
                user_only = [c for c in existing if not is_managed_constraint(c)]
                atoms.set_constraint(user_only)
                return user_only
            return existing

        spec_token = self._spec_token()
        recorded = self._get_applied(atoms)
        expected_count = (
            recorded[2]
            if recorded is not None and recorded[0] == spec_token
            else self._expected_count_by_token.get(spec_token)
        )

        def _matches_active() -> bool:
            managed = [c for c in existing if is_managed_constraint(c)]
            return (
                bool(managed)
                and (expected_count is None or len(managed) == expected_count)
                and all(
                    getattr(c, MANAGED_CONSTRAINT_TOKEN_ATTR, None) == spec_token for c in managed
                )
            )

        if _matches_active():
            return existing
        self._rehydrate_copied_managed_tags(atoms, existing, spec_token)
        if _matches_active():
            return existing
        if not any(is_managed_constraint(c) for c in existing) and (
            self.constraints_spec == []
            or (isinstance(self.constraints_spec, str) and not self.constraints_spec.strip())
        ):
            self._pop_applied(atoms)
            return existing

        user_constraints = [c for c in existing if not is_managed_constraint(c)]
        atoms.set_constraint([])
        try:
            managed_new = parse_constraints(
                _clone_constraint_spec(self.constraints_spec), atoms, verbose=0
            )
        except BaseException:
            _restore_managed_tags(existing_tags)
            atoms.set_constraint(existing)
            raise
        token_counts: Counter[tuple[Any, ...]] = Counter()
        for constraint in managed_new:
            _tag_managed(constraint, spec_token)
            if (sig := _constraint_signature(constraint)) is not None:
                token_counts[sig] += 1
        if managed_new:
            self._expected_count_by_token[spec_token] = len(managed_new)
            self._set_applied(atoms, spec_token, token_counts, len(managed_new))
        else:
            self._pop_applied(atoms)
        merged = order_constraints_soft_first(user_constraints + managed_new)
        atoms.set_constraint(merged)
        return merged

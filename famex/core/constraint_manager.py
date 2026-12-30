"""Constraint management for FAMEX Explorer."""

from __future__ import annotations

import contextlib
import math
from collections import Counter
from typing import Any, cast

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

# Match CONSTRAINT_TARGET_EQ_TOL precision; 32-entry FIFO bounds history memory.
_SIG_FLOAT_DECIMALS = round(-math.log10(CONSTRAINT_TARGET_EQ_TOL))
_MAX_TOKEN_HISTORY = 32
_MISSING = object()


def _snapshot_managed_tags(constraints: list[Any]) -> list[tuple[Any, Any, Any]]:
    return [
        (
            c,
            getattr(c, MANAGED_CONSTRAINT_ATTR, _MISSING),
            getattr(c, MANAGED_CONSTRAINT_TOKEN_ATTR, _MISSING),
        )
        for c in constraints
    ]


def _restore_managed_tags(snapshot: list[tuple[Any, Any, Any]]) -> None:
    for c, managed_val, token_val in snapshot:
        for attr, val in (
            (MANAGED_CONSTRAINT_ATTR, managed_val),
            (MANAGED_CONSTRAINT_TOKEN_ATTR, token_val),
        ):
            with contextlib.suppress(AttributeError, TypeError):
                if val is _MISSING:
                    delattr(c, attr)
                else:
                    setattr(c, attr, val)


def _clone_constraint_spec(
    spec: str | list[str] | list[FixConstraint],
) -> str | list[str] | list[FixConstraint]:
    if isinstance(spec, list):
        if spec and all(hasattr(c, "adjust_positions") for c in spec):
            seen_ids: set[int] = set()
            cloned: list[FixConstraint] = []
            for item in spec:
                if id(item) in seen_ids:
                    continue
                seen_ids.add(id(item))
                cloned.append(clone_constraint(item, preserve_managed_tags=False))
            return cloned
        return cast("list[str]", list(spec))
    return spec


def _merge_max_counts(
    dst: Counter[tuple[Any, ...]],
    src: Counter[tuple[Any, ...]],
) -> None:
    for sig, cnt in src.items():
        dst[sig] = max(dst[sig], cnt)


def _freeze_signature_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return tuple(_freeze_signature_value(x) for x in value.ravel().tolist())
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        fval = float(value)
        return repr(fval) if not np.isfinite(fval) else round(fval, _SIG_FLOAT_DECIMALS)
    if value is None or isinstance(value, str | bytes):
        return value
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
    except (NotImplementedError, AttributeError, TypeError, ValueError, KeyError):
        return None
    if not isinstance(raw, dict) or "name" not in raw:
        return None
    try:
        return (type(constraint), _freeze_signature_value(raw))
    except TypeError:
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
        self._cached_spec_token: tuple[int, tuple[Any, ...]] | None = None
        self._constraints_spec: str | list[str] | list[FixConstraint] | None = None
        self.constraints_spec = constraints_spec
        self._signatures_by_token: dict[tuple[Any, ...], Counter[tuple[Any, ...]]] = {}
        self._count_by_token: dict[tuple[Any, ...], int] = {}

    @property
    def constraints_spec(self) -> str | list[str] | list[FixConstraint] | None:
        return self._constraints_spec

    @constraints_spec.setter
    def constraints_spec(
        self,
        value: str | list[str] | list[FixConstraint] | None,
    ) -> None:
        self._constraints_spec = None if value is None else _clone_constraint_spec(value)
        self._spec_generation += 1
        self._cached_spec_token = None

    def reset_history(self) -> None:
        """Clear remembered constraint signatures (e.g. when loading a new structure)."""
        self._signatures_by_token.clear()
        self._count_by_token.clear()

    def set_spec_for_atoms(
        self,
        spec: str | list[str] | list[FixConstraint] | None,
        atoms_list: list[Atoms],
    ) -> None:
        """Atomically update ``constraints_spec`` and apply it to ``atoms_list`` with rollback."""
        prev_spec = self._constraints_spec
        prev_generation = self._spec_generation
        prev_constraints = [list(a.constraints) for a in atoms_list]
        prev_tags = [_snapshot_managed_tags(cs) for cs in prev_constraints]
        prev_sigs = {k: v.copy() for k, v in self._signatures_by_token.items()}
        prev_counts = dict(self._count_by_token)
        self.constraints_spec = spec
        try:
            for atoms in atoms_list:
                self.apply_constraints(atoms)
        except Exception:
            self._constraints_spec = prev_spec
            self._spec_generation = prev_generation
            self._cached_spec_token = None
            self._signatures_by_token = prev_sigs
            self._count_by_token = prev_counts
            for atoms, prev, tag_snap in zip(atoms_list, prev_constraints, prev_tags, strict=True):
                _restore_managed_tags(tag_snap)
                atoms.set_constraint(prev)
            raise

    def _spec_token(self) -> tuple[Any, ...]:
        if (
            self._cached_spec_token is not None
            and self._cached_spec_token[0] == self._spec_generation
        ):
            return self._cached_spec_token[1]
        spec = self._constraints_spec
        if isinstance(spec, str):
            token: tuple[Any, ...] = (id(self), "str", spec)
        elif isinstance(spec, list):
            items: list[Any] = []
            for idx, item in enumerate(spec):
                if isinstance(item, str):
                    items.append(("str", item))
                else:
                    sig = _constraint_signature(item)
                    items.append(
                        ("sig", sig) if sig is not None else ("gen", self._spec_generation, idx)
                    )
            token = (id(self), "list", tuple(items))
        else:
            token = (id(self), "other", self._spec_generation)
        self._cached_spec_token = (self._spec_generation, token)
        return token

    def _rehydrate_copied_managed_tags(
        self,
        existing: list[Any],
        active_token: tuple[Any, ...] | None,
    ) -> None:
        """Re-tag constraints copied via ``atoms.copy()`` that lost custom attributes."""
        active_counts: Counter[tuple[Any, ...]] = (
            Counter(self._signatures_by_token.get(active_token, Counter()))
            if active_token is not None
            else Counter()
        )
        known_counts: Counter[tuple[Any, ...]] = Counter()
        for counts in self._signatures_by_token.values():
            _merge_max_counts(known_counts, counts)
        for constraint in existing:
            if not is_managed_constraint(constraint):
                continue
            sig = _constraint_signature(constraint)
            if sig is None:
                continue
            if active_counts.get(sig, 0) > 0:
                active_counts[sig] -= 1
            if known_counts.get(sig, 0) > 0:
                known_counts[sig] -= 1

        for constraint in reversed(existing):
            if is_managed_constraint(constraint):
                continue
            sig = _constraint_signature(constraint)
            if sig is None:
                continue
            if active_counts.get(sig, 0) > 0:
                active_counts[sig] -= 1
                if known_counts.get(sig, 0) > 0:
                    known_counts[sig] -= 1
                _tag_managed(constraint, active_token)
            elif known_counts.get(sig, 0) > 0:
                known_counts[sig] -= 1
                _tag_managed(constraint, None)

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply Explorer-managed constraints idempotently while preserving initial references."""
        existing = list(atoms.constraints)
        existing_tags = _snapshot_managed_tags(existing)
        if self.constraints_spec is None:
            self._rehydrate_copied_managed_tags(existing, None)
            if any(is_managed_constraint(c) for c in existing):
                user_only = [c for c in existing if not is_managed_constraint(c)]
                atoms.set_constraint(user_only)
                return user_only
            return existing

        spec_token = self._spec_token()
        expected_count = self._count_by_token.get(spec_token)
        managed_existing = [c for c in existing if is_managed_constraint(c)]
        if (
            managed_existing
            and (expected_count is None or len(managed_existing) == expected_count)
            and all(
                getattr(c, MANAGED_CONSTRAINT_TOKEN_ATTR, None) == spec_token
                for c in managed_existing
            )
        ):
            return existing
        self._rehydrate_copied_managed_tags(existing, spec_token)
        managed_existing = [c for c in existing if is_managed_constraint(c)]
        if (
            managed_existing
            and (expected_count is None or len(managed_existing) == expected_count)
            and all(
                getattr(c, MANAGED_CONSTRAINT_TOKEN_ATTR, None) == spec_token
                for c in managed_existing
            )
        ):
            return existing
        if not managed_existing and (
            self.constraints_spec == []
            or (isinstance(self.constraints_spec, str) and not self.constraints_spec.strip())
        ):
            return existing

        user_constraints = [c for c in existing if not is_managed_constraint(c)]
        atoms.set_constraint([])
        try:
            spec_to_apply = _clone_constraint_spec(self.constraints_spec)
            managed_new = parse_constraints(spec_to_apply, atoms, verbose=0)
        except Exception:
            _restore_managed_tags(existing_tags)
            atoms.set_constraint(existing)
            raise
        if (
            len(self._signatures_by_token) >= _MAX_TOKEN_HISTORY
            and spec_token not in self._signatures_by_token
        ):
            evicted = next(iter(self._signatures_by_token))
            self._signatures_by_token.pop(evicted, None)
            self._count_by_token.pop(evicted, None)
        token_counts: Counter[tuple[Any, ...]] = Counter()
        for constraint in managed_new:
            _tag_managed(constraint, spec_token)
            sig = _constraint_signature(constraint)
            if sig is not None:
                token_counts[sig] += 1
        all_constraints = order_constraints_soft_first(user_constraints + managed_new)
        atoms.set_constraint(all_constraints)
        existing_token_counts = self._signatures_by_token.setdefault(spec_token, Counter())
        _merge_max_counts(existing_token_counts, token_counts)
        self._count_by_token[spec_token] = len(managed_new)
        return all_constraints

"""Constraint management for FAMEX Explorer."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixConstraint

from famex.constraints.constants import (
    MANAGED_CONSTRAINT_ATTR,
    MANAGED_CONSTRAINT_TOKEN_ATTR,
)
from famex.constraints.parser import parse_constraints


class _UnfreezableConstraintError(Exception):
    """Raised internally when a constraint dictionary contains arbitrary unhashable objects."""


def _freeze_signature_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating):
            return tuple(round(float(x), 9) for x in value.ravel())
        if np.issubdtype(value.dtype, np.integer):
            return tuple(int(x) for x in value.ravel())
        if np.issubdtype(value.dtype, np.bool_):
            return tuple(bool(x) for x in value.ravel())
        return tuple(_freeze_signature_value(x) for x in value.ravel().tolist())
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        if not np.isfinite(float(value)):
            return repr(float(value))
        return round(float(value), 9)
    if value is None or isinstance(value, str | bytes):
        return value
    if isinstance(value, list | tuple):
        return tuple(_freeze_signature_value(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_signature_value(v)) for k, v in value.items()))
    raise _UnfreezableConstraintError


def _constraint_signature(constraint: Any) -> tuple[Any, ...] | None:
    """Return a hashable structural signature for ASE constraints surviving ``atoms.copy()``."""
    todict_fn = getattr(constraint, "todict", None)
    if not callable(todict_fn):
        return None
    try:
        raw = todict_fn()
    except Exception:
        return None
    if not isinstance(raw, dict) or "name" not in raw:
        return None
    try:
        return (type(constraint), _freeze_signature_value(raw))
    except _UnfreezableConstraintError:
        return None


def _is_managed_constraint(constraint: Any) -> bool:
    return getattr(constraint, MANAGED_CONSTRAINT_ATTR, False) is True


class ConstraintManager:
    """Manages constraint parsing and application for Explorer."""

    def __init__(
        self,
        constraints_spec: str | list[str] | list[FixConstraint] | None = None,
    ) -> None:
        self.constraints_spec = constraints_spec
        self._signatures_by_token: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
        self._all_known_signatures: set[tuple[Any, ...]] = set()

    def _spec_token(self) -> tuple[Any, ...]:
        spec = self.constraints_spec
        if isinstance(spec, str):
            return (id(self), "str", spec)
        if isinstance(spec, list):
            return (
                id(self),
                "list",
                tuple(item if isinstance(item, str) else id(item) for item in spec),
            )
        return (id(self), "other", id(spec))

    def _rehydrate_copied_managed_tags(
        self,
        existing: list[Any],
        active_token: tuple[Any, ...] | None,
    ) -> None:
        """Re-tag constraints copied via ``atoms.copy()`` that lost custom attributes."""
        active_sigs = (
            self._signatures_by_token.get(active_token, set())
            if active_token is not None
            else set()
        )
        for constraint in existing:
            if _is_managed_constraint(constraint):
                continue
            sig = _constraint_signature(constraint)
            if sig is None:
                continue
            if sig in active_sigs:
                try:
                    setattr(constraint, MANAGED_CONSTRAINT_ATTR, True)
                    setattr(constraint, MANAGED_CONSTRAINT_TOKEN_ATTR, active_token)
                except AttributeError:
                    pass
            elif sig in self._all_known_signatures:
                try:
                    setattr(constraint, MANAGED_CONSTRAINT_ATTR, True)
                    setattr(constraint, MANAGED_CONSTRAINT_TOKEN_ATTR, None)
                except AttributeError:
                    pass

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply Explorer-managed constraints idempotently while preserving initial references.

        If ``atoms`` already carries constraints attached by this manager
        instance with the same ``constraints_spec`` (including copies created
        via ``atoms.copy()``), they are retained untouched so harmonic
        reference values (``r0``, ``theta0``, ``reference_positions``) never
        drift when ``apply_constraints`` is called again at a displaced
        geometry. Reassigning ``constraints_spec`` replaces managed constraints.
        """
        existing = list(getattr(atoms, "constraints", []) or [])
        if self.constraints_spec is None:
            self._rehydrate_copied_managed_tags(existing, None)
            if any(_is_managed_constraint(c) for c in existing):
                user_only = [c for c in existing if not _is_managed_constraint(c)]
                atoms.set_constraint(user_only)
                return user_only
            return []

        spec_token = self._spec_token()
        self._rehydrate_copied_managed_tags(existing, spec_token)
        managed_existing = [c for c in existing if _is_managed_constraint(c)]
        if managed_existing and all(
            getattr(c, MANAGED_CONSTRAINT_TOKEN_ATTR, None) == spec_token for c in managed_existing
        ):
            return existing

        user_constraints = [c for c in existing if not _is_managed_constraint(c)]
        user_ids = {id(c) for c in user_constraints}
        atoms.set_constraint(user_constraints)

        all_constraints = parse_constraints(self.constraints_spec, atoms, verbose=0)
        token_sigs = self._signatures_by_token.setdefault(spec_token, set())
        for constraint in all_constraints:
            if id(constraint) in user_ids:
                continue
            try:
                setattr(constraint, MANAGED_CONSTRAINT_ATTR, True)
                setattr(constraint, MANAGED_CONSTRAINT_TOKEN_ATTR, spec_token)
            except AttributeError:
                pass
            sig = _constraint_signature(constraint)
            if sig is not None:
                token_sigs.add(sig)
                self._all_known_signatures.add(sig)
        return all_constraints

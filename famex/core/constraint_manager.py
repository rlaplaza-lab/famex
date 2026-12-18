"""Constraint management for FAMEX Explorer."""

from __future__ import annotations

from typing import Any

from ase import Atoms
from ase.constraints import FixConstraint

from famex.constraints.constants import (
    MANAGED_CONSTRAINT_ATTR,
    MANAGED_CONSTRAINT_TOKEN_ATTR,
)
from famex.constraints.parser import parse_constraints


def _is_managed_constraint(constraint: Any) -> bool:
    return getattr(constraint, MANAGED_CONSTRAINT_ATTR, False) is True


class ConstraintManager:
    """Manages constraint parsing and application for Explorer."""

    def __init__(
        self,
        constraints_spec: str | list[str] | list[FixConstraint] | None = None,
    ) -> None:
        self.constraints_spec = constraints_spec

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

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply Explorer-managed constraints idempotently while preserving initial references.

        If ``atoms`` already carries constraints attached by this manager
        instance with the same ``constraints_spec`` (including copies created
        via ``atoms.copy()``), they are retained untouched so harmonic
        reference values (``r0``, ``theta0``, ``reference_positions``) never
        drift when ``apply_constraints`` is called again at a displaced
        geometry. Reassigning ``constraints_spec`` replaces managed constraints.
        """
        if self.constraints_spec is None:
            return []

        spec_token = self._spec_token()
        existing = list(getattr(atoms, "constraints", []) or [])
        managed_existing = [c for c in existing if _is_managed_constraint(c)]
        if managed_existing and all(
            getattr(c, MANAGED_CONSTRAINT_TOKEN_ATTR, None) == spec_token for c in managed_existing
        ):
            return existing

        user_constraints = [c for c in existing if not _is_managed_constraint(c)]
        user_ids = {id(c) for c in user_constraints}
        atoms.set_constraint(user_constraints)

        all_constraints = parse_constraints(self.constraints_spec, atoms, verbose=0)
        for constraint in all_constraints:
            if id(constraint) in user_ids:
                continue
            try:
                setattr(constraint, MANAGED_CONSTRAINT_ATTR, True)
                setattr(constraint, MANAGED_CONSTRAINT_TOKEN_ATTR, spec_token)
            except AttributeError:
                pass
        return all_constraints

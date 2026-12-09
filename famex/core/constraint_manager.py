"""Constraint management for FAMEX Explorer."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.constraints.parser import parse_constraints

_MANAGED_ATTR = "_famex_managed"


def _is_managed_constraint(constraint: Any) -> bool:
    return getattr(constraint, _MANAGED_ATTR, False) is True


class ConstraintManager:
    """Manages constraint parsing and application for Explorer."""

    def __init__(
        self,
        constraints_spec: str | list | dict | None = None,
    ) -> None:
        self.constraints_spec = constraints_spec

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Apply Explorer-managed constraints idempotently while preserving user constraints."""
        if self.constraints_spec is None:
            return []

        existing = list(getattr(atoms, "constraints", []) or [])
        user_constraints = [c for c in existing if not _is_managed_constraint(c)]
        atoms.set_constraint(user_constraints)

        n_user = len(user_constraints)
        all_constraints = parse_constraints(self.constraints_spec, atoms, verbose=0)
        for constraint in all_constraints[n_user:]:
            try:
                setattr(constraint, _MANAGED_ATTR, True)
            except AttributeError:
                pass
        return all_constraints

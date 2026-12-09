"""Constraint management for FAMEX Explorer."""

from __future__ import annotations

import weakref
from typing import Any

from ase import Atoms

from famex.constraints.parser import parse_constraints


class ConstraintManager:
    """Manages constraint parsing and application for Explorer."""

    def __init__(
        self,
        constraints_spec: str | list | dict | None = None,
        cache_parsed: bool = True,
    ) -> None:
        self.constraints_spec = constraints_spec
        self.cache_parsed = cache_parsed
        self._cached_constraints: list[Any] | None = None
        self._cached_atoms_ref: weakref.ReferenceType[Atoms] | None = None

    def _can_cache_constraints(self) -> bool:
        if not self.cache_parsed or not isinstance(self.constraints_spec, list):
            return False
        if not self.constraints_spec:
            return False

        return all(hasattr(constraint, "adjust_positions") for constraint in self.constraints_spec)

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        if self.constraints_spec is None:
            return []

        can_cache = self._can_cache_constraints()
        if (
            can_cache
            and self._cached_constraints is not None
            and self._cached_atoms_ref is not None
        ):
            if self._cached_atoms_ref() is atoms:
                constraints = self._cached_constraints.copy()
                atoms.set_constraint(constraints)
                return constraints

        constraints = parse_constraints(self.constraints_spec, atoms, verbose=0)

        if can_cache:
            self._cached_constraints = constraints.copy()
            try:
                self._cached_atoms_ref = weakref.ref(atoms)
            except TypeError:
                self._cached_atoms_ref = None

        return constraints

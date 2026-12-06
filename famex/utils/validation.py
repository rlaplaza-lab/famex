"""Validation functions for FAMEX Explorer runs.

Exception classes are defined in ``famex.core.exceptions`` and re-exported here
for backward compatibility.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from famex.core.exceptions import BackendError, DependencyError, DownloadError, FAMEXError

if TYPE_CHECKING:
    from ase import Atoms

__all__ = [
    "BackendError",
    "DependencyError",
    "DownloadError",
    "FAMEXError",
    "format_atom_count_mismatch",
    "require_compatible_structures",
    "validate_atoms_compatibility",
]


def format_atom_count_mismatch(labels_and_counts: list[tuple[str, int]]) -> str:
    detail = ", ".join(f"{label} ({count} atoms)" for label, count in labels_and_counts)
    return f"Atom counts do not match: {detail}"


def require_compatible_structures(structures: list[Atoms], labels: list[str]) -> None:
    """Reject endpoint sets with different sizes or per-index elements.

    Every structure is compared to the first. Empty or single-structure lists
    are accepted.
    """
    if len(structures) < 2:
        return

    counts = [len(atoms) for atoms in structures]
    if len(set(counts)) != 1:
        raise ValueError(format_atom_count_mismatch(list(zip(labels, counts, strict=True))))

    symbols_0 = structures[0].get_chemical_symbols()
    for atoms, label in zip(structures[1:], labels[1:], strict=True):
        symbols_i = atoms.get_chemical_symbols()
        for index, (elem_0, elem_i) in enumerate(zip(symbols_0, symbols_i, strict=True)):
            if elem_0 != elem_i:
                raise ValueError(
                    f"Element mismatch at index {index}: {labels[0]} has {elem_0}, "
                    f"{label} has {elem_i}"
                )


def validate_atoms_compatibility(atoms1: Atoms, atoms2: Atoms, context: str = "operation") -> None:
    require_compatible_structures(
        [atoms1, atoms2],
        [f"{context} structure 0", f"{context} structure 1"],
    )

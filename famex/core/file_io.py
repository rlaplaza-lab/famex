"""File I/O helper functions for FAMEX Explorer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ase import Atoms
from ase.io import write

from famex.io.xyz_io import write_xyz_with_metadata
from famex.utils.path_security import validate_output_path

__all__ = [
    "validate_output_path",
    "write_atoms_safely",
    "write_trajectory_safely",
]

_ASE_WRITE_ERRORS = (ValueError, TypeError, KeyError)
_ASE_CLEAN_RETRY_ERRORS = (OSError, ValueError, TypeError, KeyError)


def _create_clean_atoms(atoms: Atoms) -> Atoms:
    clean_atoms = Atoms(
        symbols=atoms.symbols,
        positions=atoms.positions,
        cell=atoms.cell,
        pbc=atoms.pbc,
    )
    if hasattr(atoms, "info") and atoms.info:
        for key in ["charge", "spin"]:
            if key in atoms.info:
                clean_atoms.info[key] = atoms.info[key]
    return clean_atoms


def _write_with_clean_retry(
    payload: Atoms | list[Atoms],
    output_file: Path,
    format: str | None,
    *,
    entity_label: str,
    clean_payload_factory: Callable[[], Atoms | list[Atoms]],
) -> None:
    path_str = str(output_file)

    def do_write(data: Atoms | list[Atoms]) -> None:
        if format is not None:
            write(path_str, data, format=format)
        else:
            write(path_str, data)

    try:
        do_write(payload)
    except OSError as e:
        try:
            do_write(clean_payload_factory())
        except _ASE_CLEAN_RETRY_ERRORS as e2:
            raise RuntimeError(
                f"Failed to save {entity_label} to {output_file}: {e}. "
                f"Clean attempt also failed: {e2}"
            ) from e2
    except _ASE_WRITE_ERRORS as e:
        raise RuntimeError(f"Failed to save {entity_label} to {output_file}: {e}") from e


def _write_xyz_safely(
    payload: Atoms | list[Atoms],
    output_file: Path,
    format: str | None,
    *,
    entity_label: str,
) -> bool:
    is_xyz = (format is None and str(output_file).lower().endswith(".xyz")) or (
        format is not None and format.strip().lower() == "xyz"
    )
    if not is_xyz:
        return False
    try:
        write_xyz_with_metadata(payload, output_file)
    except (OSError, ValueError, TypeError) as e:
        raise RuntimeError(f"Failed to save XYZ {entity_label} to {output_file}: {e}") from e
    return True


def _prepare_output_file(output_file: str | Path) -> Path:
    prepared = validate_output_path(output_file)
    prepared.parent.mkdir(parents=True, exist_ok=True)
    return prepared


def write_atoms_safely(
    atoms: Atoms,
    output_file: str | Path,
    format: str | None = None,
) -> None:
    output_file = _prepare_output_file(output_file)

    if _write_xyz_safely(atoms, output_file, format, entity_label="structure"):
        return

    _write_with_clean_retry(
        atoms,
        output_file,
        format,
        entity_label="structure",
        clean_payload_factory=lambda: _create_clean_atoms(atoms),
    )


def write_trajectory_safely(
    atoms_list: list[Atoms],
    output_file: str | Path,
    format: str | None = None,
) -> None:
    output_file = _prepare_output_file(output_file)

    if _write_xyz_safely(atoms_list, output_file, format, entity_label="trajectory"):
        return

    _write_with_clean_retry(
        atoms_list,
        output_file,
        format,
        entity_label="trajectory",
        clean_payload_factory=lambda: [_create_clean_atoms(atoms) for atoms in atoms_list],
    )

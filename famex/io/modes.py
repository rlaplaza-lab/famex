"""Write vibrational normal modes as multi-frame XYZ animations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM
from famex.io.xyz_io import write_xyz_with_metadata
from famex.optimizers.constants import DEFAULT_MODE_AMPLITUDE, DEFAULT_MODE_FRAMES
from famex.utils.normal_mode_atoms import fixed_atom_indices, mode_atom_indices
from famex.utils.path_security import PathSecurityError, validate_output_path
from famex.utils.validation import require_positive_float

__all__ = [
    "modes_output_dir",
    "write_vibrational_modes",
]


def modes_output_dir(output_path: str | Path) -> Path:
    """Return the mode-animation directory beside a run geometry file.

    ``water.minima.xyz`` becomes ``water.minima_modes``.
    """
    path = Path(output_path)
    return path.with_name(f"{path.stem}_modes")


def _validate_filename_prefix(filename_prefix: str) -> str:
    if not isinstance(filename_prefix, str):
        raise ValueError("filename_prefix must be a string")
    if (
        "/" in filename_prefix
        or "\\" in filename_prefix
        or ".." in filename_prefix
        or "\x00" in filename_prefix
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename_prefix)
    ):
        raise ValueError(f"Unsafe filename_prefix: {filename_prefix!r}")
    return filename_prefix


def write_vibrational_modes(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    output_dir: str | Path,
    *,
    which: str = "all",
    mode_indices: list[int] | None = None,
    amplitude: float = DEFAULT_MODE_AMPLITUDE,
    nframes: int = DEFAULT_MODE_FRAMES,
    filename_prefix: str = "",
) -> list[str]:
    """Write one multi-frame XYZ animation per selected vibrational mode."""
    amplitude = require_positive_float("amplitude", amplitude)
    if isinstance(nframes, bool) or nframes < 3:
        msg = "nframes must be at least 3"
        raise ValueError(msg)
    if which not in ("all", "imaginary"):
        msg = f"which must be 'all' or 'imaginary', got {which!r}"
        raise ValueError(msg)
    _validate_filename_prefix(filename_prefix)

    frequencies, normal_modes = _frequencies_and_modes(frequency_result)
    selected = _select_mode_indices(frequencies, which, mode_indices)
    atom_indices = mode_atom_indices(len(atoms), normal_modes, frequency_result)
    if not atom_indices:
        msg = (
            f"Normal mode length {normal_modes.shape[0]} does not match "
            f"{len(atoms)} atoms or the frequency result indices"
        )
        raise ValueError(msg)

    destination = validate_output_path(Path(output_dir))
    if destination.is_symlink():
        raise PathSecurityError(
            f"Refusing to write vibrational modes through symlink: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise PathSecurityError(
            f"Refusing to write vibrational modes through symlink: {destination}"
        )
    resolved_destination = destination.resolve()
    fixed = fixed_atom_indices(atoms)
    written: list[str] = []
    for column in selected:
        frequency = float(frequencies[column])
        if not np.isfinite(frequency):
            msg = f"Mode {column} has non-finite frequency {frequency!r}"
            raise ValueError(msg)
        direction = _scaled_mode(
            normal_modes[:, column],
            atom_indices,
            len(atoms),
            amplitude,
            column,
            fixed=fixed,
        )
        frames = _oscillate(atoms, direction, nframes, column, frequency)
        filename = destination / f"{filename_prefix}mode_{column:03d}_{frequency:.1f}cm-1.xyz"
        if filename.is_symlink():
            raise PathSecurityError(
                f"Refusing to write vibrational mode through symlink: {filename}"
            )
        if filename.resolve().parent != resolved_destination:
            msg = f"Resolved mode output path escapes output_dir: {filename}"
            raise ValueError(msg)
        write_xyz_with_metadata(frames, filename)
        written.append(str(filename))
    return written


def _frequencies_and_modes(
    frequency_result: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if "frequencies" not in frequency_result or "normal_modes" not in frequency_result:
        msg = "frequency_result must contain 'frequencies' and 'normal_modes'"
        raise ValueError(msg)

    frequencies = np.asarray(frequency_result["frequencies"], dtype=float).reshape(-1)
    normal_modes = np.asarray(frequency_result["normal_modes"], dtype=float)
    if normal_modes.ndim != 2 or normal_modes.shape[1] != frequencies.shape[0]:
        msg = (
            "normal_modes must have one column per frequency "
            f"(got frequencies {frequencies.shape} and modes {normal_modes.shape})"
        )
        raise ValueError(msg)
    return frequencies, normal_modes


def _select_mode_indices(
    frequencies: np.ndarray,
    which: str,
    mode_indices: list[int] | None,
) -> list[int]:
    n_modes = int(frequencies.shape[0])
    if mode_indices is not None:
        selected = [int(index) for index in mode_indices]
        if not selected:
            msg = "No vibrational modes selected"
            raise ValueError(msg)
        for index in selected:
            if index < 0 or index >= n_modes:
                msg = f"Mode index {index} is outside 0..{n_modes - 1}"
                raise ValueError(msg)
        return selected

    if which == "imaginary":
        selected = [
            int(index)
            for index, frequency in enumerate(frequencies)
            if frequency < -IMAGINARY_MODE_THRESHOLD_CM
        ]
    else:
        selected = list(range(n_modes))

    if not selected:
        if which == "imaginary":
            msg = f"No imaginary vibrational modes below -{IMAGINARY_MODE_THRESHOLD_CM:g} cm^-1"
        else:
            msg = "No vibrational modes selected"
        raise ValueError(msg)
    return selected


def _scaled_mode(
    mode_column: np.ndarray,
    atom_indices: list[int],
    n_atoms: int,
    amplitude: float,
    mode_index: int,
    *,
    fixed: np.ndarray | None = None,
) -> np.ndarray:
    """Return an ``(n_atoms, 3)`` displacement whose largest free atom moves by ``amplitude``."""
    if not atom_indices:
        msg = "atom_indices must be non-empty"
        raise ValueError(msg)
    if len(set(atom_indices)) != len(atom_indices) or any(
        idx < 0 or idx >= n_atoms for idx in atom_indices
    ):
        raise ValueError(f"Invalid atom_indices {atom_indices!r} for {n_atoms} atoms")
    local = np.asarray(mode_column, dtype=float).reshape(len(atom_indices), 3)
    if not np.all(np.isfinite(local)):
        msg = f"Mode {mode_index} contains non-finite displacements"
        raise ValueError(msg)

    displacement = np.zeros((n_atoms, 3), dtype=float)
    for local_index, atom_index in enumerate(atom_indices):
        displacement[atom_index] = local[local_index]

    raw_max = float(np.linalg.norm(displacement, axis=1).max())
    if raw_max == 0.0:
        msg = f"Mode {mode_index} has zero displacement"
        raise ValueError(msg)

    if fixed is not None and fixed.size:
        displacement[fixed] = 0.0

    max_length = float(np.linalg.norm(displacement, axis=1).max())
    if max_length == 0.0:
        return displacement

    return displacement * (amplitude / max_length)


def _displace(
    atoms: Atoms,
    displacement: np.ndarray,
    *,
    fixed: np.ndarray | None = None,
) -> Atoms:
    """Copy ``atoms`` and apply a Cartesian displacement that honors constraints."""
    shift = np.array(displacement, dtype=float, copy=True)
    fixed_idx = fixed_atom_indices(atoms) if fixed is None else fixed
    if fixed_idx.size:
        shift[fixed_idx] = 0.0

    if atoms.constraints:
        frame = atoms.copy()
        frame.set_positions(frame.positions + shift)
        return cast(Atoms, frame)

    frame = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions() + shift,
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )
    if hasattr(atoms, "info") and isinstance(atoms.info, dict):
        for key in ("charge", "spin"):
            if key in atoms.info:
                frame.info[key] = atoms.info[key]
    return frame


def _oscillate(
    atoms: Atoms,
    direction: np.ndarray,
    nframes: int,
    mode_index: int,
    frequency: float,
    *,
    fixed: np.ndarray | None = None,
) -> list[Atoms]:
    fixed_idx = np.empty(0, dtype=int) if fixed is None else fixed
    frames: list[Atoms] = []
    for step in range(nframes):
        phase = float(np.sin(2.0 * np.pi * step / nframes))
        frame = _displace(atoms, phase * direction, fixed=fixed_idx)
        frame.info["mode"] = mode_index
        frame.info["frequency"] = frequency
        frames.append(frame)
    return frames

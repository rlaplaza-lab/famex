"""Write vibrational normal modes as multi-frame XYZ animations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms

from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM
from famex.io.xyz_io import write_xyz_with_metadata
from famex.utils.normal_mode_atoms import fixed_atom_indices, mode_atom_indices
from famex.utils.path_security import validate_output_path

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
    amplitude: float = 0.3,
    nframes: int = 20,
    filename_prefix: str = "",
) -> list[str]:
    """Write one multi-frame XYZ animation per selected vibrational mode.

    Frame ``k`` is the equilibrium geometry plus
    ``amplitude * sin(2π k / nframes)`` times the mode direction. The mode is
    scaled so its largest atomic displacement equals ``amplitude`` in Å.
    Frame 0 is the equilibrium geometry. Real and imaginary modes use the
    same oscillation; the frequency is only a label in the filename and the
    XYZ comment.

    Parameters
    ----------
    atoms : Atoms
        Equilibrium structure.
    frequency_result : dict
        Frequency analysis containing ``frequencies`` (cm⁻¹) and Cartesian
        ``normal_modes`` with one column per mode.
    output_dir : str or Path
        Directory that receives ``mode_III_FREQ.xyz`` files.
    which : {"all", "imaginary"}
        Modes to write when ``mode_indices`` is omitted. ``imaginary`` keeps
        frequencies below ``-IMAGINARY_MODE_THRESHOLD_CM`` cm⁻¹.
    mode_indices : list of int, optional
        Explicit vibrational-mode columns. Overrides ``which``.
    amplitude : float
        Largest atomic displacement along the mode, in Å.
    nframes : int
        Frames in one oscillation. Must be at least 3.
    filename_prefix : str
        Prefix for each filename, such as ``image0_`` for a multi-image run.

    Returns
    -------
    list of str
        Paths written, in mode order.

    """
    if not np.isfinite(amplitude) or amplitude <= 0:
        msg = "amplitude must be a positive finite number"
        raise ValueError(msg)
    if nframes < 3:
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
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    fixed = fixed_atom_indices(atoms)
    written: list[str] = []
    for column in selected:
        frequency = float(frequencies[column])
        if not np.isfinite(frequency):
            msg = f"Mode {column} has non-finite frequency {frequency!r}"
            raise ValueError(msg)
        direction = _scaled_mode(
            normal_modes[:, column], atom_indices, len(atoms), amplitude, column
        )
        frames = _oscillate(atoms, direction, nframes, column, frequency, fixed=fixed)
        filename = destination / f"{filename_prefix}mode_{column:03d}_{frequency:.1f}cm-1.xyz"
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
) -> np.ndarray:
    """Return an (n_atoms, 3) displacement whose largest atom moves by ``amplitude``."""
    if not atom_indices:
        msg = "atom_indices must be non-empty"
        raise ValueError(msg)
    local = np.asarray(mode_column, dtype=float).reshape(len(atom_indices), 3)
    if not np.all(np.isfinite(local)):
        msg = f"Mode {mode_index} contains non-finite displacements"
        raise ValueError(msg)
    max_length = float(np.linalg.norm(local, axis=1).max())
    if max_length == 0.0:
        msg = f"Mode {mode_index} has zero displacement"
        raise ValueError(msg)

    scaled = local * (amplitude / max_length)
    displacement = np.zeros((n_atoms, 3))
    for local_index, atom_index in enumerate(atom_indices):
        displacement[atom_index] = scaled[local_index]
    return displacement


def _displace(
    atoms: Atoms,
    displacement: np.ndarray,
    *,
    fixed: np.ndarray | None = None,
) -> Atoms:
    """Copy ``atoms`` and apply a Cartesian displacement that honors constraints."""
    frame = cast(Atoms, atoms.copy())
    shift = np.array(displacement, dtype=float, copy=True)
    fixed_idx = fixed_atom_indices(frame) if fixed is None else fixed
    if fixed_idx.size:
        shift[fixed_idx] = 0.0

    new_positions = frame.positions + shift
    frame.set_positions(new_positions)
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
    fixed_idx = fixed_atom_indices(atoms) if fixed is None else fixed
    frames: list[Atoms] = []
    for step in range(nframes):
        phase = np.sin(2.0 * np.pi * step / nframes)
        frame = _displace(atoms, phase * direction, fixed=fixed_idx)
        frame.info["mode"] = mode_index
        frame.info["frequency"] = frequency
        frames.append(frame)
    return frames

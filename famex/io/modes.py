"""Write vibrational normal modes as multi-frame XYZ animations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian

from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    normalize_frequencies_cm1,
)
from famex.constraints import linear_frozen_mask
from famex.io.xyz_io import write_xyz_with_metadata
from famex.optimizers.constants import (
    DEFAULT_MODE_AMPLITUDE,
    DEFAULT_MODE_FRAMES,
    MIN_MODE_FRAMES,
)
from famex.utils.hessian_ops import mode_atom_indices
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import (
    PathSecurityError,
    validate_filename_token,
    validate_output_path,
)
from famex.utils.validation import (
    require_int_at_least,
    require_positive_float,
    validate_unique_index_list,
)

logger = get_famex_logger(__name__)

__all__ = [
    "MIN_MODE_FRAMES",
    "PreparedVibrationalModes",
    "modes_output_dir",
    "prepare_vibrational_modes",
    "write_vibrational_modes",
]


class PreparedVibrationalModes(NamedTuple):
    """Validated vibrational mode metadata and precomputed scaled displacements."""

    frequencies: np.ndarray
    normal_modes: np.ndarray
    selected: list[int]
    atom_indices: list[int]
    amplitude: float
    nframes: int
    filename_prefix: str
    modes: list[tuple[int, float, np.ndarray | None]]


def modes_output_dir(output_path: str | Path) -> Path:
    """Return the mode-animation directory beside a run geometry file.

    ``water.minima.xyz`` becomes ``water.minima_modes``.
    """
    path = Path(output_path)
    return path.with_name(f"{path.stem}_modes")


def _validate_filename_prefix(filename_prefix: str) -> str:
    if not isinstance(filename_prefix, str):
        raise ValueError("filename_prefix must be a string")
    if not filename_prefix:
        return ""
    try:
        return validate_filename_token(filename_prefix, name="filename_prefix", allow_dots=True)
    except PathSecurityError as exc:
        raise ValueError(f"Unsafe filename_prefix: {filename_prefix!r}") from exc


def prepare_vibrational_modes(
    atoms: Atoms,
    frequency_result: dict[str, Any],
    *,
    which: str = "all",
    mode_indices: list[int] | None = None,
    amplitude: float = DEFAULT_MODE_AMPLITUDE,
    nframes: int = DEFAULT_MODE_FRAMES,
    filename_prefix: str = "",
) -> PreparedVibrationalModes:
    """Validate vibrational mode inputs and precompute scaled displacements."""
    resolved_amplitude = require_positive_float("amplitude", amplitude)
    resolved_nframes = require_int_at_least("nframes", nframes, MIN_MODE_FRAMES)
    if which not in ("all", "imaginary"):
        msg = f"which must be 'all' or 'imaginary', got {which!r}"
        raise ValueError(msg)
    resolved_prefix = _validate_filename_prefix(filename_prefix)

    frequencies, normal_modes = _frequencies_and_modes(frequency_result)
    selected = _select_mode_indices(frequencies, which, mode_indices)
    atom_indices = mode_atom_indices(len(atoms), normal_modes, frequency_result)
    if not atom_indices:
        msg = (
            f"Normal mode length {normal_modes.shape[0]} does not match "
            f"{len(atoms)} atoms or the frequency result indices"
        )
        raise ValueError(msg)
    atom_indices = validate_unique_index_list(atom_indices, len(atoms), name="atom_indices")
    frozen_mask = linear_frozen_mask(atoms)
    prepared_modes: list[tuple[int, float, np.ndarray | None]] = []
    for column in selected:
        frequency = float(frequencies[column])
        direction = _scaled_mode(
            normal_modes[:, column],
            atom_indices,
            len(atoms),
            resolved_amplitude,
            column,
            frozen_mask=frozen_mask,
            validate_indices=False,
        )
        prepared_modes.append((column, frequency, direction))
    return PreparedVibrationalModes(
        frequencies=frequencies,
        normal_modes=normal_modes,
        selected=selected,
        atom_indices=atom_indices,
        amplitude=resolved_amplitude,
        nframes=resolved_nframes,
        filename_prefix=resolved_prefix,
        modes=prepared_modes,
    )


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
    prepared: PreparedVibrationalModes | None = None,
) -> list[str]:
    """Write one multi-frame XYZ animation per selected vibrational mode."""
    resolved = (
        prepared
        if prepared is not None
        else prepare_vibrational_modes(
            atoms,
            frequency_result,
            which=which,
            mode_indices=mode_indices,
            amplitude=amplitude,
            nframes=nframes,
            filename_prefix=filename_prefix,
        )
    )

    destination = validate_output_path(Path(output_dir))
    written: list[str] = []
    dir_created = False
    for column, frequency, direction in resolved.modes:
        if direction is None:
            logger.warning(
                "Skipping mode %d (%.1f cm^-1): displacement lies entirely on fixed atoms.",
                column,
                frequency,
            )
            continue
        if not dir_created:
            destination.mkdir(parents=True, exist_ok=True)
            dir_created = True
        frames = _oscillate(atoms, direction, resolved.nframes, column, frequency)
        filename = (
            destination / f"{resolved.filename_prefix}mode_{column:03d}_{frequency:.1f}cm-1.xyz"
        )
        write_xyz_with_metadata(frames, filename)
        written.append(str(filename))
    if not written:
        logger.warning(
            "No vibrational mode animations written: all selected modes lie entirely on fixed atoms."
        )
    return written


def _frequencies_and_modes(
    frequency_result: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if "frequencies" not in frequency_result or "normal_modes" not in frequency_result:
        msg = "frequency_result must contain 'frequencies' and 'normal_modes'"
        raise ValueError(msg)

    frequencies = normalize_frequencies_cm1(frequency_result["frequencies"]).reshape(-1)
    if not np.all(np.isfinite(frequencies)):
        raise ValueError("frequency_result contains non-finite frequency values")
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
        selected = validate_unique_index_list(
            mode_indices, n_modes, name="Mode", allow_empty=False, deduplicate=True
        )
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
    frozen_mask: np.ndarray | None = None,
    validate_indices: bool = True,
) -> np.ndarray | None:
    """Return an ``(n_atoms, 3)`` displacement scaled to ``amplitude``, or ``None`` if frozen-only."""
    if validate_indices:
        atom_indices = validate_unique_index_list(atom_indices, n_atoms, name="atom_indices")
    local = np.asarray(mode_column, dtype=float).reshape(len(atom_indices), 3)
    if not np.all(np.isfinite(local)):
        msg = f"Mode {mode_index} contains non-finite displacements"
        raise ValueError(msg)

    displacement = np.zeros((n_atoms, 3), dtype=float)
    displacement[np.asarray(atom_indices, dtype=np.intp)] = local

    raw_max = float(np.linalg.norm(displacement, axis=1).max())
    if raw_max == 0.0:
        msg = f"Mode {mode_index} has zero displacement"
        raise ValueError(msg)

    if frozen_mask is not None and frozen_mask.size:
        displacement[frozen_mask] = 0.0
    if fixed is not None and fixed.size:
        displacement[fixed] = 0.0

    max_length = float(np.linalg.norm(displacement, axis=1).max())
    if max_length == 0.0:
        return None

    return displacement * (amplitude / max_length)


def _displace(atoms: Atoms, displacement: np.ndarray) -> Atoms:
    """Copy ``atoms`` and apply a Cartesian displacement preserving masses, arrays, and info."""
    frame = atoms.copy()
    frame.calc = None
    if frame.constraints:
        xyz_constraints = [c for c in frame.constraints if isinstance(c, (FixAtoms, FixCartesian))]
        frame.set_constraint(xyz_constraints)
    frame.set_positions(
        frame.positions + np.asarray(displacement, dtype=float),
        apply_constraint=False,
    )
    frame.arrays.pop("forces", None)
    if isinstance(frame.info, dict):
        frame.info.pop("energy", None)
        frame.info.pop("potential_energy", None)
    if hasattr(frame, "_energy"):
        frame._energy = None
    if hasattr(frame, "_forces"):
        frame._forces = None
    return cast(Atoms, frame)


def _oscillate(
    atoms: Atoms,
    direction: np.ndarray,
    nframes: int,
    mode_index: int,
    frequency: float,
) -> list[Atoms]:
    raw_phases = np.sin(2.0 * np.pi * np.arange(nframes, dtype=float) / nframes)
    peak = float(np.max(np.abs(raw_phases)))
    phases = raw_phases / peak if peak > 0.0 else raw_phases
    frames: list[Atoms] = []
    for phase in phases:
        frame = _displace(atoms, float(phase) * direction)
        frame.info["mode"] = mode_index
        frame.info["frequency"] = frequency
        frames.append(frame)
    return frames

"""Tests for vibrational-mode XYZ animations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixInternals
from ase.io import read as ase_read

from famex.constraints import fixed_atom_indices
from famex.io.modes import (
    _oscillate,
    _scaled_mode,
    prepare_vibrational_modes,
    write_vibrational_modes,
)
from famex.io.xyz_io import parse_xyz_comment
from famex.utils.hessian_ops import mode_atom_indices
from tests.helpers import h2_atoms, water_c2v_atoms


def _modes(*columns: list[float]) -> np.ndarray:
    return np.array(columns, dtype=float).T


def test_animation_scales_peak_frame_and_leaves_equilibrium_fixed(tmp_path: Path) -> None:
    atoms = h2_atoms(axis="z")
    original = atoms.positions.copy()
    written = write_vibrational_modes(
        atoms,
        {"frequencies": [1200.0], "normal_modes": _modes([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])},
        tmp_path,
        amplitude=0.3,
        nframes=4,
    )

    assert Path(written[0]).name == "mode_000_1200.0cm-1.xyz"
    frames = ase_read(written[0], index=":")
    assert np.allclose(frames[0].positions, original)
    assert np.allclose(atoms.positions, original)
    peak = frames[1].positions - original
    assert np.isclose(np.linalg.norm(peak, axis=1).max(), 0.3)
    assert np.allclose(peak[1], 0.0)


def test_partial_modes_leave_unlisted_atoms_fixed(tmp_path: Path) -> None:
    atoms = h2_atoms(axis="z")
    original = atoms.positions.copy()
    partial = write_vibrational_modes(
        atoms,
        {"frequencies": [800.0], "normal_modes": _modes([0.0, 0.0, 4.0]), "indices": [1]},
        tmp_path / "partial",
        amplitude=0.25,
        nframes=4,
    )
    partial_frames = ase_read(partial[0], index=":")
    assert np.allclose(partial_frames[1].positions[0], original[0])
    assert np.isclose(np.linalg.norm(partial_frames[1].positions[1] - original[1]), 0.25)


def test_imaginary_selection_index_override_and_comment(tmp_path: Path) -> None:
    atoms = h2_atoms(axis="z")
    modes = np.zeros((6, 3))
    modes[0, 0] = 1.0
    modes[1, 1] = 1.0
    modes[2, 2] = 1.0
    result = {"frequencies": [-80.0, 100.0, -50.0], "normal_modes": modes}

    imaginary = write_vibrational_modes(
        atoms, result, tmp_path / "imag", which="imaginary", nframes=3
    )
    assert [Path(path).name for path in imaginary] == ["mode_000_-80.0cm-1.xyz"]

    overridden = write_vibrational_modes(
        atoms,
        result,
        tmp_path / "index",
        which="imaginary",
        mode_indices=[2],
        nframes=3,
    )
    assert Path(overridden[0]).name == "mode_002_-50.0cm-1.xyz"

    with pytest.raises(ValueError, match="No imaginary vibrational modes"):
        write_vibrational_modes(
            atoms,
            {"frequencies": [10.0, 20.0], "normal_modes": modes[:, :2]},
            tmp_path / "empty",
            which="imaginary",
        )

    written = write_vibrational_modes(
        atoms,
        {"frequencies": [-450.2], "normal_modes": _modes([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])},
        tmp_path / "comment",
        filename_prefix="image1_",
        nframes=3,
    )
    path = Path(written[0])
    assert path.name == "image1_mode_000_-450.2cm-1.xyz"
    metadata = parse_xyz_comment(path.read_text().splitlines()[1])
    assert metadata["mode"] == 0
    assert metadata["frequency"] == pytest.approx(-450.2)


def test_fixed_and_mode_atom_indices() -> None:
    atoms = water_c2v_atoms()
    assert len(fixed_atom_indices(atoms)) == 0
    atoms.set_constraint([FixAtoms(indices=[2, 0]), FixAtoms(indices=[0])])
    np.testing.assert_array_equal(fixed_atom_indices(atoms), [0, 2])

    full_modes = np.zeros((9, 3))
    assert mode_atom_indices(3, full_modes, {}) == [0, 1, 2]

    sub_modes = np.zeros((6, 6))
    assert mode_atom_indices(3, sub_modes, {"indices": [0, 2]}) == [0, 2]
    for bad_modes, bad_indices in (
        (sub_modes, [0, 0]),
        (sub_modes, [0, 5]),
        (sub_modes, [True, 2]),
        (full_modes, [0, 2]),
    ):
        assert mode_atom_indices(3, bad_modes, {"indices": bad_indices}) is None


def test_modes_oscillate_preserves_isotopes_arrays_info_and_normalizes_neg_zero(
    tmp_path: Path,
) -> None:
    atoms = water_c2v_atoms()
    atoms.set_masses([15.999, 2.014, 2.014])
    atoms.set_tags([10, 20, 30])
    atoms.info["charge"] = -1
    atoms.info["custom"] = "keep-me"

    frames = _oscillate(
        atoms,
        np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        nframes=4,
        mode_index=0,
        frequency=500.0,
    )
    moved = frames[1]
    np.testing.assert_allclose(moved.get_masses(), [15.999, 2.014, 2.014])
    np.testing.assert_array_equal(moved.get_tags(), [10, 20, 30])
    assert moved.info["charge"] == -1
    assert moved.info["custom"] == "keep-me"
    assert moved.positions[0, 0] == pytest.approx(0.1)
    assert atoms.positions[0, 0] == pytest.approx(0.0)

    # Near-zero negative mode must not produce '-0.0cm-1.xyz'.
    written = write_vibrational_modes(
        h2_atoms(axis="z"),
        {"frequencies": [-0.02], "normal_modes": _modes([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])},
        tmp_path / "neg_zero",
        nframes=3,
    )
    assert Path(written[0]).name == "mode_000_0.0cm-1.xyz"


@pytest.mark.parametrize("bad_prefix", ["../evil_", "sub/dir_", "sub\\dir_", "bad\x00_"])
def test_write_vibrational_modes_rejects_unsafe_prefix(tmp_path: Path, bad_prefix: str) -> None:
    never_dir = tmp_path / "never_created"
    valid_result = {"frequencies": [500.0], "normal_modes": _modes([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])}
    with pytest.raises(ValueError, match="Invalid filename_prefix"):
        write_vibrational_modes(
            h2_atoms(axis="z"), valid_result, never_dir, filename_prefix=bad_prefix, nframes=3
        )
    assert not never_dir.exists()


@pytest.mark.parametrize(
    ("kind", "mode_col", "amplitude", "expected_peak"),
    [
        ("fix_atoms", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0.4, [[0.0, 0.0, 0.0], [0.0, 0.4, 0.0]]),
        (
            "fix_internals",
            [0.0, 0.0, -1.0, 0.0, 0.0, 1.0],
            0.25,
            [[0.0, 0.0, -0.25], [0.0, 0.0, 0.25]],
        ),
        ("fix_cartesian", [1.0, 0.5, 2.0, 0.0, 0.0, 0.0], 0.3, [[0.0, 0.3, 0.0], [0.0, 0.0, 0.0]]),
    ],
)
def test_write_vibrational_modes_constraints(
    tmp_path: Path,
    kind: str,
    mode_col: list[float],
    amplitude: float,
    expected_peak: list[list[float]],
) -> None:
    """FixAtoms freezes without adjust_positions; FixInternals allows motion; FixCartesian zeroes frozen DOFs."""
    calls = 0

    class _CountingFixAtoms(FixAtoms):
        def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
            nonlocal calls
            calls += 1
            super().adjust_positions(atoms, new)

        def copy(self) -> _CountingFixAtoms:
            return self

    atoms = h2_atoms(axis="z")
    orig = atoms.positions.copy()
    if kind == "fix_atoms":
        atoms.set_constraint(_CountingFixAtoms(indices=[0]))
    elif kind == "fix_internals":
        atoms.set_constraint(FixInternals(bonds=[[float(atoms.get_distance(0, 1)), [0, 1]]]))
    else:
        atoms.set_constraint(FixCartesian(0, mask=(True, False, True)))
    result = {"frequencies": [600.0], "normal_modes": _modes(mode_col)}
    if kind == "fix_internals":
        prepared = prepare_vibrational_modes(atoms, result, amplitude=amplitude, nframes=4)
        written = write_vibrational_modes(atoms, None, tmp_path / kind, prepared=prepared)
    else:
        written = write_vibrational_modes(
            atoms, result, tmp_path / kind, amplitude=amplitude, nframes=4
        )
    assert calls == 0
    np.testing.assert_allclose(
        ase_read(written[0], index=":")[1].positions - orig, expected_peak, atol=1e-6
    )


def test_write_vibrational_modes_skips_frozen_only_mode_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    constrained = h2_atoms(axis="z")
    constrained.set_constraint(FixAtoms(indices=[0]))
    frozen_only = {"frequencies": [500.0], "normal_modes": _modes([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])}
    out_dir = tmp_path / "frozen"
    with caplog.at_level("WARNING", logger="famex.io.modes"):
        written = write_vibrational_modes(constrained, frozen_only, out_dir, nframes=4)
    assert written == []
    assert not out_dir.exists()
    assert "entirely on fixed atoms" in caplog.text


_TWO_MODES = _modes([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
_ONE_MODE = _TWO_MODES[:, :1]
_ONE_RES = {"frequencies": [500.0], "normal_modes": _ONE_MODE}
_TWO_RES = {"frequencies": [100.0, 200.0], "normal_modes": _TWO_MODES}


def test_write_vibrational_modes_validation_errors(tmp_path: Path) -> None:
    for result, kwargs, match in (
        (_ONE_RES, {"amplitude": float("nan")}, "amplitude"),
        (_ONE_RES, {"amplitude": float("inf")}, "amplitude"),
        (_ONE_RES, {"amplitude": -0.1}, "amplitude"),
        (_ONE_RES, {"amplitude": 0.0}, "amplitude"),
        (
            {"frequencies": [500.0], "normal_modes": _modes([np.nan, 0, 0, 0, 0, 0])},
            {},
            "non-finite",
        ),
        (
            {"frequencies": [500.0], "normal_modes": np.zeros((0, 1)), "indices": []},
            {},
            "does not match",
        ),
        (_ONE_RES, {"which": "bogus"}, "which must be"),
        ({"frequencies": [100.0]}, {}, "must contain"),
        ({"frequencies": [100.0], "normal_modes": _TWO_MODES}, {}, "one column per frequency"),
        (_TWO_RES, {"mode_indices": [True]}, "must be integers"),
        (_TWO_RES, {"mode_indices": []}, "non-empty"),
        (_TWO_RES, {"mode_indices": [5]}, "outside 0..1"),
        ({"frequencies": [float("nan")], "normal_modes": _ONE_MODE}, {}, "non-finite frequency"),
        ({"frequencies": [100.0], "normal_modes": np.zeros((6, 1))}, {}, "zero displacement"),
    ):
        with pytest.raises(ValueError, match=match):
            write_vibrational_modes(h2_atoms(axis="z"), result, tmp_path, **kwargs)


def test_scaled_mode_all_fixed() -> None:
    zero_disp = _scaled_mode(np.ones(6), [0, 1], 2, 0.2, 0, frozen_mask=np.ones((2, 3), dtype=bool))
    assert zero_disp is None

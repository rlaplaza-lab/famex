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
    _displace,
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


def test_partial_and_fixed_atoms_stay_put(tmp_path: Path) -> None:
    atoms = h2_atoms(axis="z")
    original = atoms.positions.copy()
    partial = write_vibrational_modes(
        atoms,
        {
            "frequencies": [800.0],
            "normal_modes": _modes([0.0, 0.0, 4.0]),
            "indices": [1],
        },
        tmp_path / "partial",
        amplitude=0.25,
        nframes=4,
    )
    partial_frames = ase_read(partial[0], index=":")
    assert np.allclose(partial_frames[1].positions[0], original[0])
    assert np.isclose(np.linalg.norm(partial_frames[1].positions[1] - original[1]), 0.25)

    constrained = h2_atoms(axis="z")
    constrained.set_constraint(FixAtoms(indices=[0]))
    constrained_original = constrained.positions.copy()
    fixed = write_vibrational_modes(
        constrained,
        {"frequencies": [500.0], "normal_modes": _modes([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])},
        tmp_path / "fixed",
        amplitude=0.4,
        nframes=4,
    )
    fixed_frames = ase_read(fixed[0], index=":")
    assert np.allclose(fixed_frames[1].positions[0], constrained_original[0])
    assert np.isclose(np.linalg.norm(fixed_frames[1].positions[1] - constrained_original[1]), 0.4)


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


def test_modes_displace_preserves_isotopes_arrays_and_info() -> None:
    atoms = water_c2v_atoms()
    atoms.set_masses([15.999, 2.014, 2.014])
    atoms.set_tags([10, 20, 30])
    atoms.info["charge"] = -1
    atoms.info["custom"] = "keep-me"

    moved = _displace(atoms, np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(moved.get_masses(), [15.999, 2.014, 2.014])
    np.testing.assert_array_equal(moved.get_tags(), [10, 20, 30])
    assert moved.info["charge"] == -1 and moved.info["custom"] == "keep-me"
    assert moved.positions[0, 0] == pytest.approx(0.1)
    assert atoms.positions[0, 0] == pytest.approx(0.0)


@pytest.mark.parametrize("bad_prefix", ["../evil_", "sub/dir_", "sub\\dir_", "bad\x00_"])
def test_write_vibrational_modes_rejects_unsafe_prefix(tmp_path: Path, bad_prefix: str) -> None:
    never_dir = tmp_path / "never_created"
    valid_result = {"frequencies": [500.0], "normal_modes": _modes([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])}
    with pytest.raises(ValueError, match="Unsafe filename_prefix"):
        write_vibrational_modes(
            h2_atoms(axis="z"), valid_result, never_dir, filename_prefix=bad_prefix, nframes=3
        )
    assert not never_dir.exists()


def test_write_vibrational_modes_freezes_without_adjust_positions(tmp_path: Path) -> None:
    calls = 0

    class _CountingFixAtoms(FixAtoms):
        def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
            nonlocal calls
            calls += 1
            super().adjust_positions(atoms, new)

        def copy(self) -> _CountingFixAtoms:
            return self

    constrained = h2_atoms(axis="z")
    orig = constrained.positions.copy()
    constrained.set_constraint(_CountingFixAtoms(indices=[0]))
    valid_result = {"frequencies": [500.0], "normal_modes": _modes([0.5, 0.0, 0.0, 1.0, 0.0, 0.0])}
    written = write_vibrational_modes(constrained, valid_result, tmp_path / "once", nframes=4)
    assert calls == 0
    frames = ase_read(written[0], index=":")
    assert all(np.allclose(f.positions[0], orig[0]) for f in frames)


def test_write_vibrational_modes_fix_internals_and_fix_cartesian(tmp_path: Path) -> None:
    """FixInternals allows non-zero mode displacement; FixCartesian zeroes frozen DOFs."""
    h2_int = h2_atoms(axis="z")
    r0 = float(h2_int.get_distance(0, 1))
    h2_int.set_constraint(FixInternals(bonds=[[r0, [0, 1]]]))
    orig_int = h2_int.positions.copy()
    result_int = {"frequencies": [900.0], "normal_modes": _modes([0.0, 0.0, -1.0, 0.0, 0.0, 1.0])}
    prepared = prepare_vibrational_modes(h2_int, result_int, amplitude=0.25, nframes=4)
    written_int = write_vibrational_modes(
        h2_int, result_int, tmp_path / "fix_internals", prepared=prepared
    )
    frames_int = ase_read(written_int[0], index=":")
    peak_int = frames_int[1].positions - orig_int
    assert float(np.linalg.norm(peak_int, axis=1).max()) == pytest.approx(0.25, abs=1e-6)

    # FixCartesian freezes x and z on atom 0, leaving only y active on atom 0.
    h2_cart = h2_atoms(axis="z")
    h2_cart.set_constraint(FixCartesian(0, mask=(True, False, True)))
    orig_cart = h2_cart.positions.copy()
    written_cart = write_vibrational_modes(
        h2_cart,
        {"frequencies": [600.0], "normal_modes": _modes([1.0, 0.5, 2.0, 0.0, 0.0, 0.0])},
        tmp_path / "fix_cart",
        amplitude=0.3,
        nframes=4,
    )
    frames_cart = ase_read(written_cart[0], index=":")
    peak_cart = frames_cart[1].positions - orig_cart
    assert peak_cart[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert peak_cart[0, 2] == pytest.approx(0.0, abs=1e-12)
    assert abs(peak_cart[0, 1]) == pytest.approx(0.3, abs=1e-6)
    np.testing.assert_allclose(peak_cart[1], 0.0, atol=1e-12)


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


@pytest.mark.parametrize(
    ("result", "kwargs", "match"),
    [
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
    ],
)
def test_write_vibrational_modes_validation_errors(
    tmp_path: Path, result: dict, kwargs: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        write_vibrational_modes(h2_atoms(axis="z"), result, tmp_path, **kwargs)


def test_scaled_mode_validation_and_all_fixed() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _scaled_mode(np.zeros(3), [], 2, 0.2, 0)
    with pytest.raises(ValueError, match="duplicate"):
        _scaled_mode(np.ones(6), [0, 0], 2, 0.2, 0)
    zero_disp = _scaled_mode(np.ones(6), [0, 1], 2, 0.2, 0, fixed=np.array([0, 1], dtype=int))
    assert zero_disp is None

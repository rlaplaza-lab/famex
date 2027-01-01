"""Tests for famex.core.file_io module."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from famex.core.file_io import (
    _sanitize_atoms_for_write,
    atomic_write_json,
    to_json_safe,
    write_atoms_safely,
    write_trajectory_safely,
)
from tests.helpers import water_c2v_atoms

_WRITE_IO_EXCEPTION_CASES = [
    (OSError, "Permission denied"),
    (ValueError, "Invalid data"),
    (TypeError, "Type error"),
]
_WRITE_CLEAN_FAILURE_CASES = [
    (ValueError, "Clean attempt also failed"),
    (TypeError, "Clean attempt also failed"),
    (KeyError, "Clean attempt also failed"),
    (OSError, "Clean attempt also failed"),
]
_WRITE_SERIALIZATION_ERRORS = [
    (ValueError, "Unsupported metadata value"),
    (TypeError, "Type error"),
    (KeyError, "Missing key"),
]
_WRITER_CASES = [
    ("single", write_atoms_safely, "structure"),
    ("trajectory", write_trajectory_safely, "trajectory"),
]


def _make_dirty_water(water_molecule: Atoms) -> Atoms:
    atoms = water_molecule.copy()
    atoms.set_masses([16.0, 2.014, 2.014])
    atoms.set_momenta([[0.1, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 0.2]])
    atoms.set_tags([1, 2, 3])
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.calc = SinglePointCalculator(atoms, energy=-12.5)
    atoms.info.update({"charge": 1, "spin": 2, "other": "dropped", "bad_obj": object()})
    return atoms


def _assert_sanitized_atoms(cleaned: Atoms, original: Atoms) -> None:
    np.testing.assert_allclose(cleaned.get_masses(), original.get_masses())
    np.testing.assert_allclose(cleaned.get_momenta(), original.get_momenta())
    np.testing.assert_array_equal(cleaned.get_tags(), [1, 2, 3])
    assert cleaned.constraints == []
    assert cleaned.calc is None
    assert cleaned.info == {"charge": 1, "spin": 2}


class TestSanitizeAtomsForWrite:
    def test_sanitize_preserves_masses_momenta_tags_and_strips_constraints(
        self, water_molecule: Atoms, h2_equilibrium_molecule: Atoms
    ) -> None:
        dirty = _make_dirty_water(water_molecule)
        _assert_sanitized_atoms(_sanitize_atoms_for_write(dirty), dirty)

        class _NoCopy:
            def copy(self):
                raise TypeError("no copy")

        bad_c = h2_equilibrium_molecule.copy()
        bad_c._constraints = [_NoCopy()]
        sanitized = _sanitize_atoms_for_write(bad_c)
        assert sanitized.constraints == []
        assert not any(sanitized.get_pbc())


class TestWriteSafely:
    @pytest.mark.parametrize(("kind", "writer", "_label"), _WRITER_CASES)
    def test_write_xyz_and_ase_format_success(
        self, water_molecule: Atoms, tmp_path: Path, kind: str, writer, _label: str
    ) -> None:
        payload = (
            water_molecule.copy()
            if kind == "single"
            else [water_molecule.copy(), water_molecule.copy()]
        )
        xyz_out = tmp_path / "nested" / "dir" / f"{kind}.xyz"
        writer(payload, str(xyz_out))
        assert xyz_out.exists()

        cif_out = tmp_path / f"{kind}.cif"
        writer(payload, cif_out, format="cif")
        assert cif_out.exists()

    @pytest.mark.parametrize(("kind", "writer", "label"), _WRITER_CASES)
    @pytest.mark.parametrize(("exception_class", "exception_msg"), _WRITE_IO_EXCEPTION_CASES)
    def test_write_xyz_errors(
        self,
        water_molecule: Atoms,
        tmp_path: Path,
        kind: str,
        writer,
        label: str,
        exception_class,
        exception_msg: str,
    ) -> None:
        payload = water_molecule.copy() if kind == "single" else [water_molecule.copy()]
        with (
            patch(
                "famex.core.file_io.write_xyz_with_metadata",
                side_effect=exception_class(exception_msg),
            ),
            pytest.raises(RuntimeError, match=f"Failed to save XYZ {label}"),
        ):
            writer(payload, tmp_path / f"{kind}.xyz")

    @pytest.mark.parametrize(("kind", "writer", "label"), _WRITER_CASES)
    def test_write_ase_oserror_and_clean_value_error_fail_without_retry(
        self, water_molecule: Atoms, tmp_path: Path, kind: str, writer, label: str
    ) -> None:
        payload = water_molecule.copy() if kind == "single" else [water_molecule.copy()]
        for exc in (OSError("Permission denied"), ValueError("Bad clean data")):
            with (
                patch("famex.core.file_io.write", side_effect=exc) as mock_w,
                pytest.raises(RuntimeError, match=f"Failed to save {label}"),
            ):
                writer(payload, tmp_path / f"{kind}.cif", format="cif")
            assert mock_w.call_count == 1

    @pytest.mark.parametrize(("kind", "writer", "_label"), _WRITER_CASES)
    @pytest.mark.parametrize(("exception_class", "exception_msg"), _WRITE_SERIALIZATION_ERRORS)
    def test_write_ase_serialization_error_retries_with_sanitized_payload(
        self,
        water_molecule: Atoms,
        tmp_path: Path,
        kind: str,
        writer,
        _label: str,
        exception_class,
        exception_msg: str,
    ) -> None:
        dirty = _make_dirty_water(water_molecule)
        payload = dirty if kind == "single" else [dirty]
        captured: list[object] = []

        def mock_write(_path, data, **_kwargs):
            captured.append(data)
            if len(captured) == 1:
                raise exception_class(exception_msg)

        with patch("famex.core.file_io.write", side_effect=mock_write):
            writer(payload, tmp_path / f"{kind}.cif", format="cif")

        assert len(captured) == 2
        cleaned = captured[1] if kind == "single" else captured[1][0]  # type: ignore[index]
        assert isinstance(cleaned, Atoms)
        _assert_sanitized_atoms(cleaned, dirty)

    @pytest.mark.parametrize(("kind", "writer", "_label"), _WRITER_CASES)
    @pytest.mark.parametrize(("exception_class", "exception_msg"), _WRITE_CLEAN_FAILURE_CASES)
    def test_write_ase_errors_with_clean_failure(
        self,
        water_molecule: Atoms,
        tmp_path: Path,
        kind: str,
        writer,
        _label: str,
        exception_class,
        exception_msg: str,
    ) -> None:
        dirty = _make_dirty_water(water_molecule)
        payload = dirty if kind == "single" else [dirty]
        call_count = 0

        def mock_write(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("First attempt failed")
            raise exception_class(exception_msg)

        with (
            patch("famex.core.file_io.write", side_effect=mock_write),
            pytest.raises(RuntimeError, match="Clean attempt also failed"),
        ):
            writer(payload, tmp_path / f"{kind}.cif", format="cif")
        assert call_count == 2

    def test_write_atoms_safely_gzip_and_periodic_rejection(self, tmp_path: Path) -> None:
        for idx, fmt in enumerate((None, "xyz")):
            gz_path = tmp_path / f"water_{idx}.xyz.gz"
            write_atoms_safely(water_c2v_atoms(), gz_path, format=fmt)
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                assert "O" in fh.read()

        periodic = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[10, 10, 10], pbc=True)
        with pytest.raises(ValueError, match="write_atoms_safely.*non-periodic"):
            write_atoms_safely(periodic, tmp_path / "p.traj")


def test_to_json_safe_and_atomic_write_json(tmp_path: Path) -> None:
    payload = {
        "int": np.int64(7),
        "nan": float("nan"),
        "inf": np.float64(np.inf),
        "arr": np.array([1.0, np.nan]),
        "zero_d_nan": np.array(np.nan),
        "zero_d_str": np.array("hello"),
        "complex": np.array([1 + 2j]),
        "path": tmp_path / "a.xyz",
        "tags": {1, 2},
    }
    safe = to_json_safe(payload)
    assert safe["int"] == 7
    assert safe["nan"] is None
    assert safe["inf"] is None
    assert safe["arr"] == [1.0, None]
    assert sorted(safe["tags"]) == [1, 2]
    assert safe["zero_d_nan"] is None
    assert safe["zero_d_str"] == "hello"
    assert json.dumps(safe["complex"], allow_nan=False) == '["(1+2j)"]'
    assert to_json_safe({"b", "a"}) == ["a", "b"]

    out = atomic_write_json(tmp_path / "out.json", payload)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["int"] == 7
    assert loaded["nan"] is None


def test_to_json_safe_rejects_colliding_stringified_keys() -> None:
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        to_json_safe({1: "a", "1": "b"})


def test_write_atoms_safely_rolls_back_append_on_oserror(tmp_path: Path) -> None:
    from unittest.mock import patch

    target = tmp_path / "traj.pdb"
    initial = b"HEADER initial\n"
    target.write_bytes(initial)

    def _partial_fail(dest: str, *_args: object, **_kwargs: object) -> None:
        with open(dest, "ab") as handle:
            handle.write(b"CORRUPT")
        raise OSError("disk full")

    with (
        patch("famex.core.file_io.write", side_effect=_partial_fail),
        pytest.raises(RuntimeError, match="disk full"),
    ):
        write_atoms_safely(Atoms("H", positions=[[0, 0, 0]]), target, append=True)
    assert target.read_bytes() == initial

    # XYZ append=True failures roll back partial trailing bytes via write_output_target.
    xyz_target = tmp_path / "traj.xyz"
    xyz_initial = b"1\nframe0\nH 0 0 0\n"
    xyz_target.write_bytes(xyz_initial)

    def _xyz_partial_fail(dest: str, _payload: object, **_kwargs: object) -> None:
        with open(dest, "ab") as handle:
            handle.write(b"PARTIAL")
        raise OSError("xyz disk full")

    with (
        patch("famex.io.xyz_io.ase_write", side_effect=_xyz_partial_fail),
        pytest.raises(RuntimeError, match="xyz disk full"),
    ):
        write_atoms_safely(Atoms("H", positions=[[0, 0, 0]]), xyz_target, append=True)
    assert xyz_target.read_bytes() == xyz_initial

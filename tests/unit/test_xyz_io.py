from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write as ase_write

from famex.io.geometry import Geometry
from famex.io.xyz_io import (
    format_xyz_comment,
    parse_xyz_comment,
    read_xyz_with_metadata,
    validate_xyz_structure,
    write_xyz_with_metadata,
)


class TestParseXYZComment:
    @pytest.mark.parametrize(
        ("comment", "expected"),
        [
            ("charge=0 spin=1", {"charge": 0, "spin": 1}),
            ("charge=+1 spin=2 energy=-123.45", {"charge": 1, "spin": 2, "energy": -123.45}),
            ("charge=-1 energy=-456.789", {"charge": -1, "energy": -456.789}),
            ("energy=1.23e-4 charge=0", {"energy": 1.23e-4, "charge": 0}),
            ("Some text charge=2 spin=4 energy=-100.0", {"charge": 2, "spin": 4, "energy": -100.0}),
            ("", {}),
            ("Just some text without metadata", {}),
        ],
        ids=["basic", "with_energy", "partial", "reordered", "with_text", "empty", "no_metadata"],
    )
    def test_parse_variations(self, comment, expected):
        result = parse_xyz_comment(comment)
        assert result == expected


class TestFormatXYZComment:
    @pytest.mark.parametrize(
        ("obj_type", "info", "charge_attr", "mult_attr", "energy", "expected"),
        [
            ("atoms", {"charge": 0, "spin": 1}, None, None, None, "charge=0 spin=1"),
            (
                "atoms",
                {"charge": 1, "spin": 2},
                None,
                None,
                -123.45,
                "charge=1 spin=2 energy=-123.450000",
            ),
            ("geometry", None, 0, 1, None, "charge=0 spin=1"),
            ("atoms", {}, None, None, None, "FAMEX structure"),
            (
                "atoms",
                {"charge": 0, "spin": 1},
                2,
                3,
                None,
                "charge=2 spin=3",
            ),  # Attributes override
        ],
        ids=[
            "atoms_basic",
            "atoms_with_energy",
            "geometry",
            "atoms_no_metadata",
            "atoms_attr_override",
        ],
    )
    def test_format_variations(self, obj_type, info, charge_attr, mult_attr, energy, expected):
        if obj_type == "atoms":
            obj = Atoms("H2")
            if info:
                obj.info = info
            if charge_attr is not None:
                obj.charge = charge_attr
            if mult_attr is not None:
                obj.mult = mult_attr
        else:
            obj = Geometry(
                ["H", "H"],
                positions=[[0, 0, 0], [0, 0, 0.74]],
                charge=charge_attr or 0,
                mult=mult_attr or 1,
            )

        kwargs = {"energy": energy} if energy is not None else {}
        result = format_xyz_comment(obj, **kwargs)
        assert result == expected


class TestValidateXYZStructure:
    def test_validate_valid_structure(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        issues = validate_xyz_structure(atoms)
        assert issues == []

    @pytest.mark.parametrize(
        ("atoms_factory", "expected_msg"),
        [
            (lambda: Atoms(), "Structure has no atoms"),
            (
                lambda: Atoms("H2", positions=[[0, 0, 0], [np.nan, 0, 0.74]]),
                "NaN coordinates detected",
            ),
            (
                lambda: Atoms("H2", positions=[[0, 0, 0], [np.inf, 0, 0.74]]),
                "Infinite coordinates detected",
            ),
            (
                lambda: Atoms("H2", positions=[[0, 0, 0], [0, 0, 2000.0]]),
                "Very large coordinates detected",
            ),
            (lambda: Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.01]]), "Atoms very close together"),
        ],
        ids=["no_atoms", "nan_coords", "inf_coords", "large_coords", "close_atoms"],
    )
    def test_validate_coordinate_errors(self, atoms_factory, expected_msg):
        atoms = atoms_factory()
        issues = validate_xyz_structure(atoms)
        assert any(expected_msg in issue for issue in issues)

    def test_validate_strict_independent_and_non_int_metadata(self):
        atoms_spin_only = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms_spin_only.info = {"spin": 0}
        assert any(
            "Invalid spin multiplicity" in msg
            for msg in validate_xyz_structure(atoms_spin_only, strict=True)
        )

        atoms_charge_only = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms_charge_only.info = {"charge": 250}
        assert any(
            "Unusual charge" in msg
            for msg in validate_xyz_structure(atoms_charge_only, strict=True)
        )

        atoms_non_int = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms_non_int.info = {"charge": "bad", "spin": "bad"}
        issues = validate_xyz_structure(atoms_non_int, strict=True)
        assert any("Invalid spin multiplicity" in msg for msg in issues)
        assert any("Invalid charge" in msg for msg in issues)


class TestReadXYZWithMetadata:
    @pytest.mark.parametrize(
        ("comment", "expected_cm"),
        [("charge=0 spin=1", (0, 1)), ("Some comment", (0, 1))],
    )
    def test_read_single_frame_with_or_without_metadata(self, tmp_path, comment, expected_cm):
        temp_file = tmp_path / "test.xyz"
        temp_file.write_text(f"2\n{comment}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8")
        geom = read_xyz_with_metadata(str(temp_file))
        assert isinstance(geom, Geometry)
        assert (len(geom), geom.charge, geom.mult) == (2, *expected_cm)

    def test_read_multi_frame(self, tmp_path: Path):
        xyz_content = (
            "2\ncharge=0 spin=1\nH  0.0  0.0  0.0\nH  0.0  0.0  0.74\n"
            "2\ncharge=1 spin=2\nH  0.0  0.0  0.0\nH  0.0  0.0  0.80\n"
            "2\ncharge=2 spin=3\nH  0.0  0.0  0.0\nH  0.0  0.0  0.85\n"
        )
        temp_file = tmp_path / "multi.xyz"
        temp_file.write_text(xyz_content, encoding="utf-8")

        geom = read_xyz_with_metadata(temp_file, frame="first")
        assert isinstance(geom, Geometry) and geom.charge == 0
        assert read_xyz_with_metadata(temp_file, frame="last").charge == 2
        assert read_xyz_with_metadata(temp_file).charge == 2

        geoms = read_xyz_with_metadata(temp_file, frame="all")
        assert isinstance(geoms, list) and len(geoms) == 3 and geoms[1].charge == 1
        assert read_xyz_with_metadata(temp_file, frame=1).charge == 1

    def test_read_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            read_xyz_with_metadata("nonexistent.xyz")

    def test_read_syncs_charge_and_mult_from_comment_metadata(self, tmp_path):
        xyz_content = """2
molecule: charge=-2 spin=3 energy=-4.25
H  0.0  0.0  0.0
H  0.0  0.0  0.74
"""
        temp_file = tmp_path / "comment_meta.xyz"
        temp_file.write_text(xyz_content)

        geom = read_xyz_with_metadata(temp_file)
        assert isinstance(geom, Geometry)
        assert geom.charge == -2
        assert geom.mult == 3
        assert geom.energy == pytest.approx(-4.25)

    def test_read_invalid_frame_index(self, tmp_path: Path):
        temp_file = tmp_path / "single.xyz"
        temp_file.write_text("2\ncharge=0 spin=1\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Frame index 5 out of range"):
            read_xyz_with_metadata(temp_file, frame=5)

    @pytest.mark.parametrize(
        ("comment", "match"),
        [
            ("molecule: charge=1.5 spin=1", "Invalid charge"),
            ("molecule: charge=0 spin=1.5", "Invalid spin multiplicity"),
            ("molecule: charge=0 spin=-1", "Invalid spin multiplicity"),
            ("molecule: charge=0 spin=0", "Invalid spin multiplicity"),
        ],
    )
    def test_read_strict_rejects_invalid_comment_charge_spin(
        self, tmp_path: Path, comment: str, match: str
    ) -> None:
        xyz_path = tmp_path / "invalid_comment.xyz"
        xyz_path.write_text(f"2\n{comment}\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            read_xyz_with_metadata(xyz_path, strict=True)


class TestWriteXYZWithMetadata:
    @pytest.mark.parametrize(
        ("obj_type", "info", "energy", "expected_comment"),
        [
            ("atoms", {"charge": 0, "spin": 1}, None, "charge=0 spin=1"),
            ("atoms", {"charge": 1, "spin": 2}, -123.45, "charge=1 spin=2 energy=-123.450000"),
            ("geometry", None, None, "charge=0 spin=1"),
        ],
        ids=["atoms_basic", "atoms_with_energy", "geometry"],
    )
    def test_write_variations(self, tmp_path: Path, obj_type, info, energy, expected_comment):
        if obj_type == "atoms":
            obj = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
            if info:
                obj.info = info
        else:
            obj = Geometry(["H", "H"], positions=[[0, 0, 0], [0, 0, 0.74]], charge=0, mult=1)

        temp_file = tmp_path / "var.xyz"
        kwargs = {"energy": energy} if energy is not None else {}
        write_xyz_with_metadata(obj, temp_file, **kwargs)

        lines = temp_file.read_text(encoding="utf-8").strip().split("\n")
        assert lines[0] == "2"
        assert expected_comment in lines[1]
        if obj_type == "atoms":
            assert "H" in lines[2]

    def test_write_trajectory(self, tmp_path: Path):
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms1.info = {"charge": 0, "spin": 1}
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.80]])
        atoms2.info = {"charge": 1, "spin": 2}

        temp_file = tmp_path / "traj.xyz"
        write_xyz_with_metadata([atoms1, atoms2], temp_file)

        lines = temp_file.read_text(encoding="utf-8").strip().split("\n")
        assert lines[0] == "2" and "charge=0 spin=1" in lines[1]
        assert lines[4] == "2" and "charge=1 spin=2" in lines[5]

    def test_write_no_metadata(self, tmp_path: Path):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        temp_file = tmp_path / "nometa.xyz"
        write_xyz_with_metadata(atoms, temp_file)
        assert "FAMEX structure" in temp_file.read_text(encoding="utf-8").splitlines()[1]


class TestXYZRoundTrip:
    def test_round_trip_metadata_preservation(self, tmp_path: Path):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms.info = {"charge": 1, "spin": 2}
        temp_file = tmp_path / "rt.xyz"
        write_xyz_with_metadata(atoms, temp_file, energy=-123.45)

        geom = read_xyz_with_metadata(temp_file)
        assert isinstance(geom, Geometry)
        assert (geom.charge, geom.mult, len(geom)) == (1, 2, 2)
        assert geom.energy == pytest.approx(-123.45)

    def test_round_trip_geometry_object(self, tmp_path: Path):
        geom1 = Geometry(["H", "H"], positions=[[0, 0, 0], [0, 0, 0.74]], charge=0, mult=1)
        temp_file = tmp_path / "rt_geom.xyz"
        write_xyz_with_metadata(geom1, temp_file)

        geom2 = read_xyz_with_metadata(temp_file)
        assert isinstance(geom2, Geometry)
        assert (geom2.charge, geom2.mult, len(geom2)) == (0, 1, 2)
        np.testing.assert_array_almost_equal(geom1.get_positions(), geom2.get_positions())

    def test_round_trip_syncs_stale_info_charge_mult_and_energy(self, tmp_path):
        geom = Geometry(["H", "H"], positions=[[0, 0, 0], [0, 0, 0.74]], charge=2, mult=3)
        geom.info["charge"] = 0
        geom.info["spin"] = 1
        geom.info["energy"] = -99.0
        out = tmp_path / "synced.xyz"

        write_xyz_with_metadata(geom, out, energy=-1.25)
        loaded = read_xyz_with_metadata(out)
        assert isinstance(loaded, Geometry)
        assert loaded.charge == 2
        assert loaded.mult == 3
        assert loaded.info["charge"] == 2
        assert loaded.info["spin"] == 3
        assert loaded.energy == pytest.approx(-1.25)
        assert loaded.info["energy"] == pytest.approx(-1.25)

    def test_read_prefers_comment_charge_spin_over_stale_extxyz_header(self, tmp_path):
        from famex.core.charge_spin import extract_charge_spin_from_atoms

        xyz_path = tmp_path / "stale_header.xyz"
        xyz_path.write_text(
            '2\nProperties=species:S:1:pos:R:3 charge=0 spin=1 comment="charge=-1 spin=2"\n'
            "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
            encoding="utf-8",
        )
        loaded = read_xyz_with_metadata(xyz_path)
        assert isinstance(loaded, Geometry)
        assert (loaded.charge, loaded.mult) == (-1, 2)
        assert (loaded.info["charge"], loaded.info["spin"]) == (-1, 2)

        # Regression: comment spin=0 must clear _mult_explicit so extractor returns spin=0.
        spin0_path = tmp_path / "stale_spin0.xyz"
        spin0_path.write_text(
            '2\nProperties=species:S:1:pos:R:3 charge=0 spin=1 comment="spin=0"\n'
            "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
            encoding="utf-8",
        )
        loaded_zero = read_xyz_with_metadata(spin0_path)
        assert isinstance(loaded_zero, Geometry)
        assert loaded_zero._mult_explicit is False
        assert extract_charge_spin_from_atoms(loaded_zero) == (0, 0)

    @pytest.mark.parametrize("bad_frame", [True, False])
    def test_read_rejects_bool_frame(self, tmp_path, bad_frame):
        xyz_path = tmp_path / "bool_frame.xyz"
        xyz_path.write_text("2\ncharge=0 spin=1\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid frame selection"):
            read_xyz_with_metadata(xyz_path, frame=bad_frame)


class TestBackwardCompatibility:
    def test_read_ase_written_xyz(self, tmp_path: Path):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        temp_file = tmp_path / "ase.xyz"
        ase_write(str(temp_file), atoms)

        geom = read_xyz_with_metadata(temp_file)
        assert isinstance(geom, Geometry)
        assert (len(geom), geom.charge, geom.mult) == (2, 0, 1)


def test_xyz_write_never_triggers_live_calculator_evaluation(tmp_path: Path) -> None:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.calculators.singlepoint import SinglePointCalculator

    class _ExplodingCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            raise AssertionError("Writing XYZ must never invoke live calculator evaluation!")

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.calc = _ExplodingCalc()
    out = tmp_path / "no_eval.xyz"
    write_xyz_with_metadata(atoms, str(out))
    assert out.exists()

    atoms_cached = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms_cached.calc = SinglePointCalculator(atoms_cached, energy=-4.25)
    out_cached = tmp_path / "cached.xyz"
    write_xyz_with_metadata(atoms_cached, str(out_cached))
    assert "-4.25" in out_cached.read_text(encoding="utf-8")


def test_xyz_io_contract_np_int64_freetext_strict_and_unknown_type(tmp_path: Path) -> None:
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.info["comment"] = "my free text note"
    atoms.info["charge"] = 1
    atoms.info["spin"] = 2

    out = tmp_path / "roundtrip.xyz"
    write_xyz_with_metadata(atoms, str(out))
    loaded = read_xyz_with_metadata(str(out), index=np.int64(0))
    assert isinstance(loaded, Atoms)
    assert "my free text note" in str(loaded.info.get("comment", ""))
    assert loaded.info["charge"] == 1 and loaded.info["spin"] == 2

    bad_xyz = tmp_path / "bad_meta.xyz"
    bad_xyz.write_text("1\ncharge=notanint spin=1\nH 0.0 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="charge"):
        read_xyz_with_metadata(str(bad_xyz), strict=True)

    weird = tmp_path / "weird.nonexistent_ext_xyz123"
    weird.write_text("not a molecule\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_xyz_with_metadata(str(weird))


def test_xyz_io_no_internal_stamp_leak(tmp_path: Path) -> None:
    from famex.core.charge_spin import (
        DEFAULT_STAMPED_CHARGE_KEY,
        DEFAULT_STAMPED_SPIN_KEY,
        sync_atoms_charge_spin,
    )

    # Internal _famex_* sentinel keys must never be serialized to XYZ files, and stamped
    # non-default (charge, spin) on Geometry must not be overwritten with stale (0, 1).
    geom = Geometry(["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])
    sync_atoms_charge_spin(geom, 1, 2, charge_present=False, spin_present=False)
    out = tmp_path / "clean.xyz"
    write_xyz_with_metadata(geom, str(out))
    text = out.read_text(encoding="utf-8")
    assert DEFAULT_STAMPED_CHARGE_KEY not in text and DEFAULT_STAMPED_SPIN_KEY not in text
    assert "charge=1 spin=2" in text
    loaded = read_xyz_with_metadata(str(out))
    assert isinstance(loaded, Atoms)
    assert loaded.info["charge"] == 1 and loaded.info["spin"] == 2


def test_xyz_quoted_attrs_append_and_strips_cell(tmp_path: Path) -> None:
    extxyz = tmp_path / "quoted.xyz"
    extxyz.write_text(
        '1\nProperties=species:S:1:pos:R:3 charge=0 spin=1 note="charge=99 spin=5"\nH 0 0 0\n',
        encoding="utf-8",
    )
    geom = read_xyz_with_metadata(extxyz)
    assert isinstance(geom, Geometry) and (geom.charge, geom.mult) == (0, 1)

    traj = tmp_path / "appended.xyz"
    a1 = Atoms("H", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=False)
    write_xyz_with_metadata(a1, traj)
    write_xyz_with_metadata(Atoms("H", positions=[[1, 0, 0]]), traj, append=True)
    assert "Lattice=" not in traj.read_text(encoding="utf-8")
    frames = read_xyz_with_metadata(traj, index=":")
    assert isinstance(frames, list) and len(frames) == 2

    # Regression: quoted key=value tokens must not leak into parse_xyz_comment or mutate on charge sync.
    assert parse_xyz_comment('note="charge=99" spin=1') == {"spin": 1}
    g = Geometry(["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]])
    g.info["comment"] = 'note="charge=99" charge=0 spin=1'
    g.charge = 2
    assert g.info["comment"] == 'note="charge=99" charge=2 spin=1'

    # Regression: negative-start XYZ slices with positive stop must not misalign frame comments.
    multi = tmp_path / "six_frames.xyz"
    multi.write_text(
        "".join(f"1\nenergy={-0.5 - i:.1f}\nH {i}.0 0.0 0.0\n" for i in range(6)),
        encoding="utf-8",
    )
    sliced = read_xyz_with_metadata(multi, index="-4:5:2")
    assert isinstance(sliced, list) and len(sliced) == 2
    assert sliced[0].energy == pytest.approx(-2.5) and sliced[1].energy == pytest.approx(-4.5)

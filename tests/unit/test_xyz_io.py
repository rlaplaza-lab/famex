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
from tests.helpers import h2_atoms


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
    def test_format_variations(self):
        cases = [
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
            ("atoms", {"charge": 0, "spin": 1}, 2, 3, None, "charge=2 spin=3"),
        ]
        for obj_type, info, charge_attr, mult_attr, energy, expected in cases:
            if obj_type == "atoms":
                obj: Atoms = Atoms("H2")
                if info:
                    obj.info = info
                if charge_attr is not None:
                    obj.charge = charge_attr  # type: ignore[attr-defined]
                if mult_attr is not None:
                    obj.mult = mult_attr  # type: ignore[attr-defined]
            else:
                obj = Geometry(
                    ["H", "H"],
                    positions=[[0, 0, 0], [0, 0, 0.74]],
                    charge=charge_attr or 0,
                    mult=mult_attr or 1,
                )
            kwargs = {"energy": energy} if energy is not None else {}
            assert format_xyz_comment(obj, **kwargs) == expected


class TestValidateXYZStructure:
    def test_validate_valid_structure(self):
        assert validate_xyz_structure(h2_atoms(axis="z")) == []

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
            (lambda: h2_atoms(2000.0, axis="z"), "Very large coordinates detected"),
            (lambda: h2_atoms(0.01, axis="z"), "Atoms very close together"),
        ],
        ids=["no_atoms", "nan_coords", "inf_coords", "large_coords", "close_atoms"],
    )
    def test_validate_coordinate_errors(self, atoms_factory, expected_msg):
        issues = validate_xyz_structure(atoms_factory())
        assert any(expected_msg in issue for issue in issues)

    @pytest.mark.parametrize(
        ("info", "expected_msgs"),
        [
            ({"spin": 0}, ["Invalid spin multiplicity"]),
            ({"charge": 250}, ["Unusual charge"]),
            ({"charge": "bad", "spin": "bad"}, ["Invalid spin multiplicity", "Invalid charge"]),
        ],
    )
    def test_validate_strict_independent_and_non_int_metadata(self, info, expected_msgs):
        atoms = h2_atoms(axis="z")
        atoms.info = info
        issues = validate_xyz_structure(atoms, strict=True)
        for msg in expected_msgs:
            assert any(msg in issue for issue in issues)


class TestReadXYZWithMetadata:
    @pytest.mark.parametrize(
        ("comment", "expected_cm", "expected_energy"),
        [
            ("charge=0 spin=1", (0, 1), None),
            ("Some comment", (0, 1), None),
            ("molecule: charge=-2 spin=3 energy=-4.25", (-2, 3), -4.25),
        ],
    )
    def test_read_single_frame_with_or_without_metadata(
        self,
        tmp_path: Path,
        comment: str,
        expected_cm: tuple[int, int],
        expected_energy: float | None,
    ) -> None:
        temp_file = tmp_path / "test.xyz"
        temp_file.write_text(f"2\n{comment}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8")
        geom = read_xyz_with_metadata(str(temp_file))
        assert isinstance(geom, Geometry)
        assert (len(geom), geom.charge, geom.mult) == (2, *expected_cm)
        if expected_energy is not None:
            assert geom.energy == pytest.approx(expected_energy)

    def test_read_multi_frame(self, tmp_path: Path):
        xyz_content = (
            "2\ncharge=0 spin=1\nH  0.0  0.0  0.0\nH  0.0  0.0  0.74\n"
            "2\ncharge=1 spin=2\nH  0.0  0.0  0.0\nH  0.0  0.0  0.80\n"
            "2\ncharge=2 spin=3\nH  0.0  0.0  0.0\nH  0.0  0.0  0.85\n"
        )
        temp_file = tmp_path / "multi.xyz"
        temp_file.write_text(xyz_content, encoding="utf-8")

        geom = read_xyz_with_metadata(temp_file, frame="first")
        assert isinstance(geom, Geometry)
        assert geom.charge == 0
        assert read_xyz_with_metadata(temp_file, frame="last").charge == 2
        assert read_xyz_with_metadata(temp_file).charge == 2

        geoms = read_xyz_with_metadata(temp_file, frame="all")
        assert isinstance(geoms, list)
        assert len(geoms) == 3
        assert geoms[1].charge == 1
        assert read_xyz_with_metadata(temp_file, frame=1).charge == 1

    def test_read_errors_and_invalid_frames(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="nonexistent.xyz|No such file|not found"):
            read_xyz_with_metadata("nonexistent.xyz")
        temp_file = tmp_path / "single.xyz"
        temp_file.write_text("2\ncharge=0 spin=1\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Frame index 5 out of range"):
            read_xyz_with_metadata(temp_file, frame=5)
        for bad_frame in (True, False):
            with pytest.raises(ValueError, match="Invalid frame selection"):
                read_xyz_with_metadata(temp_file, frame=bad_frame)

    @pytest.mark.parametrize(
        ("comment", "match"),
        [
            ("molecule: charge=1.5 spin=1", "Invalid charge"),
            ("molecule: charge=0 spin=1.5", "Invalid spin multiplicity"),
            ("molecule: charge=0 spin=-1", "Invalid spin multiplicity"),
            ("molecule: charge=0 spin=0", "Invalid spin multiplicity"),
            ("Properties=species:S:1:pos:R:3 charge=0 spin=0", "Invalid spin multiplicity"),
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
            ("atoms", {}, None, "FAMEX structure"),
            ("geometry", None, None, "charge=0 spin=1"),
        ],
        ids=["atoms_basic", "atoms_with_energy", "atoms_no_metadata", "geometry"],
    )
    def test_write_variations(self, tmp_path: Path, obj_type, info, energy, expected_comment):
        if obj_type == "atoms":
            obj = h2_atoms(axis="z")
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

    def test_write_trajectory_and_energy_validation(self, tmp_path: Path):
        a, b = h2_atoms(0.74, axis="z"), h2_atoms(0.85, axis="z")
        a.info = {"charge": 0, "spin": 1}
        b.info = {"charge": 1, "spin": 2}

        traj = tmp_path / "traj.xyz"
        write_xyz_with_metadata([a, b], traj)
        lines = traj.read_text(encoding="utf-8").strip().split("\n")
        assert lines[0] == "2"
        assert "charge=0 spin=1" in lines[1]
        assert lines[4] == "2"
        assert "charge=1 spin=2" in lines[5]

        out = tmp_path / "multi_energy.xyz"
        with pytest.raises(ValueError, match="per-frame energy sequence"):
            write_xyz_with_metadata([a, b], out, energy=-99.0)
        with pytest.raises(ValueError, match="Expected 2 energies"):
            write_xyz_with_metadata([a, b], out, energy=[-1.0])

        for energies in ([-1.0, -2.0], np.array([-1.5, -2.5])):
            write_xyz_with_metadata([a, b], out, energy=energies)
            frames = read_xyz_with_metadata(out, frame="all")
            assert isinstance(frames, list)
            assert len(frames) == 2
            assert [f.energy for f in frames] == pytest.approx(list(energies))


class TestXYZRoundTrip:
    def test_round_trip_metadata_geometry_sync_and_ase_compat(self, tmp_path: Path):
        atoms = h2_atoms(axis="z")
        atoms.info = {"charge": 1, "spin": 2}
        rt = tmp_path / "rt.xyz"
        write_xyz_with_metadata(atoms, rt, energy=-123.45)
        geom = read_xyz_with_metadata(rt)
        assert isinstance(geom, Geometry)
        assert (geom.charge, geom.mult, len(geom)) == (1, 2, 2)
        assert geom.energy == pytest.approx(-123.45)

        geom1 = Geometry(["H", "H"], positions=[[0, 0, 0], [0, 0, 0.74]], charge=0, mult=1)
        rt_geom = tmp_path / "rt_geom.xyz"
        write_xyz_with_metadata(geom1, rt_geom)
        geom2 = read_xyz_with_metadata(rt_geom)
        assert isinstance(geom2, Geometry)
        assert (geom2.charge, geom2.mult, len(geom2)) == (0, 1, 2)
        np.testing.assert_array_almost_equal(geom1.get_positions(), geom2.get_positions())

        stale = Geometry(["H", "H"], positions=[[0, 0, 0], [0, 0, 0.74]], charge=2, mult=3)
        stale.info.update({"charge": 0, "spin": 1, "energy": -99.0})
        synced = tmp_path / "synced.xyz"
        write_xyz_with_metadata(stale, synced, energy=-1.25)
        loaded = read_xyz_with_metadata(synced)
        assert isinstance(loaded, Geometry)
        assert (loaded.charge, loaded.mult) == (2, 3)
        assert (loaded.info["charge"], loaded.info["spin"]) == (2, 3)
        assert loaded.energy == pytest.approx(-1.25)
        assert loaded.info["energy"] == pytest.approx(-1.25)

        ase_file = tmp_path / "ase.xyz"
        ase_write(str(ase_file), h2_atoms(axis="z"))
        ase_geom = read_xyz_with_metadata(ase_file)
        assert isinstance(ase_geom, Geometry)
        assert (len(ase_geom), ase_geom.charge, ase_geom.mult) == (2, 0, 1)

    def test_extxyz_header_charge_spin_not_clobbered_by_comment_and_stale_forces_refreshed(
        self, tmp_path: Path
    ) -> None:
        from ase.calculators.singlepoint import SinglePointCalculator

        from famex.core.charge_spin import extract_charge_spin_from_atoms

        # Extxyz header precedence vs comment="..." fallback (including spin=0).
        for name, header, expected_cm, check_spin0 in (
            ("header_wins.xyz", 'charge=0 spin=1 comment="charge=-1 spin=2"', (0, 1), False),
            ("comment_fallback.xyz", 'comment="charge=-1 spin=2"', (-1, 2), False),
            ("comment_spin0.xyz", 'charge=0 comment="spin=0"', (0, 0), True),
        ):
            p = tmp_path / name
            p.write_text(
                f"2\nProperties=species:S:1:pos:R:3 {header}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
                encoding="utf-8",
            )
            loaded = read_xyz_with_metadata(p)
            assert isinstance(loaded, Geometry)
            if check_spin0:
                assert loaded._mult_explicit is False
                assert extract_charge_spin_from_atoms(loaded) == expected_cm
            else:
                assert (loaded.charge, loaded.mult) == expected_cm
                assert (loaded.info["charge"], loaded.info["spin"]) == expected_cm

        # write_xyz_with_metadata refreshes stale arrays["forces"] from _forces / cached calc.
        fresh = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]])
        geom = Geometry(["H", "H"], positions=[[0, 0, 0], [0, 0, 0.74]])
        geom._forces = fresh.copy()
        atoms_spc = h2_atoms(axis="z")
        atoms_spc.calc = SinglePointCalculator(atoms_spc, energy=-1.0, forces=fresh)
        for name, obj in (("refreshed_forces.xyz", geom), ("refreshed_spc_forces.xyz", atoms_spc)):
            obj.arrays["forces"] = np.full((2, 3), 9.0)
            out_f = tmp_path / name
            write_xyz_with_metadata(obj, out_f)
            reloaded = read_xyz_with_metadata(out_f)
            assert isinstance(reloaded, Geometry)
            assert reloaded._forces is not None
            np.testing.assert_allclose(reloaded._forces, fresh, atol=1e-8)


def test_xyz_write_never_triggers_live_calculator_evaluation(tmp_path: Path) -> None:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.calculators.singlepoint import SinglePointCalculator

    class _ExplodingCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            raise AssertionError("Writing XYZ must never invoke live calculator evaluation!")

    atoms = h2_atoms()
    atoms.calc = _ExplodingCalc()
    out = tmp_path / "no_eval.xyz"
    write_xyz_with_metadata(atoms, str(out))
    assert out.exists()

    atoms_cached = h2_atoms()
    atoms_cached.calc = SinglePointCalculator(atoms_cached, energy=-4.25)
    out_cached = tmp_path / "cached.xyz"
    write_xyz_with_metadata(atoms_cached, str(out_cached))
    assert "-4.25" in out_cached.read_text(encoding="utf-8")


def test_xyz_io_contract_np_int64_freetext_strict_and_unknown_type(tmp_path: Path) -> None:
    atoms = h2_atoms()
    atoms.info["comment"] = "my free text note"
    atoms.info["charge"] = 1
    atoms.info["spin"] = 2

    out = tmp_path / "roundtrip.xyz"
    write_xyz_with_metadata(atoms, str(out))
    loaded = read_xyz_with_metadata(str(out), index=np.int64(0))
    assert isinstance(loaded, Atoms)
    assert "my free text note" in str(loaded.info.get("comment", ""))
    assert loaded.info["charge"] == 1
    assert loaded.info["spin"] == 2

    bad_xyz = tmp_path / "bad_meta.xyz"
    bad_xyz.write_text("1\ncharge=notanint spin=1\nH 0.0 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="charge"):
        read_xyz_with_metadata(str(bad_xyz), strict=True)

    weird = tmp_path / "weird.nonexistent_ext_xyz123"
    weird.write_text("not a molecule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to read XYZ file"):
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
    assert DEFAULT_STAMPED_CHARGE_KEY not in text
    assert DEFAULT_STAMPED_SPIN_KEY not in text
    assert "charge=1 spin=2" in text
    loaded = read_xyz_with_metadata(str(out))
    assert isinstance(loaded, Atoms)
    assert loaded.info["charge"] == 1
    assert loaded.info["spin"] == 2


def test_xyz_quoted_attrs_append_and_strips_cell(tmp_path: Path) -> None:
    extxyz = tmp_path / "quoted.xyz"
    extxyz.write_text(
        '1\nProperties=species:S:1:pos:R:3 charge=0 spin=1 note="charge=99 spin=5"\nH 0 0 0\n',
        encoding="utf-8",
    )
    geom = read_xyz_with_metadata(extxyz)
    assert isinstance(geom, Geometry)
    assert (geom.charge, geom.mult) == (0, 1)

    traj = tmp_path / "appended.xyz"
    a1 = Atoms("H", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=False)
    write_xyz_with_metadata(a1, traj)
    write_xyz_with_metadata(Atoms("H", positions=[[1, 0, 0]]), traj, append=True)
    assert "Lattice=" not in traj.read_text(encoding="utf-8")
    frames = read_xyz_with_metadata(traj, index=":")
    assert isinstance(frames, list)
    assert len(frames) == 2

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
    assert isinstance(sliced, list)
    assert len(sliced) == 2
    assert sliced[0].energy == pytest.approx(-2.5)
    assert sliced[1].energy == pytest.approx(-4.5)

    # Trailing blank lines at EOF are harmless and must succeed.
    trailing_blanks = tmp_path / "trailing.xyz"
    trailing_blanks.write_text("2\nenergy=-1.5\nH 0 0 0\nH 0 0 0.74\n\n\n", encoding="utf-8")
    g_trailing = read_xyz_with_metadata(trailing_blanks, frame="last")
    assert isinstance(g_trailing, Geometry)
    assert g_trailing.energy == pytest.approx(-1.5)


@pytest.mark.parametrize(
    "selector_kwargs",
    [
        {"frame": "first"},
        {"frame": "last"},
        {"frame": "all"},
        {"frame": 0},
        {"index": -1},
        {"index": "0:1"},
        {"index": ":"},
    ],
    ids=[
        "frame_first",
        "frame_last",
        "frame_all",
        "frame_0",
        "index_neg1",
        "index_0_1",
        "index_colon",
    ],
)
def test_read_xyz_rejects_blank_line_separated_frames_across_selectors(
    tmp_path: Path, selector_kwargs: dict[str, object]
) -> None:
    blank_sep = tmp_path / "blank_sep.xyz"
    blank_sep.write_text(
        "2\nenergy=-1.0\nH 0 0 0\nH 0 0 0.74\n\n2\nenergy=-2.0\nH 0 0 0\nH 0 0 0.90\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Blank line separates XYZ frames"):
        read_xyz_with_metadata(blank_sep, **selector_kwargs)  # type: ignore[arg-type]


def test_xyz_comment_roundtrip_strips_metadata_prefix_and_omits_synthetic_comment(
    tmp_path: Path,
) -> None:
    atoms = h2_atoms(axis="z")
    atoms.info.update({"charge": 1, "spin": 2, "comment": "scan point"})

    # ExtXYZ round-trip preserves exact free-text comment without leaking metadata prefix.
    ext_path = tmp_path / "scan_ext.xyz"
    write_xyz_with_metadata(atoms, ext_path, energy=-4.25)
    geom_ext = read_xyz_with_metadata(ext_path)
    assert isinstance(geom_ext, Geometry)
    assert geom_ext.info.get("comment") == "scan point"
    assert geom_ext.charge == 1
    assert geom_ext.mult == 2
    assert geom_ext.energy == pytest.approx(-4.25)

    # Plain XYZ round-trip preserves exact free-text comment without leaking metadata prefix.
    plain_comment = format_xyz_comment(atoms, energy=-4.25)
    plain_path = tmp_path / "scan_plain.xyz"
    plain_path.write_text(
        f"2\n{plain_comment}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
        encoding="utf-8",
    )
    geom_plain = read_xyz_with_metadata(plain_path)
    assert isinstance(geom_plain, Geometry)
    assert geom_plain.info.get("comment") == "scan point"
    assert geom_plain.charge == 1
    assert geom_plain.mult == 2
    assert geom_plain.energy == pytest.approx(-4.25)

    # Writing a structure with no free-text comment does not inject a synthetic info["comment"].
    no_comment_meta = h2_atoms(axis="z")
    no_comment_meta.info.update({"charge": 1, "spin": 2})
    ext_no_comment = tmp_path / "no_comment_ext.xyz"
    write_xyz_with_metadata(no_comment_meta, ext_no_comment, energy=-4.25)
    geom_no_comment_ext = read_xyz_with_metadata(ext_no_comment)
    assert isinstance(geom_no_comment_ext, Geometry)
    assert "comment" not in geom_no_comment_ext.info

    plain_no_comment = tmp_path / "no_comment_plain.xyz"
    plain_no_comment.write_text(
        f"2\n{format_xyz_comment(no_comment_meta, energy=-4.25)}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
        encoding="utf-8",
    )
    geom_no_comment_plain = read_xyz_with_metadata(plain_no_comment)
    assert isinstance(geom_no_comment_plain, Geometry)
    assert "comment" not in geom_no_comment_plain.info

    bare_path = tmp_path / "bare.xyz"
    write_xyz_with_metadata(h2_atoms(axis="z"), bare_path)
    geom_bare = read_xyz_with_metadata(bare_path)
    assert isinstance(geom_bare, Geometry)
    assert "comment" not in geom_bare.info


@pytest.mark.parametrize(
    ("name", "payload", "match"),
    [
        ("empty.xyz", b"", "Empty file"),
        ("neg_count.xyz", b"-1\ncomment\nH 0 0 0\n", "Failed to read XYZ file"),
        ("truncated.xyz", b"2\ncomment\nH 0 0 0\n", "expected 2"),
        ("nan_coord.xyz", b"1\ncomment\nH nan 0.0 0.0\n", "non-finite"),
        ("bad_elem.xyz", b"1\ncomment\nXx 0.0 0.0 0.0\n", "Xx"),
    ],
)
def test_read_xyz_rejects_malformed_inputs(
    tmp_path: Path, name: str, payload: bytes, match: str
) -> None:
    bad = tmp_path / name
    bad.write_bytes(payload)
    with pytest.raises(ValueError, match=match):
        read_xyz_with_metadata(bad)


def test_write_and_read_xyz_roundtrips_fixatoms_and_fixcartesian(tmp_path: Path) -> None:
    from ase.constraints import FixAtoms, FixCartesian

    from tests.helpers import water_simple_atoms

    atoms = water_simple_atoms()
    atoms.set_constraint(FixAtoms(indices=[0]))
    # Pre-existing move_mask array must not crash extxyz with duplicate field errors.
    atoms.new_array("move_mask", np.array([False, True, True]))
    p_fix = tmp_path / "fixed.xyz"
    write_xyz_with_metadata(atoms, p_fix)
    loaded = read_xyz_with_metadata(p_fix)
    assert isinstance(loaded, Geometry)
    assert any(isinstance(c, FixAtoms) and list(c.get_indices()) == [0] for c in loaded.constraints)

    atoms_cart = water_simple_atoms()
    atoms_cart.set_constraint(FixCartesian(1, mask=(True, False, True)))
    p_cart = tmp_path / "cart.xyz"
    write_xyz_with_metadata(atoms_cart, p_cart)
    loaded_cart = read_xyz_with_metadata(p_cart)
    assert isinstance(loaded_cart, Geometry)
    cart_constraints = [c for c in loaded_cart.constraints if isinstance(c, FixCartesian)]
    assert cart_constraints
    forces = np.ones((3, 3), dtype=float)
    for constraint in cart_constraints:
        constraint.adjust_forces(loaded_cart, forces)
    np.testing.assert_allclose(forces[0], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(forces[1], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(forces[2], [1.0, 1.0, 1.0])

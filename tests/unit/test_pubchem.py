"""PubChem import. HTTP is mocked; one fallback test embeds a SMILES string."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

import famex
from famex.cli import main
from famex.io.geometry import Geometry
from famex.io.pubchem import fetch_pubchem, parse_pubchem_query
from famex.io.reaction import load_structure_or_smiles

_WATER_SDF = """\
water
     test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.0000    1.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    1.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
M  END
$$$$
"""

_NAME_JSON = {"IdentifierList": {"CID": [962, 222]}}
_PROPS_JSON = {
    "PropertyTable": {
        "Properties": [
            {"CID": 962, "Charge": 0, "Title": "Water", "SMILES": "O"},
        ]
    }
}


class _Response:
    def __init__(self, status: int, text: str = "", payload: dict | None = None) -> None:
        self.status_code = status
        self.text = text
        self._payload = payload

    def iter_content(self, chunk_size: int = 65536):
        _ = chunk_size
        if self.text:
            yield self.text.encode("utf-8")

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class _Session:
    def __init__(self, responses: list[_Response]) -> None:
        self.headers: dict[str, str] = {}
        self._responses = list(responses)
        self.calls: list[str] = []
        self.allow_redirects_calls: list[bool] = []
        self.closed = False

    def get(
        self,
        url: str,
        timeout: float | None = None,
        allow_redirects: bool = True,
        stream: bool = False,
    ) -> _Response:
        _ = timeout, stream  # match requests.Session.get signature
        self.calls.append(url)
        self.allow_redirects_calls.append(allow_redirects)
        if not self._responses:
            raise AssertionError(f"unexpected request {url}")
        return self._responses.pop(0)

    def close(self) -> None:
        self.closed = True


def _patch_session(monkeypatch: pytest.MonkeyPatch, responses: list[_Response]) -> _Session:
    session = _Session(responses)
    monkeypatch.setattr("famex.io.pubchem.create_session", lambda **_kwargs: session)
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)
    return session


def _patch_water(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cid: dict | None = None,
    props: dict | None = None,
    sdf: _Response | None = None,
) -> _Session:
    return _patch_session(
        monkeypatch,
        [
            _Response(200, payload=cid or {"IdentifierList": {"CID": [962]}}),
            _Response(200, payload=props or _PROPS_JSON),
            sdf or _Response(200, text=_WATER_SDF),
        ],
    )


class TestPubChemQuery:
    def test_prefixes(self) -> None:
        assert parse_pubchem_query("aspirin") == ("name", "aspirin")
        assert parse_pubchem_query("  pubchem:Aspirin ") == ("name", "Aspirin")
        assert parse_pubchem_query("cid:2244") == ("cid", "2244")
        assert parse_pubchem_query("pubchem:cid:2244") == ("cid", "2244")
        assert parse_pubchem_query("2244") == ("cid", "2244")
        assert parse_pubchem_query("acetylsalicylic acid") == ("name", "acetylsalicylic acid")
        assert parse_pubchem_query("\u0662\u0662\u0664\u0664") == (
            "name",
            "\u0662\u0662\u0664\u0664",
        )
        with pytest.raises(ValueError, match="empty"):
            parse_pubchem_query("pubchem:")

    @pytest.mark.parametrize(
        ("query", "match"),
        [
            ("aspirin\x00", "control characters"),
            ("a" * 1025, "exceeds"),
            ("1" * 13, "digits"),
            ("cid:aspirin", "ASCII digits"),
            ("pubchem:cid:abc", "ASCII digits"),
            ("cid:\u0662\u0662\u0664\u0664", "ASCII digits"),
            (".", "Invalid PubChem name"),
            ("..", "Invalid PubChem name"),
            ("pubchem:..", "Invalid PubChem name"),
        ],
    )
    def test_rejects_invalid_queries(self, query: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_pubchem_query(query)


class TestPubChemDownload:
    def test_uses_3d_conformer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        session = _patch_water(monkeypatch, cid=_NAME_JSON)
        geom = fetch_pubchem("water")
        assert list(geom.get_chemical_symbols()) == ["O", "H", "H"]
        assert geom.info["pubchem_cid"] == 962
        assert geom.info["pubchem_title"] == "Water"
        assert geom.info["coordinates"] == "pubchem-3d"
        assert geom.info["smiles"] == "O"
        assert geom.info["bonds"] == [[0, 1], [0, 2]]
        assert (geom.charge, geom.mult) == (0, 1)
        assert session.allow_redirects_calls == [False, False, False]

    def test_retries_while_pubchem_is_busy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        session = _patch_session(
            monkeypatch,
            [
                _Response(202, text="waiting"),
                _Response(200, payload={"IdentifierList": {"CID": [962]}}),
                _Response(200, payload=_PROPS_JSON),
                _Response(200, text=_WATER_SDF),
            ],
        )
        geom = fetch_pubchem("water")
        assert geom.info["coordinates"] == "pubchem-3d"
        assert session.calls[0] == session.calls[1]

    def test_error_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from famex.core.exceptions import DownloadError
        from famex.io.pubchem import _geometry_from_sdf

        _patch_session(monkeypatch, [_Response(202, text="waiting") for _ in range(4)])
        with pytest.raises(DownloadError, match="HTTP 202"):
            fetch_pubchem("water")

        bad_props = {
            "PropertyTable": {
                "Properties": [
                    {
                        "CID": 962,
                        "Charge": "NaN",
                        "MolecularFormula": "H2O",
                        "ConnectivitySMILES": "O",
                    }
                ]
            }
        }
        _patch_water(monkeypatch, props=bad_props)
        with pytest.raises(ValueError, match="non-integer Charge"):
            fetch_pubchem("water")

        _patch_session(monkeypatch, [_Response(404, text="Status: 404 PUGREST.NotFound")])
        with pytest.raises(ValueError, match="no compound"):
            fetch_pubchem("not-a-real-compound")

        monkeypatch.setattr("famex.io.pubchem.ase_read", lambda *_args, **_kwargs: [])
        with pytest.raises(ValueError, match="empty"):
            _geometry_from_sdf("dummy", cid=962, charge=0)

    def test_embeds_when_3d_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_water(monkeypatch, sdf=_Response(404, text="No conformers"))
        geom = fetch_pubchem("water", embed_kwargs={"backend": "mock"})
        assert len(geom) == 3
        assert geom.info["coordinates"] == "embedded"
        assert geom.info["pubchem_cid"] == 962
        assert geom.info["embedder"] == "mlip"

    def test_modern_and_connectivity_smiles_properties(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from famex.io.pubchem import _smiles_from_properties

        props_modern = {
            "PropertyTable": {
                "Properties": [
                    {"CID": 962, "Charge": 0, "Title": "Water", "ConnectivitySMILES": "O"},
                ]
            }
        }
        session = _patch_water(monkeypatch, props=props_modern)
        geom = fetch_pubchem("water")
        assert "/property/Title,Charge,SMILES,ConnectivitySMILES/JSON" in session.calls[1]
        assert geom.info["smiles"] == "O"
        assert (
            _smiles_from_properties({"SMILES": "C[C@H](O)F", "ConnectivitySMILES": "CC(O)F"})
            == "C[C@H](O)F"
        )
        assert _smiles_from_properties({"ConnectivitySMILES": "CC(O)F"}) == "CC(O)F"


class TestPubChemAPI:
    def test_helpers_and_cli(self, monkeypatch: pytest.MonkeyPatch) -> None:
        geom = Geometry(
            atoms=["O", "H", "H"],
            positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            charge=0,
            mult=1,
        )
        geom.info["pubchem_cid"] = 962
        geom.info["pubchem_title"] = "Water"
        geom.info["coordinates"] = "pubchem-3d"
        geom.info["source"] = "pubchem"

        monkeypatch.setattr("famex.io.pubchem.fetch_pubchem", lambda *args, **kwargs: geom)

        loaded = Geometry.from_pubchem("water")
        assert loaded.info["pubchem_cid"] == 962
        explorer = famex.Explorer.from_pubchem("water", backend="mock", target="minima")
        assert len(explorer.atoms_list[0]) == 3

        dry = CliRunner().invoke(
            main,
            ["minima", "--strategy", "local", "pubchem:water", "--backend", "mock", "--dry-run"],
        )
        assert dry.exit_code == 0, dry.output
        assert "Dry-run analysis" in dry.output

        for cmd, ok, needle in (
            (
                "minima --strategy interpolate O --product cid:962 --backend mock --dry-run",
                True,
                "Dry-run analysis",
            ),
            (
                "path --strategy neb CCO pubchem:water --backend mock --dry-run",
                False,
                "formulas do not match",
            ),
        ):
            res = CliRunner().invoke(main, cmd.split())
            assert (res.exit_code == 0) is ok, res.output
            if needle:
                assert needle in res.output

    def test_smiles_input_does_not_call_pubchem(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(*args, **kwargs):
            raise AssertionError("PubChem was called for a SMILES string")

        monkeypatch.setattr("famex.io.pubchem.fetch_pubchem", fail)
        atoms = load_structure_or_smiles("O", embed_kwargs={"backend": "mock"})
        assert len(atoms) == 3

    @pytest.mark.parametrize(
        ("rad_lines", "second_elem"),
        [
            (["M  RAD  1   1   2"], "H"),
            (["M  RAD  1   1   1"], "C"),
            (["M  RAD  1   1   3"], "C"),
            (["M  RAD  2   1   2   2   2"], "C"),
        ],
    )
    def test_sdf_never_infers_spin_from_m_rad_or_parity(
        self,
        rad_lines: list[str],
        second_elem: str,
    ) -> None:
        from famex.io.pubchem import _geometry_from_sdf

        header = [
            "rad_test",
            "  FAMEX",
            "",
            "  2  1  0  0  0  0  0  0  0  0999 V2000",
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
            f"    1.5000    0.0000    0.0000 {second_elem}   0  0  0  0  0  0  0  0  0  0  0  0",
            "  1  2  1  0  0  0  0",
            *rad_lines,
            "M  END",
        ]
        geom = _geometry_from_sdf("\n".join(header) + "\n", cid=1, charge=0)
        assert geom.charge == 0
        assert "spin" not in geom.info
        assert "spin_inferred" not in geom.info
        assert geom._mult_explicit is False

    def test_v2000_iso_preserves_exact_isotope_mass(self) -> None:
        from famex.io.pubchem import _geometry_from_sdf, _normalize_sdf_and_extract_bonds

        sdf = "\n".join(
            [
                "D-H",
                "  FAMEX",
                "",
                "  2  1  0  0  0  0  0  0  0  0999 V2000",
                "    0.0000    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
                "    0.0000    0.0000    0.7400 H   0  0  0  0  0  0  0  0  0  0  0  0",
                "  1  2  1  0  0  0  0",
                "M  ISO  1   1   2",
                "M  END",
                "$$$$",
            ]
        )
        _, _, mass_numbers = _normalize_sdf_and_extract_bonds(sdf)
        assert mass_numbers == [2, 0]
        geom = _geometry_from_sdf(sdf, cid=1, charge=0)
        assert geom.get_masses()[0] == pytest.approx(2.01410178, abs=1e-3)

    def test_v2000_parsers_and_missing_conformer_error_paths(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from types import SimpleNamespace

        from famex.io import pubchem as pc

        assert pc._parse_v2000_two_ints("  2  1") == (2, 1)
        assert pc._parse_v2000_two_ints("113117  0  0  0  0  0  0  0  0999 V2000") == (113, 117)
        assert pc._parse_v2000_two_ints("100101  1  0  0  0  0") == (100, 101)
        assert pc._parse_v2000_two_ints(" 99100  1  0  0  0  0") == (99, 100)
        assert pc._parse_v2000_two_ints("1000 1001") == (1000, 1001)
        assert pc._parse_v2000_two_ints("1000  2  1  0") == (1000, 2)
        assert pc._parse_v2000_two_ints("1234  5  1  0") == (1234, 5)
        assert pc._parse_v2000_two_ints("not ints") is None
        assert pc._parse_v2000_pairs("OTHER") is None
        assert pc._parse_v2000_pairs("M  ISO  1  10  13") == [(10, 13)]
        assert pc._parse_v2000_pairs("M  ISO  x") == []
        assert pc._normalize_sdf_and_extract_bonds("too\nshort") == ("too\nshort", None, [])
        assert pc._normalize_sdf_and_extract_bonds("a\nb\nc\nbad line\n") == (
            "a\nb\nc\nbad line\n",
            None,
            [],
        )

        # >99-atom V2000 record with fused 3-digit counts/bonds + invalid bond indices filtered.
        n_atoms = 105
        atom_lines = [
            f"{i * 1.5:10.4f}    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0"
            for i in range(n_atoms)
        ]
        bond_lines = [f"{i:3d}{i + 1:3d}  1  0  0  0  0" for i in range(1, n_atoms)]
        bond_lines.extend(
            [
                "106  1  1  0  0  0  0",  # out-of-range
                "  0  1  1  0  0  0  0",  # zero-index
                "  1  1  1  0  0  0  0",  # self-bond
            ]
        )
        big_sdf = "\n".join(
            [
                "BIG105",
                "  FAMEX",
                "",
                f"{n_atoms:3d}{len(bond_lines):3d}  0  0  0  0  0  0  0  0999 V2000",
                *atom_lines,
                *bond_lines,
                "M  END",
                "$$$$",
            ]
        )
        big_geom = pc._geometry_from_sdf(big_sdf, cid=12345, charge=0)
        assert len(big_geom) == n_atoms
        assert [99, 100] in big_geom.info["bonds"]
        assert len(big_geom.info["bonds"]) == n_atoms - 1

        # Blank V2000 title line (Line 1) must be preserved so Line 4 remains the counts line.
        blank_title_sdf = "\n" + "\n".join(_WATER_SDF.splitlines()[1:]) + "\n"
        geom_blank_title = pc._geometry_from_sdf(blank_title_sdf, cid=962, charge=0)
        assert len(geom_blank_title) == 3
        assert geom_blank_title.info["bonds"] == [[0, 1], [0, 2]]

        # Multi-record SDF warns and uses the first record.
        two_record_sdf = _WATER_SDF + "\n" + _WATER_SDF
        with caplog.at_level("WARNING", logger="famex.io.pubchem"):
            geom_first = pc._geometry_from_sdf(two_record_sdf, cid=962, charge=0)
        assert len(geom_first) == 3
        assert geom_first.info["bonds"] == [[0, 1], [0, 2]]
        assert "contains 2 records; using the first record" in caplog.text

        sess = SimpleNamespace()
        monkeypatch.setattr(
            pc, "_get", lambda _s, _u: _Response(200, payload={"IdentifierList": {"CID": ["bad"]}})
        )
        with pytest.raises(ValueError, match="invalid CID"):
            pc._resolve_cid(sess, "name", "aspirin")  # type: ignore[arg-type]

        monkeypatch.setattr(pc, "_get", lambda _s, _u: _Response(404))
        with pytest.raises(ValueError, match="no compound with CID"):
            pc._properties(sess, 999)  # type: ignore[arg-type]
        monkeypatch.setattr(
            pc, "_get", lambda _s, _u: _Response(200, payload={"PropertyTable": {"Properties": []}})
        )
        with pytest.raises(ValueError, match="no properties"):
            pc._properties(sess, 999)  # type: ignore[arg-type]

        monkeypatch.setattr(pc, "_get", lambda _s, _u: _Response(200, text="   "))
        assert pc._conformer_sdf(sess, 1) is None  # type: ignore[arg-type]

        monkeypatch.setattr(pc, "_resolve_cid", lambda *_a: 42)
        monkeypatch.setattr(pc, "_conformer_sdf", lambda *_a: None)
        monkeypatch.setattr(pc, "_properties", lambda *_a: {"Title": "Test", "Charge": 0})
        monkeypatch.setattr(pc, "create_session", lambda **_kw: SimpleNamespace(close=lambda: None))
        with pytest.raises(ValueError, match="no 3D conformer and no SMILES"):
            pc.fetch_pubchem("cid:42")

        monkeypatch.setattr(
            pc, "_properties", lambda *_a: {"Title": "H2", "Charge": 1, "SMILES": "[H][H]"}
        )
        fake_geom = Geometry(atoms=["H", "H"], positions=[[0, 0, 0], [0.74, 0, 0]], charge=0)
        seen_embed_kw: dict[str, object] = {}
        monkeypatch.setattr(
            pc,
            "smiles_to_atoms",
            lambda *_a, **kw: (seen_embed_kw.update(kw), fake_geom)[1],
        )
        out = pc.fetch_pubchem("cid:42", embed_kwargs={"add_h": False, "seed": 7})
        assert out.info["coordinates"] == "embedded"
        assert out.info["pubchem_cid"] == 42
        assert seen_embed_kw.get("add_h") is False
        assert seen_embed_kw.get("seed") == 7

"""Download a starting geometry from PubChem.

PubChem PUG REST is the only database wired up today. A computed 3D conformer
is used when PubChem has one. Otherwise the deposited SMILES is embedded with
the selected SMILES embedder.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from io import StringIO
from typing import Any, Literal, cast
from urllib.parse import quote

import numpy as np
import requests
from ase.io import read as ase_read

from famex.analysis.physics_constants import (
    DEUTERIUM_MASS_AMU,
    TRITIUM_MASS_AMU,
    isotope_mass_amu,
)
from famex.backends.constants import DEFAULT_EMBEDDER
from famex.core.exceptions import DownloadError
from famex.embed.api import smiles_to_atoms
from famex.io.geometry import Geometry, apply_isotope_masses, serialize_bonds
from famex.io.http import TRANSIENT_STATUS_CODES, create_session, get_with_retries
from famex.io.xyz_io import CTRL_CHARS_RE
from famex.utils.logging import get_famex_logger
from famex.utils.validation import bond_key, optional_int

logger = get_famex_logger(__name__)

_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_MAX_NAME_LENGTH = 1024
_MAX_CID_DIGITS = 12
_ERROR_SNIPPET_LEN = 240
_PUBCHEM_RETRY_STATUSES = frozenset(TRANSIENT_STATUS_CODES | {202})
_SDF_ISOTOPE_LINE_RE = re.compile(
    r"^(\s*[+-]?\d+\.\d+\s*[+-]?\d+\.\d+\s*[+-]?\d+\.\d+\s+)([DT])(\s+.*)$"
)
QueryKind = Literal["cid", "name"]


def has_pubchem_prefix(text: str) -> bool:
    """Return True if ``text`` has an explicit ``pubchem:`` or ``cid:`` prefix."""
    return text.strip().lower().startswith(("pubchem:", "cid:"))


def is_pubchem_query(text: str) -> bool:
    """Return True if ``text`` is an explicit PubChem prefix or ASCII numeric CID."""
    stripped = text.strip()
    return bool(stripped) and (
        has_pubchem_prefix(stripped) or (stripped.isascii() and stripped.isdigit())
    )


def _clean_single_line(text: str) -> str:
    return CTRL_CHARS_RE.sub(" ", text).strip()


def parse_pubchem_query(query: str) -> tuple[QueryKind, str]:
    """Split a PubChem name or CID, including a ``pubchem:`` prefix."""
    text = query.strip()
    if text.lower().startswith("pubchem:"):
        text = text.split(":", 1)[1].strip()
    if not text:
        raise ValueError("PubChem query is empty")
    explicit_cid = False
    if text.lower().startswith("cid:"):
        explicit_cid = True
        text = text.split(":", 1)[1].strip()
        if not text:
            raise ValueError("PubChem query is empty")
    if CTRL_CHARS_RE.search(text):
        raise ValueError("PubChem query contains control characters")
    if text.isascii() and text.isdigit():
        if len(text) > _MAX_CID_DIGITS:
            raise ValueError(f"PubChem CID must be at most {_MAX_CID_DIGITS} digits")
        if int(text) <= 0:
            raise ValueError(f"PubChem CID must be a positive integer, got {text!r}")
        return "cid", str(int(text))
    if explicit_cid:
        raise ValueError(f"PubChem CID must contain only ASCII digits, got {text!r}")
    if text in {".", ".."}:
        raise ValueError(f"Invalid PubChem name: {text!r}")
    if len(text) > _MAX_NAME_LENGTH:
        raise ValueError(f"PubChem name exceeds {_MAX_NAME_LENGTH} characters")
    return "name", text


def _parse_pubchem_charge(raw: Any, *, cid: int) -> int:
    if raw is None or raw == "":
        return 0
    parsed = optional_int(raw)
    if parsed is None:
        raise ValueError(f"PubChem returned non-integer Charge {raw!r} for CID {cid}")
    return parsed


def fetch_pubchem(
    query: str,
    *,
    embedder: str = DEFAULT_EMBEDDER,
    embed_kwargs: Mapping[str, Any] | None = None,
) -> Geometry:
    """Download a PubChem compound by name or CID."""
    kind, value = parse_pubchem_query(query)
    session = create_session()
    try:
        cid = _resolve_cid(session, kind, value)
        props = _properties(session, cid)
        sdf = _conformer_sdf(session, cid)
    except DownloadError:
        raise
    except requests.RequestException as exc:
        raise DownloadError(f"PubChem request failed for {query!r}: {exc}") from exc
    finally:
        session.close()

    title = _clean_single_line(str(props.get("Title") or ""))
    smiles = _clean_single_line(_smiles_from_properties(props))
    charge = _parse_pubchem_charge(props.get("Charge"), cid=cid)
    if sdf is not None:
        geom = _geometry_from_sdf(sdf, cid=cid, charge=charge)
        _stamp(geom, cid=cid, title=title, smiles=smiles, coordinates="pubchem-3d")
        return geom

    if not smiles:
        raise ValueError(f"PubChem CID {cid} has no 3D conformer and no SMILES")
    logger.warning(
        "PubChem CID %s has no 3D conformer; embedding the deposited SMILES with %s",
        cid,
        embedder,
    )
    extra = dict(embed_kwargs or {})
    extra.setdefault("seed", 0)
    geom = cast(
        Geometry,
        smiles_to_atoms(smiles, n_conf=1, embedder=embedder, **extra),
    )
    if geom.charge != charge:
        logger.warning(
            "PubChem CID %s reported charge %d, but embedded SMILES has charge %d",
            cid,
            charge,
            geom.charge,
        )
    _stamp(geom, cid=cid, title=title, smiles=smiles, coordinates="embedded")
    return geom


def _resolve_cid(session: requests.Session, kind: QueryKind, value: str) -> int:
    if kind == "cid":
        return int(value)
    response = _get(session, f"{_BASE}/compound/name/{quote(value, safe='')}/cids/JSON")
    if response.status_code == 404:
        raise ValueError(f"PubChem has no compound named {value!r}")
    _raise_for_status(response, value)
    id_list = _json_object(response).get("IdentifierList")
    cids = id_list.get("CID", []) if isinstance(id_list, dict) else []
    if not isinstance(cids, list) or not cids:
        raise ValueError(f"PubChem has no compound named {value!r}")
    if len(cids) > 1:
        logger.info("PubChem name %r matched %s compounds; using CID %s", value, len(cids), cids[0])
    parsed_cid = optional_int(cids[0])
    if parsed_cid is None or parsed_cid <= 0:
        raise ValueError(f"PubChem returned invalid CID {cids[0]!r} for name {value!r}")
    return parsed_cid


def _properties(session: requests.Session, cid: int) -> dict[str, Any]:
    url = f"{_BASE}/compound/cid/{cid}/property/Title,Charge,SMILES,ConnectivitySMILES/JSON"
    response = _get(session, url)
    if response.status_code == 404:
        raise ValueError(f"PubChem has no compound with CID {cid}")
    _raise_for_status(response, str(cid))
    prop_table = _json_object(response).get("PropertyTable")
    rows = prop_table.get("Properties", []) if isinstance(prop_table, dict) else []
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError(f"PubChem returned no properties for CID {cid}")
    return rows[0]


def _conformer_sdf(session: requests.Session, cid: int) -> str | None:
    response = _get(session, f"{_BASE}/compound/cid/{cid}/SDF?record_type=3d")
    if response.status_code == 404:
        return None
    _raise_for_status(response, str(cid))
    return response.text if response.text.strip() else None


def _smiles_from_properties(props: dict[str, Any]) -> str:
    for key in ("SMILES", "ConnectivitySMILES"):
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


_V2000_HEADER_LINES = 4
_V2000_SYMBOL_SLICE = slice(31, 34)


def _parse_v2000_two_ints(line: str) -> tuple[int, int] | None:
    """Parse two leading fixed-width (cols 0:3, 3:6) or whitespace-separated V2000 integers."""
    if (
        len(line) >= 6
        and (len(line) == 6 or line[6].isspace())
        and line[2].isdigit()
        and line[5].isdigit()
    ):
        try:
            return int(line[0:3].strip()), int(line[3:6].strip())
        except ValueError:
            pass
    parts = line.split()
    if len(parts) >= 2:
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            pass
    return None


def _parse_v2000_pairs(line: str, prefix: str) -> list[tuple[int, int]] | None:
    """Parse an MDL V2000 property line (e.g. ``M  ISO``) into ``(atom_1based, value)`` pairs."""
    if not line.startswith(prefix):
        return None
    tail = line[len(prefix) :]
    tokens = tail.split()
    pairs: list[tuple[int, int]] = []
    parsed_ws = False
    if tokens:
        try:
            count = int(tokens[0])
            if count >= 0 and len(tokens) >= 1 + 2 * count:
                pairs.extend((int(tokens[1 + 2 * k]), int(tokens[2 + 2 * k])) for k in range(count))
                parsed_ws = True
        except ValueError:
            pairs = []
    if not parsed_ws and len(tail) >= 3:
        try:
            count = int(tail[0:3].strip())
            for k in range(max(0, count)):
                base = 3 + 8 * k
                if len(tail) < base + 8:
                    break
                pairs.append(
                    (int(tail[base : base + 4].strip()), int(tail[base + 4 : base + 8].strip()))
                )
        except ValueError:
            return []
    return pairs


def _normalize_sdf_and_extract_bonds(
    sdf: str,
) -> tuple[str, list[list[int]] | None, list[float]]:
    """Normalize V2000 ``D``/``T`` and ``M  ISO`` isotopes and extract covalent bonds."""
    lines = sdf.splitlines()
    if len(lines) < _V2000_HEADER_LINES:
        return sdf, None, []
    counts = _parse_v2000_two_ints(lines[_V2000_HEADER_LINES - 1])
    if counts is None:
        return sdf, None, []
    n_atoms, n_bonds = counts
    if n_atoms <= 0 or len(lines) < _V2000_HEADER_LINES + n_atoms:
        return sdf, None, []

    isotope_masses: dict[int, float] = {}
    out_lines = list(lines)
    for atom_idx in range(n_atoms):
        line_idx = _V2000_HEADER_LINES + atom_idx
        match = _SDF_ISOTOPE_LINE_RE.match(out_lines[line_idx])
        if match:
            isotope_masses[atom_idx] = (
                DEUTERIUM_MASS_AMU if match.group(2) == "D" else TRITIUM_MASS_AMU
            )
            out_lines[line_idx] = f"{match.group(1)}H{match.group(3)}"

    bonds: list[tuple[int, int]] = []
    prop_start = _V2000_HEADER_LINES + n_atoms
    parsed_bonds = n_bonds >= 0 and len(out_lines) >= prop_start + n_bonds
    if parsed_bonds:
        bond_start = prop_start
        prop_start = bond_start + n_bonds
        for bond_idx in range(n_bonds):
            pair = _parse_v2000_two_ints(out_lines[bond_start + bond_idx])
            if pair is None:
                continue
            a1, a2 = pair[0] - 1, pair[1] - 1
            if 0 <= a1 < n_atoms and 0 <= a2 < n_atoms and a1 != a2:
                bonds.append(bond_key(a1, a2))

    iso_numbers: dict[int, int] = {}
    for pline in out_lines[prop_start:]:
        if pline.strip() in ("M  END", "$$$$"):
            break
        pairs = _parse_v2000_pairs(pline.lstrip(), "M  ISO")
        if pairs is not None:
            for atom_1based, mass_num in pairs:
                if 0 <= atom_1based - 1 < n_atoms and mass_num > 0:
                    iso_numbers[atom_1based - 1] = mass_num

    for atom_idx, mass_num in iso_numbers.items():
        atom_line = out_lines[_V2000_HEADER_LINES + atom_idx]
        symbol = (
            atom_line[_V2000_SYMBOL_SLICE].strip()
            if len(atom_line) > _V2000_SYMBOL_SLICE.start
            else ""
        )
        if not symbol.isalpha():
            atom_parts = atom_line.split()
            symbol = atom_parts[3] if len(atom_parts) >= 4 else ""
        isotope_masses[atom_idx] = isotope_mass_amu(symbol, mass_num)

    masses = [isotope_masses.get(i, 0.0) for i in range(n_atoms)] if isotope_masses else []
    bond_lists = serialize_bonds(bonds) if parsed_bonds else None
    return "\n".join(out_lines) + "\n", bond_lists, masses


def _geometry_from_sdf(sdf: str, *, cid: int, charge: int) -> Geometry:
    records = [record for record in re.split(r"(?m)^\$\$\$\$\r?\n?", sdf) if record.strip()]
    if len(records) > 1:
        logger.warning(
            "PubChem SDF for CID %d contains %d records; using the first record.",
            cid,
            len(records),
        )
    primary_sdf = records[0] if records else sdf
    normalized_sdf, sdf_bonds, isotope_masses = _normalize_sdf_and_extract_bonds(primary_sdf)
    try:
        atoms = ase_read(StringIO(normalized_sdf), format="sdf")
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise ValueError(f"Could not read the PubChem 3D record for CID {cid}") from exc
    if atoms is None or isinstance(atoms, list) or len(atoms) == 0:
        raise ValueError(f"PubChem 3D record for CID {cid} is empty")
    if not np.all(np.isfinite(atoms.get_positions())):
        raise ValueError(f"PubChem 3D record for CID {cid} contains non-finite coordinates")
    apply_isotope_masses(atoms, masses=isotope_masses)
    geom = Geometry(ase_atoms=atoms, charge=charge, mult=None)
    if sdf_bonds is not None:
        geom.info["bonds"] = sdf_bonds
    return geom


def _stamp(geom: Geometry, *, cid: int, title: str, smiles: str, coordinates: str) -> None:
    geom.info["source"] = "pubchem"
    geom.info["pubchem_cid"] = int(cid)
    geom.info["pubchem_title"] = title
    geom.info["coordinates"] = coordinates
    if smiles:
        geom.info["smiles"] = smiles


def _get(session: requests.Session, url: str) -> requests.Response:
    response = get_with_retries(
        url,
        session=session,
        retry_status_codes=_PUBCHEM_RETRY_STATUSES,
        allow_redirects=True,
        context_label="PubChem",
    )
    if 200 < response.status_code < 400:
        raise DownloadError(f"PubChem returned an unexpected status (HTTP {response.status_code})")
    return response


def _json_object(response: requests.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(
            f"PubChem returned a non-JSON response (HTTP {response.status_code})"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("PubChem returned an unexpected response")
    return payload


def _raise_for_status(response: requests.Response, query: str) -> None:
    if response.status_code < 400:
        return
    snippet = " ".join(response.text.split())[:_ERROR_SNIPPET_LEN]
    msg = f"PubChem lookup failed for {query!r} (HTTP {response.status_code}): {snippet}"
    if response.status_code >= 500 or response.status_code in {408, 429}:
        raise DownloadError(msg)
    raise ValueError(msg)

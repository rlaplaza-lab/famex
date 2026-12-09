"""Download a starting geometry from PubChem.

PubChem PUG REST is the only database wired up today. A computed 3D conformer
is used when PubChem has one. Otherwise the deposited SMILES is embedded with
the selected SMILES embedder.
"""

from __future__ import annotations

from io import StringIO
from typing import Any, Literal
from urllib.parse import quote

import requests
from ase.io import read as ase_read

from famex.core.charge_spin import multiplicity_from_electron_count
from famex.core.exceptions import DownloadError
from famex.embed.api import smiles_to_atoms
from famex.io.geometry import Geometry
from famex.io.http import TRANSIENT_STATUS_CODES, create_session, get_with_retries
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_MAX_NAME_LENGTH = 1024
_MAX_CID_DIGITS = 12
_MAX_PUBCHEM_BYTES = 16 * 1024 * 1024
_PUBCHEM_RETRY_STATUSES = frozenset(TRANSIENT_STATUS_CODES | {202})
QueryKind = Literal["cid", "name"]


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
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("PubChem query contains control characters")
    if text.isascii() and text.isdigit():
        if len(text) > _MAX_CID_DIGITS:
            raise ValueError(f"PubChem CID must be at most {_MAX_CID_DIGITS} digits")
        return "cid", text
    if explicit_cid:
        raise ValueError(f"PubChem CID must contain only ASCII digits, got {text!r}")
    if text in {".", ".."}:
        raise ValueError(f"Invalid PubChem name: {text!r}")
    if len(text) > _MAX_NAME_LENGTH:
        raise ValueError(f"PubChem name exceeds {_MAX_NAME_LENGTH} characters")
    return "name", text


def fetch_pubchem(query: str, *, embedder: str = "pysmiles") -> Geometry:
    """Download a PubChem compound by name or CID.

    Parameters
    ----------
    query : str
        Compound name, numeric CID, or a ``pubchem:`` / ``cid:`` prefixed form.
    embedder : {"pysmiles", "rdkit"}, default "pysmiles"
        Used only when PubChem has no computed 3D conformer.

    Returns
    -------
    Geometry
        PubChem 3D coordinates when available. ``info['coordinates']`` is
        ``pubchem-3d`` or ``embedded``.
    """
    kind, value = parse_pubchem_query(query)
    session = create_session()
    try:
        cid = _resolve_cid(session, kind, value)
        props = _properties(session, cid)
        sdf = _conformer_sdf(session, cid)
    except (DownloadError, requests.RequestException) as exc:
        raise DownloadError(f"PubChem request failed for {query!r}: {exc}") from exc
    finally:
        session.close()

    title = str(props.get("Title") or "")
    smiles = _smiles_from_properties(props)
    charge = int(props.get("Charge") or 0)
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
    geom = smiles_to_atoms(smiles, n_conf=1, seed=0, embedder=embedder)
    _stamp(geom, cid=cid, title=title, smiles=smiles, coordinates="embedded")
    return geom


def _resolve_cid(session: requests.Session, kind: QueryKind, value: str) -> int:
    if kind == "cid":
        return int(value)
    url = f"{_BASE}/compound/name/{quote(value, safe='')}/cids/JSON"
    response = _get(session, url)
    if response.status_code == 404:
        raise ValueError(f"PubChem has no compound named {value!r}")
    _raise_for_status(response, value)
    payload = _json_object(response)
    cids = payload.get("IdentifierList", {}).get("CID", [])
    if not isinstance(cids, list) or not cids:
        raise ValueError(f"PubChem has no compound named {value!r}")
    if len(cids) > 1:
        logger.info(
            "PubChem name %r matched %s compounds; using CID %s",
            value,
            len(cids),
            cids[0],
        )
    return int(cids[0])


def _properties(session: requests.Session, cid: int) -> dict[str, Any]:
    url = f"{_BASE}/compound/cid/{cid}/property/Title,Charge,SMILES,ConnectivitySMILES/JSON"
    response = _get(session, url)
    if response.status_code == 404:
        raise ValueError(f"PubChem has no compound with CID {cid}")
    _raise_for_status(response, str(cid))
    payload = _json_object(response)
    rows = payload.get("PropertyTable", {}).get("Properties", [])
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError(f"PubChem returned no properties for CID {cid}")
    row: dict[str, Any] = rows[0]
    return row


def _conformer_sdf(session: requests.Session, cid: int) -> str | None:
    url = f"{_BASE}/compound/cid/{cid}/SDF?record_type=3d"
    response = _get(session, url)
    if response.status_code == 404:
        return None
    _raise_for_status(response, str(cid))
    text = response.text.strip()
    if not text:
        return None
    return text


def _smiles_from_properties(props: dict[str, Any]) -> str:
    for key in ("SMILES", "ConnectivitySMILES", "IsomericSMILES", "CanonicalSMILES"):
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _geometry_from_sdf(sdf: str, *, cid: int, charge: int) -> Geometry:
    try:
        loaded = ase_read(StringIO(sdf), format="sdf")
    except (OSError, ValueError, IndexError) as exc:
        raise ValueError(f"Could not read the PubChem 3D record for CID {cid}") from exc
    if isinstance(loaded, list):
        if not loaded:
            raise ValueError(f"PubChem 3D record for CID {cid} is empty")
        atoms = loaded[-1]
    else:
        atoms = loaded
    if atoms is None or len(atoms) == 0:
        raise ValueError(f"PubChem 3D record for CID {cid} is empty")
    numbers = [int(number) for number in atoms.get_atomic_numbers()]
    mult = multiplicity_from_electron_count(sum(numbers) - charge)
    return Geometry(ase_atoms=atoms, charge=charge, mult=mult)


def _stamp(geom: Geometry, *, cid: int, title: str, smiles: str, coordinates: str) -> None:
    geom.info["source"] = "pubchem"
    geom.info["pubchem_cid"] = int(cid)
    geom.info["pubchem_title"] = title
    geom.info["coordinates"] = coordinates
    geom.info["charge"] = int(geom.charge)
    geom.info["spin"] = int(geom.mult)
    if smiles:
        geom.info["smiles"] = smiles


def _get(session: requests.Session, url: str) -> requests.Response:
    response = get_with_retries(
        url,
        session=session,
        retry_status_codes=_PUBCHEM_RETRY_STATUSES,
        allow_redirects=False,
        max_bytes=_MAX_PUBCHEM_BYTES,
    )
    if response.status_code == 202:
        raise ValueError("PubChem is still busy (HTTP 202) after retries")
    if 200 < response.status_code < 400:
        raise ValueError(f"PubChem returned an unexpected status (HTTP {response.status_code})")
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
    snippet = " ".join(response.text.split())[:240]
    raise ValueError(
        f"PubChem lookup failed for {query!r} (HTTP {response.status_code}): {snippet}"
    )

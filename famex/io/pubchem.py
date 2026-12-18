"""Download a starting geometry from PubChem.

PubChem PUG REST is the only database wired up today. A computed 3D conformer
is used when PubChem has one. Otherwise the deposited SMILES is embedded with
the selected SMILES embedder.
"""

from __future__ import annotations

import re
from io import StringIO
from typing import Any, Literal
from urllib.parse import quote

import numpy as np
import requests
from ase.io import read as ase_read

from famex.analysis.physics_constants import DEUTERIUM_MASS_AMU, TRITIUM_MASS_AMU
from famex.core.charge_spin import multiplicity_from_electron_count
from famex.core.exceptions import DownloadError
from famex.embed.api import DEFAULT_EMBEDDER, smiles_to_atoms
from famex.io.geometry import Geometry
from famex.io.http import TRANSIENT_STATUS_CODES, create_session, get_with_retries
from famex.utils.device import BYTES_PER_MB
from famex.utils.hessian_ops import bond_key
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_MAX_NAME_LENGTH = 1024
_MAX_CID_DIGITS = 12
_MAX_PUBCHEM_BYTES = 16 * BYTES_PER_MB
_PUBCHEM_RETRY_STATUSES = frozenset(TRANSIENT_STATUS_CODES | {202})
_SDF_ISOTOPE_LINE_RE = re.compile(
    r"^(\s*[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+)([DT])(\s+.*)$"
)
QueryKind = Literal["cid", "name"]


def _clean_single_line(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()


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


def fetch_pubchem(query: str, *, embedder: str = DEFAULT_EMBEDDER) -> Geometry:
    """Download a PubChem compound by name or CID."""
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

    title = _clean_single_line(str(props.get("Title") or ""))
    smiles = _clean_single_line(_smiles_from_properties(props))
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
    id_list = payload.get("IdentifierList")
    cids = id_list.get("CID", []) if isinstance(id_list, dict) else []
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
    prop_table = payload.get("PropertyTable")
    rows = prop_table.get("Properties", []) if isinstance(prop_table, dict) else []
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


def _parse_v2000_rad_line(line: str, n_atoms: int, rad_codes: dict[int, int]) -> bool:
    """Parse one V2000 ``M  RAD`` property line into ``rad_codes[atom_idx_0based] = code``."""
    if not line.startswith("M  RAD"):
        return False
    tail = line[6:]
    tokens = tail.split()
    pairs: list[tuple[int, int]] = []
    if tokens:
        try:
            count = int(tokens[0])
            if count >= 0 and len(tokens) >= 1 + 2 * count:
                for k in range(count):
                    pairs.append((int(tokens[1 + 2 * k]), int(tokens[2 + 2 * k])))
        except ValueError:
            pairs = []
    if not pairs and len(tail) >= 3:
        try:
            count = int(tail[0:3].strip())
            for k in range(max(0, count)):
                base = 3 + 8 * k
                if len(tail) < base + 8:
                    break
                pairs.append(
                    (
                        int(tail[base : base + 4].strip()),
                        int(tail[base + 4 : base + 8].strip()),
                    )
                )
        except ValueError:
            return False
    for atom_1based, code in pairs:
        atom_idx = atom_1based - 1
        if 0 <= atom_idx < n_atoms and code in (0, 1, 2, 3):
            rad_codes[atom_idx] = code
    return True


def _normalize_sdf_and_extract_bonds(
    sdf: str,
) -> tuple[str, list[list[int]] | None, list[float], int | None]:
    """Normalize V2000 ``D``/``T`` isotopes, parse bonds, and extract ``M  RAD`` unpaired counts."""
    lines = sdf.splitlines()
    if len(lines) < 4:
        return sdf, None, [], None
    counts_line = lines[3]
    try:
        n_atoms = int(counts_line[0:3].strip())
        n_bonds = int(counts_line[3:6].strip())
    except ValueError:
        parts = counts_line.split()
        if len(parts) < 2:
            return sdf, None, [], None
        try:
            n_atoms, n_bonds = int(parts[0]), int(parts[1])
        except ValueError:
            return sdf, None, [], None

    if n_atoms <= 0 or len(lines) < 4 + n_atoms:
        return sdf, None, [], None

    isotope_masses: dict[int, float] = {}
    out_lines = list(lines)
    for atom_idx in range(n_atoms):
        line_idx = 4 + atom_idx
        match = _SDF_ISOTOPE_LINE_RE.match(out_lines[line_idx])
        if match:
            sym = match.group(2)
            isotope_masses[atom_idx] = DEUTERIUM_MASS_AMU if sym == "D" else TRITIUM_MASS_AMU
            out_lines[line_idx] = f"{match.group(1)}H{match.group(3)}"

    bonds: list[tuple[int, int]] = []
    prop_start = 4 + n_atoms
    if n_bonds >= 0 and len(out_lines) >= 4 + n_atoms + n_bonds:
        prop_start = 4 + n_atoms + n_bonds
        for bond_idx in range(n_bonds):
            bline = out_lines[4 + n_atoms + bond_idx]
            try:
                a1 = int(bline[0:3].strip()) - 1
                a2 = int(bline[3:6].strip()) - 1
            except ValueError:
                bparts = bline.split()
                if len(bparts) < 2:
                    continue
                try:
                    a1, a2 = int(bparts[0]) - 1, int(bparts[1]) - 1
                except ValueError:
                    continue
            if 0 <= a1 < n_atoms and 0 <= a2 < n_atoms and a1 != a2:
                bonds.append(bond_key(a1, a2))

    rad_codes: dict[int, int] = {}
    saw_m_rad = False
    for pline in out_lines[prop_start:]:
        stripped = pline.strip()
        if stripped in ("M  END", "$$$$"):
            break
        if _parse_v2000_rad_line(pline.lstrip(), n_atoms, rad_codes):
            saw_m_rad = True

    radical_unpaired: int | None = None
    if saw_m_rad:
        radical_unpaired = sum(
            1 if code == 2 else (2 if code == 3 else 0) for code in rad_codes.values()
        )

    masses = [isotope_masses.get(i, 0.0) for i in range(n_atoms)] if isotope_masses else []
    bond_lists = [list(pair) for pair in sorted(set(bonds))] if bonds else None
    return "\n".join(out_lines) + "\n", bond_lists, masses, radical_unpaired


def _geometry_from_sdf(sdf: str, *, cid: int, charge: int) -> Geometry:
    normalized_sdf, sdf_bonds, isotope_masses, radical_unpaired = _normalize_sdf_and_extract_bonds(
        sdf
    )
    try:
        loaded = ase_read(StringIO(normalized_sdf), format="sdf")
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise ValueError(f"Could not read the PubChem 3D record for CID {cid}") from exc
    if isinstance(loaded, list):
        if not loaded:
            raise ValueError(f"PubChem 3D record for CID {cid} is empty")
        atoms = loaded[-1]
    else:
        atoms = loaded
    if atoms is None or len(atoms) == 0:
        raise ValueError(f"PubChem 3D record for CID {cid} is empty")
    if not np.all(np.isfinite(atoms.get_positions())):
        raise ValueError(f"PubChem 3D record for CID {cid} contains non-finite coordinates")
    if isotope_masses and len(isotope_masses) == len(atoms):
        cur_masses = atoms.get_masses()
        for idx, iso_m in enumerate(isotope_masses):
            if iso_m > 0.0:
                cur_masses[idx] = iso_m
        atoms.set_masses(cur_masses)
    numbers = [int(number) for number in atoms.get_atomic_numbers()]
    n_electrons = sum(numbers) - charge
    if (
        radical_unpaired is not None
        and 0 <= radical_unpaired <= n_electrons
        and (n_electrons - radical_unpaired) % 2 == 0
    ):
        mult = 1 + radical_unpaired
        spin_inferred = False
    else:
        mult = multiplicity_from_electron_count(n_electrons)
        spin_inferred = True
    geom = Geometry(ase_atoms=atoms, charge=charge, mult=mult)
    geom.info["spin_inferred"] = spin_inferred
    if sdf_bonds is not None:
        geom.info["bonds"] = sdf_bonds
    return geom


def _stamp(geom: Geometry, *, cid: int, title: str, smiles: str, coordinates: str) -> None:
    spin_inferred = bool(geom.info.get("spin_inferred", True))
    geom.info["source"] = "pubchem"
    geom.info["pubchem_cid"] = int(cid)
    geom.info["pubchem_title"] = title
    geom.info["coordinates"] = coordinates
    geom.info["charge"] = int(geom.charge)
    geom.info["spin"] = int(geom.mult)
    geom.info["spin_inferred"] = spin_inferred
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

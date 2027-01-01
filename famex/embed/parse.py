"""Parse OpenSMILES into a small internal molecular graph."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
from operator import attrgetter
from typing import Any

from ase.data import atomic_numbers

from famex.backends.constants import format_install_command
from famex.core.exceptions import DependencyError
from famex.utils.validation import bond_key

MAX_SMILES_ATOMS = 1000
MAX_SMILES_CHARS_PER_ATOM = 16


def validate_smiles_text(smiles: str, max_atoms: int = MAX_SMILES_ATOMS) -> str:
    """Strip and validate raw SMILES text length before parsing."""
    text = smiles.strip()
    if not text:
        raise ValueError("SMILES string is empty")
    if len(text) > max_atoms * MAX_SMILES_CHARS_PER_ATOM:
        raise ValueError(f"SMILES length {len(text)} exceeds limit for max_atoms={max_atoms}")
    return text


@dataclass(frozen=True)
class ChiralCenter:
    """Tetrahedral stereo as an ordered neighbor tuple.

    ``neighbors`` follows the pysmiles ``@`` convention (``@@`` is already
    swapped into that order). The signed volume of the four vertices should
    be positive. When ``add_h=False`` on a ``@H`` / ``@@H`` stereocenter, one
    entry in ``neighbors`` may be ``center`` itself standing in for the
    implicit hydrogen.
    """

    center: int
    neighbors: tuple[int, int, int, int]


@dataclass(frozen=True)
class EZBond:
    """Cis/trans label on one ligand pair of a double bond."""

    ligand_a: int
    anchor_a: int
    anchor_b: int
    ligand_b: int
    kind: str


@dataclass
class MolGraph:
    """Elements, bonds, charge, and stereo extracted from a SMILES string."""

    elements: list[str]
    numbers: list[int]
    charges: list[int]
    aromatic: list[bool]
    bond_orders: dict[tuple[int, int], float]
    chiral: list[ChiralCenter]
    ez: list[EZBond]
    total_charge: int
    implicit_h: list[int]
    atom_maps: list[int]
    isotopes: list[int] = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    @cached_property
    def bonds(self) -> tuple[tuple[int, int, float], ...]:
        return tuple((i, j, order) for (i, j), order in sorted(self.bond_orders.items()))

    @cached_property
    def neighbor_lists(self) -> tuple[tuple[int, ...], ...]:
        """Sorted neighbor indices for each atom. Zero-order contacts are absent."""
        from famex.io.reaction_mapping import adjacency_lists

        return tuple(
            tuple(sorted(nbs))
            for nbs in adjacency_lists(self.n_atoms, ((i, j) for i, j, _ in self.bonds))
        )

    @cached_property
    def _angle_indices(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(
            (atom_i, center, atom_k)
            for center, nbs in enumerate(self.neighbor_lists)
            for left, atom_i in enumerate(nbs)
            for atom_k in nbs[left + 1 :]
        )

    def angle_indices(self) -> list[tuple[int, int, int]]:
        """Return (i, j, k) angles with ``j`` as the central atom."""
        return list(self._angle_indices)

    @cached_property
    def _connected_components(self) -> tuple[tuple[int, ...], ...]:
        from famex.io.reaction_mapping import connected_components

        return tuple(
            tuple(comp)
            for comp in connected_components(self.n_atoms, ((i, j) for i, j, _ in self.bonds))
        )

    def connected_components(self) -> list[list[int]]:
        """Atom indices of each bonded component, lowest index first."""
        return [list(comp) for comp in self._connected_components]


_PYSMILES_LOG_CONFIGURED = False


def _configure_pysmiles_logging() -> None:
    global _PYSMILES_LOG_CONFIGURED
    if _PYSMILES_LOG_CONFIGURED:
        return
    logging.getLogger("pysmiles").setLevel(logging.ERROR)
    _PYSMILES_LOG_CONFIGURED = True


def _read_smiles(smiles: str, *, explicit_hydrogen: bool, strict: bool) -> Any:
    """Parse SMILES with pysmiles (a core dependency imported lazily for fast CLI startup)."""
    try:
        from pysmiles import read_smiles
    except ImportError as exc:
        raise DependencyError(
            "pysmiles",
            "embedder='pysmiles'",
            format_install_command("pysmiles"),
        ) from exc
    # Nonstandard valence (radicals, carbonyl ligands) is accepted on purpose.
    _configure_pysmiles_logging()
    return read_smiles(
        smiles,
        explicit_hydrogen=explicit_hydrogen,
        zero_order_bonds=False,
        reinterpret_aromatic=True,
        strict=strict,
    )


def _load_mol(smiles: str, *, explicit_hydrogen: bool) -> Any:
    try:
        try:
            return _read_smiles(smiles, explicit_hydrogen=explicit_hydrogen, strict=True)
        except KeyError:
            # Nonstandard valence (radicals, some ligands) is accepted when strict is off.
            return _read_smiles(smiles, explicit_hydrogen=explicit_hydrogen, strict=False)
    except (KeyError, SyntaxError, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid SMILES {smiles!r}: {exc}") from exc


def _chiral_neighbors(value: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(value, tuple) or len(value) != 4:
        return None
    try:
        return (int(value[0]), int(value[1]), int(value[2]), int(value[3]))
    except (TypeError, ValueError):
        return None


_BRACKET_ATOM_RE = re.compile(r"\[[^\]]+\]")
_BRACKET_CHIRAL_RE = re.compile(r"^\[(?:\d+)?(?:[A-Z][a-z]?|[a-z]{1,2})(@@?)(?:H(\d*))?")
_BRACKET_EXPLICIT_H_RE = re.compile(r"^\[(?:\d+)?H(?![a-z])")
_UNSUPPORTED_STEREO_RE = re.compile(r"@(?:AL|SP|TB|OH)\d*|@TH(?![12](?!\d))\d*")
_TH1_RE = re.compile(r"@TH1(?!\d)")
_TH2_RE = re.compile(r"@TH2(?!\d)")
_ORGANIC_TWO_CHAR = frozenset({"Cl", "Br"})
_ORGANIC_ONE_CHAR = frozenset("BCNOPSFIbcnops")
_BOND_CHARS = frozenset("-=#$:/\\")


def _scan_opensmiles_chiral_order(
    smiles: str,
) -> tuple[dict[int, tuple[str, list[int]]], set[int]]:
    """Walk OpenSMILES text and return exact tetrahedral neighbor order per chiral atom.

    Returns ``(chiral_specs, explicit_h_nodes)`` where ``chiral_specs[raw_idx]`` is
    ``(tag, neighbor_slots)`` in OpenSMILES §3.9 order (preceding bonded atom, bracket H
    placeholder ``raw_idx``, ring-closure partners in exact textual digit order, then
    branch and chain children) and ``explicit_h_nodes`` records raw indices of explicit
    ``[H]`` bracket atoms.
    """
    n = len(smiles)
    pos = 0
    next_atom = 0
    current: int | None = None
    branch_stack: list[int | None] = []
    open_rings: dict[int, tuple[int, int]] = {}
    slots: list[list[int]] = []
    chiral_tags: dict[int, str] = {}
    explicit_h_nodes: set[int] = set()

    def _add_atom() -> int:
        nonlocal next_atom, current
        atom_idx = next_atom
        next_atom += 1
        atom_slots: list[int] = []
        if current is not None:
            atom_slots.append(current)
            slots[current].append(atom_idx)
        slots.append(atom_slots)
        current = atom_idx
        return atom_idx

    def _handle_ring(ring_id: int) -> None:
        if current is None:
            return
        if ring_id in open_rings:
            opener, slot_idx = open_rings.pop(ring_id)
            slots[opener][slot_idx] = current
            slots[current].append(opener)
        else:
            open_rings[ring_id] = (current, len(slots[current]))
            slots[current].append(-1)

    while pos < n:
        ch = smiles[pos]
        if ch == "(":
            branch_stack.append(current)
            pos += 1
        elif ch == ")":
            current = branch_stack.pop() if branch_stack else None
            pos += 1
        elif ch == ".":
            current = None
            pos += 1
        elif ch in _BOND_CHARS:
            pos += 1
        elif ch == "%" and pos + 2 < n and smiles[pos + 1 : pos + 3].isdigit():
            _handle_ring(int(smiles[pos + 1 : pos + 3]))
            pos += 3
        elif ch.isdigit():
            _handle_ring(int(ch))
            pos += 1
        elif ch == "[":
            end = smiles.find("]", pos + 1)
            if end < 0:
                break
            token = smiles[pos : end + 1]
            pos = end + 1
            atom_idx = _add_atom()
            if _BRACKET_EXPLICIT_H_RE.match(token):
                explicit_h_nodes.add(atom_idx)
            if (match := _BRACKET_CHIRAL_RE.match(token)) is not None:
                tag, h_digits = match.group(1), match.group(2)
                has_bracket_h = token[match.end(1) : match.end(1) + 1] == "H"
                h_count = (1 if not h_digits else int(h_digits)) if has_bracket_h else 0
                if h_count > 0:
                    slots[atom_idx].extend([atom_idx] * h_count)
                chiral_tags[atom_idx] = tag
        elif smiles[pos : pos + 2] in _ORGANIC_TWO_CHAR:
            _add_atom()
            pos += 2
        elif ch in _ORGANIC_ONE_CHAR or ch == "*":
            _add_atom()
            pos += 1
        else:
            pos += 1

    return ({idx: (tag, slots[idx]) for idx, tag in chiral_tags.items()}, explicit_h_nodes)


def _normalize_extended_stereo_tags(smiles: str) -> str:
    """Normalize OpenSMILES ``@TH1``/``@TH2`` aliases and reject non-tetrahedral tags."""

    def _rewrite_bracket(match: re.Match[str]) -> str:
        token = match.group(0)
        bad = _UNSUPPORTED_STEREO_RE.search(token)
        if bad is not None:
            raise ValueError(
                f"Unsupported non-tetrahedral stereo tag {bad.group(0)!r} in SMILES "
                f"{smiles!r}; try embedder='rdkit'"
            )
        token = _TH1_RE.sub("@", token)
        return _TH2_RE.sub("@@", token)

    return _BRACKET_ATOM_RE.sub(_rewrite_bracket, smiles)


def _resolve_opensmiles_chiral_neighbors(
    old: int,
    tag: str,
    raw_slots: list[int],
    mol: Any,
    id_map: dict[int, int],
    explicit_h_nodes: set[int],
    *,
    add_h: bool,
) -> tuple[int, int, int, int] | None:
    """Map OpenSMILES raw neighbor slots for chiral atom ``old`` to final ``MolGraph`` indices."""
    if len(raw_slots) != 4 or any(nb < 0 for nb in raw_slots):
        return None
    center = id_map[old]
    added_h_neighbors: list[int] | None = None
    mapped_list: list[int] = []
    for nb in raw_slots:
        if nb == old:
            if add_h:
                if added_h_neighbors is None:
                    added_h_neighbors = [
                        int(cand)
                        for cand in mol[old]
                        if (ndata := mol.nodes.get(cand)) is not None
                        and ndata.get("element") == "H"
                        and "_atom_str" not in ndata
                    ]
                if len(added_h_neighbors) != 1 or added_h_neighbors[0] not in id_map:
                    return None
                mapped_list.append(id_map[added_h_neighbors[0]])
            else:
                mapped_list.append(center)
        elif nb in id_map:
            mapped_list.append(id_map[nb])
        elif not add_h and nb in explicit_h_nodes:
            # pysmiles folds uncharged explicit [H] into hcount when explicit_hydrogen=False.
            mapped_list.append(center)
        else:
            return None
    if tag == "@@":
        mapped_list[2], mapped_list[3] = mapped_list[3], mapped_list[2]
    return (mapped_list[0], mapped_list[1], mapped_list[2], mapped_list[3])


def _parse_chiral_centers(
    mol: Any,
    raw_ids: list[int],
    id_map: dict[int, int],
    elements: list[str],
    implicit_h: list[int],
    *,
    add_h: bool,
    text: str,
) -> list[ChiralCenter]:
    chiral: list[ChiralCenter] = []
    opensmiles_specs, explicit_h_nodes = _scan_opensmiles_chiral_order(text)
    for old in raw_ids:
        raw_chiral = mol.nodes[old].get("rs_isomer")
        if raw_chiral is None or raw_chiral == ():
            continue
        center = id_map[old]
        neighs = _chiral_neighbors(raw_chiral)
        if neighs is None:
            raise ValueError(
                f"Unsupported or unparseable chiral stereochemistry {raw_chiral!r} on atom "
                f"{center} ({elements[center]}) in SMILES {text!r}; try embedder='rdkit'"
            )
        # Upstream pysmiles places ring-closure bonds before the preceding SMILES atom,
        # orders multiple ring closures by closing order rather than digit order, and
        # unconditionally inserts bracket H at slot 1 even for leading chiral atoms.
        # Derive exact OpenSMILES §3.9 neighbor order directly from the SMILES text.
        spec = opensmiles_specs.get(old)
        mapped = (
            _resolve_opensmiles_chiral_neighbors(
                old, spec[0], spec[1], mol, id_map, explicit_h_nodes, add_h=add_h
            )
            if spec is not None
            else None
        )
        allow_implicit_h_center = not add_h and implicit_h[center] == 1
        if (
            mapped is None
            or len(set(mapped)) != 4
            or (center in mapped and not allow_implicit_h_center)
        ):
            raise ValueError(
                f"Unsupported non-tetrahedral chiral specification on atom {center} "
                f"({elements[center]}) in SMILES {text!r}; try embedder='rdkit'"
            )
        chiral.append(ChiralCenter(center=center, neighbors=mapped))
    return sorted(chiral, key=attrgetter("center"))


def _parse_ez_bonds(
    mol: Any,
    raw_ids: list[int],
    id_map: dict[int, int],
    bond_orders: dict[tuple[int, int], float],
    *,
    text: str,
) -> list[EZBond]:
    ez: list[EZBond] = []
    seen_ez: dict[tuple[int, int, int, int], str] = {}
    records = (
        record
        for old in raw_ids
        if (raw := mol.nodes[old].get("ez_isomer"))
        for record in ([raw] if isinstance(raw, tuple) else raw)
    )
    for record in records:
        if not isinstance(record, tuple) or len(record) < 5:
            raise ValueError(
                f"Unparseable E/Z stereochemistry record {record!r} in SMILES {text!r}; "
                "try embedder='rdkit'"
            )
        kind = str(record[4])
        if kind not in {"cis", "trans"}:
            raise ValueError(
                f"Unsupported E/Z stereochemistry kind {kind!r} in SMILES {text!r}; "
                "try embedder='rdkit'"
            )
        try:
            lig_a, anchor_a, anchor_b, lig_b = (id_map[int(record[idx])] for idx in range(4))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Unparseable E/Z stereochemistry indices {record!r} in SMILES {text!r}; "
                "try embedder='rdkit'"
            ) from exc
        if len({lig_a, anchor_a, anchor_b, lig_b}) != 4:
            raise ValueError(
                f"Degenerate E/Z stereochemistry quartet {record!r} in SMILES {text!r}; "
                "try embedder='rdkit'"
            )
        for u_idx, v_idx in ((lig_a, anchor_a), (anchor_a, anchor_b), (anchor_b, lig_b)):
            if bond_key(u_idx, v_idx) not in bond_orders:
                raise ValueError(
                    f"E/Z stereochemistry references missing bond ({u_idx}, {v_idx}) in "
                    f"SMILES {text!r}; try embedder='rdkit'"
                )
        quartet = (lig_a, anchor_a, anchor_b, lig_b)
        existing = seen_ez.get(quartet) or seen_ez.get((lig_b, anchor_b, anchor_a, lig_a))
        if existing is not None:
            if existing != kind:
                raise ValueError(
                    f"Contradictory E/Z stereochemistry ({existing!r} vs {kind!r}) on "
                    f"quartet {quartet} in SMILES {text!r}"
                )
            continue
        seen_ez[quartet] = kind
        ez.append(EZBond(lig_a, anchor_a, anchor_b, lig_b, kind))
    return sorted(ez, key=attrgetter("ligand_a", "anchor_a", "anchor_b", "ligand_b", "kind"))


def parse_smiles(
    smiles: str,
    *,
    add_h: bool = True,
    max_atoms: int = MAX_SMILES_ATOMS,
) -> MolGraph:
    """Parse an OpenSMILES string into a :class:`MolGraph`.

    Parameters
    ----------
    smiles : str
        OpenSMILES, including bracket atoms for metals.
    add_h : bool, default True
        Materialize implicit hydrogens as atoms. Metals do not receive
        implicit hydrogens unless the SMILES writes them.
    max_atoms : int, default 1000
        Maximum allowed atom count after optional hydrogen addition.

    Returns
    -------
    MolGraph

    Raises
    ------
    DependencyError
        If ``pysmiles`` is not installed.
    ValueError
        If ``smiles`` is empty, exceeds ``max_atoms``, contains a wildcard, or
        is not valid SMILES.
    """
    text = _normalize_extended_stereo_tags(validate_smiles_text(smiles, max_atoms=max_atoms))

    mol = _load_mol(text, explicit_hydrogen=add_h)
    raw_ids = sorted(int(node) for node in mol.nodes)
    if not raw_ids:
        raise ValueError(f"Invalid SMILES {text!r}: no atoms")
    if len(raw_ids) > max_atoms:
        raise ValueError(
            f"SMILES {text[:40]!r} expands to {len(raw_ids)} atoms, exceeding max_atoms={max_atoms}"
        )
    id_map = {old: new for new, old in enumerate(raw_ids)}

    elements: list[str] = []
    numbers: list[int] = []
    charges: list[int] = []
    aromatic: list[bool] = []
    implicit_h: list[int] = []
    atom_maps: list[int] = []
    isotopes: list[int] = []

    for old in raw_ids:
        data = mol.nodes[old]
        element = data.get("element")
        if not element or element == "*":
            raise ValueError(
                f"SMILES {text!r} contains a wildcard atom; every atom needs an element"
            )
        symbol = str(element)
        if symbol not in atomic_numbers or int(atomic_numbers[symbol]) <= 0:
            raise ValueError(f"Unknown element {symbol!r} in SMILES {text!r}")
        elements.append(symbol)
        numbers.append(int(atomic_numbers[symbol]))
        charges.append(int(data.get("charge") or 0))
        aromatic.append(bool(data.get("aromatic", False)))
        implicit_h.append(int(data.get("hcount") or 0))
        raw_iso = data.get("isotope") or 0
        try:
            iso_val = int(raw_iso)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid isotope value {raw_iso!r} in SMILES {text!r}") from exc
        isotopes.append(max(0, iso_val))
        raw_map = data.get("class") or 0
        try:
            atom_maps.append(int(raw_map))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid atom-map class {raw_map!r} in SMILES {text!r}") from exc

    bond_orders: dict[tuple[int, int], float] = {}
    for u, v, data in mol.edges(data=True):
        raw_order = data.get("order", 1)
        order = 1.0 if raw_order is None else float(raw_order)
        if order <= 0.0:
            continue
        i = id_map[int(u)]
        j = id_map[int(v)]
        if i == j:
            continue
        bond_orders[bond_key(i, j)] = order

    chiral = _parse_chiral_centers(
        mol, raw_ids, id_map, elements, implicit_h, add_h=add_h, text=text
    )
    ez = _parse_ez_bonds(mol, raw_ids, id_map, bond_orders, text=text)
    return MolGraph(
        elements=elements,
        numbers=numbers,
        charges=charges,
        aromatic=aromatic,
        bond_orders=bond_orders,
        chiral=chiral,
        ez=ez,
        total_charge=int(sum(charges)),
        implicit_h=implicit_h,
        atom_maps=atom_maps,
        isotopes=isotopes,
    )

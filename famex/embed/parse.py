"""Parse OpenSMILES into a small internal molecular graph."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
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
_UNSUPPORTED_STEREO_RE = re.compile(r"@(?:AL|SP|TB|OH)\d*|@TH(?![12](?!\d))\d*")
_TH1_RE = re.compile(r"@TH1(?!\d)")
_TH2_RE = re.compile(r"@TH2(?!\d)")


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

    chiral: list[ChiralCenter] = []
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
        # Upstream pysmiles unconditionally runs ``neighbours.insert(1, node)`` for
        # bracket hydrogens, even when the chiral atom has no preceding SMILES neighbor
        # (OpenSMILES puts that hydrogen at index 0), inverting @ <-> @@.
        if (
            "_atom_str" in mol.nodes[old]
            and all(int(nb) > old for nb in mol[old])
            and (
                neighs[1] == old
                or (
                    add_h
                    and neighs[1] in mol.nodes
                    and mol.nodes[neighs[1]].get("element") == "H"
                    and "_atom_str" not in mol.nodes[neighs[1]]
                )
            )
        ):
            neighs = (neighs[1], neighs[0], neighs[2], neighs[3])
        try:
            mapped = tuple(id_map[n] for n in neighs)
        except KeyError as exc:
            raise ValueError(
                f"Unmapped chiral neighbor {exc} on atom {center} ({elements[center]}) in "
                f"SMILES {text!r}; try embedder='rdkit'"
            ) from exc
        allow_implicit_h_center = not add_h and implicit_h[center] == 1
        if len(set(mapped)) != 4 or (center in mapped and not allow_implicit_h_center):
            raise ValueError(
                f"Unsupported non-tetrahedral chiral specification on atom {center} "
                f"({elements[center]}) in SMILES {text!r}; try embedder='rdkit'"
            )
        chiral.append(
            ChiralCenter(center=center, neighbors=(mapped[0], mapped[1], mapped[2], mapped[3]))
        )
    chiral.sort(key=lambda spec: spec.center)

    ez: list[EZBond] = []
    seen_ez: dict[tuple[int, int, int, int], str] = {}
    for old in raw_ids:
        raw = mol.nodes[old].get("ez_isomer")
        if raw is None or raw in ([], ()):
            continue
        records = [raw] if isinstance(raw, tuple) else list(raw)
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
                lig_a = id_map[int(record[0])]
                anchor_a = id_map[int(record[1])]
                anchor_b = id_map[int(record[2])]
                lig_b = id_map[int(record[3])]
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
            reverse_quartet = (lig_b, anchor_b, anchor_a, lig_a)
            existing = seen_ez.get(quartet) or seen_ez.get(reverse_quartet)
            if existing is not None:
                if existing != kind:
                    raise ValueError(
                        f"Contradictory E/Z stereochemistry ({existing!r} vs {kind!r}) on "
                        f"quartet {quartet} in SMILES {text!r}"
                    )
                continue
            seen_ez[quartet] = kind
            ez.append(
                EZBond(
                    ligand_a=lig_a,
                    anchor_a=anchor_a,
                    anchor_b=anchor_b,
                    ligand_b=lig_b,
                    kind=kind,
                )
            )
    ez.sort(
        key=lambda spec: (spec.ligand_a, spec.anchor_a, spec.anchor_b, spec.ligand_b, spec.kind)
    )

    total_charge = int(sum(charges))
    return MolGraph(
        elements=elements,
        numbers=numbers,
        charges=charges,
        aromatic=aromatic,
        bond_orders=bond_orders,
        chiral=chiral,
        ez=ez,
        total_charge=total_charge,
        implicit_h=implicit_h,
        atom_maps=atom_maps,
        isotopes=isotopes,
    )

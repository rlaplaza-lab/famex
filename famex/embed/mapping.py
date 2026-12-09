"""Atom-map alignment for two-ended SMILES endpoints."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from famex.embed.parse import MolGraph
from famex.io.reaction_smiles import split_reaction_smiles
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

__all__ = [
    "AtomMapSpec",
    "shared_atom_orders",
    "split_reaction_smiles",
]


@dataclass(frozen=True)
class AtomMapSpec:
    """Element and neighbor data used to build a shared atom index."""

    elements: tuple[str, ...]
    atom_maps: tuple[int, ...]
    neighbors: tuple[tuple[int, ...], ...]

    @classmethod
    def from_mol_graph(cls, graph: MolGraph) -> AtomMapSpec:
        return cls(
            elements=tuple(graph.elements),
            atom_maps=tuple(int(m) for m in graph.atom_maps),
            neighbors=tuple(tuple(nbs) for nbs in graph.neighbor_lists),
        )


def _require_compatible_composition(reactant: AtomMapSpec, product: AtomMapSpec) -> None:
    if Counter(reactant.elements) != Counter(product.elements):
        raise ValueError(
            "Element composition differs between reactant and product; "
            "a one-to-one atom mapping is impossible"
        )


def _mapped_index_by_number(spec: AtomMapSpec, *, side: str) -> dict[int, int]:
    by_map: dict[int, int] = {}
    for index, map_num in enumerate(spec.atom_maps):
        if map_num <= 0:
            continue
        if map_num in by_map:
            raise ValueError(f"{side}: atom-map number {map_num} is used more than once")
        by_map[map_num] = index
    return by_map


def _hydrogens_by_parent(spec: AtomMapSpec, *, side: str) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for index, (element, map_num) in enumerate(zip(spec.elements, spec.atom_maps, strict=True)):
        if element != "H" or map_num > 0:
            continue
        parents = [nb for nb in spec.neighbors[index] if spec.elements[nb] != "H"]
        if len(parents) != 1:
            raise ValueError(
                f"{side}: unmapped hydrogen at index {index} must have exactly one "
                f"heavy parent (found {len(parents)})"
            )
        grouped[parents[0]].append(index)
    return dict(grouped)


def _orders_from_pairs(
    reactant: AtomMapSpec,
    product: AtomMapSpec,
    pairs: list[tuple[int, int]],
) -> tuple[list[int], list[int]]:
    """Build shared orders from heavy/mapped pairs; pair H by parent, then leftovers."""
    reactant_h = _hydrogens_by_parent(reactant, side="reactant")
    product_h = _hydrogens_by_parent(product, side="product")
    reactant_order = [r for r, _p in pairs]
    product_order = [p for _r, p in pairs]
    leftover_r: list[int] = []
    leftover_p: list[int] = []
    for r_index, p_index in pairs:
        if reactant.elements[r_index] == "H":
            continue
        r_hs = sorted(reactant_h.get(r_index, []))
        p_hs = sorted(product_h.get(p_index, []))
        n_keep = min(len(r_hs), len(p_hs))
        reactant_order.extend(r_hs[:n_keep])
        product_order.extend(p_hs[:n_keep])
        leftover_r.extend(r_hs[n_keep:])
        leftover_p.extend(p_hs[n_keep:])
    if len(leftover_r) != len(leftover_p):
        raise ValueError(
            "Unmapped hydrogens cannot be paired after heavy-atom mapping; write migrating "
            "hydrogens explicitly with atom-map numbers (for example [H:4])"
        )
    reactant_order.extend(sorted(leftover_r))
    product_order.extend(sorted(leftover_p))
    if len(reactant_order) != len(reactant.elements) or len(product_order) != len(product.elements):
        raise ValueError("Atom mapping did not assign every atom on both sides")
    return reactant_order, product_order


def _pairs_from_atom_maps(
    reactant: AtomMapSpec,
    product: AtomMapSpec,
) -> list[tuple[int, int]]:
    for side, spec in (("reactant", reactant), ("product", product)):
        for index, (element, map_num) in enumerate(zip(spec.elements, spec.atom_maps, strict=True)):
            if element != "H" and map_num <= 0:
                raise ValueError(
                    f"{side}: heavy atom {element} at index {index} has no atom-map number; "
                    "when any atom is mapped, every heavy atom must be mapped "
                    "(for example [C:1][O:2])"
                )

    reactant_by_map = _mapped_index_by_number(reactant, side="reactant")
    product_by_map = _mapped_index_by_number(product, side="product")
    if set(reactant_by_map) != set(product_by_map):
        only_reactant = sorted(set(reactant_by_map) - set(product_by_map))
        only_product = sorted(set(product_by_map) - set(reactant_by_map))
        raise ValueError(
            "Atom-map numbers differ between reactant and product: "
            f"only on reactant {only_reactant}, only on product {only_product}"
        )

    pairs: list[tuple[int, int]] = []
    for map_num in sorted(reactant_by_map):
        r_index = reactant_by_map[map_num]
        p_index = product_by_map[map_num]
        if reactant.elements[r_index] != product.elements[p_index]:
            raise ValueError(
                f"Atom-map number {map_num} maps {reactant.elements[r_index]} on the "
                f"reactant to {product.elements[p_index]} on the product; mapped atoms "
                "must be the same element"
            )
        pairs.append((r_index, p_index))
    return pairs


def _heavy_indices(spec: AtomMapSpec) -> list[int]:
    return [i for i, element in enumerate(spec.elements) if element != "H"]


def _heavy_adjacency(spec: AtomMapSpec, heavy: list[int]) -> list[set[int]]:
    index_of = {atom: local for local, atom in enumerate(heavy)}
    adj: list[set[int]] = [set() for _ in heavy]
    for local, atom in enumerate(heavy):
        for nb in spec.neighbors[atom]:
            other = index_of.get(nb)
            if other is not None:
                adj[local].add(other)
    return adj


_MCS_MAX_NODES = 100_000


def _maximum_common_induced_mapping(
    a_labels: list[str],
    a_adj: list[set[int]],
    b_labels: list[str],
    b_adj: list[set[int]],
    *,
    max_nodes: int = _MCS_MAX_NODES,
) -> tuple[dict[int, int], bool]:
    """Largest induced common subgraph as ``a_local -> b_local``."""
    n_a = len(a_labels)
    if n_a == 0 or not b_labels:
        return {}, False

    b_by_label: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(b_labels):
        b_by_label[label].append(index)

    a_order = sorted(
        range(n_a),
        key=lambda i: (len(b_by_label.get(a_labels[i], [])), -len(a_adj[i]), i),
    )

    best: dict[int, int] = {}
    best_key: tuple[tuple[int, int], ...] = ()
    ambiguous = False
    nodes = 0

    def search(depth: int, mapping: dict[int, int], used_b: set[int]) -> bool:
        nonlocal best, best_key, ambiguous, nodes
        nodes += 1
        if nodes > max_nodes:
            return True
        if len(mapping) + (n_a - depth) < len(best):
            return False
        if depth == n_a:
            key = tuple(sorted(mapping.items()))
            if len(mapping) > len(best):
                best = dict(mapping)
                best_key = key
                ambiguous = False
            elif len(mapping) == len(best) and key != best_key:
                ambiguous = True
                if key < best_key:
                    best = dict(mapping)
                    best_key = key
            return False

        a = a_order[depth]
        for b in b_by_label.get(a_labels[a], []):
            if b in used_b:
                continue
            if any((a2 in a_adj[a]) != (b2 in b_adj[b]) for a2, b2 in mapping.items()):
                continue
            mapping[a] = b
            used_b.add(b)
            exceeded = search(depth + 1, mapping, used_b)
            used_b.remove(b)
            del mapping[a]
            if exceeded:
                return True
        if len(mapping) + (n_a - depth - 1) >= len(best):
            return search(depth + 1, mapping, used_b)
        return False

    if search(0, {}, set()):
        ambiguous = True
    return best, ambiguous


def _pairs_from_mcs(
    reactant: AtomMapSpec,
    product: AtomMapSpec,
) -> list[tuple[int, int]]:
    _require_compatible_composition(reactant, product)

    reactant_heavy = _heavy_indices(reactant)
    product_heavy = _heavy_indices(product)
    local_map, mcs_ambiguous = _maximum_common_induced_mapping(
        [reactant.elements[i] for i in reactant_heavy],
        _heavy_adjacency(reactant, reactant_heavy),
        [product.elements[i] for i in product_heavy],
        _heavy_adjacency(product, product_heavy),
    )
    pairs = [
        (reactant_heavy[a_local], product_heavy[b_local])
        for a_local, b_local in sorted(local_map.items())
    ]
    matched_r = {r for r, _p in pairs}
    matched_p = {p for _r, p in pairs}
    left_r = [i for i in reactant_heavy if i not in matched_r]
    left_p = [i for i in product_heavy if i not in matched_p]

    by_element_p: dict[str, list[int]] = defaultdict(list)
    for index in left_p:
        by_element_p[product.elements[index]].append(index)
    for bucket in by_element_p.values():
        bucket.sort()

    leftover_ambiguous = False
    for r_index in sorted(left_r):
        bucket = by_element_p[reactant.elements[r_index]]
        if len(bucket) > 1:
            leftover_ambiguous = True
        pairs.append((r_index, bucket.pop(0)))

    if mcs_ambiguous or leftover_ambiguous:
        logger.warning(
            "Atom mapping from graphs is ambiguous; using a deterministic guess. "
            "Prefer explicit atom-map numbers for two-ended methods."
        )
    return pairs


def shared_atom_orders(
    reactant: AtomMapSpec,
    product: AtomMapSpec,
) -> tuple[list[int], list[int]]:
    """Build reactant/product permutations onto one shared atom index.

    Explicit OpenSMILES atom-map numbers are validated and used when present.
    Otherwise a maximum common induced subgraph on heavy atoms (by element) is
    used; leftover heavies are paired by element, hydrogens by parent when
    counts match, and any remaining hydrogens as a pool (for migrating H).
    """
    _require_compatible_composition(reactant, product)
    reactant_maps = {m for m in reactant.atom_maps if m > 0}
    product_maps = {m for m in product.atom_maps if m > 0}
    if reactant_maps or product_maps:
        if not reactant_maps or not product_maps:
            raise ValueError(
                "Atom-map numbers must be present on both reactant and product when "
                "either side is mapped"
            )
        pairs = _pairs_from_atom_maps(reactant, product)
    else:
        pairs = _pairs_from_mcs(reactant, product)
    return _orders_from_pairs(reactant, product, pairs)

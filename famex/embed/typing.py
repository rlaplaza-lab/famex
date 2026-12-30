"""UFF atom typing and ideal bond lengths.

Tabulated types are transcribed from Rappé et al., J. Am. Chem. Soc. 1992,
114, 10024. Elements without a matching type use ASE covalent radii and a
coordination-number angle. Four-coordinate centers default to tetrahedral;
ordinary SMILES does not distinguish square-planar metals.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ase.data import covalent_radii, vdw_radii

from famex.embed.parse import MolGraph
from famex.utils.validation import bond_key

PYRAMIDAL_ELEMENTS: frozenset[str] = frozenset({"P", "As", "Sb", "Bi", "S", "Se", "Te"})
CN_ANGLE_TARGETS: dict[int, tuple[float, ...]] = {
    5: (0.5 * math.pi, 2.0 * math.pi / 3.0, math.pi),
    6: (0.5 * math.pi, math.pi),
}

_MIN_BOND_LENGTH = 0.4
_BOND_K_MIN, _BOND_K_MAX = 50.0, 5000.0
_ANGLE_K_MIN, _ANGLE_K_MAX = 10.0, 2000.0
_FALLBACK_R_COV = 1.2
_FALLBACK_MIN_X = 2.5
_FALLBACK_D = 0.05
_FALLBACK_ZSTAR = 1.5
_FALLBACK_CHI = 2.2
_PYRAMIDAL_THETA_DEG = 100.0
DOUBLE_ORDER_THRESHOLD = 1.75
_TRIPLE_ORDER_LO = 2.5
NORM_EPS = 1e-8
_ANGLE_DEGENERATE_R2_TOL = 1e-4
_ANGLE_ZSTAR_PRODUCT_FLOOR = 1e-6
_ANGLE_DEGENERATE_K_SCALE = 200.0
_ANGLE_FALLBACK_K_SCALE = 100.0


@dataclass(frozen=True)
class AtomParams:
    """Parameters used for bounds and the short UFF-like cleanup."""

    name: str
    z: int
    r: float
    theta: float
    x: float
    d: float
    zstar: float
    chi: float
    cn: int


def uff_type_name(
    element: str,
    aromatic: bool,
    orders: list[float],
    cn: int,
    charge: int = 0,
) -> str | None:
    """Map an atom to a tabulated UFF type, or ``None`` to synthesize one."""
    n_double = sum(1 for order in orders if DOUBLE_ORDER_THRESHOLD <= order < _TRIPLE_ORDER_LO)
    n_triple = sum(1 for order in orders if order >= _TRIPLE_ORDER_LO)
    if element in {"H", "F", "Cl", "Br", "I"}:
        return {"H": "H_", "F": "F_", "Cl": "Cl", "Br": "Br", "I": "I_"}[element]
    if element == "C":
        if aromatic:
            return "C_R"
        if n_triple or n_double >= 2:
            return "C_1"
        return "C_2" if (n_double or (cn == 3 and charge >= 0)) else "C_3"
    if element == "N":
        if aromatic or (n_double and cn >= 3):
            return "N_R"
        if n_triple or n_double >= 2 or cn <= 1:
            return "N_1"
        return "N_2" if (n_double or cn == 2) else "N_3"
    if element == "O":
        if aromatic:
            return "O_R"
        if n_triple:
            return "O_1"
        return "O_2" if n_double else "O_3"
    if element == "S":
        if aromatic and cn <= 2:
            return "S_R"
        return {2: "S_3+2", 3: "S_3+4", 4: "S_3+6"}.get(max(cn, 2))
    if element == "P":
        if cn <= 3 and n_double == 0:
            return "P_3+3"
        return "P_3+5" if ((cn == 3 and n_double == 1) or cn == 4) else None
    if element == "B":
        return "B_2" if cn <= 3 else "B_3"
    if element == "Si":
        return "Si3" if cn == 4 else None
    return None


@lru_cache(maxsize=1)
def _load_uff_data() -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    float,
    float,
]:
    with Path(__file__).with_name("uff_params.json").open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    table = {
        str(name): {
            "r": float(row["r"]),
            "theta": float(row["theta"]),
            "x": float(row["x"]),
            "d": float(row["d"]),
            "zstar": float(row["zstar"]),
            "chi": max(float(row["chi"]), 0.1),
        }
        for name, row in data["types"].items()
    }
    defaults: dict[str, dict[str, float]] = {}
    for name, row in table.items():
        match = re.match(r"^[A-Z][a-z]?", name)
        if match is not None:
            defaults.setdefault(match.group(0), row)
    return table, defaults, float(data["lambda_bo"]), float(data["k_scale"])


def _synthesize(element: str, z: int, cn: int) -> AtomParams:
    base = _load_uff_data()[1].get(element)
    r_cov = float(covalent_radii[z]) if 0 <= z < len(covalent_radii) else float("nan")
    if not math.isfinite(r_cov) or r_cov <= 0.2:
        r_cov = _FALLBACK_R_COV
    if base is not None:
        x_value = base["x"]
    else:
        vdw = float(vdw_radii[z]) if 0 <= z < len(vdw_radii) else float("nan")
        x_value = (
            max(_FALLBACK_MIN_X, 2.0 * vdw)
            if (math.isfinite(vdw) and vdw > 0.2)
            else max(_FALLBACK_MIN_X, 2.0 * r_cov + 0.8)
        )
    if cn == 3 and element in PYRAMIDAL_ELEMENTS:
        theta = _PYRAMIDAL_THETA_DEG
    elif cn <= 2:
        theta = 180.0
    elif cn == 3:
        theta = 120.0
    else:
        theta = 109.471 if cn == 4 else 90.0
    return AtomParams(
        name=f"{element}{cn}",
        z=z,
        r=r_cov,
        theta=theta,
        x=x_value,
        d=base["d"] if base is not None else _FALLBACK_D,
        zstar=base["zstar"] if base is not None else _FALLBACK_ZSTAR,
        chi=base["chi"] if base is not None else _FALLBACK_CHI,
        cn=cn,
    )


def assign_parameters(graph: MolGraph) -> list[AtomParams]:
    """Assign one :class:`AtomParams` record per atom."""
    table = _load_uff_data()[0]
    neigh = graph.neighbor_lists
    params: list[AtomParams] = []
    for index, element in enumerate(graph.elements):
        orders = [graph.bond_orders[bond_key(index, nb)] for nb in neigh[index]]
        total_cn = len(orders) + int(graph.implicit_h[index])
        charge = int(graph.charges[index])
        name = uff_type_name(element, graph.aromatic[index], orders, total_cn, charge=charge)
        if name is not None and name in table:
            row = table[name]
            params.append(
                AtomParams(
                    name=name,
                    z=graph.numbers[index],
                    r=row["r"],
                    theta=row["theta"],
                    x=row["x"],
                    d=row["d"],
                    zstar=row["zstar"],
                    chi=row["chi"],
                    cn=total_cn,
                )
            )
        else:
            params.append(_synthesize(element, graph.numbers[index], total_cn))
    return params


def bond_length(a: AtomParams, b: AtomParams, order: float) -> float:
    """UFF equilibrium distance (Angstrom), including bond-order and electronegativity corrections."""
    lam = _load_uff_data()[2]
    rij = a.r + b.r
    if order > 0.0 and abs(order - 1.0) > 1e-8:
        rij -= lam * (a.r + b.r) * math.log(order)
    denom = a.chi * a.r + b.chi * b.r
    if denom > 1e-8:
        rij -= a.r * b.r * (math.sqrt(a.chi) - math.sqrt(b.chi)) ** 2 / denom
    return max(rij, _MIN_BOND_LENGTH)


def bond_force_constant(a: AtomParams, b: AtomParams, length: float) -> float:
    """Harmonic bond constant in kcal/mol/Angstrom^2."""
    k_scale = _load_uff_data()[3]
    return float(
        min(
            max(k_scale * a.zstar * b.zstar / max(length, _MIN_BOND_LENGTH) ** 3, _BOND_K_MIN),
            _BOND_K_MAX,
        )
    )


def angle_force_constant(
    z_i: float,
    z_k: float,
    r_ij: float,
    r_jk: float,
    theta_deg: float,
) -> float:
    """Harmonic angle constant in kcal/mol/radian^2 for the end atoms ``i`` and ``k``."""
    k_scale = _load_uff_data()[3]
    cos_t = math.cos(math.radians(theta_deg))
    rik2 = r_ij * r_ij + r_jk * r_jk - 2.0 * r_ij * r_jk * cos_t
    if rik2 < _ANGLE_DEGENERATE_R2_TOL:
        k = _ANGLE_DEGENERATE_K_SCALE * math.sqrt(max(z_i * z_k, _ANGLE_ZSTAR_PRODUCT_FLOOR))
    else:
        rik = math.sqrt(rik2)
        # UFF eq. 13: beta = 664.12 / (r_ij * r_jk) cancels the r_ij * r_jk prefactor.
        k = (
            k_scale
            * z_i
            * z_k
            / rik**5
            * (3.0 * r_ij * r_jk * (1.0 - cos_t * cos_t) - rik2 * cos_t)
        )
    if not math.isfinite(k) or k <= 0.0:
        k = _ANGLE_FALLBACK_K_SCALE * math.sqrt(max(z_i * z_k, _ANGLE_ZSTAR_PRODUCT_FLOOR))
    return float(min(max(k, _ANGLE_K_MIN), _ANGLE_K_MAX))


def preferred_angle(theta: float, theta0: float, cn: int) -> float:
    """Return the reference angle in radians (multi-well for CN >= 5)."""
    targets = CN_ANGLE_TARGETS.get(min(cn, 6)) if cn >= 5 else None
    return min(targets, key=lambda target: abs(theta - target)) if targets else theta0


def resolve_ideal_bonds(
    graph: MolGraph,
    params: Sequence[AtomParams],
    ideal_bonds: Mapping[tuple[int, int], float] | None = None,
) -> Mapping[tuple[int, int], float]:
    """Return ``{bond_key(i, j): ideal_length}`` reusing ``ideal_bonds`` when present."""
    if ideal_bonds is not None and len(ideal_bonds) >= len(graph.bonds):
        if all(bond_key(i, j) in ideal_bonds for i, j, _order in graph.bonds):
            return ideal_bonds
    if ideal_bonds is None:
        return {
            bond_key(i, j): bond_length(params[i], params[j], order) for i, j, order in graph.bonds
        }
    return {
        (k := bond_key(i, j)): ideal_bonds[k]
        if k in ideal_bonds
        else bond_length(params[i], params[j], order)
        for i, j, order in graph.bonds
    }

"""Symmetry handling for thermochemistry and force/Hessian projection.

When neither a symmetry number nor a point group is supplied, libmolsymm
(``molsymm``) detects σ from the geometry. With libmolsymm 2.0+, the same
detection drives optional force and Hessian symmetrization.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.physics_constants import DEFAULT_SYMMETRY_TOLERANCE
from famex.utils.hessian_ops import symmetrize_hessian
from famex.utils.kabsch import kabsch_transform
from famex.utils.logging import get_famex_logger

__all__ = [
    "MolecularSymmetry",
    "MolecularSymmetryPolicy",
    "SymmetryHandler",
    "detect_symmetry_from_atoms",
    "endpoints_share_point_group_axis",
    "expected_point_group_order",
    "finalize_assembled_hessian",
    "get_point_group_symmetry_number",
    "is_path_workflow",
    "iter_unwrapped_calculators",
    "molecular_symmetry_from_calculator",
    "project_assembled_hessian",
    "resolve_point_group_and_symmetry_number",
    "tighten_analysis_if_order_mismatch",
    "unwrap_symmetry_calculator",
]

logger = get_famex_logger(__name__)

# Standard tabulated point groups (kept for backward compatibility; arbitrary axial
# orders C_n, C_{nv}, C_{nh}, D_n, D_{nh}, D_{nd}, S_{2m} are also parsed analytically).
POINT_GROUP_SYMMETRY_NUMBERS = {
    "C1": 1,
    "Cs": 1,
    "Ci": 1,
    "C2": 2,
    "C3": 3,
    "C4": 4,
    "C5": 5,
    "C6": 6,
    "C7": 7,
    "C8": 8,
    "D2": 4,
    "D3": 6,
    "D4": 8,
    "D5": 10,
    "D6": 12,
    "D7": 14,
    "D8": 16,
    "C2v": 2,
    "C3v": 3,
    "C4v": 4,
    "C5v": 5,
    "C6v": 6,
    "C7v": 7,
    "C8v": 8,
    "C2h": 2,
    "C3h": 3,
    "C4h": 4,
    "C5h": 5,
    "C6h": 6,
    "C7h": 7,
    "C8h": 8,
    "D2h": 4,
    "D3h": 6,
    "D4h": 8,
    "D5h": 10,
    "D6h": 12,
    "D7h": 14,
    "D8h": 16,
    "D2d": 4,
    "D3d": 6,
    "D4d": 8,
    "D5d": 10,
    "D6d": 12,
    "D7d": 14,
    "D8d": 16,
    "S4": 2,
    "S6": 3,
    "S8": 4,
    "T": 12,
    "Th": 12,
    "Td": 12,
    "O": 24,
    "Oh": 24,
    "Cinfv": 1,
    "Dinfh": 2,
    "I": 60,
    "Ih": 60,
    "Kh": 1,
}

_AXIAL_PG_RE = re.compile(r"^([CDS])(\d+)([vhd]?)$")
_AXIS_DOT_TOL = 1e-2
_NO_PRINCIPAL_AXIS = frozenset({"C1", "Cs", "Ci", "Cinfv", "Dinfh", "Kh"})
_PATH_STRATEGIES = frozenset({"neb", "cineb", "growing_string", "gsm", "dhs", "irc", "interpolate"})


def _parse_schoenflies(point_group: str) -> tuple[int, int | None] | None:
    """Return ``(symmetry_number, group_order)`` for a Schoenflies symbol, or ``None``."""
    pg = point_group.strip()
    fixed: dict[str, tuple[int, int | None]] = {
        "C1": (1, 1),
        "Cs": (1, 2),
        "Ci": (1, 2),
        "T": (12, 12),
        "Td": (12, 24),
        "Th": (12, 24),
        "O": (24, 24),
        "Oh": (24, 48),
        "I": (60, 60),
        "Ih": (60, 120),
        "Cinfv": (1, None),
        "Dinfh": (2, None),
        "Kh": (1, None),
    }
    if pg in fixed:
        return fixed[pg]

    match = _AXIAL_PG_RE.match(pg)
    if match is None:
        return None
    family, order_str, suffix = match.groups()
    n = int(order_str)
    if family == "C":
        if n < 1:
            return None
        if suffix == "":
            return (n, n)
        if n >= 2 and suffix in {"v", "h"}:
            return (n, 2 * n)
        return None
    if family == "D":
        if n < 2:
            return None
        if suffix == "":
            return (2 * n, 2 * n)
        if suffix in {"h", "d"}:
            return (2 * n, 4 * n)
        return None
    if family == "S":
        if suffix == "" and n >= 4 and n % 2 == 0:
            return (n // 2, n)
        return None
    return None


def expected_point_group_order(point_group: str) -> int | None:
    """Return exact finite group order ``|G|`` for ``point_group``, or ``None`` if continuous/unknown."""
    parsed = _parse_schoenflies(point_group)
    return parsed[1] if parsed is not None else None


def _warn_assumption(message: str, exc: BaseException | None = None) -> None:
    if exc is not None:
        message = f"{message} ({exc})"
    logger.warning("%s", message)


def get_point_group_symmetry_number(point_group: str) -> int:
    """Get rotational symmetry number σ for any valid Schoenflies point group."""
    cleaned = point_group.strip()
    parsed = _parse_schoenflies(cleaned)
    if parsed is not None:
        return parsed[0]
    msg = (
        f"Unknown point group: {cleaned}. "
        f"Known point groups: {list(POINT_GROUP_SYMMETRY_NUMBERS.keys())}"
    )
    raise ValueError(msg)


def _atomic_numbers(atoms: Atoms) -> list[int]:
    return [int(z) for z in atoms.get_atomic_numbers()]


def _positions(atoms: Atoms) -> NDArray[np.float64]:
    return np.asarray(atoms.get_positions(), dtype=np.float64)


def _centered_positions(atoms: Atoms) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(com_centered_positions, com)`` for origin-invariant molsymm calls."""
    pos = _positions(atoms)
    if len(pos) == 0:
        return pos, np.zeros(3, dtype=np.float64)
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    total_mass = float(np.sum(masses))
    if np.isfinite(total_mass) and total_mass > 0.0:
        com = np.sum(pos * masses[:, None], axis=0) / total_mass
    else:
        com = pos.mean(axis=0)
    return np.asarray(pos - com, dtype=np.float64), np.asarray(com, dtype=np.float64)


def tighten_analysis_if_order_mismatch(
    analysis: Any,
    numbers: list[int],
    centered: NDArray[np.float64],
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
    target_subgroup: str | None = None,
) -> tuple[Any, bool]:
    """Retry ``molsymm.analyze`` with tighter primary tolerance when group order mismatches."""
    pg = str(analysis.point_group)
    exp_order = expected_point_group_order(pg)
    if exp_order is None or int(analysis.order) == exp_order:
        return analysis, True
    tighter = min(primary * 0.25, DEFAULT_SYMMETRY_TOLERANCE)
    if tighter < primary:
        analysis_tight = molsymm.analyze(numbers, centered, primary=tighter)
        if (
            target_subgroup
            and target_subgroup != "C1"
            and str(analysis_tight.point_group) != target_subgroup
        ):
            analysis_tight.select_subgroup(target_subgroup)
        pg_tight = str(analysis_tight.point_group)
        exp_tight = expected_point_group_order(pg_tight)
        if exp_tight is None or int(analysis_tight.order) == exp_tight:
            return analysis_tight, True
        return analysis_tight, False
    return analysis, False


def _analyze_validated(
    atoms: Atoms,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
) -> Any | None:
    """Run ``molsymm.analyze`` on COM-centered coordinates and verify finite group order."""
    numbers = _atomic_numbers(atoms)
    centered, _com = _centered_positions(atoms)
    analysis = molsymm.analyze(numbers, centered, primary=primary)
    refined, valid = tighten_analysis_if_order_mismatch(
        analysis, numbers, centered, primary=primary
    )
    if not valid:
        pg = str(refined.point_group)
        exp_order = expected_point_group_order(pg)
        logger.debug(
            "molsymm reported point group %s with inconsistent order %d (expected %s); "
            "treating detection as invalid",
            pg,
            int(refined.order),
            exp_order,
        )
        return None
    return refined


def detect_symmetry_from_atoms(
    atoms: Atoms,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
) -> tuple[int, str]:
    """Return ``(symmetry_number, point_group)`` via molsymm.

    A failed or inconsistent detection returns ``(1, "C1")``.
    """
    if len(atoms) == 0:
        return 1, "C1"
    try:
        analysis = _analyze_validated(atoms, primary=primary)
        if analysis is None:
            return 1, "C1"
        point_group = str(analysis.point_group)
        symmetry_number = int(analysis.symmetry_number)
        if symmetry_number <= 0:
            return 1, "C1"
        return symmetry_number, point_group
    except (RuntimeError, ValueError, TypeError) as exc:
        _warn_assumption("molsymm symmetry detection failed; assuming C1 symmetry", exc)
        return 1, "C1"


def _symmetry_number_via_molsymm(
    atoms: Atoms,
    point_group: str,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
) -> int | None:
    """Query molsymm for the rotational symmetry number of ``point_group``."""
    try:
        centered, _com = _centered_positions(atoms)
        analysis = molsymm.analyze(_atomic_numbers(atoms), centered, primary=primary)
        if str(analysis.point_group) != point_group:
            analysis.select_subgroup(point_group)
        sigma = int(analysis.symmetry_number)
        return sigma if sigma > 0 else None
    except (RuntimeError, ValueError, TypeError):
        return None


def _principal_axis_lab(atoms: Atoms, analysis: Any) -> NDArray[np.float64] | None:
    """Lab-frame Cotton principal axis (+z in analysis frame)."""
    if str(analysis.point_group) in _NO_PRINCIPAL_AXIS:
        return None

    centered = _positions(atoms)
    centered = centered - centered.mean(axis=0)
    frame = np.asarray(analysis.frame_xyz, dtype=np.float64)
    frame_centered = frame - frame.mean(axis=0)
    if frame_centered.shape != centered.shape:
        return None

    rotation, _translation, _rmsd = kabsch_transform(centered, frame_centered)
    axis = rotation.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return None
    return np.asarray(axis / norm, dtype=np.float64)


def _linear_axis_lab(atoms: Atoms) -> NDArray[np.float64] | None:
    """Return unit molecular axis in lab frame for linear molecules (``N >= 2``)."""
    centered, _com = _centered_positions(atoms)
    if len(centered) < 2:
        return None
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if s.size == 0 or float(s[0]) < 1e-12:
        return None
    axis = np.asarray(vt[0], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    return np.asarray(axis / norm, dtype=np.float64) if norm >= 1e-12 else None


def _convex_blend_preserves_point_group(
    atoms_a: Atoms,
    atoms_b: Atoms,
    pg: str,
    *,
    primary: float,
) -> bool:
    """Return True if an asymmetric COM-centered blend preserves ``pg`` in the lab frame."""
    if len(atoms_a) != len(atoms_b):
        return False
    numbers_a = _atomic_numbers(atoms_a)
    if numbers_a != _atomic_numbers(atoms_b):
        return False
    centered_a, _com_a = _centered_positions(atoms_a)
    centered_b, _com_b = _centered_positions(atoms_b)
    blend = np.asarray(0.63 * centered_a + 0.37 * centered_b, dtype=np.float64)
    try:
        molsymm.symmetrize(numbers_a, blend, pg, primary=primary)
    except (RuntimeError, ValueError, TypeError):
        return False
    return True


def endpoints_share_point_group_axis(
    atoms_a: Atoms,
    atoms_b: Atoms,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
    axis_tol: float = _AXIS_DOT_TOL,
    point_group: str | None = None,
) -> bool:
    """Return True when endpoints share the same non-C1 PG and symmetry orientation."""
    try:
        analysis_a = _analyze_validated(atoms_a, primary=primary)
        analysis_b = _analyze_validated(atoms_b, primary=primary)
        if analysis_a is None or analysis_b is None:
            return False
        if point_group is not None:
            target_pg = point_group.strip()
            if str(analysis_a.point_group) != target_pg:
                analysis_a.select_subgroup(target_pg)
            if str(analysis_b.point_group) != target_pg:
                analysis_b.select_subgroup(target_pg)
    except (RuntimeError, ValueError, TypeError):
        return False

    pg = str(analysis_a.point_group)
    if pg in {"C1", "Kh"} or pg != str(analysis_b.point_group):
        return False

    if pg in {"Cinfv", "Dinfh"}:
        lin_a = _linear_axis_lab(atoms_a)
        lin_b = _linear_axis_lab(atoms_b)
        if lin_a is None or lin_b is None:
            return False
        if abs(float(np.dot(lin_a, lin_b))) < (1.0 - axis_tol):
            return False
        return _convex_blend_preserves_point_group(atoms_a, atoms_b, pg, primary=primary)

    if pg in {"Cs", "Ci"}:
        return _convex_blend_preserves_point_group(atoms_a, atoms_b, pg, primary=primary)

    axis_a = _principal_axis_lab(atoms_a, analysis_a)
    axis_b = _principal_axis_lab(atoms_b, analysis_b)
    if axis_a is None or axis_b is None:
        return False
    return abs(float(np.dot(axis_a, axis_b))) >= (1.0 - axis_tol)


@dataclass
class MolecularSymmetryPolicy:
    """User-facing knobs for molecular point-group enforcement."""

    enabled: bool = True
    point_group: str | None = None
    primary: float = DEFAULT_SYMMETRY_TOLERANCE


class MolecularSymmetry:
    """Resolve a point group and project forces / Hessians with libmolsymm 2.0."""

    def __init__(
        self,
        policy: MolecularSymmetryPolicy | None = None,
        *,
        atoms_list: list[Atoms] | None = None,
        is_path: bool = False,
    ) -> None:
        self.policy = policy or MolecularSymmetryPolicy()
        self.active = False
        self.resolved_point_group = "C1"
        self.symmetry_number = 1
        self._projection_warned = False

        if not self.policy.enabled:
            return

        structures = atoms_list or []
        if not structures:
            return

        symmetrized_positions: list[NDArray[np.float64]] | None = None
        user_pg = self.policy.point_group
        if user_pg is not None:
            user_pg = user_pg.strip()
            if not user_pg:
                raise ValueError("A point group must be supplied to project the geometry.")
            symmetrized_positions = [
                self._compute_symmetrized_positions(atoms, user_pg) for atoms in structures
            ]
            candidate_first = structures[0].copy()
            candidate_first.set_constraint()
            candidate_first.positions = symmetrized_positions[0]
            self.symmetry_number, self.resolved_point_group = (
                resolve_point_group_and_symmetry_number(
                    user_pg,
                    atoms=candidate_first,
                    primary=self.policy.primary,
                    warn_on_fallback=True,
                )
            )
        else:
            self.symmetry_number, self.resolved_point_group = detect_symmetry_from_atoms(
                structures[0], primary=self.policy.primary
            )

        if is_path and len(structures) >= 2:
            if symmetrized_positions is not None:
                cand_a = structures[0].copy()
                cand_a.set_constraint()
                cand_a.positions = symmetrized_positions[0]
                cand_b = structures[-1].copy()
                cand_b.set_constraint()
                cand_b.positions = symmetrized_positions[-1]
                shared_axis = endpoints_share_point_group_axis(
                    cand_a,
                    cand_b,
                    primary=self.policy.primary,
                    point_group=user_pg,
                )
            else:
                shared_axis = endpoints_share_point_group_axis(
                    structures[0],
                    structures[-1],
                    primary=self.policy.primary,
                )
            if not shared_axis:
                logger.info(
                    "Path symmetry inactive: endpoints do not share the same "
                    "point group and principal axis (resolved=%s)",
                    self.resolved_point_group,
                )
                return

        if self.resolved_point_group == "C1":
            return

        if symmetrized_positions is not None:
            for atoms, positions in zip(structures, symmetrized_positions, strict=True):
                atoms.set_positions(positions)

        self.active = True
        logger.info(
            "Point-group symmetry active: %s (σ=%d)",
            self.resolved_point_group,
            self.symmetry_number,
        )

    @property
    def should_project(self) -> bool:
        return self.policy.enabled and self.active and self.resolved_point_group != "C1"

    def _compute_symmetrized_positions(self, atoms: Atoms, pg: str) -> NDArray[np.float64]:
        primary = self.policy.primary
        centered, com = _centered_positions(atoms)
        try:
            out = molsymm.symmetrize(
                _atomic_numbers(atoms),
                centered,
                pg,
                primary=primary,
            )
        except RuntimeError as exc:
            raise ValueError(
                f"Geometry is not compatible with point group '{pg}' "
                f"within tolerance {primary:g} Å."
            ) from exc
        return np.asarray(out.positions, dtype=np.float64) + com

    def project_forces(self, atoms: Atoms, forces: NDArray[np.floating]) -> NDArray[np.float64]:
        """Project Cartesian forces onto the resolved point group."""
        forces_arr = np.asarray(forces, dtype=np.float64)
        if not self.should_project:
            return forces_arr
        out = self._symmetrize(atoms, forces=forces_arr, hessian=None)
        if out is None or out.forces is None:
            return forces_arr
        projected = np.asarray(out.forces, dtype=np.float64)
        return projected.reshape(-1, 3) if projected.ndim == 1 else projected

    def project_hessian(self, atoms: Atoms, hessian: NDArray[np.floating]) -> NDArray[np.float64]:
        """Project a Cartesian Hessian onto the resolved point group."""
        hessian_arr = np.asarray(hessian, dtype=np.float64)
        if not self.should_project:
            return hessian_arr
        out = self._symmetrize(atoms, forces=None, hessian=hessian_arr)
        if out is None or out.hessian is None:
            return hessian_arr
        return np.asarray(out.hessian, dtype=np.float64)

    def _symmetrize(
        self,
        atoms: Atoms,
        *,
        forces: NDArray[np.float64] | None,
        hessian: NDArray[np.float64] | None,
    ) -> Any | None:
        centered, _com = _centered_positions(atoms)
        try:
            return molsymm.symmetrize(
                _atomic_numbers(atoms),
                centered,
                self.resolved_point_group,
                forces=forces,
                hessian=hessian,
                primary=self.policy.primary,
            )
        except RuntimeError as exc:
            if self.policy.point_group and str(self.policy.point_group).strip():
                raise RuntimeError(
                    f"Point-group projection with explicit '{self.resolved_point_group}' "
                    f"failed: {exc}"
                ) from exc
            if not self._projection_warned:
                logger.warning(
                    "Point-group projection with '%s' failed mid-run; "
                    "using unsymmetrized derivatives (%s)",
                    self.resolved_point_group,
                    exc,
                )
                self._projection_warned = True
            return None


def is_path_workflow(*, target: str | None, strategy: str | None) -> bool:
    """Return True for multi-image path strategies / targets."""
    if (target or "").strip().lower() == "path":
        return True
    return (strategy or "").strip().lower() in _PATH_STRATEGIES


def resolve_point_group_and_symmetry_number(
    point_group: str,
    *,
    atoms: Atoms | None = None,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
    warn_on_fallback: bool = True,
) -> tuple[int, str]:
    """Resolve ``(symmetry_number, point_group)``, falling back to ``molsymm`` then ``C1``."""
    try:
        return get_point_group_symmetry_number(point_group), point_group
    except ValueError as exc:
        fallback_sigma = (
            _symmetry_number_via_molsymm(atoms, point_group, primary=primary)
            if atoms is not None
            else None
        )
        if fallback_sigma is not None:
            return fallback_sigma, point_group
        if warn_on_fallback:
            _warn_assumption(
                f"Could not determine symmetry number from point group "
                f"'{point_group}'. Using C1 symmetry (symmetry_number=1).",
                exc,
            )
        return 1, "C1"


def iter_unwrapped_calculators(calculator: Any | None) -> Iterator[Any]:
    """Yield ``calculator`` and any nested ``.calculator`` targets without cycling."""
    seen: set[int] = set()
    current = calculator
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        own_dict = vars(current) if hasattr(current, "__dict__") else {}
        current = own_dict.get("calculator", getattr(current, "calculator", None))


def molecular_symmetry_from_calculator(calculator: Any | None) -> MolecularSymmetry | None:
    """Return a ``MolecularSymmetry`` attached directly to ``calculator`` or nested wrappers."""
    for current in iter_unwrapped_calculators(calculator):
        own_dict = vars(current) if hasattr(current, "__dict__") else {}
        symmetry = own_dict.get("molecular_symmetry")
        if symmetry is None and "calculator" not in own_dict:
            symmetry = getattr(current, "molecular_symmetry", None)
        if isinstance(symmetry, MolecularSymmetry):
            return symmetry
    return None


def unwrap_symmetry_calculator(calculator: Any) -> Any:
    """Return ``calculator`` with ``SymmetryCalculatorWrapper`` layers stripped.

    Outer non-symmetry wrappers (such as ``ProfilerCalculatorWrapper``) are
    preserved around the unwrapped calculator so force-evaluation accounting
    remains accurate during displaced finite-difference evaluations.
    """

    def _unwrap(current: Any, seen: set[int]) -> Any:
        if current is None or id(current) in seen:
            return current
        seen.add(id(current))
        own_dict = vars(current) if hasattr(current, "__dict__") else {}
        if not own_dict:
            return current
        symmetry = own_dict.get("molecular_symmetry")
        inner = own_dict.get("calculator")
        if isinstance(symmetry, MolecularSymmetry) and inner is not None:
            return _unwrap(inner, seen)
        profiler = own_dict.get("profiler")
        if inner is not None and profiler is not None:
            unwrapped_inner = _unwrap(inner, seen)
            if unwrapped_inner is not inner:
                try:
                    return type(current)(unwrapped_inner, profiler)
                except TypeError:
                    return unwrapped_inner
        return current

    return _unwrap(calculator, set())


def project_assembled_hessian(
    atoms: Atoms,
    hessian: NDArray[np.floating],
    calculator: Any | None = None,
    molecular_symmetry: MolecularSymmetry | None = None,
    indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Project an assembled Hessian when an active MolecularSymmetry is available."""
    hessian_arr = np.asarray(hessian, dtype=np.float64)
    symmetry = molecular_symmetry or molecular_symmetry_from_calculator(calculator)
    if symmetry is None or not symmetry.should_project:
        return hessian_arr

    n_atoms = len(atoms)
    if hessian_arr.shape != (3 * n_atoms, 3 * n_atoms):
        return hessian_arr

    if indices is not None:
        idx_list = [int(i) for i in indices]
        if len(idx_list) != n_atoms or set(idx_list) != set(range(n_atoms)):
            return hessian_arr
        if idx_list != list(range(n_atoms)):
            pos_of_atom = [0] * n_atoms
            for pos, atom_idx in enumerate(idx_list):
                pos_of_atom[atom_idx] = pos
            to_canonical = [3 * pos_of_atom[a] + c for a in range(n_atoms) for c in range(3)]
            from_canonical = [3 * a + c for a in idx_list for c in range(3)]
            canonical = hessian_arr[np.ix_(to_canonical, to_canonical)]
            projected = symmetry.project_hessian(atoms, canonical)
            return np.asarray(projected[np.ix_(from_canonical, from_canonical)], dtype=np.float64)

    return symmetry.project_hessian(atoms, hessian_arr)


def finalize_assembled_hessian(
    atoms: Atoms,
    hessian: NDArray[np.floating],
    calculator: Any | None = None,
    molecular_symmetry: MolecularSymmetry | None = None,
    indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Symmetrize then project an assembled Hessian."""
    return project_assembled_hessian(
        atoms,
        symmetrize_hessian(hessian),
        calculator=calculator,
        molecular_symmetry=molecular_symmetry,
        indices=indices,
    )


class SymmetryHandler:
    """Handles symmetry corrections for thermodynamic calculations."""

    def __init__(
        self,
        symmetry_number: int | None = None,
        point_group: str | None = None,
        atoms: Atoms | None = None,
        warn_on_assumptions: bool = True,
    ) -> None:
        """Resolve σ: explicit number, then point group, then molsymm, then C1."""
        self.warn_on_assumptions = warn_on_assumptions
        self._symmetry_number = 1
        self._point_group = "C1"

        if symmetry_number is not None:
            if (
                isinstance(symmetry_number, bool)
                or not isinstance(symmetry_number, (int, np.integer))
                or int(symmetry_number) <= 0
            ):
                raise ValueError(
                    f"symmetry_number must be a positive integer, got {symmetry_number!r}"
                )
            self._symmetry_number = int(symmetry_number)
            if point_group is not None:
                self._point_group = point_group.strip()
            elif atoms is not None and len(atoms) > 0:
                _det_sigma, det_pg = detect_symmetry_from_atoms(atoms)
                self._point_group = det_pg
            else:
                self._point_group = "C1" if self._symmetry_number == 1 else "custom"
        elif point_group is not None:
            cleaned_pg = point_group.strip()
            self._symmetry_number, self._point_group = resolve_point_group_and_symmetry_number(
                cleaned_pg,
                atoms=atoms,
                warn_on_fallback=warn_on_assumptions,
            )
        elif atoms is not None:
            self._symmetry_number, self._point_group = detect_symmetry_from_atoms(atoms)
        elif warn_on_assumptions:
            _warn_assumption(
                "No symmetry number, point group, or atoms provided. "
                "Assuming C1 symmetry (symmetry_number=1)."
            )

    @property
    def symmetry_number(self) -> int:
        return self._symmetry_number

    @property
    def point_group(self) -> str:
        return self._point_group

    def __repr__(self) -> str:
        return (
            f"SymmetryHandler(symmetry_number={self.symmetry_number}, "
            f"point_group='{self.point_group}')"
        )

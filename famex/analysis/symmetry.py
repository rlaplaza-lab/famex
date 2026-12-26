"""Symmetry handling for thermochemistry, force/Hessian projection, and symmetry-reduced FD."""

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
from famex.analysis.utils import (
    atom_indices_to_dofs,
    evaluate_batch_forces,
    unconstrained_atoms_copy,
)
from famex.utils.hessian_ops import center_of_mass, max_hessian_asymmetry, symmetrize_hessian
from famex.utils.kabsch import proper_rotation_about_origin
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_non_periodic,
    require_positive_float,
    require_positive_int,
)

__all__ = [
    "MolecularSymmetry",
    "MolecularSymmetryPolicy",
    "SymmetryHandler",
    "build_symmetry_displacement_set",
    "detect_symmetry_from_atoms",
    "endpoints_share_point_group_axis",
    "finalize_assembled_hessian",
    "get_point_group_symmetry_number",
    "is_path_workflow",
    "iter_unwrapped_calculators",
    "molecular_symmetry_from_calculator",
    "resolve_point_group_and_symmetry_number",
    "try_symmetry_reduced_fd_hessian",
    "unique_displaced_atoms",
    "unwrap_symmetry_calculator",
]

logger = get_famex_logger(__name__)

_AXIAL_PG_RE = re.compile(r"^([CDS])(\d+)([vhd]?)$")
_AXIS_DOT_TOL = 1e-2  # ~8.1 deg angular pre-filter before exact operation verification
_ZERO_NORM_TOL = 1e-12
_ORDER_MISMATCH_TIGHTEN_FACTOR = 0.25  # Tolerance tightening factor when molsymm order disagrees
_PATH_STRATEGIES = frozenset({"neb", "cineb", "growing_string", "gsm", "dhs", "irc", "interpolate"})
_FIXED_POINT_GROUPS: dict[str, tuple[int, int | None]] = {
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


_POINT_GROUP_ALIASES: dict[str, str] = {"C1v": "Cs", "C1h": "Cs", "S2": "Ci"}
_MAX_IUPAC_ATOMIC_NUMBER = 118


def _normalize_point_group_symbol(point_group: str) -> str:
    """Normalize whitespace, infinity glyph, Schoenflies casing, and aliases (e.g. 'c1v' -> 'Cs')."""
    cleaned = point_group.strip().replace("∞", "inf")
    normalized = cleaned[0].upper() + cleaned[1:].lower() if cleaned else cleaned
    return _POINT_GROUP_ALIASES.get(normalized, normalized)


def _parse_schoenflies(point_group: str) -> tuple[int, int | None] | None:
    """Return ``(symmetry_number, group_order)`` for a Schoenflies symbol, or ``None``."""
    pg = _normalize_point_group_symbol(point_group)
    if pg in _FIXED_POINT_GROUPS:
        return _FIXED_POINT_GROUPS[pg]

    match = _AXIAL_PG_RE.match(pg)
    if match is None:
        return None
    family, order_str, suffix = match.groups()
    n = int(order_str)
    if family == "C" and n >= 2:
        if suffix == "":
            return (n, n)
        if suffix in {"v", "h"}:
            return (n, 2 * n)
    elif family == "D" and n >= 2:
        if suffix == "":
            return (2 * n, 2 * n)
        if suffix in {"h", "d"}:
            return (2 * n, 4 * n)
    elif family == "S" and suffix == "" and n >= 4 and n % 2 == 0:
        return (n // 2, n)
    return None


def _expected_point_group_order(point_group: str) -> int | None:
    """Return exact finite group order ``|G|`` for ``point_group``, or ``None`` if continuous/unknown."""
    parsed = _parse_schoenflies(point_group)
    return parsed[1] if parsed is not None else None


def _warn_assumption(message: str, exc: BaseException | None = None) -> None:
    logger.warning("%s", f"{message} ({exc})" if exc is not None else message)


def get_point_group_symmetry_number(point_group: str) -> int:
    """Get rotational symmetry number σ for any valid Schoenflies point group."""
    cleaned = _normalize_point_group_symbol(point_group)
    parsed = _parse_schoenflies(cleaned)
    if parsed is not None:
        return parsed[0]
    raise ValueError(
        f"Unknown point group: {cleaned}. "
        "Expected a Schoenflies symbol (e.g., C1, Cs, Ci, Cnv, Cnh, Dn, Dnh, Dnd, S2m, Td, Oh, Ih, Cinfv, Dinfh)."
    )


def _atomic_numbers(atoms: Atoms) -> list[int]:
    return [int(z) for z in atoms.get_atomic_numbers()]


_ISOTOPE_MASS_BUCKET_SCALE = 4.0  # 0.25 amu isotope mass resolution
_SYMMETRY_CONSTRAINTS_ATOL = 1e-6  # Å tolerance for symmetry invariance of constraints


def _centered_positions(atoms: Atoms) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(com_centered_positions, com)`` for origin-invariant molsymm calls."""
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    if len(pos) == 0:
        return pos, np.zeros(3, dtype=np.float64)
    com, _ = center_of_mass(pos, np.asarray(atoms.get_masses(), dtype=np.float64))
    return np.asarray(pos - com, dtype=np.float64), com


def _has_consistent_order(analysis: Any) -> bool:
    exp_order = _expected_point_group_order(str(analysis.point_group))
    return exp_order is None or int(analysis.order) == exp_order


def _isotope_species_numbers(atoms: Atoms) -> list[int]:
    """Return element numbers, distinguishing isotopes when same-Z atoms differ in mass."""
    numbers = _atomic_numbers(atoms)
    if len(numbers) <= 1:
        return numbers
    masses = np.asarray(atoms.get_masses(), dtype=np.float64)
    buckets = [
        round(float(m) * _ISOTOPE_MASS_BUCKET_SCALE) if (np.isfinite(m) and m > 0.0) else -1
        for m in masses
    ]
    seen_by_z: dict[int, int] = {}
    if not any(
        bucket >= 0 and abs(bucket - seen_by_z.setdefault(z, bucket)) >= 1
        for z, bucket in zip(numbers, buckets, strict=True)
    ):
        return numbers

    used_z = set(numbers)
    next_tag = _MAX_IUPAC_ATOMIC_NUMBER
    isotope_tags: dict[tuple[int, int], int] = {}
    result: list[int] = []
    for z, bucket in zip(numbers, buckets, strict=True):
        key = (z, bucket)
        if key not in isotope_tags:
            if z not in isotope_tags.values():
                isotope_tags[key] = z
            else:
                while next_tag in used_z and next_tag > 1:
                    next_tag -= 1
                if next_tag in used_z:
                    next_tag = max(used_z, default=_MAX_IUPAC_ATOMIC_NUMBER) + 1
                isotope_tags[key] = next_tag
                used_z.add(next_tag)
        result.append(isotope_tags[key])
    return result


def _analyze_validated(
    atoms: Atoms,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
    distinguish_isotopes: bool = False,
    target_subgroup: str | None = None,
) -> tuple[Any, NDArray[np.float64]] | None:
    """Run ``molsymm.analyze`` on COM-centered coordinates and verify finite group order."""
    numbers = _isotope_species_numbers(atoms) if distinguish_isotopes else _atomic_numbers(atoms)
    centered, com = _centered_positions(atoms)
    normalized_target = (
        _normalize_point_group_symbol(target_subgroup) if target_subgroup is not None else None
    )

    def _run_analysis(tol: float) -> Any:
        result = molsymm.analyze(numbers, centered, primary=tol)
        if (
            normalized_target
            and normalized_target != "C1"
            and str(result.point_group) != normalized_target
        ):
            result.select_subgroup(normalized_target)
        return result

    refined = _run_analysis(primary)
    valid = _has_consistent_order(refined)
    if not valid:
        tighter = min(primary * _ORDER_MISMATCH_TIGHTEN_FACTOR, DEFAULT_SYMMETRY_TOLERANCE)
        if tighter < primary:
            try:
                refined = _run_analysis(tighter)
                valid = _has_consistent_order(refined)
            except (RuntimeError, ValueError):
                valid = False
    if not valid:
        pg = str(refined.point_group)
        logger.debug(
            "molsymm reported point group %s with inconsistent order %d (expected %s); "
            "treating detection as invalid",
            pg,
            int(refined.order),
            _expected_point_group_order(pg),
        )
        return None
    return refined, com


def detect_symmetry_from_atoms(
    atoms: Atoms,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
    distinguish_isotopes: bool = True,
) -> tuple[int, str]:
    """Return ``(symmetry_number, point_group)`` via molsymm, or ``(1, "C1")`` on failure."""
    require_non_periodic(atoms, "detect_symmetry_from_atoms")
    primary = require_positive_float("primary", primary)
    if len(atoms) == 0:
        return 1, "C1"
    try:
        validated = _analyze_validated(
            atoms,
            primary=primary,
            distinguish_isotopes=distinguish_isotopes,
        )
        if validated is None:
            return 1, "C1"
        analysis, _com = validated
        symmetry_number = int(analysis.symmetry_number)
        return (symmetry_number, str(analysis.point_group)) if symmetry_number > 0 else (1, "C1")
    except (RuntimeError, ValueError) as exc:
        _warn_assumption("molsymm symmetry detection failed; assuming C1 symmetry", exc)
        return 1, "C1"


def _linear_axis_lab(atoms: Atoms) -> NDArray[np.float64] | None:
    """Return unit molecular axis in lab frame for linear molecules (``N >= 2``)."""
    centered, _com = _centered_positions(atoms)
    if len(centered) < 2:
        return None
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if s.size == 0 or float(s[0]) < _ZERO_NORM_TOL:
        return None
    return np.asarray(vt[0], dtype=np.float64)


def _symmetry_origin_coords(
    atoms: Atoms, analysis: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(coords_in_symmetry_origin, R_lab_to_cotton)`` for ``analysis``."""
    centered, _ = _centered_positions(atoms)
    frame = np.asarray(analysis.frame_xyz, dtype=np.float64)
    rot = proper_rotation_about_origin(centered - centered.mean(axis=0), frame - frame.mean(axis=0))
    origin = np.mean(centered - frame @ rot, axis=0)
    return np.asarray(centered - origin, dtype=np.float64), rot


def endpoints_share_point_group_axis(
    atoms_a: Atoms,
    atoms_b: Atoms,
    *,
    primary: float = DEFAULT_SYMMETRY_TOLERANCE,
    axis_tol: float = _AXIS_DOT_TOL,
    point_group: str | None = None,
) -> bool:
    """Return True when endpoints share the same non-C1 PG, lab orientation, and atom orbits."""
    numbers_a = _atomic_numbers(atoms_a)
    if len(atoms_a) != len(atoms_b) or numbers_a != _atomic_numbers(atoms_b):
        return False
    try:
        res_a = _analyze_validated(atoms_a, primary=primary, target_subgroup=point_group)
        res_b = _analyze_validated(atoms_b, primary=primary, target_subgroup=point_group)
    except (RuntimeError, ValueError):
        return False
    if res_a is None or res_b is None:
        return False
    analysis_a, analysis_b = res_a[0], res_b[0]

    pg = str(analysis_a.point_group)
    if pg in {"C1", "Kh"} or pg != str(analysis_b.point_group):
        return False

    if pg in {"Cinfv", "Dinfh"}:
        axis_a = _linear_axis_lab(atoms_a)
        axis_b = _linear_axis_lab(atoms_b)
        if (
            axis_a is None
            or axis_b is None
            or abs(float(np.dot(axis_a, axis_b))) < (1.0 - axis_tol)
        ):
            return False

    coords_a, rot_a = _symmetry_origin_coords(atoms_a, analysis_a)
    coords_b, _ = _symmetry_origin_coords(atoms_b, analysis_b)
    op_tol = 2.0 * float(primary)
    atom_idx = np.arange(len(numbers_a))
    for op in analysis_a.operations:
        op_lab = rot_a.T @ np.asarray(op, dtype=np.float64) @ rot_a
        dists_a = np.linalg.norm((coords_a @ op_lab.T)[:, None, :] - coords_a[None, :, :], axis=2)
        perm = np.argmin(dists_a, axis=1)
        if float(np.max(dists_a[atom_idx, perm])) > op_tol:
            return False
        if any(numbers_a[i] != numbers_a[int(perm[i])] for i in range(len(numbers_a))):
            return False
        if float(np.max(np.linalg.norm(coords_b @ op_lab.T - coords_b[perm], axis=1))) > op_tol:
            return False
    return True


@dataclass
class MolecularSymmetryPolicy:
    """User-facing knobs for molecular point-group enforcement."""

    enabled: bool = True
    point_group: str | None = None
    primary: float = DEFAULT_SYMMETRY_TOLERANCE


class MolecularSymmetry:
    """Resolve a point group and project forces / Hessians with libmolsymm."""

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

        structures = atoms_list or []
        for structure in structures:
            require_non_periodic(structure, "MolecularSymmetry")
        if not self.policy.enabled or not structures:
            return
        require_positive_float("primary", self.policy.primary)

        symmetrized_positions: list[NDArray[np.float64]] | None = None
        user_pg = self.policy.point_group
        if user_pg is not None:
            user_pg = _normalize_point_group_symbol(user_pg)
            if not user_pg:
                raise ValueError("A point group must be supplied to project the geometry.")
            if user_pg == "C1":
                return
            self.symmetry_number = get_point_group_symmetry_number(user_pg)
            self.resolved_point_group = user_pg
            symmetrized_positions = [
                self._compute_symmetrized_positions(atoms, user_pg) for atoms in structures
            ]
        else:
            # Born-Oppenheimer PES symmetry depends on nuclear charges, not isotopes.
            self.symmetry_number, self.resolved_point_group = detect_symmetry_from_atoms(
                structures[0],
                primary=self.policy.primary,
                distinguish_isotopes=False,
            )

        if is_path and len(structures) >= 2:
            if symmetrized_positions is not None:
                cand_a = _atoms_from_displacement_geometry(structures[0], symmetrized_positions[0])
                cand_b = _atoms_from_displacement_geometry(
                    structures[-1], symmetrized_positions[-1]
                )
                shared_axis = endpoints_share_point_group_axis(
                    cand_a, cand_b, primary=self.policy.primary, point_group=user_pg
                )
            else:
                shared_axis = endpoints_share_point_group_axis(
                    structures[0], structures[-1], primary=self.policy.primary
                )
            if not shared_axis:
                logger.info(
                    "Path symmetry inactive: endpoints do not share the same "
                    "point group and principal axis (resolved=%s)",
                    self.resolved_point_group,
                )
                self.resolved_point_group = "C1"
                self.symmetry_number = 1
                return

        if self.resolved_point_group == "C1":
            return

        if symmetrized_positions is not None:
            saved_positions = [atoms.get_positions().copy() for atoms in structures]
            for atoms, positions in zip(structures, symmetrized_positions, strict=True):
                atoms.set_positions(positions)
                if not np.allclose(
                    atoms.get_positions(), positions, atol=_SYMMETRY_CONSTRAINTS_ATOL, rtol=0.0
                ):
                    for target_atoms, orig_pos in zip(structures, saved_positions, strict=True):
                        target_atoms.positions = orig_pos
                    logger.warning(
                        "Constraints prevented projecting structure onto point group '%s'; "
                        "disabling point-group projection.",
                        self.resolved_point_group,
                    )
                    self.resolved_point_group = "C1"
                    self.symmetry_number = 1
                    return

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
            out = molsymm.symmetrize(_atomic_numbers(atoms), centered, pg, primary=primary)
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
        return np.asarray(out.forces, dtype=np.float64).reshape(-1, 3)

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
            if self.policy.point_group:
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
    return (target or "").strip().lower() == "path" or (
        strategy or ""
    ).strip().lower() in _PATH_STRATEGIES


def resolve_point_group_and_symmetry_number(
    point_group: str,
    *,
    warn_on_fallback: bool = True,
) -> tuple[int, str]:
    """Resolve ``(symmetry_number, point_group)``, falling back to ``C1`` for unknown symbols."""
    normalized = _normalize_point_group_symbol(point_group)
    try:
        return get_point_group_symmetry_number(normalized), normalized
    except ValueError as exc:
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
        own_dict = getattr(current, "__dict__", {})
        if "calculator" in own_dict:
            current = own_dict["calculator"]
        elif isinstance(getattr(type(current), "calculator", None), property):
            current = getattr(current, "calculator", None)
        else:
            break


def molecular_symmetry_from_calculator(calculator: Any | None) -> MolecularSymmetry | None:
    """Return a ``MolecularSymmetry`` attached directly to ``calculator`` or nested wrappers."""
    for current in iter_unwrapped_calculators(calculator):
        own_dict = getattr(current, "__dict__", {})
        symmetry = own_dict.get("molecular_symmetry")
        if symmetry is None and "calculator" not in own_dict:
            symmetry = getattr(current, "molecular_symmetry", None)
        if isinstance(symmetry, MolecularSymmetry):
            return symmetry
    return None


def unwrap_symmetry_calculator(calculator: Any) -> Any:
    """Return ``calculator`` with ``SymmetryCalculatorWrapper`` layers stripped."""

    def _unwrap(current: Any, seen: set[int]) -> Any:
        if current is None or id(current) in seen:
            return current
        seen.add(id(current))
        own_dict = getattr(current, "__dict__", {})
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


def finalize_assembled_hessian(
    atoms: Atoms,
    hessian: NDArray[np.floating],
    calculator: Any | None = None,
    molecular_symmetry: MolecularSymmetry | None = None,
    indices: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Symmetrize then project an assembled Hessian when MolecularSymmetry is active."""
    hessian_arr = symmetrize_hessian(hessian)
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
            to_canonical = atom_indices_to_dofs(np.argsort(idx_list).tolist())
            from_canonical = atom_indices_to_dofs(idx_list)
            canonical = hessian_arr[np.ix_(to_canonical, to_canonical)]
            projected = symmetry.project_hessian(atoms, canonical)
            return np.asarray(projected[np.ix_(from_canonical, from_canonical)], dtype=np.float64)

    return symmetry.project_hessian(atoms, hessian_arr)


class SymmetryHandler:
    """Handles symmetry corrections for thermodynamic calculations."""

    def __init__(
        self,
        symmetry_number: int | None = None,
        point_group: str | None = None,
        atoms: Atoms | None = None,
        warn_on_assumptions: bool = True,
        symmetry_tolerance: float = DEFAULT_SYMMETRY_TOLERANCE,
    ) -> None:
        """Resolve σ: explicit number, then point group, then molsymm, then C1."""
        symmetry_tolerance = require_positive_float("symmetry_tolerance", symmetry_tolerance)
        self._symmetry_number = 1
        self._point_group = "C1"

        if symmetry_number is not None:
            self._symmetry_number = require_positive_int("symmetry_number", symmetry_number)
            cleaned_pg = (
                _normalize_point_group_symbol(point_group) if point_group is not None else ""
            )
            if cleaned_pg:
                self._point_group = cleaned_pg
            elif atoms is not None and len(atoms) > 0:
                _, self._point_group = detect_symmetry_from_atoms(atoms, primary=symmetry_tolerance)
            else:
                self._point_group = "C1" if self._symmetry_number == 1 else "custom"
        elif point_group is not None:
            self._symmetry_number, self._point_group = resolve_point_group_and_symmetry_number(
                point_group,
                warn_on_fallback=warn_on_assumptions,
            )
        elif atoms is not None:
            self._symmetry_number, self._point_group = detect_symmetry_from_atoms(
                atoms, primary=symmetry_tolerance
            )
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


# ---------------------------------------------------------------------------
# Symmetry-reduced finite-difference Hessians via libmolsymm DisplacementSet
# ---------------------------------------------------------------------------


class _LabFrameDisplacementSet:
    """Wrap a COM-centered ``molsymm.DisplacementSet`` to return lab-frame coordinates."""

    def __init__(self, inner: Any, com_offset: NDArray[np.float64]) -> None:
        self._inner = inner
        self._offset = np.asarray(com_offset, dtype=np.float64).reshape(1, 3)

    @property
    def n(self) -> int:
        return int(self._inner.n)

    def _shift(self, geoms: Sequence[Any]) -> list[NDArray[np.float64]]:
        return [np.asarray(geom, dtype=np.float64).reshape(-1, 3) + self._offset for geom in geoms]

    @property
    def plus(self) -> list[NDArray[np.float64]]:
        return self._shift(self._inner.plus)

    @property
    def minus(self) -> list[NDArray[np.float64]]:
        return self._shift(self._inner.minus)

    def hessian_from_gradients(
        self,
        g_plus: Sequence[NDArray[np.float64]],
        g_minus: Sequence[NDArray[np.float64]],
    ) -> Any:
        return self._inner.hessian_from_gradients(g_plus, g_minus)


def _atoms_from_displacement_geometry(
    reference: Atoms,
    geometry: NDArray[np.floating],
    *,
    calc: Any | None = None,
) -> Atoms:
    """Copy ``reference`` and set positions from a DisplacementSet geometry."""
    return unconstrained_atoms_copy(reference, positions=geometry, calc=calc)


def unique_displaced_atoms(
    atoms: Atoms,
    displacement_set: Any,
    *,
    calculator: Any | None = None,
) -> tuple[list[Atoms], list[Atoms]]:
    """Build ASE Atoms for each plus/minus unique displacement geometry."""
    calc_source = calculator if calculator is not None else atoms.calc
    raw_calc = unwrap_symmetry_calculator(calc_source) if calc_source is not None else None
    return (
        [
            _atoms_from_displacement_geometry(atoms, geom, calc=raw_calc)
            for geom in displacement_set.plus
        ],
        [
            _atoms_from_displacement_geometry(atoms, geom, calc=raw_calc)
            for geom in displacement_set.minus
        ],
    )


def build_symmetry_displacement_set(
    atoms: Atoms,
    *,
    delta: float,
    molecular_symmetry: MolecularSymmetry | None = None,
    calculator: Any | None = None,
    indices: list[int] | None = None,
) -> Any | None:
    """Return a libmolsymm ``DisplacementSet`` when symmetry-reduced FD applies."""
    require_non_periodic(atoms, "build_symmetry_displacement_set")
    step = require_positive_float("delta", delta)
    symmetry = molecular_symmetry or molecular_symmetry_from_calculator(calculator)
    if symmetry is None or not symmetry.should_project:
        return None
    if indices is not None and list(indices) != list(range(len(atoms))):
        return None

    primary = float(symmetry.policy.primary)
    try:
        validated = _analyze_validated(
            atoms,
            primary=primary,
            distinguish_isotopes=False,
            target_subgroup=symmetry.resolved_point_group,
        )
        if validated is None:
            return None
        analysis, com = validated
        if str(analysis.point_group) == "C1" or int(analysis.order) <= 1:
            return None
        displacement_set = analysis.displacements(step=step)
        return (
            _LabFrameDisplacementSet(displacement_set, com) if int(displacement_set.n) > 0 else None
        )
    except (RuntimeError, ValueError) as exc:
        logger.debug("libmolsymm DisplacementSet unavailable: %s", exc)
        return None


def _evaluate_symmetry_reduced_hessian_with_asymmetry(
    atoms: Atoms,
    displacement_set: Any,
    *,
    calculator: Any,
    batch: bool = False,
    molecular_symmetry: MolecularSymmetry | None = None,
) -> tuple[NDArray[np.float64], float | None]:
    """Evaluate unique ± displacements and return ``(hessian, raw_asymmetry)``."""
    raw_calculator = unwrap_symmetry_calculator(calculator)
    plus_atoms, minus_atoms = unique_displaced_atoms(
        atoms, displacement_set, calculator=None if batch else raw_calculator
    )
    n_unique = len(plus_atoms)

    if batch:
        forces_all = evaluate_batch_forces(plus_atoms + minus_atoms, raw_calculator)
    else:
        forces_all = []
        for displaced in (*plus_atoms, *minus_atoms):
            forces = np.asarray(displaced.get_forces(), dtype=np.float64)
            if not np.all(np.isfinite(forces)):
                raise RuntimeError("Calculator returned non-finite forces at symmetry displacement")
            forces_all.append(forces)
    forces_plus, forces_minus = forces_all[:n_unique], forces_all[n_unique:]

    g_plus = [-f.reshape(-1) for f in forces_plus]
    g_minus = [-f.reshape(-1) for f in forces_minus]
    raw_hessian = np.asarray(
        displacement_set.hessian_from_gradients(g_plus, g_minus), dtype=np.float64
    )
    raw_asymmetry = max_hessian_asymmetry(raw_hessian)
    hessian = finalize_assembled_hessian(
        atoms,
        raw_hessian,
        calculator=calculator,
        molecular_symmetry=molecular_symmetry,
    )
    return hessian, raw_asymmetry


def try_symmetry_reduced_fd_hessian(
    atoms: Atoms,
    *,
    delta: float,
    calculator: Any,
    indices: list[int] | None = None,
    batch: bool = False,
    label: str = "Symmetry-reduced FD Hessian",
) -> tuple[NDArray[np.float64], float | None] | None:
    """Build and evaluate a symmetry-reduced FD Hessian if applicable; else ``None``."""
    displacement_set = build_symmetry_displacement_set(
        atoms, delta=delta, calculator=calculator, indices=indices
    )
    if displacement_set is None:
        return None
    logger.info("%s: %d unique ± displacements", label, int(displacement_set.n))
    return _evaluate_symmetry_reduced_hessian_with_asymmetry(
        atoms, displacement_set, calculator=calculator, batch=batch
    )

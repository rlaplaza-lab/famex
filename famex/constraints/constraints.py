"""Constraint implementations, parser, and holonomic force projection for FAMEX."""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
from ase.constraints import (
    FixAtoms,
    FixBondLengths,
    FixCartesian,
    FixCom,
    FixConstraint,
    FixedLine,
    FixedMode,
    FixedPlane,
    FixInternals,
    FixSubsetCom,
    Hookean,
)

from famex.optimizers.constants import CONSTRAINT_TANGENT_NORM_FLOOR
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    ZERO_NORM_TOL,
    bond_key,
    is_finite_number,
    require_non_negative_float,
    require_non_periodic,
    require_positive_float,
    validate_unique_index_list,
)

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)

# Default soft restraint force constants: eV/Å² (position/bond) and eV/rad² (angle).
DEFAULT_HARMONIC_FORCE_CONSTANT = 10.0
DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT = 5.0

# Equality tolerances and alternating-projection sweep limits.
CONSTRAINT_SIN_LINEAR_TOL = 1e-8  # switch to perpendicular kick near 0° / 180°
CONSTRAINT_ANGLE_EQ_TOL = 1e-6  # rad
CONSTRAINT_DIHEDRAL_EQ_TOL_DEG = 1e-6  # deg
CONSTRAINT_TARGET_EQ_TOL = 1e-9  # Å or deg
CONSTRAINT_SMALL_ANGLE_WARN_DEG = 5.0  # warn users who likely passed radians instead of degrees
CONSTRAINT_HOLONOMIC_MAX_SWEEPS = 500  # alternating projection fallback cap
CONSTRAINT_HOLONOMIC_CONVERGE_TOL = 1e-13
_HOLONOMIC_SUBSPACE_SVD_RTOL = 1e-10

MANAGED_CONSTRAINT_ATTR = "_famex_managed"
MANAGED_CONSTRAINT_TOKEN_ATTR = "_famex_manager_token"

SUPPORTED_CLI_CONSTRAINT_TYPES = (
    "fix",
    "harmonic_position",
    "harmonic_bond",
    "harmonic_angle",
    "fixinternals_bond",
    "fixinternals_angle",
    "fixinternals_dihedral",
)

SUPPORTED_CLI_CONSTRAINT_TYPES_MSG = ", ".join(SUPPORTED_CLI_CONSTRAINT_TYPES)


def _atoms_angle_geometry(
    atoms: Atoms,
    indices: Sequence[int],
) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
    i, j, k = int(indices[0]), int(indices[1]), int(indices[2])
    positions = atoms.positions
    r1 = np.asarray(positions[i], dtype=np.float64) - np.asarray(positions[j], dtype=np.float64)
    r2 = np.asarray(positions[k], dtype=np.float64) - np.asarray(positions[j], dtype=np.float64)
    n1, n2 = float(np.linalg.norm(r1)), float(np.linalg.norm(r2))
    if n1 < ZERO_NORM_TOL or n2 < ZERO_NORM_TOL:
        return None
    cos_theta = float(np.clip(np.dot(r1, r2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_theta)), cos_theta, r1, r2, n1, n2


def _shuffle_constraint_indices(
    current_indices: Sequence[int],
    n_atoms: int,
    ind: Sequence[int] | np.ndarray | slice,
) -> list[int]:
    if isinstance(ind, (slice, np.ndarray)):
        selected = np.arange(n_atoms)[ind]
    elif len(ind) == 0:
        selected = np.empty(0, dtype=int)
    else:
        selected = np.arange(n_atoms)[list(ind)]
    old_to_new: dict[int, int] = {}
    for new_idx, old_idx in enumerate(selected.tolist()):
        old_to_new.setdefault(old_idx, new_idx)
    try:
        return [old_to_new[int(old_idx)] for old_idx in current_indices]
    except KeyError as exc:
        raise IndexError("Constrained atom dropped during index_shuffle") from exc


def _perpendicular_unit_vector(u: np.ndarray) -> np.ndarray:
    axis = np.zeros(3, dtype=np.float64)
    axis[int(np.argmin(np.abs(u)))] = 1.0
    perp = axis - float(np.dot(axis, u)) * u
    return np.asarray(perp / float(np.linalg.norm(perp)), dtype=np.float64)


_FIX_INTERNALS_DEFAULT_EPSILON = 1e-7


def _copy_managed_constraint_attrs(source: Any, target: Any) -> Any:
    """Copy Explorer managed-constraint marker attributes from ``source`` to ``target``."""
    for attr in (MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR):
        if hasattr(source, attr):
            setattr(target, attr, getattr(source, attr))
    return target


def clone_constraint(constraint: Any, *, preserve_managed_tags: bool = True) -> Any:
    """Clone an ASE constraint, falling back to ``deepcopy`` and optionally preserving tags."""
    copy_fn = getattr(constraint, "copy", None)
    cloned = copy_fn() if callable(copy_fn) else None
    if cloned is None or cloned is constraint:
        cloned = copy.deepcopy(constraint)
    if preserve_managed_tags:
        return _copy_managed_constraint_attrs(constraint, cloned)
    for attr in (MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR):
        with contextlib.suppress(AttributeError, TypeError):
            delattr(cloned, attr)
    return cloned


def _remap_index_attr(obj: Any, attr: str, index_fn: Callable[[int], int]) -> None:
    """Remap an integer or sequence atom-index attribute ``attr`` on ``obj`` via ``index_fn``."""
    raw = getattr(obj, attr)
    if isinstance(raw, (int, np.integer)) and not isinstance(raw, (bool, np.bool_)):
        setattr(obj, attr, index_fn(int(raw)))
        return
    remapped = [index_fn(int(i)) for i in raw]
    setattr(obj, attr, np.asarray(remapped, dtype=int) if isinstance(raw, np.ndarray) else remapped)


def _remap_fix_internals(constraint: FixInternals, index_fn: Callable[[int], int]) -> FixInternals:
    """Clone a ``FixInternals`` constraint with every atom index mapped through ``index_fn``."""
    raw_kwargs = constraint.todict().get("kwargs", {})
    fi_kwargs: dict[str, Any] = {
        "epsilon": raw_kwargs.get("epsilon", _FIX_INTERNALS_DEFAULT_EPSILON),
        "mic": bool(raw_kwargs.get("mic", False)),
    }
    for key in ("bonds", "angles_deg", "dihedrals_deg"):
        if entries := [
            [val, [index_fn(int(i)) for i in idxs]] for val, idxs in (raw_kwargs.get(key) or [])
        ]:
            fi_kwargs[key] = entries
    if bondcombos := [
        [val, [[index_fn(int(t[0])), index_fn(int(t[1])), *t[2:]] for t in terms]]
        for val, terms in (raw_kwargs.get("bondcombos") or [])
    ]:
        fi_kwargs["bondcombos"] = bondcombos
    return cast(FixInternals, _copy_managed_constraint_attrs(constraint, FixInternals(**fi_kwargs)))


def _try_remap_index_attrs(obj: Any, index_fn: Callable[[int], int]) -> bool:
    for attr in ("indices", "index"):
        if not hasattr(obj, attr):
            continue
        raw = getattr(obj, attr)
        if (isinstance(raw, (int, np.integer)) and not isinstance(raw, (bool, np.bool_))) or (
            isinstance(raw, (Sequence, np.ndarray)) and not isinstance(raw, (str, bytes))
        ):
            _remap_index_attr(obj, attr, index_fn)
            return True
    return False


def remap_constraints(
    constraints: Sequence[Any],
    index_fn: Callable[[int], int],
    *,
    order_list: list[int] | None = None,
    atoms: Atoms | None = None,
    allow_fix_com: bool = False,
    skip_unsupported: bool = False,
) -> tuple[list[Any], list[str]]:
    """Remap atom-index constraints via ``index_fn``; return ``(remapped, skipped_names)``."""
    ref_atoms: Atoms | None = atoms
    if order_list is not None and ref_atoms is None:
        from ase import Atoms as _Atoms

        ref_atoms = _Atoms(numbers=[1] * len(order_list))

    remapped: list[Any] = []
    skipped: list[str] = []

    def _reject(cname: str, message: str, cause: BaseException | None = None) -> None:
        if not skip_unsupported:
            raise ValueError(message) from cause
        skipped.append(cname)

    for constraint in constraints:
        cname = type(constraint).__name__
        if isinstance(constraint, FixInternals):
            remapped.append(_remap_fix_internals(constraint, index_fn))
            continue
        if isinstance(constraint, FixCom):
            if allow_fix_com:
                remapped.append(clone_constraint(constraint))
            else:
                _reject(cname, f"Cannot remap constraint {cname}")
            continue
        if is_external_lab_tether(constraint) and skip_unsupported:
            skipped.append(cname)
            continue

        cloned = clone_constraint(constraint)
        if isinstance(cloned, FixBondLengths):
            pairs = np.asarray(cloned.pairs, dtype=int)
            cloned.pairs = np.asarray(
                [[index_fn(int(a)), index_fn(int(b))] for a, b in pairs], dtype=int
            )
            remapped.append(cloned)
            continue
        if order_list is not None and callable(shuffle := getattr(cloned, "index_shuffle", None)):
            try:
                shuffle(ref_atoms, order_list)
                remapped.append(cloned)
                continue
            except NotImplementedError:
                pass
            except IndexError as exc:
                raw_index = getattr(cloned, "index", None)
                if isinstance(raw_index, (Sequence, np.ndarray)) and len(raw_index) == 0:
                    continue
                _reject(cname, f"Cannot remap constraint {cname} across atom permutation", exc)
                continue

        if _try_remap_index_attrs(cloned, index_fn):
            remapped.append(cloned)
        else:
            _reject(
                cname,
                f"Cannot remap constraint {cname} across atom reordering: "
                "constraint does not implement index_shuffle() or expose index/indices",
            )
    return remapped, skipped


def fixed_atom_indices(atoms: Atoms) -> np.ndarray:
    """Atom indices held fixed by any ``FixAtoms`` constraint on ``atoms``."""
    n_atoms = len(atoms)
    chunks: list[np.ndarray] = []
    for constraint in getattr(atoms, "constraints", ()):
        if isinstance(constraint, FixAtoms) and callable(
            get_indices := getattr(constraint, "get_indices", None)
        ):
            raw = np.asarray(get_indices(), dtype=int).ravel()
            if raw.size:
                chunks.append(raw)
    if not chunks:
        return np.zeros(0, dtype=int)
    raw_all = np.concatenate(chunks)
    normalized = np.where(raw_all < 0, raw_all + n_atoms, raw_all)
    return np.unique(normalized[(normalized >= 0) & (normalized < n_atoms)])


def free_atom_indices(atoms: Atoms) -> list[int]:
    """Return sorted atom indices not held fixed by any ``FixAtoms`` constraint on ``atoms``."""
    fixed_set = {int(i) for i in fixed_atom_indices(atoms)}
    return [i for i in range(len(atoms)) if i not in fixed_set]


def apply_ase_energy_constraints(atoms: Atoms, energy: float) -> float:
    """Apply ASE ``adjust_potential_energy`` constraints to a scalar ``energy``."""
    total = float(energy)
    for constraint in atoms.constraints:
        if (
            callable(adj_e := getattr(constraint, "adjust_potential_energy", None))
            and (delta := adj_e(atoms)) is not None
        ):
            total += float(delta)
    return total


class _HarmonicASEConstraintBase(FixConstraint):
    """Shared ASE FixConstraint boilerplate for soft harmonic restraints."""

    _expected_n_indices: int = 0
    _target_attr: str = ""

    def __init__(self, indices: Sequence[int], k: float) -> None:
        if len(indices) != self._expected_n_indices:
            raise ValueError(
                f"{type(self).__name__} requires exactly {self._expected_n_indices} atom indices"
            )
        self.indices = validate_unique_index_list(indices, None, name="Atom", allow_empty=True)
        self.k = require_positive_float("Force constant", k)

    def copy(self) -> Self:
        cls: Any = type(self)
        return cast(
            Self,
            _copy_managed_constraint_attrs(
                self, cls(list(self.indices), getattr(self, self._target_attr), self.k)
            ),
        )

    def todict(self) -> dict[str, Any]:
        return {
            "name": type(self).__name__,
            "kwargs": {
                "indices": list(self.indices),
                self._target_attr: getattr(self, self._target_attr),
                "k": self.k,
            },
        }

    def adjust_momenta(self, _atoms: Atoms, _momenta: np.ndarray) -> None:
        return

    def get_removed_dof(self, _atoms: Atoms) -> int:
        return 0

    def get_indices(self) -> np.ndarray:
        return np.asarray(self.indices, dtype=int)

    def index_shuffle(self, atoms: Atoms, ind: Sequence[int] | np.ndarray | slice) -> None:
        self.indices = _shuffle_constraint_indices(self.indices, len(atoms), ind)


class HarmonicBondASEConstraint(_HarmonicASEConstraintBase):
    """Symmetric two-sided harmonic bond restraint: E = 0.5 * k * (r - r0)².

    Note: ``todict()`` is provided for structural introspection and constraint
    signatures, but custom FAMEX harmonic restraints are not deserializable via
    ASE's ``ase.constraints.dict2constraint()`` (e.g., ASE ``.traj``/JSON I/O).
    """

    _expected_n_indices = 2
    _target_attr = "r0"

    def __init__(self, indices: Sequence[int], r0: float, k: float) -> None:
        super().__init__(indices, k)
        self.r0 = require_non_negative_float("r0", r0)

    def _bond_vector(self, atoms: Atoms) -> tuple[np.ndarray, float]:
        i, j = self.indices
        vec = np.asarray(atoms.positions[j] - atoms.positions[i], dtype=np.float64)
        return vec, float(np.linalg.norm(vec))

    def adjust_potential_energy(self, atoms: Atoms) -> float:
        _vec, dist = self._bond_vector(atoms)
        return 0.5 * self.k * (dist - self.r0) ** 2

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        vec, dist = self._bond_vector(atoms)
        if dist < ZERO_NORM_TOL:
            return
        i, j = self.indices
        fj = -(self.k * (dist - self.r0)) * (vec / dist)
        forces[j] += fj
        forces[i] -= fj


class HarmonicAngleASEConstraint(_HarmonicASEConstraintBase):
    """Soft harmonic angle restraint: E = 0.5 * k * (θ - θ0)².

    Note: ``todict()`` is provided for structural introspection and constraint
    signatures, but custom FAMEX harmonic restraints are not deserializable via
    ASE's ``ase.constraints.dict2constraint()`` (e.g., ASE ``.traj``/JSON I/O).
    """

    _expected_n_indices = 3
    _target_attr = "theta0"

    def __init__(self, indices: Sequence[int], theta0: float, k: float) -> None:
        super().__init__(indices, k)
        if not is_finite_number(theta0) or not (0.0 <= float(theta0) <= np.pi):
            raise ValueError(f"theta0 must be finite and in [0, pi], got {theta0!r}")
        self.theta0 = float(theta0)

    def adjust_potential_energy(self, atoms: Atoms) -> float:
        geom = _atoms_angle_geometry(atoms, self.indices)
        return 0.0 if geom is None else 0.5 * self.k * (geom[0] - self.theta0) ** 2

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        geom = _atoms_angle_geometry(atoms, self.indices)
        if geom is None:
            return
        theta, cos_theta, r1, r2, n1, n2 = geom
        sin_theta = float(np.sin(theta))
        i, j, k = self.indices
        dE_dtheta = self.k * (theta - self.theta0)
        u1, u2 = r1 / n1, r2 / n2
        if abs(sin_theta) < CONSTRAINT_SIN_LINEAR_TOL:
            if abs(theta - self.theta0) <= CONSTRAINT_ANGLE_EQ_TOL:
                return
            perp = _perpendicular_unit_vector(u1)
            fi = (dE_dtheta / n1) * perp
            fk = (-1.0 if cos_theta > 0.0 else 1.0) * (dE_dtheta / n2) * perp
        else:
            dE_dcos = -dE_dtheta / sin_theta
            fi = -dE_dcos * (u2 - cos_theta * u1) / n1
            fk = -dE_dcos * (u1 - cos_theta * u2) / n2
        forces[i] += fi
        forces[j] -= fi + fk
        forces[k] += fk


SOFT_CONSTRAINT_TYPES = (HarmonicBondASEConstraint, HarmonicAngleASEConstraint, Hookean)
CARTESIAN_FREEZE_CONSTRAINT_TYPES = (FixAtoms, FixCartesian)
_FIXINTERNALS_KWARG_MAP = {"bond": "bonds", "angle": "angles_deg", "dihedral": "dihedrals_deg"}
_FIXINTERNALS_ARITY = {"bond": 2, "angle": 3, "dihedral": 4}


def order_constraints_soft_first(constraints: Sequence[Any]) -> list[Any]:
    """Order soft/additive restraints, then internal holonomic constraints, then Cartesian freezes."""
    return sorted(
        constraints,
        key=lambda c: (
            0
            if _is_additive_restraint(c)
            else (2 if isinstance(c, CARTESIAN_FREEZE_CONSTRAINT_TYPES) else 1)
        ),
    )


def _canonical_fixinternals_key(constraint_type: str, indices: Sequence[int]) -> tuple[int, ...]:
    if constraint_type == "bond":
        return bond_key(int(indices[0]), int(indices[1]))
    if constraint_type == "angle":
        i, j, k = int(indices[0]), int(indices[1]), int(indices[2])
        return (i, j, k) if i < k else (k, j, i)
    fwd = tuple(int(x) for x in indices)
    return min(fwd, fwd[::-1])


def _fixinternals_targets_match(constraint_type: str, first: float, second: float) -> bool:
    if constraint_type == "dihedral":
        return abs(((first - second + 180.0) % 360.0) - 180.0) <= CONSTRAINT_DIHEDRAL_EQ_TOL_DEG
    return abs(first - second) <= CONSTRAINT_TARGET_EQ_TOL


def _parse_single_float_option(tokens: Sequence[str], key: str, ctype: str) -> float | None:
    prefix = f"{key}="
    value: float | None = None
    for token in tokens:
        if not token.startswith(prefix):
            raise ValueError(
                f"Unknown option {token!r} for '{ctype}' constraint (expected '{key}=<float>')"
            )
        if value is not None:
            raise ValueError(f"Duplicate option '{key}=' for '{ctype}' constraint")
        value = float(token.removeprefix(prefix))
    return value


def _parse_index_token(token: str, n_atoms: int) -> list[int]:
    items = [x.strip() for x in token.split(",")]
    if any(not item for item in items):
        raise ValueError(f"Malformed atom index list: {token!r}")
    return validate_unique_index_list(
        [int(x) for x in items], n_atoms, name="Atom", allow_empty=True
    )


def _resolve_fixinternals_target(
    fi_type: str,
    indices: list[int],
    target_value: float | None,
    atoms: Atoms,
) -> float:
    explicit = target_value is not None
    if target_value is None:
        if fi_type == "bond":
            target_value = float(atoms.get_distance(indices[0], indices[1]))
        elif fi_type == "angle":
            target_value = float(atoms.get_angle(indices[0], indices[1], indices[2]))
        else:
            target_value = float(atoms.get_dihedral(indices[0], indices[1], indices[2], indices[3]))
    if not is_finite_number(target_value):
        raise ValueError(
            f"Target value for FixInternals {fi_type} must be finite, got {target_value!r}"
        )
    val = float(target_value)
    if fi_type == "bond" and val <= 0.0:
        raise ValueError(
            f"Target bond length for FixInternals bond must be positive (in Å), got {val!r}"
        )
    if fi_type == "angle" and not (0.0 < val < 180.0):
        raise ValueError(
            f"Target angle for FixInternals angle must satisfy 0 < value < 180 degrees "
            f"(got {val!r}). ASE FixInternals has a 1/sin(theta) Jacobian singularity at "
            "0° and 180°; use 'harmonic_angle' to restrain linear angles."
        )
    if fi_type == "angle" and explicit and val < CONSTRAINT_SMALL_ANGLE_WARN_DEG:
        logger.warning(
            "FixInternals angle target %.4f° is very small; note that angle values are "
            "specified in degrees (not radians).",
            val,
        )
    if fi_type == "dihedral" and not (-360.0 <= val <= 360.0):
        raise ValueError(
            f"Target dihedral for FixInternals dihedral must satisfy "
            f"-360 <= value <= 360 degrees, got {val!r}"
        )
    return val


def _parse_harmonic_spec(
    ctype: str,
    atom_indices: list[int],
    option_tokens: Sequence[str],
    atoms: Atoms,
    seen_harmonic: dict[tuple[str, tuple[int, ...]], float],
) -> tuple[list[Any], str | None]:
    htype = ctype.removeprefix("harmonic_")
    force_k = _parse_single_float_option(option_tokens, "k", ctype)
    default_k = (
        DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT
        if htype == "angle"
        else DEFAULT_HARMONIC_FORCE_CONSTANT
    )
    k_val = require_positive_float("Force constant", default_k if force_k is None else force_k)

    def _record(canon_atoms: tuple[int, ...], label: str) -> bool:
        h_key = (htype, canon_atoms)
        if h_key in seen_harmonic:
            prev_k = seen_harmonic[h_key]
            if abs(prev_k - k_val) > CONSTRAINT_TARGET_EQ_TOL * max(1.0, abs(prev_k), abs(k_val)):
                raise ValueError(
                    f"Conflicting harmonic_{htype} constraints on {label}: "
                    f"k={prev_k!r} vs k={k_val!r}"
                )
            return False
        seen_harmonic[h_key] = k_val
        return True

    if htype == "position":
        added = [idx for idx in atom_indices if _record((idx,), f"atom {idx}")]
        constraints = [
            Hookean(a1=idx, a2=tuple(float(v) for v in atoms.positions[idx]), k=k_val, rt=0.0)
            for idx in added
        ]
        return constraints, (f"  Harmonic position: atoms {added}, k={k_val}" if added else None)

    arity = _FIXINTERNALS_ARITY[htype]
    if len(atom_indices) != arity:
        raise ValueError(f"{htype.capitalize()} constraint requires exactly {arity} atoms")
    if not _record(_canonical_fixinternals_key(htype, atom_indices), f"atoms {atom_indices}"):
        return [], None
    if htype == "bond":
        ref = float(atoms.get_distance(atom_indices[0], atom_indices[1]))
        constraint: Any = HarmonicBondASEConstraint(atom_indices, r0=ref, k=k_val)
    else:
        geom = _atoms_angle_geometry(atoms, atom_indices)
        if geom is None:
            raise ValueError("Angle constraint reference geometry is degenerate")
        ref = geom[0]
        constraint = HarmonicAngleASEConstraint(atom_indices, theta0=ref, k=k_val)
    return [constraint], f"  Harmonic {htype}: atoms {atom_indices}, k={k_val}, ref={ref}"


def _parse_fixinternals_spec(
    ctype: str,
    atom_indices: list[int],
    option_tokens: Sequence[str],
    atoms: Atoms,
    seen_fi: dict[tuple[str, tuple[int, ...]], float],
    fi_buckets: dict[str, list[Any]],
) -> str | None:
    fi_type = ctype.removeprefix("fixinternals_")
    expected = _FIXINTERNALS_ARITY[fi_type]
    if len(atom_indices) != expected:
        raise ValueError(
            f"FixInternals {fi_type} constraint requires exactly {expected} atoms, "
            f"got {len(atom_indices)} atoms"
        )
    target_val = _parse_single_float_option(option_tokens, "value", ctype)
    resolved_val = _resolve_fixinternals_target(fi_type, atom_indices, target_val, atoms)
    canon_key = (fi_type, _canonical_fixinternals_key(fi_type, atom_indices))
    if canon_key in seen_fi:
        if not _fixinternals_targets_match(fi_type, seen_fi[canon_key], resolved_val):
            raise ValueError(
                f"Conflicting FixInternals {fi_type} constraints on atoms "
                f"{atom_indices}: {seen_fi[canon_key]!r} vs {resolved_val!r}"
            )
        return None
    seen_fi[canon_key] = resolved_val
    fi_buckets[_FIXINTERNALS_KWARG_MAP[fi_type]].append([resolved_val, list(atom_indices)])
    return f"  FixInternals {fi_type}: atoms {atom_indices}, value={resolved_val}"


def _apply_constraint_string(constraint_str: str, atoms: Atoms, *, verbose: int = 0) -> list[Any]:
    specs = [spec.strip() for spec in constraint_str.split(";") if spec.strip()]
    n_atoms, existing = len(atoms), list(atoms.constraints)
    new_constraints: list[Any] = []
    new_fix_indices: list[int] = []
    fi_buckets: dict[str, list[Any]] = {"bonds": [], "angles_deg": [], "dihedrals_deg": []}
    seen_fi: dict[tuple[str, tuple[int, ...]], float] = {}
    seen_harmonic: dict[tuple[str, tuple[int, ...]], float] = {}
    log_entries: list[str] = []

    for spec in specs:
        parts = spec.split()
        if len(parts) < 2:
            raise ValueError(
                f"Invalid constraint specification: {spec} (expected format: 'type indices [k=value]')"
            )
        ctype = parts[0]
        if ctype not in SUPPORTED_CLI_CONSTRAINT_TYPES:
            raise ValueError(
                f"Unknown constraint type: {ctype} (supported types: {SUPPORTED_CLI_CONSTRAINT_TYPES_MSG})"
            )
        atom_indices = _parse_index_token(parts[1], n_atoms)
        if ctype == "fix":
            if len(parts) > 2:
                raise ValueError(
                    f"Unexpected extra tokens for 'fix' constraint: {' '.join(parts[2:])}"
                )
            new_fix_indices.extend(atom_indices)
            log_line: str | None = f"  Fixed atoms: {atom_indices}"
        elif ctype.startswith("harmonic_"):
            added_c, log_line = _parse_harmonic_spec(
                ctype, atom_indices, parts[2:], atoms, seen_harmonic
            )
            new_constraints.extend(added_c)
        else:
            log_line = _parse_fixinternals_spec(
                ctype, atom_indices, parts[2:], atoms, seen_fi, fi_buckets
            )
        if log_line is not None:
            log_entries.append(log_line)

    if new_fix_indices:
        existing_fix = {int(i) for i in fixed_atom_indices(atoms)}
        if dedup_fix := [i for i in dict.fromkeys(new_fix_indices) if i not in existing_fix]:
            new_constraints.append(FixAtoms(indices=dedup_fix))

    if any(fi_buckets.values()):
        frozen_mask = (
            linear_frozen_mask(atoms) if existing else np.zeros((len(atoms), 3), dtype=bool)
        )
        if new_fix_indices:
            frozen_mask[list(new_fix_indices), :] = True
        frozen_indices = set(np.flatnonzero(np.any(frozen_mask, axis=1)).tolist())
        frozen_dofs = int(np.sum(frozen_mask))
        fi_atoms = {i for entries in fi_buckets.values() for _, idxs in entries for i in idxs}
        if overlap := sorted(fi_atoms & frozen_indices):
            logger.warning(
                "FixInternals shares atom indices %s with FixAtoms/FixCartesian; "
                "Cartesian freezes take precedence over internal projection.",
                overlap,
            )
        n_internals = sum(len(entries) for entries in fi_buckets.values())
        n_total_dofs = 3 * len(atoms)
        if n_total_dofs > 0 and frozen_dofs + 6 + n_internals >= n_total_dofs:
            logger.warning(
                "Combined Cartesian freezes (%d DOFs) and FixInternals (%d internal(s) + 6 "
                "global TR modes) may exhaust all %d degrees of freedom, leaving zero free "
                "degrees of freedom during optimization.",
                frozen_dofs,
                n_internals,
                n_total_dofs,
            )
        new_constraints.append(FixInternals(**{k: v for k, v in fi_buckets.items() if v}))

    ordered = order_constraints_soft_first(existing + new_constraints)
    atoms.set_constraint(ordered)
    if verbose >= 1 and log_entries:
        logger.info("Applied constraints:")
        for line in log_entries:
            logger.info("%s", line)
    return ordered


def parse_constraints(
    constraint_specs: str | list[str] | list[FixConstraint],
    atoms: Atoms,
    verbose: int = 0,
) -> list[FixConstraint]:
    """Parse constraint specifications (strings or ASE constraints) and attach to ``atoms``."""
    require_non_periodic(atoms, "parse_constraints")
    if isinstance(constraint_specs, str):
        return cast(
            list[FixConstraint], _apply_constraint_string(constraint_specs, atoms, verbose=verbose)
        )
    if not isinstance(constraint_specs, list):
        raise TypeError(
            f"Unsupported constraint specification type: {type(constraint_specs).__name__}. "
            "Expected str, list[str], or list[FixConstraint]."
        )
    if not constraint_specs:
        return cast(list[FixConstraint], list(atoms.constraints))
    if all(hasattr(c, "adjust_positions") for c in constraint_specs):
        combined = list(atoms.constraints)
        for c in constraint_specs:
            if not any(existing_c is c for existing_c in combined):
                combined.append(c)
        ordered = order_constraints_soft_first(combined)
        atoms.set_constraint(ordered)
        return cast(list[FixConstraint], ordered)
    if not all(isinstance(spec, str) for spec in constraint_specs):
        bad = next(spec for spec in constraint_specs if not isinstance(spec, str))
        raise ValueError(f"Unsupported constraint specification in list: {bad}")
    return cast(
        list[FixConstraint],
        _apply_constraint_string(
            "; ".join(cast(list[str], constraint_specs)), atoms, verbose=verbose
        ),
    )


def is_external_lab_tether(constraint: Any) -> bool:
    """Return True if ``constraint`` tethers an atom to a fixed lab-frame point/plane."""
    return isinstance(constraint, Hookean) and getattr(constraint, "_type", None) in {
        "point",
        "plane",
    }


def has_external_lab_tether(constraints: Sequence[Any]) -> bool:
    """Return True if any constraint in ``constraints`` is an external lab-frame tether."""
    return any(is_external_lab_tether(c) for c in constraints)


def linear_frozen_mask(
    atoms: Atoms,
    constraints: Sequence[Any] | None = None,
) -> np.ndarray:
    """Return boolean ``(N, 3)`` mask of linear Cartesian frozen DOFs on ``atoms``."""
    n_atoms = len(atoms)
    mask = np.zeros((n_atoms, 3), dtype=bool)
    active = atoms.constraints if constraints is None else constraints
    if not active:
        return mask
    probe: np.ndarray | None = None
    for constraint in active:
        if isinstance(constraint, FixAtoms):
            raw = np.asarray(constraint.index, dtype=int).ravel()
            if raw.size:
                norm = np.where(raw < 0, raw + n_atoms, raw)
                valid = norm[(norm >= 0) & (norm < n_atoms)]
                if valid.size:
                    mask[valid, :] = True
        elif isinstance(constraint, FixCartesian):
            if probe is None:
                probe = np.ones((n_atoms, 3), dtype=float)
            else:
                probe.fill(1.0)
            try:
                constraint.adjust_forces(atoms, probe)
            except (TypeError, ValueError, IndexError, AttributeError) as exc:
                raise ValueError(f"Invalid FixCartesian constraint on atoms: {exc}") from exc
            mask |= np.abs(probe) < ZERO_NORM_TOL
    return mask


def _is_additive_restraint(constraint: Any) -> bool:
    """Return True for additive potential restraints whose forces add ``-dE/dr``."""
    return callable(getattr(constraint, "adjust_potential_energy", None))


def apply_ase_force_constraints(atoms: Atoms, forces: np.ndarray) -> np.ndarray:
    """Return a copy of ``forces`` with additive restraints and holonomic projections applied."""
    forces_out = np.asarray(forces, dtype=np.float64).copy()
    for constraint in atoms.constraints:
        if _is_additive_restraint(constraint) and callable(
            adjust := getattr(constraint, "adjust_forces", None)
        ):
            adjust(atoms, forces_out)
    apply_holonomic_force_constraints(atoms, forces_out)
    return forces_out


def is_nonlinear_holonomic_constraint(constraint: Any) -> bool:
    """Return True for non-additive, non-Cartesian-freeze holonomic constraints."""
    return (
        not _is_additive_restraint(constraint)
        and not isinstance(constraint, CARTESIAN_FREEZE_CONSTRAINT_TYPES)
        and callable(getattr(constraint, "adjust_forces", None))
    )


def has_nonlinear_holonomic_constraints(atoms: Atoms) -> bool:
    """Return True when ``atoms`` has non-additive, non-Cartesian-freeze holonomic constraints."""
    return any(is_nonlinear_holonomic_constraint(c) for c in atoms.constraints)


def _per_atom_direction_normals(
    n_atoms: int, indices: Any, dirs: Sequence[np.ndarray]
) -> list[np.ndarray]:
    cols: list[np.ndarray] = []
    for atom_idx in np.atleast_1d(indices):
        for vec in dirs:
            col = np.zeros((n_atoms, 3), dtype=np.float64)
            col[int(atom_idx)] = vec
            cols.append(col.ravel())
    return cols


def _orthogonal_constraint_normals(atoms: Atoms, constraint: Any) -> list[np.ndarray] | None:
    """Return 3N normal vectors spanning the projected-out subspace, or ``None`` if unsupported."""
    n_atoms = len(atoms)
    n_dof = 3 * n_atoms
    if isinstance(constraint, (FixAtoms, FixCartesian)):
        frozen = linear_frozen_mask(atoms, [constraint])
        return [np.eye(1, n_dof, int(idx), dtype=np.float64)[0] for idx in np.flatnonzero(frozen)]

    if isinstance(constraint, (FixCom, FixSubsetCom)):
        masses = np.asarray(atoms.get_masses(), dtype=np.float64)
        idx = np.arange(n_atoms) if isinstance(constraint, FixCom) else np.asarray(constraint.index)
        sub_masses = masses[idx]
        if sub_masses.size == 0 or float(np.sum(sub_masses**2)) <= ZERO_NORM_TOL**2:
            return []
        cols: list[np.ndarray] = []
        for axis in range(3):
            v = np.zeros((n_atoms, 3), dtype=np.float64)
            v[idx, axis] = sub_masses
            cols.append(v.ravel())
        return cols

    if isinstance(constraint, (FixedPlane, FixedLine)):
        direction = np.asarray(constraint.dir, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(direction))
        if norm <= ZERO_NORM_TOL:
            return []
        unit = direction / norm
        if isinstance(constraint, FixedPlane):
            return _per_atom_direction_normals(n_atoms, constraint.index, (unit,))
        u1 = _perpendicular_unit_vector(unit)
        return _per_atom_direction_normals(n_atoms, constraint.index, (u1, np.cross(unit, u1)))

    if isinstance(constraint, FixedMode):
        mode = np.asarray(constraint.mode, dtype=np.float64).ravel()
        return [mode] if mode.size == n_dof else None

    if isinstance(constraint, FixInternals):
        constraint.initialize(atoms)
        positions = np.asarray(atoms.positions, dtype=np.float64)
        # Match ASE FixInternals.adjust_forces: 6 uniform-mass TR modes + internal Jacobians.
        rel = positions - positions.mean(axis=0)
        axes = np.eye(3, dtype=np.float64)
        raw_vecs = [
            *(np.broadcast_to(axes[a], (n_atoms, 3)).ravel() for a in range(3)),
            *(np.cross(axes[a], rel).ravel() for a in range(3)),
        ]
        for sub in constraint.constraints:
            if not callable(getattr(sub, "setup_jacobian", None)):
                return None
            sub_adjust = getattr(type(sub), "adjust_forces", None)
            if sub_adjust is not None and sub_adjust is not getattr(
                FixInternals.FixInternalsBase, "adjust_forces", None
            ):
                return None
            sub.setup_jacobian(positions)
            jac = np.asarray(sub.jacobian, dtype=np.float64).ravel()
            if jac.size != n_dof:
                return None
            raw_vecs.append(jac)
        return [
            vec / nrm for vec in raw_vecs if (nrm := float(np.linalg.norm(vec))) > ZERO_NORM_TOL
        ]

    return None


def _try_exact_orthogonal_projection(
    atoms: Atoms, holonomic: list[Any], forces: np.ndarray
) -> bool:
    """Project ``forces`` in one pass via SVD when all constraints are Euclidean projectors."""
    all_cols: list[np.ndarray] = []
    for constraint in holonomic:
        cols = _orthogonal_constraint_normals(atoms, constraint)
        if cols is None:
            return False
        all_cols.extend(cols)
    if not all_cols:
        return True
    mat = np.column_stack(all_cols)
    u, s, _vt = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or float(s[0]) <= ZERO_NORM_TOL:
        return True
    rank = int(np.sum(s > _HOLONOMIC_SUBSPACE_SVD_RTOL * float(s[0])))
    if rank == 0:
        return True
    flat = forces.ravel()
    if rank >= flat.size and flat.size > 0 and float(np.max(np.abs(flat))) > ZERO_NORM_TOL:
        logger.warning(
            "Combined holonomic constraints span all %d degrees of freedom (rank=%d/%d), "
            "leaving zero free degrees of freedom; all projected forces are annihilated.",
            flat.size,
            rank,
            flat.size,
        )
    basis = u[:, :rank]
    flat -= basis @ (basis.T @ flat)
    forces[:, :] = flat.reshape(forces.shape)
    return True


def _try_exact_bondlengths_projection(
    atoms: Atoms,
    holonomic: list[Any],
    forces: np.ndarray,
    *,
    mass_weighted: bool = True,
) -> bool:
    """Exact 1-pass projection for ``FixBondLengths`` (+ optional Cartesian freezes)."""
    bond_constraints = [c for c in holonomic if isinstance(c, FixBondLengths)]
    if not bond_constraints:
        return False
    other = [c for c in holonomic if not isinstance(c, FixBondLengths)]
    if not all(isinstance(c, CARTESIAN_FREEZE_CONSTRAINT_TYPES) for c in other):
        return False

    frozen = linear_frozen_mask(atoms, other) if other else np.zeros(forces.shape, dtype=bool)
    forces[frozen] = 0.0
    free_dof = ~frozen.ravel()
    if not np.any(free_dof):
        return True

    positions = np.asarray(atoms.positions, dtype=np.float64)
    if mass_weighted:
        masses = np.asarray(atoms.get_masses(), dtype=np.float64)
        safe_masses = np.where((masses > 0.0) & np.isfinite(masses), masses, np.inf)
        inv_masses_dof: np.ndarray | None = np.repeat(1.0 / safe_masses, 3)[free_dof]
    else:
        inv_masses_dof = None
    n_atoms = len(atoms)
    jac_rows: list[np.ndarray] = []
    for bc in bond_constraints:
        if bc.bondlengths is None:
            bc.bondlengths = bc.initialize_bond_lengths(atoms)
        for pair in bc.pairs:
            a, b = int(pair[0]), int(pair[1])
            d = positions[a] - positions[b]
            row = np.zeros((n_atoms, 3), dtype=np.float64)
            row[a] = d
            row[b] = -d
            row_free = row.ravel()[free_dof]
            if float(np.linalg.norm(row_free)) > ZERO_NORM_TOL:
                jac_rows.append(row_free)
    if not jac_rows:
        return True
    j_free = np.vstack(jac_rows)
    f_free = forces.ravel()[free_dof]
    # Solve (J W J^T) lambda = J W f, then f_free <- f_free - J^T lambda (W = M^-1 or I).
    j_weighted = j_free * inv_masses_dof[None, :] if inv_masses_dof is not None else j_free
    gram = j_weighted @ j_free.T
    rhs = j_weighted @ f_free
    lam, *_ = np.linalg.lstsq(gram, rhs, rcond=_HOLONOMIC_SUBSPACE_SVD_RTOL)
    f_free = f_free - j_free.T @ lam
    flat = forces.ravel()
    flat[free_dof] = f_free
    forces[:, :] = flat.reshape(forces.shape)
    return True


def apply_holonomic_force_constraints(
    atoms: Atoms,
    forces: np.ndarray,
    *,
    mass_weighted: bool = True,
) -> None:
    """Apply non-additive (holonomic) ``adjust_forces`` constraints in place."""
    holonomic = [
        constraint
        for constraint in atoms.constraints
        if not _is_additive_restraint(constraint)
        and callable(getattr(constraint, "adjust_forces", None))
    ]
    if not holonomic or forces.size == 0:
        return
    # Always route FixInternals (and unweighted FixBondLengths tangents) through exact
    # SVD/linear solvers: ASE's FixInternals.adjust_forces divides by zero on linear molecules.
    needs_exact_solver = any(isinstance(c, FixInternals) for c in holonomic) or (
        not mass_weighted and any(isinstance(c, FixBondLengths) for c in holonomic)
    )
    if not needs_exact_solver and (
        len(holonomic) == 1 or not any(is_nonlinear_holonomic_constraint(c) for c in holonomic)
    ):
        for constraint in holonomic:
            constraint.adjust_forces(atoms, forces)
        return
    # Exact 1-pass subspace / mass-weighted solves for all standard ASE holonomic constraints.
    if _try_exact_orthogonal_projection(atoms, holonomic, forces):
        return
    if _try_exact_bondlengths_projection(atoms, holonomic, forces, mass_weighted=mass_weighted):
        return
    # Alternating projection fallback for custom / non-Euclidean holonomic constraints.
    ordered = sorted(holonomic, key=lambda c: isinstance(c, CARTESIAN_FREEZE_CONSTRAINT_TYPES))
    scale = max(1.0, float(np.max(np.abs(forces))))
    tol = CONSTRAINT_HOLONOMIC_CONVERGE_TOL * scale
    prev = np.empty_like(forces)
    max_diff = float("inf")
    for _ in range(CONSTRAINT_HOLONOMIC_MAX_SWEEPS):
        np.copyto(prev, forces)
        for constraint in ordered:
            constraint.adjust_forces(atoms, forces)
        np.subtract(forces, prev, out=prev)
        np.abs(prev, out=prev)
        max_diff = float(np.max(prev))
        if max_diff <= tol:
            return
    logger.warning(
        "Holonomic alternating force projection did not converge within %d sweeps "
        "(max residual %.3e > %.3e)",
        CONSTRAINT_HOLONOMIC_MAX_SWEEPS,
        max_diff,
        tol,
    )


def project_holonomic_tangent(atoms: Atoms, tangent_flat: np.ndarray) -> np.ndarray:
    """Project a flattened path tangent onto ``atoms``'s holonomic tangent space and renormalize."""
    active = np.asarray(tangent_flat, dtype=float).reshape(-1, 3).copy()
    if atoms.constraints:
        apply_holonomic_force_constraints(atoms, active, mass_weighted=False)
    norm = float(np.linalg.norm(active))
    if norm <= CONSTRAINT_TANGENT_NORM_FLOOR:
        return np.zeros(active.size, dtype=float)
    return np.asarray(active.ravel() / norm, dtype=float)


def project_holonomic_perpendicular_force(
    atoms: Atoms,
    forces: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Project ``forces`` perpendicular to ``direction`` inside ``atoms``'s holonomic tangent space."""
    f = np.asarray(forces, dtype=float).copy()
    if atoms.constraints:
        apply_holonomic_force_constraints(atoms, f)
    t_flat = project_holonomic_tangent(atoms, np.asarray(direction, dtype=float).ravel())
    if np.any(t_flat):
        t = t_flat.reshape(f.shape)
        f -= float(np.sum(f * t)) * t
    return f

"""Enhanced constraint handling for FAMEX optimizations.

This module provides simplified constraint management with three core types:

1. Fixed Atoms: Exactly fix atom positions (enhanced version of FixAtoms)
2. Harmonic Constraints: Soft constraints based on initial geometry (bonds, angles, positions)
3. FixInternals: Select target values for bonds, angles, dihedrals, and bond combinations

The design is deliberately simplified to cover 90% of practical constraint needs
while maintaining ease of use and integration with existing FAMEX workflows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.constraints import FixAtoms, FixCartesian, FixConstraint, FixInternals, Hookean

from famex.constraints.constants import (
    DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT,
    DEFAULT_HARMONIC_FORCE_CONSTANT,
    MANAGED_CONSTRAINT_ATTR,
    MANAGED_CONSTRAINT_TOKEN_ATTR,
    SUPPORTED_CLI_CONSTRAINT_TYPES,
    SUPPORTED_CLI_CONSTRAINT_TYPES_MSG,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_positive_float

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)


def _validate_force_constant(force_constant: float) -> float:
    return require_positive_float("Force constant", force_constant)


def _normalize_indices(atom_indices: Sequence[int], *, distinct: bool = True) -> list[int]:
    normalized: list[int] = []
    for raw in atom_indices:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"Atom index must be an integer, got {raw!r}")
        normalized.append(int(raw))
    if distinct and len(set(normalized)) != len(normalized):
        raise ValueError(f"Duplicate atom indices in constraint: {normalized}")
    return normalized


def _validate_atom_indices(
    atom_indices: Sequence[int],
    n_atoms: int | None = None,
    *,
    distinct: bool = True,
) -> list[int]:
    indices = _normalize_indices(atom_indices, distinct=distinct)
    for idx in indices:
        if idx < 0 or (n_atoms is not None and idx >= n_atoms):
            if n_atoms is not None:
                msg = f"Atom index {idx} out of range for structure with {n_atoms} atoms"
            else:
                msg = f"Atom index {idx} must be non-negative"
            raise ValueError(msg)
    return indices


def _bond_angle_from_vectors(
    r1: np.ndarray,
    r2: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
    n1 = float(np.linalg.norm(r1))
    n2 = float(np.linalg.norm(r2))
    if n1 < 1e-12 or n2 < 1e-12:
        return None
    cos_theta = float(np.clip(np.dot(r1, r2) / (n1 * n2), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    return theta, cos_theta, r1, r2, n1, n2


def bond_angle_geometry(
    pos_i: np.ndarray,
    pos_j: np.ndarray,
    pos_k: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
    """Return ``(theta, cos_theta, r1, r2, n1, n2)`` or ``None`` if degenerate."""
    r1 = np.asarray(pos_i, dtype=np.float64) - np.asarray(pos_j, dtype=np.float64)
    r2 = np.asarray(pos_k, dtype=np.float64) - np.asarray(pos_j, dtype=np.float64)
    return _bond_angle_from_vectors(r1, r2)


def _atoms_angle_geometry(
    atoms: Atoms,
    indices: Sequence[int],
) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
    i, j, k = int(indices[0]), int(indices[1]), int(indices[2])
    if bool(np.any(atoms.pbc)):
        r1 = np.asarray(atoms.get_distance(j, i, mic=True, vector=True), dtype=np.float64)
        r2 = np.asarray(atoms.get_distance(j, k, mic=True, vector=True), dtype=np.float64)
        return _bond_angle_from_vectors(r1, r2)
    positions = atoms.get_positions()
    return bond_angle_geometry(positions[i], positions[j], positions[k])


def _shuffle_constraint_indices(
    current_indices: Sequence[int],
    n_atoms: int,
    ind: Sequence[int] | np.ndarray | slice,
) -> list[int]:
    if isinstance(ind, slice):
        selected = list(range(*ind.indices(n_atoms)))
    elif isinstance(ind, np.ndarray) and ind.dtype == bool:
        selected = [int(i) for i in np.flatnonzero(ind)]
    else:
        selected = [int(i) for i in ind]
    old_to_new: dict[int, int] = {}
    for new_idx, raw_old in enumerate(selected):
        old_idx = raw_old + n_atoms if raw_old < 0 else raw_old
        if old_idx not in old_to_new:
            old_to_new[old_idx] = new_idx
    try:
        remapped = [old_to_new[int(old_idx)] for old_idx in current_indices]
    except KeyError as exc:
        raise IndexError("Constrained atom dropped during index_shuffle") from exc
    if len(set(remapped)) != len(remapped):
        raise IndexError("Duplicate constrained atom indices after index_shuffle")
    return remapped


def _perpendicular_unit_vector(u: np.ndarray) -> np.ndarray:
    axis = np.zeros(3, dtype=np.float64)
    axis[int(np.argmin(np.abs(u)))] = 1.0
    perp = axis - float(np.dot(axis, u)) * u
    return np.asarray(perp / float(np.linalg.norm(perp)), dtype=np.float64)


class HarmonicBondASEConstraint(FixConstraint):
    """Symmetric two-sided harmonic bond restraint: E = 0.5 * k * (r - r0)²."""

    def __init__(self, indices: Sequence[int], r0: float, k: float) -> None:
        if len(indices) != 2:
            msg = "HarmonicBondASEConstraint requires exactly 2 atom indices"
            raise ValueError(msg)
        self.indices = _validate_atom_indices(indices, distinct=True)
        r0_val = float(r0)
        if isinstance(r0, bool) or not np.isfinite(r0_val) or r0_val < 0.0:
            raise ValueError(f"r0 must be finite and non-negative, got {r0!r}")
        self.r0 = r0_val
        self.k = _validate_force_constant(k)

    def adjust_positions(self, _atoms: Atoms, _newpositions: np.ndarray) -> None:
        return

    def adjust_momenta(self, _atoms: Atoms, _momenta: np.ndarray) -> None:
        return

    def get_removed_dof(self, _atoms: Atoms) -> int:
        return 0

    def get_indices(self) -> np.ndarray:
        return np.asarray(self.indices, dtype=int)

    def index_shuffle(self, atoms: Atoms, ind: Sequence[int] | np.ndarray | slice) -> None:
        self.indices = _shuffle_constraint_indices(self.indices, len(atoms), ind)

    def copy(self) -> HarmonicBondASEConstraint:
        cloned = HarmonicBondASEConstraint(list(self.indices), self.r0, self.k)
        for attr in (MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR):
            if hasattr(self, attr):
                setattr(cloned, attr, getattr(self, attr))
        return cloned

    def _bond_vector(self, atoms: Atoms) -> tuple[np.ndarray, float]:
        i, j = self.indices
        use_mic = bool(np.any(atoms.pbc))
        vec = np.asarray(atoms.get_distance(i, j, mic=use_mic, vector=True), dtype=np.float64)
        dist = float(np.linalg.norm(vec))
        return vec, dist

    def adjust_potential_energy(self, atoms: Atoms) -> float:
        _vec, dist = self._bond_vector(atoms)
        return 0.5 * self.k * (dist - self.r0) ** 2

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        vec, dist = self._bond_vector(atoms)
        if dist < 1e-12:
            return
        i, j = self.indices
        force_mag = self.k * (dist - self.r0)
        unit = vec / dist
        fj = -force_mag * unit
        forces[j] += fj
        forces[i] -= fj

    def todict(self) -> dict[str, Any]:
        return {
            "name": "HarmonicBondASEConstraint",
            "kwargs": {
                "indices": list(self.indices),
                "r0": self.r0,
                "k": self.k,
            },
        }


class HarmonicAngleASEConstraint(FixConstraint):
    """Soft harmonic angle restraint: E = 0.5 * k * (θ - θ0)²."""

    def __init__(self, indices: Sequence[int], theta0: float, k: float) -> None:
        if len(indices) != 3:
            msg = "HarmonicAngleASEConstraint requires exactly 3 atom indices"
            raise ValueError(msg)
        self.indices = _validate_atom_indices(indices, distinct=True)
        theta0_val = float(theta0)
        if isinstance(theta0, bool) or not np.isfinite(theta0_val):
            raise ValueError(f"theta0 must be finite, got {theta0!r}")
        self.theta0 = theta0_val
        self.k = _validate_force_constant(k)

    def adjust_positions(self, _atoms: Atoms, _newpositions: np.ndarray) -> None:
        return

    def adjust_momenta(self, _atoms: Atoms, _momenta: np.ndarray) -> None:
        return

    def get_removed_dof(self, _atoms: Atoms) -> int:
        return 0

    def get_indices(self) -> np.ndarray:
        return np.asarray(self.indices, dtype=int)

    def index_shuffle(self, atoms: Atoms, ind: Sequence[int] | np.ndarray | slice) -> None:
        self.indices = _shuffle_constraint_indices(self.indices, len(atoms), ind)

    def copy(self) -> HarmonicAngleASEConstraint:
        cloned = HarmonicAngleASEConstraint(list(self.indices), self.theta0, self.k)
        for attr in (MANAGED_CONSTRAINT_ATTR, MANAGED_CONSTRAINT_TOKEN_ATTR):
            if hasattr(self, attr):
                setattr(cloned, attr, getattr(self, attr))
        return cloned

    def _angle_geometry(
        self,
        atoms: Atoms,
    ) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
        return _atoms_angle_geometry(atoms, self.indices)

    def adjust_potential_energy(self, atoms: Atoms) -> float:
        geom = self._angle_geometry(atoms)
        if geom is None:
            return 0.0
        theta, *_ = geom
        return 0.5 * self.k * (theta - self.theta0) ** 2

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        geom = self._angle_geometry(atoms)
        if geom is None:
            return
        theta, cos_theta, r1, r2, n1, n2 = geom
        sin_theta = float(np.sin(theta))
        i, j, k = self.indices
        dE_dtheta = self.k * (theta - self.theta0)
        u1 = r1 / n1
        u2 = r2 / n2
        if abs(sin_theta) < 1e-8:
            if abs(theta - self.theta0) <= 1e-6:
                return
            perp = _perpendicular_unit_vector(u1)
            fi = (dE_dtheta / n1) * perp
            fk = (-1.0 if cos_theta > 0.0 else 1.0) * (dE_dtheta / n2) * perp
            fj = -(fi + fk)
            forces[i] += fi
            forces[j] += fj
            forces[k] += fk
            return

        # dθ/dcos = -1/sin(θ); force = -dE/dx
        dE_dcos = -dE_dtheta / sin_theta
        dcos_dr1 = (u2 - cos_theta * u1) / n1
        dcos_dr2 = (u1 - cos_theta * u2) / n2
        fi = -dE_dcos * dcos_dr1
        fk = -dE_dcos * dcos_dr2
        fj = -(fi + fk)
        forces[i] += fi
        forces[j] += fj
        forces[k] += fk

    def todict(self) -> dict[str, Any]:
        return {
            "name": "HarmonicAngleASEConstraint",
            "kwargs": {
                "indices": list(self.indices),
                "theta0": self.theta0,
                "k": self.k,
            },
        }


SOFT_CONSTRAINT_TYPES = (HarmonicBondASEConstraint, HarmonicAngleASEConstraint, Hookean)


class FAMEXConstraintManager:
    """Collect constraints for a structure and apply them as ASE constraints.

    Parameters
    ----------
    reference_atoms : Atoms
        Structure whose geometry defines the reference values of harmonic
        constraints. A copy is stored.

    """

    def __init__(self, reference_atoms: Atoms) -> None:
        self.reference_atoms = reference_atoms.copy()
        self.constraints: list[Any] = []

    def add_fixed_atoms(self, atom_indices: list[int]) -> None:
        """Fix the positions of the given atoms."""
        logger.debug("Adding fixed atoms constraint for indices: %s", atom_indices)
        constraint = FixedAtomsConstraint(atom_indices, self.reference_atoms)
        self.constraints.append(constraint)

    def add_harmonic_constraint(
        self,
        constraint_type: str,
        atom_indices: list[int],
        force_constant: float | None = None,
    ) -> None:
        """Add a harmonic restraint toward the reference geometry."""
        if force_constant is None:
            force_constant = (
                DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT
                if constraint_type == "angle"
                else DEFAULT_HARMONIC_FORCE_CONSTANT
            )
        force_constant = _validate_force_constant(force_constant)
        if constraint_type == "position":
            constraint: Any = HarmonicPositionConstraint(
                atom_indices,
                self.reference_atoms,
                force_constant,
            )
        elif constraint_type == "bond":
            constraint = HarmonicBondConstraint(atom_indices, self.reference_atoms, force_constant)
        elif constraint_type == "angle":
            constraint = HarmonicAngleConstraint(atom_indices, self.reference_atoms, force_constant)
        else:
            msg = f"Unknown constraint type: {constraint_type}"
            raise ValueError(msg)

        logger.debug(
            "Adding harmonic constraint: type=%s, atoms=%s, k=%.2f",
            constraint_type,
            atom_indices,
            force_constant,
        )
        self.constraints.append(constraint)

    def add_fixinternals_constraint(
        self,
        constraint_type: str,
        atom_indices: list[int],
        target_value: float | None = None,
    ) -> None:
        """Hold an internal coordinate at a fixed value with ASE ``FixInternals``."""
        constraint = FixInternalsConstraint(
            constraint_type,
            atom_indices,
            target_value,
            reference_atoms=self.reference_atoms,
        )
        logger.debug(
            "Adding FixInternals constraint: type=%s, atoms=%s, value=%s",
            constraint_type,
            atom_indices,
            constraint.target_value,
        )
        self.constraints.append(constraint)

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Attach all collected constraints to a structure.

        Constraints already on ``atoms`` are kept.
        """
        logger.debug("Applying %d constraints to atoms object", len(self.constraints))
        n_atoms = len(atoms)
        ase_constraints: list[Any] = []
        fi_bonds: list[Any] = []
        fi_angles: list[Any] = []
        fi_dihedrals: list[Any] = []
        for constraint in self.constraints:
            _validate_atom_indices(constraint.atom_indices, n_atoms, distinct=True)
            if isinstance(constraint, FixInternalsConstraint):
                internal_coord = [constraint.target_value, list(constraint.atom_indices)]
                if constraint.constraint_type == "bond":
                    fi_bonds.append(internal_coord)
                elif constraint.constraint_type == "angle":
                    fi_angles.append(internal_coord)
                elif constraint.constraint_type == "dihedral":
                    fi_dihedrals.append(internal_coord)
            else:
                ase_constraints.extend(constraint.to_ase_constraints())

        if fi_bonds or fi_angles or fi_dihedrals:
            fi_kwargs: dict[str, Any] = {"mic": bool(np.any(atoms.pbc))}
            if fi_bonds:
                fi_kwargs["bonds"] = fi_bonds
            if fi_angles:
                fi_kwargs["angles_deg"] = fi_angles
            if fi_dihedrals:
                fi_kwargs["dihedrals_deg"] = fi_dihedrals
            ase_constraints.append(FixInternals(**fi_kwargs))

        # Combine with any existing constraints; apply soft spring restraints BEFORE
        # holonomic projection constraints so fixed DOFs remain strictly zero-force.
        existing_constraints = list(getattr(atoms, "constraints", []) or [])
        raw_constraints = existing_constraints + ase_constraints
        all_constraints = [c for c in raw_constraints if isinstance(c, SOFT_CONSTRAINT_TYPES)] + [
            c for c in raw_constraints if not isinstance(c, SOFT_CONSTRAINT_TYPES)
        ]
        atoms.set_constraint(all_constraints)
        logger.debug(
            "Applied %d total constraints (%d existing, %d new)",
            len(all_constraints),
            len(existing_constraints),
            len(ase_constraints),
        )
        return all_constraints

    def get_constraint_info(self) -> dict[str, Any]:
        """Summarize the collected constraints."""
        info: dict[str, Any] = {
            "fixed_atoms": [],
            "harmonic_constraints": [],
            "fixinternals_constraints": [],
        }

        for constraint in self.constraints:
            if isinstance(constraint, FixedAtomsConstraint):
                info["fixed_atoms"].extend(constraint.atom_indices)
            elif isinstance(constraint, FixInternalsConstraint):
                info["fixinternals_constraints"].append(
                    {
                        "type": constraint.constraint_type,
                        "atoms": list(constraint.atom_indices),
                        "target_value": constraint.target_value,
                    },
                )
            else:
                info["harmonic_constraints"].append(
                    {
                        "type": constraint.constraint_type,
                        "atoms": list(constraint.atom_indices),
                        "force_constant": constraint.force_constant,
                        "reference_value": constraint.reference_value,
                    },
                )

        return info


class FixedAtomsConstraint:
    """Fix atoms in place (wraps ASE ``FixAtoms``)."""

    def __init__(self, atom_indices: Sequence[int], reference_atoms: Atoms) -> None:
        self.atom_indices = _validate_atom_indices(
            atom_indices, len(reference_atoms), distinct=True
        )

    def to_ase_constraints(self) -> list[FixConstraint]:
        """Return the equivalent ASE constraint objects."""
        return [FixAtoms(indices=list(self.atom_indices))]


class HarmonicPositionConstraint:
    """Restrain atoms to their reference positions with harmonic springs."""

    def __init__(
        self,
        atom_indices: Sequence[int],
        reference_atoms: Atoms,
        force_constant: float = DEFAULT_HARMONIC_FORCE_CONSTANT,
    ) -> None:
        self.atom_indices = _validate_atom_indices(
            atom_indices, len(reference_atoms), distinct=True
        )
        self.force_constant = _validate_force_constant(force_constant)
        self.reference_positions = reference_atoms.positions[self.atom_indices].copy()
        self.constraint_type = "position"
        self.reference_value = self.reference_positions.copy()

    def to_ase_constraints(self) -> list[FixConstraint]:
        """Return the equivalent ASE constraint objects."""
        return [
            Hookean(
                a1=atom_idx,
                a2=tuple(float(v) for v in self.reference_positions[local_i]),
                k=self.force_constant,
                rt=0.0,
            )
            for local_i, atom_idx in enumerate(self.atom_indices)
        ]


class HarmonicBondConstraint:
    """Restrain a bond length to its reference value with a harmonic spring."""

    def __init__(
        self,
        atom_indices: Sequence[int],
        reference_atoms: Atoms,
        force_constant: float = DEFAULT_HARMONIC_FORCE_CONSTANT,
    ) -> None:
        if len(atom_indices) != 2:
            msg = "Bond constraint requires exactly 2 atoms"
            raise ValueError(msg)

        self.atom_indices = _validate_atom_indices(
            atom_indices, len(reference_atoms), distinct=True
        )
        self.force_constant = _validate_force_constant(force_constant)
        self.constraint_type = "bond"

        use_mic = bool(np.any(reference_atoms.pbc))
        self.reference_value = float(
            reference_atoms.get_distance(self.atom_indices[0], self.atom_indices[1], mic=use_mic)
        )

    def to_ase_constraints(self) -> list[FixConstraint]:
        """Return the equivalent ASE constraint objects."""
        return [
            HarmonicBondASEConstraint(
                indices=self.atom_indices,
                r0=float(self.reference_value),
                k=self.force_constant,
            ),
        ]


class HarmonicAngleConstraint:
    """Restrain a bond angle to its reference value with a harmonic term."""

    def __init__(
        self,
        atom_indices: Sequence[int],
        reference_atoms: Atoms,
        force_constant: float = DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT,
    ) -> None:
        if len(atom_indices) != 3:
            msg = "Angle constraint requires exactly 3 atoms"
            raise ValueError(msg)

        self.atom_indices = _validate_atom_indices(
            atom_indices, len(reference_atoms), distinct=True
        )
        self.force_constant = _validate_force_constant(force_constant)
        self.constraint_type = "angle"

        geom = _atoms_angle_geometry(reference_atoms, self.atom_indices)
        if geom is None:
            msg = "Angle constraint reference geometry is degenerate"
            raise ValueError(msg)
        self.reference_value = geom[0]

    def to_ase_constraints(self) -> list[FixConstraint]:
        """Return the equivalent ASE constraint objects."""
        return [
            HarmonicAngleASEConstraint(
                indices=self.atom_indices,
                theta0=self.reference_value,
                k=self.force_constant,
            ),
        ]


class FixInternalsConstraint:
    """Hold a bond, angle or dihedral at a fixed value (wraps ASE ``FixInternals``)."""

    def __init__(
        self,
        constraint_type: str,
        atom_indices: Sequence[int],
        target_value: float | None = None,
        *,
        reference_atoms: Atoms | None = None,
    ) -> None:
        expected_atoms = {"bond": 2, "angle": 3, "dihedral": 4}
        if constraint_type not in expected_atoms:
            msg = f"Unknown FixInternals constraint type: {constraint_type}"
            raise ValueError(msg)

        n_expected = expected_atoms[constraint_type]
        if len(atom_indices) != n_expected:
            msg = (
                f"FixInternals {constraint_type} constraint requires exactly {n_expected} atoms, "
                f"got {len(atom_indices)} atoms"
            )
            raise ValueError(msg)

        self.atom_indices = _validate_atom_indices(atom_indices, None, distinct=True)
        self._use_mic = bool(np.any(reference_atoms.pbc)) if reference_atoms is not None else False

        if (
            target_value is None
            and reference_atoms is not None
            and max(self.atom_indices) < len(reference_atoms)
        ):
            if constraint_type == "bond":
                target_value = float(
                    reference_atoms.get_distance(
                        self.atom_indices[0], self.atom_indices[1], mic=self._use_mic
                    )
                )
            elif constraint_type == "angle":
                target_value = float(
                    reference_atoms.get_angle(
                        self.atom_indices[0],
                        self.atom_indices[1],
                        self.atom_indices[2],
                        mic=self._use_mic,
                    )
                )
            elif constraint_type == "dihedral":
                target_value = float(
                    reference_atoms.get_dihedral(
                        self.atom_indices[0],
                        self.atom_indices[1],
                        self.atom_indices[2],
                        self.atom_indices[3],
                        mic=self._use_mic,
                    )
                )

        if target_value is not None:
            if isinstance(target_value, bool) or not np.isfinite(float(target_value)):
                raise ValueError(
                    f"Target value for FixInternals {constraint_type} must be finite, "
                    f"got {target_value!r}"
                )
            target_value = float(target_value)
            if constraint_type == "bond" and target_value <= 0.0:
                raise ValueError(
                    f"Target bond length for FixInternals bond must be positive, "
                    f"got {target_value!r}"
                )
            if constraint_type == "angle" and not (0.0 < target_value < 180.0):
                raise ValueError(
                    f"Target angle for FixInternals angle must satisfy 0 < value < 180 degrees, "
                    f"got {target_value!r}"
                )

        self.constraint_type = constraint_type
        self.target_value = target_value

    def to_ase_constraints(self, atoms: Atoms | None = None) -> list[FixConstraint]:
        """Return the equivalent ASE constraint objects."""
        use_mic = bool(np.any(atoms.pbc)) if atoms is not None else self._use_mic
        internal_coordinate = [self.target_value, list(self.atom_indices)]

        if self.constraint_type == "bond":
            return [FixInternals(bonds=[internal_coordinate], mic=use_mic)]
        if self.constraint_type == "angle":
            return [FixInternals(angles_deg=[internal_coordinate], mic=use_mic)]
        if self.constraint_type == "dihedral":
            return [FixInternals(dihedrals_deg=[internal_coordinate], mic=use_mic)]
        raise RuntimeError(f"Unhandled FixInternals constraint type: {self.constraint_type}")


def _parse_index_token(token: str, n_atoms: int) -> list[int]:
    items = [x.strip() for x in token.split(",")]
    if any(not item for item in items):
        raise ValueError(f"Malformed atom index list: {token!r}")
    return _validate_atom_indices([int(x) for x in items], n_atoms, distinct=True)


def parse_constraint_string(constraint_str: str, reference_atoms: Atoms) -> FAMEXConstraintManager:
    """Build a constraint manager from a CLI-style constraint string."""
    constraint_manager = FAMEXConstraintManager(reference_atoms)
    constraint_specs = [spec.strip() for spec in constraint_str.split(";") if spec.strip()]
    n_atoms = len(reference_atoms)

    for spec in constraint_specs:
        parts = spec.strip().split()
        if len(parts) < 2:
            msg = (
                f"Invalid constraint specification: {spec} "
                f"(expected format: 'type indices [k=value]')"
            )
            raise ValueError(msg)

        constraint_type = parts[0]

        if constraint_type not in SUPPORTED_CLI_CONSTRAINT_TYPES:
            msg = (
                f"Unknown constraint type: {constraint_type} "
                f"(supported types: {SUPPORTED_CLI_CONSTRAINT_TYPES_MSG})"
            )
            raise ValueError(msg)

        if constraint_type == "fix":
            if len(parts) > 2:
                msg = f"Unexpected extra tokens for 'fix' constraint: {' '.join(parts[2:])}"
                raise ValueError(msg)
            atom_indices = _parse_index_token(parts[1], n_atoms)
            constraint_manager.add_fixed_atoms(atom_indices)

        elif constraint_type.startswith("harmonic_"):
            harmonic_type = constraint_type.removeprefix("harmonic_")
            atom_indices = _parse_index_token(parts[1], n_atoms)
            force_constant: float = (
                DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT
                if harmonic_type == "angle"
                else DEFAULT_HARMONIC_FORCE_CONSTANT
            )
            for part in parts[2:]:
                if part.startswith("k="):
                    force_constant = float(part.removeprefix("k="))
                else:
                    msg = (
                        f"Unknown option {part!r} for '{constraint_type}' constraint "
                        "(expected 'k=<float>')"
                    )
                    raise ValueError(msg)
            force_constant = _validate_force_constant(force_constant)
            constraint_manager.add_harmonic_constraint(harmonic_type, atom_indices, force_constant)

        elif constraint_type.startswith("fixinternals_"):
            fixinternals_type = constraint_type.removeprefix("fixinternals_")
            atom_indices = _parse_index_token(parts[1], n_atoms)
            target_value: float | None = None
            for part in parts[2:]:
                if part.startswith("value="):
                    target_value = float(part.removeprefix("value="))
                else:
                    msg = (
                        f"Unknown option {part!r} for '{constraint_type}' constraint "
                        "(expected 'value=<float>')"
                    )
                    raise ValueError(msg)
            if target_value is not None:
                if not np.isfinite(target_value):
                    msg = (
                        f"Target value for '{constraint_type}' must be finite, got {target_value!r}"
                    )
                    raise ValueError(msg)
                if fixinternals_type == "bond" and target_value <= 0.0:
                    msg = (
                        f"Target bond length for '{constraint_type}' must be positive, "
                        f"got {target_value!r}"
                    )
                    raise ValueError(msg)
                if fixinternals_type == "angle" and not (0.0 < target_value < 180.0):
                    msg = (
                        f"Target angle for '{constraint_type}' must satisfy 0 < value < 180 "
                        f"degrees, got {target_value!r}"
                    )
                    raise ValueError(msg)

            constraint_manager.add_fixinternals_constraint(
                fixinternals_type,
                atom_indices,
                target_value,
            )

    logger.debug("Parsed %d constraint specifications", len(constraint_specs))
    return constraint_manager


def is_external_lab_tether(constraint: Any) -> bool:
    """Return True if ``constraint`` tethers an atom to a fixed lab-frame point/plane."""
    return isinstance(constraint, Hookean) and not isinstance(
        getattr(constraint, "index2", None), (int, np.integer)
    )


def has_external_lab_tether(constraints: Sequence[Any]) -> bool:
    """Return True if any constraint in ``constraints`` is an external lab-frame tether."""
    return any(is_external_lab_tether(c) for c in constraints)


def linear_frozen_mask(atoms: Atoms) -> np.ndarray:
    """Return boolean ``(N, 3)`` mask of linear Cartesian frozen DOFs on ``atoms``."""
    n_atoms = len(atoms)
    mask = np.zeros((n_atoms, 3), dtype=bool)
    if not atoms.constraints:
        return mask
    pos = np.asarray(atoms.get_positions(), dtype=float)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            for idx in np.asarray(constraint.get_indices(), dtype=int).ravel():
                if 0 <= int(idx) < n_atoms:
                    mask[int(idx), :] = True
        elif isinstance(constraint, FixCartesian):
            probe = pos + 1e-3
            constraint.adjust_positions(atoms, probe)
            mask |= np.abs(probe - pos) < 1e-12
    return mask

"""Enhanced constraint handling for FAMEX optimizations.

This module provides simplified constraint management with three core types:

1. Fixed Atoms: Exactly fix atom positions (enhanced version of FixAtoms)
2. Harmonic Constraints: Soft constraints based on initial geometry (bonds, angles, positions)
3. FixInternals: Select target values for bonds, angles, dihedrals, and bond combinations

The design is deliberately simplified to cover 90% of practical constraint needs
while maintaining ease of use and integration with existing FAMEX workflows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from ase.constraints import FixAtoms, FixConstraint, FixInternals, Hookean

from famex.constraints.constants import (
    DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT,
    DEFAULT_HARMONIC_FORCE_CONSTANT,
    SUPPORTED_CLI_CONSTRAINT_TYPES,
    SUPPORTED_CLI_CONSTRAINT_TYPES_MSG,
)
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)


def bond_angle_geometry(
    pos_i: np.ndarray,
    pos_j: np.ndarray,
    pos_k: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
    """Return (theta, cos_theta, r1, r2, n1, n2) or None if degenerate."""
    r1 = pos_i - pos_j
    r2 = pos_k - pos_j
    n1 = float(np.linalg.norm(r1))
    n2 = float(np.linalg.norm(r2))
    if n1 < 1e-12 or n2 < 1e-12:
        return None

    cos_theta = float(np.dot(r1, r2) / (n1 * n2))
    cos_theta = float(np.clip(cos_theta, -1.0 + 1e-12, 1.0 - 1e-12))
    theta = float(np.arccos(cos_theta))
    return theta, cos_theta, r1, r2, n1, n2


class HarmonicBondASEConstraint(FixConstraint):
    """Symmetric two-sided harmonic bond restraint: E = 0.5 * k * (r - r0)²."""

    def __init__(self, indices: list[int], r0: float, k: float) -> None:
        if len(indices) != 2:
            msg = "HarmonicBondASEConstraint requires exactly 2 atom indices"
            raise ValueError(msg)
        self.indices = list(indices)
        self.r0 = float(r0)
        self.k = float(k)

    def adjust_positions(self, _atoms: Atoms, _newpositions: np.ndarray) -> None:
        return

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
                "indices": self.indices,
                "r0": self.r0,
                "k": self.k,
            },
        }


class HarmonicAngleASEConstraint(FixConstraint):
    """Soft harmonic angle restraint: E = 0.5 * k * (θ - θ0)²."""

    def __init__(self, indices: list[int], theta0: float, k: float) -> None:
        if len(indices) != 3:
            msg = "HarmonicAngleASEConstraint requires exactly 3 atom indices"
            raise ValueError(msg)
        self.indices = list(indices)
        self.theta0 = float(theta0)
        self.k = float(k)

    def adjust_positions(self, _atoms: Atoms, _newpositions: np.ndarray) -> None:
        return

    def _angle_geometry(
        self,
        atoms: Atoms,
    ) -> tuple[float, float, np.ndarray, np.ndarray, float, float] | None:
        i, j, k = self.indices
        positions = atoms.get_positions()
        return bond_angle_geometry(positions[i], positions[j], positions[k])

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
        if abs(sin_theta) < 1e-12:
            return

        i, j, k = self.indices
        dE_dtheta = self.k * (theta - self.theta0)
        # dθ/dcos = -1/sin(θ); force = -dE/dx
        dE_dcos = -dE_dtheta / sin_theta
        u1 = r1 / n1
        u2 = r2 / n2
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
                "indices": self.indices,
                "theta0": self.theta0,
                "k": self.k,
            },
        }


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
        """Fix the positions of the given atoms.

        Parameters
        ----------
        atom_indices : list[int]
            Indices of the atoms to fix.

        """
        logger.debug("Adding fixed atoms constraint for indices: %s", atom_indices)
        constraint = FixedAtomsConstraint(atom_indices, self.reference_atoms)
        self.constraints.append(constraint)

    def add_harmonic_constraint(
        self,
        constraint_type: str,
        atom_indices: list[int],
        force_constant: float | None = None,
    ) -> None:
        """Add a harmonic restraint toward the reference geometry.

        Parameters
        ----------
        constraint_type : {"position", "bond", "angle"}
            Quantity to restrain.
        atom_indices : list[int]
            Atoms involved: any number for ``position``, 2 for ``bond``, 3 for ``angle``.
        force_constant : float, optional
            eV/Å² (eV/rad² for angle). Defaults: 10.0 position/bond, 5.0 angle.

        Raises
        ------
        ValueError
            If ``constraint_type`` is unknown or the number of atoms is wrong.

        """
        if force_constant is None:
            force_constant = (
                DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT
                if constraint_type == "angle"
                else DEFAULT_HARMONIC_FORCE_CONSTANT
            )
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
        """Hold an internal coordinate at a fixed value with ASE ``FixInternals``.

        Parameters
        ----------
        constraint_type : {"bond", "angle", "dihedral"}
            Internal coordinate to fix.
        atom_indices : list[int]
            2, 3 or 4 atom indices, matching ``constraint_type``.
        target_value : float, optional
            Value to hold, in Å for bonds and degrees for angles and dihedrals.
            ``None`` keeps the current value.

        """
        constraint = FixInternalsConstraint(constraint_type, atom_indices, target_value)
        logger.debug(
            "Adding FixInternals constraint: type=%s, atoms=%s, value=%s",
            constraint_type,
            atom_indices,
            target_value,
        )
        self.constraints.append(constraint)

    def apply_constraints(self, atoms: Atoms) -> list[Any]:
        """Attach all collected constraints to a structure.

        Constraints already on ``atoms`` are kept.

        Parameters
        ----------
        atoms : Atoms
            Structure to constrain (modified in place).

        Returns
        -------
        list
            All ASE constraints now set on ``atoms``.

        """
        logger.debug("Applying %d constraints to atoms object", len(self.constraints))
        ase_constraints: list[Any] = []
        fi_bonds: list[Any] = []
        fi_angles: list[Any] = []
        fi_dihedrals: list[Any] = []
        for constraint in self.constraints:
            if isinstance(constraint, FixInternalsConstraint):
                internal_coord = [constraint.target_value, constraint.atom_indices]
                if constraint.constraint_type == "bond":
                    fi_bonds.append(internal_coord)
                elif constraint.constraint_type == "angle":
                    fi_angles.append(internal_coord)
                elif constraint.constraint_type == "dihedral":
                    fi_dihedrals.append(internal_coord)
            else:
                ase_constraints.extend(constraint.to_ase_constraints())

        if fi_bonds or fi_angles or fi_dihedrals:
            fi_kwargs: dict[str, Any] = {}
            if fi_bonds:
                fi_kwargs["bonds"] = fi_bonds
            if fi_angles:
                fi_kwargs["angles_deg"] = fi_angles
            if fi_dihedrals:
                fi_kwargs["dihedrals_deg"] = fi_dihedrals
            ase_constraints.append(FixInternals(**fi_kwargs))

        # Combine with any existing constraints
        existing_constraints = list(getattr(atoms, "constraints", []) or [])
        all_constraints = existing_constraints + ase_constraints
        atoms.set_constraint(all_constraints)
        logger.debug(
            "Applied %d total constraints (%d existing, %d new)",
            len(all_constraints),
            len(existing_constraints),
            len(ase_constraints),
        )
        return all_constraints

    def get_constraint_info(self) -> dict[str, Any]:
        """Summarize the collected constraints.

        Returns
        -------
        dict[str, Any]
            Keys ``fixed_atoms``, ``harmonic_constraints`` and
            ``fixinternals_constraints``.

        """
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
                        "atoms": constraint.atom_indices,
                        "target_value": constraint.target_value,
                    },
                )
            else:
                info["harmonic_constraints"].append(
                    {
                        "type": constraint.constraint_type,
                        "atoms": constraint.atom_indices,
                        "force_constant": constraint.force_constant,
                        "reference_value": constraint.reference_value,
                    },
                )

        return info


class FixedAtomsConstraint:
    """Fix atoms in place (wraps ASE ``FixAtoms``).

    Parameters
    ----------
    atom_indices : list[int]
        Indices of the atoms to fix.
    _reference_atoms : Atoms
        Accepted for API parity with other constraint classes; unused.

    """

    def __init__(self, atom_indices: list[int], _reference_atoms: Atoms) -> None:
        self.atom_indices = atom_indices

    def to_ase_constraints(self) -> list:
        """Return the equivalent ASE constraint objects."""
        return [FixAtoms(indices=self.atom_indices)]


class HarmonicPositionConstraint:
    """Restrain atoms to their reference positions with harmonic springs.

    Parameters
    ----------
    atom_indices : list[int]
        Indices of the restrained atoms.
    reference_atoms : Atoms
        Structure that provides the reference positions.
    force_constant : float, default 10.0
        Force constant in eV/Å².

    """

    def __init__(
        self,
        atom_indices: list[int],
        reference_atoms: Atoms,
        force_constant: float = DEFAULT_HARMONIC_FORCE_CONSTANT,
    ) -> None:
        self.atom_indices = atom_indices
        self.reference_positions = reference_atoms.positions[atom_indices].copy()
        self.force_constant = force_constant
        self.constraint_type = "position"
        self.reference_value = self.reference_positions.copy()

    def to_ase_constraints(self) -> list:
        """Return the equivalent ASE constraint objects."""
        return [
            Hookean(
                a1=atom_idx,
                a2=tuple(self.reference_positions[local_i]),
                k=self.force_constant,
                rt=0.0,
            )
            for local_i, atom_idx in enumerate(self.atom_indices)
        ]


class HarmonicBondConstraint:
    """Restrain a bond length to its reference value with a harmonic spring.

    Parameters
    ----------
    atom_indices : list[int]
        The two bonded atoms.
    reference_atoms : Atoms
        Structure that provides the reference bond length.
    force_constant : float, default 10.0
        Force constant in eV/Å².

    """

    def __init__(
        self,
        atom_indices: list[int],
        reference_atoms: Atoms,
        force_constant: float = DEFAULT_HARMONIC_FORCE_CONSTANT,
    ) -> None:
        if len(atom_indices) != 2:
            msg = "Bond constraint requires exactly 2 atoms"
            raise ValueError(msg)

        self.atom_indices = atom_indices
        self.force_constant = force_constant
        self.constraint_type = "bond"

        use_mic = bool(np.any(reference_atoms.pbc))
        self.reference_value = float(
            reference_atoms.get_distance(atom_indices[0], atom_indices[1], mic=use_mic)
        )

    def to_ase_constraints(self) -> list:
        """Return the equivalent ASE constraint objects."""
        return [
            HarmonicBondASEConstraint(
                indices=self.atom_indices,
                r0=float(self.reference_value),
                k=self.force_constant,
            ),
        ]


class HarmonicAngleConstraint:
    """Restrain a bond angle to its reference value with a harmonic term.

    Parameters
    ----------
    atom_indices : list[int]
        The three atoms of the angle; the middle one is the vertex.
    reference_atoms : Atoms
        Structure that provides the reference angle.
    force_constant : float, default 5.0
        Force constant in eV/rad².

    """

    def __init__(
        self,
        atom_indices: list[int],
        reference_atoms: Atoms,
        force_constant: float = DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT,
    ) -> None:
        if len(atom_indices) != 3:
            msg = "Angle constraint requires exactly 3 atoms"
            raise ValueError(msg)

        self.atom_indices = atom_indices
        self.force_constant = force_constant
        self.constraint_type = "angle"

        pos1 = reference_atoms.positions[atom_indices[0]]
        pos2 = reference_atoms.positions[atom_indices[1]]
        pos3 = reference_atoms.positions[atom_indices[2]]
        geom = bond_angle_geometry(pos1, pos2, pos3)
        if geom is None:
            msg = "Angle constraint reference geometry is degenerate"
            raise ValueError(msg)
        self.reference_value = geom[0]

    def to_ase_constraints(self) -> list:
        """Return the equivalent ASE constraint objects."""
        return [
            HarmonicAngleASEConstraint(
                indices=self.atom_indices,
                theta0=self.reference_value,
                k=self.force_constant,
            ),
        ]


class FixInternalsConstraint:
    """Hold a bond, angle or dihedral at a fixed value (wraps ASE ``FixInternals``).

    Parameters
    ----------
    constraint_type : {"bond", "angle", "dihedral"}
        Internal coordinate to fix.
    atom_indices : list[int]
        2, 3 or 4 atom indices, matching ``constraint_type``.
    target_value : float, optional
        Value to hold, in Å for bonds and degrees for angles and dihedrals.
        ``None`` keeps the current value.

    """

    def __init__(
        self,
        constraint_type: str,
        atom_indices: list[int],
        target_value: float | None = None,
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

        self.constraint_type = constraint_type
        self.atom_indices = atom_indices
        self.target_value = target_value

    def to_ase_constraints(self) -> list:
        """Return the equivalent ASE constraint objects."""
        internal_coordinate = [self.target_value, self.atom_indices]

        if self.constraint_type == "bond":
            return [FixInternals(bonds=[internal_coordinate])]
        if self.constraint_type == "angle":
            return [FixInternals(angles_deg=[internal_coordinate])]
        if self.constraint_type == "dihedral":
            return [FixInternals(dihedrals_deg=[internal_coordinate])]
        raise RuntimeError(f"Unhandled FixInternals constraint type: {self.constraint_type}")


def _validate_atom_indices(atom_indices: list[int], n_atoms: int) -> None:
    for idx in atom_indices:
        if idx < 0 or idx >= n_atoms:
            msg = f"Atom index {idx} out of range for structure with {n_atoms} atoms"
            raise ValueError(msg)


def parse_constraint_string(constraint_str: str, reference_atoms: Atoms) -> FAMEXConstraintManager:
    """Build a constraint manager from a CLI-style constraint string.

    Parameters
    ----------
    constraint_str : str
        Semicolon-separated specifications, for example
        ``"fix 0,1; harmonic_bond 2,3 k=5.0; fixinternals_bond 4,5 value=1.25"``.
        Supported types: ``fix``, ``harmonic_position``, ``harmonic_bond``,
        ``harmonic_angle``, ``fixinternals_bond``, ``fixinternals_angle`` and
        ``fixinternals_dihedral``.
    reference_atoms : Atoms
        Structure that defines the reference values.

    Returns
    -------
    FAMEXConstraintManager
        Manager holding the parsed constraints.

    Raises
    ------
    ValueError
        If a specification is malformed or its type is unknown.

    """
    constraint_manager = FAMEXConstraintManager(reference_atoms)
    constraint_specs = [spec.strip() for spec in constraint_str.split(";") if spec.strip()]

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
            atom_indices = [int(x.strip()) for x in parts[1].split(",")]
            _validate_atom_indices(atom_indices, len(reference_atoms))
            constraint_manager.add_fixed_atoms(atom_indices)

        elif constraint_type.startswith("harmonic_"):
            harmonic_type = constraint_type.removeprefix("harmonic_")
            atom_indices = [int(x.strip()) for x in parts[1].split(",")]
            _validate_atom_indices(atom_indices, len(reference_atoms))
            force_constant: float = (
                DEFAULT_HARMONIC_ANGLE_FORCE_CONSTANT
                if harmonic_type == "angle"
                else DEFAULT_HARMONIC_FORCE_CONSTANT
            )
            for part in parts[2:]:
                if part.startswith("k="):
                    force_constant = float(part.removeprefix("k="))
                else:
                    msg = f"Unknown option {part!r} for '{constraint_type}' constraint (expected 'k=<float>')"
                    raise ValueError(msg)
            if not np.isfinite(force_constant) or force_constant <= 0.0:
                msg = f"Force constant must be finite and positive, got {force_constant!r}"
                raise ValueError(msg)

            constraint_manager.add_harmonic_constraint(harmonic_type, atom_indices, force_constant)

        elif constraint_type.startswith("fixinternals_"):
            fixinternals_type = constraint_type.removeprefix("fixinternals_")
            atom_indices = [int(x.strip()) for x in parts[1].split(",")]
            _validate_atom_indices(atom_indices, len(reference_atoms))
            target_value: float | None = None
            for part in parts[2:]:
                if part.startswith("value="):
                    target_value = float(part.removeprefix("value="))
                else:
                    msg = f"Unknown option {part!r} for '{constraint_type}' constraint (expected 'value=<float>')"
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

            constraint_manager.add_fixinternals_constraint(
                fixinternals_type,
                atom_indices,
                target_value,
            )

    logger.debug("Parsed %d constraint specifications", len(constraint_specs))
    return constraint_manager

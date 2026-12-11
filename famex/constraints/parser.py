"""Constraint parsing and handling."""

from __future__ import annotations

from typing import cast

from ase import Atoms
from ase.constraints import FixConstraint, Hookean

from famex.constraints.constraints import (
    HarmonicAngleASEConstraint,
    HarmonicBondASEConstraint,
    parse_constraint_string,
)
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


def parse_constraints(
    constraint_specs: str | list[str] | list[FixConstraint],
    atoms: Atoms,
    verbose: int = 0,
) -> list[FixConstraint]:
    """Parse constraint specifications and return ASE-compatible constraints.

    Supports simplified constraint parsing with three core types:
    1. Fixed Atoms: Exactly fix atom positions
    2. Harmonic Constraints: Soft constraints based on initial geometry
    3. FixInternals: Select target values for bonds, angles, and dihedrals

    Parameters
    ----------
    constraint_specs : str, list of str, or list of FixConstraint
        Constraint specifications in string or ASE constraint form.
    atoms : ase.Atoms
        Atoms object (used as reference geometry).
    verbose : int, default 0
        Verbosity level (0=quiet, 1=normal, 2=verbose).

    Returns
    -------
    list[FixConstraint]
        List of ASE-compatible constraint objects.
    """
    if isinstance(constraint_specs, str):
        constraint_manager = parse_constraint_string(constraint_specs, atoms)
    elif isinstance(constraint_specs, list):
        if constraint_specs and all(hasattr(c, "adjust_positions") for c in constraint_specs):
            constraints = cast(list[FixConstraint], constraint_specs)
            existing = list(getattr(atoms, "constraints", []) or [])
            combined = list(existing)
            for c in constraints:
                if not any(existing_c is c for existing_c in combined):
                    combined.append(c)
            soft_types = (HarmonicBondASEConstraint, HarmonicAngleASEConstraint, Hookean)
            ordered = [c for c in combined if isinstance(c, soft_types)] + [
                c for c in combined if not isinstance(c, soft_types)
            ]
            atoms.set_constraint(ordered)
            return ordered
        if not constraint_specs:
            return cast(list[FixConstraint], list(getattr(atoms, "constraints", []) or []))

        constraint_strings: list[str] = []
        for spec in constraint_specs:
            if isinstance(spec, str):
                constraint_strings.append(spec)
            else:
                msg = f"Unsupported constraint specification in list: {spec}"
                raise ValueError(msg)

        constraint_str = "; ".join(constraint_strings)
        constraint_manager = parse_constraint_string(constraint_str, atoms)
    elif isinstance(constraint_specs, dict):  # type: ignore[unreachable]
        msg = "Dict constraint specifications not yet implemented"
        raise NotImplementedError(msg)
    else:
        msg = (
            f"Unsupported constraint specification type: {type(constraint_specs).__name__}. "
            "Expected str, list[str], or list[FixConstraint]."
        )
        raise TypeError(msg)

    constraint_manager.apply_constraints(atoms)

    if verbose >= 1:
        info = constraint_manager.get_constraint_info()
        logger.info("Applied constraints:")
        if info["fixed_atoms"]:
            logger.info("  Fixed atoms: %s", info["fixed_atoms"])
        for hc in info["harmonic_constraints"]:
            logger.info(
                "  Harmonic %s: atoms %s, k=%s, ref=%s",
                hc["type"],
                hc["atoms"],
                hc["force_constant"],
                hc["reference_value"],
            )
        for fic in info["fixinternals_constraints"]:
            logger.info(
                "  FixInternals %s: atoms %s, value=%s",
                fic["type"],
                fic["atoms"],
                fic["target_value"],
            )

    return cast(list[FixConstraint], list(atoms.constraints))

"""NEB / CI-NEB optimizer with ASE improved-tangent forces.

Force law matches ``ase.mep.NEB(..., method='improvedtangent')``.
CI-NEB uses ORCA energy-weighted spring constants; interior images step with FIRE.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian

from famex.constraints import SOFT_CONSTRAINT_TYPES
from famex.interpolation.band_fire import (
    FIRE_BAND_DEFAULTS,
    _FIREBandStepper,
    compute_neb_forces,
    energy_weighted_spring_constants,
    improved_tangent,
    normalize_flat_tangent,
    run_interior_fire_relaxation,
)
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_OPT_STEPS,
    NEB_LOWER_SPRING_RATIO,
)
from famex.strategies.helpers import copy_labeled_frame, neb_method_name
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

__all__ = [
    "NEBOptimizer",
    "_FIREBandStepper",
    "_is_additive_restraint",
    "apply_holonomic_force_constraints",
    "compute_neb_forces",
    "energy_weighted_spring_constants",
    "improved_tangent",
    "normalize_flat_tangent",
    "project_holonomic_tangent",
    "run_interior_fire_relaxation",
]


def _is_additive_restraint(constraint: Any) -> bool:
    """Return True for additive potential restraints whose forces add ``-dE/dr``.

    Such restraints already contribute to ``true_forces`` during force
    evaluation; re-applying ``adjust_forces`` after NEB projection would
    double-count the restraint force and reintroduce tangential components.
    """
    if isinstance(constraint, SOFT_CONSTRAINT_TYPES):
        return True
    return callable(getattr(constraint, "adjust_potential_energy", None))


def apply_holonomic_force_constraints(atoms: Atoms, forces: np.ndarray) -> None:
    """Apply non-additive (holonomic) ``adjust_forces`` constraints in place."""
    holonomic = [
        constraint
        for constraint in atoms.constraints
        if not _is_additive_restraint(constraint)
        and callable(getattr(constraint, "adjust_forces", None))
    ]
    if not holonomic:
        return
    if len(holonomic) == 1:
        holonomic[0].adjust_forces(atoms, forces)
        return
    # Alternate projections when multiple holonomic constraints share atoms
    # (e.g. FixAtoms + FixInternals), running linear coordinate masks last per pass.
    ordered = sorted(
        holonomic,
        key=lambda c: isinstance(c, (FixAtoms, FixCartesian)),
    )
    for _ in range(48):
        prev = forces.copy()
        for constraint in ordered:
            constraint.adjust_forces(atoms, forces)
        if float(np.max(np.abs(forces - prev))) <= 1e-13:
            break


def project_holonomic_tangent(atoms: Atoms, tangent_flat: np.ndarray) -> np.ndarray:
    """Project a flattened path tangent onto ``atoms``'s holonomic tangent space and renormalize."""
    if not atoms.constraints:
        return normalize_flat_tangent(tangent_flat)
    active = np.asarray(tangent_flat, dtype=float).reshape(-1, 3).copy()
    apply_holonomic_force_constraints(atoms, active)
    norm = float(np.linalg.norm(active))
    if norm <= 1e-10:
        return np.zeros(active.size, dtype=float)
    return np.asarray(active.ravel() / norm, dtype=float)


class NEBOptimizer:
    """NEB / CI-NEB with ASE improved-tangent forces and FIRE steps."""

    def __init__(
        self,
        images: Sequence[Atoms],
        spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
        climb: bool = False,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        spring_constant_lower: float | None = None,
        **kwargs: Any,
    ) -> None:
        if len(images) < 3:
            msg = "NEB requires at least 3 images"
            raise ValueError(msg)

        self.images: list[Atoms] = []
        for atoms in images:
            copied = atoms.copy()
            if getattr(atoms, "calc", None) is not None:
                copied.calc = atoms.calc
            self.images.append(copied)

        self.spring_constant = float(spring_constant)
        self.spring_constant_lower = (
            float(spring_constant_lower)
            if spring_constant_lower is not None
            else NEB_LOWER_SPRING_RATIO * self.spring_constant
        )
        self.climb = climb
        self.fmax = fmax
        self.steps = steps
        self.climbing_image: int | None = None
        self.steps_taken: int = 0
        self.record_history = bool(kwargs.pop("record_history", False))
        self.iteration_frames: list[Atoms] = []

        for atoms in self.images:
            StrategyUtils.ensure_charge_spin_info(atoms)

        self.calculator = self.images[0].calc
        self.supports_batch = StrategyUtils.check_batch_support(self.calculator)

        self._fire = _FIREBandStepper(
            dt=float(kwargs.pop("dt", FIRE_BAND_DEFAULTS["dt"])),
            maxstep=float(kwargs.pop("maxstep", FIRE_BAND_DEFAULTS["maxstep"])),
            dtmax=float(kwargs.pop("dtmax", FIRE_BAND_DEFAULTS["dtmax"])),
            nmin=int(kwargs.pop("Nmin", FIRE_BAND_DEFAULTS["nmin"])),
            finc=float(kwargs.pop("finc", FIRE_BAND_DEFAULTS["finc"])),
            fdec=float(kwargs.pop("fdec", FIRE_BAND_DEFAULTS["fdec"])),
            astart=float(kwargs.pop("astart", FIRE_BAND_DEFAULTS["astart"])),
            fa=float(kwargs.pop("fa", FIRE_BAND_DEFAULTS["fa"])),
        )
        if kwargs:
            raise TypeError(f"Unknown keyword arguments for NEBOptimizer: {sorted(kwargs)}")

        method_name = neb_method_name(climb=self.climb)
        if self.supports_batch:
            logger.info(
                "Using batch evaluation for %s optimization with %d images",
                method_name,
                len(self.images),
            )
        else:
            logger.info("Starting %s optimization with %d images", method_name, len(self.images))

    def get_spring_constants(self, energies: Sequence[float]) -> np.ndarray:
        if self.climb:
            return energy_weighted_spring_constants(
                energies,
                k_u=self.spring_constant,
                k_l=self.spring_constant_lower,
            )
        return np.full(len(self.images) - 1, self.spring_constant, dtype=float)

    def compute_forces(
        self,
        energies: Sequence[float],
        true_forces: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        positions = [img.positions for img in self.images]
        active_true_forces: list[np.ndarray] = []
        has_nonlinear_holonomic = False
        for idx, (img, force) in enumerate(zip(self.images, true_forces, strict=True)):
            f_arr = np.asarray(force, dtype=float).copy()
            if 0 < idx < len(self.images) - 1 and any(
                not _is_additive_restraint(c)
                and not isinstance(c, (FixAtoms, FixCartesian))
                and callable(getattr(c, "adjust_forces", None))
                for c in img.constraints
            ):
                has_nonlinear_holonomic = True
                apply_holonomic_force_constraints(img, f_arr)
            active_true_forces.append(f_arr)

        def _project_tangent(image_i: int, tau: np.ndarray) -> np.ndarray:
            return project_holonomic_tangent(self.images[image_i], tau)

        neb_forces, climbing_image = compute_neb_forces(
            positions,
            energies,
            active_true_forces,
            k=self.get_spring_constants(energies),
            climb=self.climb,
            tangent_projector=_project_tangent if has_nonlinear_holonomic else None,
        )
        for i in range(1, len(self.images) - 1):
            apply_holonomic_force_constraints(self.images[i], neb_forces[i])
        self.climbing_image = climbing_image
        return neb_forces

    def _snapshot_band(self, iteration: int) -> None:
        if not self.record_history:
            return
        for image_index, img in enumerate(self.images):
            frame = copy_labeled_frame(img, iteration=iteration, image=image_index)
            self.iteration_frames.append(frame)

    def optimize(self) -> tuple[list[Atoms], bool]:
        method_name = neb_method_name(climb=self.climb)
        self._snapshot_band(0)

        converged_step = 0
        converged_max_force = 0.0
        steps_taken = 0
        endpoint_energies: tuple[float, float] | None = None
        endpoint_forces: tuple[np.ndarray, np.ndarray] | None = None

        def _interior_forces() -> list[np.ndarray]:
            nonlocal endpoint_energies, endpoint_forces
            if endpoint_energies is None or endpoint_forces is None:
                energies, forces_list = self._calculate_energies_forces(self.images)
                endpoint_energies = (float(energies[0]), float(energies[-1]))
                endpoint_forces = (forces_list[0], forces_list[-1])
            else:
                int_energies, int_forces = self._calculate_energies_forces(self.images[1:-1])
                energies = [endpoint_energies[0], *int_energies, endpoint_energies[1]]
                forces_list = [endpoint_forces[0], *int_forces, endpoint_forces[1]]
            neb_forces = self.compute_forces(energies, forces_list)
            return list(neb_forces[1:-1])

        def _interior_positions_flat() -> np.ndarray:
            return np.concatenate([img.positions.ravel() for img in self.images[1:-1]])

        def _apply_interior_positions_flat(new_flat: np.ndarray) -> None:
            natoms = len(self.images[0])
            ncoords = 3 * natoms
            for idx, img in enumerate(self.images[1:-1]):
                start = idx * ncoords
                img.set_positions(new_flat[start : start + ncoords].reshape(natoms, 3))

        def _on_iteration(step: int) -> None:
            nonlocal steps_taken
            steps_taken = step
            self._snapshot_band(step)

        def _on_converged(step: int, max_force: float) -> None:
            nonlocal converged_step, converged_max_force
            converged_step = step
            converged_max_force = max_force

        converged = run_interior_fire_relaxation(
            self._fire,
            fmax=self.fmax,
            max_steps=self.steps,
            interior_forces=_interior_forces,
            interior_positions_flat=_interior_positions_flat,
            apply_interior_positions_flat=_apply_interior_positions_flat,
            on_iteration=_on_iteration,
            on_converged=_on_converged,
        )
        self.steps_taken = steps_taken

        if converged:
            logger.info(
                "%s converged after %d steps (max force: %.6f)",
                method_name,
                converged_step,
                converged_max_force,
            )
            if self.climb and self.climbing_image is not None:
                logger.info("Climbing image was image %d", self.climbing_image)
        else:
            logger.warning("%s did not converge within %d steps", method_name, self.steps)
        return self.images, converged

    def _calculate_energies_forces(
        self,
        images: list[Atoms] | None = None,
    ) -> tuple[list[float], list[np.ndarray]]:
        target = self.images if images is None else images
        energies, forces_list, batch_ok = StrategyUtils.calculate_batch_energies_forces(
            target,
            self.calculator,
            self.supports_batch,
        )
        self.supports_batch = batch_ok
        return energies, forces_list

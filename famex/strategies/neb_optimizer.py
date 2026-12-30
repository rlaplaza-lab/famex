"""NEB / CI-NEB optimizer with ASE improved-tangent forces and FIRE steps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms

from famex.constraints import (
    apply_holonomic_force_constraints,
    has_nonlinear_holonomic_constraints,
    linear_frozen_mask,
    project_holonomic_tangent,
)
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    copy_atoms_preserving_charge_spin,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
)
from famex.interpolation.band_fire import (
    FIREBandStepper,
    compute_neb_forces,
    energy_weighted_spring_constants,
    flatten_band_positions,
    resolve_neb_spring_bounds,
    run_interior_fire_relaxation,
    unflatten_band_positions,
)
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_OPT_STEPS,
)
from famex.strategies.helpers import (
    BatchBandEvaluator,
    copy_labeled_frame,
    interpolate_and_preflight,
    neb_method_name,
    profiler_section,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)

__all__ = ["NEBOptimizer", "run_neb_band"]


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
        profiler: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if len(images) < 3:
            raise ValueError("NEB requires at least 3 images")

        self.images: list[Atoms] = []
        for atoms in images:
            copied = copy_atoms_preserving_charge_spin(atoms, copy_calc=True)
            resolved_charge, resolved_spin = extract_charge_spin_from_atoms(
                copied, default_charge=DEFAULT_CHARGE, default_spin=DEFAULT_MULTIPLICITY
            )
            ensure_atoms_charge_spin(copied, resolved_charge, resolved_spin, overwrite=False)
            self.images.append(copied)

        self.spring_constant, self.spring_constant_lower = resolve_neb_spring_bounds(
            spring_constant,
            spring_constant_lower,
            upper_name="spring_constant",
            lower_name="spring_constant_lower",
        )
        self.climb = climb
        self.fmax = require_positive_float("fmax", fmax)
        self.steps = require_int_at_least("steps", steps, 0)
        self.climbing_image: int | None = None
        self.steps_taken: int = 0
        self.record_history = bool(kwargs.pop("record_history", False))
        self.iteration_frames: list[Atoms] = []

        self._evaluator = BatchBandEvaluator.for_images(self.images, profiler=profiler)
        self._fire = FIREBandStepper.from_kwargs(kwargs)
        if kwargs:
            raise TypeError(f"Unknown keyword arguments for NEBOptimizer: {sorted(kwargs)}")
        self._interior_has_holonomic: list[bool] = [
            has_nonlinear_holonomic_constraints(img) or bool(np.any(linear_frozen_mask(img)))
            for img in self.images[1:-1]
        ]
        self._any_holonomic: bool = any(self._interior_has_holonomic)

        method_name = neb_method_name(climb=self.climb)
        if self.supports_batch:
            logger.info(
                "Using batch evaluation for %s optimization with %d images",
                method_name,
                len(self.images),
            )
        else:
            logger.info("Starting %s optimization with %d images", method_name, len(self.images))

    @property
    def supports_batch(self) -> bool:
        return self._evaluator.supports_batch

    def get_spring_constants(self, energies: Sequence[float]) -> np.ndarray:
        if self.climb:
            return energy_weighted_spring_constants(
                energies, k_u=self.spring_constant, k_l=self.spring_constant_lower
            )
        return np.full(len(self.images) - 1, self.spring_constant, dtype=float)

    def compute_forces(
        self,
        energies: Sequence[float],
        true_forces: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        positions = [img.positions for img in self.images]
        active_true_forces: list[np.ndarray] = []
        for idx, (img, force) in enumerate(zip(self.images, true_forces, strict=True)):
            f_arr = np.asarray(force, dtype=float).copy()
            if 0 < idx < len(self.images) - 1 and self._interior_has_holonomic[idx - 1]:
                apply_holonomic_force_constraints(img, f_arr)
            active_true_forces.append(f_arr)

        neb_forces, climbing_image = compute_neb_forces(
            positions,
            energies,
            active_true_forces,
            k=self.get_spring_constants(energies),
            climb=self.climb,
            tangent_projector=(
                (lambda i, tau: project_holonomic_tangent(self.images[i], tau))
                if self._any_holonomic
                else None
            ),
        )
        if self._any_holonomic:
            for i in range(1, len(self.images) - 1):
                if self._interior_has_holonomic[i - 1]:
                    apply_holonomic_force_constraints(self.images[i], neb_forces[i])
        self.climbing_image = climbing_image
        return neb_forces

    def _snapshot_band(self, iteration: int) -> None:
        if not self.record_history:
            return
        for image_index, img in enumerate(self.images):
            self.iteration_frames.append(
                copy_labeled_frame(img, iteration=iteration, image=image_index)
            )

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
                zero_f0 = np.zeros_like(self.images[0].positions, dtype=float)
                zero_f_end = np.zeros_like(self.images[-1].positions, dtype=float)
                if self.supports_batch:
                    all_energies, all_forces = self._evaluator.evaluate(self.images)
                    endpoint_energies = (float(all_energies[0]), float(all_energies[-1]))
                    endpoint_forces = (zero_f0, zero_f_end)
                    return list(self.compute_forces(all_energies, all_forces)[1:-1])
                endpoint_energies = (
                    float(self.images[0].get_potential_energy()),
                    float(self.images[-1].get_potential_energy()),
                )
                endpoint_forces = (zero_f0, zero_f_end)
            int_energies, int_forces = self._evaluator.evaluate(self.images[1:-1])
            energies = [endpoint_energies[0], *int_energies, endpoint_energies[1]]
            forces_list = [endpoint_forces[0], *int_forces, endpoint_forces[1]]
            return list(self.compute_forces(energies, forces_list)[1:-1])

        def _apply_interior(new_flat: np.ndarray) -> None:
            natoms = len(self.images[0])
            for img, pos in zip(
                self.images[1:-1],
                unflatten_band_positions(new_flat, len(self.images) - 2, (natoms, 3)),
                strict=True,
            ):
                img.set_positions(pos)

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
            interior_positions_flat=lambda: flatten_band_positions(
                [img.positions for img in self.images[1:-1]]
            ),
            apply_interior_positions_flat=_apply_interior,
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


def run_neb_band(
    atoms_list: Sequence[Atoms],
    explorer: Any,
    *,
    npoints: int,
    method: str,
    spring_constant: float,
    climb: bool,
    fmax: float,
    steps: int,
    neb_kwargs: Mapping[str, Any] | None = None,
    profiler: Any | None = None,
) -> tuple[NEBOptimizer, list[Atoms], bool]:
    """Interpolate endpoints, build ``NEBOptimizer``, and run band relaxation."""
    path = interpolate_and_preflight(
        atoms_list,
        explorer,
        npoints=npoints,
        method=method,
        method_name=neb_method_name(climb=climb),
        profiler=profiler,
    )
    if profiler is not None:
        profiler.snapshot_memory()
    neb_opt = NEBOptimizer(
        images=path,
        spring_constant=spring_constant,
        climb=climb,
        fmax=fmax,
        steps=steps,
        profiler=profiler,
        **dict(neb_kwargs or {}),
    )
    with profiler_section(profiler, "neb_optimization"):
        optimized_path, converged = neb_opt.optimize()
    if profiler is not None:
        profiler.increment_call("optimizer_steps", neb_opt.steps_taken)
    return neb_opt, optimized_path, converged

"""NEB / CI-NEB optimizer with ASE improved-tangent forces.

Force law matches ``ase.mep.NEB(..., method='improvedtangent')``.
CI-NEB uses ORCA energy-weighted spring constants; interior images step with FIRE.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import Hookean

from famex.constraints.constraints import HarmonicAngleASEConstraint, HarmonicBondASEConstraint
from famex.optimizers.messages import max_atomic_force
from famex.strategies.helpers import copy_labeled_frame, neb_method_name
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


def _is_additive_restraint(constraint: Any) -> bool:
    """Return True for additive potential restraints whose forces add ``-dE/dr``.

    Such restraints already contribute to ``true_forces`` during force
    evaluation; re-applying ``adjust_forces`` after NEB projection would
    double-count the restraint force and reintroduce tangential components.
    """
    if isinstance(constraint, (HarmonicBondASEConstraint, HarmonicAngleASEConstraint, Hookean)):
        return True
    return callable(getattr(constraint, "adjust_potential_energy", None))


def normalize_flat_tangent(tangent: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """Flatten ``tangent`` and return a unit vector, or the flat vector if ``norm <= eps``."""
    tangent_flat = np.asarray(tangent, dtype=float).ravel()
    norm = float(np.linalg.norm(tangent_flat))
    if norm > eps:
        return cast(np.ndarray, tangent_flat / norm)
    return tangent_flat


def energy_weighted_spring_constants(
    energies: Sequence[float],
    k_u: float,
    k_l: float | None = None,
) -> np.ndarray:
    """ORCA energy-weighted spring constants (length ``nimages - 1``)."""
    energies_arr = np.asarray(energies, dtype=float)
    n_springs = len(energies_arr) - 1
    if n_springs < 1:
        return np.array([], dtype=float)

    if k_l is None:
        k_l = 0.1 * k_u

    e_max = float(np.max(energies_arr))
    e_ref = float(max(energies_arr[0], energies_arr[-1]))
    denom = e_max - e_ref
    e_pair = np.maximum(energies_arr[:-1], energies_arr[1:])

    k_values = np.full(n_springs, float(k_l), dtype=float)
    if denom > 1e-12:
        above = e_pair > e_ref
        alpha = (e_max - e_pair[above]) / denom
        k_values[above] = (1.0 - alpha) * k_u + alpha * k_l
    return k_values


def improved_tangent(
    positions: Sequence[np.ndarray],
    energies: Sequence[float] | np.ndarray,
    i: int,
) -> np.ndarray:
    """Return normalized improved NEB tangent at interior image ``i`` (ASE)."""
    energies_arr = np.asarray(energies, dtype=float)
    spring1 = np.asarray(positions[i] - positions[i - 1], dtype=float).ravel()
    spring2 = np.asarray(positions[i + 1] - positions[i], dtype=float).ravel()

    e_im1, e_i, e_ip1 = energies_arr[i - 1], energies_arr[i], energies_arr[i + 1]

    if e_ip1 > e_i > e_im1:
        tangent = spring2.copy()
    elif e_ip1 < e_i < e_im1:
        tangent = spring1.copy()
    else:
        deltavmax = max(abs(e_ip1 - e_i), abs(e_im1 - e_i))
        deltavmin = min(abs(e_ip1 - e_i), abs(e_im1 - e_i))
        if e_ip1 > e_im1:
            tangent = spring2 * deltavmax + spring1 * deltavmin
        else:
            tangent = spring2 * deltavmin + spring1 * deltavmax

    norm = np.linalg.norm(tangent)
    if norm < 1e-12:
        return np.zeros_like(tangent)
    return cast(np.ndarray, tangent / norm)


def compute_neb_forces(
    positions: Sequence[np.ndarray],
    energies: Sequence[float],
    true_forces: Sequence[np.ndarray],
    k: float | Sequence[float] | np.ndarray,
    climb: bool = False,
) -> tuple[list[np.ndarray], int | None]:
    """Improved-tangent NEB forces; endpoints are zero (fixed).

    Matches ASE ``NEB(..., method='improvedtangent').get_forces()`` for the
    interior images. ``k`` is a scalar or one value per spring.
    """
    nimages = len(positions)
    if nimages < 3:
        msg = "NEB requires at least 3 images"
        raise ValueError(msg)

    energies_arr = np.asarray(energies, dtype=float)

    if isinstance(k, (float, int)):
        k_arr = np.full(nimages - 1, float(k), dtype=float)
    else:
        k_arr = np.asarray(k, dtype=float).reshape(-1)
        if len(k_arr) != nimages - 1:
            msg = f"Expected {nimages - 1} spring constants, got {len(k_arr)}"
            raise ValueError(msg)

    pos_arr = np.asarray(positions, dtype=float)
    spring_lengths = np.linalg.norm(
        (pos_arr[1:] - pos_arr[:-1]).reshape(nimages - 1, -1),
        axis=1,
    )

    climbing_image: int | None = None
    if climb:
        climbing_image = 1 + int(np.argmax(energies_arr[1:-1]))

    neb_forces: list[np.ndarray] = [
        np.zeros_like(np.asarray(true_forces[0], dtype=float)),
    ]

    for i in range(1, nimages - 1):
        force = np.asarray(true_forces[i], dtype=float)
        force_flat = force.ravel()
        tangent = improved_tangent(positions, energies_arr, i)
        tangential_force = float(np.vdot(force_flat, tangent))

        if climb and i == climbing_image:
            updated = force_flat - 2.0 * tangential_force * tangent
        else:
            updated = force_flat - tangential_force * tangent
            spring_force_mag = k_arr[i] * spring_lengths[i] - k_arr[i - 1] * spring_lengths[i - 1]
            updated = updated + spring_force_mag * tangent

        neb_forces.append(np.asarray(updated, dtype=float).reshape(force.shape))

    neb_forces.append(np.zeros_like(np.asarray(true_forces[-1], dtype=float)))
    return neb_forces, climbing_image


class _FIREBandStepper:
    """FIRE on concatenated interior-image coordinates (ASE FIRE defaults)."""

    def __init__(
        self,
        *,
        dt: float = 0.1,
        maxstep: float = 0.2,
        dtmax: float = 1.0,
        nmin: int = 5,
        finc: float = 1.1,
        fdec: float = 0.5,
        astart: float = 0.1,
        fa: float = 0.99,
    ) -> None:
        self.dt = dt
        self.maxstep = maxstep
        self.dtmax = dtmax
        self.nmin = nmin
        self.finc = finc
        self.fdec = fdec
        self.astart = astart
        self.fa = fa
        self.a = astart
        self.nsteps = 0
        self.v: np.ndarray | None = None

    def step(self, positions: np.ndarray, forces: np.ndarray) -> np.ndarray:
        f = np.asarray(forces, dtype=float).reshape(-1, 3)
        r = np.asarray(positions, dtype=float).reshape(-1, 3)

        if self.v is None:
            self.v = np.zeros_like(f)
        else:
            vf = float(np.vdot(f, self.v))
            if vf > 0.0:
                v_norm = np.sqrt(float(np.vdot(self.v, self.v)))
                f_norm = np.sqrt(float(np.vdot(f, f)))
                if f_norm > 1e-16 and v_norm > 1e-16:
                    self.v = (1.0 - self.a) * self.v + self.a * f / f_norm * v_norm
                if self.nsteps > self.nmin:
                    self.dt = min(self.dt * self.finc, self.dtmax)
                    self.a *= self.fa
                self.nsteps += 1
            else:
                self.v[:] = 0.0
                self.a = self.astart
                self.dt *= self.fdec
                self.nsteps = 0

        self.v = self.v + self.dt * f
        dr = self.dt * self.v
        # Cap so the largest single-atom displacement is maxstep (not the
        # Euclidean norm of the whole band, which shrinks steps as N grows).
        max_atom = float(np.max(np.linalg.norm(dr, axis=1)))
        if max_atom > self.maxstep:
            dr = self.maxstep * dr / max_atom
        return (r + dr).ravel()


def run_interior_fire_relaxation(
    fire: _FIREBandStepper,
    *,
    fmax: float,
    max_steps: int,
    interior_forces: Callable[[], Sequence[np.ndarray]],
    interior_positions_flat: Callable[[], np.ndarray],
    apply_interior_positions_flat: Callable[[np.ndarray], None],
    on_iteration: Callable[[int], None] | None = None,
    on_converged: Callable[[int, float], None] | None = None,
) -> bool:
    """FIRE relaxation of band interior images until force convergence."""
    converged = False
    took_step = False
    for step in range(max_steps):
        forces = list(interior_forces())
        if not forces:
            return False

        max_force = max(max_atomic_force(force) for force in forces)
        if max_force < fmax:
            converged = True
            if on_converged is not None:
                on_converged(step, max_force)
            return True

        flat_forces = np.concatenate([np.asarray(force, dtype=float).ravel() for force in forces])
        new_flat_pos = fire.step(interior_positions_flat(), flat_forces)
        apply_interior_positions_flat(new_flat_pos)
        took_step = True
        if on_iteration is not None:
            on_iteration(step + 1)

    if took_step:
        forces = list(interior_forces())
        if forces:
            max_force = max(max_atomic_force(force) for force in forces)
            if max_force < fmax:
                converged = True
                if on_converged is not None:
                    on_converged(max_steps, max_force)

    return converged


class NEBOptimizer:
    """NEB / CI-NEB with ASE improved-tangent forces and FIRE steps."""

    def __init__(
        self,
        images: Sequence[Atoms],
        spring_constant: float = 5.0,
        climb: bool = False,
        fmax: float = 0.05,
        steps: int = 1000,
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
            else 0.1 * self.spring_constant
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
            dt=float(kwargs.pop("dt", 0.1)),
            maxstep=float(kwargs.pop("maxstep", 0.2)),
            dtmax=float(kwargs.pop("dtmax", 1.0)),
            nmin=int(kwargs.pop("Nmin", 5)),
            finc=float(kwargs.pop("finc", 1.1)),
            fdec=float(kwargs.pop("fdec", 0.5)),
            astart=float(kwargs.pop("astart", 0.1)),
            fa=float(kwargs.pop("fa", 0.99)),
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
        neb_forces, climbing_image = compute_neb_forces(
            positions,
            energies,
            true_forces,
            k=self.get_spring_constants(energies),
            climb=self.climb,
        )
        for i in range(1, len(self.images) - 1):
            img = self.images[i]
            for constraint in img.constraints:
                if _is_additive_restraint(constraint):
                    continue
                adjust_forces = getattr(constraint, "adjust_forces", None)
                if callable(adjust_forces):
                    adjust_forces(img, neb_forces[i])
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

"""Pure-NumPy improved-tangent NEB forces and FIRE band stepper.

Shared by :mod:`famex.interpolation.strategies` (IDPP) and
:mod:`famex.strategies.neb_optimizer` (NEB / CI-NEB) without pulling heavy
strategy or potential modules into coordinate interpolation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np

from famex.optimizers.constants import NEB_LOWER_SPRING_RATIO, max_atomic_force

FIRE_BAND_DEFAULTS: dict[str, float | int] = {
    "dt": 0.1,
    "maxstep": 0.2,
    "dtmax": 1.0,
    "nmin": 5,
    "finc": 1.1,
    "fdec": 0.5,
    "astart": 0.1,
    "fa": 0.99,
}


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
        k_l = NEB_LOWER_SPRING_RATIO * k_u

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
    tangent_projector: Callable[[int, np.ndarray], np.ndarray] | None = None,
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
        if tangent_projector is not None:
            tangent = tangent_projector(i, tangent)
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
        ndim: int = 3,
        dt: float = float(FIRE_BAND_DEFAULTS["dt"]),
        maxstep: float = float(FIRE_BAND_DEFAULTS["maxstep"]),
        dtmax: float = float(FIRE_BAND_DEFAULTS["dtmax"]),
        nmin: int = int(FIRE_BAND_DEFAULTS["nmin"]),
        finc: float = float(FIRE_BAND_DEFAULTS["finc"]),
        fdec: float = float(FIRE_BAND_DEFAULTS["fdec"]),
        astart: float = float(FIRE_BAND_DEFAULTS["astart"]),
        fa: float = float(FIRE_BAND_DEFAULTS["fa"]),
    ) -> None:
        if ndim < 1:
            raise ValueError(f"ndim must be >= 1, got {ndim}")
        self.ndim = int(ndim)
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
        f = np.asarray(forces, dtype=float).reshape(-1, self.ndim)
        r = np.asarray(positions, dtype=float).reshape(-1, self.ndim)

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
        max_atom = float(np.max(np.linalg.norm(dr, axis=1))) if dr.size > 0 else 0.0
        if max_atom > self.maxstep:
            dr = self.maxstep * dr / max_atom
        return np.asarray((r + dr).ravel(), dtype=np.float64)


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
    took_step = False
    for step in range(max_steps):
        forces = list(interior_forces())
        if not forces:
            return False

        flat_forces = np.concatenate([np.asarray(force, dtype=float).ravel() for force in forces])
        if not np.all(np.isfinite(flat_forces)):
            raise RuntimeError("Non-finite forces encountered during band FIRE relaxation")

        max_force = max(max_atomic_force(force) for force in forces)
        if max_force < fmax:
            if on_converged is not None:
                on_converged(step, max_force)
            return True

        new_flat_pos = fire.step(interior_positions_flat(), flat_forces)
        apply_interior_positions_flat(new_flat_pos)
        took_step = True
        if on_iteration is not None:
            on_iteration(step + 1)

    if took_step:
        forces = list(interior_forces())
        if forces:
            flat_forces = np.concatenate(
                [np.asarray(force, dtype=float).ravel() for force in forces]
            )
            if not np.all(np.isfinite(flat_forces)):
                raise RuntimeError("Non-finite forces encountered during band FIRE relaxation")
            max_force = max(max_atomic_force(force) for force in forces)
            if max_force < fmax:
                if on_converged is not None:
                    on_converged(max_steps, max_force)
                return True

    return False

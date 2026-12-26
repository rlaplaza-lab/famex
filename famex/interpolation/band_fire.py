"""Pure-NumPy improved-tangent NEB forces and FIRE band stepper.

Shared by :mod:`famex.interpolation.strategies` (IDPP) and
:mod:`famex.strategies.neb_optimizer` (NEB / CI-NEB) without pulling heavy
strategy or potential modules into coordinate interpolation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from famex.constraints.constraints import CONSTRAINT_TANGENT_NORM_FLOOR
from famex.optimizers.constants import NEB_LOWER_SPRING_RATIO, ZERO_NORM_TOL, max_atomic_force
from famex.utils.validation import (
    require_int_at_least,
    require_non_negative_float,
    require_positive_float,
)

_TANGENT_ZERO_NORM_TOL = 1e-30
_FIRE_NORM_FLOOR = 1e-16

FIRE_BAND_DEFAULTS: dict[str, float | int] = {
    "dt": 0.1,
    "maxstep": 0.2,
    "dtmax": 1.0,
    "dtmin": 1e-4,
    "nmin": 5,
    "finc": 1.1,
    "fdec": 0.5,
    "astart": 0.1,
    "fa": 0.99,
}


def resolve_neb_spring_bounds(
    k_u: float,
    k_l: float | None = None,
    *,
    upper_name: str = "k_u",
    lower_name: str = "k_l",
) -> tuple[float, float]:
    """Validate and return ``(k_u, k_l)`` for energy-weighted NEB springs."""
    upper = require_non_negative_float(upper_name, k_u)
    lower = (
        NEB_LOWER_SPRING_RATIO * upper
        if k_l is None
        else require_non_negative_float(lower_name, k_l)
    )
    if lower > upper:
        raise ValueError(
            f"Lower spring constant {lower_name}={lower!r} must not exceed {upper_name}={upper!r}"
        )
    return upper, lower


def normalize_flat_tangent(
    tangent: np.ndarray, *, eps: float = CONSTRAINT_TANGENT_NORM_FLOOR
) -> np.ndarray:
    """Flatten ``tangent`` and return a unit vector, or zeros if ``norm <= eps``."""
    tangent_flat = np.asarray(tangent, dtype=float).ravel()
    norm = float(np.linalg.norm(tangent_flat))
    if norm > eps:
        return cast(np.ndarray, tangent_flat / norm)
    return np.zeros_like(tangent_flat)


def flatten_band_positions(positions: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate interior image coordinate arrays into a 1D float vector."""
    if not positions:
        return np.empty(0, dtype=np.float64)
    return np.concatenate([np.asarray(pos, dtype=np.float64).ravel() for pos in positions])


def unflatten_band_positions(
    flat: np.ndarray,
    n_images: int,
    shape: tuple[int, ...],
) -> list[np.ndarray]:
    """Split a flat 1D vector back into ``n_images`` arrays of ``shape``."""
    ncoords = int(np.prod(shape))
    arr = np.asarray(flat, dtype=np.float64).reshape(-1)
    expected = n_images * ncoords
    if arr.size != expected:
        raise ValueError(
            f"Expected {expected} coordinates for {n_images} images of shape {shape}, got {arr.size}"
        )
    return [arr[idx * ncoords : (idx + 1) * ncoords].reshape(shape) for idx in range(n_images)]


def _as_finite_energies(energies: Sequence[float] | np.ndarray) -> np.ndarray:
    energies_arr = np.asarray(energies, dtype=float)
    if not np.all(np.isfinite(energies_arr)):
        raise ValueError("NEB energies must be finite")
    return energies_arr


def energy_weighted_spring_constants(
    energies: Sequence[float],
    k_u: float,
    k_l: float | None = None,
) -> np.ndarray:
    """ORCA energy-weighted spring constants (length ``nimages - 1``).

    Follows ORCA (Ásgeirsson et al., JCTC 2021): ``k_u`` is applied at the
    barrier top and ``k_l`` in low-energy / flat regions to concentrate images
    around the transition state.
    """
    energies_arr = _as_finite_energies(energies)
    n_springs = len(energies_arr) - 1
    if n_springs < 1:
        return np.array([], dtype=float)

    k_u, k_l = resolve_neb_spring_bounds(k_u, k_l)

    e_max = float(np.max(energies_arr))
    e_ref = float(max(energies_arr[0], energies_arr[-1]))
    denom = e_max - e_ref
    e_pair = np.maximum(energies_arr[:-1], energies_arr[1:])

    k_values = np.full(n_springs, float(k_l), dtype=float)
    if denom > ZERO_NORM_TOL:
        above = e_pair > e_ref
        alpha = (e_max - e_pair[above]) / denom
        k_values[above] = (1.0 - alpha) * k_u + alpha * k_l
    return k_values


def _tangent_from_springs(
    spring1: np.ndarray,
    spring2: np.ndarray,
    e_im1: float,
    e_i: float,
    e_ip1: float,
) -> np.ndarray:
    """Compute normalized improved NEB tangent from adjacent spring displacement vectors."""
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

    norm = float(np.linalg.norm(tangent))
    if norm < _TANGENT_ZERO_NORM_TOL:
        chord = spring1 + spring2
        chord_norm = float(np.linalg.norm(chord))
        if chord_norm < ZERO_NORM_TOL:
            return np.zeros_like(tangent)
        return cast(np.ndarray, chord / chord_norm)
    return cast(np.ndarray, tangent / norm)


def improved_tangent(
    positions: Sequence[np.ndarray],
    energies: Sequence[float] | np.ndarray,
    i: int,
) -> np.ndarray:
    """Return normalized improved NEB tangent at interior image ``i`` (ASE)."""
    energies_arr = _as_finite_energies(energies)
    nimages = len(positions)
    if len(energies_arr) != nimages:
        raise ValueError(f"Expected {nimages} energies to match positions, got {len(energies_arr)}")
    if i <= 0 or i >= nimages - 1:
        raise IndexError(f"Interior image index i must satisfy 1 <= i <= {nimages - 2}, got {i}")
    spring1 = np.asarray(positions[i] - positions[i - 1], dtype=float).ravel()
    spring2 = np.asarray(positions[i + 1] - positions[i], dtype=float).ravel()
    return _tangent_from_springs(
        spring1,
        spring2,
        float(energies_arr[i - 1]),
        float(energies_arr[i]),
        float(energies_arr[i + 1]),
    )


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
        raise ValueError("NEB requires at least 3 images")

    energies_arr = _as_finite_energies(energies)
    if len(energies_arr) != nimages:
        raise ValueError(f"Expected {nimages} energies, got {len(energies_arr)}")
    if len(true_forces) != nimages:
        raise ValueError(f"Expected {nimages} force arrays, got {len(true_forces)}")

    if np.ndim(k) == 0:
        k_arr = np.full(nimages - 1, float(np.asarray(k, dtype=float).item()), dtype=float)
    else:
        k_arr = np.asarray(k, dtype=float).reshape(-1)
        if len(k_arr) != nimages - 1:
            raise ValueError(f"Expected {nimages - 1} spring constants, got {len(k_arr)}")

    pos_arr = np.asarray(positions, dtype=float)
    diffs = (pos_arr[1:] - pos_arr[:-1]).reshape(nimages - 1, -1)
    spring_lengths = np.linalg.norm(diffs, axis=1)

    climbing_image: int | None = None
    if climb:
        climbing_image = 1 + int(np.argmax(energies_arr[1:-1]))

    neb_forces: list[np.ndarray] = [
        np.zeros_like(np.asarray(true_forces[0], dtype=float)),
    ]

    for i in range(1, nimages - 1):
        force = np.asarray(true_forces[i], dtype=float)
        force_flat = force.ravel()
        tangent = _tangent_from_springs(
            diffs[i - 1],
            diffs[i],
            float(energies_arr[i - 1]),
            float(energies_arr[i]),
            float(energies_arr[i + 1]),
        )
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
        dtmin: float = float(FIRE_BAND_DEFAULTS["dtmin"]),
        nmin: int = int(FIRE_BAND_DEFAULTS["nmin"]),
        finc: float = float(FIRE_BAND_DEFAULTS["finc"]),
        fdec: float = float(FIRE_BAND_DEFAULTS["fdec"]),
        astart: float = float(FIRE_BAND_DEFAULTS["astart"]),
        fa: float = float(FIRE_BAND_DEFAULTS["fa"]),
    ) -> None:
        if isinstance(ndim, bool) or not isinstance(ndim, (int, np.integer)) or int(ndim) < 1:
            raise ValueError(f"ndim must be >= 1, got {ndim!r}")
        self.ndim = int(ndim)
        self.dt = require_positive_float("dt", dt)
        self.maxstep = require_positive_float("maxstep", maxstep)
        self.dtmax = require_positive_float("dtmax", dtmax)
        if self.dt > self.dtmax:
            raise ValueError(f"dt ({self.dt}) must not exceed dtmax ({self.dtmax})")
        self.dtmin = min(require_positive_float("dtmin", dtmin), self.dt)
        self.nmin = require_int_at_least("nmin", nmin, 0)
        self.finc = require_positive_float("finc", finc)
        self.fdec = require_positive_float("fdec", fdec)
        if self.fdec > 1.0 or self.finc < 1.0:
            raise ValueError(
                f"FIRE step factors must satisfy fdec <= 1 <= finc, got fdec={self.fdec}, finc={self.finc}"
            )
        self.astart = require_non_negative_float("astart", astart)
        self.fa = require_non_negative_float("fa", fa)
        if self.astart > 1.0 or self.fa > 1.0:
            raise ValueError(
                f"FIRE mixing parameters must satisfy <= 1.0, got astart={self.astart}, fa={self.fa}"
            )
        self.a = self.astart
        self.nsteps = 0
        self.v: np.ndarray | None = None

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any], *, ndim: int = 3) -> _FIREBandStepper:
        """Pop FIRE keyword arguments from ``kwargs`` and construct a stepper."""
        has_upper = "Nmin" in kwargs
        has_lower = "nmin" in kwargs
        if has_upper and has_lower:
            upper_val = kwargs.pop("Nmin")
            lower_val = kwargs.pop("nmin")
            if upper_val != lower_val:
                raise ValueError(
                    f"Conflicting FIRE arguments: Nmin={upper_val!r} and nmin={lower_val!r}"
                )
            nmin_val = upper_val
        elif has_upper:
            nmin_val = kwargs.pop("Nmin")
        else:
            nmin_val = kwargs.pop("nmin", FIRE_BAND_DEFAULTS["nmin"])
        return cls(
            ndim=ndim,
            dt=kwargs.pop("dt", FIRE_BAND_DEFAULTS["dt"]),
            maxstep=kwargs.pop("maxstep", FIRE_BAND_DEFAULTS["maxstep"]),
            dtmax=kwargs.pop("dtmax", FIRE_BAND_DEFAULTS["dtmax"]),
            dtmin=kwargs.pop("dtmin", FIRE_BAND_DEFAULTS["dtmin"]),
            nmin=nmin_val,
            finc=kwargs.pop("finc", FIRE_BAND_DEFAULTS["finc"]),
            fdec=kwargs.pop("fdec", FIRE_BAND_DEFAULTS["fdec"]),
            astart=kwargs.pop("astart", FIRE_BAND_DEFAULTS["astart"]),
            fa=kwargs.pop("fa", FIRE_BAND_DEFAULTS["fa"]),
        )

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
                if f_norm > _FIRE_NORM_FLOOR and v_norm > _FIRE_NORM_FLOOR:
                    self.v = (1.0 - self.a) * self.v + self.a * f / f_norm * v_norm
                if self.nsteps > self.nmin:
                    self.dt = min(self.dt * self.finc, self.dtmax)
                    self.a *= self.fa
                self.nsteps += 1
            else:
                self.v[:] = 0.0
                self.a = self.astart
                self.dt = max(self.dt * self.fdec, self.dtmin)
                self.nsteps = 0

        self.v = self.v + self.dt * f
        dr = self.dt * self.v
        # Cap so the largest single-atom displacement is maxstep (not the
        # Euclidean norm of the whole band, which shrinks steps as N grows).
        max_atom = float(np.max(np.linalg.norm(dr, axis=1))) if dr.size > 0 else 0.0
        if max_atom > self.maxstep:
            scale = self.maxstep / max_atom
            dr = dr * scale
            self.v = self.v * scale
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

    def _evaluate_forces() -> tuple[np.ndarray, float] | None:
        forces = list(interior_forces())
        if not forces:
            return None
        flat_forces = np.concatenate([np.asarray(force, dtype=float).ravel() for force in forces])
        if not np.all(np.isfinite(flat_forces)):
            raise RuntimeError("Non-finite forces encountered during band FIRE relaxation")
        max_force = max(max_atomic_force(force) for force in forces)
        return flat_forces, max_force

    took_step = False
    for step in range(max_steps):
        evaluated = _evaluate_forces()
        if evaluated is None:
            return False
        flat_forces, max_force = evaluated
        if max_force < fmax:
            if on_converged is not None:
                on_converged(step, max_force)
            return True

        new_flat_pos = fire.step(interior_positions_flat(), flat_forces)
        apply_interior_positions_flat(new_flat_pos)
        took_step = True
        if on_iteration is not None:
            on_iteration(step + 1)

    if took_step or max_steps <= 0:
        evaluated = _evaluate_forces()
        if evaluated is not None:
            _, max_force = evaluated
            if max_force < fmax:
                if on_converged is not None:
                    on_converged(max(max_steps, 0), max_force)
                return True

    return False

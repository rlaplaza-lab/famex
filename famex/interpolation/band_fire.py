"""Pure-NumPy improved-tangent NEB forces and FIRE band stepper.

Shared by :mod:`famex.interpolation.strategies` (IDPP) and
:mod:`famex.strategies.neb_optimizer` (NEB / CI-NEB) without pulling heavy
strategy or potential modules into coordinate interpolation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np

from famex.optimizers.batched_opt import run_batched_fire, validate_fire_params
from famex.optimizers.constants import (
    CONSTRAINT_TANGENT_NORM_FLOOR,
    FIRE_DEFAULTS,
    NEB_LOWER_SPRING_RATIO,
)
from famex.utils.validation import ZERO_NORM_TOL, require_int_at_least, require_non_negative_float

_TANGENT_ZERO_NORM_TOL = 1e-30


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
        k_val = require_non_negative_float("k", float(np.asarray(k, dtype=float).item()))
        k_arr = np.full(nimages - 1, k_val, dtype=float)
    else:
        k_arr = np.asarray(k, dtype=float).reshape(-1)
        if len(k_arr) != nimages - 1:
            raise ValueError(f"Expected {nimages - 1} spring constants, got {len(k_arr)}")
        if not np.all(np.isfinite(k_arr)) or np.any(k_arr < 0.0):
            raise ValueError("NEB spring constants k must be finite and non-negative")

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


def prepare_band_fire_params(
    kwargs: dict[str, Any] | None = None,
    *,
    ndim: int = 3,
) -> dict[str, Any]:
    """Pop and validate FIRE keyword arguments for :func:`run_interior_fire_relaxation`."""
    resolved_ndim = require_int_at_least("ndim", ndim, 1)
    src = {} if kwargs is None else kwargs
    dt, max_step, dtmax, dtmin, nmin, finc, fdec, astart, fa = validate_fire_params(
        dt=src.pop("dt", FIRE_DEFAULTS["dt"]),
        max_step=src.pop("maxstep", FIRE_DEFAULTS["maxstep"]),
        dtmax=src.pop("dtmax", FIRE_DEFAULTS["dtmax"]),
        dtmin=src.pop("dtmin", FIRE_DEFAULTS["dtmin"]),
        nmin=src.pop("nmin", FIRE_DEFAULTS["nmin"]),
        finc=src.pop("finc", FIRE_DEFAULTS["finc"]),
        fdec=src.pop("fdec", FIRE_DEFAULTS["fdec"]),
        astart=src.pop("astart", FIRE_DEFAULTS["astart"]),
        fa=src.pop("fa", FIRE_DEFAULTS["fa"]),
    )
    return {
        "atom_ndim": resolved_ndim,
        "dt": dt,
        "max_step": max_step,
        "dtmax": dtmax,
        "dtmin": dtmin,
        "nmin": nmin,
        "finc": finc,
        "fdec": fdec,
        "astart": astart,
        "fa": fa,
    }


def run_interior_fire_relaxation(
    *,
    fmax: float,
    max_steps: int,
    interior_forces: Callable[[], Sequence[np.ndarray]],
    interior_positions: Callable[[], Sequence[np.ndarray]],
    apply_interior_positions: Callable[[list[np.ndarray]], None],
    fire_params: Mapping[str, Any] | None = None,
    on_iteration: Callable[[int], None] | None = None,
    on_converged: Callable[[int, float], None] | None = None,
) -> bool:
    """FIRE relaxation of band interior images until force convergence."""
    init_list = [np.asarray(pos, dtype=np.float64) for pos in interior_positions()]
    if not init_list:
        return False
    init_arr = np.stack(init_list, axis=0)
    orig_shape = init_arr.shape
    params = (
        dict(fire_params)
        if fire_params is not None
        else prepare_band_fire_params(ndim=orig_shape[-1] if init_arr.ndim >= 2 else 1)
    )
    empty_forces = False

    def _eval(
        _active: np.ndarray, _x_active: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal empty_forces
        forces = [np.asarray(f, dtype=np.float64) for f in interior_forces()]
        if not forces:
            empty_forces = True
            return np.zeros(1), np.zeros((1, init_arr.size)), np.zeros(1, dtype=bool)
        f_flat = np.stack(forces, axis=0).reshape(1, -1)
        if not np.all(np.isfinite(f_flat)):
            raise RuntimeError("Non-finite forces encountered during band FIRE relaxation")
        return np.zeros(1, dtype=np.float64), f_flat, np.ones(1, dtype=bool)

    def _retract(_traj_idx: int, x_row: np.ndarray, _v_row: np.ndarray) -> None:
        apply_interior_positions([frame.copy() for frame in x_row.reshape(orig_shape)])
        updated = [np.asarray(pos, dtype=np.float64) for pos in interior_positions()]
        if updated:
            x_row[:] = np.stack(updated, axis=0).ravel()

    res = run_batched_fire(
        [init_arr],
        _eval,
        fmax=fmax,
        max_steps=max_steps,
        retract_fn=_retract,
        on_step=on_iteration,
        max_step_retries=0,
        **params,
    )
    if empty_forces or not bool(res.converged[0]):
        return False
    if on_converged is not None:
        on_converged(int(res.steps[0]), float(res.max_forces[0]))
    return True

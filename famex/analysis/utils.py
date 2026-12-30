"""Shared utilities and Hessian validation for the analysis subpackage."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.physics_constants import (
    DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
    DEFAULT_HESSIAN_SYMMETRY_TOLERANCE,
    DEFAULT_SOFT_CONSTRAINT_FD_DELTA,
    HIGH_FORCE_NOISE_THRESHOLD,
    HIGH_NOISE_THRESHOLD,
    RICHARDSON_DELTA_RTOL,
)
from famex.constraints import SOFT_CONSTRAINT_TYPES
from famex.utils.hessian_ops import (
    MAX_CONDITION_NUMBER,
    condition_number_and_vibrational_eigenvalues,
    max_hessian_asymmetry,
    symmetrize_hessian,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_non_negative_float,
    require_positive_float,
    require_positive_int,
    validate_unique_index_list,
)

logger = get_famex_logger(__name__)

COORD_NAMES = ("x", "y", "z")


class CalculatorProtocol(Protocol):
    """Protocol for ASE-compatible calculators providing forces and energy."""

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray: ...

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> float: ...


@runtime_checkable
class CopyableCalculator(CalculatorProtocol, Protocol):
    """Calculator that can produce an independent instance for parallel FD."""

    def copy(self) -> CalculatorProtocol: ...


def atom_indices_to_dofs(indices: Sequence[int]) -> NDArray[np.intp]:
    """Expand atom indices ``[i, ...]`` to Cartesian DOF indices ``[3i, 3i+1, 3i+2, ...]``."""
    return np.asarray([3 * int(i) + c for i in indices for c in range(3)], dtype=np.intp)


def embed_sub_hessian(
    sub_hessian: np.ndarray,
    indices: Sequence[int],
    n_atoms: int,
) -> NDArray[np.float64]:
    """Embed a ``(3k, 3k)`` partial Hessian into a zero ``(3N, 3N)`` full Hessian matrix."""
    full_dim = 3 * n_atoms
    full_h = np.zeros((full_dim, full_dim), dtype=np.float64)
    active_dofs = atom_indices_to_dofs(indices)
    full_h[np.ix_(active_dofs, active_dofs)] = sub_hessian
    return full_h


def unconstrained_atoms_copy(
    atoms: Atoms,
    *,
    positions: np.ndarray | None = None,
    calc: Any | None = None,
) -> Atoms:
    """Return a constraint-free copy of ``atoms`` with optional positions and calculator."""
    out = cast(Atoms, atoms.copy())
    out.set_constraint()
    if positions is not None:
        out.positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if calc is not None:
        out.calc = calc
    return out


def displaced_atoms(atoms: Atoms, atom_index: int, direction: int, displacement: float) -> Atoms:
    out = unconstrained_atoms_copy(atoms)
    out.positions[atom_index, direction] += displacement
    return out


def validate_indices(atoms: Atoms, indices: list[int] | None) -> list[int]:
    if indices is None:
        return list(range(len(atoms)))
    if not isinstance(indices, list):
        raise ValueError("indices must be a non-empty list")
    return validate_unique_index_list(indices, len(atoms), name="indices")


def validate_adaptive_delta_params(
    delta_range: tuple[float, float],
    target_noise: float,
    max_iterations: int,
) -> tuple[float, float]:
    """Validate adaptive-delta search settings and return ``(min_delta, max_delta)``.

    Richardson extrapolation pairs ``fine_delta`` with ``coarse_delta = 2 * fine_delta``
    inside ``delta_range``, so ``max_delta`` must exceed ``2 * min_delta``.
    """
    if not isinstance(delta_range, (tuple, list)) or len(delta_range) != 2:
        raise ValueError(f"Invalid delta_range: expected 2-element sequence, got {delta_range!r}")
    min_delta, max_delta = delta_range
    try:
        lo = require_positive_float("min_delta", min_delta)
        hi = require_positive_float("max_delta", max_delta)
    except ValueError as exc:
        raise ValueError(
            f"Invalid delta_range: require 0 < 2 * min_delta < max_delta, got ({min_delta}, {max_delta})"
        ) from exc
    if hi <= 2.0 * lo * (1.0 + RICHARDSON_DELTA_RTOL):
        raise ValueError(
            "Invalid delta_range: Richardson pairing requires 0 < 2 * min_delta < max_delta "
            f"(coarse_delta = 2 * fine_delta <= max_delta), got ({min_delta}, {max_delta})"
        )
    require_positive_int("max_iterations", max_iterations)
    require_non_negative_float("target_noise", target_noise)
    return lo, hi


def evaluate_batch_forces(
    atoms_list: Sequence[Atoms],
    calculator: Any,
    *,
    chunk_size: int = DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
) -> list[NDArray[np.float64]]:
    """Evaluate forces for ``atoms_list`` in chunks via ``calculator.calculate_batch``."""
    chunk = require_positive_int("chunk_size", chunk_size)
    items = list(atoms_list)
    if not items:
        return []
    raw_results: list[Any] = []
    for start in range(0, len(items), chunk):
        raw_results.extend(
            calculator.calculate_batch(items[start : start + chunk], properties=["forces"])
        )
    if len(raw_results) != len(items):
        raise RuntimeError(
            f"Batch evaluation returned {len(raw_results)} results, expected {len(items)}"
        )
    forces_list: list[NDArray[np.float64]] = []
    for idx, entry in enumerate(raw_results):
        raw_forces = entry.get("forces") if isinstance(entry, dict) else None
        if raw_forces is None:
            raise RuntimeError(f"Missing forces in batch result {idx}")
        arr = np.asarray(raw_forces, dtype=np.float64)
        expected_shape = (len(items[idx]), 3)
        if arr.shape != expected_shape:
            raise RuntimeError(
                f"Batch result {idx} forces shape {arr.shape} != expected {expected_shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Calculator returned non-finite forces in batch result {idx}")
        forces_list.append(arr)
    return forces_list


_GET_PROPERTY_RAISE = object()


def _resolve_calculator_property_getter(
    calculator: Any,
    property_name: str,
) -> tuple[Callable[..., Any], bool] | None:
    """Resolve the callable getter for ``property_name`` on ``calculator``."""
    implemented = getattr(calculator, "implemented_properties", None)
    if (
        isinstance(implemented, Iterable)
        and not isinstance(implemented, (str, bytes))
        and property_name in implemented
    ):
        get_prop = getattr(calculator, "get_property", None)
        if callable(get_prop):
            return get_prop, True

    for prefix in ("get_", "calculate_"):
        method = getattr(calculator, f"{prefix}{property_name}", None)
        if callable(method):
            return method, False

    return None


def get_calculator_property(
    calculator: Any,
    property_name: str,
    atoms: Atoms | None = None,
    default: Any = _GET_PROPERTY_RAISE,
) -> Any:
    resolved = _resolve_calculator_property_getter(calculator, property_name)
    if resolved is not None:
        getter, takes_property_name = resolved
        if takes_property_name:
            return getter(property_name, atoms) if atoms is not None else getter(property_name)
        return getter(atoms) if atoms is not None else getter()

    if default is not _GET_PROPERTY_RAISE:
        return default

    raise AttributeError(f"Calculator does not support property '{property_name}'")


def has_calculator_property(calculator: Any, property_name: str) -> bool:
    return _resolve_calculator_property_getter(calculator, property_name) is not None


def _soft_constraint_atom_indices(constraints: Sequence[Any], n_atoms: int) -> set[int]:
    touched: set[int] = set()
    for c in constraints:
        raw = np.asarray(c.get_indices(), dtype=int).ravel()
        norm = np.where(raw < 0, raw + n_atoms, raw)
        touched.update(int(v) for v in norm[(norm >= 0) & (norm < n_atoms)])
    return touched


def compute_soft_constraint_hessian(
    atoms: Atoms,
    delta: float = DEFAULT_SOFT_CONSTRAINT_FD_DELTA,
    *,
    indices: Sequence[int] | None = None,
    constraints: Sequence[Any] | None = None,
) -> np.ndarray | None:
    """Return finite-difference Hessian of soft spring constraints on ``atoms``, or ``None``."""
    step = require_positive_float("delta", delta)
    raw_constraints = atoms.constraints if constraints is None else constraints
    soft = [c for c in raw_constraints if isinstance(c, SOFT_CONSTRAINT_TYPES)]
    if not soft:
        return None

    base_pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    active_dofs = (
        np.arange(base_pos.size, dtype=np.intp)
        if indices is None
        else atom_indices_to_dofs(indices)
    )
    n_active = int(active_dofs.size)
    if n_active == 0:
        return np.zeros((0, 0), dtype=np.float64)

    touched_atoms = _soft_constraint_atom_indices(soft, len(atoms))
    probe = unconstrained_atoms_copy(atoms)
    probe_pos = probe.positions

    h_soft = np.zeros((n_active, n_active), dtype=np.float64)
    f_plus = np.empty_like(base_pos)
    f_minus = np.empty_like(base_pos)
    for col_idx, dof in enumerate(active_dofs):
        atom_idx, coord = divmod(int(dof), 3)
        if atom_idx not in touched_atoms:
            continue
        orig_val = float(base_pos[atom_idx, coord])
        for sign, buf in ((1.0, f_plus), (-1.0, f_minus)):
            probe_pos[atom_idx, coord] = orig_val + sign * step
            buf.fill(0.0)
            for constraint in soft:
                constraint.adjust_forces(probe, buf)
        probe_pos[atom_idx, coord] = orig_val
        col_full = -(f_plus - f_minus).ravel() / (2.0 * step)
        h_soft[:, col_idx] = col_full[active_dofs]

    return symmetrize_hessian(h_soft)


def assemble_hessian_with_soft_constraints(
    atoms: Atoms,
    hessian: np.ndarray,
    *,
    indices: Sequence[int] | None = None,
    constraints: Sequence[Any] | None = None,
) -> np.ndarray:
    """Add soft-constraint Hessian contributions (if any) and symmetrize the result."""
    base = np.asarray(hessian, dtype=np.float64)
    soft_h = compute_soft_constraint_hessian(
        atoms,
        indices=indices,
        constraints=constraints,
    )
    combined = base + soft_h if soft_h is not None else base
    return symmetrize_hessian(combined)


def validate_hessian(
    hessian: np.ndarray,
    tolerance_symmetry: float = DEFAULT_HESSIAN_SYMMETRY_TOLERANCE,
    max_condition_number: float = MAX_CONDITION_NUMBER,
    warn_on_issues: bool = True,
    estimated_noise: float | None = None,
    force_noise_estimate: float | None = None,
    positions: np.ndarray | None = None,
    masses: np.ndarray | None = None,
    *,
    null_basis: np.ndarray | None = None,
    pre_symmetrization_asymmetry: float | None = None,
    check_conditioning: bool = True,
) -> dict[str, bool | float | tuple[int, ...]]:
    """Validate a Hessian matrix and optionally log warnings for detected issues.

    Returns
    -------
    dict[str, bool | float | tuple[int, ...]]
        Validation summary containing the 8 guaranteed keys:

        - ``is_valid``: ``True`` iff shape is 2-D square, finite, symmetric, and well-conditioned.
        - ``is_symmetric``: ``True`` iff ``max_asymmetry <= tolerance_symmetry``.
        - ``is_well_conditioned``: ``True`` iff ``condition_number <= max_condition_number``
          (or ``check_conditioning=False``).
        - ``has_nan``: ``True`` iff any entry is NaN.
        - ``has_inf``: ``True`` iff any entry is ±Inf.
        - ``condition_number``: vibrational (or full) eigenvalue condition number.
        - ``max_asymmetry``: ``max(|H - H.T|)`` (or ``pre_symmetrization_asymmetry`` if provided).
        - ``shape``: tuple shape of the input array.

        Plus optional keys ``estimated_noise`` and ``force_noise_estimate`` when supplied.
    """
    if (positions is None) != (masses is None):
        raise ValueError("positions and masses must be provided together or omitted together")

    def _warn(msg: str, *args: Any) -> None:
        if warn_on_issues:
            logger.warning(msg, *args)

    hessian_arr = np.asarray(hessian)
    results: dict[str, bool | float | tuple[int, ...]] = {
        "is_valid": True,
        "is_symmetric": True,
        "is_well_conditioned": False,
        "has_nan": False,
        "has_inf": False,
        "condition_number": 0.0,
        "max_asymmetry": 0.0,
        "shape": hessian_arr.shape,
    }
    if estimated_noise is not None:
        results["estimated_noise"] = estimated_noise
    if force_noise_estimate is not None:
        results["force_noise_estimate"] = force_noise_estimate

    if hessian_arr.ndim != 2 or hessian_arr.shape[0] != hessian_arr.shape[1]:
        _warn(
            "Hessian must be a 2D square matrix: got shape %s. Expected (3N, 3N).",
            hessian_arr.shape,
        )
        results["is_valid"] = False
        results["is_symmetric"] = False
        return results
    if hessian_arr.size == 0:
        _warn("Hessian is empty: shape %s.", hessian_arr.shape)
        results["is_valid"] = False
        results["is_symmetric"] = False
        return results

    arr_f64 = np.asarray(hessian_arr, dtype=np.float64)
    has_nan = bool(np.any(np.isnan(arr_f64)))
    has_inf = bool(np.any(np.isinf(arr_f64)))
    results["has_nan"] = has_nan
    results["has_inf"] = has_inf

    if has_nan:
        _warn("Hessian contains NaN values. This indicates a calculation error.")
    if has_inf:
        _warn("Hessian contains infinite values. This indicates a calculation error.")

    if has_nan or has_inf:
        results["is_valid"] = False
        results["is_symmetric"] = False
        results["condition_number"] = float("inf")
        results["max_asymmetry"] = float("nan")
    else:
        max_asymmetry = float(max_hessian_asymmetry(arr_f64) or 0.0)
        if pre_symmetrization_asymmetry is not None:
            pre_asym = float(pre_symmetrization_asymmetry)
            max_asymmetry = max(max_asymmetry, pre_asym) if np.isfinite(pre_asym) else pre_asym
        results["max_asymmetry"] = max_asymmetry
        is_symmetric = bool(np.isfinite(max_asymmetry) and max_asymmetry <= tolerance_symmetry)
        results["is_symmetric"] = is_symmetric
        if not is_symmetric:
            results["is_valid"] = False
            _warn(
                "Hessian is not symmetric. Maximum asymmetry: %.2e. Tolerance: %.2e. "
                "This may indicate numerical errors or non-stationary geometry.",
                max_asymmetry,
                tolerance_symmetry,
            )

        if check_conditioning:
            cond_val, vibrational, n_null = condition_number_and_vibrational_eigenvalues(
                arr_f64, positions=positions, masses=masses, null_basis=null_basis
            )
            n_nonzero = int(np.count_nonzero(vibrational)) if len(vibrational) else 0
            results["condition_number"] = cond_val
            if arr_f64.shape[0] > n_null and n_nonzero == 0:
                results["is_well_conditioned"] = False
                results["is_valid"] = False
                _warn(
                    "Hessian has no non-zero vibrational eigenvalues (all zero). "
                    "This indicates a flat or degenerate PES."
                )
            elif n_nonzero > 0 and cond_val > max_condition_number:
                results["is_well_conditioned"] = False
                results["is_valid"] = False
                _warn(
                    "Hessian is ill-conditioned. Condition number: %.2e. Maximum acceptable: %.2e. "
                    "This may lead to numerical instability in frequency calculations.",
                    cond_val,
                    max_condition_number,
                )
            else:
                results["is_well_conditioned"] = True
        else:
            results["is_well_conditioned"] = True

    if estimated_noise is not None and estimated_noise > HIGH_NOISE_THRESHOLD:
        _warn(
            "Hessian has high estimated noise: %.2e eV/Å². Threshold: %.2e. "
            "This may indicate numerical errors or PES instability.",
            estimated_noise,
            HIGH_NOISE_THRESHOLD,
        )
    if force_noise_estimate is not None and force_noise_estimate > HIGH_FORCE_NOISE_THRESHOLD:
        _warn(
            "High force noise detected: %.2e eV/Å. Threshold: %.2e. "
            "This may contaminate finite difference Hessians.",
            force_noise_estimate,
            HIGH_FORCE_NOISE_THRESHOLD,
        )

    return results


__all__ = [
    "COORD_NAMES",
    "CalculatorProtocol",
    "CopyableCalculator",
    "assemble_hessian_with_soft_constraints",
    "atom_indices_to_dofs",
    "compute_soft_constraint_hessian",
    "displaced_atoms",
    "embed_sub_hessian",
    "evaluate_batch_forces",
    "get_calculator_property",
    "has_calculator_property",
    "unconstrained_atoms_copy",
    "validate_adaptive_delta_params",
    "validate_hessian",
    "validate_indices",
]

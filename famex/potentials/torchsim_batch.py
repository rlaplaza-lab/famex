"""Optional TorchSim helpers for packed multi-structure evaluation.

``torch-sim`` is imported lazily. Missing packages leave batch support false so
serial ASE paths keep working. Packed forwards run only when they fit in free
GPU memory; otherwise the serial ``calculate`` path is used.
"""

from __future__ import annotations

import contextlib
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from famex.analysis.symmetry import (
    iter_unwrapped_calculators,
    molecular_symmetry_from_calculator,
)
from famex.backends.constants import BACKEND_GENERIC, format_install_command
from famex.backends.dependencies import deps
from famex.constraints.constraints import (
    apply_ase_energy_constraints,
    apply_ase_force_constraints,
)
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    ensure_atoms_charge_spin,
    resolve_charge_and_spin,
)
from famex.core.exceptions import CALCULATION_ERRORS, DependencyError, FAMEXError
from famex.optimizers.constants import ZERO_NORM_TOL, max_atomic_force
from famex.potentials._load_utils import callable_parameters
from famex.utils.device import (
    BYTES_PER_GB,
    free_cuda_memory_bytes,
    is_cuda_available,
    is_cuda_device,
    is_cuda_oom,
    release_cuda_cache,
    tensor_to_numpy,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_non_periodic

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)

_TORCHSIM_PROBE_ERRORS = (ImportError, TypeError, *CALCULATION_ERRORS)
_TORCHSIM_SUPPORTED_PROPERTIES = frozenset({"energy", "forces"})
_MAX_FORWARD_CACHE_ENTRIES = 128
# Reserve 30% GPU VRAM headroom for CUDA allocator fragmentation and autograd intermediates.
GPU_CAPACITY_SAFETY: float = 0.70


def _reraise_if_non_dependency_famex_error(exc: BaseException) -> None:
    if isinstance(exc, FAMEXError) and not isinstance(exc, DependencyError):
        raise exc


_SINGLE_FORWARD_BYTES_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], int]] = (
    weakref.WeakKeyDictionary()
)
_SINGLE_FORWARD_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class _BatchChargeSpinConfig:
    """Resolved charge/spin defaults and overrides for a batched TorchSim call."""

    default_charge: int = DEFAULT_CHARGE
    default_spin: int = DEFAULT_MULTIPLICITY
    explicit_charge: int | None = None
    explicit_spin: int | None = None
    allow_zero_spin: bool = False


_DEFAULT_BATCH_CHARGE_SPIN = _BatchChargeSpinConfig()


class _TorchSimUnsupportedStateError(RuntimeError):
    """Raised when the installed torch-sim build cannot pack requested electronic states."""


def try_import_torch_sim() -> Any | None:
    """Return the ``torch_sim`` module, or ``None`` if it is not installed."""
    return deps.get("torch_sim")


def torch_sim_available() -> bool:
    return deps.has("torch_sim")


def _estimate_single_forward_bytes(
    model: Any,
    atoms: Atoms,
    *,
    charge_spin: _BatchChargeSpinConfig = _DEFAULT_BATCH_CHARGE_SPIN,
) -> int | None:
    if try_import_torch_sim() is None:
        return None
    device = getattr(model, "device", None)

    subkey = (str(device), len(atoms))
    with _SINGLE_FORWARD_CACHE_LOCK:
        try:
            per_model = _SINGLE_FORWARD_BYTES_CACHE.get(model)
        except TypeError:
            per_model = None
        if per_model is not None and subkey in per_model:
            return per_model[subkey]

    probe_oom = False
    try:
        from torch_sim.autobatching import measure_model_memory_forward

        state = atoms_to_sim_state(
            [atoms],
            device=device,
            dtype=getattr(model, "dtype", None),
            charge_spin=charge_spin,
        )
        peak_bytes = max(int(float(measure_model_memory_forward(state, model)) * BYTES_PER_GB), 1)
    except _TORCHSIM_PROBE_ERRORS as exc:
        _reraise_if_non_dependency_famex_error(exc)
        probe_oom = is_cuda_oom(exc)
        logger.debug("Could not measure TorchSim forward memory: %s", exc)
        peak_bytes = 0
    if peak_bytes == 0:
        if probe_oom:
            release_cuda_cache(run_gc=True)
        return None

    with _SINGLE_FORWARD_CACHE_LOCK, contextlib.suppress(TypeError):
        per_model = _SINGLE_FORWARD_BYTES_CACHE.setdefault(model, {})
        if len(per_model) >= _MAX_FORWARD_CACHE_ENTRIES and subkey not in per_model:
            per_model.pop(next(iter(per_model)), None)
        per_model[subkey] = peak_bytes
    return peak_bytes


def packed_forward_fits(
    model: Any,
    atoms_list: list[Atoms],
    *,
    safety_factor: float = GPU_CAPACITY_SAFETY,
    charge_spin: _BatchChargeSpinConfig = _DEFAULT_BATCH_CHARGE_SPIN,
) -> bool:
    """Return whether a packed forward should fit in free GPU memory (CPU always True)."""
    if not atoms_list:
        return True
    device = getattr(model, "device", None)
    if not (is_cuda_available() if device is None else is_cuda_device(device)):
        return True
    free = free_cuda_memory_bytes(device)
    if free is None:
        return True
    probe_atoms = max(atoms_list, key=len)
    single_bytes = _estimate_single_forward_bytes(model, probe_atoms, charge_spin=charge_spin)
    if single_bytes is None:
        return False

    estimated = int(single_bytes * sum(len(a) for a in atoms_list) / max(len(probe_atoms), 1))
    fits = estimated <= int(free * safety_factor)
    if not fits:
        logger.info(
            "Packed TorchSim forward of %d systems (~%.2f GiB) exceeds free GPU "
            "memory (%.2f GiB × %.0f%% safety); using serial evaluation.",
            len(atoms_list),
            estimated / BYTES_PER_GB,
            free / BYTES_PER_GB,
            100 * safety_factor,
        )
    return fits


def _extract_property_payload(
    raw_payload: dict[str, Any],
    props: Sequence[str],
    *,
    source: str,
    atoms: Atoms | None = None,
    apply_constraints: bool = False,
) -> dict[str, Any]:
    """Validate and copy requested properties from a batch or serial calculator result dict."""
    entry: dict[str, Any] = {}
    for key in props:
        val = raw_payload.get(key)
        if val is None:
            raise ValueError(f"{source} missing requested property '{key}'")
        if key == "energy":
            energy = float(val)
            entry["energy"] = (
                apply_ase_energy_constraints(atoms, energy)
                if apply_constraints and atoms is not None
                else energy
            )
        elif key == "forces":
            forces = np.asarray(val, dtype=np.float64)
            entry["forces"] = (
                apply_ase_force_constraints(atoms, forces)
                if apply_constraints and atoms is not None
                else forces.copy()
            )
        else:
            entry[key] = val.copy() if isinstance(val, np.ndarray) else val
    return entry


def check_calculator_batch_support(calculator: Any) -> bool:
    """Return True when ``calculator`` advertises and implements ``calculate_batch``."""
    return (
        calculator is not None
        and callable(getattr(calculator, "calculate_batch", None))
        and getattr(calculator, "supports_batch_evaluation", False) is True
    )


def evaluate_atoms_batch_properties(
    atoms_seq: Sequence[Atoms],
    calculator: Any,
    *,
    properties: Sequence[str] = ("energy", "forces"),
    supports_batch: bool | None = None,
) -> list[dict[str, Any]] | None:
    """Evaluate ``properties`` via ``calculator.calculate_batch`` and apply ASE constraints."""
    atoms_list = list(atoms_seq)
    props = list(properties)
    batch_enabled = (
        check_calculator_batch_support(calculator)
        if supports_batch is None
        else (bool(supports_batch) and calculator is not None)
    )
    if not batch_enabled:
        return None

    try:
        raw_results = list(calculator.calculate_batch(atoms_list, properties=props))
        if len(raw_results) != len(atoms_list):
            raise ValueError(
                f"Batch result length {len(raw_results)} != path length {len(atoms_list)}"
            )
        evaluated = [
            _extract_property_payload(
                result, props, source="Batch result", atoms=atoms, apply_constraints=True
            )
            for atoms, result in zip(atoms_list, raw_results, strict=True)
        ]
        return evaluated
    except CALCULATION_ERRORS as exc:
        _reraise_if_non_dependency_famex_error(exc)
        logger.warning("Batch evaluation failed, falling back to individual calculations: %s", exc)
        return None


def _clear_calculator_state(calc: Any) -> None:
    """Clear cached single-point state on ``calc`` and wrapped backends without unloading models."""
    reset_fn = getattr(calc, "reset", None)
    if callable(reset_fn):
        reset_fn()
    else:
        calc.atoms = None
        if hasattr(calc, "results") and isinstance(calc.results, dict):
            calc.results = {}
    for attr in ("_results_atoms_copy", "_results_charge_mult"):
        if hasattr(calc, attr):
            setattr(calc, attr, None)


def _apply_positions_and_reset_calcs(
    orig_atoms: Sequence[Atoms],
    positions_seq: Sequence[np.ndarray],
) -> list[Atoms]:
    """Copy ``orig_atoms`` with updated positions, resetting each unique calculator once."""
    updated: list[Atoms] = []
    seen_calcs: set[int] = set()
    for atoms, pos_i in zip(orig_atoms, positions_seq, strict=True):
        out = atoms.copy()
        out.set_positions(pos_i)
        if atoms.calc is not None:
            if id(atoms.calc) not in seen_calcs:
                _clear_calculator_state(atoms.calc)
                seen_calcs.add(id(atoms.calc))
            out.calc = atoms.calc
        updated.append(out)
    return updated


def serial_calculate_batch(
    potential: Any,
    atoms_list: list[Atoms],
    properties: Any | None = None,
) -> list[dict[str, Any]]:
    """Evaluate ``atoms_list`` with the potential's serial ``calculate`` path."""
    props = list(properties) if properties is not None else ["energy", "forces"]
    results: list[dict[str, Any]] = []
    for atoms in atoms_list:
        potential.calculate(atoms, props)
        raw_payload = dict(getattr(potential, "results", {}) or {})
        results.append(_extract_property_payload(raw_payload, props, source="Serial calculation"))
    _clear_calculator_state(potential)
    return results


def atoms_to_sim_state(
    atoms_list: list[Atoms],
    device: Any,
    dtype: Any,
    *,
    charge_spin: _BatchChargeSpinConfig = _DEFAULT_BATCH_CHARGE_SPIN,
) -> Any:
    """Build a TorchSim ``SimState`` with per-system charge and spin extras."""
    ts = try_import_torch_sim()
    if ts is None:
        raise DependencyError(
            "torch-sim", "packed batch evaluation", format_install_command("torch-sim")
        )
    if not atoms_list:
        raise ValueError("atoms_list must not be empty for TorchSim SimState conversion")

    prepared_atoms: list[Atoms] = []
    resolved_pairs: list[tuple[int, int]] = []
    for atoms in atoms_list:
        require_non_periodic(atoms, "TorchSim batching")
        charge, spin = resolve_charge_and_spin(
            atoms,
            explicit_charge=charge_spin.explicit_charge,
            explicit_spin=charge_spin.explicit_spin,
            default_charge=charge_spin.default_charge,
            default_spin=charge_spin.default_spin,
            allow_zero_spin=charge_spin.allow_zero_spin,
        )
        resolved_pairs.append((charge, spin))
        atoms_copy = atoms.copy()
        atoms_copy.set_cell(np.zeros((3, 3)), scale_atoms=False)
        ensure_atoms_charge_spin(atoms_copy, charge, spin, overwrite=True)
        prepared_atoms.append(atoms_copy)

    convert_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
    if "system_extras_map" in callable_parameters(ts.io.atoms_to_state):
        system_extras = getattr(getattr(ts, "typing", None), "SystemExtras", None)
        convert_kwargs["system_extras_map"] = {
            getattr(system_extras, "CHARGE", "charge"): "charge",
            getattr(system_extras, "SPIN", "spin"): "spin",
        }
    elif any(c != DEFAULT_CHARGE or s != DEFAULT_MULTIPLICITY for c, s in resolved_pairs):
        raise _TorchSimUnsupportedStateError(
            "Installed torch-sim version does not support system_extras_map for "
            "non-default charge/spin; falling back to serial evaluation."
        )

    return ts.io.atoms_to_state(prepared_atoms, **convert_kwargs)


def _split_by_system(values: Any, system_idx: Any, n_systems: int) -> list[np.ndarray]:
    if n_systems <= 0:
        return []
    values_np = tensor_to_numpy(values).reshape(-1, 3)
    idx_np = tensor_to_numpy(system_idx, dtype=np.int64).reshape(-1)
    if values_np.shape[0] != idx_np.size:
        raise ValueError(
            f"TorchSim forces row count ({values_np.shape[0]}) does not match "
            f"system_idx length ({idx_np.size})"
        )
    if idx_np.size == 0:
        return [np.empty((0, 3), dtype=np.float64) for _ in range(n_systems)]
    if np.any((idx_np < 0) | (idx_np >= n_systems)):
        raise ValueError(
            f"system_idx contains out-of-range indices for n_systems={n_systems}: "
            f"min={int(idx_np.min())}, max={int(idx_np.max())}"
        )
    if idx_np.size > 1 and not bool(np.all(idx_np[1:] >= idx_np[:-1])):
        order = np.argsort(idx_np, kind="stable")
        idx_np, values_np = idx_np[order], values_np[order]
    counts = np.bincount(idx_np, minlength=n_systems)[:n_systems]
    return [
        np.asarray(part, dtype=np.float64).reshape(-1, 3)
        for part in np.split(values_np, np.cumsum(counts)[:-1])
    ]


def forward_energies_forces(
    model: Any,
    atoms_list: list[Atoms],
    *,
    properties: Sequence[str] | None = None,
    charge_spin: _BatchChargeSpinConfig = _DEFAULT_BATCH_CHARGE_SPIN,
) -> list[dict[str, Any]]:
    """Run one packed model forward and return per-system property dicts."""
    if not atoms_list:
        return []

    requested = set(properties) if properties is not None else {"energy", "forces"}
    state = atoms_to_sim_state(
        atoms_list,
        device=getattr(model, "device", None),
        dtype=getattr(model, "dtype", None),
        charge_spin=charge_spin,
    )
    out = model(state)
    if not isinstance(out, dict):
        raise TypeError(f"TorchSim model returned {type(out)!r}, expected a dict")
    want_energy, want_forces = "energy" in requested, "forces" in requested
    energy, forces = out.get("energy"), out.get("forces")
    if (want_energy and energy is None) or (want_forces and forces is None):
        raise KeyError("TorchSim model output missing requested energy or forces")

    n_systems = int(getattr(state, "n_systems", len(atoms_list)))
    if n_systems != len(atoms_list):
        raise ValueError(
            f"TorchSim state n_systems ({n_systems}) does not match batch length ({len(atoms_list)})"
        )
    energy_np: np.ndarray | None = None
    if want_energy and energy is not None:
        energy_np = tensor_to_numpy(energy).reshape(-1)
        if energy_np.size != n_systems:
            raise ValueError(
                f"Expected {n_systems} energies from TorchSim model, got {energy_np.size}"
            )

    forces_list = _split_by_system(forces, state.system_idx, n_systems) if want_forces else None
    entries: list[dict[str, Any]] = []
    for sys_i, atoms in enumerate(atoms_list):
        entry: dict[str, Any] = {}
        if want_energy and energy_np is not None:
            entry["energy"] = float(energy_np[sys_i])
        if want_forces and forces_list is not None:
            sys_forces = np.asarray(forces_list[sys_i], dtype=np.float64)
            if sys_forces.shape != (len(atoms), 3):
                raise ValueError(
                    f"TorchSim forces shape {sys_forces.shape} for system {sys_i} "
                    f"does not match ({len(atoms)}, 3)"
                )
            entry["forces"] = sys_forces.copy()
        entries.append(entry)
    return entries


def _max_atomic_force_convergence_fn(force_tol: float) -> Any:
    import torch

    def convergence_fn(state: Any, _last_energy: Any = None) -> Any:
        force_norms = torch.linalg.vector_norm(state.forces, dim=-1)
        per_system = torch.zeros(
            state.n_systems, device=state.device, dtype=force_norms.dtype
        ).scatter_reduce(0, state.system_idx.to(torch.int64), force_norms, reduce="amax")
        return per_system < force_tol

    return convergence_fn


def _forces_converged(forces_arr: np.ndarray, fmax: float) -> bool:
    return max_atomic_force(forces_arr) < fmax


def _extract_step_counts(final_state: Any, n_systems: int, fallback: list[int]) -> list[int]:
    step_attr: Any = getattr(final_state, "n_iter", None)
    if step_attr is None:
        step_attr = getattr(final_state, "step", None)
    if step_attr is None:
        logger.warning("TorchSim final_state missing 'n_iter' and 'step'; step counts unavailable")
        return fallback
    arr = np.asarray(
        tensor_to_numpy(step_attr, dtype=np.int64) if hasattr(step_attr, "detach") else step_attr,
        dtype=np.int64,
    )
    steps = [int(arr.item())] * n_systems if arr.ndim == 0 else [int(x) for x in arr.ravel()]
    if len(steps) != n_systems:
        logger.warning(
            "TorchSim reported %d step counts for %d systems; normalizing step counts",
            len(steps),
            n_systems,
        )
        return fallback
    return steps


def optimize_independent_lbfgs(
    model: Any,
    atoms_list: list[Atoms],
    *,
    fmax: float,
    max_steps: int,
    charge_spin: _BatchChargeSpinConfig = _DEFAULT_BATCH_CHARGE_SPIN,
) -> tuple[list[Atoms], list[bool], list[int]]:
    """Batched LBFGS over uncoupled structures via ``ts.optimize``."""
    ts = try_import_torch_sim()
    if ts is None:
        raise DependencyError("torch-sim", "batched LBFGS", format_install_command("torch-sim"))
    if not atoms_list:
        return [], [], []
    fits = packed_forward_fits(model, atoms_list, charge_spin=charge_spin)
    if max_steps <= 0:
        chunks = [atoms_list] if fits else [[a] for a in atoms_list]
        evaluated = [
            entry
            for chunk in chunks
            for entry in forward_energies_forces(
                model, chunk, properties=["forces"], charge_spin=charge_spin
            )
        ]
        copied: list[Atoms] = []
        flags: list[bool] = []
        for atoms, res in zip(atoms_list, evaluated, strict=True):
            out_atoms = atoms.copy()
            if atoms.calc is not None:
                out_atoms.calc = atoms.calc
            copied.append(out_atoms)
            flags.append(_forces_converged(np.asarray(res["forces"], dtype=np.float64), fmax))
        return copied, flags, [0] * len(atoms_list)

    use_autobatcher = not fits
    if use_autobatcher:
        logger.info(
            "Enabling TorchSim autobatcher for %d independent structures "
            "(full pack exceeds free GPU capacity).",
            len(atoms_list),
        )

    conv_fn = _max_atomic_force_convergence_fn(fmax)
    final_state = ts.optimize(
        atoms_to_sim_state(
            atoms_list,
            device=getattr(model, "device", None),
            dtype=getattr(model, "dtype", None),
            charge_spin=charge_spin,
        ),
        model,
        optimizer=ts.Optimizer.lbfgs,
        convergence_fn=conv_fn,
        max_steps=max_steps,
        autobatcher=use_autobatcher,
    )

    positions = tensor_to_numpy(final_state.positions)
    system_idx = tensor_to_numpy(final_state.system_idx, dtype=np.int64)
    split_positions = _split_by_system(positions, system_idx, len(atoms_list))
    optimized = _apply_positions_and_reset_calcs(atoms_list, split_positions)

    moved_flags = [
        not np.allclose(opt_a.get_positions(), orig_a.get_positions(), atol=ZERO_NORM_TOL, rtol=0.0)
        for orig_a, opt_a in zip(atoms_list, optimized, strict=True)
    ]

    try:
        converged_flags = [bool(x) for x in conv_fn(final_state, None).detach().cpu().tolist()]
    except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
        logger.debug("TorchSim convergence check fell back to NumPy forces: %s", exc)
        forces_raw = getattr(final_state, "forces", None)
        converged_flags = (
            [
                _forces_converged(f_i, fmax)
                for f_i in _split_by_system(forces_raw, system_idx, len(atoms_list))
            ]
            if forces_raw is not None
            else [False] * len(atoms_list)
        )
    if len(converged_flags) != len(atoms_list):
        converged_flags = [False] * len(atoms_list)

    fallback_steps = [
        (1 if moved else 0) if flag else max_steps
        for flag, moved in zip(converged_flags, moved_flags, strict=True)
    ]
    return (
        optimized,
        converged_flags,
        _extract_step_counts(final_state, len(atoms_list), fallback_steps),
    )


def calculate_batch_via_torchsim(
    potential: Any,
    atoms_list: list[Atoms],
    properties: Any | None = None,
) -> list[dict[str, Any]]:
    """Packed TorchSim forward when GPU capacity allows; else serial calculate."""
    atoms = list(atoms_list)
    if not atoms:
        return []
    props_seq = list(properties) if properties is not None else None
    if props_seq is not None and not set(props_seq).issubset(_TORCHSIM_SUPPORTED_PROPERTIES):
        return serial_calculate_batch(potential, atoms, props_seq)

    model = potential.get_torchsim_model() if hasattr(potential, "get_torchsim_model") else None
    if model is None:
        logger.debug(
            "TorchSim model unavailable for %s; falling back to serial evaluation.",
            type(potential).__name__,
        )
        return serial_calculate_batch(potential, atoms, props_seq)

    for atom in atoms:
        require_non_periodic(atom, "TorchSim batching")
    sanitize_fn = getattr(potential, "_sanitize_batch_atoms", None)
    batch_atoms = sanitize_fn(atoms) if callable(sanitize_fn) else atoms

    charge_spin = _resolve_calculator_batch_defaults(potential)
    if not packed_forward_fits(model, batch_atoms, charge_spin=charge_spin):
        return serial_calculate_batch(potential, atoms, props_seq)

    oom_fallback = False
    try:
        results = forward_energies_forces(
            model, batch_atoms, properties=props_seq, charge_spin=charge_spin
        )
    except _TorchSimUnsupportedStateError as exc:
        logger.debug("%s", exc)
        return serial_calculate_batch(potential, atoms, props_seq)
    except RuntimeError as exc:
        if not is_cuda_oom(exc):
            raise
        oom_fallback = True
    if oom_fallback:
        release_cuda_cache(run_gc=True)
        logger.warning(
            "Packed TorchSim forward OOM; falling back to serial for %d systems.", len(atoms)
        )
        return serial_calculate_batch(potential, atoms, props_seq)

    _clear_calculator_state(potential)
    return results


def _find_unwrapped_attr(calculator: Any, *attrs: str) -> Any | None:
    for current in iter_unwrapped_calculators(calculator):
        for attr in attrs:
            if hasattr(current, attr):
                return current
    return None


def _find_unwrapped_callable(calculator: Any, attr: str) -> Any | None:
    owner = _find_unwrapped_attr(calculator, attr)
    fn = getattr(owner, attr, None) if owner is not None else None
    return fn if callable(fn) else None


def get_torchsim_model_from_calculator(calculator: Any) -> Any | None:
    """Return a TorchSim model attached to ``calculator`` or a nested wrapper."""
    seen_getters: set[tuple[int, int]] = set()
    for current in iter_unwrapped_calculators(calculator):
        getter = getattr(current, "get_torchsim_model", None)
        if callable(getter):
            getter_key = (
                id(getattr(getter, "__self__", current)),
                id(getattr(getter, "__func__", getter)),
            )
            if getter_key in seen_getters:
                continue
            seen_getters.add(getter_key)
            model = getter()
            if model is not None:
                return model
            continue
        model = getattr(current, "_torchsim_model", None)
        if model is not None:
            return model
    return None


def _resolve_calculator_batch_defaults(calculator: Any) -> _BatchChargeSpinConfig:
    """Resolve charge/spin defaults and overrides from ``calculator`` or its inner owner."""
    owner = _find_unwrapped_attr(
        calculator,
        "default_charge",
        "default_spin",
        "_effective_default_spin",
        "_allow_zero_spin",
        "charge",
        "mult",
    )
    if owner is None:
        return _DEFAULT_BATCH_CHARGE_SPIN
    eff_charge = int(getattr(owner, "default_charge", DEFAULT_CHARGE))
    eff_spin_fn = getattr(owner, "_effective_default_spin", None)
    eff_spin = (
        int(eff_spin_fn())
        if callable(eff_spin_fn)
        else int(getattr(owner, "default_spin", DEFAULT_MULTIPLICITY))
    )
    allow_zero_fn = getattr(owner, "_allow_zero_spin", None)
    allow_zero = bool(allow_zero_fn()) if callable(allow_zero_fn) else False
    raw_charge = getattr(owner, "charge", None)
    raw_mult = getattr(owner, "mult", None)
    return _BatchChargeSpinConfig(
        default_charge=eff_charge,
        default_spin=eff_spin,
        explicit_charge=int(raw_charge) if raw_charge is not None else None,
        explicit_spin=int(raw_mult) if raw_mult is not None else None,
        allow_zero_spin=allow_zero,
    )


def try_optimize_independent_lbfgs(
    calculator: Any,
    atoms_list: list[Atoms],
    *,
    fmax: float,
    max_steps: int,
) -> tuple[list[Atoms], list[bool], list[int]] | None:
    """Run batched LBFGS when a TorchSim model is available; else return ``None``."""
    atoms_seq = list(atoms_list)
    if not atoms_seq:
        return [], [], []
    for atom in atoms_seq:
        require_non_periodic(atom, "TorchSim batching")
    if any(getattr(atoms, "constraints", None) for atoms in atoms_seq):
        return None
    sym = molecular_symmetry_from_calculator(calculator)
    if sym is not None and bool(sym.should_project):
        return None
    model = get_torchsim_model_from_calculator(calculator)
    if model is None:
        return None
    lbfgs_oom = False
    try:
        charge_spin = _resolve_calculator_batch_defaults(calculator)
        sanitize_fn = _find_unwrapped_callable(calculator, "_sanitize_batch_atoms")
        sanitized_seq = sanitize_fn(atoms_seq) if sanitize_fn is not None else atoms_seq
        ctx_fn = _find_unwrapped_callable(calculator, "_batch_device_context")
        with ctx_fn() if ctx_fn is not None else contextlib.nullcontext():
            optimized, converged, steps = optimize_independent_lbfgs(
                model,
                sanitized_seq,
                fmax=fmax,
                max_steps=max_steps,
                charge_spin=charge_spin,
            )
        _clear_calculator_state(calculator)
        if sanitized_seq is atoms_seq:
            return optimized, converged, steps
        restored = _apply_positions_and_reset_calcs(
            atoms_seq, [opt_a.get_positions() for opt_a in optimized]
        )
        return restored, converged, steps
    except _TORCHSIM_PROBE_ERRORS as exc:
        _reraise_if_non_dependency_famex_error(exc)
        lbfgs_oom = is_cuda_oom(exc)
        logger.debug("Batched LBFGS unavailable; caller should fall back: %s", exc)
    if lbfgs_oom:
        release_cuda_cache(run_gc=True)
    return None


class TorchSimBatchMixin:
    """Shared TorchSim batch probe / calculate_batch for ML potentials."""

    _torchsim_model: Any | None
    _torchsim_probe_failed: bool
    _supports_batch_evaluation: bool
    _torchsim_wrapper_module: str | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._torchsim_model = None
        self._torchsim_probe_failed = False
        super().__init__(*args, **kwargs)

    def _release_for_reload(self) -> None:
        self._torchsim_model = None
        self._torchsim_probe_failed = False
        super()._release_for_reload()  # type: ignore[misc]

    def _torchsim_batch_allowed(self) -> bool:
        return True

    def _sanitize_batch_atoms(self, atoms_list: Sequence[Atoms]) -> list[Atoms]:
        return atoms_list if isinstance(atoms_list, list) else list(atoms_list)

    def _batch_device_context(self) -> Any:
        return contextlib.nullcontext()

    def _torchsim_dependencies_available(self) -> bool:
        if not deps.has("torch") or not deps.has("torch_sim"):
            return False
        backend_name = getattr(self, "backend", None)
        if (
            isinstance(backend_name, str)
            and backend_name
            and backend_name != BACKEND_GENERIC
            and not deps.has(backend_name)
        ):
            return False
        wrapper_mod = self._torchsim_wrapper_module
        return wrapper_mod is None or deps.has(wrapper_mod)

    def _build_torchsim_model(self) -> Any:
        raise NotImplementedError

    def get_torchsim_model(self) -> Any | None:
        if not self._torchsim_batch_allowed():
            self._torchsim_model = None
            self._supports_batch_evaluation = False
            return None
        if self._torchsim_model is not None:
            return self._torchsim_model
        if self._torchsim_probe_failed:
            return None
        if not torch_sim_available():
            self._torchsim_probe_failed = True
            self._supports_batch_evaluation = False
            return None
        probe_oom = False
        try:
            self._torchsim_model = self._build_torchsim_model()
            self._supports_batch_evaluation = True
            return self._torchsim_model
        except _TORCHSIM_PROBE_ERRORS as exc:
            _reraise_if_non_dependency_famex_error(exc)
            logger.debug("%s TorchSim model unavailable: %s", type(self).__name__, exc)
            probe_oom = is_cuda_oom(exc)
            if not probe_oom:
                self._torchsim_probe_failed = True
            self._supports_batch_evaluation = False
        if probe_oom:
            release_cuda_cache(run_gc=True)
        return None

    @property
    def supports_batch_evaluation(self) -> bool:
        if not self._torchsim_batch_allowed() or self._torchsim_probe_failed:
            return False
        if self._torchsim_model is not None or self._supports_batch_evaluation:
            return True
        return self._torchsim_dependencies_available()

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        with self._batch_device_context():
            return calculate_batch_via_torchsim(self, list(atoms_list), properties)

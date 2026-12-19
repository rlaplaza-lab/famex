"""Optional TorchSim helpers for packed multi-structure evaluation.

``torch-sim`` is imported lazily. Missing packages leave batch support false so
serial ASE paths keep working. Packed forwards run only when they fit in free
GPU memory; otherwise the serial ``calculate`` path is used. Independent
multi-structure LBFGS enables TorchSim's autobatcher when a full pack does not
fit.
"""

from __future__ import annotations

import inspect
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from famex.analysis.symmetry import (
    iter_unwrapped_calculators,
    molecular_symmetry_from_calculator,
)
from famex.backends.constants import format_install_command
from famex.backends.dependencies import deps
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    ensure_atoms_charge_spin,
    extract_charge_spin_from_atoms,
)
from famex.core.exceptions import DependencyError
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.device import BYTES_PER_GB
from famex.utils.logging import get_famex_logger

_TORCHSIM_PROBE_ERRORS = (ImportError, *CALCULATION_ERRORS)

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)

_TORCH_SIM: Any | None = None
_TORCH_SIM_IMPORT_ERROR: Exception | None = None
_TORCH_SIM_PROBED = False
_MAX_FORWARD_CACHE_ENTRIES = 128
_SINGLE_FORWARD_BYTES_CACHE: OrderedDict[tuple[Any, ...], int] = OrderedDict()


_TORCHSIM_SUPPORTED_PROPERTIES = frozenset({"energy", "forces"})


class _TorchSimUnsupportedStateError(RuntimeError):
    """Raised when the installed torch-sim build cannot pack requested electronic states."""


def _single_forward_bytes_cache_key(model: Any, atoms: Atoms) -> tuple[Any, ...]:
    model_type = type(model)
    device = getattr(model, "device", None)
    identity: list[Any] = []
    for attr in ("model_path", "name", "identifier", "checkpoint_path"):
        value = getattr(model, attr, None)
        if isinstance(value, (str, int)):
            identity.append(value)
    param_count: int | None = None
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            param_count = sum(int(p.numel()) for p in parameters())
        except (TypeError, AttributeError, RuntimeError):
            param_count = None
    return (
        model_type.__module__,
        model_type.__qualname__,
        tuple(identity),
        param_count,
        str(device),
        len(atoms),
    )


GPU_CAPACITY_SAFETY = 0.75


def try_import_torch_sim() -> Any | None:
    """Return the ``torch_sim`` module, or ``None`` if it is not installed."""
    global _TORCH_SIM, _TORCH_SIM_IMPORT_ERROR, _TORCH_SIM_PROBED
    if _TORCH_SIM_PROBED:
        return _TORCH_SIM
    _TORCH_SIM_PROBED = True
    try:
        import torch_sim as ts
    except ImportError as exc:
        _TORCH_SIM_IMPORT_ERROR = exc
        logger.debug("torch-sim unavailable: %s", exc)
        _TORCH_SIM = None
        return None
    _TORCH_SIM = ts
    return _TORCH_SIM


def torch_sim_available() -> bool:
    return try_import_torch_sim() is not None


def _device_is_cuda(device: Any) -> bool:
    import torch

    if device is None:
        return bool(torch.cuda.is_available())
    if isinstance(device, torch.device):
        return bool(device.type == "cuda")
    text = str(device).lower()
    return text == "cuda" or text.startswith("cuda:")


def free_cuda_memory_bytes(device: Any = None) -> int | None:
    """Return free CUDA bytes, or ``None`` when CUDA is unused."""
    import torch

    if not torch.cuda.is_available() or not _device_is_cuda(device):
        return None
    index = None
    if isinstance(device, torch.device) and device.index is not None:
        index = device.index
    elif isinstance(device, str) and ":" in device:
        try:
            index = int(device.split(":", 1)[1])
        except ValueError:
            index = None
    free, _total = torch.cuda.mem_get_info(index)
    return int(free)


def is_cuda_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    message = str(exc).lower()
    return "out of memory" in message or "failed to allocate" in message


def _estimate_single_forward_bytes(model: Any, atoms: Atoms) -> int | None:
    if try_import_torch_sim() is None:
        return None
    device = getattr(model, "device", None)
    if not _device_is_cuda(device):
        return 0

    cache_key = _single_forward_bytes_cache_key(model, atoms)
    cached = _SINGLE_FORWARD_BYTES_CACHE.get(cache_key)
    if cached is not None:
        _SINGLE_FORWARD_BYTES_CACHE.move_to_end(cache_key)
        return cached

    try:
        from torch_sim.autobatching import measure_model_memory_forward

        state = atoms_to_sim_state(
            [atoms],
            device=device,
            dtype=getattr(model, "dtype", None),
        )
        peak_bytes = max(int(float(measure_model_memory_forward(state, model)) * BYTES_PER_GB), 1)
    except _TORCHSIM_PROBE_ERRORS as exc:
        logger.debug("Could not measure TorchSim forward memory: %s", exc)
        return None

    _SINGLE_FORWARD_BYTES_CACHE[cache_key] = peak_bytes
    while len(_SINGLE_FORWARD_BYTES_CACHE) > _MAX_FORWARD_CACHE_ENTRIES:
        _SINGLE_FORWARD_BYTES_CACHE.popitem(last=False)
    return peak_bytes


def packed_forward_fits(
    model: Any,
    atoms_list: list[Atoms],
    *,
    safety_factor: float = GPU_CAPACITY_SAFETY,
) -> bool:
    """Whether a packed forward should fit in free GPU memory (CPU always True)."""
    if not atoms_list:
        return True
    device = getattr(model, "device", None)
    if not _device_is_cuda(device):
        return True

    free = free_cuda_memory_bytes(device)
    probe_atoms = max(atoms_list, key=len)
    single_bytes = _estimate_single_forward_bytes(model, probe_atoms)
    if free is None or single_bytes is None or single_bytes == 0:
        return True

    n_probe = max(len(probe_atoms), 1)
    estimated = int(single_bytes * sum(len(atoms) for atoms in atoms_list) / n_probe)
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


def apply_ase_energy_constraints(atoms: Atoms, energy: float) -> float:
    """Add additive potential-restraint energy contributions on ``atoms``."""
    total = float(energy)
    for constraint in getattr(atoms, "constraints", []) or []:
        adjust = getattr(constraint, "adjust_potential_energy", None)
        if callable(adjust):
            total += float(adjust(atoms))
    return total


def apply_ase_force_constraints(atoms: Atoms, forces: np.ndarray) -> np.ndarray:
    forces_out = np.asarray(forces, dtype=np.float64).copy()
    for constraint in getattr(atoms, "constraints", []) or []:
        adjust = getattr(constraint, "adjust_forces", None)
        if callable(adjust):
            adjust(atoms, forces_out)
    return forces_out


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
    """Evaluate ``properties`` via ``calculator.calculate_batch`` and apply ASE constraints once.

    Returns ``None`` when batch evaluation is disabled or raises ``CALCULATION_ERRORS`` so
    callers can fall back to serial ``Atoms`` evaluation cleanly.
    """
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
        evaluated: list[dict[str, Any]] = []
        for atoms, result in zip(atoms_list, raw_results, strict=True):
            entry: dict[str, Any] = {}
            if "energy" in props:
                if "energy" not in result or result["energy"] is None:
                    raise KeyError("Batch result missing energy")
                entry["energy"] = apply_ase_energy_constraints(atoms, float(result["energy"]))
            if "forces" in props:
                if "forces" not in result or result["forces"] is None:
                    raise KeyError("Batch result missing forces")
                entry["forces"] = apply_ase_force_constraints(atoms, np.asarray(result["forces"]))
            evaluated.append(entry)
        return evaluated
    except CALCULATION_ERRORS as exc:
        logger.warning(
            "Batch evaluation failed, falling back to individual calculations: %s",
            exc,
        )
        return None


def serial_calculate_batch(
    potential: Any,
    atoms_list: list[Atoms],
    properties: Any | None = None,
) -> list[dict[str, Any]]:
    """Evaluate ``atoms_list`` with the potential's serial ``calculate`` path."""
    props = list(properties) if properties is not None else ["energy", "forces"]
    requested = set(props)
    results: list[dict[str, Any]] = []
    for atoms in atoms_list:
        potential.calculate(atoms, props)
        raw_payload = dict(getattr(potential, "results", {}) or {})
        payload: dict[str, Any] = {}
        if "energy" in requested and raw_payload.get("energy") is not None:
            payload["energy"] = float(raw_payload["energy"])
        if "forces" in requested and raw_payload.get("forces") is not None:
            payload["forces"] = np.asarray(raw_payload["forces"], dtype=np.float64).copy()
        for key in requested - {"energy", "forces"}:
            if key in raw_payload:
                payload[key] = raw_payload[key]
        results.append(payload)
    potential.atoms = None
    potential.results = {}
    if hasattr(potential, "_results_atoms_copy"):
        potential._results_atoms_copy = None
    if hasattr(potential, "_results_charge_mult"):
        potential._results_charge_mult = None
    return results


def _clear_calculator_results(calc: Any) -> None:
    """Clear cached results on ``calc`` without unloading its model."""
    reset_fn = getattr(calc, "reset", None)
    if callable(reset_fn):
        reset_fn()
        return
    if hasattr(calc, "results") and isinstance(calc.results, dict):
        calc.results = {}
    if hasattr(calc, "_results_atoms_copy"):
        calc._results_atoms_copy = None
    if hasattr(calc, "_results_charge_mult"):
        calc._results_charge_mult = None


def atoms_to_sim_state(
    atoms_list: list[Atoms],
    device: Any,
    dtype: Any,
    *,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
) -> Any:
    """Build a TorchSim ``SimState`` with per-system charge and spin extras."""
    ts = try_import_torch_sim()
    if ts is None:
        raise DependencyError(
            "torch-sim",
            "packed batch evaluation",
            format_install_command("torch-sim"),
        ) from _TORCH_SIM_IMPORT_ERROR

    prepared_atoms: list[Atoms] = []
    resolved_pairs: list[tuple[int, int]] = []
    for atoms in atoms_list:
        charge, spin = extract_charge_spin_from_atoms(
            atoms,
            default_charge=default_charge,
            default_spin=default_spin,
        )
        resolved_pairs.append((charge, spin))
        atoms_copy = atoms.copy()
        atoms_copy.info = dict(getattr(atoms, "info", None) or {})
        ensure_atoms_charge_spin(atoms_copy, charge, spin, overwrite=True)
        prepared_atoms.append(atoms_copy)

    convert_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
    convert_params = inspect.signature(ts.io.atoms_to_state).parameters
    if "system_extras_map" in convert_params:
        typing_mod = getattr(ts, "typing", None)
        system_extras = getattr(typing_mod, "SystemExtras", None)
        charge_key = getattr(system_extras, "CHARGE", "charge")
        spin_key = getattr(system_extras, "SPIN", "spin")
        convert_kwargs["system_extras_map"] = {
            charge_key: "charge",
            spin_key: "spin",
        }
    elif any(c != default_charge or s not in {1, default_spin} for c, s in resolved_pairs):
        raise _TorchSimUnsupportedStateError(
            "Installed torch-sim version does not support system_extras_map for "
            "non-default charge/spin; falling back to serial evaluation."
        )

    return ts.io.atoms_to_state(prepared_atoms, **convert_kwargs)


def _split_forces_by_system(forces: Any, system_idx: Any, n_systems: int) -> list[np.ndarray]:
    if n_systems <= 0:
        return []
    forces_np = np.asarray(
        forces.detach().cpu().numpy() if hasattr(forces, "detach") else forces,
        dtype=np.float64,
    ).reshape(-1, 3)
    idx_np = np.asarray(
        system_idx.detach().cpu().numpy() if hasattr(system_idx, "detach") else system_idx,
        dtype=np.int64,
    ).reshape(-1)
    if idx_np.size == 0:
        return [np.empty((0, 3), dtype=np.float64) for _ in range(n_systems)]
    if idx_np.size > 1 and not bool(np.all(idx_np[1:] >= idx_np[:-1])):
        order = np.argsort(idx_np, kind="stable")
        idx_np = idx_np[order]
        forces_np = forces_np[order]
    counts = np.bincount(idx_np, minlength=n_systems)[:n_systems]
    offsets = np.cumsum(counts)[:-1]
    return [
        np.asarray(part, dtype=np.float64).reshape(-1, 3) for part in np.split(forces_np, offsets)
    ]


def forward_energies_forces(
    model: Any,
    atoms_list: list[Atoms],
    *,
    properties: Sequence[str] | None = None,
    default_charge: int = DEFAULT_CHARGE,
    default_spin: int = DEFAULT_MULTIPLICITY,
) -> list[dict[str, Any]]:
    """Run one packed model forward and return per-system property dicts."""
    if not atoms_list:
        return []

    requested = set(properties) if properties is not None else {"energy", "forces"}
    state = atoms_to_sim_state(
        atoms_list,
        device=getattr(model, "device", None),
        dtype=getattr(model, "dtype", None),
        default_charge=default_charge,
        default_spin=default_spin,
    )
    out = model(state)
    if not isinstance(out, dict):
        raise TypeError(f"TorchSim model returned {type(out)!r}, expected a dict")
    energy = out.get("energy")
    forces = out.get("forces")
    if energy is None or forces is None:
        raise KeyError("TorchSim model output missing energy or forces")

    energy_np = np.asarray(
        energy.detach().cpu().numpy() if hasattr(energy, "detach") else energy,
        dtype=np.float64,
    ).reshape(-1)
    n_systems = int(getattr(state, "n_systems", len(atoms_list)))
    if energy_np.size != n_systems:
        raise ValueError(f"Expected {n_systems} energies from TorchSim model, got {energy_np.size}")

    forces_list = _split_forces_by_system(forces, state.system_idx, n_systems)
    entries: list[dict[str, Any]] = []
    for _atoms, energy_i, forces_i in zip(atoms_list, energy_np, forces_list, strict=True):
        entry: dict[str, Any] = {}
        if "energy" in requested:
            entry["energy"] = float(energy_i)
        if "forces" in requested:
            entry["forces"] = np.asarray(forces_i, dtype=np.float64).copy()
        entries.append(entry)
    return entries


def _max_atomic_force_convergence_fn(force_tol: float) -> Any:
    import torch

    def convergence_fn(state: Any, _last_energy: Any = None) -> Any:
        force_norms = torch.linalg.vector_norm(state.forces, dim=-1)
        per_system = torch.zeros(
            state.n_systems, device=state.device, dtype=force_norms.dtype
        ).scatter_reduce(0, state.system_idx, force_norms, reduce="amax")
        return per_system < force_tol

    return convergence_fn


def optimize_independent_lbfgs(
    model: Any,
    atoms_list: list[Atoms],
    *,
    fmax: float,
    max_steps: int,
) -> tuple[list[Atoms], list[bool], list[int]]:
    """Batched LBFGS over uncoupled structures via ``ts.optimize``."""
    ts = try_import_torch_sim()
    if ts is None:
        raise DependencyError(
            "torch-sim",
            "batched LBFGS",
            format_install_command("torch-sim"),
        ) from _TORCH_SIM_IMPORT_ERROR
    if not atoms_list:
        return [], [], []
    if max_steps <= 0:
        evaluated = forward_energies_forces(model, atoms_list, properties=["forces"])
        copied: list[Atoms] = []
        flags: list[bool] = []
        for atoms, res in zip(atoms_list, evaluated, strict=True):
            out_atoms = atoms.copy()
            if atoms.calc is not None:
                out_atoms.calc = atoms.calc
            copied.append(out_atoms)
            f_arr = np.asarray(res["forces"], dtype=np.float64)
            max_f = float(np.max(np.linalg.norm(f_arr, axis=1))) if len(f_arr) > 0 else 0.0
            flags.append(max_f < fmax)
        return copied, flags, [0] * len(atoms_list)

    use_autobatcher = not packed_forward_fits(model, atoms_list)
    if use_autobatcher:
        logger.info(
            "Enabling TorchSim autobatcher for %d independent structures "
            "(full pack exceeds free GPU capacity).",
            len(atoms_list),
        )

    final_state = ts.optimize(
        atoms_to_sim_state(
            atoms_list,
            device=getattr(model, "device", None),
            dtype=getattr(model, "dtype", None),
        ),
        model,
        optimizer=ts.Optimizer.lbfgs,
        convergence_fn=_max_atomic_force_convergence_fn(fmax),
        max_steps=max_steps,
        autobatcher=use_autobatcher,
    )

    positions = final_state.positions.detach().cpu().numpy()
    system_idx = final_state.system_idx.detach().cpu().numpy()
    forces = getattr(final_state, "forces", None)
    forces_np = (
        forces.detach().cpu().numpy() if forces is not None and hasattr(forces, "detach") else None
    )

    optimized: list[Atoms] = []
    seen_calcs: set[int] = set()
    for system_i, atoms in enumerate(atoms_list):
        out_atoms = atoms.copy()
        out_atoms.set_positions(positions[system_idx == system_i])
        if atoms.calc is not None:
            if id(atoms.calc) not in seen_calcs:
                _clear_calculator_results(atoms.calc)
                seen_calcs.add(id(atoms.calc))
            out_atoms.calc = atoms.calc
        optimized.append(out_atoms)

    moved_flags = [
        not np.allclose(opt_a.get_positions(), orig_a.get_positions(), atol=1e-12, rtol=0.0)
        for orig_a, opt_a in zip(atoms_list, optimized, strict=True)
    ]

    conv_fn = _max_atomic_force_convergence_fn(fmax)
    try:
        converged_flags = [bool(x) for x in conv_fn(final_state, None).detach().cpu().tolist()]
    except (RuntimeError, TypeError, AttributeError, ValueError):
        if forces_np is None:
            converged_flags = [False] * len(atoms_list)
        else:
            converged_flags = []
            for system_i in range(len(atoms_list)):
                f_sys = forces_np[system_idx == system_i]
                max_norm = float(np.max(np.linalg.norm(f_sys, axis=1))) if len(f_sys) > 0 else 0.0
                converged_flags.append(max_norm < fmax)

    if len(converged_flags) != len(atoms_list):
        converged_flags = [False] * len(atoms_list)

    fallback_steps = [
        (1 if moved else 0) if flag else max_steps
        for flag, moved in zip(converged_flags, moved_flags, strict=True)
    ]

    step_attr: Any = getattr(final_state, "n_iter", None)
    if step_attr is None:
        step_attr = getattr(final_state, "step", None)
    if step_attr is None:
        logger.warning("TorchSim final_state missing 'n_iter' and 'step'; step counts unavailable")
        steps_taken: list[int] = fallback_steps
    else:
        if hasattr(step_attr, "detach"):
            step_attr = step_attr.detach().cpu().numpy()
        if getattr(step_attr, "ndim", None) == 0:
            step_val = int(step_attr.item()) if hasattr(step_attr, "item") else int(step_attr)
            steps_taken = [step_val] * len(atoms_list)
        elif isinstance(step_attr, (list, tuple, np.ndarray)) or (
            not isinstance(step_attr, (bool, int, float, str)) and hasattr(step_attr, "__iter__")
        ):
            steps_taken = [int(x) for x in step_attr]
        else:
            steps_taken = [int(step_attr)] * len(atoms_list)
    if len(steps_taken) != len(atoms_list):
        logger.warning(
            "TorchSim reported %d step counts for %d systems; normalizing step counts",
            len(steps_taken),
            len(atoms_list),
        )
        steps_taken = fallback_steps
    return optimized, converged_flags, steps_taken


def calculate_batch_via_torchsim(
    potential: Any,
    atoms_list: list[Atoms],
    properties: Any | None = None,
) -> list[dict[str, Any]]:
    """Packed TorchSim forward when GPU capacity allows; else serial calculate."""
    atoms = list(atoms_list)
    model = potential.get_torchsim_model() if hasattr(potential, "get_torchsim_model") else None
    if model is None:
        raise NotImplementedError(f"Batch evaluation not supported by {type(potential).__name__}")

    props_seq = list(properties) if properties is not None else None
    if props_seq is not None and not set(props_seq).issubset(_TORCHSIM_SUPPORTED_PROPERTIES):
        return serial_calculate_batch(potential, atoms, props_seq)

    if not packed_forward_fits(model, atoms):
        return serial_calculate_batch(potential, atoms, props_seq)

    eff_default_charge = int(getattr(potential, "default_charge", DEFAULT_CHARGE))
    eff_default_spin_fn = getattr(potential, "_effective_default_spin", None)
    eff_default_spin = (
        int(eff_default_spin_fn())
        if callable(eff_default_spin_fn)
        else int(getattr(potential, "default_spin", DEFAULT_MULTIPLICITY))
    )

    try:
        results = forward_energies_forces(
            model,
            atoms,
            properties=props_seq,
            default_charge=eff_default_charge,
            default_spin=eff_default_spin,
        )
    except _TorchSimUnsupportedStateError as exc:
        logger.debug("%s", exc)
        return serial_calculate_batch(potential, atoms, props_seq)
    except RuntimeError as exc:
        if not is_cuda_oom(exc):
            raise
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.warning(
            "Packed TorchSim forward OOM; falling back to serial for %d systems.",
            len(atoms),
        )
        return serial_calculate_batch(potential, atoms, props_seq)

    potential.atoms = None
    potential.results = {}
    if hasattr(potential, "_results_atoms_copy"):
        potential._results_atoms_copy = None
    if hasattr(potential, "_results_charge_mult"):
        potential._results_charge_mult = None
    return results


def get_torchsim_model_from_calculator(calculator: Any) -> Any | None:
    """Return a TorchSim model attached to ``calculator`` or a nested wrapper."""
    for current in iter_unwrapped_calculators(calculator):
        getter = getattr(current, "get_torchsim_model", None)
        if callable(getter):
            model = getter()
            if model is not None:
                return model
        model = getattr(current, "_torchsim_model", None)
        if model is not None:
            return model
    return None


def _prepare_calculator_batch_atoms(calculator: Any, atoms_list: Sequence[Atoms]) -> None:
    """Invoke ``_prepare_batch_atoms`` on ``calculator`` or a wrapped potential."""
    for current in iter_unwrapped_calculators(calculator):
        prepare = getattr(current, "_prepare_batch_atoms", None)
        if callable(prepare):
            prepare(atoms_list)
            return


def _has_active_symmetry_wrapper(calculator: Any) -> bool:
    """Return True if ``calculator`` or a nested wrapper projects forces by symmetry."""
    sym = molecular_symmetry_from_calculator(calculator)
    return sym is not None and bool(sym.should_project)


def try_optimize_independent_lbfgs(
    calculator: Any,
    atoms_list: list[Atoms],
    *,
    fmax: float,
    max_steps: int,
) -> tuple[list[Atoms], list[bool], list[int]] | None:
    """Run batched LBFGS when a TorchSim model is available; else return ``None``."""
    atoms_seq = list(atoms_list)
    if any(getattr(atoms, "constraints", None) for atoms in atoms_seq):
        return None
    if _has_active_symmetry_wrapper(calculator):
        return None
    model = get_torchsim_model_from_calculator(calculator)
    if model is None:
        return None
    try:
        _prepare_calculator_batch_atoms(calculator, atoms_seq)
        return optimize_independent_lbfgs(model, atoms_seq, fmax=fmax, max_steps=max_steps)
    except _TORCHSIM_PROBE_ERRORS as exc:
        if is_cuda_oom(exc):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        logger.debug("Batched LBFGS unavailable; caller should fall back: %s", exc)
        return None


class TorchSimBatchMixin:
    """Shared TorchSim batch probe / calculate_batch for ML potentials."""

    _torchsim_model: Any | None
    _torchsim_probe_failed: bool
    _supports_batch_evaluation: bool
    _torchsim_wrapper_module: str | None = None

    def _init_torchsim_batch_state(self) -> None:
        self._torchsim_model = None
        self._torchsim_probe_failed = False

    def _torchsim_batch_allowed(self) -> bool:
        """Override to disable TorchSim batching (e.g. UMA+D3)."""
        return True

    def _torchsim_dependencies_available(self) -> bool:
        """Return True if TorchSim and backend wrapper packages exist without loading weights."""
        if not deps.has("torch"):
            return False
        if _TORCH_SIM is None and not deps.has("torch_sim"):
            return False
        backend_name = getattr(self, "backend", None)
        if (
            isinstance(backend_name, str)
            and backend_name
            and backend_name != "generic"
            and not deps.has(backend_name)
        ):
            return False
        wrapper_mod = self._torchsim_wrapper_module
        return not (wrapper_mod is not None and _TORCH_SIM is None and not deps.has(wrapper_mod))

    def _prepare_batch_atoms(self, atoms_list: Sequence[Atoms]) -> None:
        """Prepare atoms before a packed forward (charge/spin, etc.)."""
        prepare_one = getattr(self, "_prepare_atoms_charge_spin", None)
        if callable(prepare_one):
            for atoms in atoms_list:
                prepare_one(atoms)

    def _build_torchsim_model(self) -> Any:
        raise NotImplementedError

    def get_torchsim_model(self) -> Any | None:
        if not self._torchsim_batch_allowed():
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
        try:
            self._torchsim_model = self._build_torchsim_model()
            self._supports_batch_evaluation = True
            return self._torchsim_model
        except _TORCHSIM_PROBE_ERRORS as exc:
            logger.debug("%s TorchSim model unavailable: %s", type(self).__name__, exc)
            self._torchsim_probe_failed = True
            self._supports_batch_evaluation = False
            return None

    @property
    def supports_batch_evaluation(self) -> bool:
        if not self._torchsim_batch_allowed():
            return False
        if self._torchsim_probe_failed:
            return False
        if self._torchsim_model is not None or self._supports_batch_evaluation:
            return True
        return self._torchsim_dependencies_available()

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        atoms = list(atoms_list)
        self._prepare_batch_atoms(atoms)
        return calculate_batch_via_torchsim(self, atoms, properties)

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

from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.core.exceptions import DependencyError
from famex.utils.calculation_errors import CALCULATION_ERRORS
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
        peak_bytes = max(int(float(measure_model_memory_forward(state, model)) * (1024**3)), 1)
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
            estimated / (1024**3),
            free / (1024**3),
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
        if adjust is not None:
            adjust(atoms, forces_out)
    return forces_out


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
        payload: dict[str, Any] = {k: v for k, v in raw_payload.items() if k in requested}
        if "energy" in payload and payload["energy"] is not None:
            payload["energy"] = apply_ase_energy_constraints(atoms, float(payload["energy"]))
        if payload.get("forces") is not None:
            payload["forces"] = apply_ase_force_constraints(atoms, np.asarray(payload["forces"]))
        results.append(payload)
    potential.atoms = None
    potential.results = {}
    if hasattr(potential, "_results_atoms_copy"):
        potential._results_atoms_copy = None
    if hasattr(potential, "_results_charge_mult"):
        potential._results_charge_mult = None
    return results


def atoms_to_sim_state(atoms_list: list[Atoms], device: Any, dtype: Any) -> Any:
    """Build a TorchSim ``SimState`` with per-system charge and spin extras."""
    ts = try_import_torch_sim()
    if ts is None:
        raise DependencyError(
            "torch-sim",
            "packed batch evaluation",
            "pip install torch-sim",
        ) from _TORCH_SIM_IMPORT_ERROR

    for atoms in atoms_list:
        charge, spin = extract_charge_spin_from_atoms(atoms, default_charge=0, default_spin=1)
        ensure_atoms_charge_spin(atoms, charge, spin, overwrite=False)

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

    return ts.io.atoms_to_state(atoms_list, **convert_kwargs)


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
) -> list[dict[str, Any]]:
    """Run one packed model forward and return per-system property dicts."""
    if not atoms_list:
        return []

    requested = set(properties) if properties is not None else {"energy", "forces"}
    state = atoms_to_sim_state(
        atoms_list,
        device=getattr(model, "device", None),
        dtype=getattr(model, "dtype", None),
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
    for atoms, energy_i, forces_i in zip(atoms_list, energy_np, forces_list, strict=True):
        entry: dict[str, Any] = {}
        if "energy" in requested:
            entry["energy"] = apply_ase_energy_constraints(atoms, float(energy_i))
        if "forces" in requested:
            entry["forces"] = apply_ase_force_constraints(atoms, forces_i)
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
            "pip install torch-sim",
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
    for system_i, atoms in enumerate(atoms_list):
        out_atoms = atoms.copy()
        out_atoms.set_positions(positions[system_idx == system_i])
        if atoms.calc is not None:
            out_atoms.calc = atoms.calc
        optimized.append(out_atoms)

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

    step_attr: Any = getattr(final_state, "n_iter", None)
    if step_attr is None:
        step_attr = getattr(final_state, "step", None)
    if step_attr is None:
        step_attr = max_steps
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
    if len(converged_flags) != len(atoms_list):
        converged_flags = [False] * len(atoms_list)
    if len(steps_taken) != len(atoms_list):
        steps_taken = [max_steps] * len(atoms_list)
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

    try:
        results = forward_energies_forces(model, atoms, properties=props_seq)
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
    seen: set[int] = set()
    current = calculator
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        getter = getattr(current, "get_torchsim_model", None)
        if callable(getter):
            model = getter()
            if model is not None:
                return model
        model = getattr(current, "_torchsim_model", None)
        if model is not None:
            return model
        current = getattr(current, "calculator", None)
    return None


def _prepare_calculator_batch_atoms(calculator: Any, atoms_list: Sequence[Atoms]) -> None:
    """Invoke ``_prepare_batch_atoms`` on ``calculator`` or a wrapped potential."""
    seen: set[int] = set()
    current = calculator
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        prepare = getattr(current, "_prepare_batch_atoms", None)
        if callable(prepare):
            prepare(atoms_list)
            return
        current = getattr(current, "calculator", None)


def _has_active_symmetry_wrapper(calculator: Any) -> bool:
    """Return True if ``calculator`` or a nested wrapper projects forces by symmetry."""
    seen: set[int] = set()
    current = calculator
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        symmetry = vars(current).get("molecular_symmetry") if hasattr(current, "__dict__") else None
        if symmetry is None and not hasattr(current, "calculator"):
            symmetry = getattr(current, "molecular_symmetry", None)
        if getattr(symmetry, "should_project", False):
            return True
        current = getattr(current, "calculator", None)
    return False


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
        logger.debug("Batched LBFGS unavailable; caller should fall back: %s", exc)
        return None


class TorchSimBatchMixin:
    """Shared TorchSim batch probe / calculate_batch for ML potentials."""

    _torchsim_model: Any | None
    _torchsim_probe_failed: bool
    _supports_batch_evaluation: bool

    def _init_torchsim_batch_state(self) -> None:
        self._torchsim_model = None
        self._torchsim_probe_failed = False

    def _torchsim_batch_allowed(self) -> bool:
        """Override to disable TorchSim batching (e.g. UMA+D3)."""
        return True

    def _prepare_batch_atoms(self, atoms_list: Sequence[Atoms]) -> None:
        """Prepare atoms before a packed forward (charge/spin, etc.)."""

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
        if self._supports_batch_evaluation:
            return True
        if self._torchsim_probe_failed:
            return False
        return self.get_torchsim_model() is not None

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        atoms = list(atoms_list)
        self._prepare_batch_atoms(atoms)
        return calculate_batch_via_torchsim(self, atoms, properties)

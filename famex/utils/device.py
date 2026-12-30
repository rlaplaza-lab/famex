"""Device detection, normalization, and CUDA/tensor helpers for FAMEX."""

from __future__ import annotations

import contextlib
import gc
import re
import sys
import threading
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from famex.backends.constants import (
    BACKEND_MOCK,
    BACKEND_SO3LR,
    CPU_ONLY_BACKENDS,
)
from famex.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Iterator

BYTES_PER_MB: int = 1024 * 1024
BYTES_PER_GB: int = 1024**3
_CUDA_INDEX_PATTERN = re.compile(r"^cuda:(\d+)$")


def tensor_to_numpy(value: Any, *, dtype: Any = np.float64) -> NDArray[Any]:
    """Convert a PyTorch tensor or array-like to a NumPy array without autograd ties."""
    raw = value.detach().cpu().numpy() if hasattr(value, "detach") else value
    return np.asarray(raw, dtype=dtype)


def is_cuda_device(device: Any) -> bool:
    """Return True if ``device`` names or represents a CUDA/GPU device."""
    if device is None:
        return False
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str):
        return dev_type.lower() == "cuda"
    text = str(device).strip().lower()
    return text in {"gpu", "cuda"} or bool(_CUDA_INDEX_PATTERN.match(text))


def normalize_device(device: str) -> str:
    """Normalize ``gpu`` / ``cuda`` / ``cuda:N`` / ``cpu`` to ``cpu``, ``cuda``, or ``cuda:N``."""
    normalized = device.strip().lower()
    if not normalized:
        raise ConfigurationError("Device cannot be blank")
    if normalized == "gpu":
        return "cuda"
    if normalized in {"cpu", "cuda"}:
        return normalized
    match = _CUDA_INDEX_PATTERN.match(normalized)
    if match is not None:
        return f"cuda:{int(match.group(1))}"
    raise ConfigurationError(f"Unknown device: {device!r}")


class _CudaAvailabilityProbe:
    """Cache successful PyTorch CUDA checks without pinning transient errors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached: bool | None = None
        self._generation: int = 0

    def __call__(self) -> bool:
        with self._lock:
            if self._cached is not None:
                return self._cached
            gen = self._generation
        try:
            from famex.backends.dependencies import deps

            if not deps.has("torch"):
                return False
            available = bool(deps.get("torch").cuda.is_available())
        except (ImportError, RuntimeError, AttributeError):
            return False
        with self._lock:
            if self._generation == gen:
                self._cached = available
        return available

    def cache_clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._cached = None


is_cuda_available = _CudaAvailabilityProbe()


def safe_torch_cuda_int(cuda: Any, attr: str, default: int | None = None) -> int | None:
    fn = getattr(cuda, attr, None)
    if callable(fn):
        raw = fn()
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    return default


def _get_jax_module() -> Any | None:
    """Return the JAX module via ``deps`` (with ``sys.modules`` fallback), or ``None``."""
    from famex.backends.dependencies import deps

    jax_mod = deps.get("jax")
    return jax_mod if jax_mod is not None else sys.modules.get("jax")


def _get_jax_devices(jax_mod: Any | None = None, backend_name: str = "gpu") -> list[Any] | None:
    """Return JAX devices for ``backend_name``, or ``None`` if JAX is missing or probing fails."""
    try:
        mod = _get_jax_module() if jax_mod is None else jax_mod
        return list(mod.devices(backend_name)) if mod is not None else None
    except (ImportError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def resolve_jax_device(device: str) -> Any:
    """Resolve a device string (``'cpu'``, ``'cuda'``, ``'cuda:N'``) to a JAX device object."""
    normalized = normalize_device(device)
    jax_mod = _get_jax_module()
    is_gpu = normalized.startswith("cuda")
    if jax_mod is None:
        if is_gpu:
            raise ConfigurationError(
                f"Requested CUDA device '{normalized}', but JAX is not installed."
            )
        return None
    devices = _get_jax_devices(jax_mod, "gpu" if is_gpu else "cpu") or []
    if not devices:
        if is_gpu:
            raise ConfigurationError(
                f"Requested CUDA device '{normalized}', "
                "but no JAX GPU devices are available. Use device='cpu'."
            )
        return None
    idx = parse_cuda_device_index(normalized) or 0
    if idx >= len(devices):
        raise ConfigurationError(
            f"Requested CUDA device '{normalized}' (index {idx}), "
            f"but JAX reports only {len(devices)} GPU device(s)."
        )
    return devices[idx]


@contextlib.contextmanager
def jax_device_context(device: str | None = None, *, resolved: Any = None) -> Iterator[None]:
    """Bind JAX execution to a device string (``'cpu'``/``'cuda:N'``) or pre-resolved JAX device."""
    jax_mod = _get_jax_module()
    if jax_mod is None:
        yield
        return
    target = (
        resolved
        if resolved is not None
        else (resolve_jax_device(device) if device is not None else None)
    )
    if target is None:
        yield
        return
    with jax_mod.default_device(target):
        yield


def release_cuda_cache(*, run_gc: bool = True) -> None:
    """Best-effort GC + PyTorch CUDA cache release without importing torch eagerly."""
    if run_gc:
        gc.collect()
    torch_mod = sys.modules.get("torch")
    cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda is None:
        return
    with contextlib.suppress(RuntimeError, AttributeError):
        if callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()


def free_cuda_memory_bytes(device: Any) -> int | None:
    """Return currently free CUDA memory in bytes for ``device``, or ``None``."""
    if not is_cuda_device(device):
        return None
    try:
        from famex.backends.dependencies import deps

        torch_mod = deps.get("torch")
        if torch_mod is None or not torch_mod.cuda.is_available():
            return None
        target = normalize_device(device) if isinstance(device, str) else device
        free_bytes, _total_bytes = torch_mod.cuda.mem_get_info(target)
        return int(free_bytes)
    except (ImportError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if ``exc`` is a PyTorch CUDA out-of-memory error."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cudnn" in msg)


def _validate_torch_cuda_index(cuda: Any, device: str, idx: int) -> None:
    raw_count = safe_torch_cuda_int(cuda, "device_count")
    if raw_count is not None and (raw_count <= 0 or idx >= raw_count):
        raise ConfigurationError(
            f"Requested CUDA device '{device}' (index {idx}), "
            f"but PyTorch reports only {raw_count} CUDA device(s)."
        )


def torch_cuda_device_context(device: str) -> contextlib.AbstractContextManager[Any]:
    """Return a PyTorch ``cuda.device(idx)`` context manager when ``device`` is ``cuda:N``."""
    idx = parse_cuda_device_index(device)
    if idx is None:
        return contextlib.nullcontext()
    from famex.backends.dependencies import deps

    torch_mod = deps.get("torch")
    cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    is_avail = getattr(cuda, "is_available", None)
    if (
        cuda is None
        or not callable(getattr(cuda, "device", None))
        or (callable(is_avail) and not bool(is_avail()))
    ):
        return contextlib.nullcontext()
    _validate_torch_cuda_index(cuda, device, idx)
    return cast(contextlib.AbstractContextManager[Any], cuda.device(idx))


def validate_cuda_device(device: str, *, backend: str | None = None) -> str:
    """Validate an explicit device string, checking CUDA availability and GPU index bounds."""
    normalized = normalize_device(device)
    if not normalized.startswith("cuda"):
        return normalized
    backend_key = (backend or "").strip().lower()
    if backend_key == BACKEND_MOCK:
        return normalized

    idx = parse_cuda_device_index(normalized)
    if backend_key == BACKEND_SO3LR:
        resolve_jax_device(normalized)
        return normalized

    if not is_cuda_available():
        raise ConfigurationError(
            f"Requested CUDA device '{normalized}', but CUDA is not available. "
            "Use device='cpu' or omit device to fall back to CPU."
        )
    if idx is not None:
        from famex.backends.dependencies import deps

        torch_mod = deps.get("torch")
        _validate_torch_cuda_index(getattr(torch_mod, "cuda", None), normalized, idx)
    return normalized


def get_optimal_device(device: str | None = None, *, backend: str | None = None) -> str:
    """Return validated ``device`` if set, otherwise auto-select ``cuda`` or ``cpu``."""
    if device is not None and device.strip():
        return validate_cuda_device(device, backend=backend)
    backend_key = (backend or "").strip().lower()
    if backend_key == BACKEND_SO3LR:
        return "cuda" if bool(_get_jax_devices()) else "cpu"
    return "cuda" if is_cuda_available() else "cpu"


def resolve_backend_device(backend: str | None, device: str | None = None) -> str:
    """Resolve and validate device for a backend; CPU-only backends reject CUDA requests."""
    backend_key = (backend or "").strip().lower()
    if backend_key in CPU_ONLY_BACKENDS:
        if device is not None and device.strip() and normalize_device(device).startswith("cuda"):
            raise ConfigurationError(
                f"Backend '{backend_key}' does not support CUDA. "
                "Use device='cpu' or omit device to run on CPU."
            )
        return "cpu"
    return get_optimal_device(device, backend=backend_key or None)


def parse_cuda_device_index(device: str) -> int | None:
    """Return integer CUDA device index for ``'cuda:N'``, or ``None`` otherwise."""
    match = _CUDA_INDEX_PATTERN.match(device.strip().lower())
    return int(match.group(1)) if match is not None else None


def torch_cuda_memory_stats(
    device_index: int | None = None,
) -> tuple[float | None, float | None, float | None, int | None]:
    """Return ``(allocated_mb, percent, reserved_mb, device_count)`` when PyTorch CUDA is active."""
    try:
        from famex.backends.dependencies import deps

        torch_mod = sys.modules["torch"] if "torch" in sys.modules else deps.get("torch")
        if torch_mod is None or not torch_mod.cuda.is_available():
            return None, None, None, None
        cuda = torch_mod.cuda
        idx = (
            device_index
            if device_index is not None
            else (safe_torch_cuda_int(cuda, "current_device", 0) or 0)
        )
        allocated = cuda.memory_allocated(idx)
        gpu_mb = allocated / BYTES_PER_MB
        raw_total = getattr(cuda.get_device_properties(idx), "total_memory", 0)
        total_mem = (
            raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) else 0
        )
        gpu_percent = (allocated / total_mem) * 100 if total_mem > 0 else None
        return (
            gpu_mb,
            gpu_percent,
            cuda.memory_reserved(idx) / BYTES_PER_MB,
            safe_torch_cuda_int(cuda, "device_count"),
        )
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        return None, None, None, None


def _torch_cuda_info(device_index: int | None = None) -> tuple[bool, str | None, int | None]:
    try:
        from famex.backends.dependencies import deps

        if not deps.has("torch"):
            return False, None, None
        cuda = deps.get("torch").cuda
        if not cuda.is_available():
            return False, None, None
        if device_index is None:
            idx = safe_torch_cuda_int(cuda, "current_device", 0) or 0
        else:
            raw_count = safe_torch_cuda_int(cuda, "device_count")
            if raw_count is not None and device_index >= raw_count:
                return False, None, None
            idx = device_index
        return True, cuda.get_device_name(idx), cuda.get_device_properties(idx).total_memory
    except (ImportError, RuntimeError, AttributeError, AssertionError, ValueError):
        return False, None, None


def _jax_gpu_info(device_index: int | None = None) -> tuple[bool, str | None, int | None]:
    gpus = _get_jax_devices()
    if not gpus:
        return False, None, None
    idx = 0 if device_index is None else device_index
    if idx >= len(gpus):
        return False, None, None
    gpu = gpus[idx]
    return True, str(getattr(gpu, "device_kind", None) or gpu), None


def get_device_info(device: str, *, backend: str | None = None) -> dict[str, Any]:
    """Return a dict with device / CUDA availability details."""
    device = normalize_device(device)
    info: dict[str, Any] = {
        "device": device,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory": None,
    }
    if device.startswith("cuda"):
        device_index = parse_cuda_device_index(device)
        if (backend or "").strip().lower() == BACKEND_SO3LR:
            available, gpu_name, memory = _jax_gpu_info(device_index)
        else:
            available, gpu_name, memory = _torch_cuda_info(device_index)
            if not available and backend is None:
                available, gpu_name, memory = _jax_gpu_info(device_index)
        info["cuda_available"] = available
        info["gpu_name"] = gpu_name
        info["gpu_memory"] = memory
    return info

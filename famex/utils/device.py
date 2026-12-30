"""Device detection, normalization, and CUDA/tensor helpers for FAMEX."""

from __future__ import annotations

import contextlib
import gc
import re
import sys
import threading
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from famex.backends.constants import BACKEND_MOCK, BACKEND_SO3LR, CPU_ONLY_BACKENDS
from famex.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Iterator

BYTES_PER_MB: int = 1024 * 1024
BYTES_PER_GB: int = 1024**3
_CUDA_INDEX_PATTERN = re.compile(r"^cuda:(\d+)$")


class _CachedProbe(Protocol):
    def __call__(self) -> bool: ...
    def cache_clear(self) -> None: ...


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
    if (match := _CUDA_INDEX_PATTERN.match(normalized)) is not None:
        return f"cuda:{int(match.group(1))}"
    raise ConfigurationError(f"Unknown device: {device!r}")


def parse_cuda_device_index(device: str) -> int | None:
    """Return integer CUDA device index for ``'cuda:N'``, or ``None`` otherwise."""
    match = _CUDA_INDEX_PATTERN.match(device.strip().lower())
    return int(match.group(1)) if match is not None else None


_cuda_avail_lock = threading.Lock()
_cuda_avail_state: list[Any] = [None, 0]  # [cached_bool_or_None, generation]


def _clear_cuda_availability_cache() -> None:
    with _cuda_avail_lock:
        _cuda_avail_state[0] = None
        _cuda_avail_state[1] += 1


def _probe_cuda_available() -> bool:
    """Cache successful PyTorch CUDA checks without pinning transient errors."""
    with _cuda_avail_lock:
        if _cuda_avail_state[0] is not None:
            return bool(_cuda_avail_state[0])
        gen = _cuda_avail_state[1]
    try:
        from famex.backends.dependencies import deps

        if not deps.has("torch"):
            return False
        available = bool(deps.get("torch").cuda.is_available())
    except (ImportError, RuntimeError, AttributeError):
        return False
    with _cuda_avail_lock:
        if _cuda_avail_state[1] == gen:
            _cuda_avail_state[0] = available
    return available


_probe_cuda_available.cache_clear = _clear_cuda_availability_cache  # type: ignore[attr-defined]
is_cuda_available: _CachedProbe = cast(_CachedProbe, _probe_cuda_available)


def _cuda_int(cuda: Any, attr: str, default: int | None = None) -> int | None:
    fn = getattr(cuda, attr, None)
    raw = fn() if callable(fn) else None
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else default


def _active_torch_cuda(
    device_index: int | None = None,
    *,
    validate_bounds: bool = False,
    device_label: str | None = None,
    prefer_sys_modules: bool = False,
) -> tuple[Any, int] | None:
    """Return ``(torch.cuda, resolved_index)`` when PyTorch CUDA is active, else ``None``."""
    from famex.backends.dependencies import deps

    torch_mod = (
        sys.modules["torch"] if prefer_sys_modules and "torch" in sys.modules else deps.get("torch")
    )
    cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    is_avail = getattr(cuda, "is_available", None)
    if cuda is None or not callable(is_avail) or not bool(is_avail()):
        return None
    if device_index is None:
        return cuda, (_cuda_int(cuda, "current_device", 0) or 0)
    raw_count = _cuda_int(cuda, "device_count")
    if raw_count is not None and (raw_count <= 0 or device_index >= raw_count):
        if validate_bounds:
            label = device_label or f"cuda:{device_index}"
            raise ConfigurationError(
                f"Requested CUDA device '{label}' (index {device_index}), "
                f"but PyTorch reports only {raw_count} CUDA device(s)."
            )
        return None
    return cuda, device_index


def _get_jax_module() -> Any | None:
    from famex.backends.dependencies import deps

    jax_mod = deps.get("jax")
    return jax_mod if jax_mod is not None else sys.modules.get("jax")


def _get_jax_devices(jax_mod: Any | None = None, backend_name: str = "gpu") -> list[Any] | None:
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
    target = (
        resolved
        if resolved is not None
        else (resolve_jax_device(device) if jax_mod is not None and device is not None else None)
    )
    if jax_mod is None or target is None:
        yield
        return
    with jax_mod.default_device(target):
        yield


def release_cuda_cache(*, run_gc: bool = True) -> None:
    """Best-effort GC + PyTorch CUDA cache release without importing torch eagerly."""
    if run_gc:
        gc.collect()
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is None:
        return
    with contextlib.suppress(RuntimeError, AttributeError):
        if callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            if callable(empty_cache := getattr(cuda, "empty_cache", None)):
                empty_cache()


def free_cuda_memory_bytes(device: Any) -> int | None:
    """Return currently free CUDA memory in bytes for ``device``, or ``None``."""
    if not is_cuda_device(device):
        return None
    with contextlib.suppress(ImportError, RuntimeError, AttributeError, ValueError, TypeError):
        if (active := _active_torch_cuda()) is not None:
            target = normalize_device(device) if isinstance(device, str) else device
            return int(active[0].mem_get_info(target)[0])
    return None


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if ``exc`` is a PyTorch CUDA out-of-memory error."""
    oom_cls = getattr(getattr(sys.modules.get("torch"), "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cudnn" in msg)


def torch_cuda_device_context(device: str) -> contextlib.AbstractContextManager[Any]:
    """Return a PyTorch ``cuda.device(idx)`` context manager when ``device`` is ``cuda:N``."""
    idx = parse_cuda_device_index(device)
    if idx is None:
        return contextlib.nullcontext()
    active = _active_torch_cuda(idx, validate_bounds=True, device_label=device)
    if active is None or not callable(getattr(active[0], "device", None)):
        return contextlib.nullcontext()
    return cast(contextlib.AbstractContextManager[Any], active[0].device(active[1]))


def validate_cuda_device(device: str, *, backend: str | None = None) -> str:
    """Validate an explicit device string, checking CUDA availability and GPU index bounds."""
    normalized = normalize_device(device)
    if not normalized.startswith("cuda"):
        return normalized
    backend_key = (backend or "").strip().lower()
    if backend_key == BACKEND_MOCK:
        return normalized
    if backend_key == BACKEND_SO3LR:
        resolve_jax_device(normalized)
        return normalized
    if not is_cuda_available():
        raise ConfigurationError(
            f"Requested CUDA device '{normalized}', but CUDA is not available. "
            "Use device='cpu' or omit device to fall back to CPU."
        )
    if (idx := parse_cuda_device_index(normalized)) is not None:
        _active_torch_cuda(idx, validate_bounds=True, device_label=normalized)
    return normalized


def get_optimal_device(device: str | None = None, *, backend: str | None = None) -> str:
    """Return validated ``device`` if set, otherwise auto-select ``cuda`` or ``cpu``."""
    if device is not None and device.strip():
        return validate_cuda_device(device, backend=backend)
    if (backend or "").strip().lower() == BACKEND_SO3LR:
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


def torch_cuda_memory_stats(
    device_index: int | None = None,
) -> tuple[float | None, float | None, float | None, int | None]:
    """Return ``(allocated_mb, percent, reserved_mb, device_count)`` when PyTorch CUDA is active."""
    with contextlib.suppress(ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        active = _active_torch_cuda(device_index, prefer_sys_modules=True)
        if active is None:
            return None, None, None, None
        cuda, idx = active
        allocated = cuda.memory_allocated(idx)
        raw_total = getattr(cuda.get_device_properties(idx), "total_memory", 0)
        total = raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) else 0
        return (
            allocated / BYTES_PER_MB,
            (allocated / total) * 100 if total > 0 else None,
            cuda.memory_reserved(idx) / BYTES_PER_MB,
            _cuda_int(cuda, "device_count"),
        )
    return None, None, None, None


def get_device_info(device: str, *, backend: str | None = None) -> dict[str, Any]:
    """Return a dict with device / CUDA availability details."""
    device = normalize_device(device)
    info: dict[str, Any] = {
        "device": device,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory": None,
    }
    if not device.startswith("cuda"):
        return info
    device_index = parse_cuda_device_index(device)
    backend_key = (backend or "").strip().lower()
    if backend_key != BACKEND_SO3LR:
        with contextlib.suppress(
            ImportError, RuntimeError, AttributeError, AssertionError, ValueError
        ):
            from famex.backends.dependencies import deps

            if deps.has("torch") and (active := _active_torch_cuda(device_index)) is not None:
                cuda, idx = active
                info.update(
                    cuda_available=True,
                    gpu_name=cuda.get_device_name(idx),
                    gpu_memory=cuda.get_device_properties(idx).total_memory,
                )
                return info
    if backend_key == BACKEND_SO3LR or backend is None:
        gpus = _get_jax_devices()
        idx = 0 if device_index is None else device_index
        if gpus and idx < len(gpus):
            info.update(
                cuda_available=True,
                gpu_name=str(getattr(gpus[idx], "device_kind", None) or gpus[idx]),
            )
    return info

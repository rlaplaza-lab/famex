"""Device detection and normalization for FAMEX."""

from __future__ import annotations

import re
from functools import lru_cache

from famex.backends.constants import BACKEND_PYSCF, BACKEND_TBLITE
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

CPU_ONLY_BACKENDS: frozenset[str] = frozenset({BACKEND_TBLITE, BACKEND_PYSCF})
BYTES_PER_MB: int = 1024 * 1024
BYTES_PER_GB: int = 1024**3
_CUDA_INDEX_PATTERN = re.compile(r"^cuda:(\d+)$")


def normalize_device(device: str) -> str:
    """Normalize ``gpu`` / ``cuda`` / ``cuda:N`` / ``cpu`` to ``cpu``, ``cuda``, or ``cuda:N``."""
    normalized = device.strip().lower()
    if not normalized:
        raise ValueError("Device cannot be blank")
    if normalized == "gpu":
        return "cuda"
    if normalized in {"cpu", "cuda"}:
        return normalized
    match = _CUDA_INDEX_PATTERN.match(normalized)
    if match is not None:
        return f"cuda:{int(match.group(1))}"
    raise ValueError(f"Unknown device: {device!r}")


@lru_cache(maxsize=1)
def is_cuda_available() -> bool:
    """Return whether CUDA is available via PyTorch."""
    try:
        from famex.backends.dependencies import deps

        if deps.has("torch"):
            return bool(deps.get("torch").cuda.is_available())
    except (ImportError, RuntimeError, AttributeError):
        pass
    return False


def get_optimal_device(device: str | None = None) -> str:
    """Return ``device`` if set, otherwise auto-select ``cuda`` or ``cpu``."""
    if device is not None and device.strip():
        return normalize_device(device)
    return "cuda" if is_cuda_available() else "cpu"


def _requests_cuda(device: str | None) -> bool:
    if device is None or not device.strip():
        return False
    return normalize_device(device).startswith("cuda")


def resolve_backend_device(backend: str | None, device: str | None = None) -> str:
    """Resolve device for a backend; CPU-only backends reject CUDA requests."""
    backend_key = (backend or "").strip().lower()
    if backend_key in CPU_ONLY_BACKENDS:
        if _requests_cuda(device):
            raise ValueError(
                f"Backend '{backend_key}' does not support CUDA. "
                "Use device='cpu' or omit device to run on CPU."
            )
        return "cpu"
    return get_optimal_device(device)


def _parse_cuda_device_index(device: str) -> int | None:
    match = _CUDA_INDEX_PATTERN.match(device)
    if match is not None:
        return int(match.group(1))
    return None


def _torch_cuda_info(device_index: int | None = None) -> tuple[bool, str | None, int | None]:
    try:
        from famex.backends.dependencies import deps

        if not deps.has("torch"):
            return False, None, None
        torch = deps.get("torch")
        if not torch.cuda.is_available():
            return False, None, None
        if device_index is None:
            current_fn = getattr(torch.cuda, "current_device", None)
            raw_current = current_fn() if callable(current_fn) else 0
            idx = (
                raw_current
                if isinstance(raw_current, int) and not isinstance(raw_current, bool)
                else 0
            )
        else:
            count_fn = getattr(torch.cuda, "device_count", None)
            raw_count = count_fn() if callable(count_fn) else None
            if (
                isinstance(raw_count, int)
                and not isinstance(raw_count, bool)
                and device_index >= raw_count
            ):
                return False, None, None
            idx = device_index
        return (
            True,
            torch.cuda.get_device_name(idx),
            torch.cuda.get_device_properties(idx).total_memory,
        )
    except (ImportError, RuntimeError, AttributeError, AssertionError, ValueError):
        return False, None, None


def print_device_info(device: str) -> None:
    """Log the requested device; does not resolve or switch devices."""
    device = normalize_device(device)
    if not device.startswith("cuda"):
        logger.info("Using CPU device")
        return
    available, gpu_name, _memory = _torch_cuda_info(_parse_cuda_device_index(device))
    if available:
        logger.info("Using CUDA device (%s): %s", device, gpu_name)
    else:
        logger.warning("CUDA device %s requested but not available", device)


def get_device_info(device: str) -> dict:
    """Return a dict with device / CUDA availability details."""
    device = normalize_device(device)
    info: dict = {
        "device": device,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory": None,
    }
    if device.startswith("cuda"):
        available, gpu_name, memory = _torch_cuda_info(_parse_cuda_device_index(device))
        info["cuda_available"] = available
        info["gpu_name"] = gpu_name
        info["gpu_memory"] = memory
    return info

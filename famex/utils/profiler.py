"""Performance profiling system for FAMEX."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import Any, cast

from famex.backends.dependencies import deps
from famex.utils.device import (
    BYTES_PER_MB,
    is_cuda_available,
    is_cuda_device,
    parse_cuda_device_index,
    safe_torch_cuda_int,
)

# Minimum interval (s) between psutil.cpu_percent() polls to avoid sub-ms jitter.
_CPU_SAMPLE_INTERVAL_S = 0.01
_psutil: ModuleType | bool | None = None


def _get_psutil() -> ModuleType | None:
    """Import ``psutil`` lazily, caching unavailability."""
    global _psutil
    if _psutil is None:
        try:
            import psutil

            _psutil = psutil
        except ImportError:
            _psutil = False
    return None if _psutil is False else cast(ModuleType, _psutil)


def _psutil_error_types() -> tuple[type[BaseException], ...]:
    psutil = _get_psutil()
    base: tuple[type[BaseException], ...] = (OSError, AttributeError, RuntimeError)
    psutil_err = getattr(psutil, "Error", None) if psutil is not None else None
    if isinstance(psutil_err, type) and issubclass(psutil_err, BaseException):
        return (*base, psutil_err)
    return base


def _series_stats(values: list[float], initial: float, *, prefix: str = "") -> dict[str, float]:
    return {
        f"{prefix}initial_mb": initial,
        f"{prefix}peak_mb": max(values),
        f"{prefix}final_mb": values[-1],
        f"{prefix}delta_mb": values[-1] - initial,
        f"{prefix}avg_mb": sum(values) / len(values),
    }


@dataclass
class MemoryInfo:
    """Memory usage snapshot."""

    ram_mb: float
    gpu_mb: float | None = None
    ram_percent: float = 0.0
    gpu_percent: float | None = None


@dataclass
class TimingEntry:
    """Timing record for a named section."""

    name: str
    start_time: float
    end_time: float | None = None
    duration: float | None = None

    def finish(self) -> float:
        self.end_time = time.perf_counter()
        self.duration = self.end_time - self.start_time
        return self.duration


class PerformanceProfiler:
    """Tracks timing, memory usage, calculator calls, and resource utilization."""

    def __init__(self, *, device: str | None = None) -> None:
        self._lock = threading.Lock()
        self._timings: dict[str, list[TimingEntry]] = {}
        self._memory_snapshots: list[tuple[float, MemoryInfo]] = []
        self._calculator_calls: dict[str, int] = {
            "energy": 0,
            "forces": 0,
            "hessian": 0,
            "optimizer_steps": 0,
        }
        self._start_time = time.perf_counter()
        self._device_index = parse_cuda_device_index(device) if isinstance(device, str) else None
        self._gpu_available = (
            is_cuda_available() if (device is None or is_cuda_device(device)) else False
        )
        self._psutil_module: ModuleType | None = None
        self._process: Any = None
        self._cached_cpu_percent: float | None = None
        self._last_cpu_sample_time = self._start_time
        try:
            with self._lock:
                proc = self._get_process_locked()
            if proc is not None:
                proc.cpu_percent()
        except _psutil_error_types():
            self._process = None

        self._initial_memory = self._get_memory_info()
        self._memory_snapshots.append((self._start_time, self._initial_memory))

    def has_recorded_activity(self) -> bool:
        """Return whether timings, calculator calls, or extra snapshots were recorded."""
        with self._lock:
            return bool(
                self._timings
                or any(self._calculator_calls.values())
                or len(self._memory_snapshots) > 1
            )

    def _get_process_locked(self) -> Any | None:
        """Return cached ``psutil.Process``; caller must hold ``self._lock``."""
        psutil = _get_psutil()
        if psutil is None:
            return None
        if self._process is None or self._psutil_module is not psutil:
            self._psutil_module = psutil
            self._process = psutil.Process(os.getpid())
        return self._process

    def _read_gpu_memory(self) -> tuple[float | None, float | None, float | None, int | None]:
        """Return ``(allocated_mb, percent, reserved_mb, device_count)`` when CUDA is active."""
        if not self._gpu_available:
            return None, None, None, None
        try:
            torch = sys.modules["torch"] if "torch" in sys.modules else deps.get("torch")
            if torch is None or not torch.cuda.is_available():
                return None, None, None, None
            cuda = torch.cuda
            idx = (
                self._device_index
                if self._device_index is not None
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

    @staticmethod
    def _process_ram(process: Any) -> tuple[float, float]:
        return process.memory_info().rss / BYTES_PER_MB, process.memory_percent()

    def _get_memory_info(self) -> MemoryInfo:
        ram_mb = 0.0
        ram_percent = 0.0
        try:
            with self._lock:
                process = self._get_process_locked()
            if process is not None:
                ram_mb, ram_percent = self._process_ram(process)
        except _psutil_error_types():
            ram_mb = 0.0
            ram_percent = 0.0

        gpu_mb, gpu_percent, _, _ = self._read_gpu_memory()
        return MemoryInfo(
            ram_mb=ram_mb,
            gpu_mb=gpu_mb,
            ram_percent=ram_percent,
            gpu_percent=gpu_percent,
        )

    def snapshot_memory(self) -> MemoryInfo:
        """Take a snapshot of current memory usage."""
        memory_info = self._get_memory_info()
        with self._lock:
            self._memory_snapshots.append((time.perf_counter(), memory_info))
        return memory_info

    def increment_call(self, call_type: str, count: int = 1) -> None:
        """Increment call counter for a specific type."""
        with self._lock:
            self._calculator_calls[call_type] = self._calculator_calls.get(call_type, 0) + count

    @contextmanager
    def profile_section(self, name: str) -> Any:
        """Context manager for timing a code section."""
        timing = TimingEntry(name=name, start_time=time.perf_counter())
        try:
            yield timing
        finally:
            timing.finish()
            with self._lock:
                self._timings.setdefault(name, []).append(timing)

    def get_summary(self) -> dict[str, Any]:
        """Get comprehensive performance summary."""
        with self._lock:
            timings_snapshot = {name: list(entries) for name, entries in self._timings.items()}
            memory_snapshots = list(self._memory_snapshots)
            calculator_calls = dict(self._calculator_calls)

        timing_stats = {}
        for name, timings in timings_snapshot.items():
            durations = [t.duration for t in timings if t.duration is not None]
            if durations:
                total_dur = sum(durations)
                timing_stats[name] = {
                    "total_time": total_dur,
                    "count": len(durations),
                    "avg_time": total_dur / len(durations),
                    "min_time": min(durations),
                    "max_time": max(durations),
                }

        return {
            "total_time": time.perf_counter() - self._start_time,
            "timings": timing_stats,
            "memory": self._calculate_memory_stats(memory_snapshots),
            "calculator_calls": calculator_calls,
            "resources": self._calculate_resource_stats(),
            "gpu_available": self._gpu_available,
        }

    def _calculate_memory_stats(
        self,
        snapshots: list[tuple[float, MemoryInfo]] | None = None,
    ) -> dict[str, Any]:
        if snapshots is None:
            with self._lock:
                snapshots = list(self._memory_snapshots)
        ram_values = [snap.ram_mb for _, snap in snapshots]
        gpu_values = [snap.gpu_mb for _, snap in snapshots if snap.gpu_mb is not None]
        stats: dict[str, Any] = _series_stats(ram_values, self._initial_memory.ram_mb)
        stats["snapshots"] = len(snapshots)
        if gpu_values:
            initial_gpu = (
                self._initial_memory.gpu_mb
                if self._initial_memory.gpu_mb is not None
                else gpu_values[0]
            )
            stats.update(_series_stats(gpu_values, initial_gpu, prefix="gpu_"))
        return stats

    def _calculate_resource_stats(self) -> dict[str, Any]:
        try:
            with self._lock:
                process = self._get_process_locked()
                psutil = self._psutil_module
                if process is None or psutil is None:
                    return {"error": "psutil not available"}
                now = time.perf_counter()
                if (
                    self._cached_cpu_percent is None
                    or (now - self._last_cpu_sample_time) >= _CPU_SAMPLE_INTERVAL_S
                ):
                    self._cached_cpu_percent = float(process.cpu_percent())
                    self._last_cpu_sample_time = now
                cpu_percent = self._cached_cpu_percent
                proc_mb, proc_pct = self._process_ram(process)

            system_memory = psutil.virtual_memory()
            stats: dict[str, Any] = {
                "cpu_percent": cpu_percent,
                "process_memory_mb": proc_mb,
                "process_memory_percent": proc_pct,
                "system_memory_total_mb": system_memory.total / BYTES_PER_MB,
                "system_memory_available_mb": system_memory.available / BYTES_PER_MB,
                "system_memory_percent": system_memory.percent,
            }
            gpu_mb, _, gpu_reserved_mb, gpu_count = self._read_gpu_memory()
            if gpu_mb is not None:
                stats.update(
                    {
                        "gpu_memory_allocated_mb": gpu_mb,
                        "gpu_memory_cached_mb": gpu_reserved_mb,
                        "gpu_device_count": gpu_count,
                    }
                )
            return stats
        except _psutil_error_types():
            return {"error": "Could not calculate resource stats"}

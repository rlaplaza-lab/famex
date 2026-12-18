"""Performance profiling system for FAMEX.

This module provides comprehensive performance tracking capabilities including
timing, memory usage, calculator call counts, and GPU/CPU resource utilization.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import Any, cast

from famex.utils.device import BYTES_PER_MB, is_cuda_available


def _psutil_error_types() -> tuple[type[BaseException], ...]:
    psutil = _get_psutil()
    base: tuple[type[BaseException], ...] = (OSError, AttributeError, RuntimeError)
    psutil_err = getattr(psutil, "Error", None) if psutil is not None else None
    if isinstance(psutil_err, type) and issubclass(psutil_err, BaseException):
        return (*base, psutil_err)
    return base


_psutil: ModuleType | bool | None = None


def _get_psutil() -> ModuleType | None:
    """Get psutil module, importing it lazily."""
    global _psutil
    if _psutil is None:
        try:
            import psutil

            _psutil = psutil
        except ImportError:
            _psutil = False  # Mark as unavailable
    if _psutil is False:
        return None
    return cast(ModuleType, _psutil)


@dataclass
class MemoryInfo:
    """Memory usage information."""

    ram_mb: float
    gpu_mb: float | None = None
    ram_percent: float = 0.0
    gpu_percent: float | None = None


@dataclass
class TimingEntry:
    """Timing information for a specific operation."""

    name: str
    start_time: float
    end_time: float | None = None
    duration: float | None = None

    def finish(self) -> float:
        """Mark timing as finished and calculate duration."""
        self.end_time = time.perf_counter()
        self.duration = self.end_time - self.start_time
        return self.duration


class PerformanceProfiler:
    """Comprehensive performance profiler for FAMEX operations.

    Tracks timing, memory usage, calculator calls, and resource utilization
    with named timing contexts and fine-grained metrics.

    Example:
        profiler = PerformanceProfiler()
        with profiler.profile_section("optimization"):
            # Do optimization work
            profiler.increment_call("energy")
            profiler.snapshot_memory()

        summary = profiler.get_summary()

    """

    def __init__(self) -> None:
        """Initialize the profiler."""
        self._timings: dict[str, list[TimingEntry]] = {}
        self._memory_snapshots: list[tuple[float, MemoryInfo]] = []
        self._calculator_calls: dict[str, int] = {
            "energy": 0,
            "forces": 0,
            "hessian": 0,
            "optimizer_steps": 0,
        }
        self._start_time = time.perf_counter()

        # GPU detection (must be done before memory info)
        self._gpu_available = is_cuda_available()

        self._psutil_module: ModuleType | None = None
        self._process: Any = None
        self._activity_seq = 0
        self._cached_cpu_seq = -1
        self._cached_cpu_percent: float | None = None
        self._last_cpu_sample_time = self._start_time
        self._prime_process()

        self._initial_memory = self._get_memory_info()
        self._memory_snapshots.append((self._start_time, self._initial_memory))

    def has_recorded_activity(self) -> bool:
        """Return whether timings, calculator calls, or extra snapshots were recorded."""
        return bool(
            self._timings or any(self._calculator_calls.values()) or len(self._memory_snapshots) > 1
        )

    def _get_process(self) -> Any | None:
        """Return cached psutil.Process for current PID, refreshing if psutil changed."""
        psutil = _get_psutil()
        if psutil is None:
            return None
        if self._process is None or self._psutil_module is not psutil:
            self._psutil_module = psutil
            self._process = psutil.Process(os.getpid())
        return self._process

    def _prime_process(self) -> None:
        """Cache current process handle and prime CPU percent baseline."""
        try:
            process = self._get_process()
            if process is not None:
                process.cpu_percent()
        except _psutil_error_types():
            self._process = None

    def _get_memory_info(self) -> MemoryInfo:
        """Get current memory usage information."""
        ram_mb = 0.0
        ram_percent = 0.0
        try:
            process = self._get_process()
            if process is not None:
                ram_info = process.memory_info()
                ram_mb = ram_info.rss / BYTES_PER_MB  # Convert to MB
                ram_percent = process.memory_percent()
        except _psutil_error_types():
            ram_mb = 0.0
            ram_percent = 0.0

        gpu_mb = None
        gpu_percent = None

        if self._gpu_available:
            try:
                import torch

                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated()
                    gpu_mb = allocated / BYTES_PER_MB  # Convert to MB
                    props = torch.cuda.get_device_properties(torch.cuda.current_device())
                    raw_total = getattr(props, "total_memory", 0)
                    total_mem = (
                        raw_total
                        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
                        else 0
                    )
                    if total_mem > 0:
                        gpu_percent = (allocated / total_mem) * 100
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
                pass

        return MemoryInfo(
            ram_mb=ram_mb,
            gpu_mb=gpu_mb,
            ram_percent=ram_percent,
            gpu_percent=gpu_percent,
        )

    def snapshot_memory(self) -> MemoryInfo:
        """Take a snapshot of current memory usage."""
        memory_info = self._get_memory_info()
        current_time = time.perf_counter()
        self._memory_snapshots.append((current_time, memory_info))
        self._activity_seq += 1
        return memory_info

    def increment_call(self, call_type: str, count: int = 1) -> None:
        """Increment call counter for a specific type."""
        if call_type in self._calculator_calls:
            self._calculator_calls[call_type] += count
        else:
            self._calculator_calls[call_type] = count
        self._activity_seq += 1

    @contextmanager
    def profile_section(self, name: str) -> Any:
        """Context manager for timing a code section."""
        timing = TimingEntry(name=name, start_time=time.perf_counter())

        try:
            yield timing
        finally:
            timing.finish()
            if name not in self._timings:
                self._timings[name] = []
            self._timings[name].append(timing)
            self._activity_seq += 1

    def get_summary(self) -> dict[str, Any]:
        """Get comprehensive performance summary."""
        total_time = time.perf_counter() - self._start_time

        # Calculate timing statistics
        timing_stats = {}
        for name, timings in self._timings.items():
            if timings:
                durations = [t.duration for t in timings if t.duration is not None]
                if durations:
                    timing_stats[name] = {
                        "total_time": sum(durations),
                        "count": len(durations),
                        "avg_time": sum(durations) / len(durations),
                        "min_time": min(durations),
                        "max_time": max(durations),
                    }

        # Calculate memory statistics
        memory_stats = self._calculate_memory_stats()

        # Calculate call statistics
        call_stats = dict(self._calculator_calls)

        # Calculate resource utilization
        resource_stats = self._calculate_resource_stats()

        return {
            "total_time": total_time,
            "timings": timing_stats,
            "memory": memory_stats,
            "calculator_calls": call_stats,
            "resources": resource_stats,
            "gpu_available": self._gpu_available,
        }

    def _calculate_memory_stats(self) -> dict[str, Any]:
        """Calculate memory usage statistics."""
        if not self._memory_snapshots:
            return {}

        ram_values = [snapshot[1].ram_mb for snapshot in self._memory_snapshots]
        gpu_values = [
            snapshot[1].gpu_mb
            for snapshot in self._memory_snapshots
            if snapshot[1].gpu_mb is not None
        ]

        initial_ram = self._initial_memory.ram_mb
        initial_gpu = self._initial_memory.gpu_mb

        stats = {
            "initial_mb": initial_ram,
            "peak_mb": max(ram_values),
            "final_mb": ram_values[-1],
            "delta_mb": ram_values[-1] - initial_ram,
            "avg_mb": sum(ram_values) / len(ram_values),
            "snapshots": len(self._memory_snapshots),
        }

        if gpu_values:
            stats.update(
                {
                    "gpu_initial_mb": initial_gpu or 0,
                    "gpu_peak_mb": max(gpu_values),
                    "gpu_final_mb": gpu_values[-1],
                    "gpu_delta_mb": gpu_values[-1] - (initial_gpu or 0),
                    "gpu_avg_mb": sum(gpu_values) / len(gpu_values),
                },
            )

        return stats

    def _calculate_resource_stats(self) -> dict[str, Any]:
        """Calculate resource utilization statistics."""
        psutil = _get_psutil()
        if psutil is None:
            # psutil not available, return minimal stats
            return {"error": "psutil not available"}

        try:
            process = self._get_process()
            if process is None:
                return {"error": "psutil not available"}
            now = time.perf_counter()
            if self._cached_cpu_percent is None or (
                self._activity_seq != self._cached_cpu_seq
                and (now - self._last_cpu_sample_time) >= 0.01
            ):
                cpu_percent = float(process.cpu_percent())
                self._cached_cpu_percent = cpu_percent
                self._cached_cpu_seq = self._activity_seq
                self._last_cpu_sample_time = now
            else:
                cpu_percent = self._cached_cpu_percent

            stats = {
                "cpu_percent": cpu_percent,
                "process_memory_mb": process.memory_info().rss / BYTES_PER_MB,
                "process_memory_percent": process.memory_percent(),
            }

            # Add system-wide stats
            system_memory = psutil.virtual_memory()
            stats.update(
                {
                    "system_memory_total_mb": system_memory.total / BYTES_PER_MB,
                    "system_memory_available_mb": system_memory.available / BYTES_PER_MB,
                    "system_memory_percent": system_memory.percent,
                },
            )

            if self._gpu_available:
                try:
                    import torch

                    stats.update(
                        {
                            "gpu_memory_allocated_mb": (
                                torch.cuda.memory_allocated() / BYTES_PER_MB
                            ),
                            "gpu_memory_cached_mb": torch.cuda.memory_reserved() / BYTES_PER_MB,
                            "gpu_device_count": torch.cuda.device_count(),
                        },
                    )
                except (ImportError, RuntimeError, AttributeError):
                    pass

            return stats

        except _psutil_error_types():
            return {"error": "Could not calculate resource stats"}

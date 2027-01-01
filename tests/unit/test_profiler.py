from __future__ import annotations

import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from famex.utils.profiler import MemoryInfo, PerformanceProfiler, TimingEntry


@pytest.fixture
def synthetic_clock(monkeypatch: pytest.MonkeyPatch):
    """Patch time.perf_counter with a deterministic clock and return an advance(dt) helper."""
    state = {"t": 1000.0}

    def perf_counter() -> float:
        return state["t"]

    def advance(seconds: float) -> float:
        state["t"] += float(seconds)
        return state["t"]

    monkeypatch.setattr(time, "perf_counter", perf_counter)
    return advance


class TestPerformanceProfiler:
    def test_timing_entry_and_has_recorded_activity(self, synthetic_clock):
        entry = TimingEntry(name="test", start_time=time.perf_counter())
        assert entry.end_time is None
        assert entry.duration is None
        synthetic_clock(0.01)
        duration = entry.finish()
        assert duration == entry.duration == pytest.approx(0.01)

        p_calls = PerformanceProfiler()
        assert p_calls.has_recorded_activity() is False
        p_calls.increment_call("energy")
        assert p_calls.has_recorded_activity() is True

        p_sec = PerformanceProfiler()
        assert p_sec.has_recorded_activity() is False
        with p_sec.profile_section("step"):
            pass
        assert p_sec.has_recorded_activity() is True

        p_snap = PerformanceProfiler()
        assert p_snap.has_recorded_activity() is False
        p_snap.snapshot_memory()
        assert p_snap.has_recorded_activity() is True

    def test_increment_call_and_profile_sections(self, synthetic_clock):
        profiler = PerformanceProfiler()
        profiler.increment_call("energy")
        profiler.increment_call("energy", count=2)
        profiler.increment_call("custom_call", count=5)
        assert profiler._calculator_calls["energy"] == 3
        assert profiler._calculator_calls["custom_call"] == 5

        with profiler.profile_section("parent"), profiler.profile_section("child"):
            synthetic_clock(0.01)
        assert profiler._timings["parent"][0].duration == pytest.approx(0.01)
        assert profiler._timings["child"][0].duration == pytest.approx(0.01)

        with profiler.profile_section("outer"), profiler.profile_section("outer"):
            synthetic_clock(0.01)
        assert len(profiler._timings["outer"]) == 2

        with pytest.raises(ValueError, match="Test exception"):  # noqa: SIM117
            with profiler.profile_section("exception_test"):
                raise ValueError("Test exception")
        assert len(profiler._timings["exception_test"]) == 1

    def test_get_summary_timing_and_exact_memory_stats(self, synthetic_clock):
        snaps = iter(
            [
                MemoryInfo(ram_mb=100.0, gpu_mb=20.0),
                MemoryInfo(ram_mb=160.0, gpu_mb=80.0),
                MemoryInfo(ram_mb=130.0, gpu_mb=50.0),
            ]
        )
        with patch.object(PerformanceProfiler, "_get_memory_info", side_effect=snaps):
            profiler = PerformanceProfiler()
            profiler.increment_call("energy", count=5)
            profiler.increment_call("forces", count=3)

            for dt in (0.01, 0.02, 0.03):
                with profiler.profile_section("repeated"):
                    synthetic_clock(dt)
            profiler.snapshot_memory()
            synthetic_clock(0.01)
            profiler.snapshot_memory()

        # Snapshots have strictly monotonic timestamps.
        timestamps = [ts for ts, _ in profiler._memory_snapshots]
        assert len(timestamps) >= 3
        assert all(a < b for a, b in zip(timestamps, timestamps[1:], strict=False))

        summary = profiler.get_summary()
        assert summary["calculator_calls"]["energy"] == 5
        assert summary["calculator_calls"]["forces"] == 3

        timing_stats = summary["timings"]["repeated"]
        assert timing_stats["count"] == 3
        assert timing_stats["total_time"] == pytest.approx(0.06, rel=1e-9)
        assert timing_stats["avg_time"] == pytest.approx(0.02, rel=1e-9)
        assert timing_stats["min_time"] == pytest.approx(0.01, rel=1e-9)
        assert timing_stats["max_time"] == pytest.approx(0.03, rel=1e-9)

        mem = summary["memory"]
        assert mem["snapshots"] == 3
        assert mem["initial_mb"] == pytest.approx(100.0)
        assert mem["peak_mb"] == pytest.approx(160.0)
        assert mem["final_mb"] == pytest.approx(130.0)
        assert mem["delta_mb"] == pytest.approx(30.0)
        assert mem["avg_mb"] == pytest.approx(130.0)
        assert mem["gpu_initial_mb"] == pytest.approx(20.0)
        assert mem["gpu_peak_mb"] == pytest.approx(80.0)
        assert mem["gpu_final_mb"] == pytest.approx(50.0)
        assert mem["gpu_delta_mb"] == pytest.approx(30.0)
        assert mem["gpu_avg_mb"] == pytest.approx(50.0)
        assert profiler._calculate_memory_stats([]) == {"snapshots": 0}

    def test_calculate_resource_stats_and_psutil_caching(self, monkeypatch):
        mock_process = MagicMock()
        mock_process.cpu_percent.side_effect = [0.0, 42.5]
        mock_process.memory_info.return_value = MagicMock(rss=128 * 1024 * 1024)
        mock_process.memory_percent.return_value = 2.0
        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process
        mock_psutil.virtual_memory.return_value = MagicMock(
            total=16 * 1024**3, available=8 * 1024**3, percent=50.0
        )
        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name, default=None: mock_psutil if name == "psutil" else default,
        )

        profiler = PerformanceProfiler()
        # Process created once and primed with cpu_percent() in __init__.
        assert mock_psutil.Process.call_count == 1
        assert mock_process.cpu_percent.call_count == 1

        resource_stats = profiler.get_summary()["resources"]
        assert mock_psutil.Process.call_count == 1
        assert "error" not in resource_stats
        assert resource_stats["cpu_percent"] == pytest.approx(42.5)
        assert resource_stats["process_memory_mb"] == pytest.approx(128.0)
        assert resource_stats["system_memory_total_mb"] == pytest.approx(16 * 1024.0)

        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name, default=None: None if name == "psutil" else default,
        )
        assert PerformanceProfiler().get_summary()["resources"] == {"error": "psutil not available"}

    def test_gpu_detection_and_memory_tracking(self, monkeypatch):
        monkeypatch.setattr("famex.utils.profiler.is_cuda_available", lambda: True)
        gpu_prof = PerformanceProfiler(device="cuda:0")
        assert gpu_prof._gpu_available is True
        assert gpu_prof.get_summary()["gpu_available"] is True

        # Explicit CPU device must not probe CUDA availability.
        monkeypatch.setattr(
            "famex.utils.profiler.is_cuda_available",
            lambda: (_ for _ in ()).throw(AssertionError("should not probe CUDA on cpu")),
        )
        cpu_prof = PerformanceProfiler(device="cpu")
        assert cpu_prof._gpu_available is False
        assert cpu_prof.get_summary()["gpu_available"] is False

        mock_process = MagicMock()
        mock_process.memory_info.return_value = MagicMock(rss=64 * 1024 * 1024)
        mock_process.memory_percent.return_value = 1.0
        mock_psutil = MagicMock()
        mock_psutil.Process.return_value = mock_process
        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name, default=None: mock_psutil if name == "psutil" else default,
        )

        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.memory_allocated.return_value = 100 * 1024 * 1024
        mock_torch.cuda.current_device.return_value = 0
        mock_torch.cuda.get_device_properties.return_value = MagicMock(
            total_memory=200 * 1024 * 1024
        )
        monkeypatch.setitem(sys.modules, "torch", mock_torch)

        with patch.object(cpu_prof, "_gpu_available", True):
            memory_info = cpu_prof._get_memory_info()
        assert memory_info.ram_mb == 64.0
        assert memory_info.gpu_mb == 100.0
        assert memory_info.gpu_percent == 50.0

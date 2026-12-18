"""Unit tests for top-level package lazy exports and example_utils helpers."""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest

import famex
import famex.core
from famex.example_utils import (
    _BENCHMARK_PHASE_TIMING_KEYS,
    FAMEXExampleInterface,
    _benchmark_build_frequency_results,
    benchmark_optimization,
    create_water_molecule,
    select_backend_with_fallback,
    setup_example_environment,
)


class TestFAMEXPackageExports:
    def test_lazy_imports_and_invalid_attribute_error(self) -> None:
        assert famex.Explorer is not None
        assert famex.PerformanceProfiler is not None
        assert famex.deps is not None
        assert famex.Geometry is not None
        assert hasattr(famex.core, "DownloadError")
        assert famex._LAZY_IMPORTS["Explorer"] == ("famex.core", "Explorer")

        for export_name in (
            "OrbPotential",
            "get_orb_calculator",
            "TBLitePotential",
            "get_tblite_calculator",
            "PySCFPotential",
            "get_pyscf_calculator",
        ):
            assert export_name in famex.__all__
            assert export_name in famex._LAZY_IMPORTS

        with pytest.raises(AttributeError, match="has no attribute 'invalid_attr_xyz'"):
            _ = famex.invalid_attr_xyz


class TestExampleUtils:
    def test_benchmark_build_frequency_results_handles_numpy_arrays(self) -> None:
        freqs = np.array([-250.0, 120.0, 450.0, 800.0])
        all_freqs = np.array([-250.0, 0.0, 0.0, 120.0, 450.0, 800.0])

        ts_res = _benchmark_build_frequency_results(
            test_ts=True,
            calculate_frequencies=True,
            freq_results={
                "frequencies": freqs,
                "all_frequencies": all_freqs,
                "zero_point_energy": 0.15,
                "is_ts": True,
                "ts_analysis": {"n_imaginary_frequencies": 1},
                "method_used": "finite_differences",
            },
        )
        assert ts_res["n_frequencies"] == 4
        assert ts_res["frequencies"] == freqs.tolist()
        assert ts_res["all_frequencies"] == all_freqs.tolist()

        min_res = _benchmark_build_frequency_results(
            test_ts=False,
            calculate_frequencies=True,
            freq_results={
                "frequencies": freqs[1:],
                "zero_point_energy": 0.12,
                "is_minimum": True,
                "minima_analysis": {"n_significant_imaginary_frequencies": 0},
                "method_used": "auto",
            },
        )
        assert min_res["n_frequencies"] == 3
        assert min_res["frequencies"] == freqs[1:].tolist()

        bad_res = _benchmark_build_frequency_results(
            test_ts=False,
            calculate_frequencies=True,
            freq_results={"frequencies": "not-a-list"},
        )
        assert bad_res["n_frequencies"] == 0
        assert bad_res["frequencies"] == []

    def test_benchmark_optimization_total_timing_no_double_counting(self) -> None:
        def _asymmetric_chain() -> famex.Atoms:
            from ase import Atoms

            return Atoms(
                "H3",
                positions=[[0.0, 0.0, 0.0], [0.85, 0.1, 0.0], [1.9, -0.4, 0.3]],
            )

        res = benchmark_optimization(
            backend="mock",
            optimizer="lbfgs",
            device="cpu",
            verbose=0,
            test_ts=False,
            create_structure_func=_asymmetric_chain,
            calculate_frequencies=False,
        )
        assert res["error"] is None
        timings = res["timings"]
        expected_total = sum(
            timings[k] for k in _BENCHMARK_PHASE_TIMING_KEYS if timings.get(k) is not None
        )
        assert timings["total"] == pytest.approx(expected_total)
        assert len(create_water_molecule()) == 3

    def test_select_backend_with_fallback_respects_required_backends(self) -> None:
        iface = FAMEXExampleInterface("test", "desc")
        with (
            patch.object(iface, "get_available_ml_backends", return_value=["uma", "mace"]),
            patch.object(
                iface,
                "filter_available_backends",
                side_effect=lambda req, verbose=0: [b for b in req if b in ("uma", "mace")],
            ),
        ):
            selected, avail = select_backend_with_fallback(
                iface, requested_backends=None, required_backends=["aimnet2"]
            )
            assert selected is None and avail == ["uma", "mace"]

            selected, filtered = select_backend_with_fallback(
                iface,
                requested_backends=None,
                preferred_backends=["uma", "mace"],
                required_backends=["mace"],
            )
            assert selected == "mace" and filtered == ["mace"]

            selected, filtered = select_backend_with_fallback(
                iface,
                requested_backends=["uma", "mace"],
                required_backends=["mace"],
            )
            assert selected == "mace" and filtered == ["mace"]

    def test_setup_example_environment_snapshots_per_invocation(self, monkeypatch) -> None:
        monkeypatch.setenv("DISPLAY", ":0")

        @setup_example_environment
        def inner() -> str:
            return os.environ["DISPLAY"]

        monkeypatch.setenv("DISPLAY", ":99")
        assert inner() == ""
        assert os.environ["DISPLAY"] == ":99"

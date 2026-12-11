from __future__ import annotations

import logging
import sys
import warnings
from unittest.mock import MagicMock, patch

import pytest

import famex
from famex.utils import ml_warnings as ml_warnings_mod
from famex.utils.logging import print_model_info
from famex.utils.ml_warnings import (
    VerboseFilter,
    install_runtime_ml_filters,
    quiet_backend_loading,
    suppress_ml_warnings,
)


class TestLogging:
    # Logging setup tests are consolidated in test_logging.py
    # Only keeping print_model_info tests here as they use mocks and test different aspects

    @patch("famex.utils.logging.logger")
    @patch("famex.utils.device.get_device_info")
    def test_print_model_info_minimal(self, mock_get_device_info, mock_logger):
        print_model_info("test_backend")

        assert mock_logger.info.call_count >= 2
        call_args = [str(call) for call in mock_logger.info.call_args_list]
        assert any("TEST_BACKEND" in arg for arg in call_args)

    @patch("famex.utils.logging.logger")
    @patch("famex.utils.device.get_device_info")
    def test_print_model_info_full(self, mock_get_device_info, mock_logger):
        mock_get_device_info.return_value = {"gpu_name": "Test GPU", "cuda_available": True}

        print_model_info(
            backend="test_backend",
            model_name="test_model",
            model_path="/path/to/model",
            device="cuda",
        )

        call_args = [str(call) for call in mock_logger.info.call_args_list]
        assert any("TEST_BACKEND" in arg for arg in call_args)
        assert any("test_model" in arg for arg in call_args)
        assert any("/path/to/model" in arg for arg in call_args)
        assert any("cuda" in arg.lower() for arg in call_args)

    @patch("famex.utils.logging.logger")
    @patch("famex.utils.device.get_device_info")
    def test_print_model_info_device_error_handling(
        self,
        mock_get_device_info,
        mock_logger,
    ):
        mock_get_device_info.side_effect = Exception("GPU info error")

        print_model_info(backend="test", device="cuda")
        assert mock_logger.info.called

    def test_print_model_info_hidden_at_warning_log_level(self, clear_famex_logger, caplog):
        import logging

        from famex.utils.logging import setup_famex_logging

        setup_famex_logging(verbosity=0, force=True)
        with caplog.at_level(logging.WARNING):
            print_model_info("test_backend")
        assert "Initializing" not in caplog.text

    @patch("famex.utils.logging.logger")
    def test_print_model_info_quiet(self, mock_logger):
        print_model_info("test_backend", verbose=0)
        print_model_info("test_backend", verbose=-1)
        mock_logger.info.assert_not_called()


class TestMLWarnings:
    def test_verbose_filter_logger_name(self):
        filter_obj = VerboseFilter()
        record = logging.LogRecord(
            name="torch.some.module",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Some message",
            args=(),
            exc_info=None,
        )

        # Should filter out torch logger
        assert filter_obj.filter(record) is False

    def test_verbose_filter_suppressed_pattern(self):
        filter_obj = VerboseFilter()
        record = logging.LogRecord(
            name="some.module",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="NumExpr defaulting to something",
            args=(),
            exc_info=None,
        )

        # Should filter out messages with suppressed pattern
        assert filter_obj.filter(record) is False

    def test_verbose_filter_normal_message(self):
        filter_obj = VerboseFilter()
        record = logging.LogRecord(
            name="famex.some.module",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Normal FAMEX message",
            args=(),
            exc_info=None,
        )

        # Should allow normal messages
        assert filter_obj.filter(record) is True

    def test_install_filters_suppresses_fairchem_torch_triton_noise(self):
        """Exact third-party lines users see must be silent at normal verbosity."""
        noisy = [
            (
                "fairchem.core.models.uma.escn_moe",
                UserWarning,
                "index_reduce() is in beta and the API may change at any time. "
                "(Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/native/cuda/Indexing.cu:1478.)",
            ),
            (
                "torch.jit._script",
                DeprecationWarning,
                "`torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.",
            ),
            (
                "triton.compiler.code_generator",
                DeprecationWarning,
                "AnnAssign.__init__ missing 1 required positional argument: 'simple'. "
                "This will become an error in Python 3.15.",
            ),
        ]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Re-apply after simplefilter("always") so our ignores win for matching messages.
            ml_warnings_mod._configured_quiet = None
            install_runtime_ml_filters(verbosity=0)
            for module, category, message in noisy:
                warnings.warn_explicit(
                    message,
                    category,
                    filename=f"/site-packages/{module.replace('.', '/')}.py",
                    lineno=150,
                    module=module,
                )

        assert caught == [], [str(w.message) for w in caught]

        # Root / torch logging lines
        root = logging.getLogger()
        torch_log = logging.getLogger("torch._logging._internal")
        filter_obj = VerboseFilter()
        compile_rec = logging.LogRecord(
            "root",
            logging.WARNING,
            "",
            0,
            "Model is being compiled this might take a while for the first time",
            (),
            None,
        )
        profiler_rec = logging.LogRecord(
            "torch._logging._internal",
            logging.WARNING,
            "",
            0,
            "Profiler record function <class 'torch.autograd.profiler.record_function'> will be ignored",
            (),
            None,
        )
        assert filter_obj.filter(compile_rec) is False
        assert filter_obj.filter(profiler_rec) is False
        assert any(isinstance(f, VerboseFilter) for f in root.filters)
        assert torch_log.getEffectiveLevel() >= logging.ERROR

    def test_filtered_stderr_is_text_io_base(self):
        import io

        original_stderr = sys.stderr
        with suppress_ml_warnings():
            assert isinstance(sys.stderr, io.TextIOBase)
        assert sys.stderr == original_stderr

    def test_install_runtime_ml_filters_verbosity_round_trip(self):
        ml_warnings_mod._configured_quiet = None
        ml_warnings_mod._pre_quiet_snapshot = None
        try:
            install_runtime_ml_filters(verbosity=0)
            assert warnings.showwarning is ml_warnings_mod._quiet_showwarning
            install_runtime_ml_filters(verbosity=2)
            assert warnings.showwarning is ml_warnings_mod._original_showwarning
        finally:
            ml_warnings_mod._configured_quiet = None
            ml_warnings_mod._pre_quiet_snapshot = None
            install_runtime_ml_filters(verbosity=0)

    def test_quiet_backend_loading_nested_without_mocks(self):
        from famex.utils.logging import is_in_quiet_context

        assert not is_in_quiet_context()
        with quiet_backend_loading("mock", show_model_info=False):
            with quiet_backend_loading("mock", show_model_info=False):
                assert is_in_quiet_context()
            assert is_in_quiet_context()
        assert not is_in_quiet_context()

    def test_high_verbosity_restores_showwarning(self):
        ml_warnings_mod._configured_quiet = None
        try:
            install_runtime_ml_filters(verbosity=0)
            assert warnings.showwarning is ml_warnings_mod._quiet_showwarning
            install_runtime_ml_filters(verbosity=2)
            assert warnings.showwarning is ml_warnings_mod._original_showwarning
        finally:
            ml_warnings_mod._configured_quiet = None
            install_runtime_ml_filters(verbosity=0)

    def test_suppress_ml_warnings_context(self):
        original_stderr = sys.stderr

        with suppress_ml_warnings() as captured:
            # Write something to stderr
            sys.stderr.write("Normal message\n")
            sys.stderr.write("NumExpr defaulting to something\n")

        # Should restore stderr
        assert sys.stderr == original_stderr

        # Should have captured messages
        assert isinstance(captured, list)
        assert captured == ["Normal message\n"]

    def test_filtered_stderr_preserves_newlines_for_print(self, monkeypatch):
        import io

        sink = io.StringIO()
        monkeypatch.setattr(sys, "stderr", sink)
        with suppress_ml_warnings() as captured:
            print("first line", file=sys.stderr)
            print("cuequivariance noisy line", file=sys.stderr)
            print("second line", file=sys.stderr)
        assert sink.getvalue() == "first line\nsecond line\n"
        assert captured == ["first line\n", "second line\n"]

    def test_suppress_ml_warnings_restores_stderr(self):
        original_stderr = sys.stderr

        try:
            with suppress_ml_warnings():
                raise ValueError("Test exception")
        except ValueError:
            pass

        # Should still restore stderr
        assert sys.stderr == original_stderr

    def test_pop_ml_warnings_context_unknown_token_logs(self, caplog):
        from famex.utils.ml_warnings import (
            pop_ml_warnings_context,
            push_ml_warnings_context,
        )

        live = push_ml_warnings_context()
        stale = push_ml_warnings_context()
        pop_ml_warnings_context(stale)
        with caplog.at_level(logging.WARNING, logger="famex.utils.ml_warnings"):
            pop_ml_warnings_context(stale)
        assert any("unknown token" in r.message for r in caplog.records)
        pop_ml_warnings_context(live)

    @patch("famex.utils.logging.print_model_info")
    @patch("famex.utils.ml_warnings.suppress_ml_warnings")
    def test_quiet_backend_loading_basic(
        self,
        mock_suppress,
        mock_print_info,
    ):
        mock_suppress.return_value.__enter__ = MagicMock(return_value=[])
        mock_suppress.return_value.__exit__ = MagicMock(return_value=None)

        with quiet_backend_loading("test_backend"):
            pass

        # Should call suppress_ml_warnings
        assert mock_suppress.called
        # Should call print_model_info by default
        assert mock_print_info.called

    @patch("famex.utils.logging.print_model_info")
    @patch("famex.utils.ml_warnings.suppress_ml_warnings")
    def test_quiet_backend_loading_no_info(
        self,
        mock_suppress,
        mock_print_info,
    ):
        mock_suppress.return_value.__enter__ = MagicMock(return_value=[])
        mock_suppress.return_value.__exit__ = MagicMock(return_value=None)

        with quiet_backend_loading("test_backend", show_model_info=False):
            pass

        # Should call suppress_ml_warnings
        assert mock_suppress.called
        # Should NOT call print_model_info
        assert not mock_print_info.called

    @patch("famex.utils.logging.is_in_quiet_context")
    @patch("famex.utils.logging.print_model_info")
    @patch("famex.utils.ml_warnings.suppress_ml_warnings")
    def test_quiet_backend_loading_nested_context(
        self,
        mock_suppress,
        mock_print_info,
        mock_is_quiet,
    ):
        mock_suppress.return_value.__enter__ = MagicMock(return_value=[])
        mock_suppress.return_value.__exit__ = MagicMock(return_value=None)
        mock_is_quiet.return_value = True  # Already in quiet context

        with quiet_backend_loading("test_backend", show_model_info=True):
            pass

        # Should call suppress_ml_warnings
        assert mock_suppress.called
        # Should NOT call print_model_info if already in quiet context
        assert not mock_print_info.called


class TestFAMEXInitModule:
    def test_explorer_lazy_import(self):
        from famex import Explorer

        assert Explorer is not None

    def test_profiler_lazy_import(self):
        from famex import PerformanceProfiler

        assert PerformanceProfiler is not None

    def test_deps_lazy_import(self):
        from famex import deps

        assert deps is not None

    def test_geometry_lazy_import(self):
        from famex import Geometry

        assert Geometry is not None

    def test_invalid_attribute_error(self):
        with pytest.raises(AttributeError, match="has no attribute 'invalid_attr_xyz'"):
            _ = famex.invalid_attr_xyz  # noqa: F841

    def test_core_exports_download_error_and_top_level_lazy_potentials(self):
        import famex.core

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


class TestExampleUtilsRegressions:
    def test_benchmark_build_frequency_results_handles_numpy_arrays(self):
        import numpy as np

        from famex.example_utils import _benchmark_build_frequency_results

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

        # String/bytes must not be treated as numeric frequency sequences.
        bad_res = _benchmark_build_frequency_results(
            test_ts=False,
            calculate_frequencies=True,
            freq_results={"frequencies": "not-a-list"},
        )
        assert bad_res["n_frequencies"] == 0
        assert bad_res["frequencies"] == []

    def test_benchmark_optimization_total_timing_no_double_counting(self):
        from famex.example_utils import (
            _BENCHMARK_PHASE_TIMING_KEYS,
            benchmark_optimization,
            create_water_molecule,
        )

        res = benchmark_optimization(
            backend="mock",
            optimizer="lbfgs",
            device="cpu",
            verbose=0,
            test_ts=False,
            create_structure_func=create_water_molecule,
            calculate_frequencies=False,
        )
        assert res["error"] is None
        timings = res["timings"]
        expected_total = sum(
            timings[k] for k in _BENCHMARK_PHASE_TIMING_KEYS if timings.get(k) is not None
        )
        assert timings["total"] == pytest.approx(expected_total)

    def test_select_backend_with_fallback_respects_required_backends(self):
        from famex.example_utils import FAMEXExampleInterface, select_backend_with_fallback

        iface = FAMEXExampleInterface("test", "desc")
        with (
            patch.object(iface, "get_available_ml_backends", return_value=["uma", "mace"]),
            patch.object(
                iface,
                "filter_available_backends",
                side_effect=lambda req, verbose=0: [b for b in req if b in ("uma", "mace")],
            ),
        ):
            # Required backend missing when no requested_backends -> must return None.
            selected, avail = select_backend_with_fallback(
                iface, requested_backends=None, required_backends=["aimnet2"]
            )
            assert selected is None
            assert avail == ["uma", "mace"]

            # Required backend present -> preferred non-required must not bypass it.
            selected, filtered = select_backend_with_fallback(
                iface,
                requested_backends=None,
                preferred_backends=["uma", "mace"],
                required_backends=["mace"],
            )
            assert selected == "mace"
            assert filtered == ["mace"]

            # Requested includes both required and non-required -> must select required.
            selected, filtered = select_backend_with_fallback(
                iface,
                requested_backends=["uma", "mace"],
                required_backends=["mace"],
            )
            assert selected == "mace"
            assert filtered == ["mace"]

    def test_setup_example_environment_snapshots_per_invocation(self, monkeypatch):
        import os

        from famex.example_utils import setup_example_environment

        monkeypatch.setenv("DISPLAY", ":0")

        @setup_example_environment
        def inner() -> str:
            return os.environ["DISPLAY"]

        monkeypatch.setenv("DISPLAY", ":99")
        assert inner() == ""
        assert os.environ["DISPLAY"] == ":99"


class TestKabschAndNormalModeAtoms:
    def test_kabsch_rotation_proper_rotation_and_reflection_rejection(self):
        import numpy as np

        from famex.utils.kabsch import (
            kabsch_rmsd,
            kabsch_transform,
            proper_rotation_about_origin,
        )

        ref = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.2, 1.1, 0.0], [0.3, 0.4, 0.9]])
        # 90-degree rotation around z-axis plus translation
        rot_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        mobile = ref @ rot_z.T + np.array([3.5, -2.0, 1.25])

        r_opt, t_opt, rmsd = kabsch_transform(ref, mobile)
        assert rmsd == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(mobile @ r_opt + t_opt, ref, atol=1e-12)
        assert kabsch_rmsd(ref, mobile) == pytest.approx(0.0, abs=1e-12)

        # Pure reflection (improper orthogonal matrix) must still return det(R) == +1
        reflected = ref.copy()
        reflected[:, 2] *= -1.0
        r_mat = proper_rotation_about_origin(
            ref - ref.mean(axis=0), reflected - reflected.mean(axis=0)
        )
        assert np.linalg.det(r_mat) == pytest.approx(1.0, abs=1e-12)

        empty = np.zeros((0, 3))
        r_e, t_e, rmsd_e = kabsch_transform(empty, empty)
        np.testing.assert_allclose(r_e, np.eye(3))
        np.testing.assert_allclose(t_e, np.zeros(3))
        assert rmsd_e == 0.0
        assert kabsch_rmsd(ref[:2], ref[:3]) == float("inf")

        with pytest.raises(ValueError, match="matching point counts"):
            proper_rotation_about_origin(ref[:2], ref[:3])

    def test_fixed_and_mode_atom_indices(self):
        import numpy as np
        from ase import Atoms
        from ase.constraints import FixAtoms

        from famex.utils.normal_mode_atoms import fixed_atom_indices, mode_atom_indices

        atoms = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
        assert len(fixed_atom_indices(atoms)) == 0
        atoms.set_constraint([FixAtoms(indices=[2, 0]), FixAtoms(indices=[0])])
        np.testing.assert_array_equal(fixed_atom_indices(atoms), [0, 2])

        full_modes = np.zeros((9, 3))
        assert mode_atom_indices(3, full_modes, {}) == [0, 1, 2]

        sub_modes = np.zeros((6, 6))
        assert mode_atom_indices(3, sub_modes, {"indices": [0, 2]}) == [0, 2]
        # Duplicate, out-of-range, bool, or mismatched shape returns None
        assert mode_atom_indices(3, sub_modes, {"indices": [0, 0]}) is None
        assert mode_atom_indices(3, sub_modes, {"indices": [0, 5]}) is None
        assert mode_atom_indices(3, sub_modes, {"indices": [True, 2]}) is None
        assert mode_atom_indices(3, full_modes, {"indices": [0, 2]}) is None

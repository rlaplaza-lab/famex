"""Unit tests for third-party ML warning/logging suppression and context management."""

from __future__ import annotations

import io
import logging
import sys
import warnings
from unittest.mock import MagicMock, patch

import pytest

from famex.utils import ml_warnings as mw
from famex.utils.logging import is_in_quiet_context
from famex.utils.ml_warnings import (
    VerboseFilter,
    install_runtime_ml_filters,
    pop_ml_warnings_context,
    push_ml_warnings_context,
    quiet_backend_loading,
    suppress_ml_warnings,
)


class TestVerboseFilterAndRuntimeFilters:
    @pytest.mark.parametrize(
        ("logger_name", "message", "expected"),
        [
            ("torch.some.module", "Some message", False),
            ("some.module", "NumExpr defaulting to something", False),
            ("famex.some.module", "Normal FAMEX message", True),
        ],
    )
    def test_verbose_filter_dispatch(self, logger_name: str, message: str, expected: bool) -> None:
        record = logging.LogRecord(logger_name, logging.INFO, "", 0, message, (), None)
        assert VerboseFilter().filter(record) is expected

    def test_install_filters_suppresses_fairchem_torch_triton_noise(self) -> None:
        noisy = [
            (
                "fairchem.core.models.uma.escn_moe",
                UserWarning,
                "index_reduce() is in beta and the API may change at any time.",
            ),
            (
                "torch.jit._script",
                DeprecationWarning,
                "`torch.jit.script_method` is deprecated. Please switch to `torch.compile`.",
            ),
            (
                "triton.compiler.code_generator",
                DeprecationWarning,
                "AnnAssign.__init__ missing 1 required positional argument: 'simple'.",
            ),
        ]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mw._configured_quiet = None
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
        assert any(isinstance(f, VerboseFilter) for f in logging.getLogger().filters)
        assert logging.getLogger("torch._logging._internal").getEffectiveLevel() >= logging.ERROR

    def test_install_runtime_ml_filters_verbosity_round_trip(self) -> None:
        mw._configured_quiet = None
        mw._pre_quiet_snapshot = None
        try:
            install_runtime_ml_filters(verbosity=0)
            assert warnings.showwarning is mw._quiet_showwarning
            install_runtime_ml_filters(verbosity=2)
            assert warnings.showwarning is mw._original_showwarning
        finally:
            mw._configured_quiet = None
            mw._pre_quiet_snapshot = None
            install_runtime_ml_filters(verbosity=0)


class TestSuppressAndQuietContexts:
    def test_filtered_stderr_behavior_and_restore(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original_stderr = sys.stderr
        with suppress_ml_warnings() as captured:
            assert isinstance(sys.stderr, io.TextIOBase)
            sys.stderr.write("Normal message\n")
            sys.stderr.write("NumExpr defaulting to something\n")
        assert sys.stderr == original_stderr
        assert captured == ["Normal message\n"]

        sink = io.StringIO()
        monkeypatch.setattr(sys, "stderr", sink)
        with suppress_ml_warnings() as cap2:
            print("first line", file=sys.stderr)
            print("cuequivariance noisy line", file=sys.stderr)
            print("second line", file=sys.stderr)
        assert sink.getvalue() == "first line\nsecond line\n"
        assert cap2 == ["first line\n", "second line\n"]

        with pytest.raises(ValueError, match="boom"), suppress_ml_warnings():
            raise ValueError("boom")
        assert sys.stderr is sink

    def test_pop_ml_warnings_context_out_of_order_and_unknown_token(self, famex_caplog) -> None:
        saved_stack = list(mw._runtime_restore_stack)
        saved_state = mw._capture_ml_runtime()
        try:
            mw._runtime_restore_stack.clear()
            outer = push_ml_warnings_context()
            inner = push_ml_warnings_context()
            pop_ml_warnings_context(outer)
            assert mw._runtime_restore_stack[-1] is inner
            pop_ml_warnings_context(inner)
            pop_ml_warnings_context(outer)
            assert mw._runtime_restore_stack == []

            active = push_ml_warnings_context()
            with famex_caplog.at_level(logging.WARNING, logger="famex.utils.ml_warnings"):
                pop_ml_warnings_context(inner)
            assert any("unknown token" in r.message for r in famex_caplog.records)
            pop_ml_warnings_context(active)
            assert mw._runtime_restore_stack == []
        finally:
            mw._runtime_restore_stack[:] = saved_stack
            mw._apply_ml_runtime(saved_state)

    def test_suppress_ml_warnings_repeated_and_nested(self) -> None:
        saved_stack = list(mw._runtime_restore_stack)
        saved_state = mw._capture_ml_runtime()
        saved_configured_quiet = mw._configured_quiet
        saved_pre_quiet_snapshot = mw._pre_quiet_snapshot
        try:
            mw._runtime_restore_stack.clear()
            mw._configured_quiet = None
            mw._pre_quiet_snapshot = None
            warnings.showwarning = mw._original_showwarning

            with suppress_ml_warnings():
                assert warnings.showwarning is mw._quiet_showwarning
                with suppress_ml_warnings():
                    assert warnings.showwarning is mw._quiet_showwarning
                assert warnings.showwarning is mw._quiet_showwarning
            assert warnings.showwarning is mw._original_showwarning
            assert mw._configured_quiet is None

            with suppress_ml_warnings():
                assert warnings.showwarning is mw._quiet_showwarning
            assert warnings.showwarning is mw._original_showwarning
        finally:
            mw._runtime_restore_stack[:] = saved_stack
            mw._apply_ml_runtime(saved_state)
            mw._configured_quiet = saved_configured_quiet
            mw._pre_quiet_snapshot = saved_pre_quiet_snapshot

    def test_quiet_backend_loading_modes_and_nesting(self) -> None:
        assert not is_in_quiet_context()
        with quiet_backend_loading("mock", show_model_info=False):
            with quiet_backend_loading("mock", show_model_info=False):
                assert is_in_quiet_context()
            assert is_in_quiet_context()
        assert not is_in_quiet_context()

        with (
            patch("famex.utils.logging.print_model_info") as mock_print,
            patch("famex.utils.ml_warnings.suppress_ml_warnings") as mock_suppress,
        ):
            mock_suppress.return_value.__enter__ = MagicMock(return_value=[])
            mock_suppress.return_value.__exit__ = MagicMock(return_value=None)

            with quiet_backend_loading("test_backend"):
                pass
            assert mock_suppress.called and mock_print.called

            mock_print.reset_mock()
            with quiet_backend_loading("test_backend", show_model_info=False):
                pass
            assert not mock_print.called

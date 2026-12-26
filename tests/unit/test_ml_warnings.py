"""Unit tests for third-party ML warning/logging suppression and context management."""

from __future__ import annotations

import io
import logging
import sys
import threading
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

    def test_install_filters_suppresses_fairchem_torch_triton_noise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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

        monkeypatch.setattr(mw, "_configured_quiet", None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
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

    def test_install_runtime_ml_filters_verbosity_round_trip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mw, "_configured_quiet", None)
        monkeypatch.setattr(mw, "_pre_quiet_snapshot", None)
        original_hook = warnings.showwarning

        with warnings.catch_warnings(record=True) as quiet_caught:
            warnings.simplefilter("always")
            install_runtime_ml_filters(verbosity=0)
            assert warnings.showwarning is original_hook
            warnings.warn_explicit(
                "index_reduce() is in beta",
                UserWarning,
                filename="/site-packages/fairchem/core/models/uma/escn_moe.py",
                lineno=10,
                module="fairchem.core.models/uma/escn_moe",
            )
        assert quiet_caught == []

        with warnings.catch_warnings(record=True) as verbose_caught:
            warnings.simplefilter("always")
            install_runtime_ml_filters(verbosity=2)
            assert warnings.showwarning is original_hook
            warnings.warn_explicit(
                "index_reduce() is in beta",
                UserWarning,
                filename="/site-packages/fairchem/core/models/uma/escn_moe.py",
                lineno=10,
                module="fairchem.core.models.uma.escn_moe",
            )
        assert len(verbose_caught) == 1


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

    def test_nested_suppress_preserves_partial_stderr_line_buffering(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sink = io.StringIO()
        monkeypatch.setattr(sys, "stderr", sink)

        with suppress_ml_warnings() as outer:
            sys.stderr.write("NumExpr ")
            with suppress_ml_warnings() as inner:
                pass
            # Inner exit must not flush the incomplete line before the rest arrives.
            assert sink.getvalue() == ""
            assert inner == []
            assert outer == []
            sys.stderr.write("defaulting to 8 threads\n")

            sys.stderr.write("hello ")
            with suppress_ml_warnings():
                pass
            assert sink.getvalue() == ""
            sys.stderr.write("world\n")

        assert sink.getvalue() == "hello world\n"
        assert outer == ["hello world\n"]

    def test_pop_ml_warnings_context_out_of_order_and_unknown_token(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        saved_stack = list(mw._runtime_restore_stack)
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
            with caplog.at_level(logging.WARNING, logger="famex.utils.ml_warnings"):
                pop_ml_warnings_context(inner)
            assert any("unknown token" in r.message for r in caplog.records)
            pop_ml_warnings_context(active)
            assert mw._runtime_restore_stack == []
        finally:
            mw._runtime_restore_stack[:] = saved_stack

    def test_suppress_ml_warnings_repeated_and_nested(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        saved_stack = list(mw._runtime_restore_stack)
        original_hook = warnings.showwarning
        monkeypatch.setattr(mw, "_configured_quiet", None)
        monkeypatch.setattr(mw, "_pre_quiet_snapshot", None)
        try:
            mw._runtime_restore_stack.clear()
            baseline_filters = list(warnings.filters)
            with suppress_ml_warnings():
                assert warnings.showwarning is original_hook
                assert mw._configured_quiet is True
                with suppress_ml_warnings():
                    assert warnings.showwarning is original_hook
                    assert mw._configured_quiet is True
                assert mw._configured_quiet is True
            assert warnings.showwarning is original_hook
            assert list(warnings.filters) == baseline_filters
            assert mw._configured_quiet is None

            with suppress_ml_warnings():
                assert mw._configured_quiet is True
            assert list(warnings.filters) == baseline_filters
        finally:
            mw._runtime_restore_stack[:] = saved_stack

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

    def test_verbose_filter_blocks_propagated_child_loggers_and_survives_reset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root_logger = logging.getLogger()
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        root_logger.addHandler(handler)
        try:
            monkeypatch.setattr(mw, "_configured_quiet", None)
            install_runtime_ml_filters(verbosity=0)
            logging.getLogger("numexpr.utils").warning("NumExpr defaulting to 8 threads")
            logging.getLogger("jax._src.xla_bridge").warning("Unable to initialize backend")
            assert stream.getvalue() == ""

            warnings.resetwarnings()
            install_runtime_ml_filters(verbosity=0)
            with warnings.catch_warnings(record=True) as caught:
                install_runtime_ml_filters(verbosity=0)
                warnings.warn_explicit(
                    "index_reduce() is in beta",
                    UserWarning,
                    filename="/site-packages/fairchem/core/models/uma/escn_moe.py",
                    lineno=10,
                    module="fairchem.core.models.uma.escn_moe",
                )
            assert caught == []
        finally:
            root_logger.removeHandler(handler)


def test_install_runtime_ml_filters_preserves_custom_showwarning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def _custom_hook(message, category, filename, lineno, file=None, line=None):
        _ = (category, filename, lineno, file, line)
        captured.append(str(message))

    monkeypatch.setattr(warnings, "showwarning", _custom_hook)
    with warnings.catch_warnings():
        install_runtime_ml_filters()
        warnings.warn("custom hook must remain active", UserWarning, stacklevel=1)
        assert any("custom hook must remain active" in msg for msg in captured)


def test_nested_suppress_ml_warnings_removes_subscriber_by_identity() -> None:
    with suppress_ml_warnings() as outer:
        with suppress_ml_warnings() as inner:
            pass
        sys.stderr.write("UserWarning: outer-only message\n")
        sys.stderr.flush()
    assert inner == []
    assert any("outer-only message" in msg for msg in outer)


def test_multithreaded_suppress_ml_warnings_and_handler_filter_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep sys.stderr valid across out-of-order threads and restore handler filters."""
    real_stderr = io.StringIO()
    t1_entered, t2_entered = threading.Event(), threading.Event()
    t1_can_exit, t2_can_exit = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def _worker_one() -> None:
        try:
            with suppress_ml_warnings() as cap1:
                assert sys.stderr.writable() is True and isinstance(sys.stderr.encoding, str)
                with pytest.raises(io.UnsupportedOperation):
                    sys.stderr.fileno()
                t1_entered.set()
                t2_entered.wait(timeout=5.0)
                sys.stderr.write("NumExpr defaulting to 8 threads\n")
                sys.stderr.write("legitimate warning from worker 1\n")
                t1_can_exit.wait(timeout=5.0)
            assert any("legitimate warning from worker 1" in msg for msg in cap1)
        except BaseException as exc:
            errors.append(exc)

    def _worker_two() -> None:
        try:
            t1_entered.wait(timeout=5.0)
            with suppress_ml_warnings() as cap2:
                t2_entered.set()
                t1_can_exit.set()
                t2_can_exit.wait(timeout=5.0)
                sys.stderr.write("cuequivariance unavailable\n")
                sys.stderr.write("legitimate warning from worker 2\n")
            assert any("legitimate warning from worker 2" in msg for msg in cap2)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(sys, "stderr", real_stderr)
    t1, t2 = threading.Thread(target=_worker_one), threading.Thread(target=_worker_two)
    t1.start()
    t2.start()
    t2_entered.wait(timeout=5.0)
    t1.join(timeout=5.0)
    assert sys.stderr is not real_stderr
    t2_can_exit.set()
    t2.join(timeout=5.0)
    assert not errors, f"Worker thread errors: {errors!r}"
    assert sys.stderr is real_stderr
    rendered = real_stderr.getvalue()
    assert "NumExpr defaulting to" not in rendered and "cuequivariance" not in rendered
    assert "legitimate warning from worker 1" in rendered
    assert "legitimate warning from worker 2" in rendered

    ml_logger = logging.getLogger("torch")
    handler = logging.NullHandler()
    ml_logger.addHandler(handler)
    try:
        before_filters = list(handler.filters)
        with suppress_ml_warnings():
            pass
        assert list(handler.filters) == before_filters
    finally:
        ml_logger.removeHandler(handler)

    # Regression: install_runtime_ml_filters re-suppresses after warnings.simplefilter("always").
    install_runtime_ml_filters(verbosity=0)
    warnings.simplefilter("always")
    install_runtime_ml_filters(verbosity=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.filters[:] = list(warnings.filters)
        warnings.warn_explicit(
            "index_reduce() is in beta", UserWarning, filename="x.py", lineno=1, module="fairchem.x"
        )
    assert not caught

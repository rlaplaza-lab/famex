from __future__ import annotations

import ast
import logging
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from famex.backends.constants import DEFAULT_UMA_MODEL
from famex.utils.logging import (
    enter_quiet_context,
    exit_quiet_context,
    get_famex_logger,
    is_in_quiet_context,
    print_model_info,
    setup_famex_logging,
)


class TestSetupFamexLogging:
    @pytest.mark.parametrize(
        ("verbosity", "expected_level"),
        [
            (0, logging.WARNING),
            (1, logging.INFO),
            (2, logging.DEBUG),
            (3, logging.DEBUG),  # CLI -vvv maps to internal 3; clamp to DEBUG
        ],
    )
    def test_setup_logging_verbosity(self, clear_famex_logger, verbosity, expected_level):
        setup_famex_logging(verbosity=verbosity, force=True)
        assert clear_famex_logger.level == expected_level
        assert len(clear_famex_logger.handlers) > 0

    def test_setup_logging_no_force_updates_levels_without_replacing_handlers(
        self, clear_famex_logger
    ):
        setup_famex_logging(verbosity=1, force=True)
        initial_handlers = list(clear_famex_logger.handlers)

        setup_famex_logging(verbosity=2, force=False)

        assert clear_famex_logger.level == logging.DEBUG
        assert clear_famex_logger.handlers == initial_handlers
        for handler in clear_famex_logger.handlers:
            target = getattr(handler, "_famex_stream_target", "stdout")
            expected = logging.WARNING if target == "stderr" else logging.DEBUG
            assert handler.level == expected

    def test_setup_logging_sets_ase_logger_level(self, clear_famex_logger):
        setup_famex_logging(verbosity=0, force=True)
        assert logging.getLogger("ase").level == logging.WARNING

        setup_famex_logging(verbosity=2, force=False)
        assert logging.getLogger("ase").level == logging.DEBUG

    def test_setup_logging_with_force_clears_preexisting_handlers(self, clear_famex_logger):
        sentinel = logging.StreamHandler(StringIO())
        clear_famex_logger.addHandler(sentinel)

        setup_famex_logging(verbosity=2, force=True)
        assert clear_famex_logger.level == logging.DEBUG
        assert sentinel not in clear_famex_logger.handlers
        assert len(clear_famex_logger.handlers) > 0

    def test_setup_logging_preserves_preexisting_handlers_and_levels(self, clear_famex_logger):
        clear_famex_logger.handlers.clear()
        host_handler = logging.StreamHandler(StringIO())
        host_handler.setLevel(logging.ERROR)
        clear_famex_logger.addHandler(host_handler)
        clear_famex_logger.propagate = True

        setup_famex_logging(verbosity=2, force=False)

        assert host_handler in clear_famex_logger.handlers
        assert host_handler.level == logging.ERROR
        assert clear_famex_logger.propagate is False

    def test_setup_logging_rebinds_default_handler_when_stdout_closed_or_replaced(
        self, clear_famex_logger, monkeypatch
    ):
        first_stdout = StringIO()
        first_stderr = StringIO()
        monkeypatch.setattr("sys.stdout", first_stdout)
        monkeypatch.setattr("sys.stderr", first_stderr)
        setup_famex_logging(verbosity=1, force=True)
        clear_famex_logger.info("First info")
        clear_famex_logger.warning("First warning")
        assert "First info" in first_stdout.getvalue()
        assert "First warning" in first_stderr.getvalue()

        # Simulate Click CliRunner closing its temporary streams between invocations.
        first_stdout.close()
        first_stderr.close()
        second_stdout = StringIO()
        second_stderr = StringIO()
        monkeypatch.setattr("sys.stdout", second_stdout)
        monkeypatch.setattr("sys.stderr", second_stderr)
        setup_famex_logging(verbosity=1, force=False)
        clear_famex_logger.info("Second info")
        clear_famex_logger.warning("Second warning")
        assert "Second info" in second_stdout.getvalue()
        assert "Second warning" in second_stderr.getvalue()

    @pytest.mark.parametrize(
        ("method", "message", "expected"),
        [
            ("info", "Test message", "Test message"),
            ("warning", "Test warning", "⚠️  Test warning"),
            ("error", "Test error", "❌ Test error"),
            ("debug", "Test debug", "[DEBUG] Test debug"),
        ],
    )
    def test_logging_formatter_levels(self, clear_famex_logger, method, message, expected):
        setup_famex_logging(verbosity=2, force=True)
        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(clear_famex_logger.handlers[0].formatter)
        clear_famex_logger.addHandler(handler)

        getattr(clear_famex_logger, method)(message)
        assert stream.getvalue().strip() == expected

    def test_setup_recovers_closed_file_stream_without_error(self, clear_famex_logger, tmp_path):
        setup_famex_logging(verbosity=1, force=True)
        closed_file = (tmp_path / "closed.log").open("w", encoding="utf-8")
        closed_file.close()
        before = [h for h in clear_famex_logger.handlers if isinstance(h, logging.StreamHandler)]
        assert before
        for handler in before:
            handler.stream = closed_file
        setup_famex_logging(verbosity=1, force=False)
        after = [h for h in clear_famex_logger.handlers if isinstance(h, logging.StreamHandler)]
        assert after and all(not handler.stream.closed for handler in after)


class TestGetFamexLoggerAndQuietContext:
    def test_get_logger_normalization_hierarchy_and_identity(self):
        assert get_famex_logger("famex.test_module").name == "famex.test_module"
        assert get_famex_logger("famexx").name == "famex.famexx"
        assert get_famex_logger("test_module").name == "famex.test_module"
        assert get_famex_logger("__main__").name == "famex"
        assert get_famex_logger("famex.submodule").parent is get_famex_logger("famex")
        assert get_famex_logger("famex.test") is get_famex_logger("famex.test")

    def test_nested_quiet_context_refcount(self):
        assert is_in_quiet_context() is False
        enter_quiet_context()
        try:
            enter_quiet_context()
            try:
                assert is_in_quiet_context() is True
            finally:
                exit_quiet_context()
            assert is_in_quiet_context() is True
        finally:
            exit_quiet_context()
        assert is_in_quiet_context() is False


class TestPrintModelInfo:
    def test_print_model_info_output_and_cuda_details(self, clear_famex_logger, capsys):
        setup_famex_logging(verbosity=1, force=True)
        print_model_info("uma", model_name=DEFAULT_UMA_MODEL, device="cpu")
        out = capsys.readouterr().out
        assert "UMA" in out and DEFAULT_UMA_MODEL in out

        print_model_info("aimnet2", model_path="local_model.jpt", device="cpu")
        assert "local_model.jpt" in capsys.readouterr().out

        with (
            patch("famex.utils.logging.logger") as mock_logger,
            patch(
                "famex.utils.device.get_device_info",
                return_value={"gpu_name": "Test GPU", "cuda_available": True},
            ),
        ):
            print_model_info(
                backend="test_backend",
                model_name="test_model",
                model_path="/path/to/model",
                device="cuda",
            )
            call_args = [str(c) for c in mock_logger.info.call_args_list]
            assert any("TEST_BACKEND" in arg for arg in call_args)
            assert any("test_model" in arg for arg in call_args)
            assert any("/path/to/model" in arg for arg in call_args)
            assert any("Test GPU" in arg for arg in call_args)

    def test_print_model_info_missing_gpu_name_and_quiet_modes(self, clear_famex_logger, caplog):
        with (
            patch("famex.utils.logging.logger") as mock_logger,
            patch(
                "famex.utils.device.get_device_info",
                return_value={"gpu_name": None, "cuda_available": False},
            ),
        ):
            print_model_info(backend="test", device="cuda")
            call_args = [str(c) for c in mock_logger.info.call_args_list]
            assert any("Device:" in arg for arg in call_args)
            assert not any("GPU:" in arg for arg in call_args)

        with patch("famex.utils.logging.logger") as mock_logger:
            print_model_info("test_backend", verbose=0)
            print_model_info("test_backend", verbose=-1)
            mock_logger.info.assert_not_called()

        setup_famex_logging(verbosity=0, force=True)
        clear_famex_logger.propagate = True
        with caplog.at_level(logging.WARNING, logger="famex"):
            print_model_info("test_backend")
        assert "Initializing" not in caplog.text


def test_library_modules_use_get_famex_logger():
    """Library modules should not acquire loggers via logging.getLogger ad hoc."""
    root = Path(__file__).resolve().parents[2] / "famex"
    offenders: list[str] = []
    allowed = {
        root / "utils" / "logging.py",
        root / "utils" / "ml_warnings.py",
        root / "embed" / "parse.py",
    }
    for path in root.rglob("*.py"):
        if path in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "getLogger"
                and isinstance(func.value, ast.Name)
                and func.value.id == "logging"
            ):
                offenders.append(str(path.relative_to(root.parent)))
                break
    assert offenders == []

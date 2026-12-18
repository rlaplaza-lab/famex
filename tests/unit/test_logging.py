from __future__ import annotations

import logging
from io import StringIO

import pytest

from famex.backends.constants import DEFAULT_UMA_MODEL
from famex.utils.logging import (
    enter_quiet_context,
    exit_quiet_context,
    get_famex_log_level,
    get_famex_logger,
    is_in_quiet_context,
    print_model_info,
    setup_famex_logging,
)


class TestSetupFamexLogging:
    def test_setup_logging_default(self, clear_famex_logger):
        setup_famex_logging(verbosity=1, force=True)

        assert clear_famex_logger.level == logging.INFO
        assert len(clear_famex_logger.handlers) > 0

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
        assert get_famex_log_level() == expected_level

    def test_setup_logging_no_force(self, clear_famex_logger):
        setup_famex_logging(verbosity=1, force=True)
        initial_handlers = list(clear_famex_logger.handlers)

        setup_famex_logging(verbosity=2, force=False)

        assert clear_famex_logger.level == logging.DEBUG
        assert get_famex_log_level() == logging.DEBUG
        assert clear_famex_logger.handlers == initial_handlers
        for handler in clear_famex_logger.handlers:
            assert handler.level == logging.DEBUG

    def test_setup_logging_sets_ase_logger_level(self, clear_famex_logger):
        setup_famex_logging(verbosity=0, force=True)
        assert logging.getLogger("ase").level == logging.WARNING

        setup_famex_logging(verbosity=2, force=False)
        assert logging.getLogger("ase").level == logging.DEBUG

    def test_setup_logging_with_force(self, clear_famex_logger):
        setup_famex_logging(verbosity=1, force=True)
        setup_famex_logging(verbosity=2, force=True)
        assert clear_famex_logger.level == logging.DEBUG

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
        monkeypatch.setattr("sys.stdout", first_stdout)
        setup_famex_logging(verbosity=1, force=True)
        clear_famex_logger.warning("First warning")
        assert "First warning" in first_stdout.getvalue()

        # Simulate Click CliRunner closing its temporary stream between invocations.
        first_stdout.close()
        second_stdout = StringIO()
        monkeypatch.setattr("sys.stdout", second_stdout)
        setup_famex_logging(verbosity=1, force=False)
        clear_famex_logger.warning("Second warning")
        assert "Second warning" in second_stdout.getvalue()

    def test_logging_formatter_info_level(self, clear_famex_logger):
        setup_famex_logging(verbosity=2, force=True)

        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(clear_famex_logger.handlers[0].formatter)
        clear_famex_logger.addHandler(handler)

        clear_famex_logger.info("Test message")

        output = stream.getvalue()
        assert output.strip() == "Test message"

    def test_logging_formatter_warning_level(self, clear_famex_logger):
        setup_famex_logging(verbosity=1, force=True)

        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(clear_famex_logger.handlers[0].formatter)
        clear_famex_logger.addHandler(handler)

        clear_famex_logger.warning("Test warning")

        output = stream.getvalue()
        assert output.strip() == "⚠️  Test warning"

    def test_logging_formatter_error_level(self, clear_famex_logger):
        setup_famex_logging(verbosity=1, force=True)

        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(clear_famex_logger.handlers[0].formatter)
        clear_famex_logger.addHandler(handler)

        clear_famex_logger.error("Test error")

        output = stream.getvalue()
        assert output.strip() == "❌ Test error"

    def test_logging_formatter_debug_level(self, clear_famex_logger):
        setup_famex_logging(verbosity=2, force=True)

        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(clear_famex_logger.handlers[0].formatter)
        clear_famex_logger.addHandler(handler)

        clear_famex_logger.debug("Test debug")

        output = stream.getvalue()
        assert output.strip() == "[DEBUG] Test debug"


class TestGetFamexLogger:
    def test_get_logger_with_famex_prefix(self):
        logger = get_famex_logger("famex.test_module")

        assert isinstance(logger, logging.Logger)
        assert logger.name == "famex.test_module"

    def test_get_logger_does_not_treat_famexx_as_famex(self):
        logger = get_famex_logger("famexx")
        assert logger.name == "famex.famexx"

    def test_get_logger_without_prefix(self):
        logger = get_famex_logger("test_module")

        assert isinstance(logger, logging.Logger)
        assert logger.name == "famex.test_module"

    def test_get_logger_main(self):
        logger = get_famex_logger("__main__")

        assert isinstance(logger, logging.Logger)
        assert logger.name == "famex"

    def test_get_logger_uses_hierarchy(self):
        parent_logger = get_famex_logger("famex")
        child_logger = get_famex_logger("famex.submodule")
        assert child_logger.parent is parent_logger


class TestGetFamexLogLevel:
    def test_default_notset_falls_back_to_info(self, clear_famex_logger):
        clear_famex_logger.setLevel(logging.NOTSET)
        assert get_famex_log_level() == logging.INFO

    def test_get_log_level_after_setup(self, clear_famex_logger):
        setup_famex_logging(verbosity=1, force=True)
        assert get_famex_log_level() == logging.INFO

    def test_get_log_level_different_verbosities(self, clear_famex_logger):
        setup_famex_logging(verbosity=0, force=True)
        assert get_famex_log_level() == logging.WARNING

        setup_famex_logging(verbosity=1, force=True)
        assert get_famex_log_level() == logging.INFO

        setup_famex_logging(verbosity=2, force=True)
        assert get_famex_log_level() == logging.DEBUG


class TestQuietContext:
    def test_is_in_quiet_context_default(self):
        assert is_in_quiet_context() is False

    def test_nested_quiet_context_refcount(self):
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
    def test_print_model_info_basic(self, clear_famex_logger, capsys):
        setup_famex_logging(verbosity=1, force=True)
        print_model_info("uma", model_name=DEFAULT_UMA_MODEL, device="cpu")
        captured = capsys.readouterr().out
        assert "UMA" in captured
        assert DEFAULT_UMA_MODEL in captured

    def test_print_model_info_with_path(self, clear_famex_logger, capsys):
        setup_famex_logging(verbosity=1, force=True)
        print_model_info("aimnet2", model_path="local_model.jpt", device="cpu")
        assert "local_model.jpt" in capsys.readouterr().out

    def test_print_model_info_minimal_and_full(self):
        from unittest.mock import patch

        with (
            patch("famex.utils.logging.logger") as mock_logger,
            patch("famex.utils.device.get_device_info") as mock_device_info,
        ):
            print_model_info("test_backend")
            assert mock_logger.info.call_count >= 2
            assert any("TEST_BACKEND" in str(c) for c in mock_logger.info.call_args_list)

            mock_logger.reset_mock()
            mock_device_info.return_value = {"gpu_name": "Test GPU", "cuda_available": True}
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

    def test_print_model_info_device_error_and_quiet_modes(self, clear_famex_logger, famex_caplog):
        import logging
        from unittest.mock import patch

        with (
            patch("famex.utils.logging.logger") as mock_logger,
            patch(
                "famex.utils.device.get_device_info",
                side_effect=RuntimeError("GPU info error"),
            ),
        ):
            print_model_info(backend="test", device="cuda")
            assert mock_logger.info.called

        with patch("famex.utils.logging.logger") as mock_logger:
            print_model_info("test_backend", verbose=0)
            print_model_info("test_backend", verbose=-1)
            mock_logger.info.assert_not_called()

        setup_famex_logging(verbosity=0, force=True)
        with famex_caplog.at_level(logging.WARNING):
            print_model_info("test_backend")
        assert "Initializing" not in famex_caplog.text


class TestLoggingConventions:
    def test_library_modules_use_get_famex_logger(self):
        """Library modules should not acquire loggers via logging.getLogger ad hoc."""
        import ast
        from pathlib import Path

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

    def test_messages_helpers_use_lazy_formatting(self):
        import ast
        from pathlib import Path

        path = Path(__file__).resolve().parents[2] / "famex" / "optimizers" / "messages.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr in {"debug", "info", "warning", "error", "exception"}
            ):
                continue
            assert not isinstance(node.args[0], ast.JoinedStr), (
                f"f-string log at line {node.lineno}"
            )


class TestLoggingIntegration:
    def test_multiple_loggers_same_module(self, clear_famex_logger):
        logger1 = get_famex_logger("famex.test")
        logger2 = get_famex_logger("famex.test")
        assert logger1 is logger2

"""Tests for FAMEX core exceptions."""

from __future__ import annotations

import pickle

import pytest

from famex.core.exceptions import (
    BackendError,
    ConfigurationError,
    DependencyError,
    DownloadError,
    FAMEXError,
    StrategyError,
    StrategyNotFoundError,
    TSValidationError,
)


class TestFAMEXErrorFamily:
    def test_famex_error_basic_and_suggestion(self):
        basic = FAMEXError("Test error")
        assert str(basic) == "Test error"
        assert basic.message == "Test error"
        assert basic.suggestion is None

        error = FAMEXError("Test error", "Try this instead")
        assert str(error) == "Test error\n\n💡 Suggestion: Try this instead"
        assert error.message == "Test error"
        assert error.suggestion == "Try this instead"

    def test_backend_error_attributes_and_import_error(self):
        available = ["uma", "aimnet2", "mace"]
        error = BackendError("so3lr", available, "optimization")
        assert isinstance(error, FAMEXError)
        assert isinstance(error, ImportError)
        assert error.backend == "so3lr"
        assert error.available_backends == available
        assert error.operation == "optimization"
        assert error.suggestion is not None
        assert "Available backends" in error.suggestion
        assert "uma" in str(error)
        with pytest.raises(ImportError, match="so3lr"):
            raise error

        empty = BackendError("so3lr", [], "optimization")
        assert "No backends are currently available" in str(empty)
        assert "famex[aimnet]" in str(empty)

    def test_dependency_error_attributes_and_require(self):
        from famex.backends.dependencies import DependencyManager

        error = DependencyError("torch", "calculations", "pip install torch")
        assert isinstance(error, FAMEXError)
        assert isinstance(error, ImportError)
        assert error.dependency == "torch"
        assert error.purpose == "calculations"
        assert error.install_command == "pip install torch"
        assert error.suggestion == "Install with: pip install torch"

        with pytest.raises(DependencyError, match="definitely_missing_package_xyz_123") as exc:
            DependencyManager().require(
                "definitely_missing_package_xyz_123", purpose="unit testing"
            )
        assert isinstance(exc.value, ImportError)

    def test_download_and_configuration_errors(self):
        dl_err = DownloadError("HTTP 503", "Retry later")
        assert isinstance(dl_err, FAMEXError)
        assert "HTTP 503" in str(dl_err)
        assert "Retry later" in str(dl_err)

        cfg_err = ConfigurationError("Bad option", "Use --cpu")
        assert issubclass(ConfigurationError, ValueError)
        assert isinstance(cfg_err, FAMEXError)
        assert isinstance(cfg_err, ValueError)
        assert "Bad option" in str(cfg_err)
        assert "Use --cpu" in str(cfg_err)


class TestStrategyErrors:
    def test_strategy_error_and_not_found(self):
        base = StrategyError("Test error")
        assert isinstance(base, FAMEXError)
        assert str(base) == "Test error"

        for available in (None, []):
            err = StrategyNotFoundError("nonexistent:strategy", available_strategies=available)
            assert isinstance(err, StrategyError)
            assert err.strategy_name == "nonexistent:strategy"
            assert err.available_strategies == []
            assert "nonexistent:strategy" in str(err)

        avail = ["minima:local", "ts:local", "path:neb"]
        with_avail = StrategyNotFoundError("nonexistent:strategy", available_strategies=avail)
        assert with_avail.available_strategies == avail
        for name in avail:
            assert name in str(with_avail)


def test_ts_validation_error_and_exception_pickling() -> None:
    ts_err = TSValidationError("Expected 1 imaginary frequency, got 0")
    assert isinstance(ts_err, StrategyError)
    assert isinstance(ts_err, RuntimeError)

    for exc in (
        FAMEXError("msg", "hint"),
        BackendError("uma", ["mock"], "minima"),
        DependencyError("torch", "ML", "pip install torch"),
        DownloadError("timeout", "check network"),
        ConfigurationError("invalid device", "use cpu"),
        StrategyNotFoundError("bad:strat", ["minima:local"]),
        ts_err,
    ):
        restored = pickle.loads(pickle.dumps(exc))
        assert type(restored) is type(exc)
        assert str(restored) == str(exc)

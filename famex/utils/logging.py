"""Core logging configuration for FAMEX."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

_quiet_context_local = threading.local()
_FAMEX_DEFAULT_HANDLER_ATTR = "_is_famex_default_handler"
_FAMEX_STREAM_TARGET_ATTR = "_famex_stream_target"


class _BelowWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno < logging.WARNING


SEPARATOR_LINE = "─" * 40
MARK_OK = "✓"
MARK_FAIL = "✗"
VERBOSE_DEBUG_LEVEL = 2


class FAMEXFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno == logging.INFO:
            return message
        if record.levelno == logging.DEBUG:
            return f"[DEBUG] {message}"
        if record.levelno == logging.WARNING:
            return f"⚠️  {message}"
        if record.levelno >= logging.ERROR:
            return f"❌ {message}"
        return message


def setup_famex_logging(
    verbosity: int = 1,
    force: bool = False,
    *,
    install_ml_filters: bool = False,
) -> None:
    if install_ml_filters:
        from famex.utils.ml_warnings import install_runtime_ml_filters

        install_runtime_ml_filters(verbosity=verbosity)

    # <=0=WARNING, 1=INFO; anything higher (incl. CLI -vvv) → DEBUG
    log_level = (
        logging.WARNING if verbosity <= 0 else (logging.INFO if verbosity == 1 else logging.DEBUG)
    )

    famex_logger = logging.getLogger("famex")
    famex_logger.setLevel(log_level)
    famex_logger.propagate = False

    ase_level = logging.DEBUG if verbosity >= VERBOSE_DEBUG_LEVEL else logging.WARNING
    logging.getLogger("ase").setLevel(ase_level)

    if force:
        famex_logger.handlers.clear()

    def _stream_and_level(target_name: str) -> tuple[Any, int]:
        if target_name == "stderr":
            return getattr(sys.stderr, "original_stderr", sys.stderr), max(
                log_level, logging.WARNING
            )
        return sys.stdout, log_level

    if not famex_logger.handlers:
        formatter = FAMEXFormatter()
        for target_name in ("stdout", "stderr"):
            stream, level = _stream_and_level(target_name)
            handler = logging.StreamHandler(stream)
            handler.setLevel(level)
            if target_name == "stdout":
                handler.addFilter(_BelowWarningFilter())
            handler.setFormatter(formatter)
            setattr(handler, _FAMEX_DEFAULT_HANDLER_ATTR, True)
            setattr(handler, _FAMEX_STREAM_TARGET_ATTR, target_name)
            famex_logger.addHandler(handler)
    else:
        for existing in famex_logger.handlers:
            if getattr(existing, _FAMEX_DEFAULT_HANDLER_ATTR, False):
                target_name = getattr(existing, _FAMEX_STREAM_TARGET_ATTR, "stdout")
                target_stream, level = _stream_and_level(target_name)
                existing.setLevel(level)
                if isinstance(existing, logging.StreamHandler) and (
                    getattr(existing.stream, "closed", False)
                    or existing.stream is not target_stream
                ):
                    if getattr(existing.stream, "closed", False):
                        existing.acquire()
                        try:
                            existing.stream = target_stream
                        finally:
                            existing.release()
                    else:
                        existing.setStream(target_stream)


def get_famex_logger(name: str) -> logging.Logger:
    if name != "famex" and not name.startswith("famex."):
        name = "famex" if name == "__main__" else f"famex.{name}"

    return logging.getLogger(name)


def is_in_quiet_context() -> bool:
    return getattr(_quiet_context_local, "depth", 0) > 0


def enter_quiet_context() -> None:
    depth = getattr(_quiet_context_local, "depth", 0) + 1
    _quiet_context_local.depth = depth


def exit_quiet_context() -> None:
    depth = max(0, getattr(_quiet_context_local, "depth", 0) - 1)
    _quiet_context_local.depth = depth


logger = get_famex_logger(__name__)


def print_model_info(
    backend: str,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    verbose: int = 1,
) -> None:
    """Log backend/model initialization details."""
    if verbose <= 0:
        return

    logger.info("\n🔧 Initializing %s Backend", backend.upper())
    logger.info("%s", SEPARATOR_LINE)

    if model_name:
        logger.info("Model: %s", model_name)

    if model_path:
        logger.info("Model Path: %s", model_path)

    if device:
        logger.info("Device: %s", device)
        from famex.utils.device import get_device_info, is_cuda_device

        if is_cuda_device(device):
            try:
                device_info = get_device_info(device, backend=backend)
                if device_info["gpu_name"]:
                    logger.info("GPU: %s", device_info["gpu_name"])
            except (ImportError, RuntimeError, ValueError, AttributeError) as exc:
                # Don't let GPU info fail the whole process
                logger.debug("Failed to get GPU info: %s", exc, exc_info=True)

    logger.info("%s", SEPARATOR_LINE)

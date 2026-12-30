"""ML warning suppression utilities for FAMEX.

Third-party backends (FairChem/UMA, PyTorch, Triton) emit noisy warnings and log
lines on every call. FAMEX suppresses them at normal verbosity (0-1) and only
allows them through at high verbosity (>=2).
"""

from __future__ import annotations

import contextlib
import io
import logging
import sys
import threading
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_UMA,
)
from famex.utils.logging import VERBOSE_DEBUG_LEVEL

if TYPE_CHECKING:
    from collections.abc import Generator

# Verbosity >= 2 shows backend noise; cap partial stderr line buffer size.
_ML_NOISE_VERBOSITY_THRESHOLD = VERBOSE_DEBUG_LEVEL
_MAX_STDERR_LINE_BUFFER = 8192

_NOISE_WARNING_SPECS: tuple[tuple[str, type[Warning]], ...] = (
    (r".*index_reduce\(\).*", UserWarning),
    (r".*torch\.jit\.script(_method)? is deprecated.*", DeprecationWarning),
    (r".*AnnAssign\.__init__ missing.*", DeprecationWarning),
    (r".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*", Warning),
    (r".*cuequivariance.*", Warning),
    (r".*extra keyword arguments on `Field`.*", DeprecationWarning),
)

_NOISE_SUBSTRINGS: tuple[str, ...] = (
    "NumExpr defaulting to",
    "Unable to initialize backend",
    "Failed to open libtpu.so",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",
    "cuequivariance is not available",
    "cuequivariance_ops",
    "You are using `torch.load` with `weights_only=False`",
    "Model is being compiled",
    "index_reduce()",
    "Profiler record function",
    "torch.jit.script_method",
    "torch.jit.script is deprecated",
    "AnnAssign.__init__",
)

_ERROR_LINE_MARKERS: tuple[str, ...] = (
    "Traceback (most recent call last)",
    "Error:",
    "Exception:",
)

_SUPPRESSED_LOGGER_NAMES = (
    "fairchem",
    "torch",
    "triton",
    "transformers",
    "e3nn",
    "numexpr.utils",
    "jax._src.xla_bridge",
)
_MODULE_WARNING_SPECS: tuple[tuple[type[Warning], str], ...] = (
    (UserWarning, r"e3nn(\.|$)"),
    (UserWarning, r"torch(\.|$)"),
    (UserWarning, r"fairchem(\.|$)"),
    (DeprecationWarning, r"torch(\.|$)"),
    (DeprecationWarning, r"triton(\.|$)"),
    (FutureWarning, r"transformers(\.|$)"),
)
_PYTORCH_CHECKPOINT_BACKENDS = frozenset(
    {BACKEND_UMA, BACKEND_MACE, BACKEND_ORB, BACKEND_PET, BACKEND_AIMNET2}
)


@dataclass
class _MLRuntimeSnapshot:
    warning_filters: list[Any] = field(default_factory=list)
    root_filters: list[Any] = field(default_factory=list)
    handler_filters: list[tuple[logging.Handler, list[Any]]] = field(default_factory=list)
    logger_levels: dict[str, int] = field(default_factory=dict)
    torch_logging_state: dict[str, Any] | None = None
    configured_quiet: bool | None = None
    pre_quiet_snapshot: _MLRuntimeSnapshot | None = None


_configured_quiet: bool | None = None
_runtime_lock = threading.RLock()
_runtime_restore_stack: list[_MLRuntimeSnapshot] = []
_pre_quiet_snapshot: _MLRuntimeSnapshot | None = None
_logger = logging.getLogger(__name__)
_torch_safe_globals_ready = False


def _allow_torch_legacy_checkpoint_globals() -> None:
    """Allow e3nn/FairChem checkpoints under PyTorch >=2.6 weights_only loads."""
    global _torch_safe_globals_ready
    with _runtime_lock:
        if _torch_safe_globals_ready:
            return
        try:
            import torch

            torch.serialization.add_safe_globals([slice])
        except (ImportError, AttributeError, RuntimeError, TypeError):
            return
        _torch_safe_globals_ready = True


class VerboseFilter(logging.Filter):
    """Filter to suppress verbose non-error messages from ML backends."""

    SUPPRESSED_LOGGERS = _SUPPRESSED_LOGGER_NAMES
    SUPPRESSED_PATTERNS = _NOISE_SUBSTRINGS

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.ERROR:
            return True
        if any(
            record.name == name or record.name.startswith(f"{name}.")
            for name in self.SUPPRESSED_LOGGERS
        ):
            return False
        message = record.getMessage()
        return all(pattern not in message for pattern in self.SUPPRESSED_PATTERNS)


def _get_torch_logging_internal() -> tuple[Any, Any] | None:
    if "torch" not in sys.modules:
        return None
    try:
        import torch._logging._internal as torch_log_internal

        log_state = getattr(torch_log_internal, "log_state", None)
        return (torch_log_internal, log_state) if log_state is not None else None
    except (ImportError, AttributeError, TypeError):
        return None


def _capture_torch_logging_state() -> dict[str, Any] | None:
    pair = _get_torch_logging_internal()
    if pair is None:
        return None
    _, log_state = pair
    return {
        "log_qname_to_level": dict(getattr(log_state, "log_qname_to_level", {})),
        "artifact_names": set(getattr(log_state, "artifact_names", ())),
    }


def _restore_torch_logging_state(state: dict[str, Any] | None) -> None:
    if state is None:
        return
    pair = _get_torch_logging_internal()
    if pair is None:
        return
    torch_log_internal, log_state = pair
    with contextlib.suppress(ImportError, AttributeError, TypeError, ValueError):
        if hasattr(log_state, "log_qname_to_level"):
            log_state.log_qname_to_level.clear()
            log_state.log_qname_to_level.update(state["log_qname_to_level"])
        if hasattr(log_state, "artifact_names"):
            log_state.artifact_names.clear()
            log_state.artifact_names.update(state["artifact_names"])
        init_logs = getattr(torch_log_internal, "_init_logs", None)
        if callable(init_logs):
            init_logs()


def _capture_ml_runtime() -> _MLRuntimeSnapshot:
    root_logger = logging.getLogger()
    return _MLRuntimeSnapshot(
        warning_filters=list(cast(Any, warnings.filters)),
        root_filters=list(root_logger.filters),
        handler_filters=[(h, list(h.filters)) for h in root_logger.handlers],
        logger_levels={name: logging.getLogger(name).level for name in _SUPPRESSED_LOGGER_NAMES},
        torch_logging_state=_capture_torch_logging_state(),
        configured_quiet=_configured_quiet,
        pre_quiet_snapshot=_pre_quiet_snapshot,
    )


def _apply_ml_runtime(snapshot: _MLRuntimeSnapshot) -> None:
    global _configured_quiet, _pre_quiet_snapshot
    cast(list[Any], warnings.filters)[:] = snapshot.warning_filters
    warnings._filters_mutated()  # type: ignore[attr-defined]
    root_logger = logging.getLogger()
    root_logger.filters[:] = snapshot.root_filters
    captured_handlers = {id(h) for h, _ in snapshot.handler_filters}
    for handler, filters in snapshot.handler_filters:
        handler.filters[:] = filters
    for handler in root_logger.handlers:
        if id(handler) not in captured_handlers:
            handler.filters[:] = [f for f in handler.filters if not isinstance(f, VerboseFilter)]
    for name, level in snapshot.logger_levels.items():
        logging.getLogger(name).setLevel(level)
    _restore_torch_logging_state(snapshot.torch_logging_state)
    _configured_quiet = snapshot.configured_quiet
    _pre_quiet_snapshot = snapshot.pre_quiet_snapshot


def push_ml_warnings_context() -> _MLRuntimeSnapshot:
    """Snapshot ML warning/logging state for later restoration."""
    with _runtime_lock:
        snapshot = _capture_ml_runtime()
        _runtime_restore_stack.append(snapshot)
        return snapshot


def pop_ml_warnings_context(token: _MLRuntimeSnapshot | None = None) -> None:
    """Restore ML warning/logging state from a context token (LIFO only)."""
    with _runtime_lock:
        if not _runtime_restore_stack:
            _logger.warning("pop_ml_warnings_context called with empty restore stack")
            return
        if token is not None and token is not _runtime_restore_stack[-1]:
            msg = (
                "pop_ml_warnings_context called out of order; refusing non-LIFO restore"
                if any(item is token for item in _runtime_restore_stack)
                else "pop_ml_warnings_context called with unknown token"
            )
            _logger.warning(msg)
            return
        _apply_ml_runtime(_runtime_restore_stack.pop())


def _silence_torch_structured_logging() -> None:
    if "torch" not in sys.modules:
        return
    pre_state = _capture_torch_logging_state()
    if pre_state is not None:
        snapshots = (
            (*_runtime_restore_stack, _pre_quiet_snapshot)
            if _pre_quiet_snapshot is not None
            else tuple(_runtime_restore_stack)
        )
        for snap in snapshots:
            if snap.torch_logging_state is None:
                snap.torch_logging_state = {
                    "log_qname_to_level": dict(pre_state["log_qname_to_level"]),
                    "artifact_names": set(pre_state["artifact_names"]),
                }
    with contextlib.suppress(ImportError, AttributeError, TypeError, ValueError):
        import torch._logging as torch_logging

        torch_logging.set_logs(all=logging.ERROR)


_BROAD_PATTERNS = (None, "", ".*", "^.*$")


def _pattern_str(pattern: Any) -> str | None:
    raw = getattr(pattern, "pattern", pattern)
    return raw if isinstance(raw, str) else None


def _spec_filter_active(
    filters: list[Any], spec_msg: str | None, spec_cat: type[Warning], spec_mod: str | None
) -> bool:
    for entry in filters:
        if len(entry) < 4:
            continue
        action, msg, cat, mod = entry[:4]
        if (len(entry) >= 5 and entry[4] != 0) or not isinstance(cat, type):
            continue
        mp, modp = _pattern_str(msg), _pattern_str(mod)
        if action == "ignore":
            if (
                issubclass(spec_cat, cat)
                and (mp == spec_msg if spec_msg is not None else mp in _BROAD_PATTERNS)
                and (modp == spec_mod if spec_mod is not None else modp in _BROAD_PATTERNS)
            ):
                return True
        elif (
            (issubclass(spec_cat, cat) or issubclass(cat, spec_cat))
            and (mp in _BROAD_PATTERNS or (spec_msg is not None and mp == spec_msg))
            and (modp in _BROAD_PATTERNS or (spec_mod is not None and modp == spec_mod))
        ):
            return False
    return False


def _quiet_warning_filters_present() -> bool:
    filters = cast(list[Any], warnings.filters)
    specs = [
        *((msg, cat, None) for msg, cat in _NOISE_WARNING_SPECS),
        *((None, cat, mod) for cat, mod in _MODULE_WARNING_SPECS),
    ]
    return all(_spec_filter_active(filters, msg, cat, mod) for msg, cat, mod in specs)


def _install_quiet_ml_state(*, only_if_missing: bool = False) -> None:
    if not (only_if_missing and _quiet_warning_filters_present()):
        for message, category in _NOISE_WARNING_SPECS:
            warnings.filterwarnings("ignore", message=message, category=category)
        for category, module in _MODULE_WARNING_SPECS:
            warnings.filterwarnings("ignore", category=category, module=module)

    root_logger = logging.getLogger()
    for target in (root_logger, *root_logger.handlers):
        if not any(isinstance(f, VerboseFilter) for f in target.filters):
            target.addFilter(VerboseFilter())
    for name in _SUPPRESSED_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.ERROR)
    _silence_torch_structured_logging()


def install_runtime_ml_filters(verbosity: int = 1) -> None:
    """Install or refresh session-wide ML noise filters."""
    global _configured_quiet, _pre_quiet_snapshot

    with _runtime_lock:
        quiet = verbosity < _ML_NOISE_VERBOSITY_THRESHOLD
        if _configured_quiet is quiet:
            if quiet:
                _install_quiet_ml_state(only_if_missing=True)
            return
        if quiet:
            if _pre_quiet_snapshot is None:
                _pre_quiet_snapshot = _capture_ml_runtime()
            _install_quiet_ml_state()
        elif _pre_quiet_snapshot is not None:
            _apply_ml_runtime(_pre_quiet_snapshot)
            _pre_quiet_snapshot = None
        _configured_quiet = quiet


class _FilteredStderr(io.TextIOBase):
    """Thread-safe filtered stderr delegating TextIOBase properties to the real stderr."""

    def __init__(self, original_stderr: Any) -> None:
        self.original_stderr = original_stderr
        self._buffer = ""
        self._bypass = False

    def writable(self) -> bool:
        return True

    @property
    def encoding(self) -> str:  # type: ignore[override]
        enc = getattr(self.original_stderr, "encoding", None)
        return str(enc) if isinstance(enc, str) and enc else "utf-8"

    @property
    def errors(self) -> str:  # type: ignore[override]
        err = getattr(self.original_stderr, "errors", None)
        return str(err) if isinstance(err, str) and err else "replace"

    def isatty(self) -> bool:
        fn = getattr(self.original_stderr, "isatty", None)
        if callable(fn):
            with contextlib.suppress(OSError, ValueError):
                return bool(fn())
        return False

    def fileno(self) -> int:
        fn = getattr(self.original_stderr, "fileno", None)
        if callable(fn):
            return int(fn())
        raise io.UnsupportedOperation("fileno")

    def _emit_line(self, line: str) -> None:
        is_error_line = any(marker in line for marker in _ERROR_LINE_MARKERS)
        is_noise = not is_error_line and any(pattern in line for pattern in _NOISE_SUBSTRINGS)
        if self._bypass or not is_noise:
            if not getattr(self.original_stderr, "closed", False):
                self.original_stderr.write(line)

    def write(self, text: str) -> int:
        if not text:
            return 0
        with _runtime_lock:
            self._buffer += text
            lines = self._buffer.splitlines(keepends=True)
            if lines and not lines[-1].endswith(("\n", "\r")):
                self._buffer = lines.pop()
            else:
                self._buffer = ""
            for segment in lines:
                self._emit_line(segment)
            if len(self._buffer) > _MAX_STDERR_LINE_BUFFER:
                pending, self._buffer = self._buffer, ""
                self._emit_line(pending)
        return len(text)

    def flush(self) -> None:
        with _runtime_lock:
            if self._buffer:
                pending, self._buffer = self._buffer, ""
                self._emit_line(pending)
            if not getattr(self.original_stderr, "closed", False):
                self.original_stderr.flush()

    def close(self) -> None:
        if not self.closed:
            self.flush()
            super().close()


_active_suppress_depth = 0
_active_filtered_stderr: _FilteredStderr | None = None
_active_outer_token: _MLRuntimeSnapshot | None = None


@contextlib.contextmanager
def suppress_ml_warnings() -> Generator[None, None, None]:
    """Context manager to suppress verbose warnings and info messages from ML backends."""
    global _active_suppress_depth, _active_filtered_stderr, _active_outer_token
    with _runtime_lock:
        if _active_suppress_depth == 0 or _active_filtered_stderr is None:
            _active_outer_token = push_ml_warnings_context()
            _active_filtered_stderr = _FilteredStderr(sys.stderr)
            install_runtime_ml_filters(verbosity=0)
            sys.stderr = _active_filtered_stderr
        _active_suppress_depth += 1
        active_stream = _active_filtered_stderr

    try:
        yield
    finally:
        with _runtime_lock:
            _active_suppress_depth = max(0, _active_suppress_depth - 1)
            if _active_suppress_depth == 0:
                active_stream.flush()
                active_stream._bypass = True
                if sys.stderr is active_stream:
                    sys.stderr = active_stream.original_stderr
                outer_tok = _active_outer_token
                _active_filtered_stderr = None
                _active_outer_token = None
                if outer_tok is not None:
                    try:
                        if _runtime_restore_stack and _runtime_restore_stack[-1] is outer_tok:
                            pop_ml_warnings_context(outer_tok)
                        else:
                            _apply_ml_runtime(outer_tok)
                    finally:
                        _runtime_restore_stack[:] = [
                            item for item in _runtime_restore_stack if item is not outer_tok
                        ]
            elif not getattr(active_stream.original_stderr, "closed", False):
                active_stream.original_stderr.flush()


@contextlib.contextmanager
def quiet_backend_loading(
    backend: str,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    show_model_info: bool = True,
    verbose: int = 1,
) -> Generator[None, None, None]:
    """Context manager for quiet backend loading with optional model info display."""
    from famex.utils.logging import (
        enter_quiet_context,
        exit_quiet_context,
        is_in_quiet_context,
        print_model_info,
    )

    was_already_in_context = is_in_quiet_context()
    enter_quiet_context()
    needs_torch_safe_globals = backend.strip().lower() in _PYTORCH_CHECKPOINT_BACKENDS

    try:
        if show_model_info and not was_already_in_context:
            print_model_info(backend, model_name, model_path, device, verbose=verbose)

        if verbose >= _ML_NOISE_VERBOSITY_THRESHOLD:
            if needs_torch_safe_globals:
                _allow_torch_legacy_checkpoint_globals()
            yield
        else:
            with suppress_ml_warnings():
                if needs_torch_safe_globals:
                    _allow_torch_legacy_checkpoint_globals()
                yield
    finally:
        exit_quiet_context()
        if verbose < _ML_NOISE_VERBOSITY_THRESHOLD:
            with _runtime_lock:
                if _configured_quiet is True:
                    _silence_torch_structured_logging()

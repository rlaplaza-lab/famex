"""ML warning suppression utilities for FAMEX.

Third-party backends (FairChem/UMA, PyTorch, Triton) emit noisy warnings and log
lines on every call. FAMEX suppresses them at normal verbosity (0–1) and only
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
from typing import TYPE_CHECKING, Any, TextIO, cast

from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_UMA,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

# Verbosity at which third-party ML noise is shown (Explorer/CLI -vv and above).
_ML_NOISE_VERBOSITY_THRESHOLD = 2

_configured_quiet: bool | None = None
_original_showwarning = warnings.showwarning

# Substrings matched against warning messages (case-insensitive via filterwarnings).
# Keep these broad enough to catch the exact FairChem / torch / triton lines users see.
_NOISE_WARNING_SPECS: tuple[tuple[str, type[Warning]], ...] = (
    (r".*index_reduce\(\).*", UserWarning),
    (r".*torch\.jit\.script(_method)? is deprecated.*", DeprecationWarning),
    (r".*AnnAssign\.__init__ missing.*", DeprecationWarning),
    (r".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*", Warning),
    (r".*cuequivariance.*", Warning),
    (r".*extra keyword arguments on `Field`.*", DeprecationWarning),
)

# Plain substrings used by logging filters and the showwarning gate.
_NOISE_SUBSTRINGS: tuple[str, ...] = (
    "NumExpr defaulting to",
    "Unable to initialize backend",
    "Failed to open libtpu.so",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",
    "cuequivariance",
    "weights_only",
    "Model is being compiled",
    "index_reduce()",
    "Profiler record function",
    "torch.jit.script_method",
    "torch.jit.script is deprecated",
    "AnnAssign.__init__",
)

_SUPPRESSED_LOGGER_NAMES = ("fairchem", "torch", "triton", "transformers", "e3nn")
_PYTORCH_CHECKPOINT_BACKENDS = frozenset(
    {BACKEND_UMA, BACKEND_MACE, BACKEND_ORB, BACKEND_PET, BACKEND_AIMNET2}
)


@dataclass
class _MLRuntimeSnapshot:
    showwarning: Callable[..., None]
    warning_filters: list[Any] = field(default_factory=list)
    root_filters: list[Any] = field(default_factory=list)
    logger_levels: dict[str, int] = field(default_factory=dict)
    configured_quiet: bool | None = None
    pre_quiet_snapshot: _MLRuntimeSnapshot | None = None


_runtime_lock = threading.RLock()
_runtime_restore_stack: list[_MLRuntimeSnapshot] = []
_pre_quiet_snapshot: _MLRuntimeSnapshot | None = None
_logger = logging.getLogger(__name__)
_torch_safe_globals_ready = False


def _allow_torch_legacy_checkpoint_globals() -> None:
    """Allow e3nn/FairChem checkpoints under PyTorch >=2.6 weights_only loads."""
    global _torch_safe_globals_ready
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

    SUPPRESSED_LOGGERS = [
        "numexpr.utils",
        "jax._src.xla_bridge",
        "fairchem",
        "torch",
        "transformers",
        "e3nn",
        "triton",
    ]

    SUPPRESSED_PATTERNS = list(_NOISE_SUBSTRINGS)

    def filter(self, record: logging.LogRecord) -> bool:
        """Return True if the record should be shown."""
        if record.levelno >= logging.ERROR:
            return True

        for logger_name in self.SUPPRESSED_LOGGERS:
            if record.name == logger_name or record.name.startswith(f"{logger_name}."):
                return False

        message = record.getMessage()
        return all(pattern not in message for pattern in self.SUPPRESSED_PATTERNS)


def _capture_ml_runtime() -> _MLRuntimeSnapshot:
    root_logger = logging.getLogger()
    levels = {name: logging.getLogger(name).level for name in _SUPPRESSED_LOGGER_NAMES}
    return _MLRuntimeSnapshot(
        showwarning=warnings.showwarning,
        warning_filters=list(cast(Any, warnings.filters)),
        root_filters=list(root_logger.filters),
        logger_levels=levels,
        configured_quiet=_configured_quiet,
        pre_quiet_snapshot=_pre_quiet_snapshot,
    )


def _apply_ml_runtime(snapshot: _MLRuntimeSnapshot) -> None:
    global _configured_quiet, _pre_quiet_snapshot
    warnings.showwarning = snapshot.showwarning
    cast(list[Any], warnings.filters)[:] = snapshot.warning_filters
    root_logger = logging.getLogger()
    root_logger.filters[:] = snapshot.root_filters
    for name, level in snapshot.logger_levels.items():
        logging.getLogger(name).setLevel(level)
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
        if token is None:
            token = _runtime_restore_stack[-1]
        elif all(item is not token for item in _runtime_restore_stack):
            _logger.warning("pop_ml_warnings_context called with unknown token")
            return
        elif token is not _runtime_restore_stack[-1]:
            _logger.warning(
                "pop_ml_warnings_context called out of order; refusing non-LIFO restore"
            )
            return
        restored = _runtime_restore_stack.pop()
        _apply_ml_runtime(restored)


def _message_is_ml_noise(message: str) -> bool:
    return any(pattern in message for pattern in _NOISE_SUBSTRINGS)


def _quiet_showwarning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    """Drop known ML-backend noise while quiet; otherwise delegate to active hook."""
    text = str(message)
    if _message_is_ml_noise(text):
        return
    # Also drop by filename for fairchem/torch/triton deprecations we listed.
    noisy_paths = (
        "fairchem/core/models/uma/escn_moe.py",
        "torch/jit/_script.py",
        "triton/compiler/code_generator.py",
    )
    if any(path in filename.replace("\\", "/") for path in noisy_paths):
        if category in (UserWarning, DeprecationWarning, FutureWarning):
            return
    delegate = _original_showwarning
    if (
        _pre_quiet_snapshot is not None
        and _pre_quiet_snapshot.showwarning is not _quiet_showwarning
    ):
        delegate = _pre_quiet_snapshot.showwarning
    delegate(message, category, filename, lineno, file=file, line=line)


def _silence_torch_structured_logging() -> None:
    """Quiet torch._logging W… lines once PyTorch is loaded (without eagerly importing torch)."""
    if "torch" not in sys.modules:
        return
    try:
        import torch._logging as torch_logging
    except ImportError:
        return
    try:
        torch_logging.set_logs(all=logging.ERROR)
    except (AttributeError, TypeError, ValueError):
        pass


def _install_quiet_ml_state() -> None:
    for message, category in _NOISE_WARNING_SPECS:
        warnings.filterwarnings("ignore", message=message, category=category)
    warnings.filterwarnings("ignore", category=UserWarning, module=r"e3nn(\.|$)")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch(\.|$)")
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"fairchem(\.|$)",
    )
    warnings.filterwarnings(
        "ignore",
        category=DeprecationWarning,
        module=r"torch(\.|$)",
    )
    warnings.filterwarnings(
        "ignore",
        category=DeprecationWarning,
        module=r"triton(\.|$)",
    )
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers(\.|$)")

    warnings.showwarning = _quiet_showwarning

    root_logger = logging.getLogger()
    if not any(isinstance(f, VerboseFilter) for f in root_logger.filters):
        root_logger.addFilter(VerboseFilter())

    for name in _SUPPRESSED_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.ERROR)

    _silence_torch_structured_logging()


def install_runtime_ml_filters(verbosity: int = 1) -> None:
    """Install or refresh session-wide ML noise filters.

    Parameters
    ----------
    verbosity :
        FAMEX verbosity. Noise is suppressed when ``verbosity < 2`` and allowed
        when ``verbosity >= 2``.
    """
    global _configured_quiet, _pre_quiet_snapshot

    with _runtime_lock:
        quiet = verbosity < _ML_NOISE_VERBOSITY_THRESHOLD
        if _configured_quiet is quiet:
            if quiet:
                _silence_torch_structured_logging()
            return

        if quiet:
            if _pre_quiet_snapshot is None:
                _pre_quiet_snapshot = _capture_ml_runtime()
            _install_quiet_ml_state()
        elif _pre_quiet_snapshot is not None:
            _apply_ml_runtime(_pre_quiet_snapshot)
            _pre_quiet_snapshot = None
        else:
            warnings.showwarning = _original_showwarning

        _configured_quiet = quiet


@contextlib.contextmanager
def suppress_ml_warnings() -> Generator[list[str], None, None]:
    """Context manager to suppress verbose warnings and info messages from ML backends."""
    with _runtime_lock:
        token = push_ml_warnings_context()
        root_logger = logging.getLogger()
        original_stderr = sys.stderr
        captured_messages: list[str] = []

        class FilteredStderr(io.TextIOBase):
            """Filtered stderr that suppresses verbose backend messages."""

            def __init__(self) -> None:
                self._buffer = ""

            def _emit_line(self, line: str) -> None:
                if not _message_is_ml_noise(line):
                    if not getattr(original_stderr, "closed", False):
                        original_stderr.write(line)
                    captured_messages.append(line)

            def write(self, text: str) -> int:
                if not text:
                    return 0
                self._buffer += text
                while "\n" in self._buffer:
                    line, self._buffer = self._buffer.split("\n", 1)
                    self._emit_line(line + "\n")
                return len(text)

            def flush(self) -> None:
                if self._buffer:
                    pending = self._buffer
                    self._buffer = ""
                    self._emit_line(pending)
                if not getattr(original_stderr, "closed", False):
                    original_stderr.flush()

            def close(self) -> None:
                if not self.closed:
                    self.flush()
                    super().close()

        filtered_stderr = FilteredStderr()
        install_runtime_ml_filters(verbosity=0)
        if not any(isinstance(f, VerboseFilter) for f in root_logger.filters):
            root_logger.addFilter(VerboseFilter())
        sys.stderr = filtered_stderr

    try:
        yield captured_messages
    finally:
        with _runtime_lock:
            filtered_stderr.flush()
            if sys.stderr is filtered_stderr:
                sys.stderr = original_stderr
            pop_ml_warnings_context(token)


@contextlib.contextmanager
def quiet_backend_loading(
    backend: str,
    model_name: str | None = None,
    model_path: str | None = None,
    device: str | None = None,
    show_model_info: bool = True,
    verbose: int = 1,
) -> Generator[list[str], None, None]:
    """Context manager for quiet backend loading with optional model info display."""
    from famex.utils.logging import (
        enter_quiet_context,
        exit_quiet_context,
        is_in_quiet_context,
        print_model_info,
    )

    was_already_in_context = is_in_quiet_context()
    enter_quiet_context()

    try:
        if backend.lower() in _PYTORCH_CHECKPOINT_BACKENDS:
            _allow_torch_legacy_checkpoint_globals()
        if show_model_info and not was_already_in_context:
            print_model_info(backend, model_name, model_path, device, verbose=verbose)

        with suppress_ml_warnings() as captured:
            yield captured
    finally:
        exit_quiet_context()
        if verbose < _ML_NOISE_VERBOSITY_THRESHOLD and _configured_quiet is not False:
            _silence_torch_structured_logging()

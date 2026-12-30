"""Shared helpers for backend calculator loading."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

import numpy as np

from famex.core.exceptions import FAMEXError
from famex.utils.device import is_cuda_oom, release_cuda_cache, tensor_to_numpy
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading
from famex.utils.path_security import (
    validate_optional_model_path as validate_optional_model_path,
)

_T = TypeVar("_T")

logger = get_famex_logger(__name__)

_LOAD_ERROR_RULES: tuple[tuple[tuple[type[BaseException], ...], type[BaseException], str], ...] = (
    ((ImportError,), ImportError, "missing required dependencies"),
    ((ValueError,), ValueError, "invalid model configuration"),
    ((TypeError, KeyError), RuntimeError, "backend API/dependency mismatch"),
    ((OSError,), RuntimeError, "file access error"),
    ((RuntimeError,), RuntimeError, "runtime error"),
)

BACKEND_LOAD_EXCEPTIONS: tuple[type[BaseException], ...] = tuple(
    exc_type for catch_types, _, _ in _LOAD_ERROR_RULES for exc_type in catch_types
)


def callable_parameters(fn: Any) -> Mapping[str, Any]:
    """Return ``inspect.signature(fn).parameters`` or an empty mapping if uninspectable."""
    try:
        return inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}


def _clear_exception_tracebacks(exc: BaseException | None) -> None:
    """Detach frame tracebacks from ``exc`` and its cause/context chain before GC."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cur.__traceback__ = None
        if cur.__cause__ is not None and id(cur.__cause__) not in seen:
            _clear_exception_tracebacks(cur.__cause__)
        cur = cur.__context__


def run_with_oom_release(
    fn: Callable[[], _T],
    *,
    caught: tuple[type[BaseException], ...],
    catch_dependency_error: bool = False,
    reraise_non_oom: bool = False,
) -> tuple[_T | None, bool, BaseException | None]:
    """Run ``fn()``, releasing CUDA memory outside the ``except`` block on OOM.

    Always re-raises :class:`FAMEXError` (except :class:`DependencyError` when
    ``catch_dependency_error=True``). When ``reraise_non_oom=True``, re-raises
    caught exceptions that are not CUDA OOM errors. Returns ``(value, was_oom, exc)``.
    """
    from famex.core.exceptions import DependencyError

    was_oom = False
    caught_exc: BaseException | None = None
    try:
        return fn(), False, None
    except FAMEXError as exc:
        if not (catch_dependency_error and isinstance(exc, DependencyError)):
            raise
        caught_exc = exc
    except caught as exc:
        was_oom = is_cuda_oom(exc)
        if reraise_non_oom and not was_oom:
            raise
        caught_exc = exc
    if was_oom:
        _clear_exception_tracebacks(caught_exc)
        release_cuda_cache(run_gc=True)
    return None, was_oom, caught_exc


def unpack_batch_energy_forces(
    out: Any,
    n_atoms_per_system: Sequence[int],
    *,
    want_energy: bool,
    want_forces: bool,
    label: str,
    forces_list: Sequence[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Validate and unpack batched ``energy``/``forces`` dict into per-system result dicts."""
    if not isinstance(out, dict):
        raise TypeError(f"{label} returned {type(out)!r}, expected a dict")
    n_systems = len(n_atoms_per_system)

    energies_np: np.ndarray | None = None
    if want_energy:
        raw_e = out.get("energy")
        if raw_e is None:
            raise KeyError(f"{label} output missing requested 'energy'")
        energies_np = tensor_to_numpy(raw_e).reshape(-1)
        if energies_np.size != n_systems:
            raise ValueError(f"Expected {n_systems} energies from {label}, got {energies_np.size}")

    resolved_forces: Any = forces_list
    if want_forces and resolved_forces is not None:
        if len(resolved_forces) != n_systems:
            raise ValueError(
                f"Expected {n_systems} force arrays from {label}, got {len(resolved_forces)}"
            )
    elif want_forces and resolved_forces is None:
        raw_f = out.get("forces")
        if raw_f is None:
            raise KeyError(f"{label} output missing requested 'forces'")
        f_arr = tensor_to_numpy(raw_f)
        if f_arr.ndim == 2 and n_systems == 1:
            f_arr = f_arr[None, :, :]
        if f_arr.ndim != 3 or f_arr.shape[0] != n_systems:
            raise ValueError(
                f"{label} forces shape {f_arr.shape} incompatible with batch size {n_systems}"
            )
        resolved_forces = f_arr

    entries: list[dict[str, Any]] = []
    for idx, n_atoms in enumerate(n_atoms_per_system):
        entry: dict[str, Any] = {}
        if want_energy and energies_np is not None:
            entry["energy"] = float(energies_np[idx])
        if want_forces and resolved_forces is not None:
            sys_f = np.array(resolved_forces[idx], dtype=np.float64, copy=True)
            if sys_f.shape != (n_atoms, 3):
                raise ValueError(
                    f"{label} forces shape {sys_f.shape} for system {idx} "
                    f"does not match ({n_atoms}, 3)"
                )
            entry["forces"] = sys_f
        entries.append(entry)
    return entries


@contextmanager
def load_backend_calculator(
    backend: str,
    model_name: str | None,
    *,
    quiet: bool = True,
) -> Generator[None, None, None]:
    """Quiet-load a backend calculator and rewrite load failures."""
    try:
        if quiet:
            with quiet_backend_loading(
                backend,
                model_name,
                show_model_info=False,
            ):
                yield
        else:
            yield
    except FAMEXError:
        raise
    except BACKEND_LOAD_EXCEPTIONS as exc:
        label = model_name or backend
        for catch_types, raise_type, reason in _LOAD_ERROR_RULES:
            if isinstance(exc, catch_types):
                msg = f"Failed to load {backend} model '{label}': {reason}. Error: {exc}"
                logger.debug("%s", msg)
                raise raise_type(msg) from exc
        raise

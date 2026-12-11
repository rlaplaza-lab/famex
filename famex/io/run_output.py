"""Choose and write the default geometry for a run, plus optional history."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

from ase import Atoms

from famex.utils.path_security import has_unsafe_components, sanitize_filename

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+\Z")


class RunOutputResult(NamedTuple):
    written_paths: list[str]
    frame_count: int


def _validate_run_token(name: str, value: str) -> str:
    if not isinstance(value, str) or not _SAFE_TOKEN_RE.match(value):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _normalize_stem(stem: str) -> str:
    if not isinstance(stem, str) or not stem.strip():
        raise ValueError("Output stem must be a non-empty string")
    stripped = stem.strip().rstrip("/\\")
    if not stripped or not Path(stripped).name:
        raise ValueError(f"Invalid output stem: {stem!r}")
    return stripped


def default_output_name(stem: str, target: str, strategy: str) -> str:
    """Return the default artifact name for a target and strategy."""
    clean_stem = _normalize_stem(stem)
    clean_target = _validate_run_token("target", target)
    clean_strategy = _validate_run_token("strategy", strategy)
    if clean_strategy == "local":
        return f"{clean_stem}.{clean_target}.xyz"
    return f"{clean_stem}.{clean_target}.{clean_strategy}.xyz"


def history_output_name(stem: str, target: str, strategy: str, tag: str) -> str:
    """Return an optional-file name with ``tag`` on the last token."""
    clean_stem = _normalize_stem(stem)
    clean_target = _validate_run_token("target", target)
    clean_strategy = _validate_run_token("strategy", strategy)
    clean_tag = _validate_run_token("tag", tag)
    if clean_strategy == "local":
        return f"{clean_stem}.{clean_target}_{clean_tag}.xyz"
    return f"{clean_stem}.{clean_target}.{clean_strategy}_{clean_tag}.xyz"


def select_default_frames(result: dict[str, Any], target: str) -> Atoms | list[Atoms]:
    """Select the geometry the target writes by default."""
    optimized = result.get("optimized_atoms")
    if target == "minima":
        return _minima_frames(optimized)
    if target == "ts":
        return _single_structure(optimized)
    if target == "path":
        trajectory = result.get("trajectory")
        return _path_frames(optimized if trajectory is None else trajectory)
    msg = f"Unknown target: {target}"
    raise ValueError(msg)


def write_run_outputs(
    result: dict[str, Any],
    stem: str,
    *,
    target: str,
    strategy: str,
    output: str | Path | None = None,
    history: bool = False,
) -> RunOutputResult:
    """Write the default artifact and, when asked, geometry history."""
    effective_stem = _normalize_stem(stem)
    if output is None and has_unsafe_components(effective_stem):
        effective_stem = sanitize_filename(Path(effective_stem).name, allow_path_sep=False)

    if output is not None:
        default_path = str(Path(output))
    else:
        default_path = default_output_name(effective_stem, target, strategy)
    written = [default_path]
    default_frames = select_default_frames(result, target)
    frame_count = len(default_frames) if isinstance(default_frames, list) else 1
    _write_frames(default_frames, default_path)

    if not history:
        return RunOutputResult(written, frame_count)

    if target == "path" and strategy == "irc":
        for tag, key in (("forward", "forward_path"), ("reverse", "backward_path")):
            branch = _frame_list(result.get(key))
            if branch is None:
                continue
            path = _place_history(default_path, effective_stem, target, strategy, tag)
            _write_frames(branch, path)
            written.append(path)

    trajectory = _frame_list(result.get("optimization_trajectory"))
    if trajectory is not None:
        path = _place_history(default_path, effective_stem, target, strategy, "trajectory")
        _write_frames(trajectory, path)
        written.append(path)

    if target == "ts":
        search = result.get("search_path")
        if strategy == "growing_string" and _frame_list(search) is None:
            search = result.get("trajectory")
        band = _frame_list(search)
        if band is not None:
            path = _place_history(default_path, effective_stem, target, strategy, "path")
            _write_frames(band, path)
            written.append(path)

    return RunOutputResult(written, frame_count)


def _place_history(
    default_path: str | Path,
    stem: str,
    target: str,
    strategy: str,
    tag: str,
) -> str:
    filename = Path(history_output_name(stem, target, strategy, tag)).name
    return str(Path(default_path).parent / filename)


def _write_frames(frames: Atoms | list[Atoms], path: str | Path) -> None:
    from famex.core.file_io import write_atoms_safely, write_trajectory_safely

    if isinstance(frames, Atoms):
        write_atoms_safely(frames, path)
        return
    write_trajectory_safely(frames, path)


def _minima_frames(value: Any) -> Atoms | list[Atoms]:
    if isinstance(value, Atoms):
        return value
    frames = _frame_list(value)
    if frames is None:
        msg = "Minima output must be one or more structures"
        raise TypeError(msg)
    if len(frames) == 1:
        return frames[0]
    return frames


def _single_structure(value: Any) -> Atoms:
    if isinstance(value, Atoms):
        return value
    frames = _frame_list(value)
    if frames is not None and len(frames) == 1:
        return frames[0]
    msg = "TS output must be a single structure"
    raise TypeError(msg)


def _path_frames(value: Any) -> list[Atoms]:
    if isinstance(value, Atoms):
        return [value]
    frames = _frame_list(value)
    if frames is None:
        msg = "Path output must be a reactant-to-product trajectory"
        raise TypeError(msg)
    return frames


def _frame_list(value: Any) -> list[Atoms] | None:
    if isinstance(value, list) and value and all(isinstance(item, Atoms) for item in value):
        return value
    return None


__all__ = [
    "RunOutputResult",
    "default_output_name",
    "history_output_name",
    "select_default_frames",
    "write_run_outputs",
]

"""Choose and write the default geometry for a run, plus optional history."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, NamedTuple

from ase import Atoms

from famex.utils.path_security import (
    PathSecurityError,
    has_unsafe_components,
    reject_empty_or_dot_path,
    validate_filename_token,
    validate_output_path,
)


class RunOutputResult(NamedTuple):
    written_paths: list[str]
    frame_count: int


def _normalize_stem(stem: str) -> str:
    stripped = reject_empty_or_dot_path(stem, label="output stem")
    if has_unsafe_components(stripped):
        raise PathSecurityError(f"Unsafe output stem: {stem!r}")
    return stripped


def default_output_name(stem: str, target: str, strategy: str) -> str:
    """Return the default artifact name for a target and strategy."""
    clean_stem = _normalize_stem(stem)
    clean_target = validate_filename_token(target, name="target")
    clean_strategy = validate_filename_token(strategy, name="strategy")
    if clean_strategy == "local":
        return f"{clean_stem}.{clean_target}.xyz"
    return f"{clean_stem}.{clean_target}.{clean_strategy}.xyz"


def history_output_name(stem: str, target: str, strategy: str, tag: str) -> str:
    """Return an optional-file name with ``tag`` on the last token."""
    base = default_output_name(stem, target, strategy)
    clean_tag = validate_filename_token(tag, name="tag")
    root, ext = os.path.splitext(base)
    return f"{root}_{clean_tag}{ext or '.xyz'}"


def as_atoms_list(value: Any, *, allow_single: bool = True) -> list[Atoms] | None:
    """Return a non-empty ``list[Atoms]`` from ``Atoms`` or a sequence of ``Atoms``, else ``None``."""
    if allow_single and isinstance(value, Atoms):
        return [value]
    if (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(item, Atoms) for item in value)
    ):
        return list(value)
    return None


def select_default_frames(result: dict[str, Any], target: str) -> Atoms | list[Atoms]:
    """Select the geometry the target writes by default."""
    optimized = result.get("optimized_atoms")
    if target == "minima":
        frames = as_atoms_list(optimized)
        if frames is None:
            raise TypeError("Minima output must be one or more structures")
        return frames[0] if len(frames) == 1 else frames
    if target == "ts":
        frames = as_atoms_list(optimized)
        if frames is not None and len(frames) == 1:
            return frames[0]
        raise TypeError("TS output must be a single structure")
    if target == "path":
        raw = result.get("trajectory")
        frames = as_atoms_list(optimized if raw is None else raw)
        if frames is None:
            raise TypeError("Path output must be a reactant-to-product trajectory")
        return frames
    raise ValueError(f"Unknown target: {target}")


def _resolve_output_targets(
    stem: str,
    *,
    target: str,
    strategy: str,
    output: str | Path | None,
    history: bool,
) -> tuple[str, str]:
    if output is None:
        effective_stem = _normalize_stem(stem)
        return default_output_name(effective_stem, target, strategy), effective_stem
    output_path = validate_output_path(output)
    effective_stem = _normalize_stem(output_path.stem) if history else ""
    return str(output_path), effective_stem


def _expected_history_tags(target: str, strategy: str) -> tuple[str, ...]:
    tags: list[str] = []
    if target == "path" and strategy == "irc":
        tags.extend(("forward", "reverse"))
    if not (target == "path" and strategy in {"irc", "interpolate"}):
        tags.append("trajectory")
    if target == "ts":
        tags.append("path")
    return tuple(tags)


def results_json_path(output_path: str | Path) -> str:
    """Return the companion ``.json`` results path for ``output_path``."""
    raw = os.fspath(output_path)
    reject_empty_or_dot_path(str(raw), label="output path")
    stem_str, ext_str = os.path.splitext(str(raw))
    return f"{stem_str}_results.json" if ext_str.lower() == ".json" else f"{stem_str}.json"


def validate_run_output_paths(
    stem: str,
    *,
    target: str,
    strategy: str,
    output: str | Path | None = None,
    history: bool = False,
    write_modes: bool = False,
    write_json: bool = False,
) -> None:
    """Preflight-validate primary, history, JSON results, and vibrational-mode output paths."""
    default_path, effective_stem = _resolve_output_targets(
        stem, target=target, strategy=strategy, output=output, history=history
    )
    validated_default = validate_output_path(default_path)
    if history:
        for tag in _expected_history_tags(target, strategy):
            validate_output_path(
                _place_history(
                    default_path,
                    effective_stem,
                    target,
                    strategy,
                    tag,
                    custom_output=output is not None,
                )
            )
    if write_json:
        validate_output_path(results_json_path(validated_default))
    if write_modes:
        from famex.io.modes import modes_output_dir

        validate_output_path(modes_output_dir(default_path))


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
    default_path, effective_stem = _resolve_output_targets(
        stem, target=target, strategy=strategy, output=output, history=history
    )
    written = [default_path]
    default_frames = select_default_frames(result, target)
    frame_count = len(default_frames) if isinstance(default_frames, list) else 1
    _write_frames(default_frames, default_path)

    if not history:
        return RunOutputResult(written, frame_count)

    search_path = result.get("search_path")
    if strategy == "growing_string" and as_atoms_list(search_path, allow_single=False) is None:
        search_path = result.get("trajectory")
    tag_sources: dict[str, Any] = {
        "forward": result.get("forward_path"),
        "reverse": result.get("backward_path"),
        "trajectory": result.get("optimization_trajectory"),
        "path": search_path,
    }

    for tag in _expected_history_tags(target, strategy):
        frames = as_atoms_list(tag_sources.get(tag), allow_single=False)
        if frames is None:
            continue
        path = _place_history(
            default_path,
            effective_stem,
            target,
            strategy,
            tag,
            custom_output=output is not None,
        )
        _write_frames(frames, path)
        written.append(path)

    return RunOutputResult(written, frame_count)


def _place_history(
    default_path: str | Path,
    stem: str,
    target: str,
    strategy: str,
    tag: str,
    *,
    custom_output: bool = False,
) -> str:
    if custom_output:
        clean_tag = validate_filename_token(tag, name="history tag")
        filename = f"{stem}_{clean_tag}.xyz"
    else:
        filename = Path(history_output_name(stem, target, strategy, tag)).name
    default_p = Path(default_path)
    candidate = default_p.parent / filename
    if candidate.resolve(strict=False) == default_p.resolve(strict=False):
        candidate = default_p.parent / f"{candidate.stem}_history{candidate.suffix}"
    return str(candidate)


def _write_frames(frames: Atoms | list[Atoms], path: str | Path) -> None:
    from famex.core.file_io import write_atoms_safely, write_trajectory_safely

    if isinstance(frames, Atoms):
        write_atoms_safely(frames, path)
    else:
        write_trajectory_safely(frames, path)


__all__ = [
    "RunOutputResult",
    "as_atoms_list",
    "default_output_name",
    "history_output_name",
    "results_json_path",
    "select_default_frames",
    "validate_run_output_paths",
    "write_run_outputs",
]

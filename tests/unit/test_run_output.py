"""Tests for target-based output names and geometry-history recording."""

from __future__ import annotations

from pathlib import Path

import pytest
from ase import Atoms

from famex.core.explorer import Explorer
from famex.io.modes import modes_output_dir
from famex.io.run_output import (
    _normalize_stem,
    default_output_name,
    history_output_name,
    select_default_frames,
    write_run_outputs,
)
from famex.io.xyz_io import read_xyz_with_metadata
from famex.utils.path_security import PathSecurityError
from tests.helpers import h2_atoms


def test_default_names_drop_local_and_keep_strategy() -> None:
    assert default_output_name("water", "minima", "local") == "water.minima.xyz"
    assert default_output_name("water", "ts", "local") == "water.ts.xyz"
    assert default_output_name("water", "ts", "growing_string") == "water.ts.growing_string.xyz"
    assert default_output_name("reactant", "path", "neb") == "reactant.path.neb.xyz"
    assert default_output_name("ts", "path", "irc") == "ts.path.irc.xyz"


def test_mode_directory_sits_beside_the_geometry_file() -> None:
    assert modes_output_dir("water.minima.xyz") == Path("water.minima_modes")
    assert modes_output_dir("/tmp/custom/out.xyz") == Path("/tmp/custom/out_modes")


def test_history_names_append_tag_to_last_token() -> None:
    assert history_output_name("water", "minima", "local", "trajectory") == (
        "water.minima_trajectory.xyz"
    )
    assert history_output_name("water", "ts", "growing_string", "path") == (
        "water.ts.growing_string_path.xyz"
    )
    assert history_output_name("water", "ts", "cineb", "trajectory") == (
        "water.ts.cineb_trajectory.xyz"
    )
    assert history_output_name("ts", "path", "irc", "forward") == "ts.path.irc_forward.xyz"
    assert history_output_name("ts", "path", "irc", "reverse") == "ts.path.irc_reverse.xyz"
    assert history_output_name("r", "path", "neb", "trajectory") == "r.path.neb_trajectory.xyz"


def test_ts_default_is_the_single_saddle_not_the_band() -> None:
    saddle = h2_atoms(0.8, axis="z")
    band = [saddle, saddle.copy(), saddle.copy()]
    result = {"optimized_atoms": saddle, "trajectory": band, "search_path": band}

    selected = select_default_frames(result, "ts")

    assert selected is saddle


def test_path_default_is_the_end_to_end_trajectory() -> None:
    reactant, product = h2_atoms(0.7, axis="z"), h2_atoms(1.4, axis="z")
    path = [reactant, product]
    result = {"optimized_atoms": reactant, "trajectory": path}

    assert select_default_frames(result, "path") == path


def test_write_run_outputs_places_history_beside_custom_output(tmp_path) -> None:
    saddle = h2_atoms(0.8, axis="z")
    saddle.info = {"charge": 0, "spin": 1}
    step = saddle.copy()
    step.info = {"charge": 0, "spin": 1, "step": 0}
    band = [saddle.copy(), saddle.copy()]
    for index, image in enumerate(band):
        image.info = {"charge": 0, "spin": 1, "image": index}
    result = {
        "optimized_atoms": saddle,
        "optimization_trajectory": [step],
        "search_path": band,
        "trajectory": band,
    }
    custom = tmp_path / "custom.xyz"

    output_result = write_run_outputs(
        result,
        str(tmp_path / "water"),
        target="ts",
        strategy="growing_string",
        output=str(custom),
        history=True,
    )

    assert output_result.written_paths[0] == str(custom)
    assert output_result.frame_count == 1
    assert custom.exists()
    assert (tmp_path / "custom_trajectory.xyz").exists()
    assert (tmp_path / "custom_path.xyz").exists()
    frames = read_xyz_with_metadata(tmp_path / "custom_path.xyz", frame="all")
    assert isinstance(frames, list)
    assert len(frames) == 2

    # Second run on the same input stem with a different --output does not collide.
    custom2 = tmp_path / "custom_run2.xyz"
    write_run_outputs(
        result,
        str(tmp_path / "water"),
        target="ts",
        strategy="growing_string",
        output=str(custom2),
        history=True,
    )
    assert (tmp_path / "custom_run2_trajectory.xyz").exists()
    assert (tmp_path / "custom_trajectory.xyz").exists()


def test_write_run_outputs_accepts_path_and_nested_dir(tmp_path) -> None:
    atoms = h2_atoms(axis="z")
    nested = tmp_path / "deep" / "nested" / "out.xyz"
    result = write_run_outputs(
        {"optimized_atoms": atoms},
        "water",
        target="minima",
        strategy="local",
        output=nested,
    )
    assert result.written_paths[0] == str(nested)
    assert nested.exists()


def test_irc_history_writes_only_branches_that_exist(tmp_path) -> None:
    from famex.io.run_output import validate_run_output_paths

    ts = h2_atoms(0.9, axis="z")
    forward = [ts.copy()]
    out = tmp_path / "ts.path.irc.xyz"
    validate_run_output_paths("ts", target="path", strategy="irc", output=out, history=True)
    result = {
        "optimized_atoms": ts,
        "trajectory": [ts, *forward],
        "forward_path": forward,
        "backward_path": [],
        "optimization_trajectory": [ts.copy(), ts.copy()],
    }

    output_result = write_run_outputs(
        result,
        "ts",
        target="path",
        strategy="irc",
        output=str(out),
        history=True,
    )

    assert out.exists()
    assert (tmp_path / "ts.path.irc_forward.xyz").exists()
    assert not (tmp_path / "ts.path.irc_reverse.xyz").exists()
    assert not (tmp_path / "ts.path.irc_trajectory.xyz").exists()
    assert len(output_result.written_paths) == 2
    assert output_result.frame_count == 2


def test_record_history_local_minima_keeps_more_than_the_final_structure(
    h2_molecule,
) -> None:
    atoms = h2_molecule.copy()
    positions = atoms.get_positions()
    positions[1, 0] += 0.4
    atoms.set_positions(positions)
    explorer = Explorer(atoms, backend="mock", target="minima", strategy="local")

    plain = explorer.run(steps=2, fmax=1e-8)
    recorded = explorer.run(steps=2, fmax=1e-8, record_history=True)

    assert "optimization_trajectory" not in plain
    frames = recorded["optimization_trajectory"]
    assert isinstance(frames, list)
    assert len(frames) > 1
    assert all(isinstance(frame, Atoms) for frame in frames)


def test_path_default_falls_back_to_optimized_when_trajectory_is_none() -> None:
    atoms = h2_atoms(axis="z")
    result = {"optimized_atoms": atoms, "trajectory": None}
    assert select_default_frames(result, "path") == [atoms]


def test_write_run_outputs_with_custom_output_and_special_char_input_dir(tmp_path: Path) -> None:
    atoms = h2_atoms(axis="z")
    custom_out = tmp_path / "safe_out" / "result.xyz"
    res = write_run_outputs(
        {"optimized_atoms": atoms, "optimization_trajectory": [atoms, atoms.copy()]},
        "/tmp/dir$special/../weird/water",
        target="minima",
        strategy="local",
        output=custom_out,
        history=True,
    )
    assert custom_out.exists()
    hist_path = custom_out.parent / "result_trajectory.xyz"
    assert hist_path.exists()
    assert res.written_paths == [str(custom_out), str(hist_path)]


def test_run_output_blocks_traversal_in_public_name_helpers() -> None:
    with pytest.raises(PathSecurityError, match="Unsafe output stem"):
        default_output_name("../../etc/passwd", "minima", "local")
    with pytest.raises(PathSecurityError, match="Unsafe output stem"):
        history_output_name("../../etc/passwd", "minima", "local", "opt")
    with pytest.raises(PathSecurityError, match="Unsafe output stem"):
        _normalize_stem("foo/.")
    from famex.io.run_output import results_json_path, validate_run_output_paths

    for trailing in ("run/", "nested/dir/", "dir\\"):
        with pytest.raises(PathSecurityError, match="trailing path separator"):
            results_json_path(trailing)
        with pytest.raises(PathSecurityError, match="trailing path separator"):
            validate_run_output_paths(
                "stem",
                target="minima",
                strategy="local",
                output=trailing,
                history=False,
                write_json=True,
            )

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock

import click
import numpy as np
import pytest
from ase import Atoms
from click.testing import CliRunner

from famex.backends.cache import ModelCache
from famex.cli.cache_commands import cache
from famex.cli.cli import (
    _handle_frequency_results,
    _load_two_ended_inputs,
    _prepare_mode_output,
    _run_optimization,
    _vibrational_mode_jobs,
    main,
    minima,
    path,
    ts,
)
from famex.cli.cli_helpers import (
    _coerce_to_atoms,
    _is_finite_number,
    load_atoms_from_xyz,
    parse_kv_pairs,
    print_frequency_summary,
    save_results_json,
    validate_frequency_analysis,
    write_atoms,
)


class TestParseKVPairs:
    def test_parse_basic_pairs(self):
        pairs = ["k=5.0", "steps=100", "name=test"]
        result = parse_kv_pairs(pairs)

        assert result["k"] == 5.0
        assert result["steps"] == 100
        assert result["name"] == "test"

    def test_parse_bool_values(self):
        pairs = ["verbose=true", "quiet=false"]
        result = parse_kv_pairs(pairs)

        assert result["verbose"] is True
        assert result["quiet"] is False

    def test_parse_int_float(self):
        pairs = ["count=42", "weight=3.14"]
        result = parse_kv_pairs(pairs)

        assert isinstance(result["count"], int)
        assert isinstance(result["weight"], float)
        assert result["count"] == 42
        assert result["weight"] == 3.14

    def test_parse_string_values(self):
        pairs = ["path=/some/path", "message=hello world"]
        result = parse_kv_pairs(pairs)

        assert result["path"] == "/some/path"
        assert result["message"] == "hello world"

    def test_parse_empty_list(self):
        result = parse_kv_pairs([])
        assert result == {}

    def test_parse_invalid_format(self):
        import click

        with pytest.raises(click.BadParameter, match="Expected key=value"):
            parse_kv_pairs(["invalid", "valid=value"])

    def test_parse_scientific_float(self):
        result = parse_kv_pairs(["hessian_delta=1e-3"])
        assert result["hessian_delta"] == pytest.approx(1e-3)
        assert isinstance(result["hessian_delta"], float)

    def test_parse_with_spaces(self):
        pairs = [" key = value ", "k2=v2"]
        result = parse_kv_pairs(pairs)

        assert result["key"] == "value"
        assert result["k2"] == "v2"

    @pytest.mark.parametrize("bad_value", ["nan", "NaN", "inf", "-inf", "+inf", "infinity"])
    def test_parse_rejects_non_finite_floats(self, bad_value):
        with pytest.raises(click.BadParameter, match="Non-finite numeric value"):
            parse_kv_pairs([f"step={bad_value}"])


class TestLoadAtomsFromXYZ:
    def test_load_single_frame_xyz(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name
            atoms.write(temp_file)

        try:
            loaded = load_atoms_from_xyz(temp_file)
            assert len(loaded) == 2
            assert loaded.get_chemical_symbols() == ["H", "H"]
        finally:
            Path(temp_file).unlink()

    def test_load_nonexistent_file(self):
        with pytest.raises((FileNotFoundError, OSError)):
            load_atoms_from_xyz("nonexistent.xyz")


class TestWriteAtoms:
    def test_write_single_atoms(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name

        try:
            result = write_atoms(atoms, temp_file)
            assert result == temp_file
            assert Path(temp_file).exists()
        finally:
            if Path(temp_file).exists():
                Path(temp_file).unlink()

    def test_write_list_of_atoms(self):
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]])
        atoms_list = [atoms1, atoms2]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name

        try:
            result = write_atoms(atoms_list, temp_file)
            assert result == temp_file
            assert Path(temp_file).exists()
        finally:
            if Path(temp_file).exists():
                Path(temp_file).unlink()

    def test_write_dict_result(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        result_dict = {"optimized_atoms": atoms, "converged": True}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name

        try:
            write_atoms(result_dict, temp_file)
            assert Path(temp_file).exists()
        finally:
            if Path(temp_file).exists():
                Path(temp_file).unlink()

    def test_write_none_path(self):
        atoms = Atoms("H2")
        result = write_atoms(atoms, None)
        assert result is None

    def test_write_nested_path(self, tmp_path):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        out = tmp_path / "nested" / "out.xyz"
        result = write_atoms(atoms, out)
        assert result == str(out)
        assert out.exists()

    def test_write_atoms_delegates_to_safe_writers(self, tmp_path):
        from unittest.mock import patch

        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        out = tmp_path / "delegated.xyz"
        with patch("famex.cli.cli_helpers.write_atoms_safely") as mock_write:
            write_atoms(atoms, out)
            mock_write.assert_called_once()
            assert mock_write.call_args.args[1] == out


def _full_thermo_props(**overrides):
    props = {
        "temperature": 298.15,
        "method": "rrho",
        "freq_cutoff": 100.0,
        "entropy_total": 0.002,
        "enthalpy_trans": 0.01,
        "enthalpy_rot": 0.02,
        "enthalpy_vib": 0.03,
        "entropy_trans": 0.0005,
        "entropy_rot": 0.0004,
        "entropy_vib": 0.0008,
        "entropy_elec": 0.0003,
        "free_energy_correction": 0.25,
    }
    props.update(overrides)
    return props


def _freq_analysis(*, frequencies, zpe=0.5, thermo=None, **meta):
    result = {
        "frequencies": frequencies,
        "zero_point_energy": zpe,
        "thermodynamic_properties": thermo if thermo is not None else _full_thermo_props(),
    }
    result.update(meta)
    return result


class TestPrintFrequencySummary:
    def test_print_minima_summary(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[100.0, 200.0, 300.0, 400.0],
                is_minimum=True,
                minima_analysis={"n_significant_imaginary_frequencies": 0},
            ),
            target="minima",
        )
        out = capsys.readouterr().out
        assert "Frequency analysis" in out
        assert "Zero-point energy (ZPE)" in out
        assert "Thermal correction to U (U − E)" in out
        assert "Thermal correction to H (H − E)" in out
        assert "Thermal correction to G (G − E)" in out
        assert "G − E breakdown" in out
        assert "RRHO" in out
        assert "Valid minimum" in out

    def test_print_ts_summary(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[-100.0, 200.0, 300.0],
                zpe=0.4,
                is_ts=True,
                ts_analysis={"n_imaginary_frequencies": 1},
            ),
            target="ts",
        )
        out = capsys.readouterr().out.lower()
        assert "transition state" in out
        assert "imaginary frequency" in out

    def test_print_grimme_labels_method_and_note(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[100.0, 200.0, 300.0],
                thermo=_full_thermo_props(method="grimme", enthalpy_vib=0.53),
                is_minimum=True,
                minima_analysis={"n_significant_imaginary_frequencies": 0},
            ),
            target="minima",
        )
        out = capsys.readouterr().out
        assert "Grimme qRRHO (cutoff=100 cm⁻¹)" in out
        assert "G − E uses Grimme qRRHO" in out
        assert "folded into the vibrational enthalpy" in out
        assert "H_vib (incl. ZPE, Grimme qRRHO)" in out

    def test_print_truhlar_labels_method_and_note(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[100.0, 200.0, 300.0],
                thermo=_full_thermo_props(method="truhlar", freq_cutoff=50.0),
                is_minimum=True,
                minima_analysis={"n_significant_imaginary_frequencies": 0},
            ),
            target="minima",
        )
        out = capsys.readouterr().out
        assert "Truhlar qRRHO (cutoff=50 cm⁻¹)" in out
        assert "vibrational entropy uses Truhlar qRRHO" in out

    def test_print_falls_back_without_components(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[100.0, 200.0],
                thermo={
                    "temperature": 298.15,
                    "method": "rrho",
                    "free_energy_correction": 0.25,
                },
                is_minimum=True,
                minima_analysis={"n_significant_imaginary_frequencies": 0},
            ),
            target="minima",
        )
        out = capsys.readouterr().out
        assert "Thermal correction to G (G − E)" in out
        assert "G − E breakdown" not in out

    def test_print_empty_summary(self, capsys):
        print_frequency_summary({}, target="minima")
        assert capsys.readouterr().out == ""

    def test_print_ndarray_frequencies_does_not_raise(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=np.array([50.0, 100.0, 150.0]),
                is_minimum=True,
                minima_analysis={"n_significant_imaginary_frequencies": 0},
            ),
            target="minima",
        )
        out = capsys.readouterr().out
        assert "Valid minimum" in out
        assert "Lowest frequencies" in out

    def test_print_sorts_real_freqs_and_handles_complex_imaginary(self, capsys):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[500.0, 120.0, 350.0, 80.0, 150.0j, -40.0],
                is_ts=True,
                ts_analysis={"n_imaginary_frequencies": 2},
            ),
            target="ts",
        )
        out = capsys.readouterr().out
        assert "Lowest frequencies: 80.0, 120.0, 350.0 cm⁻¹" in out
        assert "Imaginary frequencies: -150.0, -40.0 cm⁻¹" in out

    @pytest.mark.parametrize(
        "bad_temp", [None, "not-a-number", float("nan"), float("inf"), True, -5.0]
    )
    def test_print_guards_invalid_temperature(self, capsys, bad_temp):
        print_frequency_summary(
            _freq_analysis(
                frequencies=[100.0, 200.0],
                thermo=_full_thermo_props(temperature=bad_temp),
                is_minimum=True,
                minima_analysis={"n_significant_imaginary_frequencies": 0},
            ),
            target="minima",
        )
        out = capsys.readouterr().out
        assert "298.15 K" in out

    def test_is_finite_number_and_validate_frequency_numeric_types(self):
        assert _is_finite_number(1)
        assert _is_finite_number(1.5)
        assert _is_finite_number(np.int64(3))
        assert _is_finite_number(np.float32(2.5))
        assert not _is_finite_number(True)
        assert not _is_finite_number(False)
        assert not _is_finite_number(np.bool_(True))
        assert not _is_finite_number(float("nan"))
        assert not _is_finite_number(np.float64("inf"))

        # NumPy scalar ZPE should validate cleanly without warnings
        warnings_ok = validate_frequency_analysis(
            _freq_analysis(frequencies=np.array([100.0, 200.0]), zpe=np.float64(0.42))
        )
        assert warnings_ok == []

        # Boolean ZPE and infinite frequencies should produce warnings
        warnings_bad = validate_frequency_analysis(
            _freq_analysis(frequencies=[100.0, float("inf")], zpe=True)
        )
        assert any("numeric" in w for w in warnings_bad)
        assert any("infinite" in w.lower() for w in warnings_bad)


class TestSaveResultsJSON:
    def test_save_basic_results(self):
        results = {
            "converged": True,
            "steps_taken": 10,
            "strategy": "local",
            "optimized_atoms": Atoms("H2"),  # Should be skipped
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name

        try:
            save_results_json(results, temp_file)
            json_path = Path(temp_file).with_suffix(".json")

            assert json_path.exists()
            with open(json_path) as json_file:
                data = json.load(json_file)

            assert data["converged"] is True
            assert data["steps_taken"] == 10
            assert "optimized_atoms" not in data  # Should be excluded
        finally:
            if Path(temp_file).exists():
                Path(temp_file).unlink()
            json_path = Path(temp_file).with_suffix(".json")
            if json_path.exists():
                json_path.unlink()

    def test_save_with_frequency_analysis(self):
        import numpy as np

        results = {
            "converged": True,
            "frequency_analysis": {
                "frequencies": np.array([100.0, 200.0]),
                "zero_point_energy": 0.5,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name

        try:
            save_results_json(results, temp_file)
            json_path = Path(temp_file).with_suffix(".json")

            assert json_path.exists()
            with open(json_path) as json_file:
                data = json.load(json_file)

            assert "frequency_analysis" in data
            assert isinstance(data["frequency_analysis"]["frequencies"], list)
        finally:
            if Path(temp_file).exists():
                Path(temp_file).unlink()
            json_path = Path(temp_file).with_suffix(".json")
            if json_path.exists():
                json_path.unlink()

    def test_save_nested_numpy_path_and_preserves_none(self, tmp_path):
        out_xyz = tmp_path / "run.xyz"
        results = {
            "converged": np.bool_(True),
            "steps_taken": np.int64(7),
            "note": None,
            "nested": {
                "energy": np.float64(-12.5),
                "values": (np.float32(1.25), np.int32(4), Path("/tmp/example")),
                "matrix": np.array([[1.0, float("nan")], [float("inf"), 2.0]]),
                "optional": None,
            },
            "frequency_analysis": {
                "frequencies": np.array([100.0, 200.0]),
                "zero_point_energy": np.float64(0.35),
                "thermodynamic_properties": {
                    "temperature": np.float64(298.15),
                    "note": None,
                },
            },
        }

        save_results_json(results, out_xyz)
        json_path = tmp_path / "run.json"
        assert json_path.exists()
        # No leftover atomic temp files
        assert [p.name for p in tmp_path.iterdir()] == ["run.json"]

        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["converged"] is True
        assert data["steps_taken"] == 7
        assert "note" in data and data["note"] is None
        assert isinstance(data["nested"], dict)
        assert data["nested"]["energy"] == pytest.approx(-12.5)
        assert data["nested"]["values"] == [1.25, 4, "/tmp/example"]
        assert data["nested"]["matrix"] == [[1.0, None], [None, 2.0]]
        assert "optional" in data["nested"] and data["nested"]["optional"] is None
        assert data["frequency_analysis"]["thermodynamic_properties"]["note"] is None

    def test_save_list_frequency_analysis(self, tmp_path):
        out_xyz = tmp_path / "multi.xyz"
        results = {
            "converged": True,
            "frequency_analysis": [
                _freq_analysis(frequencies=np.array([100.0, 200.0]), zpe=np.float64(0.2)),
                None,
            ],
        }
        save_results_json(results, out_xyz)
        data = json.loads((tmp_path / "multi.json").read_text(encoding="utf-8"))
        assert isinstance(data["frequency_analysis"], list)
        assert len(data["frequency_analysis"]) == 2
        assert data["frequency_analysis"][0]["frequencies"] == [100.0, 200.0]
        assert data["frequency_analysis"][1] is None


class TestCacheCommands:
    @pytest.fixture(autouse=True)
    def isolated_cache(self, tmp_path, monkeypatch):
        """Ensure cache CLI tests never touch the user's real ~/.famex cache."""
        model_cache = ModelCache(str(tmp_path / "model_cache"))
        monkeypatch.setattr("famex.cli.cache_commands.get_model_cache", lambda: model_cache)
        return model_cache

    def test_cache_info_command(self):
        runner = CliRunner()
        result = runner.invoke(cache, ["info"])

        assert result.exit_code == 0
        assert "FAMEX Model Cache" in result.output
        assert "No models cached." in result.output

    def test_cache_verify_command(self, isolated_cache):
        isolated_cache.cache_model("valid_model", "https://example.com/model.jpt", b"model-bytes")
        runner = CliRunner()
        result = runner.invoke(cache, ["verify"])

        assert result.exit_code == 0
        assert "Verifying cache integrity..." in result.output
        assert "valid_model" in result.output
        assert "Verified: 1, Corrupted: 0" in result.output

    def test_cache_clear_command_no_yes(self, isolated_cache):
        cached = isolated_cache.cache_model("keep_me", "https://example.com/keep.jpt", b"keep")
        runner = CliRunner()
        result = runner.invoke(cache, ["clear"], input="n\n")

        assert result.exit_code == 0
        assert "Cancelled." in result.output
        assert cached.exists()

    def test_cache_clear_with_yes_flag(self, isolated_cache):
        """Test cache clear with --yes flag skips confirmation and clears isolated cache."""
        cached = isolated_cache.cache_model("model_a", "https://example.com/a.jpt", b"aaa")
        runner = CliRunner()
        result = runner.invoke(cache, ["clear", "--yes"])

        assert result.exit_code == 0
        assert "Cleared entire model cache" in result.output
        assert "Cancelled" not in result.output
        assert not cached.exists()
        assert isolated_cache.get_cache_info()["model_count"] == 0

    def test_cache_clear_with_model_option(self, isolated_cache):
        """Test cache clear with --model option clears only that specific model."""
        cached_a = isolated_cache.cache_model("test_model", "https://example.com/a.jpt", b"aaa")
        cached_b = isolated_cache.cache_model("other_model", "https://example.com/b.jpt", b"bbb")
        runner = CliRunner()
        result = runner.invoke(cache, ["clear", "--model", "test_model", "--yes"])

        assert result.exit_code == 0
        assert "Cleared cache for model 'test_model'" in result.output
        assert not cached_a.exists()
        assert cached_b.exists()

    def test_cache_clear_with_missing_model_reports_zero_entries(self, isolated_cache):
        runner = CliRunner()
        result = runner.invoke(cache, ["clear", "--model", "nonexistent_model", "--yes"])

        assert result.exit_code == 0
        assert "No cached entries found for model 'nonexistent_model'." in result.output

    def test_cache_clear_with_model_no_yes(self, isolated_cache):
        """Test cache clear with --model but no --yes flag."""
        cached = isolated_cache.cache_model("test_model", "https://example.com/a.jpt", b"aaa")
        runner = CliRunner()
        result = runner.invoke(cache, ["clear", "--model", "test_model"], input="n\n")

        assert result.exit_code == 0
        assert "Cancelled." in result.output
        assert cached.exists()

    def test_cache_verify_with_corrupted_files(self, isolated_cache):
        """Test cache verify exits non-zero and reports corrupted files."""
        cached = isolated_cache.cache_model("test_model", "https://example.com/m.jpt", b"good")
        cached.write_bytes(b"corrupted-bytes")

        runner = CliRunner()
        result = runner.invoke(cache, ["verify"])

        assert result.exit_code == 1
        assert "Verifying cache integrity..." in result.output
        assert "test_model" in result.output
        assert "Verified: 0, Corrupted: 1" in result.output
        assert "famex cache clear" in result.output

    def test_cache_info_shows_cached_models_and_handles_missing_keys(self, monkeypatch):
        """Test cache info displays cached models and tolerates missing metadata keys."""
        mock_cache = MagicMock()
        mock_cache.get_cache_info.return_value = {
            "cache_dir": "/tmp/test_cache",
            "model_count": 3,
            "total_size_mb": 10.5,
            "models": [
                {"model_name": "model1", "size": 5 * 1024 * 1024, "filename": "model1.pt"},
                {"model_name": "model2", "size": 5 * 1024 * 1024, "filename": "model2.pt"},
                {"filename": "fallback.pt"},
            ],
        }
        monkeypatch.setattr("famex.cli.cache_commands.get_model_cache", lambda: mock_cache)

        runner = CliRunner()
        result = runner.invoke(cache, ["info"])

        assert result.exit_code == 0
        assert "Cached models:" in result.output
        assert "model1" in result.output
        assert "model2" in result.output
        assert "fallback.pt" in result.output


class TestLoadAtomsFromXYZExtended:
    def test_load_xyz_with_multiple_frames(self, tmp_path):
        xyz_content = """3
frame 1
H  0.0  0.0  0.0
H  0.0  0.0  0.7
H  0.0  0.0  1.4
3
frame 2
H  0.1  0.2  0.3
H  0.0  0.0  0.8
H  0.0  0.0  1.6
"""
        xyz_file = tmp_path / "multi.xyz"
        xyz_file.write_text(xyz_content, encoding="utf-8")

        loaded = load_atoms_from_xyz(xyz_file)
        assert len(loaded) == 3
        expected_frame2 = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.8], [0.0, 0.0, 1.6]])
        assert np.allclose(loaded.get_positions(), expected_frame2)


class TestCoerceToAtoms:
    def test_coerce_atoms_tuple(self):
        atoms1 = Atoms("H2")
        atoms2 = Atoms("O")

        result = _coerce_to_atoms((atoms1, atoms2))
        assert result == atoms1  # First one

    def test_coerce_atoms_dict(self):
        atoms = Atoms("H2O")
        result = _coerce_to_atoms({"optimized_atoms": atoms})
        assert result == atoms

    def test_coerce_atoms_dict_with_non_atoms_raises(self):
        with pytest.raises(TypeError, match="Cannot coerce"):
            _coerce_to_atoms({"optimized_atoms": "not-atoms"})

    def test_coerce_atoms_path_returns_last_frame(self, tmp_path):
        frame1 = Atoms("H2", positions=[[0, 0, 0], [0.70, 0, 0]])
        frame2 = Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]])
        xyz_path = tmp_path / "two.xyz"
        from ase.io import write as ase_write

        ase_write(str(xyz_path), [frame1, frame2])
        result = _coerce_to_atoms(str(xyz_path))
        assert len(result) == 2
        assert np.allclose(result.get_positions(), frame2.get_positions())

    def test_coerce_atoms_path_empty_list_raises(self, tmp_path, monkeypatch):
        empty_file = tmp_path / "empty.xyz"
        empty_file.write_text("", encoding="utf-8")
        monkeypatch.setattr("famex.cli.cli_helpers.ase_read", lambda _p: [])
        with pytest.raises(TypeError, match="No Atoms frames"):
            _coerce_to_atoms(str(empty_file))

    def test_coerce_atoms_invalid(self):
        with pytest.raises(TypeError):
            _coerce_to_atoms(123)


class TestLoadNonXYZFile:
    def test_load_non_xyz_file(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

        with tempfile.NamedTemporaryFile(mode="w", suffix=".cif", delete=False) as f:
            temp_file = f.name
            atoms.write(temp_file)

        try:
            loaded = load_atoms_from_xyz(temp_file)
            assert len(loaded) == 2
        finally:
            Path(temp_file).unlink(missing_ok=True)


def _ran_with(**kwargs: object) -> dict[str, object]:
    explorer = Mock()
    _run_optimization(explorer, calculate_frequencies=False, temperature=298.15, **kwargs)
    return explorer.run.call_args.kwargs


class TestStrategyDefaults:
    def test_unset_options_stay_with_the_strategy(self):
        ts_defaults = {param.name: param.default for param in ts.params}
        path_defaults = {param.name: param.default for param in path.params}
        assert ts_defaults["steps"] is None
        assert ts_defaults["npoints"] is None
        assert ts_defaults["max_images"] is None
        assert path_defaults["steps"] is None
        assert path_defaults["spring_constant"] == 5.0
        assert "torchsim_mace" not in CliRunner().invoke(main, ["--help"]).output

        omitted = _ran_with(
            strategy="growing_string",
            target="ts",
            fmax=0.05,
            steps=None,
            npoints=None,
            max_images=None,
        )
        assert "steps" not in omitted
        assert "npoints" not in omitted
        assert "max_images" not in omitted

        forwarded = _ran_with(
            strategy="growing_string",
            target="ts",
            fmax=0.05,
            steps=40,
            npoints=12,
            max_images=18,
        )
        assert forwarded["steps"] == 40
        assert forwarded["npoints"] == 12
        assert forwarded["max_images"] == 18
        assert "steps" not in _ran_with(strategy="irc", target="path", fmax=0.05, steps=None)

    def test_ts_kw_only_on_ts_command(self):
        minima_params = {param.name for param in minima.params}
        path_params = {param.name for param in path.params}
        ts_params = {param.name for param in ts.params}
        assert "ts_kw" in ts_params
        assert "ts_kw" not in minima_params
        assert "ts_kw" not in path_params


class TestCLIRegressions:
    def test_mode_frames_minimum_is_3(self):
        with pytest.raises(click.BadParameter, match="at least 3"):
            _prepare_mode_output(True, False, 2, 0.3, ())

        enabled, indices = _prepare_mode_output(True, False, 3, 0.3, ())
        assert enabled is True
        assert indices is None

    @pytest.mark.parametrize("bad_amp", [0.0, -0.1, float("nan"), float("inf")])
    def test_mode_amplitude_rejects_non_positive_or_non_finite(self, bad_amp):
        with pytest.raises(click.BadParameter, match="positive finite"):
            _prepare_mode_output(True, False, 10, bad_amp, ())

    @pytest.mark.parametrize(
        "extra_args",
        [
            ["--temperature", "nan"],
            ["--temperature", "inf"],
            ["--temperature", "-10"],
            ["--fmax", "nan"],
            ["--fmax", "inf"],
            ["--write-modes", "--mode-frames", "2"],
            ["--write-modes", "--mode-amplitude", "nan"],
        ],
    )
    def test_cli_rejects_invalid_float_and_mode_options(self, tmp_path, extra_args):
        xyz_path = tmp_path / "h2.xyz"
        Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]).write(str(xyz_path))

        runner = CliRunner()
        result = runner.invoke(
            main,
            ["minima", str(xyz_path), "--backend", "mock", "--dry-run", *extra_args],
        )
        assert result.exit_code != 0

    def test_handle_frequency_results_supports_list_of_dicts(self, tmp_path, capsys):
        out_xyz = tmp_path / "interp.xyz"
        results = {
            "converged": True,
            "optimized_atoms": [Atoms("H2"), Atoms("H2")],
            "frequency_analysis": [
                _freq_analysis(
                    frequencies=[100.0, 200.0],
                    is_minimum=True,
                    minima_analysis={"n_significant_imaginary_frequencies": 0},
                ),
                _freq_analysis(
                    frequencies=[150.0, 250.0],
                    is_minimum=True,
                    minima_analysis={"n_significant_imaginary_frequencies": 0},
                ),
            ],
        }

        _handle_frequency_results(
            results,
            str(out_xyz),
            target="minima",
            calculate_frequencies=True,
        )

        captured = capsys.readouterr()
        assert "unexpected type" not in captured.err.lower()
        assert "Image 0:" in captured.out
        assert "Image 1:" in captured.out
        json_path = tmp_path / "interp.json"
        assert json_path.exists()
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        assert isinstance(saved["frequency_analysis"], list)
        assert len(saved["frequency_analysis"]) == 2

    @pytest.mark.parametrize(
        "bad_results",
        [
            {"frequency_analysis": {"frequencies": [100.0]}},
            {"optimized_atoms": None, "frequency_analysis": {"frequencies": [100.0]}},
            {"optimized_atoms": ["not-atoms"], "frequency_analysis": [{"frequencies": [100.0]}]},
            {"optimized_atoms": Atoms("H2"), "frequency_analysis": "invalid"},
        ],
    )
    def test_vibrational_mode_jobs_raises_click_exception_on_invalid_results(self, bad_results):
        with pytest.raises(click.ClickException, match="Cannot write vibrational modes"):
            _vibrational_mode_jobs(bad_results)

    def test_local_strategy_warns_for_both_reaction_smiles_and_product(self, capsys, monkeypatch):
        monkeypatch.setattr(
            "famex.cli.cli.load_reaction_endpoints",
            lambda reactants, products, **_kw: [Atoms("O")],
        )
        _load_two_ended_inputs(
            ("O>>O",),
            ("O",),
            strategy="local",
            target="minima",
            embedder="pysmiles",
            default_charge=0,
            default_spin=1,
        )
        err = capsys.readouterr().err
        assert "reaction SMILES product side ignored" in err
        assert "--product ignored for local strategy" in err

    def test_path_irc_ignores_product_without_calling_load_reaction_endpoints(
        self, tmp_path, monkeypatch
    ):
        ts_path = tmp_path / "ts.xyz"
        prod_path = tmp_path / "prod.xyz"
        Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]).write(str(ts_path))
        Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]]).write(str(prod_path))

        def _should_not_be_called(*_args, **_kwargs):
            raise AssertionError("load_reaction_endpoints must not be called for IRC")

        monkeypatch.setattr("famex.cli.cli.load_reaction_endpoints", _should_not_be_called)

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "path",
                "--strategy",
                "irc",
                str(ts_path),
                "--product",
                str(prod_path),
                "--backend",
                "mock",
                "--dry-run",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "--product ignored for IRC strategy" in result.output

    def test_quiet_backend_loading_wraps_explorer_construction(self, tmp_path, monkeypatch):
        from famex.utils.logging import is_in_quiet_context

        xyz_path = tmp_path / "mol.xyz"
        Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]).write(str(xyz_path))

        seen_quiet_during_init: list[bool] = []
        original_explorer = __import__("famex.cli.cli", fromlist=["Explorer"]).Explorer

        class SpyExplorer(original_explorer):
            def __init__(self, *args, **kwargs):
                seen_quiet_during_init.append(is_in_quiet_context())
                super().__init__(*args, **kwargs)

        monkeypatch.setattr("famex.cli.cli.Explorer", SpyExplorer)

        runner = CliRunner()
        result = runner.invoke(
            main,
            ["minima", str(xyz_path), "--backend", "mock", "--dry-run"],
        )
        assert result.exit_code == 0, result.output
        assert seen_quiet_during_init == [True]

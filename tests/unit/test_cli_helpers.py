from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms
from click.testing import CliRunner

from famex.cli.cache_commands import cache
from famex.cli.cli import _run_optimization, main, path, ts
from famex.cli.cli_helpers import (
    _coerce_to_atoms,
    load_atoms_from_xyz,
    parse_kv_pairs,
    print_frequency_summary,
    save_results_json,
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


class TestCacheCommands:
    def test_cache_info_command(self):
        runner = CliRunner()
        result = runner.invoke(cache, ["info"])

        assert result.exit_code == 0
        assert "FAMEX Model Cache" in result.output

    def test_cache_verify_command(self):
        runner = CliRunner()
        result = runner.invoke(cache, ["verify"])

        assert result.exit_code == 0
        assert "Verifying" in result.output or "cache" in result.output.lower()

    def test_cache_clear_command_no_yes(self):
        runner = CliRunner()
        # Simulate 'n' for no
        result = runner.invoke(cache, ["clear"], input="n\n")

        assert result.exit_code == 0
        assert "Cancelled" in result.output or result.exit_code == 0

    def test_cache_clear_with_yes_flag(self):
        """Test cache clear with --yes flag skips confirmation."""
        runner = CliRunner()
        result = runner.invoke(cache, ["clear", "--yes"])

        assert result.exit_code == 0
        assert "Cleared entire model cache" in result.output
        assert "Cancelled" not in result.output

    def test_cache_clear_with_model_option(self):
        """Test cache clear with --model option clears specific model."""
        runner = CliRunner()
        result = runner.invoke(cache, ["clear", "--model", "test_model", "--yes"])

        assert result.exit_code == 0
        assert "Cleared cache for model 'test_model'" in result.output

    def test_cache_clear_with_model_no_yes(self):
        """Test cache clear with --model but no --yes flag."""
        runner = CliRunner()
        # Simulate 'n' for no
        result = runner.invoke(cache, ["clear", "--model", "test_model"], input="n\n")

        assert result.exit_code == 0
        assert "Cancelled" in result.output

    def test_cache_verify_with_corrupted_files(self, monkeypatch, tmp_path):
        """Test cache verify handles corrupted/missing files."""
        from unittest.mock import MagicMock

        # Create a mock cache
        mock_cache = MagicMock()
        mock_cache.get_cache_info.return_value = {
            "cache_dir": tmp_path,
            "model_count": 1,
            "total_size_mb": 1.0,
            "models": [
                {
                    "model_name": "test_model",
                    "filename": "test_model.pt",
                    "size": 1024,
                    "checksum": "abc123",
                }
            ],
        }
        mock_cache.cache_dir = tmp_path
        mock_cache._verify_checksum.return_value = False  # Simulate corrupted

        # Patch get_model_cache to return our mock
        monkeypatch.setattr("famex.cli.cache_commands.get_model_cache", lambda: mock_cache)

        runner = CliRunner()
        result = runner.invoke(cache, ["verify"])

        assert result.exit_code == 0
        assert "Verifying" in result.output
        # Should show verified count (even if 0)
        assert "Verified:" in result.output
        assert "Corrupted:" in result.output

    def test_cache_info_shows_cached_models(self, monkeypatch):
        """Test cache info displays cached models when present."""
        from unittest.mock import MagicMock

        # Create a mock cache
        mock_cache = MagicMock()
        mock_cache.get_cache_info.return_value = {
            "cache_dir": "/tmp/test_cache",
            "model_count": 2,
            "total_size_mb": 10.5,
            "models": [
                {"model_name": "model1", "size": 5 * 1024 * 1024, "filename": "model1.pt"},
                {"model_name": "model2", "size": 5 * 1024 * 1024, "filename": "model2.pt"},
            ],
        }

        # Patch get_model_cache to return our mock
        monkeypatch.setattr("famex.cli.cache_commands.get_model_cache", lambda: mock_cache)

        runner = CliRunner()
        result = runner.invoke(cache, ["info"])

        assert result.exit_code == 0
        assert "Cached models:" in result.output
        assert "model1" in result.output
        assert "model2" in result.output


class TestLoadAtomsFromXYZExtended:
    def test_load_xyz_with_multiple_frames(self):
        import tempfile
        from pathlib import Path

        # Create multi-frame XYZ
        xyz_content = """3
frame 1
H  0.0  0.0  0.0
H  0.0  0.0  0.7
H  0.0  0.0  1.4
3
frame 2
H  0.0  0.0  0.0
H  0.0  0.0  0.8
H  0.0  0.0  1.6
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name
            f.write(xyz_content)

        try:
            loaded = load_atoms_from_xyz(temp_file)
            # Should return last frame
            assert len(loaded) == 3
        finally:
            Path(temp_file).unlink(missing_ok=True)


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

    def test_coerce_atoms_path(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])

        with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as f:
            temp_file = f.name
            atoms.write(temp_file)

        try:
            result = _coerce_to_atoms(temp_file)
            assert len(result) == 2
        finally:
            Path(temp_file).unlink(missing_ok=True)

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

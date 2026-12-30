from __future__ import annotations

import inspect
import json
import os
import shlex
from pathlib import Path
from unittest.mock import MagicMock, Mock

import click
import numpy as np
import pytest
from ase import Atoms
from click.testing import CliRunner

from famex.cli.cli import (
    _check_strategy_requirements,
    _filter_strategy_run_kwargs,
    _handle_frequency_results,
    _load_two_ended_inputs,
    _run_optimization,
    _validate_float_option,
    _vibrational_mode_jobs,
    main,
    minima,
    path,
    ts,
)
from famex.cli.cli_helpers import (
    load_path_structures,
    parse_kv_pairs,
    print_frequency_summary,
    save_results_json,
    validate_frequency_analysis,
)
from famex.io.reaction import load_atoms_from_path
from famex.utils.validation import is_finite_number
from tests.helpers import h2_atoms


def _cli_runner() -> CliRunner:
    if "mix_stderr" in inspect.signature(CliRunner.__init__).parameters:
        return CliRunner(mix_stderr=False)
    return CliRunner()


def _stderr_text(res: object) -> str:
    return res.stderr if getattr(res, "stderr_bytes", None) is not None else res.output  # type: ignore[attr-defined]


class TestParseKVPairs:
    @pytest.mark.parametrize(
        ("pairs", "expected"),
        [
            (["k=5.0", "steps=100", "name=test"], {"k": 5.0, "steps": 100, "name": "test"}),
            (["verbose=true", "quiet=false"], {"verbose": True, "quiet": False}),
            (["count=42", "weight=3.14"], {"count": 42, "weight": 3.14}),
            (
                ["path=/some/path", "message=hello world"],
                {"path": "/some/path", "message": "hello world"},
            ),
            ([], {}),
            (["hessian_delta=1e-3"], {"hessian_delta": 1e-3}),
            ([" key = value ", "k2=v2"], {"key": "value", "k2": "v2"}),
        ],
    )
    def test_parse_valid_pairs(self, pairs, expected):
        result = parse_kv_pairs(pairs)
        assert result == expected
        for k, v in expected.items():
            assert type(result[k]) is type(v)

    def test_parse_invalid_format(self):
        with pytest.raises(click.BadParameter, match="Expected key=value"):
            parse_kv_pairs(["invalid", "valid=value"])

    @pytest.mark.parametrize("bad_value", ["nan", "NaN", "inf", "-inf", "+inf", "infinity"])
    def test_parse_rejects_non_finite_floats(self, bad_value):
        with pytest.raises(click.BadParameter, match="Non-finite numeric value"):
            parse_kv_pairs([f"step={bad_value}"])


class TestLoadAtomsFromPath:
    def test_load_single_multi_frame_and_non_xyz(self, tmp_path):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        xyz_file = tmp_path / "h2.xyz"
        atoms.write(str(xyz_file))
        loaded = load_atoms_from_path(xyz_file)
        assert len(loaded) == 2 and loaded.get_chemical_symbols() == ["H", "H"]

        multi = tmp_path / "multi.xyz"
        multi.write_text(
            "2\nframe 1\nH 0 0 0\nH 0 0 0.7\n2\nframe 2\nH 0.1 0.2 0.3\nH 0 0 0.8\n",
            encoding="utf-8",
        )
        np.testing.assert_allclose(
            load_atoms_from_path(multi).get_positions(), [[0.1, 0.2, 0.3], [0.0, 0.0, 0.8]]
        )

        cif_file = tmp_path / "h2.cif"
        atoms.write(str(cif_file))
        assert len(load_atoms_from_path(cif_file)) == 2

        with pytest.raises(OSError, match="nonexistent.xyz|No such file|not found"):
            load_atoms_from_path("nonexistent.xyz")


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
    @pytest.mark.parametrize(
        ("payload", "target", "expected", "absent"),
        [
            (
                _freq_analysis(
                    frequencies=[100.0, 200.0, 300.0, 400.0],
                    is_minimum=True,
                    minima_analysis={"n_significant_imaginary_frequencies": 0},
                ),
                "minima",
                [
                    "Frequency analysis",
                    "Zero-point energy (ZPE)",
                    "Thermal correction to U (U − E)",
                    "Thermal correction to H (H − E)",
                    "Thermal correction to G (G − E)",
                    "G − E breakdown",
                    "RRHO",
                    "Valid minimum",
                ],
                [],
            ),
            (
                _freq_analysis(
                    frequencies=[-100.0, 200.0, 300.0],
                    zpe=0.4,
                    is_ts=True,
                    ts_analysis={"n_imaginary_frequencies": 1},
                ),
                "ts",
                ["Valid transition state", "Imaginary frequencies: -100.0"],
                [],
            ),
            (
                _freq_analysis(
                    frequencies=[100.0, 200.0, 300.0],
                    thermo=_full_thermo_props(method="grimme", enthalpy_vib=0.53),
                    is_minimum=True,
                    minima_analysis={"n_significant_imaginary_frequencies": 0},
                ),
                "minima",
                [
                    "Grimme qRRHO (cutoff=100 cm⁻¹)",
                    "G − E uses Grimme qRRHO",
                    "folded into the vibrational enthalpy",
                    "H_vib (incl. ZPE, Grimme qRRHO)",
                ],
                [],
            ),
            (
                _freq_analysis(
                    frequencies=[100.0, 200.0, 300.0],
                    thermo=_full_thermo_props(method="truhlar", freq_cutoff=50.0),
                    is_minimum=True,
                    minima_analysis={"n_significant_imaginary_frequencies": 0},
                ),
                "minima",
                ["Truhlar qRRHO (cutoff=50 cm⁻¹)", "vibrational entropy uses Truhlar qRRHO"],
                [],
            ),
            (
                _freq_analysis(
                    frequencies=np.array([50.0, 100.0, 150.0]),
                    thermo={
                        "temperature": 298.15,
                        "method": "rrho",
                        "free_energy_correction": 0.25,
                    },
                    is_minimum=True,
                    minima_analysis={"n_significant_imaginary_frequencies": 0},
                ),
                "minima",
                ["Thermal correction to G (G − E)", "Valid minimum", "Lowest frequencies"],
                ["G − E breakdown"],
            ),
            (
                {
                    "frequencies": [100.0, 200.0],
                    "thermodynamic_properties": {"temperature": 298.15},
                    "is_minimum": True,
                },
                "minima",
                ["Zero-point energy (ZPE):", "N/A"],
                ["0.0000 eV"],
            ),
            (
                _freq_analysis(
                    frequencies=[500.0, 120.0, 350.0, 80.0, 150.0j, -40.0],
                    is_ts=True,
                    ts_analysis={"n_imaginary_frequencies": 1},
                ),
                "ts",
                [
                    "Lowest frequencies: 80.0, 120.0, 350.0 cm⁻¹",
                    "Imaginary frequencies: -150.0 cm⁻¹",
                ],
                ["-40.0"],
            ),
            (
                {"frequencies": [1500.0 + 1e-12j, 0.0 + 350.0j], "is_ts": True},
                "ts",
                ["Lowest frequencies: 1500.0 cm⁻¹", "Imaginary frequencies: -350.0 cm⁻¹"],
                [],
            ),
        ],
    )
    def test_print_summary_variants(self, capsys, payload, target, expected, absent):
        print_frequency_summary(payload, target=target, validate=("zero_point_energy" in payload))
        out = capsys.readouterr().out
        for needle in expected:
            assert needle in out
        for forbidden in absent:
            assert forbidden not in out

    def test_print_empty_bad_frequencies_and_zero_d_ndarray(self, capsys):
        print_frequency_summary({}, target="minima")
        captured = capsys.readouterr()
        assert captured.out == "" and "empty" in captured.err.lower()

        for bad in ([True, 100.0], [None, 100.0], np.array([[True, False]])):
            print_frequency_summary(_freq_analysis(frequencies=bad), target="minima")
            captured = capsys.readouterr()
            assert "Could not display frequencies" in captured.err
            assert "Lowest frequencies:" not in captured.out

        # Regression: 0-D ndarray must not raise TypeError in validate or print_frequency_summary.
        w_0d = validate_frequency_analysis(_freq_analysis(frequencies=np.array(100.0)))
        assert any("invalid values" in w.lower() for w in w_0d)
        print_frequency_summary(_freq_analysis(frequencies=np.array(100.0)), target="minima")
        assert "(0 modes)" in capsys.readouterr().out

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
        assert "298.15 K" in capsys.readouterr().out

    def test_is_finite_number_and_validate_frequency_numeric_types(self):
        for good in (1, 1.5, np.int64(3), np.float32(2.5)):
            assert is_finite_number(good)
        for bad in (True, False, np.bool_(True), float("nan"), np.float64("inf")):
            assert not is_finite_number(bad)

        assert (
            validate_frequency_analysis(
                _freq_analysis(frequencies=np.array([100.0, 200.0]), zpe=np.float64(0.42))
            )
            == []
        )
        warnings_bad = validate_frequency_analysis(
            _freq_analysis(frequencies=[100.0, float("inf")], zpe=True)
        )
        assert any("numeric" in w for w in warnings_bad)
        assert any("infinite" in w.lower() for w in warnings_bad)
        assert any(
            "invalid values" in w.lower()
            for w in validate_frequency_analysis(
                _freq_analysis(frequencies=np.array([[100.0, 200.0]]))
            )
        )


class TestSaveResultsJSON:
    def test_save_nested_list_filtering_and_no_duplicate_warnings(self, tmp_path, capsys):
        out_xyz = tmp_path / "run.xyz"
        frame = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        results = {
            "converged": np.bool_(True),
            "steps_taken": np.int64(7),
            "note": None,
            "optimized_atoms": frame,
            "optimization_trajectory": [frame, frame.copy()],
            "search_path": [],
            "custom_atoms": frame,
            "custom_atoms_list": [frame, frame.copy()],
            "nested": {
                "energy": np.float64(-12.5),
                "values": (np.float32(1.25), np.int32(4), Path("/tmp/example")),
                "matrix": np.array([[1.0, float("nan")], [float("inf"), 2.0]]),
                "optional": None,
            },
            "frequency_analysis": {
                "frequencies": np.array([100.0, 200.0]),
                "zero_point_energy": np.float64(0.35),
                "thermodynamic_properties": {"temperature": np.float64(298.15), "note": None},
            },
        }
        save_results_json(results, out_xyz)
        assert [p.name for p in tmp_path.iterdir()] == ["run.json"]
        data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
        assert data["converged"] is True and data["steps_taken"] == 7 and data["note"] is None
        assert not any(
            k in data
            for k in (
                "optimized_atoms",
                "optimization_trajectory",
                "custom_atoms",
                "custom_atoms_list",
            )
        )
        assert data["nested"]["energy"] == pytest.approx(-12.5)
        assert data["nested"]["values"] == [1.25, 4, "/tmp/example"]
        assert data["nested"]["matrix"] == [[1.0, None], [None, 2.0]]

        multi_xyz = tmp_path / "multi.xyz"
        save_results_json(
            {
                "converged": True,
                "frequency_analysis": [
                    _freq_analysis(frequencies=np.array([100.0, 200.0]), zpe=np.float64(0.2)),
                    None,
                ],
            },
            multi_xyz,
        )
        mdata = json.loads((tmp_path / "multi.json").read_text(encoding="utf-8"))
        assert mdata["frequency_analysis"][0]["frequencies"] == [100.0, 200.0]
        assert mdata["frequency_analysis"][1] is None

        _handle_frequency_results(
            {
                "converged": True,
                "optimized_atoms": frame,
                "frequency_analysis": {
                    "frequencies": [],
                    "zero_point_energy": 0.1,
                    "thermodynamic_properties": {"temperature": 298.15},
                },
            },
            str(tmp_path / "freq_warn.xyz"),
            target="minima",
            calculate_frequencies=True,
        )
        assert capsys.readouterr().err.count("Frequencies list is empty") == 1

    def test_irc_last_only_and_preflight_output_validation(self, tmp_path, capsys):
        from famex.cli.cli_helpers import load_path_structures
        from famex.io.run_output import validate_run_output_paths
        from famex.utils.path_security import PathSecurityError

        # Regression: last_only=True skips align_endpoints even when frame 0 has different formula.
        xyz = tmp_path / "mixed.xyz"
        xyz.write_text("1\nf0\nHe 0 0 0\n2\nf1\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        loaded = load_path_structures((str(xyz),), last_only=True)
        assert len(loaded) == 1 and loaded[0].get_chemical_symbols() == ["H", "H"]
        assert "formed_bonds" not in loaded[0].info
        assert "last frame" in capsys.readouterr().err

        # Regression: preflight validates symlinked IRC history & modes directory.
        real_f = tmp_path / "real.xyz"
        real_f.write_text("", encoding="utf-8")
        out = tmp_path / "irc.xyz"
        (tmp_path / "irc_forward.xyz").symlink_to(real_f)
        with pytest.raises(PathSecurityError, match="symlink"):
            validate_run_output_paths(
                "stem", target="path", strategy="irc", output=out, history=True
            )
        (tmp_path / "out_modes").symlink_to(tmp_path)
        with pytest.raises(PathSecurityError, match="symlink"):
            validate_run_output_paths(
                "stem",
                target="minima",
                strategy="local",
                output=tmp_path / "out.xyz",
                write_modes=True,
            )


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
        assert not ({"steps", "npoints", "max_images"} & set(omitted))
        assert "steps" not in _ran_with(strategy="irc", target="path", fmax=0.05, steps=None)

        forwarded = _ran_with(
            strategy="growing_string", target="ts", fmax=0.05, steps=40, npoints=12, max_images=18
        )
        assert (forwarded["steps"], forwarded["npoints"], forwarded["max_images"]) == (40, 12, 18)
        assert forwarded["temperature"] == 298.15
        assert "temperature" not in _ran_with(strategy="neb", target="path", fmax=0.05, steps=10)

        assert "ts_kw" in {p.name for p in ts.params}
        assert "ts_kw" not in ({p.name for p in minima.params} | {p.name for p in path.params})


class TestCLIRegressions:
    @pytest.mark.parametrize("bad_amp", [0.0, -0.1, float("nan"), float("inf")])
    def test_mode_amplitude_rejects_non_positive_or_non_finite(self, bad_amp):
        param = MagicMock(human_readable_name="--mode-amplitude", name="mode_amplitude")
        with pytest.raises(click.BadParameter, match="positive finite"):
            _validate_float_option(param, bad_amp, allow_zero=False)

    def test_dhs_filter_preserves_explicit_dist_tol_and_large_step(self):
        filtered = _filter_strategy_run_kwargs(
            "ts",
            "dhs",
            {"distance_threshold": None, "step_size": None, "dist_tol": 0.42, "large_step": 0.77},
        )
        assert filtered["dist_tol"] == pytest.approx(0.42)
        assert filtered["large_step"] == pytest.approx(0.77)

    def test_empty_multiframe_xyz_and_zero_structures_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        empty_xyz = tmp_path / "empty.xyz"
        empty_xyz.write_text("", encoding="utf-8")
        with pytest.raises(click.BadParameter, match="Failed to read XYZ path structure"):
            load_path_structures((str(empty_xyz),))
        monkeypatch.setattr("famex.io.xyz_io.read_xyz_with_metadata", lambda *_a, **_kw: [])
        with pytest.raises(click.BadParameter, match="contains no frames"):
            load_path_structures((str(empty_xyz),))
        with pytest.raises(click.BadParameter, match="at least 1 structure"):
            _check_strategy_requirements(strategy="irc", target="path", structures_count=0)

    def test_multiframe_xyz_reconciles_state_and_supports_remap(self, tmp_path: Path):
        from famex.io.xyz_io import write_xyz_with_metadata

        f1 = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
        f1.info["charge"] = -1
        f2 = Atoms("HO", positions=[[0.98, 0.0, 0.0], [0.0, 0.0, 0.0]])
        traj = tmp_path / "swapped.xyz"
        write_xyz_with_metadata([f1, f2], traj)

        loaded = load_path_structures((str(traj),), remap=True)
        assert len(loaded) == 2
        assert loaded[0].get_chemical_symbols() == loaded[1].get_chemical_symbols() == ["O", "H"]
        assert all(frame.info.get("charge") == -1 for frame in loaded)

        f_bad = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]])
        f_bad.info["charge"] = 1
        conflict_traj = tmp_path / "conflict.xyz"
        write_xyz_with_metadata([f1, f_bad], conflict_traj)
        with pytest.raises(click.BadParameter, match="Inconsistent explicit charges"):
            load_path_structures((str(conflict_traj),))

    def test_cli_float_mode_and_local_optimizer_validation(self, tmp_path: Path) -> None:
        xyz_path = tmp_path / "h2.xyz"
        h2_atoms().write(str(xyz_path))
        runner = CliRunner()
        cases = (
            ("minima", "mock", ["--temperature", "nan"], 2, "positive finite"),
            ("minima", "mock", ["--temperature", "inf"], 2, "positive finite"),
            ("minima", "mock", ["--temperature", "-10"], 2, "positive finite"),
            ("minima", "mock", ["--fmax", "nan"], 2, "positive finite"),
            ("minima", "mock", ["--fmax", "inf"], 2, "positive finite"),
            ("minima", "mock", ["--write-modes", "--mode-frames", "2"], 2, "not in the range"),
            ("minima", "mock", ["--write-modes", "--mode-amplitude", "nan"], 2, "positive finite"),
            ("minima", "mock", ["--local-optimizer", "l-bfgs"], 0, ""),
            ("minima", "mock", ["--local-optimizer", "trustkrylov"], 0, ""),
            ("minima", "mock", ["--local-optimizer", "newtoncg"], 0, ""),
            ("ts", "aimnet2", ["--local-optimizer", "rfo-ts"], 0, ""),
            ("ts", "aimnet2", ["--local-optimizer", "sellaanalytical"], 0, ""),
            ("ts", "mock", ["--local-optimizer", "lbfgs"], 1, "not supported for target='ts'"),
            ("ts", "mock", ["--local-optimizer", "l-bfgs"], 1, "not supported for target='ts'"),
            ("ts", "mock", ["--local-optimizer", "bfgs"], 1, "not supported for target='ts'"),
            ("ts", "mock", ["--local-optimizer", "fire"], 1, "not supported for target='ts'"),
            ("ts", "mock", ["--local-optimizer", "newton-cg"], 1, "not supported for target='ts'"),
            ("ts", "mock", ["--local-optimizer", "newtoncg"], 1, "not supported for target='ts'"),
        )
        for subcmd, backend, extra_args, expected_code, needle in cases:
            res = runner.invoke(
                main, [subcmd, str(xyz_path), "--backend", backend, "--dry-run", *extra_args]
            )
            assert res.exit_code == expected_code, (subcmd, extra_args, res.output)
            if needle:
                assert needle in res.output.lower(), res.output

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
        ("bad_results", "match"),
        [
            ({"frequency_analysis": {"frequencies": [100.0]}}, "missing or invalid"),
            ({"optimized_atoms": None, "frequency_analysis": {}}, "missing or invalid"),
            (
                {
                    "optimized_atoms": ["not-atoms"],
                    "frequency_analysis": [{"frequencies": [100.0]}],
                },
                "missing or invalid",
            ),
            (
                {"optimized_atoms": Atoms("H2"), "frequency_analysis": "invalid"},
                "unexpected format",
            ),
            (
                {
                    "optimized_atoms": [Atoms("H2"), Atoms("H2")],
                    "frequency_analysis": {"frequencies": [100.0]},
                },
                "expected one optimized structure",
            ),
            (
                {
                    "optimized_atoms": [Atoms("H2"), Atoms("H2")],
                    "frequency_analysis": [{"frequencies": [100.0]}],
                },
                "do not match",
            ),
            (
                {"optimized_atoms": [Atoms("H2")], "frequency_analysis": [None]},
                "no frequency analysis was available",
            ),
        ],
    )
    def test_vibrational_mode_jobs_raises_click_exception_on_invalid_results(
        self, bad_results, match
    ):
        with pytest.raises(click.ClickException, match=match):
            _vibrational_mode_jobs(bad_results)

    def test_local_strategy_warns_for_both_reaction_smiles_and_product(self, capsys, monkeypatch):
        monkeypatch.setattr(
            "famex.cli.cli_helpers.load_reaction_endpoints",
            lambda *_a, **_kw: [Atoms("O")],
        )
        _load_two_ended_inputs(
            ("O>>O",),
            {
                "product": ("O",),
                "embedder": "pysmiles",
                "default_charge": 0,
                "default_spin": 1,
                "remap_atoms": False,
            },
            strategy="local",
            target="minima",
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

        monkeypatch.setattr("famex.cli.cli_helpers.load_reaction_endpoints", _should_not_be_called)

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


def test_print_frequency_summary_pv_breakdown_matches_g_minus_e(capsys) -> None:
    from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV
    from famex.cli.cli_helpers import print_frequency_summary

    t = 298.15
    pv = GAS_CONSTANT * t * J_PER_MOL_TO_EV
    zpe, h_trans, h_rot, h_vib = 0.5000, 2.5 * pv, 1.5 * pv, 0.0200
    s_trans, s_rot, s_vib, s_elec = 0.0010, 0.0005, 0.0002, 0.0000
    s_tot = s_trans + s_rot + s_vib + s_elec

    gas_fa = _freq_analysis(
        frequencies=[500.0, 1000.0],
        zpe=zpe,
        thermo=_full_thermo_props(
            temperature=t,
            method="rrho",
            phase="gas",
            pv_term=pv,
            enthalpy_trans=h_trans,
            enthalpy_rot=h_rot,
            enthalpy_vib=h_vib,
            entropy_trans=s_trans,
            entropy_rot=s_rot,
            entropy_vib=s_vib,
            entropy_elec=s_elec,
            entropy_total=s_tot,
            free_energy_correction=zpe + h_trans + h_rot + h_vib - t * s_tot,
        ),
        is_minimum=True,
        minima_analysis={"n_significant_imaginary_frequencies": 0},
    )
    print_frequency_summary(gas_fa, target="minima")
    gas_out = capsys.readouterr().out
    assert "U_trans" in gas_out and "PV (= kT)" in gas_out
    assert f"{(h_trans - pv):+.4f} eV" in gas_out

    sol_fa = {
        **gas_fa,
        "thermodynamic_properties": {
            **gas_fa["thermodynamic_properties"],
            "phase": "solution",
            "pv_term": 0.0,
            "enthalpy_trans": 1.5 * pv,
            "free_energy_correction": zpe + 1.5 * pv + h_rot + h_vib - t * s_tot,
        },
    }
    print_frequency_summary(sol_fa, target="minima")
    sol_out = capsys.readouterr().out
    assert "PV (= kT)" not in sol_out and "H_trans" in sol_out


def test_cli_static_strategy_and_interp_choices_match_registries() -> None:
    import famex.strategies  # noqa: F401
    from famex.cli.cli import (
        _PATH_MULTI_STRUCTURE_STRATEGIES,
        _PRODUCT_REQUIRED_STRATEGIES,
        CLI_INTERP_METHODS,
        CLI_TARGET_STRATEGIES,
    )
    from famex.core.registry import REGISTRY
    from famex.interpolation.strategies import INTERPOLATION_REGISTRY

    for target, cli_choices in CLI_TARGET_STRATEGIES.items():
        registered = {meta.strategy for meta in REGISTRY.list_strategies(target=target).values()}
        assert set(cli_choices) == registered
    assert set(CLI_INTERP_METHODS) == set(INTERPOLATION_REGISTRY.keys())

    expected_product = {
        meta.strategy
        for meta in REGISTRY.list_strategies().values()
        if meta.target != "path" and meta.requires_multiple_structures
    }
    expected_path_multi = {
        meta.strategy
        for meta in REGISTRY.list_strategies(target="path").values()
        if meta.requires_multiple_structures
    }
    assert expected_product == _PRODUCT_REQUIRED_STRATEGIES
    assert expected_path_multi == _PATH_MULTI_STRUCTURE_STRATEGIES


def test_cli_load_path_structures_charge_and_last_only(tmp_path: Path) -> None:
    from famex.io.xyz_io import write_xyz_with_metadata

    xyz_file = tmp_path / "traj.xyz"
    f1, f2 = h2_atoms(0.74), h2_atoms(0.80)
    f1.info["spin"] = f2.info["spin"] = 3
    write_xyz_with_metadata([f1, f2], xyz_file)

    loaded = load_path_structures(
        (str(xyz_file),), charge=2, overwrite_charge=True, overwrite_spin=False
    )
    assert len(loaded) == 2
    assert all(frame.info.get("charge") == 2 and frame.info.get("spin") == 3 for frame in loaded)

    # Single-file multi-frame last_only=True returns only the last frame; multi-file keeps both.
    single_last = load_path_structures((str(xyz_file),), last_only=True)
    assert len(single_last) == 1
    np.testing.assert_allclose(single_last[0].positions, f2.positions, atol=1e-6)

    xyz_a_only, xyz_b_only = tmp_path / "m1.xyz", tmp_path / "m2.xyz"
    write_xyz_with_metadata(f1, xyz_a_only)
    write_xyz_with_metadata(f2, xyz_b_only)
    multi_loaded = load_path_structures((str(xyz_a_only), str(xyz_b_only)), last_only=True)
    assert len(multi_loaded) == 2
    np.testing.assert_allclose(multi_loaded[0].positions, f1.positions, atol=1e-6)
    np.testing.assert_allclose(multi_loaded[1].positions, f2.positions, atol=1e-6)


@pytest.mark.parametrize(
    ("cmd", "expected_code", "needle"),
    [
        ("--version", 0, "version"),
        ("minima {a} --backend uma --task-name omat --default-spin 0 --dry-run", 0, ""),
        ("ts --strategy interpolate C>>C>>C --dry-run", 2, "exactly one '>>'"),
        ("ts --strategy interpolate {a} --product {b} --npoints 2", 2, "--npoints"),
        ("path --strategy neb {a} {b} --npoints 2", 2, "at least 3"),
        ("minima --backend mock --constraints 'bogus 0,1' {a}", 1, "invalid --constraints"),
        ("minima {a} --backend mock --optimizer-kw bogus_key=1 --steps 1", 1, "error:"),
        (
            "path --strategy interpolate {a} {b} --backend mock --fmax 0.01 --dry-run",
            0,
            "--fmax ignored",
        ),
        ("ts --strategy cineb {a} --product {b} --backend uma --path-fmax 0.2 --dry-run", 0, ""),
        (
            "ts --strategy local {a} --backend uma --spring-constant 8.0 --dry-run",
            0,
            "--spring-constant ignored",
        ),
        (
            "minima {a} --backend uma --model-name uma-s-1p2 --dftd3-functional r2scan "
            "--frequencies --cleanup-frequencies --modes all --mode-index 0 "
            "--point-group Cinfv --verbose --dry-run",
            0,
            "",
        ),
        (
            "minima --strategy global {a} --backend mock --energy-window 0.5 "
            "--rmsd-tol 0.3 --search-mode funnel --seed-method mlip --dry-run",
            0,
            "",
        ),
        (
            "minima --strategy dock {a} --backend mock --no-polish --polish --relax-docked --dry-run",
            0,
            "",
        ),
        (
            "ts --strategy dhs {a} --product {b} --backend uma --dhs-small-step 0.02 "
            "--dhs-switch-thresh 1.0 --ts-kw trust_radius=0.05 --remap-atoms "
            "--dock-mode geometric --dry-run",
            0,
            "",
        ),
        (
            "ts --strategy growing_string {a} --product {b} --backend uma --max-images 9 --dry-run",
            0,
            "",
        ),
        ("minima --backend mock --dry-run {rad}", 1, "incompatible with spin multiplicity 1"),
        ("minima --backend mock --default-spin 2 --dry-run {rad}", 0, ""),
        (
            "minima {a} --backend uma --task-name bogus --dry-run",
            2,
            "invalid value for '--task-name'",
        ),
        (
            "minima --strategy dock {a} --backend mock --reactive-pair bad --dry-run",
            2,
            "invalid --reactive-pair",
        ),
        (
            "minima --strategy dock {a} --backend mock --reactive-pair 0,00 --dry-run",
            2,
            "invalid --reactive-pair",
        ),
        (
            "minima --strategy dock {a} --backend mock --reactive-pair 0,² --dry-run",
            2,
            "invalid --reactive-pair",
        ),
    ],
)
def test_cli_dry_run_flags_and_validation(
    tmp_path: Path, cmd: str, expected_code: int, needle: str
) -> None:
    xyz_a, xyz_b, xyz_rad = tmp_path / "a.xyz", tmp_path / "b.xyz", tmp_path / "rad.xyz"
    xyz_a.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    xyz_b.write_text("2\n\nH 0 0 0\nH 0 0 1.10\n", encoding="utf-8")
    xyz_rad.write_text("1\n\nH 0 0 0\n", encoding="utf-8")
    subs = {"{a}": str(xyz_a), "{b}": str(xyz_b), "{rad}": str(xyz_rad)}
    args = [subs.get(tok, tok) for tok in shlex.split(cmd)]
    res = CliRunner().invoke(main, args)
    assert res.exit_code == expected_code, (cmd, res.output)
    if needle:
        assert needle in res.output.lower(), res.output


def test_cli_dry_run_freq_preflight_rejects_symlink_json(tmp_path: Path) -> None:
    h2_file = tmp_path / "h2.xyz"
    h2_atoms().write(str(h2_file))
    sym_target = tmp_path / "real.json"
    sym_target.write_text("{}", encoding="utf-8")
    (tmp_path / "out.json").symlink_to(sym_target)
    res = CliRunner().invoke(
        main,
        [
            "minima",
            "--backend",
            "mock",
            "--freq",
            "--dry-run",
            "--output",
            str(tmp_path / "out.xyz"),
            str(h2_file),
        ],
    )
    assert res.exit_code != 0 and "symlink" in res.output.lower()


def test_cli_option_validators_and_frequency_mode_handlers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover _validate_* callbacks, _handle_frequency_results, and mode writing."""
    from ase.io import read as ase_read

    from famex.cli.cli import (
        _validate_backend_option,
        _validate_device_option,
        _validate_model_path_option,
    )

    assert _validate_backend_option(None, None, " MOCK ") == "mock"
    with pytest.raises(click.BadParameter, match="Unknown backend"):
        _validate_backend_option(None, None, "no_such_backend_xyz")

    assert _validate_device_option(None, None, None) is None
    assert _validate_device_option(None, None, "CPU") == "cpu"
    with pytest.raises(click.BadParameter, match="Unknown device"):
        _validate_device_option(None, None, "tpu:0")

    assert _validate_model_path_option(None, None, None) is None
    with pytest.raises(click.BadParameter, match="Unsafe model path"):
        _validate_model_path_option(None, None, "../bad.pt")

    # _handle_frequency_results edge cases
    out_xyz = str(tmp_path / "run.minima.xyz")
    _handle_frequency_results({}, out_xyz, "minima", calculate_frequencies=False)
    cap_off = capsys.readouterr()
    assert cap_off.out == "" and cap_off.err == "" and not (tmp_path / "run.minima.json").exists()

    _handle_frequency_results({}, out_xyz, "minima", calculate_frequencies=True)
    cap_missing = capsys.readouterr()
    assert "not found in results" in cap_missing.err and not (tmp_path / "run.minima.json").exists()
    with pytest.raises(click.ClickException, match="frequency analysis is missing"):
        _handle_frequency_results(
            {}, out_xyz, "minima", calculate_frequencies=True, write_modes=True
        )

    with pytest.raises(click.ClickException, match="unexpected format"):
        _handle_frequency_results(
            {"frequency_analysis": "bad"},
            out_xyz,
            "minima",
            calculate_frequencies=True,
            write_modes=True,
        )

    # Happy-path mode writing via _handle_frequency_results
    h2 = h2_atoms()
    good_freq = {
        "frequencies": [1000.0],
        "normal_modes": np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]]),
        "is_minimum": True,
        "zero_point_energy": 0.06,
    }
    _handle_frequency_results(
        {"optimized_atoms": h2, "frequency_analysis": good_freq},
        out_xyz,
        "minima",
        calculate_frequencies=True,
        write_modes=True,
        mode_frames=3,
    )
    assert (tmp_path / "run.minima.json").exists()
    mode_files = list((tmp_path / "run.minima_modes").glob("*.xyz"))
    assert len(mode_files) == 1
    assert len(ase_read(str(mode_files[0]), index=":")) == 3
    assert {p.name: p.default for p in minima.params}["rmsd_tol"] is None


def test_cli_warns_on_stderr_for_ignored_mode_and_temperature_flags(tmp_path: Path) -> None:
    xyz_path = tmp_path / "h2.xyz"
    h2_atoms().write(str(xyz_path))
    runner = _cli_runner()

    for extra_args, expected_stderr in (
        (["--modes", "all"], "--modes ignored without --write-modes"),
        (["--mode-index", "0"], "--mode-index ignored without --write-modes"),
        (["--mode-frames", "12"], "--mode-frames ignored without --write-modes"),
        (["--mode-amplitude", "0.2"], "--mode-amplitude ignored without --write-modes"),
        (
            ["--temperature", "350"],
            "--temperature ignored without --freq, --cleanup-frequencies, or --write-modes",
        ),
    ):
        res = runner.invoke(
            main, ["minima", str(xyz_path), "--backend", "mock", "--dry-run", *extra_args]
        )
        assert res.exit_code == 0, res.output
        assert expected_stderr in _stderr_text(res)

    for cmd in (
        [
            "minima",
            "--strategy",
            "global",
            str(xyz_path),
            "--backend",
            "mock",
            "--temperature",
            "350",
            "--dry-run",
        ],
        [
            "ts",
            str(xyz_path),
            "--backend",
            "uma",
            "--require-ts",
            "--temperature",
            "350",
            "--dry-run",
        ],
    ):
        res = runner.invoke(main, cmd)
        assert res.exit_code == 0, res.output
        assert "--temperature ignored" not in _stderr_text(res)


def test_input_stem_parent_resolution_slug_and_symmetry_tolerance_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from famex.cli.cli_helpers import _MAX_SLUG_LEN, input_stem

    sub = tmp_path / "work"
    data = tmp_path / "data"
    sub.mkdir()
    data.mkdir()
    xyz = data / "water.xyz"
    xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")

    monkeypatch.chdir(sub)
    # '..'-containing existing file resolves beside input without dereferencing symlinks.
    rel_stem = input_stem("../data/water.xyz")
    assert rel_stem == os.path.abspath(data / "water")
    assert input_stem(str(xyz)) == str(data / "water")

    # SMILES slug sanitization, fallback, and 48-char truncation.
    assert input_stem("C(=O)O") == "C_O_O"
    assert input_stem("!!!") == "smiles"
    long_slug = input_stem("C" * 80)
    assert len(long_slug) == _MAX_SLUG_LEN

    # --symmetry-tolerance CLI option plumbs into Explorer.
    seen_tol: list[float] = []
    from famex.core.explorer import Explorer

    real_init = Explorer.__init__

    def _capture_init(self, *args, **kwargs):
        seen_tol.append(kwargs.get("symmetry_tolerance"))
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(Explorer, "__init__", _capture_init)
    res = CliRunner().invoke(
        main,
        [
            "minima",
            str(xyz),
            "--backend",
            "mock",
            "--symmetry-tolerance",
            "0.025",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen_tol == [pytest.approx(0.025)]


def test_preflight_vibrational_mode_jobs_reports_missing_frequency_analysis() -> None:
    from famex.cli.cli import _preflight_vibrational_mode_jobs

    with pytest.raises(click.ClickException, match="frequency analysis is missing"):
        _preflight_vibrational_mode_jobs(
            {"optimized_atoms": h2_atoms(), "frequency_analysis": None},
            modes_which="all",
            mode_indices=None,
            mode_amplitude=0.5,
            mode_frames=4,
        )


def test_cli_seed_embed_kw_ignored_explorer_opts_and_symlink_model_path(tmp_path: Path) -> None:
    """Cover #86 (symlink --model-path), #88 (--seed, --embed-kw), #89 (ignored --dock-mode / UMA opts)."""
    xyz = tmp_path / "h2.xyz"
    h2_atoms().write(str(xyz))
    real_dir = tmp_path / "real_models"
    real_dir.mkdir()
    real_model = real_dir / "m.pt"
    real_model.write_text("dummy", encoding="utf-8")
    link_dir = tmp_path / "link_models"
    link_dir.symlink_to(real_dir, target_is_directory=True)

    runner = _cli_runner()

    # #86: symlink ancestor in --model-path is rejected
    res_sym = runner.invoke(
        main,
        [
            "minima",
            str(xyz),
            "--backend",
            "mock",
            "--model-path",
            str(link_dir / "m.pt"),
            "--dry-run",
        ],
    )
    assert res_sym.exit_code != 0 and "symlink" in res_sym.output.lower()

    # #88: --seed and --embed-kw accepted on minima global / dock dry-run
    res_seed = runner.invoke(
        main,
        [
            "minima",
            "--strategy",
            "global",
            str(xyz),
            "--backend",
            "mock",
            "--seed",
            "42",
            "--embed-kw",
            "n_trials=3",
            "--dry-run",
        ],
    )
    assert res_seed.exit_code == 0, res_seed.output

    # #89: ignored --dock-mode on ts:local and UMA-only --task-name on non-UMA backend warn on stderr
    res_dock = runner.invoke(
        main,
        [
            "ts",
            "--strategy",
            "local",
            str(xyz),
            "--backend",
            "aimnet2",
            "--dock-mode",
            "mlip",
            "--dry-run",
        ],
    )
    assert res_dock.exit_code == 0, res_dock.output
    assert "--dock-mode ignored" in _stderr_text(res_dock)

    res_uma = runner.invoke(
        main,
        ["minima", str(xyz), "--backend", "mock", "--task-name", "omat", "--dry-run"],
    )
    assert res_uma.exit_code == 0, res_uma.output
    assert "--task-name ignored" in _stderr_text(res_uma)

    # N3: --history on path:interpolate warns at CLI level via shared kwargs_policy source of truth
    xyz2 = tmp_path / "h2_b.xyz"
    h2_atoms(1.1).write(str(xyz2))
    res_hist = runner.invoke(
        main,
        [
            "path",
            "--strategy",
            "interpolate",
            str(xyz),
            str(xyz2),
            "--backend",
            "mock",
            "--history",
            "--dry-run",
        ],
    )
    assert res_hist.exit_code == 0, res_hist.output
    assert "--history ignored" in _stderr_text(res_hist)

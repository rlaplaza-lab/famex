from __future__ import annotations

import inspect
import json
import os
import shlex
from pathlib import Path
from unittest.mock import MagicMock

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
    _normalize_device_lazy,
    _optional_validator,
    _prepare_mode_jobs,
    _validate_backend_option,
    _validate_float_option,
    main,
    minima,
    path,
    ts,
    validate_optional_model_path,
)
from famex.cli.cli_helpers import (
    load_path_structures,
    parse_kv_pairs,
    print_frequency_summary,
    save_results_json,
    translate_load_errors,
    validate_frequency_analysis,
)
from famex.io.reaction import load_atoms_from_path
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

    def test_parse_invalid_and_non_finite_values(self):
        with pytest.raises(click.BadParameter, match="Expected key=value"):
            parse_kv_pairs(["invalid", "valid=value"])
        for bad_value in ("nan", "NaN", "inf", "-inf", "+inf", "infinity"):
            with pytest.raises(click.BadParameter, match="Non-finite numeric value"):
                parse_kv_pairs([f"step={bad_value}"])


class TestLoadAtomsFromPath:
    def test_load_single_multi_frame_and_non_xyz(self, tmp_path):
        atoms = h2_atoms()
        xyz_file = tmp_path / "h2.xyz"
        atoms.write(str(xyz_file))
        loaded = load_atoms_from_path(xyz_file)
        assert len(loaded) == 2
        assert loaded.get_chemical_symbols() == ["H", "H"]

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
        "pv_term": 0.0257,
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
    def test_print_summary_rrho_and_ts_variants(self, capsys):
        min_ok = {"is_minimum": True, "minima_analysis": {"n_significant_imaginary_frequencies": 0}}
        ts_ok = {"is_ts": True, "ts_analysis": {"n_imaginary_frequencies": 1}}
        cases = [
            (
                _freq_analysis(frequencies=[100.0, 200.0, 300.0, 400.0], **min_ok),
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
                _freq_analysis(frequencies=[-100.0, 200.0, 300.0], zpe=0.4, **ts_ok),
                "ts",
                ["Valid transition state", "Imaginary frequencies: -100.0"],
                [],
            ),
        ]
        for payload, target, expected, absent in cases:
            print_frequency_summary(
                payload, target=target, validate=("zero_point_energy" in payload)
            )
            out = capsys.readouterr().out
            for needle in expected:
                assert needle in out
            for forbidden in absent:
                assert forbidden not in out

    def test_print_summary_quasiharmonic_methods(self, capsys):
        min_ok = {"is_minimum": True, "minima_analysis": {"n_significant_imaginary_frequencies": 0}}
        cases = [
            (
                _freq_analysis(
                    frequencies=[100.0, 200.0, 300.0],
                    thermo=_full_thermo_props(method="grimme", enthalpy_vib=0.53),
                    **min_ok,
                ),
                [
                    "Grimme qRRHO (cutoff=100 cm⁻¹)",
                    "G − E uses Grimme qRRHO",
                    "folded into the vibrational enthalpy",
                    "H_vib (incl. ZPE, Grimme qRRHO)",
                ],
            ),
            (
                _freq_analysis(
                    frequencies=[100.0, 200.0, 300.0],
                    thermo=_full_thermo_props(method="truhlar", freq_cutoff=50.0),
                    **min_ok,
                ),
                ["Truhlar qRRHO (cutoff=50 cm⁻¹)", "vibrational entropy uses Truhlar qRRHO"],
            ),
        ]
        for payload, expected in cases:
            print_frequency_summary(payload, target="minima", validate=True)
            out = capsys.readouterr().out
            for needle in expected:
                assert needle in out

    def test_print_summary_partial_thermo_and_complex_frequencies(self, capsys):
        min_ok = {"is_minimum": True, "minima_analysis": {"n_significant_imaginary_frequencies": 0}}
        ts_ok = {"is_ts": True, "ts_analysis": {"n_imaginary_frequencies": 1}}
        cases = [
            (
                _freq_analysis(
                    frequencies=np.array([50.0, 100.0, 150.0]),
                    thermo={
                        "temperature": 298.15,
                        "method": "rrho",
                        "free_energy_correction": 0.25,
                    },
                    **min_ok,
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
                _freq_analysis(frequencies=[500.0, 120.0, 350.0, 80.0, 150.0j, -40.0], **ts_ok),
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
        ]
        for payload, target, expected, absent in cases:
            print_frequency_summary(
                payload, target=target, validate=("zero_point_energy" in payload)
            )
            out = capsys.readouterr().out
            for needle in expected:
                assert needle in out
            for forbidden in absent:
                assert forbidden not in out

    def test_print_pv_breakdown_guards_and_validation(self, capsys):
        from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV

        # Gas vs solution PV breakdown matches G - E.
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
        assert "U_trans" in gas_out
        assert "PV (= kT)" in gas_out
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
        assert "PV (= kT)" not in sol_out
        assert "H_trans" in sol_out

        # Empty dict, bad frequencies, 0-D ndarray, and invalid temperatures.
        print_frequency_summary({}, target="minima")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "empty" in captured.err.lower()

        for bad in ([True, 100.0], [None, 100.0], np.array([[True, False]])):
            print_frequency_summary(_freq_analysis(frequencies=bad), target="minima")
            cap = capsys.readouterr()
            assert "Could not display frequencies" in cap.err
            assert "Lowest frequencies:" not in cap.out

        w_0d = validate_frequency_analysis(_freq_analysis(frequencies=np.array(100.0)))
        assert any("invalid values" in w.lower() for w in w_0d)
        print_frequency_summary(_freq_analysis(frequencies=np.array(100.0)), target="minima")
        assert "(0 modes)" in capsys.readouterr().out

        for bad_temp in (None, "not-a-number", float("nan"), float("inf"), True, -5.0):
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
    def test_save_nested_list_filtering_and_multi_freq(self, tmp_path):
        out_xyz = tmp_path / "run.xyz"
        frame = h2_atoms()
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
        assert data["converged"] is True
        assert data["steps_taken"] == 7
        assert data["note"] is None
        assert not (
            {"optimized_atoms", "optimization_trajectory", "custom_atoms", "custom_atoms_list"}
            & set(data)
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


class TestStrategyDefaults:
    def test_unset_options_stay_with_the_strategy(self):
        minima_defaults = {param.name: param.default for param in minima.params}
        ts_defaults = {param.name: param.default for param in ts.params}
        path_defaults = {param.name: param.default for param in path.params}
        assert minima_defaults["steps"] is None
        assert minima_defaults["rmsd_tol"] is None
        assert ts_defaults["steps"] is None
        assert ts_defaults["npoints"] is None
        assert "max_images" not in ts_defaults
        assert path_defaults["steps"] is None
        assert path_defaults["spring_constant"] == 5.0
        assert "torchsim_mace" not in CliRunner().invoke(main, ["--help"]).output

        omitted = _filter_strategy_run_kwargs(
            "ts",
            "growing_string",
            {"fmax": 0.05, "steps": None, "npoints": None, "temperature": 298.15},
        )
        assert not ({"steps", "npoints"} & set(omitted))
        assert "steps" not in _filter_strategy_run_kwargs(
            "path", "irc", {"fmax": 0.05, "steps": None}
        )

        forwarded = _filter_strategy_run_kwargs(
            "ts",
            "growing_string",
            {"fmax": 0.05, "steps": 40, "npoints": 12, "temperature": 298.15},
        )
        assert (forwarded["steps"], forwarded["npoints"]) == (40, 12)
        assert forwarded["temperature"] == 298.15
        assert "temperature" not in _filter_strategy_run_kwargs(
            "path", "neb", {"fmax": 0.05, "steps": 10, "temperature": 298.15}
        )

        dhs_filtered = _filter_strategy_run_kwargs(
            "ts",
            "dhs",
            {"distance_threshold": None, "step_size": None, "dist_tol": 0.42, "large_step": 0.77},
        )
        assert dhs_filtered["dist_tol"] == pytest.approx(0.42)
        assert dhs_filtered["large_step"] == pytest.approx(0.77)

        assert "ts_kw" in {p.name for p in ts.params}
        assert "ts_kw" not in ({p.name for p in minima.params} | {p.name for p in path.params})

        # translate_load_errors converts ValueError -> BadParameter and OSError -> ClickException.
        with pytest.raises(click.BadParameter, match="bad val"), translate_load_errors():
            raise ValueError("bad val")
        with pytest.raises(click.ClickException, match="io fail"), translate_load_errors():
            raise OSError("io fail")


class TestCLIRegressions:
    def test_load_path_structures_and_strategy_requirements(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        from famex.io.xyz_io import write_xyz_with_metadata

        # Multi-frame remap, charge reconciliation, and conflict errors.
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

        # Charge override preserving spin + multi-file last_only + mixed-formula single-file last_only.
        h1, h2 = h2_atoms(0.74), h2_atoms(0.80)
        h1.info["spin"] = h2.info["spin"] = 3
        h_traj = tmp_path / "h_traj.xyz"
        write_xyz_with_metadata([h1, h2], h_traj)
        overridden = load_path_structures(
            (str(h_traj),), charge=2, overwrite_charge=True, overwrite_spin=False
        )
        assert len(overridden) == 2
        assert all(f.info.get("charge") == 2 and f.info.get("spin") == 3 for f in overridden)

        m1, m2 = tmp_path / "m1.xyz", tmp_path / "m2.xyz"
        write_xyz_with_metadata(h1, m1)
        write_xyz_with_metadata(h2, m2)
        multi_loaded = load_path_structures((str(m1), str(m2)), last_only=True)
        assert len(multi_loaded) == 2
        np.testing.assert_allclose(multi_loaded[0].positions, h1.positions, atol=1e-6)
        np.testing.assert_allclose(multi_loaded[1].positions, h2.positions, atol=1e-6)

        mixed = tmp_path / "mixed.xyz"
        mixed.write_text("1\nf0\nHe 0 0 0\n2\nf1\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        last_loaded = load_path_structures((str(mixed),), last_only=True)
        assert len(last_loaded) == 1
        assert last_loaded[0].get_chemical_symbols() == ["H", "H"]
        assert "formed_bonds" not in last_loaded[0].info
        assert "last frame" in capsys.readouterr().err

        # Empty file, zero frames, OSError propagation, and strategy requirements.
        empty_xyz = tmp_path / "empty.xyz"
        empty_xyz.write_text("", encoding="utf-8")
        with pytest.raises(click.BadParameter, match="Failed to read XYZ path structure"):
            load_path_structures((str(empty_xyz),))
        with pytest.raises(click.BadParameter, match="at least 1 structure"):
            _check_strategy_requirements(strategy="irc", target="path", structures_count=0)

        monkeypatch.setattr("famex.io.xyz_io.read_xyz_with_metadata", lambda *_a, **_kw: [])
        with pytest.raises(click.BadParameter, match="contains no frames"):
            load_path_structures((str(empty_xyz),))

        monkeypatch.setattr(
            "famex.io.xyz_io.read_xyz_with_metadata",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("permission denied")),
        )
        with pytest.raises(click.ClickException, match="permission denied") as exc_info:
            load_path_structures((str(h_traj),))
        assert exc_info.value.exit_code == 1

    def test_prepare_mode_jobs_raises_click_exception_on_invalid_results(self) -> None:
        h2 = h2_atoms()
        for bad_results, match in (
            ({}, "frequency analysis is missing"),
            ({"frequency_analysis": {"frequencies": [100.0]}}, "missing or invalid"),
            ({"optimized_atoms": None, "frequency_analysis": {}}, "missing or invalid"),
            (
                {
                    "optimized_atoms": ["not-atoms"],
                    "frequency_analysis": [{"frequencies": [100.0]}],
                },
                "missing or invalid",
            ),
            ({"optimized_atoms": h2, "frequency_analysis": "invalid"}, "unexpected format"),
            (
                {"optimized_atoms": [h2, h2], "frequency_analysis": {"frequencies": [100.0]}},
                "expected one optimized structure",
            ),
            (
                {"optimized_atoms": [h2, h2], "frequency_analysis": [{"frequencies": [100.0]}]},
                "do not match",
            ),
            (
                {"optimized_atoms": [h2], "frequency_analysis": [None]},
                "no frequency analysis was available",
            ),
        ):
            with pytest.raises(click.ClickException, match=match):
                _prepare_mode_jobs(
                    bad_results,
                    modes_which="all",
                    mode_indices=None,
                    mode_amplitude=0.3,
                    mode_frames=4,
                )

    def test_local_strategy_and_irc_product_warnings(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(
            "famex.io.reaction.load_reaction_endpoints",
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

        # IRC ignores --product without calling load_reaction_endpoints.
        ts_path, prod_path = tmp_path / "ts.xyz", tmp_path / "prod.xyz"
        h2_atoms().write(str(ts_path))
        Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]]).write(str(prod_path))
        monkeypatch.setattr(
            "famex.io.reaction.load_reaction_endpoints",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("load_reaction_endpoints must not be called for IRC")
            ),
        )
        result = CliRunner().invoke(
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
        assert result.exit_code == 0
        assert "--product ignored for IRC strategy" in result.output

    def test_quiet_backend_loading_wraps_explorer_construction(self, tmp_path, monkeypatch):
        from famex.utils.logging import is_in_quiet_context

        xyz_path = tmp_path / "mol.xyz"
        h2_atoms().write(str(xyz_path))

        seen_quiet_during_init: list[bool] = []
        original_explorer = __import__("famex.cli.cli", fromlist=["Explorer"]).Explorer

        class SpyExplorer(original_explorer):
            def __init__(self, *args, **kwargs):
                seen_quiet_during_init.append(is_in_quiet_context())
                super().__init__(*args, **kwargs)

        monkeypatch.setattr("famex.cli.cli.Explorer", SpyExplorer)
        result = CliRunner().invoke(
            main, ["minima", str(xyz_path), "--backend", "mock", "--dry-run"]
        )
        assert result.exit_code == 0
        assert seen_quiet_during_init == [True]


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
    assert {
        m.strategy
        for m in REGISTRY.list_strategies().values()
        if m.target != "path" and m.requires_multiple_structures
    } == _PRODUCT_REQUIRED_STRATEGIES
    assert {
        m.strategy
        for m in REGISTRY.list_strategies(target="path").values()
        if m.requires_multiple_structures
    } == _PATH_MULTI_STRUCTURE_STRATEGIES


@pytest.mark.parametrize(
    ("cmd", "expected_code", "needle"),
    [
        ("--version", 0, "version"),
        ("{mu} --task-name omat --default-spin 0", 0, "target: minima"),
        ("{mm} --temperature nan", 2, "positive finite"),
        ("{mm} --temperature inf", 2, "positive finite"),
        ("{mm} --temperature -10", 2, "positive finite"),
        ("{mm} --fmax nan", 2, "positive finite"),
        ("{mm} --fmax inf", 2, "positive finite"),
        ("{mm} --write-modes --mode-frames 2", 2, "not in the range"),
        ("{mm} --write-modes --mode-amplitude nan", 2, "positive finite"),
        ("{mm} --local-optimizer lbfgs", 0, "target: minima"),
        ("{mm} --local-optimizer trust-krylov", 0, "valid: true"),
        ("{mm} --local-optimizer newton-cg", 0, "target: minima"),
        ("{ta} --local-optimizer rfo", 0, "target: ts"),
        ("{ta} --local-optimizer sella-analytical", 0, "valid: true"),
        ("{mm} --local-optimizer l-bfgs", 2, "invalid value"),
        ("{mm} --local-optimizer trustkrylov", 2, "invalid value"),
        ("{ta} --local-optimizer rfo-ts", 2, "invalid value"),
        ("{tm} --local-optimizer lbfgs", 1, "not supported for target='ts'"),
        ("{tm} --local-optimizer bfgs", 1, "not supported for target='ts'"),
        ("{tm} --local-optimizer fire", 1, "not supported for target='ts'"),
        ("{tm} --local-optimizer newton-cg", 1, "not supported for target='ts'"),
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
        ("{tu} --strategy cineb --product {b} --path-fmax 0.2", 0, "strategy: cineb"),
        ("{tu} --strategy local --spring-constant 8.0", 0, "--spring-constant ignored"),
        (
            "{mu} --model-name uma-s-1p2 --dftd3-functional r2scan --frequencies "
            "--cleanup-frequencies --modes all --mode-index 0 --point-group Cinfv --verbose",
            0,
            "valid: true",
        ),
        (
            "{mm} --strategy global --energy-window 0.5 --rmsd-tol 0.3 "
            "--search-mode funnel --seed-method mlip",
            0,
            "strategy: global",
        ),
        ("{mm} --strategy dock --no-polish --polish --relax-docked", 0, "strategy: dock"),
        (
            "{tu} --strategy dhs --product {b} --dhs-small-step 0.02 --dhs-switch-thresh 1.0 "
            "--ts-kw trust_radius=0.05 --remap-atoms --dock-mode geometric",
            0,
            "strategy: dhs",
        ),
        ("{tu} --strategy growing_string --product {b} --npoints 9", 0, "strategy: growing_string"),
        ("minima --backend mock --dry-run {rad}", 1, "incompatible with spin multiplicity 1"),
        ("minima --backend mock --default-spin 2 --dry-run {rad}", 0, "valid: true"),
        ("{mu} --task-name bogus", 2, "invalid value for '--task-name'"),
        ("{mm} --strategy dock --reactive-pair bad", 2, "invalid --reactive-pair"),
        ("{mm} --strategy dock --reactive-pair 0,00", 2, "invalid --reactive-pair"),
        ("{mm} --strategy dock --reactive-pair 0,²", 2, "invalid --reactive-pair"),
    ],
)
def test_cli_dry_run_flags_and_validation(
    tmp_path: Path, cmd: str, expected_code: int, needle: str
) -> None:
    xyz_a, xyz_b, xyz_rad = tmp_path / "a.xyz", tmp_path / "b.xyz", tmp_path / "rad.xyz"
    h2_atoms(0.74, axis="z").write(str(xyz_a))
    h2_atoms(1.10, axis="z").write(str(xyz_b))
    Atoms("H", positions=[[0, 0, 0]]).write(str(xyz_rad))
    expanded = cmd.format(
        a=xyz_a,
        b=xyz_b,
        rad=xyz_rad,
        mm=f"minima {xyz_a} --backend mock --dry-run",
        mu=f"minima {xyz_a} --backend uma --dry-run",
        tm=f"ts {xyz_a} --backend mock --dry-run",
        ta=f"ts {xyz_a} --backend aimnet2 --dry-run",
        tu=f"ts {xyz_a} --backend uma --dry-run",
    )
    res = CliRunner().invoke(main, shlex.split(expanded))
    assert res.exit_code == expected_code, (cmd, res.output)
    assert needle in res.output.lower(), res.output


@pytest.mark.parametrize("case", ["json_output", "model_path", "irc_history", "modes_dir"])
def test_cli_preflight_rejects_symlinks(tmp_path: Path, case: str) -> None:
    from famex.io.run_output import validate_run_output_paths
    from famex.utils.path_security import PathSecurityError

    h2_file = tmp_path / "h2.xyz"
    h2_atoms().write(str(h2_file))
    if case == "json_output":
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
        assert res.exit_code != 0
        assert "symlink" in res.output.lower()
    elif case == "model_path":
        real_dir = tmp_path / "real_models"
        real_dir.mkdir()
        (real_dir / "m.pt").write_text("dummy", encoding="utf-8")
        link_dir = tmp_path / "link_models"
        link_dir.symlink_to(real_dir, target_is_directory=True)
        res = _cli_runner().invoke(
            main,
            [
                "minima",
                str(h2_file),
                "--backend",
                "mock",
                "--model-path",
                str(link_dir / "m.pt"),
                "--dry-run",
            ],
        )
        assert res.exit_code != 0
        assert "symlink" in res.output.lower()
    elif case == "irc_history":
        real_f = tmp_path / "real.xyz"
        real_f.write_text("", encoding="utf-8")
        (tmp_path / "irc_forward.xyz").symlink_to(real_f)
        with pytest.raises(PathSecurityError, match="symlink"):
            validate_run_output_paths(
                "stem", target="path", strategy="irc", output=tmp_path / "irc.xyz", history=True
            )
    else:
        (tmp_path / "out_modes").symlink_to(tmp_path)
        with pytest.raises(PathSecurityError, match="symlink"):
            validate_run_output_paths(
                "stem",
                target="minima",
                strategy="local",
                output=tmp_path / "out.xyz",
                write_modes=True,
            )


def test_cli_option_validators() -> None:
    """Cover CLI option validation callbacks for floats, backend, device, and model path."""
    param = MagicMock(human_readable_name="--mode-amplitude", name="mode_amplitude")
    for bad_amp in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(click.BadParameter, match="positive finite"):
            _validate_float_option(param, bad_amp, allow_zero=False)

    assert _validate_backend_option(None, None, " MOCK ") == "mock"
    with pytest.raises(click.BadParameter, match="Unknown backend"):
        _validate_backend_option(None, None, "no_such_backend_xyz")

    validate_device = _optional_validator(_normalize_device_lazy)
    assert validate_device(None, None, None) is None
    assert validate_device(None, None, "CPU") == "cpu"
    with pytest.raises(click.BadParameter, match="Unknown device"):
        validate_device(None, None, "tpu:0")

    validate_model_path = _optional_validator(
        lambda v: validate_optional_model_path(v, must_exist=False)
    )
    assert validate_model_path(None, None, None) is None
    with pytest.raises(click.BadParameter, match="Unsafe model path"):
        validate_model_path(None, None, "../bad.pt")


def test_handle_frequency_results_single_error_and_empty_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover _handle_frequency_results when disabled, missing, malformed, or empty."""
    out_xyz = str(tmp_path / "run.minima.xyz")
    _handle_frequency_results({}, out_xyz, "minima", calculate_frequencies=False)
    cap_off = capsys.readouterr()
    assert cap_off.out == ""
    assert cap_off.err == ""
    assert not (tmp_path / "run.minima.json").exists()

    _handle_frequency_results({}, out_xyz, "minima", calculate_frequencies=True)
    assert "not found in results" in capsys.readouterr().err
    assert not (tmp_path / "run.minima.json").exists()

    _handle_frequency_results(
        {"frequency_analysis": "bad"}, out_xyz, "minima", calculate_frequencies=True
    )
    assert "unexpected type" in capsys.readouterr().err

    _handle_frequency_results(
        {
            "converged": True,
            "optimized_atoms": h2_atoms(),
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


def test_handle_frequency_results_list_of_dicts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cover list-of-dicts frequency results (e.g., minima:interpolate)."""
    interp_xyz = tmp_path / "interp.xyz"
    _handle_frequency_results(
        {
            "converged": True,
            "optimized_atoms": [h2_atoms(), h2_atoms()],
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
        },
        str(interp_xyz),
        target="minima",
        calculate_frequencies=True,
    )
    cap_list = capsys.readouterr()
    assert "unexpected type" not in cap_list.err.lower()
    assert "Image 0:" in cap_list.out
    assert "Image 1:" in cap_list.out
    saved = json.loads((tmp_path / "interp.json").read_text(encoding="utf-8"))
    assert isinstance(saved["frequency_analysis"], list)
    assert len(saved["frequency_analysis"]) == 2


def test_prepare_mode_jobs_and_mode_xyz_writing(tmp_path: Path) -> None:
    """Cover happy-path mode animation export via _prepare_mode_jobs + _handle_frequency_results."""
    from ase.io import read as ase_read

    out_xyz = str(tmp_path / "run.minima.xyz")
    h2 = h2_atoms()
    res_good = {
        "optimized_atoms": h2,
        "frequency_analysis": {
            "frequencies": [1000.0],
            "normal_modes": np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]]),
            "is_minimum": True,
            "zero_point_energy": 0.06,
        },
    }
    mode_jobs = _prepare_mode_jobs(
        res_good, modes_which="all", mode_indices=None, mode_amplitude=0.3, mode_frames=3
    )
    _handle_frequency_results(
        res_good, out_xyz, "minima", calculate_frequencies=True, mode_jobs=mode_jobs
    )
    assert (tmp_path / "run.minima.json").exists()
    mode_files = list((tmp_path / "run.minima_modes").glob("*.xyz"))
    assert len(mode_files) == 1
    assert len(ase_read(str(mode_files[0]), index=":")) == 3


def test_cli_double_verbose_configures_logging_before_structure_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI -vv configures setup_famex_logging before loading structures so xyz_io DEBUG logs emit."""
    from famex.io import geometry as geometry_mod
    from famex.io import xyz_io as xyz_io_mod
    from famex.utils import logging as logging_mod

    bad_xyz = tmp_path / "broken.xyz"
    bad_xyz.write_text("2\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")

    events: list[str] = []
    real_setup = logging_mod.setup_famex_logging
    real_read = xyz_io_mod.read_xyz_with_metadata

    def _spy_setup(verbosity: int = 1, force: bool = False) -> None:
        events.append(f"setup:{verbosity}")
        real_setup(verbosity=verbosity, force=force)

    def _spy_read(*args, **kwargs):
        events.append("read_xyz")
        return real_read(*args, **kwargs)

    monkeypatch.setattr(logging_mod, "setup_famex_logging", _spy_setup)
    monkeypatch.setattr(xyz_io_mod, "read_xyz_with_metadata", _spy_read)
    monkeypatch.setattr(geometry_mod, "read_xyz_with_metadata", _spy_read)

    runner = CliRunner()
    try:
        res_vv = runner.invoke(
            main, ["minima", "-vv", str(bad_xyz), "--backend", "mock", "--dry-run"]
        )
        assert res_vv.exit_code != 0
        assert "setup:2" in events
        assert "read_xyz" in events
        assert events.index("setup:2") < events.index("read_xyz")
        assert "[DEBUG] Failed to read XYZ file" in res_vv.output

        events.clear()
        res_path_vv = runner.invoke(
            main, ["path", "-vv", str(bad_xyz), "--backend", "mock", "--dry-run"]
        )
        assert res_path_vv.exit_code != 0
        assert "setup:2" in events
        assert "read_xyz" in events
        assert events.index("setup:2") < events.index("read_xyz")
        assert "[DEBUG] Failed to read XYZ file" in res_path_vv.output

        res_quiet = runner.invoke(main, ["minima", str(bad_xyz), "--backend", "mock", "--dry-run"])
        assert res_quiet.exit_code != 0
        assert "[DEBUG] Failed to read XYZ file" not in res_quiet.output
    finally:
        real_setup(verbosity=0)


@pytest.mark.parametrize(
    ("cmd", "expected_stderr", "forbidden_stderr"),
    [
        ("{m} --modes all", "--modes ignored without --write-modes", None),
        ("{m} --mode-index 0", "--mode-index ignored without --write-modes", None),
        ("{m} --mode-frames 12", "--mode-frames ignored without --write-modes", None),
        ("{m} --mode-amplitude 0.2", "--mode-amplitude ignored without --write-modes", None),
        (
            "{m} --temperature 350",
            "--temperature ignored without --freq, --cleanup-frequencies, or --write-modes",
            None,
        ),
        ("{m} --strategy global --temperature 350", None, "--temperature ignored"),
        ("ts {a} --backend uma --require-ts --temperature 350", None, "--temperature ignored"),
        ("ts --strategy local {a} --backend aimnet2 --dock-mode mlip", "--dock-mode ignored", None),
        ("{m} --task-name omat", "--task-name ignored", None),
        ("path --strategy interpolate {a} {b} --backend mock --history", "--history ignored", None),
        ("path --strategy irc {a} --backend mock --history", None, "--history ignored"),
        ("{m} --embed-kw n_trials=3", "--embed-kw ignored", None),
        ("{m} --strategy global --seed 42 --embed-kw n_trials=3", None, "--embed-kw ignored"),
        (
            "{m} --strategy dock --local-optimizer lbfgs",
            "--local-optimizer ignored by minima 'dock' strategy without --relax-docked",
            None,
        ),
        (
            "{m} --strategy dock --local-optimizer lbfgs --relax-docked",
            None,
            "--local-optimizer ignored",
        ),
    ],
)
def test_cli_ignored_flag_warnings(
    tmp_path: Path, cmd: str, expected_stderr: str | None, forbidden_stderr: str | None
) -> None:
    xyz_a, xyz_b = tmp_path / "a.xyz", tmp_path / "b.xyz"
    h2_atoms(0.74).write(str(xyz_a))
    h2_atoms(1.10).write(str(xyz_b))
    expanded = cmd.format(a=xyz_a, b=xyz_b, m=f"minima {xyz_a} --backend mock")
    res = _cli_runner().invoke(main, [*shlex.split(expanded), "--dry-run"])
    assert res.exit_code == 0, res.output
    err = _stderr_text(res)
    if expected_stderr is not None:
        assert expected_stderr in err
    if forbidden_stderr is not None:
        assert forbidden_stderr not in err


def test_input_stem_parent_resolution_slug_and_symmetry_tolerance_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from famex.cli.cli_helpers import _MAX_SLUG_LEN, input_stem
    from famex.core.explorer import Explorer

    sub, data = tmp_path / "work", tmp_path / "data"
    sub.mkdir()
    data.mkdir()
    xyz = data / "water.xyz"
    h2_atoms(axis="z").write(str(xyz))

    monkeypatch.chdir(sub)
    assert input_stem("../data/water.xyz") == os.path.abspath(data / "water")
    assert input_stem(str(xyz)) == str(data / "water")
    assert input_stem("C(=O)O") == "C_O_O"
    assert input_stem("!!!") == "smiles"
    assert len(input_stem("C" * 80)) == _MAX_SLUG_LEN

    seen_tol: list[float] = []
    real_init = Explorer.__init__

    def _capture_init(self, *args, **kwargs):
        seen_tol.append(kwargs.get("symmetry_tolerance"))
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(Explorer, "__init__", _capture_init)
    res = CliRunner().invoke(
        main,
        ["minima", str(xyz), "--backend", "mock", "--symmetry-tolerance", "0.025", "--dry-run"],
    )
    assert res.exit_code == 0
    assert seen_tol == [pytest.approx(0.025)]

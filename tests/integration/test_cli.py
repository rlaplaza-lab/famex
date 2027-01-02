from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from ase.io import read
from click.testing import CliRunner

import famex
from famex.backends.availability import get_available_backends, is_backend_available
from famex.cli import main
from famex.io.reaction import load_structure_or_smiles
from tests.constants import DEFAULT_FMAX, LOOSE_FMAX, QUICK_STEPS
from tests.helpers import (
    StandardTestAssertions,
    probe_initial_energy,
    requires_backend,
)

COMPREHENSIVE_STEPS = 50

CLI_RUNNER = CliRunner()


def _write_xyz(tmp_path, atoms, name: str = "test.xyz"):
    path = tmp_path / name
    atoms.copy().write(str(path))
    return path


def _invoke(*args: str):
    return CLI_RUNNER.invoke(main, list(args))


def _invoke_minima_mock(xyz_path, *extra: str, strategy: str = "local"):
    return _invoke("minima", "--strategy", strategy, str(xyz_path), "--backend", "mock", *extra)


def _assert_xyz_frames(out_path, n_atoms: int, *, n_frames: int | None = None) -> list:
    assert out_path.exists(), f"Expected output {out_path}"
    frames = read(str(out_path), index=":")
    assert isinstance(frames, list)
    assert len(frames) == n_frames if n_frames is not None else len(frames) >= 1
    assert all(len(f) == n_atoms and np.all(np.isfinite(f.positions)) for f in frames)
    return frames


@pytest.mark.integration
class TestCLIMockBackend:
    @pytest.mark.parametrize("custom_output", [False, True])
    def test_opt_local_runs_with_mock_backend(self, tmp_path, water_molecule, custom_output):
        xyz_path = _write_xyz(tmp_path, water_molecule)
        out_path = tmp_path / "custom.xyz" if custom_output else xyz_path.with_suffix(".minima.xyz")
        extra = ["--local-optimizer", "lbfgs", "--steps", str(QUICK_STEPS), "--allow-unconverged"]
        if custom_output:
            extra.extend(["--output", str(out_path)])

        result = _invoke_minima_mock(xyz_path, *extra)
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert out_path.exists(), f"Output file not created: {out_path}"
        out_atoms = read(str(out_path))
        assert list(out_atoms.get_chemical_symbols()) == list(water_molecule.get_chemical_symbols())
        assert np.all(np.isfinite(out_atoms.get_positions()))
        assert not np.allclose(out_atoms.get_positions(), water_molecule.get_positions())

    def test_opt_twoended_runs_with_mock_backend(self, tmp_path, water_molecule):
        product = water_molecule.copy()
        product.positions[1, 0] += 0.1
        r_path = _write_xyz(tmp_path, water_molecule, "r.xyz")
        p_path = _write_xyz(tmp_path, product, "p.xyz")

        result = _invoke_minima_mock(
            r_path,
            "--product",
            str(p_path),
            "--npoints",
            "5",
            "--steps",
            str(QUICK_STEPS),
            "--allow-unconverged",
            strategy="interpolate",
        )
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        _assert_xyz_frames(
            r_path.with_suffix(".minima.interpolate.xyz"), len(water_molecule), n_frames=5
        )

    def test_minima_dry_run(self, tmp_path, water_molecule):
        xyz_path = _write_xyz(tmp_path, water_molecule)
        result = _invoke_minima_mock(xyz_path, "--dry-run")
        assert result.exit_code == 0
        assert "Dry-run analysis" in result.output
        assert "Target: minima" in result.output

    def test_minima_with_frequencies(self, tmp_path, water_molecule):
        xyz_path = _write_xyz(tmp_path, water_molecule)
        result = _invoke_minima_mock(
            xyz_path, "--steps", "2", "--freq", "--temperature", "300", "--allow-unconverged"
        )
        assert result.exit_code == 0
        out_path = xyz_path.with_suffix(".minima.json")
        assert out_path.exists()
        freq = json.loads(out_path.read_text(encoding="utf-8"))["frequency_analysis"]
        assert len(freq["frequencies"]) == 3
        assert all(np.isfinite(freq["frequencies"]))
        assert freq["zero_point_energy"] > 0.0
        assert freq["thermodynamic_properties"]["temperature"] == pytest.approx(300.0)

    def test_minima_history_writes_step_file(self, tmp_path, water_molecule):
        atoms = water_molecule.copy()
        atoms.positions[1, 0] += 0.4
        xyz_path = _write_xyz(tmp_path, atoms)
        base_args = ("--local-optimizer", "lbfgs", "--steps", "2", "--fmax", "1e-8")

        # Non-converged run exits 1 by default while still saving geometry and history.
        result = _invoke_minima_mock(xyz_path, *base_args, "--history")
        assert result.exit_code == 1, result.output
        assert "did not reach force convergence" in result.output.lower()
        assert "error: 1" not in result.output.lower()
        assert xyz_path.with_suffix(".minima.xyz").exists()
        history_path = tmp_path / "test.minima_trajectory.xyz"
        assert history_path.exists()
        assert len(read(history_path, index=":")) > 1
        assert "step=" in history_path.read_text().splitlines()[1]

        # --allow-unconverged opts into exit code 0 when non-converged.
        ok_result = _invoke_minima_mock(xyz_path, *base_args, "--allow-unconverged")
        assert ok_result.exit_code == 0, ok_result.output

    @pytest.mark.parametrize("strategy", ["local", "interpolate"])
    def test_ts_commands_reject_mock_backend(self, tmp_path, water_molecule, strategy):
        r_path = _write_xyz(tmp_path, water_molecule, "r.xyz")
        args = ["ts", "--strategy", strategy, str(r_path), "--backend", "mock"]
        if strategy == "interpolate":
            p = water_molecule.copy()
            p.positions[1, 0] += 0.3
            args.extend(["--product", str(_write_xyz(tmp_path, p, "p.xyz")), "--npoints", "5"])
        else:
            args.extend(["--steps", "2"])

        result = _invoke(*args)
        assert result.exit_code != 0
        assert "mock" in result.output.lower()
        assert "not supported" in result.output.lower()

    @pytest.mark.parametrize(
        ("strategy", "extra_args"),
        [("neb", ["--steps", "2"]), ("cineb", ["--steps", "2"]), ("interpolate", [])],
    )
    def test_path_twoended_strategies(self, tmp_path, water_molecule, strategy, extra_args):
        product = water_molecule.copy()
        product.positions[2] += (0.5, 0, 0)
        r_path = _write_xyz(tmp_path, water_molecule, "r.xyz")
        p_path = _write_xyz(tmp_path, product, "p.xyz")

        result = _invoke(
            "path",
            "--strategy",
            strategy,
            str(r_path),
            str(p_path),
            "--backend",
            "mock",
            "--npoints",
            "5",
            "--allow-unconverged",
            *extra_args,
        )
        assert result.exit_code == 0
        _assert_xyz_frames(
            r_path.with_suffix(f".path.{strategy}.xyz"), len(water_molecule), n_frames=5
        )

    def test_path_irc_command(self, tmp_path, water_dissociation_ts_guess):
        ts_path = _write_xyz(tmp_path, water_dissociation_ts_guess, "ts.xyz")
        result = _invoke(
            "path",
            "--strategy",
            "irc",
            str(ts_path),
            "--backend",
            "mock",
            "--steps",
            "5",
            "--direction",
            "forward",
            "--allow-unconverged",
        )
        assert result.exit_code == 0, result.output
        frames = _assert_xyz_frames(
            ts_path.with_suffix(".path.irc.xyz"), len(water_dissociation_ts_guess)
        )
        assert len(frames) > 1

    @pytest.mark.parametrize(
        ("verbose_flags", "expected_level"),
        [
            ([], logging.WARNING),  # default quiet
            (["-v"], logging.INFO),
            (["-vv"], logging.DEBUG),
            (["-vvv"], logging.DEBUG),  # clamped
        ],
    )
    def test_verbose_options(
        self, tmp_path, water_molecule, clear_famex_logger, verbose_flags, expected_level
    ):
        xyz_path = _write_xyz(tmp_path, water_molecule)
        result = _invoke_minima_mock(
            xyz_path, "--steps", "1", "--allow-unconverged", *verbose_flags
        )
        assert result.exit_code == 0, result.output
        assert clear_famex_logger.level == expected_level

    def test_verbose_help_text(self):
        help_result = _invoke("minima", "--help")
        assert help_result.exit_code == 0
        assert "default quiet" in help_result.output

    def test_constraints_and_optimizer_kwargs(self, tmp_path, water_molecule):
        xyz_path = _write_xyz(tmp_path, water_molecule)
        result = _invoke_minima_mock(
            xyz_path, "--steps", "2", "--constraints", "fix 0", "--allow-unconverged"
        )
        assert result.exit_code == 0
        out_atoms = read(str(xyz_path.with_suffix(".minima.xyz")))
        np.testing.assert_allclose(out_atoms.positions[0], water_molecule.positions[0], atol=1e-12)
        assert not np.allclose(out_atoms.positions[1:], water_molecule.positions[1:], atol=1e-6)

        result_kw = _invoke_minima_mock(
            xyz_path, "--steps", "1", "--optimizer-kw", "maxstep=0.005", "--allow-unconverged"
        )
        assert result_kw.exit_code == 0, result_kw.output
        out_kw = read(str(xyz_path.with_suffix(".minima.xyz")))
        disp = np.linalg.norm(out_kw.get_positions() - water_molecule.get_positions(), axis=1)
        assert len(out_kw) == len(water_molecule)
        assert float(np.max(disp)) <= 0.005 + 1e-6

    @pytest.mark.parametrize(
        ("strategy", "expected_fragments"),
        [
            ("interpolate", ["--product is required"]),
            ("invalid_strategy", ["invalid value for '--strategy'", "is not one of"]),
        ],
    )
    def test_cli_usage_errors(self, tmp_path, water_molecule, strategy, expected_fragments):
        xyz_path = _write_xyz(tmp_path, water_molecule)
        result = _invoke_minima_mock(xyz_path, strategy=strategy)
        assert result.exit_code == 2
        lower = result.output.lower()
        assert all(frag in lower for frag in expected_fragments)


class TestBackendMinimaIntegration:
    @pytest.mark.slow
    @pytest.mark.integration
    def test_h2_minima_across_backends(self, h2_molecule):
        real_backends = get_available_backends(include_mock=False)
        if not real_backends:
            pytest.skip("No real MLIP/QM backend installed in this environment")

        for backend in real_backends:
            atoms = h2_molecule.copy()
            model_name = (
                "b3lyp/def2-svp"
                if backend == "pyscf" and not famex.deps.has("pyscf_dispersion")
                else None
            )
            explorer = famex.Explorer(
                atoms=atoms,
                backend=backend,
                model_name=model_name,
                target="minima",
                strategy="local",
            )
            initial_energy = probe_initial_energy(explorer, atoms)
            result = explorer.run(
                local_optimizer_name="BFGS",
                fmax=DEFAULT_FMAX,
                steps=COMPREHENSIVE_STEPS,
            )
            StandardTestAssertions.assert_optimization_result(
                result, expect_converged=True, min_steps=1, initial_energy=initial_energy
            )
            StandardTestAssertions.assert_reasonable_geometry(result["optimized_atoms"])

            bond = result["optimized_atoms"].get_distance(0, 1)
            assert 0.6 < bond < 1.0, f"{backend}: H-H distance out of range: {bond:.3f} Å"

    @pytest.mark.slow
    @pytest.mark.integration
    def test_minima_smiles_when_mlip_present(self, tmp_path) -> None:
        if is_backend_available("uma"):
            backend = "uma"
        elif is_backend_available("pet"):
            backend = "pet"
        else:
            pytest.skip("neither UMA nor PET is installed")

        out = tmp_path / "water.xyz"
        result = CLI_RUNNER.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                "O",
                "--output",
                str(out),
                "--backend",
                backend,
                "--device",
                "cpu",
                "--fmax",
                str(DEFAULT_FMAX),
                "--steps",
                "100",
            ],
        )
        assert result.exit_code == 0, result.output
        loaded = load_structure_or_smiles(str(out))
        assert len(loaded) == 3
        oh = float(np.linalg.norm(loaded.positions[0] - loaded.positions[1]))
        assert 0.85 < oh < 1.15


class TestBackendTransitionStateIntegration:
    @pytest.mark.slow
    @pytest.mark.integration
    @requires_backend("uma")
    def test_water_ts_smoke(self, water_dissociation_ts_guess):
        atoms = water_dissociation_ts_guess.copy()
        explorer = famex.Explorer(atoms=atoms, backend="uma", target="ts", strategy="local")
        result = explorer.run(
            fmax=LOOSE_FMAX, steps=COMPREHENSIVE_STEPS, calculate_frequencies=True
        )
        StandardTestAssertions.assert_optimization_result(
            result, expect_converged=True, min_steps=1
        )
        ts_atoms = result["optimized_atoms"]
        StandardTestAssertions.assert_reasonable_geometry(ts_atoms)
        assert float(np.max(np.linalg.norm(ts_atoms.get_forces(), axis=1))) < LOOSE_FMAX
        assert result["frequency_analysis"]["ts_analysis"]["n_imaginary_frequencies"] == 1

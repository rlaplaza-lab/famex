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
from tests.constants import COMPREHENSIVE_STEPS, DEFAULT_FMAX, LOOSE_FMAX, QUICK_STEPS
from tests.helpers import (
    StandardTestAssertions,
    requires_backend,
)

CLI_RUNNER = CliRunner()


@pytest.mark.integration
class TestCLIMockBackend:
    @pytest.mark.parametrize("custom_output", [False, True])
    def test_opt_local_runs_with_mock_backend(self, tmp_path, water_molecule, custom_output):
        xyz_path = tmp_path / "test.xyz"
        water_molecule.copy().write(str(xyz_path))
        args = [
            "minima",
            "--strategy",
            "local",
            str(xyz_path),
            "--backend",
            "mock",
            "--local-optimizer",
            "lbfgs",
            "--steps",
            str(QUICK_STEPS),
            "--allow-unconverged",
        ]
        out_path = tmp_path / "custom.xyz" if custom_output else xyz_path.with_suffix(".minima.xyz")
        if custom_output:
            args.extend(["--output", str(out_path)])

        result = CLI_RUNNER.invoke(main, args)
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert out_path.exists(), f"Output file not created: {out_path}"
        out_atoms = read(str(out_path))
        assert list(out_atoms.get_chemical_symbols()) == list(water_molecule.get_chemical_symbols())
        assert np.all(np.isfinite(out_atoms.get_positions()))
        assert not np.allclose(out_atoms.get_positions(), water_molecule.get_positions())

    def test_opt_twoended_runs_with_mock_backend(self, tmp_path, water_molecule):
        reactant = water_molecule.copy()
        product = water_molecule.copy()
        pos = product.get_positions()
        pos[1, 0] += 0.1
        product.set_positions(pos)

        reactant_path, product_path = tmp_path / "r.xyz", tmp_path / "p.xyz"
        reactant.write(str(reactant_path))
        product.write(str(product_path))

        result = CLI_RUNNER.invoke(
            main,
            [
                "minima",
                "--strategy",
                "interpolate",
                str(reactant_path),
                "--product",
                str(product_path),
                "--backend",
                "mock",
                "--npoints",
                "5",
                "--steps",
                str(QUICK_STEPS),
                "--allow-unconverged",
            ],
        )
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        out_path = reactant_path.with_suffix(".minima.interpolate.xyz")
        assert out_path.exists(), f"Output file not created: {out_path}"
        frames = read(str(out_path), index=":")
        assert isinstance(frames, list) and len(frames) == 5
        assert all(
            len(f) == len(water_molecule) and np.all(np.isfinite(f.positions)) for f in frames
        )

    def test_minima_dry_run(self, tmp_path, water_molecule):
        xyz_path = tmp_path / "test.xyz"
        water_molecule.copy().write(str(xyz_path))
        result = CLI_RUNNER.invoke(
            main,
            ["minima", "--strategy", "local", str(xyz_path), "--backend", "mock", "--dry-run"],
        )
        assert result.exit_code == 0
        assert "Dry-run analysis" in result.output and "Target: minima" in result.output

    def test_minima_with_frequencies(self, tmp_path, water_molecule):
        xyz_path = tmp_path / "test.xyz"
        water_molecule.copy().write(str(xyz_path))
        result = CLI_RUNNER.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                str(xyz_path),
                "--backend",
                "mock",
                "--steps",
                "2",
                "--freq",
                "--temperature",
                "300",
                "--allow-unconverged",
            ],
        )
        assert result.exit_code == 0
        out_path = xyz_path.with_suffix(".minima.json")
        assert out_path.exists()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        freq = data["frequency_analysis"]
        assert len(freq["frequencies"]) == 3
        assert all(np.isfinite(freq["frequencies"]))
        assert freq["zero_point_energy"] > 0.0
        assert freq["thermodynamic_properties"]["temperature"] == pytest.approx(300.0)

    def test_minima_history_writes_step_file(self, tmp_path, water_molecule):
        runner = CLI_RUNNER
        xyz_path = tmp_path / "test.xyz"
        atoms = water_molecule.copy()
        positions = atoms.get_positions()
        positions[1, 0] += 0.4
        atoms.set_positions(positions)
        atoms.write(str(xyz_path))

        result = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                str(xyz_path),
                "--backend",
                "mock",
                "--local-optimizer",
                "lbfgs",
                "--steps",
                "2",
                "--fmax",
                "1e-8",
                "--history",
            ],
        )

        # Non-converged run exits 1 by default while still saving geometry and history.
        assert result.exit_code == 1, result.output
        assert "did not reach force convergence" in result.output.lower()
        assert "error: 1" not in result.output.lower()
        default_path = xyz_path.with_suffix(".minima.xyz")
        history_path = tmp_path / "test.minima_trajectory.xyz"
        assert default_path.exists()
        assert history_path.exists()
        frames = read(history_path, index=":")
        assert len(frames) > 1
        comment = history_path.read_text().splitlines()[1]
        assert "step=" in comment

        # --allow-unconverged opts into exit code 0 when non-converged.
        ok_result = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                str(xyz_path),
                "--backend",
                "mock",
                "--local-optimizer",
                "lbfgs",
                "--steps",
                "2",
                "--fmax",
                "1e-8",
                "--allow-unconverged",
            ],
        )
        assert ok_result.exit_code == 0, ok_result.output

    @pytest.mark.parametrize("strategy", ["local", "interpolate"])
    def test_ts_commands_reject_mock_backend(self, tmp_path, water_molecule, strategy):
        r_path = tmp_path / "r.xyz"
        water_molecule.copy().write(str(r_path))
        args = ["ts", "--strategy", strategy, str(r_path), "--backend", "mock"]
        if strategy == "interpolate":
            p = water_molecule.copy()
            p.positions[1, 0] += 0.3
            p_path = tmp_path / "p.xyz"
            p.write(str(p_path))
            args.extend(["--product", str(p_path), "--npoints", "5"])
        else:
            args.extend(["--steps", "2"])

        result = CLI_RUNNER.invoke(main, args)
        assert result.exit_code != 0
        assert "mock" in result.output.lower() and "not supported" in result.output.lower()

    @pytest.mark.parametrize(
        ("strategy", "extra_args"),
        [
            ("neb", ["--steps", "2"]),
            ("cineb", ["--steps", "2"]),
            ("interpolate", []),
        ],
    )
    def test_path_twoended_strategies(self, tmp_path, water_molecule, strategy, extra_args):
        runner = CLI_RUNNER
        reactant = water_molecule.copy()
        product = water_molecule.copy()
        pos = product.get_positions()
        pos[2] += (0.5, 0, 0)
        product.set_positions(pos)

        reactant_path = tmp_path / "r.xyz"
        product_path = tmp_path / "p.xyz"
        reactant.write(str(reactant_path))
        product.write(str(product_path))

        result = runner.invoke(
            main,
            [
                "path",
                "--strategy",
                strategy,
                str(reactant_path),
                str(product_path),
                "--backend",
                "mock",
                "--npoints",
                "5",
                "--allow-unconverged",
                *extra_args,
            ],
        )

        assert result.exit_code == 0
        out_path = reactant_path.with_suffix(f".path.{strategy}.xyz")
        assert out_path.exists(), f"Expected path output {out_path}"
        frames = read(str(out_path), index=":")
        assert isinstance(frames, list) and len(frames) == 5
        assert all(
            len(f) == len(water_molecule) and np.all(np.isfinite(f.positions)) for f in frames
        )

    def test_path_irc_command(self, tmp_path, water_dissociation_ts_guess):
        runner = CLI_RUNNER
        ts = water_dissociation_ts_guess.copy()
        ts_path = tmp_path / "ts.xyz"
        ts.write(str(ts_path))

        result = runner.invoke(
            main,
            [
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
            ],
        )

        assert result.exit_code == 0, result.output
        out_path = ts_path.with_suffix(".path.irc.xyz")
        assert out_path.exists(), f"Expected IRC output {out_path}"
        frames = read(str(out_path), index=":")
        assert isinstance(frames, list) and len(frames) >= 1
        assert all(
            len(f) == len(water_dissociation_ts_guess) and np.all(np.isfinite(f.positions))
            for f in frames
        )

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
        runner = CLI_RUNNER
        xyz_path = tmp_path / "test.xyz"
        water_molecule.copy().write(str(xyz_path))

        result = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                str(xyz_path),
                "--backend",
                "mock",
                "--steps",
                "1",
                "--allow-unconverged",
                *verbose_flags,
            ],
        )

        assert result.exit_code == 0, result.output
        assert clear_famex_logger.level == expected_level

    def test_verbose_help_text(self):
        help_result = CLI_RUNNER.invoke(main, ["minima", "--help"])
        assert help_result.exit_code == 0
        assert "default quiet" in help_result.output
        assert "-v=quiet" not in help_result.output

    def test_constraints_option(self, tmp_path, water_molecule):
        runner = CLI_RUNNER
        xyz_path = tmp_path / "test.xyz"
        atoms = water_molecule.copy()
        atoms.write(str(xyz_path))

        result = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                str(xyz_path),
                "--backend",
                "mock",
                "--steps",
                "2",
                "--constraints",
                "fix 0",
                "--allow-unconverged",
            ],
        )

        assert result.exit_code == 0
        out_atoms = read(str(xyz_path.with_suffix(".minima.xyz")))
        np.testing.assert_allclose(out_atoms.positions[0], water_molecule.positions[0], atol=1e-12)
        assert not np.allclose(out_atoms.positions[1:], water_molecule.positions[1:], atol=1e-6)

    def test_optimizer_kwargs(self, tmp_path, water_molecule):
        xyz_path = tmp_path / "test.xyz"
        water_molecule.copy().write(str(xyz_path))

        result = CLI_RUNNER.invoke(
            main,
            [
                "minima",
                "--strategy",
                "local",
                str(xyz_path),
                "--backend",
                "mock",
                "--steps",
                "1",
                "--optimizer-kw",
                "maxstep=0.005",
                "--allow-unconverged",
            ],
        )
        assert result.exit_code == 0, result.output
        out_atoms = read(str(xyz_path.with_suffix(".minima.xyz")))
        disp = np.linalg.norm(out_atoms.get_positions() - water_molecule.get_positions(), axis=1)
        assert len(out_atoms) == len(water_molecule) and float(np.max(disp)) <= 0.005 + 1e-6

    def test_missing_product_error(self, tmp_path, water_molecule):
        runner = CLI_RUNNER
        xyz_path = tmp_path / "test.xyz"
        atoms = water_molecule.copy()
        atoms.write(str(xyz_path))

        result = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "interpolate",
                str(xyz_path),
                "--backend",
                "mock",
            ],
        )

        assert result.exit_code == 2
        assert "--product is required" in result.output

    def test_invalid_strategy_error(self, tmp_path, water_molecule):
        runner = CLI_RUNNER
        xyz_path = tmp_path / "test.xyz"
        atoms = water_molecule.copy()
        atoms.write(str(xyz_path))

        result = runner.invoke(
            main,
            [
                "minima",
                "--strategy",
                "invalid_strategy",
                str(xyz_path),
                "--backend",
                "mock",
            ],
        )

        assert result.exit_code == 2
        lower_output = result.output.lower()
        assert "invalid value for '--strategy'" in lower_output
        assert "is not one of" in lower_output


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
            result = explorer.run(
                local_optimizer_name="BFGS",
                fmax=DEFAULT_FMAX,
                steps=COMPREHENSIVE_STEPS,
            )
            StandardTestAssertions.assert_optimization_result(result)
            StandardTestAssertions.assert_reasonable_geometry(result["optimized_atoms"], backend)

            bond = result["optimized_atoms"].get_distance(0, 1)
            assert 0.6 < bond < 1.0, f"{backend}: H-H distance out of range: {bond:.3f} Å"

    @pytest.mark.slow
    @pytest.mark.integration
    def test_minima_smiles_when_mlip_present(self, tmp_path) -> None:
        pytest.importorskip("pysmiles")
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
        result = explorer.run(fmax=LOOSE_FMAX, steps=COMPREHENSIVE_STEPS)
        StandardTestAssertions.assert_optimization_result(result)
        StandardTestAssertions.assert_reasonable_geometry(result["optimized_atoms"], "uma")

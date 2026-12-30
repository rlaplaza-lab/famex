"""Boundary path-traversal security tests across CLI, Explorer, and potentials."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from famex import Explorer
from famex.cli.cli import main
from famex.cli.cli_helpers import save_results_json
from famex.core.file_io import write_atoms_safely
from famex.io.modes import write_vibrational_modes
from famex.potentials.aimnet2_potential import AIMNet2Potential
from famex.potentials.pet_potential import PETPotential
from famex.utils.path_security import PathSecurityError

EVIL_TRAVERSAL_PATHS = [
    "../../../etc/passwd",
    "..\\..\\windows\\system32\\evil",
    "../malicious.xyz",
    "subdir/../../etc/passwd",
]

NULL_BYTE_PATHS = [
    "output\x00.xyz",
    "model\x00.jpt",
    "file\x00name.txt",
]

SAFE_OUTPUT_PATHS = [
    "output.xyz",
    "subdir/output.xyz",
    "path/to/output.xyz",
]


class TestOutputBoundaryTraversal:
    @pytest.mark.parametrize("bad_path", [*EVIL_TRAVERSAL_PATHS, *NULL_BYTE_PATHS])
    def test_output_writers_reject_traversal_and_null_bytes(
        self, h2_equilibrium_molecule, bad_path: str
    ) -> None:
        exp_min = Explorer(h2_equilibrium_molecule, backend="mock", target="minima", symmetry=False)
        exp_path = Explorer(
            h2_equilibrium_molecule,
            backend="mock",
            target="path",
            strategy="neb",
            symmetry=False,
        )

        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            write_atoms_safely(h2_equilibrium_molecule, bad_path)
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            save_results_json({"converged": True}, bad_path)
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            exp_min.save_structure(h2_equilibrium_molecule, bad_path)
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            exp_path.save_trajectory([h2_equilibrium_molecule, h2_equilibrium_molecule], bad_path)
        freq_res = {
            "frequencies": [500.0],
            "normal_modes": [[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
        }
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            write_vibrational_modes(h2_equilibrium_molecule, freq_res, bad_path, nframes=3)
        with pytest.raises(PathSecurityError, match="Invalid filename_prefix"):
            write_vibrational_modes(
                h2_equilibrium_molecule, freq_res, "modes_out", filename_prefix=bad_path, nframes=3
            )

    @pytest.mark.parametrize("safe_path", SAFE_OUTPUT_PATHS)
    def test_output_writers_allow_safe_paths(
        self, tmp_path: Path, h2_equilibrium_molecule, safe_path: str
    ) -> None:
        exp_min = Explorer(h2_equilibrium_molecule, backend="mock", target="minima", symmetry=False)
        exp_path = Explorer(
            h2_equilibrium_molecule,
            backend="mock",
            target="path",
            strategy="neb",
            symmetry=False,
        )

        direct_target = tmp_path / "direct" / safe_path
        write_atoms_safely(h2_equilibrium_molecule, direct_target)
        assert direct_target.is_file()

        struct_target = tmp_path / "struct" / safe_path
        exp_min.save_structure(h2_equilibrium_molecule, struct_target)
        assert struct_target.is_file()

        traj_target = tmp_path / "traj" / safe_path
        exp_path.save_trajectory([h2_equilibrium_molecule, h2_equilibrium_molecule], traj_target)
        assert traj_target.is_file()

    def test_save_results_json_rejects_symlink_target(self, tmp_path: Path) -> None:
        target = tmp_path / "real.json"
        target.write_text("original", encoding="utf-8")
        link = tmp_path / "results.json"
        link.symlink_to(target)

        with pytest.raises(PathSecurityError, match="symlink"):
            save_results_json({"converged": True}, tmp_path / "results.xyz")
        assert target.read_text(encoding="utf-8") == "original"

    def test_cli_output_option_rejects_traversal_early_on_dry_run(
        self, tmp_path: Path, h2_equilibrium_molecule
    ) -> None:
        xyz_path = tmp_path / "mol.xyz"
        h2_equilibrium_molecule.write(str(xyz_path))

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "minima",
                str(xyz_path),
                "--backend",
                "mock",
                "--dry-run",
                "--output",
                "../escape.xyz",
            ],
        )

        assert result.exit_code != 0
        assert "unsafe output path" in result.output.lower()


class TestModelBoundaryTraversal:
    @pytest.mark.parametrize("evil_name", EVIL_TRAVERSAL_PATHS)
    def test_potential_model_paths_reject_traversal(self, evil_name: str) -> None:
        with pytest.raises(PathSecurityError, match="Unsafe model path"):
            AIMNet2Potential(model_path=evil_name, device="cpu")
        with pytest.raises(PathSecurityError, match="Unsafe model path"):
            PETPotential(model_path=evil_name, device="cpu")
        with pytest.raises(PathSecurityError, match="Unsafe model (?:path|name)"):
            PETPotential(model_name=evil_name, device="cpu")

    def test_cli_model_path_rejects_traversal_and_symlinks(self, tmp_path: Path) -> None:
        xyz_path = tmp_path / "mol.xyz"
        xyz_path.write_text("1\n\nH 0 0 0\n", encoding="utf-8")

        res = CliRunner().invoke(
            main,
            [
                "minima",
                str(xyz_path),
                "--backend",
                "aimnet2",
                "--model-path",
                "../escape.pt",
                "--dry-run",
            ],
        )
        assert res.exit_code != 0
        assert "unsafe model path" in res.output.lower()

        real_ckpt = tmp_path / "real.pt"
        real_ckpt.write_bytes(b"stub")
        link_ckpt = tmp_path / "link.pt"
        link_ckpt.symlink_to(real_ckpt)
        with pytest.raises(PathSecurityError, match="Symlink model path"):
            AIMNet2Potential(model_path=str(link_ckpt), device="cpu")

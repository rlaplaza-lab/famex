"""Boundary path-traversal security tests across CLI, Explorer, ModelCache, and potentials."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from famex import Explorer
from famex.backends.cache import ModelCache
from famex.cli.cache_commands import cache
from famex.cli.cli import main
from famex.cli.cli_helpers import save_results_json
from famex.core.file_io import write_atoms_safely
from famex.potentials.aimnet2_potential import get_model_path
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

CACHE_UNSAFE_MODEL_NAMES = [
    "../../../etc/evil_model",
    "model\x00../../etc/passwd",
    "..\\..\\windows\\system32\\evil",
    "C:\\windows\\evil",
    "\\\\?\\C:\\evil",
    "~/malicious",
    "$HOME/malicious",
    "model~backup",
    "model$backup",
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


class TestModelAndCacheBoundaryTraversal:
    @pytest.mark.parametrize("evil_name", EVIL_TRAVERSAL_PATHS)
    def test_aimnet2_get_model_path_rejects_traversal(self, evil_name: str) -> None:
        with pytest.raises(PathSecurityError):
            get_model_path(evil_name)

    @pytest.mark.parametrize("evil_name", CACHE_UNSAFE_MODEL_NAMES)
    def test_model_cache_confines_unsafe_model_names_within_cache_dir(
        self, tmp_path: Path, evil_name: str
    ) -> None:
        model_cache = ModelCache(cache_dir=str(tmp_path))
        cached_path = model_cache.cache_model(evil_name, "https://example.com/model", b"payload")
        assert cached_path.parent == tmp_path
        assert "\x00" not in str(cached_path)
        assert "~" not in cached_path.name
        assert "$" not in cached_path.name

    def test_cache_verify_rejects_metadata_path_traversal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outside_file = tmp_path / "outside.jpt"
        payload = b"outside-secret"
        outside_file.write_bytes(payload)
        checksum = hashlib.sha256(payload).hexdigest()

        cache_dir = tmp_path / "cache"
        model_cache = ModelCache(str(cache_dir))
        model_cache.metadata_file.write_text(
            json.dumps(
                {
                    "evil_hash": {
                        "model_name": "evil_model",
                        "filename": "../outside.jpt",
                        "checksum": checksum,
                        "size": len(payload),
                    }
                }
            ),
            encoding="utf-8",
        )
        model_cache.metadata = model_cache._load_metadata()
        monkeypatch.setattr("famex.cli.cache_commands.get_model_cache", lambda: model_cache)

        runner = CliRunner()
        result = runner.invoke(cache, ["verify"])

        assert result.exit_code == 1
        assert "evil_model" in result.output
        assert "unsafe" in result.output.lower()
        assert "Verified: 0, Corrupted: 1" in result.output

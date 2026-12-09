from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from famex.backends.cache import ModelCache
from famex.cli.cache_commands import cache
from famex.cli.cli import main
from famex.cli.cli_helpers import save_results_json
from famex.core.file_io import write_atoms_safely
from famex.utils.path_security import PathSecurityError
from tests.security.test_utils import EVIL_PATHS, NULL_BYTE_PATHS, SAFE_PATHS


class TestCLIPathTraversal:
    @pytest.mark.parametrize("evil_path", EVIL_PATHS[:4])
    def test_write_atoms_safely_rejects_traversal(self, test_atoms, evil_path):
        with pytest.raises(ValueError, match="Unsafe output path"):
            write_atoms_safely(test_atoms, evil_path)

    @pytest.mark.parametrize("safe_path", SAFE_PATHS[:3])
    def test_write_atoms_safely_allows_safe_paths(self, test_atoms, safe_path):
        with tempfile.TemporaryDirectory() as tmpdir:
            full_path = str(Path(tmpdir) / safe_path)
            Path(full_path).parent.mkdir(parents=True, exist_ok=True)
            write_atoms_safely(test_atoms, full_path)
            assert Path(full_path).exists()
            Path(full_path).unlink()

    @pytest.mark.parametrize("null_byte_path", NULL_BYTE_PATHS)
    def test_write_atoms_safely_rejects_null_bytes(self, test_atoms, null_byte_path):
        with pytest.raises(ValueError, match="Unsafe output path"):
            write_atoms_safely(test_atoms, null_byte_path)

    @pytest.mark.parametrize("evil_path", EVIL_PATHS[:4])
    def test_save_results_json_rejects_traversal(self, evil_path):
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            save_results_json({"converged": True}, evil_path)

    @pytest.mark.parametrize("null_byte_path", NULL_BYTE_PATHS)
    def test_save_results_json_rejects_null_bytes(self, null_byte_path):
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            save_results_json({"converged": True}, null_byte_path)

    def test_save_results_json_rejects_symlink_target(self, tmp_path):
        target = tmp_path / "real.json"
        target.write_text("original", encoding="utf-8")
        link = tmp_path / "results.json"
        link.symlink_to(target)

        with pytest.raises(PathSecurityError, match="symlink"):
            save_results_json({"converged": True}, tmp_path / "results.xyz")
        assert target.read_text(encoding="utf-8") == "original"

    def test_cli_output_option_rejects_traversal_early_on_dry_run(self, tmp_path, test_atoms):
        xyz_path = tmp_path / "mol.xyz"
        test_atoms.write(str(xyz_path))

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

    def test_cache_verify_rejects_metadata_path_traversal(self, tmp_path, monkeypatch):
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

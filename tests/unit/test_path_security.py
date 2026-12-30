"""Tests for path security utilities."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from famex.utils.path_security import (
    PathSecurityError,
    _current_process_umask,
    atomic_temp_path,
    atomic_write_bytes,
    atomic_write_text,
    has_unsafe_components,
    safe_is_file,
    validate_filename_token,
    validate_optional_model_path,
    validate_output_path,
    validate_safe_path,
)


class TestHasUnsafeComponents:
    @pytest.mark.parametrize(
        "unsafe_path",
        [
            "../etc/passwd",
            "subdir/../../secret",
            "file\x00name.txt",
            "file%2e%2e/etc",
            "dir%2ffile.txt",
            "dir%5cfile.txt",
            "file%00.txt",
            "model$PATH.jpt",
            "out_${USER}.xyz",
            "file$(id).xyz",
            "~/secret.xyz",
        ],
    )
    def test_detects_unsafe_components(self, unsafe_path: str):
        assert has_unsafe_components(unsafe_path) is True

    @pytest.mark.parametrize("safe_path", ["file.txt", "dir/sub/file.xyz", "molecule~backup.xyz"])
    def test_allows_safe_paths(self, safe_path: str):
        assert has_unsafe_components(safe_path) is False


class TestValidateSafePath:
    def test_valid_relative_and_nested_resolution(self, tmp_path: Path):
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        test_file = subdir / "test.txt"
        test_file.write_text("test")

        result = validate_safe_path("subdir/test.txt", base_dir=tmp_path)
        assert result == test_file.resolve() and result.exists()

    def test_rejects_null_bytes_and_invalid_types(self, tmp_path: Path):
        with pytest.raises(PathSecurityError, match="null bytes"):
            validate_safe_path("file\x00name.txt")
        with pytest.raises(PathSecurityError, match="Invalid path"):
            validate_safe_path(None)  # type: ignore[arg-type]

        # Invalid base_dir values raise PathSecurityError.
        with pytest.raises(PathSecurityError, match="Invalid base directory"):
            validate_safe_path("test.txt", base_dir=123)  # type: ignore[arg-type]
        with pytest.raises(PathSecurityError, match="null bytes"):
            validate_safe_path("test.txt", base_dir=f"{tmp_path}\x00bad")
        with pytest.raises(PathSecurityError, match="cannot be empty"):
            validate_safe_path("test.txt", base_dir="   ")

    def test_rejects_absolute_paths_by_default_and_allows_when_requested(self, tmp_path: Path):
        abs_path = tmp_path / "test.txt"
        abs_path.write_text("test")

        with pytest.raises(PathSecurityError, match="Absolute paths not allowed"):
            validate_safe_path(str(abs_path))

        result = validate_safe_path(str(abs_path), allow_absolute=True)
        assert result == abs_path.resolve()

    def test_path_traversal_and_absolute_within_base_dir(self, tmp_path: Path):
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        allowed = base_dir / "allowed.txt"
        allowed.write_text("test")

        assert validate_safe_path("allowed.txt", base_dir=base_dir) == allowed.resolve()
        assert validate_safe_path(str(allowed), base_dir=base_dir) == allowed.resolve()

        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path("../allowed.txt", base_dir=base_dir)

        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("test")
        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path(str(outside_file), base_dir=base_dir)

    def test_symlink_escape_and_must_exist(self, tmp_path: Path):
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("secret")
        link = base_dir / "evil_link"
        link.symlink_to(outside)

        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path(link, base_dir=base_dir, must_exist=False)

        with pytest.raises(PathSecurityError, match="does not exist"):
            validate_safe_path("nonexistent.txt", base_dir=tmp_path, must_exist=True)

        assert (
            validate_safe_path("nonexistent.txt", base_dir=tmp_path, must_exist=False)
            == (tmp_path / "nonexistent.txt").resolve()
        )


class TestSafeIsFile:
    def test_safe_is_file(self, tmp_path: Path):
        regular = tmp_path / "mol.xyz"
        regular.write_text("0\n\n", encoding="utf-8")
        assert safe_is_file(regular) is True
        assert safe_is_file(tmp_path) is False
        assert safe_is_file(tmp_path / "missing.xyz") is False
        assert safe_is_file("bad\x00path") is False
        assert safe_is_file("a" * 5000) is False


class TestValidateOutputPathAndException:
    def test_validate_output_path_and_exception_inheritance(self):
        assert validate_output_path("out.xyz") == Path("out.xyz")
        assert validate_output_path(Path("nested/out.xyz")) == Path("nested/out.xyz")
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            validate_output_path("../out.xyz")
        with pytest.raises(PathSecurityError, match="Invalid output path"):
            validate_output_path(None)  # type: ignore[arg-type]

        error = PathSecurityError("Unsafe path detected")
        assert isinstance(error, ValueError) and str(error) == "Unsafe path detected"


class TestAtomicWrites:
    def test_atomic_write_bytes_and_text_round_trip(self, tmp_path: Path):
        bin_target = tmp_path / "payload.bin"
        atomic_write_bytes(bin_target, b"first")
        assert bin_target.read_bytes() == b"first"
        atomic_write_bytes(bin_target, b"second")
        assert bin_target.read_bytes() == b"second"

        txt_target = tmp_path / "payload.json"
        atomic_write_text(txt_target, '{"ok": true}')
        assert txt_target.read_text(encoding="utf-8") == '{"ok": true}'
        assert list(tmp_path.glob("*.tmp")) == []

    def test_atomic_write_rejects_symlink_and_cleans_up_on_error(self, tmp_path: Path):
        real = tmp_path / "real.txt"
        real.write_text("untouched", encoding="utf-8")
        link = tmp_path / "link.txt"
        link.symlink_to(real)

        with pytest.raises(PathSecurityError, match="symlink"):
            atomic_write_text(link, "overwritten")
        assert real.read_text(encoding="utf-8") == "untouched"

        target = tmp_path / "out.xyz"
        with pytest.raises(RuntimeError, match="boom"), atomic_temp_path(target) as tmp_file:
            tmp_file.write_text("partial", encoding="utf-8")
            raise RuntimeError("boom")
        assert not target.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_atomic_write_respects_umask_and_preserves_existing_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        umask_val = _current_process_umask()
        assert isinstance(umask_val, int) and 0 <= umask_val <= 0o777

        monkeypatch.setattr("builtins.open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError()))
        assert _current_process_umask() == umask_val

        monkeypatch.undo()
        new_file = tmp_path / "new_mode.txt"
        atomic_write_text(new_file, "hello")
        assert stat.S_IMODE(os.stat(new_file).st_mode) == (0o666 & ~umask_val)

        os.chmod(new_file, 0o600)
        atomic_write_text(new_file, "updated")
        assert stat.S_IMODE(os.stat(new_file).st_mode) == 0o600

    def test_atomic_temp_path_rejects_toctou_symlink_swap(self, tmp_path: Path):
        real = tmp_path / "real.txt"
        real.write_text("sensitive", encoding="utf-8")
        target = tmp_path / "out.txt"

        with (
            pytest.raises(PathSecurityError, match="symlink"),
            atomic_temp_path(target) as tmp_file,
        ):
            tmp_file.write_text("attacker", encoding="utf-8")
            target.symlink_to(real)

        assert real.read_text(encoding="utf-8") == "sensitive"
        assert list(tmp_path.glob("*.tmp")) == []


def test_path_security_rejects_unsafe_absolute_bypass_and_intermediate_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "$evil.txt").write_text("ok", encoding="utf-8")

    tricky = str(tmp_path / "other" / ".." / "base" / "$evil.txt")
    with pytest.raises(PathSecurityError, match="parent-directory|Unsafe path"):
        validate_safe_path(tricky, base_dir=base)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(PathSecurityError, match="symlink"):
        validate_output_path(link_dir / "nested" / "out.xyz")

    monkeypatch.chdir(tmp_path)
    with pytest.raises(PathSecurityError, match="symlink"):
        validate_output_path(Path("link_dir") / "out.xyz")
    with pytest.raises(PathSecurityError, match="symlink"):
        validate_output_path(Path("link_dir") / "nested" / "out.xyz")
    for dot_path in ("./", ".//", "./.", "/", "real_dir/.", "out/", "nested/dir/", "dir\\"):
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            validate_output_path(dot_path)
    assert validate_output_path(Path("real_dir") / "out.xyz") == Path("real_dir") / "out.xyz"

    # Regression: validate_optional_model_path rejects relative symlinked parent directories.
    ckpt = real_dir / "model.ckpt"
    ckpt.write_bytes(b"stub")
    for must_exist in (False, True):
        with pytest.raises(PathSecurityError, match="symlinked directory"):
            validate_optional_model_path("link_dir/model.ckpt", must_exist=must_exist)
    assert validate_optional_model_path("real_dir/model.ckpt", must_exist=True) == str(
        ckpt.resolve()
    )


def test_validate_filename_token_allowlist_and_traversal_rejection() -> None:
    assert validate_filename_token("valid_name-1") == "valid_name-1"
    assert validate_filename_token("file.xyz", allow_dots=True) == "file.xyz"
    assert validate_filename_token("", allow_empty=True) == ""
    for bad in ("", "..", "a/b", "a..b", "bad.ext", "bad name", "$evil"):
        with pytest.raises(PathSecurityError, match="Invalid filename"):
            validate_filename_token(bad)

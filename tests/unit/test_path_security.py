"""Tests for path security utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from famex.utils.path_security import (
    PathSecurityError,
    atomic_temp_path,
    atomic_write_bytes,
    atomic_write_text,
    has_unsafe_components,
    is_safe_relative_path,
    sanitize_filename,
    validate_output_path,
    validate_safe_path,
)


class TestHasUnsafeComponents:
    def test_detects_parent_directory_components(self):
        assert has_unsafe_components("../etc/passwd") is True
        assert has_unsafe_components("subdir/../../secret") is True

    def test_detects_null_bytes(self):
        assert has_unsafe_components("file\x00name.txt") is True

    def test_detects_encoded_traversal(self):
        assert has_unsafe_components("file%2e%2e/etc") is True
        assert has_unsafe_components("dir%2ffile.txt") is True
        assert has_unsafe_components("dir%5cfile.txt") is True
        assert has_unsafe_components("file%00.txt") is True

    def test_detects_shell_expansion_anywhere(self):
        assert has_unsafe_components("model$PATH.jpt") is True
        assert has_unsafe_components("out_${USER}.xyz") is True
        assert has_unsafe_components("file$(id).xyz") is True
        assert has_unsafe_components("~/secret.xyz") is True
        assert has_unsafe_components("molecule~backup.xyz") is False

    def test_allows_safe_paths(self):
        assert has_unsafe_components("file.txt") is False
        assert has_unsafe_components("dir/sub/file.xyz") is False


class TestSanitizeFilename:
    """Tests for sanitize_filename function."""

    def test_valid_filename(self):
        """Test that valid filenames pass through."""
        assert sanitize_filename("test.txt") == "test.txt"
        assert sanitize_filename("my_file-123.xyz") == "my_file-123.xyz"
        assert sanitize_filename("simple_name") == "simple_name"

    def test_removes_path_components(self):
        """Test that path components are removed."""
        assert sanitize_filename("../etc/passwd") == "passwd"
        assert sanitize_filename("/absolute/path/file.txt") == "file.txt"
        assert sanitize_filename("dir/subdir/file.xyz") == "file.xyz"
        # On Linux, Windows paths are treated as regular strings
        # os.path.basename will return the whole string if no path separator
        # But the sanitization will still clean it up
        result = sanitize_filename("C:\\Windows\\System32\\file.exe")
        assert result.endswith("file.exe") or "file.exe" in result

    def test_removes_path_traversal(self):
        """Test that path traversal sequences are handled."""
        assert sanitize_filename("../../../etc/passwd") == "passwd"
        assert sanitize_filename("file..txt") == "file_txt"
        assert sanitize_filename("..file..txt..") == "file_txt"

    def test_removes_special_characters(self):
        """Test that special characters are replaced."""
        assert sanitize_filename("file@name.txt") == "file_name.txt"
        assert sanitize_filename("file#name$123") == "file_name_123"
        assert sanitize_filename("file with spaces.txt") == "file_with_spaces.txt"
        assert sanitize_filename("file!@#$%^&*().txt") == "file__________.txt"

    def test_removes_leading_dots(self):
        """Test that leading dots are removed (hidden files)."""
        assert sanitize_filename(".hidden") == "hidden"
        assert sanitize_filename("..hidden") == "hidden"
        assert sanitize_filename("...hidden") == "hidden"
        assert sanitize_filename(".file.txt") == "file.txt"

    def test_removes_leading_trailing_spaces(self):
        """Test that leading/trailing spaces are removed."""
        assert sanitize_filename("  file.txt  ") == "file.txt"
        assert sanitize_filename(" .hidden ") == "hidden"

    def test_empty_after_sanitization(self):
        """Test that empty filenames raise PathSecurityError."""
        with pytest.raises(PathSecurityError, match="no safe characters"):
            sanitize_filename("")
        with pytest.raises(PathSecurityError, match="no safe characters"):
            sanitize_filename("   ")
        # "!@#$%" becomes "_____" after sanitization, so it's not empty
        # Test with something that actually becomes empty after all sanitization steps
        # A string with only dots and spaces that get stripped
        with pytest.raises(PathSecurityError, match="no safe characters"):
            sanitize_filename("   .   ")

    def test_allow_path_sep(self):
        """Test allow_path_sep parameter."""
        result = sanitize_filename("file-name.txt", allow_path_sep=True)
        assert result == "file-name.txt"
        assert "\x00" not in sanitize_filename("bad\x00name$.txt", allow_path_sep=True)
        assert "$" not in sanitize_filename("bad\x00name$.txt", allow_path_sep=True)
        assert sanitize_filename("nested/sub dir/file@1.xyz", allow_path_sep=True) == (
            "nested/sub_dir/file_1.xyz"
        )
        assert sanitize_filename("/leading/slash/file.xyz", allow_path_sep=True) == (
            "leading/slash/file.xyz"
        )
        with pytest.raises(PathSecurityError, match="unsafe traversal"):
            sanitize_filename("../etc/passwd", allow_path_sep=True)
        with pytest.raises(PathSecurityError, match="unsafe traversal"):
            sanitize_filename("safe/../../secret.txt", allow_path_sep=True)
        with pytest.raises(PathSecurityError, match="unsafe traversal"):
            sanitize_filename("safe\\..\\secret.txt", allow_path_sep=True)


class TestValidateSafePath:
    """Tests for validate_safe_path function."""

    def test_valid_relative_path(self, tmp_path: Path):
        """Test that valid relative paths are accepted."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        result = validate_safe_path("test.txt", base_dir=tmp_path)
        assert result == test_file.resolve()
        assert result.exists()

    def test_rejects_null_bytes(self):
        """Test that null bytes are rejected."""
        with pytest.raises(PathSecurityError, match="null bytes"):
            validate_safe_path("file\x00name.txt")

    def test_rejects_absolute_paths_by_default(self, tmp_path: Path):
        """Test that absolute paths are rejected by default."""
        abs_path = tmp_path / "test.txt"
        abs_path.write_text("test")

        with pytest.raises(PathSecurityError, match="Absolute paths not allowed"):
            validate_safe_path(str(abs_path), allow_absolute=False)

    def test_allows_absolute_paths_when_requested(self, tmp_path: Path):
        """Test that absolute paths are allowed when requested."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        result = validate_safe_path(str(test_file), allow_absolute=True)
        assert result == test_file.resolve()

    def test_path_traversal_within_base_dir(self, tmp_path: Path):
        """Test that path traversal attempts are blocked."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        (base_dir / "allowed.txt").write_text("test")

        result = validate_safe_path("allowed.txt", base_dir=base_dir)
        assert result.exists()

        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path("../allowed.txt", base_dir=base_dir)

        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("test")
        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path(str(outside_file), base_dir=base_dir)

    def test_symlink_escape_within_base_dir(self, tmp_path: Path):
        """Test that symlinks escaping base_dir are rejected."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("secret")
        link = base_dir / "evil_link"
        link.symlink_to(outside)

        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path(link, base_dir=base_dir, must_exist=False)

    def test_must_exist_validation(self, tmp_path: Path):
        """Test must_exist parameter."""
        with pytest.raises(PathSecurityError, match="does not exist"):
            validate_safe_path("nonexistent.txt", base_dir=tmp_path, must_exist=True)

        result = validate_safe_path(
            "nonexistent.txt",
            base_dir=tmp_path,
            must_exist=False,
        )
        assert result == (tmp_path / "nonexistent.txt").resolve()

    def test_path_resolution(self, tmp_path: Path):
        """Test that paths are properly resolved."""
        base_dir = tmp_path / "base"
        subdir = base_dir / "subdir"
        subdir.mkdir(parents=True)
        (subdir / "file.txt").write_text("test")

        result = validate_safe_path("subdir/file.txt", base_dir=base_dir)
        assert result == (subdir / "file.txt").resolve()
        assert result.exists()

    def test_invalid_path_type(self):
        """Test that invalid path types raise PathSecurityError."""
        with pytest.raises(PathSecurityError, match="Invalid path"):
            validate_safe_path(None)  # type: ignore[arg-type]

    def test_path_with_base_dir_absolute(self, tmp_path: Path):
        """Test validation with base_dir when path is absolute."""
        base_dir = tmp_path / "base"
        base_dir.mkdir()

        test_file = base_dir / "test.txt"
        test_file.write_text("test")
        result = validate_safe_path(str(test_file), base_dir=base_dir)
        assert result == test_file.resolve()

        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("test")
        with pytest.raises(PathSecurityError, match="attempts to escape"):
            validate_safe_path(str(outside_file), base_dir=base_dir)


class TestIsSafeRelativePath:
    """Tests for is_safe_relative_path function."""

    def test_valid_relative_paths(self):
        """Test that valid relative paths return True."""
        assert is_safe_relative_path("file.txt") is True
        assert is_safe_relative_path("dir/file.txt") is True
        assert is_safe_relative_path("dir/subdir/file.xyz") is True
        assert is_safe_relative_path("file-name_123.txt") is True

    def test_rejects_path_traversal(self):
        """Test that path traversal patterns are rejected."""
        assert is_safe_relative_path("../file.txt") is False
        assert is_safe_relative_path("../../etc/passwd") is False
        assert is_safe_relative_path("dir/../file.txt") is False

    def test_rejects_absolute_paths(self):
        """Test that absolute paths are rejected."""
        assert is_safe_relative_path("/absolute/path") is False
        assert is_safe_relative_path("C:\\Windows\\path") is False
        assert is_safe_relative_path("~/.bashrc") is False

    def test_rejects_suspicious_patterns(self):
        """Test that suspicious patterns are rejected."""
        assert is_safe_relative_path("file$name.txt") is False
        assert is_safe_relative_path("file\x00name.txt") is False
        assert is_safe_relative_path("file%2ename.txt") is False
        assert is_safe_relative_path("file\\xname.txt") is False
        assert is_safe_relative_path("model.jpt\n") is False

    def test_rejects_invalid_types(self):
        """Test that non-string inputs return False."""
        assert is_safe_relative_path(None) is False  # type: ignore[arg-type]
        assert is_safe_relative_path(123) is False  # type: ignore[arg-type]
        assert is_safe_relative_path([]) is False  # type: ignore[arg-type]

    def test_rejects_empty_string(self):
        """Test that empty string returns False."""
        assert is_safe_relative_path("") is False

    def test_allows_safe_characters(self):
        """Test that safe characters are allowed."""
        assert is_safe_relative_path("file.txt") is True
        assert is_safe_relative_path("my_file-123.xyz") is True
        assert is_safe_relative_path("dir/subdir/file.txt") is True


class TestValidateOutputPath:
    def test_accepts_str_and_path(self):
        assert validate_output_path("out.xyz") == Path("out.xyz")
        assert validate_output_path(Path("nested/out.xyz")) == Path("nested/out.xyz")

    def test_rejects_traversal(self):
        with pytest.raises(PathSecurityError, match="Unsafe output path"):
            validate_output_path("../out.xyz")

    def test_rejects_invalid_type(self):
        with pytest.raises(PathSecurityError, match="Invalid output path"):
            validate_output_path(None)  # type: ignore[arg-type]


class TestPathSecurityError:
    """Tests for PathSecurityError exception."""

    def test_exception_inheritance(self):
        """Test that PathSecurityError inherits from ValueError."""
        error = PathSecurityError("Test error")
        assert isinstance(error, ValueError)
        assert isinstance(error, Exception)

    def test_exception_message(self):
        """Test that exception message is correct."""
        error = PathSecurityError("Unsafe path detected")
        assert str(error) == "Unsafe path detected"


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

    def test_atomic_write_rejects_symlink_and_preserves_target(self, tmp_path: Path):
        real = tmp_path / "real.txt"
        real.write_text("untouched", encoding="utf-8")
        link = tmp_path / "link.txt"
        link.symlink_to(real)

        with pytest.raises(PathSecurityError, match="symlink"):
            atomic_write_text(link, "overwritten")
        assert real.read_text(encoding="utf-8") == "untouched"
        assert list(tmp_path.glob("*.tmp")) == []

    def test_atomic_temp_path_cleans_up_temp_file_on_error(self, tmp_path: Path):
        target = tmp_path / "out.xyz"
        with pytest.raises(RuntimeError, match="boom"), atomic_temp_path(target) as tmp_file:
            tmp_file.write_text("partial", encoding="utf-8")
            raise RuntimeError("boom")
        assert not target.exists()
        assert list(tmp_path.glob("*.tmp")) == []

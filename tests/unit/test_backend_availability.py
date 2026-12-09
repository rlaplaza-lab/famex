from __future__ import annotations

from unittest.mock import patch

import pytest

from famex.backends import availability as availability_mod
from famex.backends.availability import (
    BackendAvailabilityChecker,
    clear_availability_cache,
    get_availability_reason,
    get_available_backends,
    get_available_backends_with_logging,
    get_available_ml_backends,
    get_backend_error_message,
    is_backend_available,
)
from famex.backends.constants import (
    BACKEND_MOCK,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_REQUIREMENTS,
)


@pytest.fixture
def checker():
    return BackendAvailabilityChecker()


class TestBackendAvailabilityChecker:
    def test_checker_initialization(self, checker):
        assert isinstance(checker._cache, dict)
        assert isinstance(checker._conflict_cache, dict)
        assert len(checker._cache) == 0
        assert len(checker._conflict_cache) == 0
        assert len(BACKEND_REQUIREMENTS) > 0

    def test_check_basic_dependencies_mock(self, checker):
        result = checker._check_basic_dependencies(BACKEND_MOCK)
        assert result is True  # Mock has no dependencies

    def test_pet_backend_requirements_mapping(self, checker):
        assert BACKEND_PET in BACKEND_REQUIREMENTS
        assert BACKEND_REQUIREMENTS[BACKEND_PET] == ("upet", "torch")

    def test_pyscf_backend_does_not_require_dispersion_for_availability(self):
        assert BACKEND_REQUIREMENTS[BACKEND_PYSCF] == ("pyscf",)

    def test_check_basic_dependencies_missing(self, checker):
        with patch("famex.backends.availability.deps") as mock_deps:
            mock_deps.has.return_value = False

            result = checker._check_basic_dependencies("uma")
            assert result is False

    def test_check_basic_dependencies_present(self, checker):
        with patch("famex.backends.availability.deps") as mock_deps:
            mock_deps.has.return_value = True

            result = checker._check_basic_dependencies("uma")
            assert result is True

    def test_check_import_compatibility_mock(self, checker):
        result = checker._check_import_compatibility(BACKEND_MOCK)
        assert result is None  # No import issues

    def test_check_known_conflicts_cache(self, checker):
        # First call should check and cache
        with patch("famex.backends.availability._check_e3nn_conflict") as mock_check:
            mock_check.return_value = None
            result1 = checker._check_known_conflicts("mace")

        # Second call should use cache
        result2 = checker._check_known_conflicts("mace")

        # Both should return same result
        assert result1 == result2
        assert "mace" in checker._conflict_cache

    def test_is_backend_available_mock(self, checker):
        assert checker.is_backend_available(BACKEND_MOCK) is True
        assert BACKEND_MOCK in checker._cache
        assert checker._cache[BACKEND_MOCK] is True

    def test_unknown_backend_is_unavailable(self, checker):
        assert checker.is_backend_available("does-not-exist") is False
        reason = checker.get_availability_reason("does-not-exist")
        assert "unknown" in reason.lower()
        assert is_backend_available("does-not-exist") is False
        assert "unknown" in get_backend_error_message("does-not-exist").lower()

    def test_is_backend_available_cached(self, checker):
        # Check mock (always available)
        result1 = checker.is_backend_available(BACKEND_MOCK)
        assert result1 is True

        # Mock the dependency check to ensure cache is used
        with patch.object(checker, "_check_basic_dependencies"):
            result2 = checker.is_backend_available(BACKEND_MOCK)

            # Should use cache, so dependency check shouldn't be called
            assert result2 is True
            # For mock, it's cached immediately, so this might not be called
            # But for other backends, cache would prevent re-checking

    def test_is_backend_available_missing_dependencies(self, checker):
        with patch.object(checker, "_check_basic_dependencies", return_value=False):
            result = checker.is_backend_available("uma")
            assert result is False
            assert checker._cache["uma"] is False

    def test_is_backend_available_with_conflict(self, checker):
        with (
            patch.object(checker, "_check_basic_dependencies", return_value=True),
            patch.object(checker, "_check_known_conflicts", return_value="Test conflict"),
        ):
            result = checker.is_backend_available("mace")
            assert result is False

    def test_is_backend_available_with_import_error(self, checker):
        with (
            patch.object(checker, "_check_basic_dependencies", return_value=True),
            patch.object(checker, "_check_known_conflicts", return_value=None),
            patch.object(checker, "_check_import_compatibility", return_value="Import error"),
        ):
            result = checker.is_backend_available("mace")
            assert result is False

    def test_get_availability_reason_mock(self, checker):
        reason = checker.get_availability_reason(BACKEND_MOCK)
        assert "available" in reason.lower()

    def test_get_availability_reason_missing_deps(self, checker):
        with patch.object(checker, "_check_basic_dependencies", return_value=False):
            reason = checker.get_availability_reason("uma")
            assert "missing" in reason.lower() or "dependencies" in reason.lower()

    def test_get_availability_reason_conflict(self, checker):
        with (
            patch.object(checker, "_check_basic_dependencies", return_value=True),
            patch.object(checker, "_check_known_conflicts", return_value="Version conflict"),
        ):
            reason = checker.get_availability_reason("mace")
            assert "conflict" in reason.lower()

    def test_get_availability_reason_available(self, checker):
        with (
            patch.object(checker, "_check_basic_dependencies", return_value=True),
            patch.object(checker, "_check_known_conflicts", return_value=None),
            patch.object(checker, "_check_import_compatibility", return_value=None),
        ):
            reason = checker.get_availability_reason("uma")
            assert "available" in reason.lower()

    def test_get_available_backends(self, checker):
        # Mock is always available
        backends = checker.get_available_backends(include_mock=True)
        assert BACKEND_MOCK in backends

        backends_no_mock = checker.get_available_backends(include_mock=False)
        assert BACKEND_MOCK not in backends_no_mock

    def test_clear_cache(self, checker):
        # Populate cache
        checker.is_backend_available(BACKEND_MOCK)
        assert len(checker._cache) > 0

        # Clear cache
        checker.clear_cache()
        assert len(checker._cache) == 0
        assert len(checker._conflict_cache) == 0


class TestConvenienceFunctions:
    def test_is_backend_available_function(self, checker):
        assert is_backend_available(BACKEND_MOCK) is True

    def test_get_availability_reason_function(self, checker):
        reason = get_availability_reason(BACKEND_MOCK)
        assert isinstance(reason, str)
        assert len(reason) > 0

    def test_get_available_backends_function(self, checker):
        backends = get_available_backends(include_mock=True)
        assert isinstance(backends, list)
        assert BACKEND_MOCK in backends

        backends_no_mock = get_available_backends(include_mock=False)
        assert BACKEND_MOCK not in backends_no_mock

    def test_clear_availability_cache_function(self, checker):
        is_backend_available(BACKEND_MOCK)
        assert BACKEND_MOCK in availability_mod._checker._cache

        clear_availability_cache()
        assert availability_mod._checker._cache == {}
        assert availability_mod._checker._conflict_cache == {}

    def test_get_backend_error_message(self, checker):
        message = get_backend_error_message(BACKEND_MOCK)

        assert isinstance(message, str)
        assert BACKEND_MOCK in message
        assert "available" in message.lower() or "install" in message.lower()

    def test_get_backend_error_message_unavailable(self, checker):
        with (
            patch("famex.backends.availability.is_backend_available", return_value=False),
            patch(
                "famex.backends.availability.get_availability_reason", return_value="Missing deps"
            ),
        ):
            message = get_backend_error_message("nonexistent")

            assert "nonexistent" in message
            assert "not available" in message.lower() or "missing" in message.lower()

    def test_get_available_backends_with_logging(self, checker):
        backends = get_available_backends_with_logging(include_mock=True, verbose=False)

        assert isinstance(backends, list)
        assert BACKEND_MOCK in backends

    def test_get_available_backends_with_logging_verbose(self, checker):
        with patch("famex.backends.availability.logger") as mock_log:
            backends = get_available_backends_with_logging(include_mock=True, verbose=True)

            assert isinstance(backends, list)
            assert mock_log.info.called

    def test_get_available_ml_backends(self, checker):
        backends = get_available_ml_backends(verbose=False)

        assert isinstance(backends, list)
        assert BACKEND_MOCK not in backends  # Should exclude mock


class TestConflictChecking:
    def test_e3nn_conflict_detection_not_applicable(self, checker):
        from famex.backends.availability import _check_e3nn_conflict

        with patch("famex.backends.availability.deps") as mock_deps:
            mock_deps.has.return_value = False
            result = _check_e3nn_conflict()
            assert result is None

    def test_case_insensitive_availability_and_reason(self, checker):
        assert checker.is_backend_available("MOCK") is True
        assert "available" in checker.get_availability_reason("MOCK").lower()
        assert "available" in get_backend_error_message("MOCK").lower()

    def test_missing_dependencies_reports_only_missing_packages(self, checker):
        with patch("famex.backends.availability.deps") as mock_deps:
            mock_deps.has.side_effect = lambda pkg: pkg == "torch"
            reason = checker.get_availability_reason("uma")
            assert "fairchem-core" in reason
            assert "torch" not in reason

    def test_get_available_ml_backends_excludes_pyscf(self):
        with patch("famex.backends.availability.is_backend_available", return_value=True):
            ml_backends = get_available_ml_backends(verbose=False)
        assert BACKEND_PYSCF not in ml_backends
        assert BACKEND_MOCK not in ml_backends

    def test_get_e3nn_version_uses_importlib_metadata(self):
        from importlib import metadata as importlib_metadata

        from famex.backends.mace_compat import get_e3nn_version

        with patch.object(importlib_metadata, "version", return_value="0.5.1") as mock_ver:
            assert get_e3nn_version() == "0.5.1"
            mock_ver.assert_called_once_with("e3nn")

        with patch.object(
            importlib_metadata,
            "version",
            side_effect=importlib_metadata.PackageNotFoundError("e3nn"),
        ):
            assert get_e3nn_version() == "unknown"

"""Unit tests for backend availability checking."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from famex.backends import availability as availability_mod
from famex.backends.availability import (
    BackendAvailabilityChecker,
    clear_availability_cache,
    filter_available_backends,
    get_availability_reason,
    get_available_backends,
    get_available_ml_backends,
    is_backend_available,
)
from famex.backends.constants import (
    BACKEND_MOCK,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_REQUIREMENTS,
    BACKEND_TBLITE,
    ML_BACKENDS,
)
from famex.backends.dependencies import DependencyManager


@pytest.fixture
def checker() -> BackendAvailabilityChecker:
    return BackendAvailabilityChecker()


class TestBackendAvailabilityChecker:
    def test_basic_requirements_and_mock_availability(
        self, checker: BackendAvailabilityChecker
    ) -> None:
        assert checker._reason_cache == {}
        assert BACKEND_REQUIREMENTS[BACKEND_PET] == ("upet", "torch")
        assert BACKEND_REQUIREMENTS[BACKEND_PYSCF] == ("pyscf",)
        assert checker.is_backend_available(BACKEND_MOCK) is True
        assert checker.is_backend_available("  mock  ") is True
        assert checker._reason_cache[BACKEND_MOCK] is None
        assert checker.get_availability_reason(" MOCK ") == "Always available"

    def test_dependency_checks_and_caching(self, checker: BackendAvailabilityChecker) -> None:
        with (
            patch("famex.backends.availability.deps") as mock_deps,
            patch(
                "famex.backends.registry.calculator_registry.get_load_error", return_value=None
            ) as mock_err,
        ):
            mock_deps.env_generation = 0
            mock_deps.has.return_value = True
            assert checker.is_backend_available("uma") is True
            assert checker.is_backend_available(" UMA ") is True
            assert checker.get_availability_reason("uma") == "Available"
            mock_err.assert_called_once_with("uma")

        checker.clear_cache()
        assert checker._reason_cache == {}

    def test_missing_deps_import_error_and_unknown_backend(
        self, checker: BackendAvailabilityChecker
    ) -> None:
        with patch("famex.backends.availability.deps") as mock_deps:
            mock_deps.env_generation = 0
            mock_deps.has.side_effect = lambda pkg: pkg == "torch"
            assert checker.is_backend_available("uma") is False
            reason = checker.get_availability_reason("uma")
            assert "Missing dependencies:" in reason
            assert "fairchem-core" in reason
            assert "torch" not in reason

        checker.clear_cache()
        with (
            patch("famex.backends.availability.deps") as mock_deps,
            patch(
                "famex.backends.registry.calculator_registry.get_load_error",
                return_value=ImportError("boom"),
            ),
        ):
            mock_deps.env_generation = 0
            mock_deps.has.return_value = True
            assert checker.is_backend_available("mace") is False
            assert checker.get_availability_reason("mace") == "Import issue: ImportError: boom"

        assert checker.is_backend_available("does-not-exist") is False
        assert (
            checker.get_availability_reason("does-not-exist") == "Unknown backend: does-not-exist"
        )
        assert BACKEND_MOCK in checker.get_available_backends(include_mock=True)
        assert BACKEND_MOCK not in checker.get_available_backends(include_mock=False)


class TestConvenienceFunctions:
    def test_module_level_helpers_and_cache_clear(self) -> None:
        assert is_backend_available(BACKEND_MOCK) is True
        assert get_availability_reason(BACKEND_MOCK) == "Always available"
        assert BACKEND_MOCK in get_available_backends(include_mock=True)
        assert BACKEND_MOCK not in get_available_backends(include_mock=False)

        assert BACKEND_MOCK in availability_mod._checker._reason_cache
        from famex.backends.registry import calculator_registry

        calculator_registry._load_errors["synthetic_broken"] = RuntimeError("boom")
        clear_availability_cache()
        assert availability_mod._checker._reason_cache == {}
        assert "synthetic_broken" not in calculator_registry._load_errors

        # Custom registry override for a built-in backend reports available even without deps.
        prev_factory = calculator_registry._registry.get("aimnet2")
        was_custom = "aimnet2" in calculator_registry._custom_backends
        try:
            calculator_registry.register("aimnet2", lambda **_kw: object())
            with patch("famex.backends.availability.deps.has", return_value=False):
                assert is_backend_available("aimnet2") is True
                assert get_availability_reason("aimnet2") == "Available"
        finally:
            if prev_factory is None:
                calculator_registry._registry.pop("aimnet2", None)
            else:
                calculator_registry._registry["aimnet2"] = prev_factory
            if not was_custom:
                calculator_registry._custom_backends.discard("aimnet2")
            clear_availability_cache()

    def test_ml_backend_filtering(self) -> None:
        with patch("famex.backends.availability.is_backend_available", return_value=True):
            ml = get_available_ml_backends(verbose=False)
            assert set(ml) == set(ML_BACKENDS)
            assert BACKEND_MOCK not in ml
            assert BACKEND_TBLITE not in ml
            assert BACKEND_PYSCF not in ml

        with patch(
            "famex.backends.availability.is_backend_available",
            side_effect=lambda b: b == BACKEND_MOCK,
        ):
            assert filter_available_backends([BACKEND_MOCK, "uma"], verbose=True) == [BACKEND_MOCK]
            assert filter_available_backends(["uma"], verbose=True) == []
            assert get_available_ml_backends(verbose=True) == []


def test_sys_path_change_invalidates_dependency_and_availability_caches(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding a directory containing a real module invalidates both DependencyManager and checker."""
    mod_name = "_famex_dynamic_avail_test_mod"
    mgr = DependencyManager()
    checker = BackendAvailabilityChecker()
    monkeypatch.setattr(availability_mod, "deps", mgr)
    monkeypatch.setitem(availability_mod.BACKEND_REQUIREMENTS, "uma", (mod_name,))
    monkeypatch.setitem(availability_mod.BACKEND_PACKAGE_NAMES, "uma", (mod_name,))

    assert mgr.has(mod_name) is False
    assert checker.is_backend_available("uma") is False
    gen_before = mgr.env_generation

    (tmp_path / f"{mod_name}.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])

    assert checker.is_backend_available("uma") is True
    assert mgr.env_generation > gen_before
    assert mgr.has(mod_name) is True

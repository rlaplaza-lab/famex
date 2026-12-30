"""Tests for lazy dependency management."""

from __future__ import annotations

import re
import sys
from unittest.mock import patch

import pytest

from famex.backends import dependencies as deps_mod
from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_FULL_INSTALL_COMMANDS,
    BACKEND_PET,
    BACKEND_SO3LR,
    BACKEND_UMA,
    format_install_command,
)
from famex.backends.dependencies import PACKAGE_NAME_MAP, DependencyManager
from famex.core.exceptions import DependencyError


@pytest.fixture
def manager() -> DependencyManager:
    return DependencyManager()


class TestDependencyManager:
    def test_package_map_and_install_specs(self) -> None:
        assert PACKAGE_NAME_MAP["pyscf_dispersion"] == "pyscf.dispersion.dftd3"
        assert PACKAGE_NAME_MAP["fairchem"] == "fairchem.core"
        assert PACKAGE_NAME_MAP["orb"] == "orb_models.forcefield.inference.calculator"
        assert format_install_command("torch_sim") == "pip install torch-sim-atomistic"
        assert format_install_command(BACKEND_PET) == "pip install famex[pet]"
        assert format_install_command("upet") == "pip install famex[pet]"
        assert format_install_command(BACKEND_UMA) == "pip install famex[uma]"
        assert format_install_command("fairchem") == "pip install famex[uma]"
        assert format_install_command("unknown_package") == "pip install unknown_package"
        assert format_install_command("SO3LR") == BACKEND_FULL_INSTALL_COMMANDS[BACKEND_SO3LR]

    def test_has_get_require_and_case_insensitivity(self, manager: DependencyManager) -> None:
        import json

        assert manager._cache == {} and manager._availability_cache == {}
        assert manager.has("json") is True
        mod = manager.get("json")
        assert mod is json
        assert manager.get("json") is mod
        assert manager.require("json", purpose="testing") is mod

        manager._cache.clear()
        with patch("importlib.import_module", return_value=mod) as mock_import:
            assert manager.get("FAIRCHEM") is mod
        mock_import.assert_called_once_with("fairchem.core")

    def test_missing_package_sentinel_and_require_errors(self, manager: DependencyManager) -> None:
        missing = "nonexistent_package_xyz123"
        assert manager.has(missing) is False
        assert manager.has(missing) is False
        assert missing in manager._availability_cache

        assert manager.get(missing, default="first") == "first"
        assert manager.get(missing, default="second") == "second"
        assert manager.get(missing) is None

        with pytest.raises(DependencyError, match="Missing dependency"):
            manager.require(missing, purpose="testing")

        with (
            patch.object(manager, "_check_availability_lazy", return_value=True),
            patch.object(manager, "get", return_value=None),
            pytest.raises(DependencyError, match="Missing dependency"),
        ):
            manager.require("broken_dep", purpose="testing")

        manager._availability_cache["so3lr"] = False
        with pytest.raises(
            DependencyError, match=re.escape(BACKEND_FULL_INSTALL_COMMANDS[BACKEND_SO3LR])
        ):
            manager.require(BACKEND_SO3LR, purpose="testing")

    def test_mapping_aliases_and_fairchem_non_poisoning(
        self, manager: DependencyManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mapped = PACKAGE_NAME_MAP[BACKEND_AIMNET2]
        sentinel = object()
        with (
            patch.object(manager, "_check_availability_lazy", return_value=True) as mock_avail,
            patch("importlib.import_module", return_value=sentinel) as mock_import,
        ):
            assert manager.require(BACKEND_AIMNET2, purpose="testing") is sentinel
        mock_avail.assert_called_once_with(mapped)
        mock_import.assert_called_once_with(mapped)
        assert manager.get(BACKEND_AIMNET2) is sentinel

        with patch.object(manager, "_check_availability_lazy", return_value=True) as mock_check:
            assert manager.has(BACKEND_AIMNET2) is True
            assert manager.has(BACKEND_PET) is True
        assert [c.args[0] for c in mock_check.call_args_list] == [
            PACKAGE_NAME_MAP[BACKEND_AIMNET2],
            PACKAGE_NAME_MAP[BACKEND_PET],
        ]

        manager._availability_cache["fairchem.core"] = True
        manager._availability_cache["fairchem.core.units.mlip_unit.api.inference"] = True
        for alias in (
            "fairchem_pretrained_mlip",
            "fairchem_calculator",
            "fairchem_dftd3_calculator",
            "fairchem_inference_settings",
        ):
            assert manager.has(alias) is True

        monkeypatch.setattr(
            deps_mod.importlib,
            "import_module",
            lambda name: (_ for _ in ()).throw(ImportError(name)),
        )
        assert manager.get("fairchem_dftd3_calculator") is None
        assert manager._availability_cache.get("fairchem.core") is True

        manager._availability_cache["fairchem.core"] = False
        assert manager.has("fairchem_pretrained_mlip") is False

        seen: list[str] = []
        monkeypatch.setattr(
            deps_mod.importlib.util, "find_spec", lambda pkg: seen.append(pkg) or None
        )
        assert manager.has("MixedCasePkg") is False and seen == ["MixedCasePkg"]

    def test_generic_load_invalid_names_and_namespace_subpackage(
        self, manager: DependencyManager, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert manager._load_dependency("sys") is sys
        assert manager._check_availability_lazy("") is False
        assert manager._check_availability_lazy("package..dots") is False
        assert manager._check_availability_lazy("package.with.dots") is False

        ns_dir = tmp_path / "_famex_ns_pkg" / "sub" / "inference"
        ns_dir.mkdir(parents=True)
        (tmp_path / "_famex_ns_pkg" / "__init__.py").write_text("", encoding="utf-8")
        (tmp_path / "_famex_ns_pkg" / "sub" / "__init__.py").write_text("", encoding="utf-8")
        (ns_dir / "calculator.py").write_text("VALUE = 1\n", encoding="utf-8")

        gen_before = manager.env_generation
        monkeypatch.syspath_prepend(str(tmp_path))
        assert manager.env_generation == gen_before + 1
        assert manager._check_availability_lazy("_famex_ns_pkg.sub.inference.calculator") is True
        assert manager._check_availability_lazy("_famex_ns_pkg.sub.inference.missing") is False
        assert "_famex_ns_pkg" not in sys.modules
        assert "_famex_ns_pkg.sub" not in sys.modules
        assert format_install_command(" so3lr ") == BACKEND_FULL_INSTALL_COMMANDS[BACKEND_SO3LR]
        assert format_install_command(" upet ") == "pip install famex[pet]"

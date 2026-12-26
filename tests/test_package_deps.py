from __future__ import annotations

import tomllib
from pathlib import Path

import pytest


class TestPackageDependencies:
    def test_core_dependencies_importable(self):
        # Core dependencies: ase, numpy, scipy, click, requests, sella, molsymm
        import ase  # noqa: F401
        import click  # noqa: F401
        import molsymm  # noqa: F401
        import numpy  # noqa: F401
        import requests  # noqa: F401
        import scipy  # noqa: F401
        import sella  # noqa: F401

    def test_version_matches_pyproject(self):
        import famex

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with pyproject.open("rb") as handle:
            project_version = tomllib.load(handle)["project"]["version"]

        assert famex.__version__ == project_version

    def test_top_level_lazy_exports_resolve(self):
        import famex

        expected = {
            "Explorer",
            "Geometry",
            "PerformanceProfiler",
            "create_calculator",
            "deps",
            "OrbPotential",
            "TBLitePotential",
            "PySCFPotential",
        }
        assert expected <= set(famex.__all__)
        assert set(famex.__all__) == set(famex._LAZY_IMPORTS)
        for name in famex.__all__:
            assert getattr(famex, name) is not None
        with pytest.raises(AttributeError, match="has no attribute 'invalid_attr_xyz'"):
            _ = famex.invalid_attr_xyz

    @pytest.mark.parametrize(
        "package_name",
        [
            "famex.core",
            "famex.analysis",
            "famex.backends",
            "famex.io",
            "famex.optimizers",
            "famex.constraints",
            "famex.embed",
            "famex.interpolation",
            "famex.potentials",
            "famex.cli",
        ],
    )
    def test_subpackage_exports_resolve(self, package_name: str):
        import importlib

        mod = importlib.import_module(package_name)
        assert mod.__all__, f"{package_name}.__all__ should not be empty"
        for name in mod.__all__:
            assert getattr(mod, name) is not None
        lazy_map = getattr(mod, "_LAZY_IMPORTS", None) or getattr(mod, "_LAZY_EXPORTS", None)
        if lazy_map is not None:
            assert set(lazy_map) <= set(mod.__all__)

    @pytest.mark.parametrize(
        ("module_name", "forbidden_modules"),
        [
            ("famex.io.reaction_smiles", ("famex.embed",)),
            ("famex.io.path_manager", ("famex.strategies",)),
            ("famex.cli", ("numpy", "scipy", "ase", "matplotlib")),
        ],
    )
    def test_lazy_import_isolation(
        self, module_name: str, forbidden_modules: tuple[str, ...]
    ) -> None:
        import os
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        code = (
            f"import importlib, sys; "
            f"importlib.import_module({module_name!r}); "
            f"loaded = set(sys.modules) & set({forbidden_modules!r}); "
            f"assert not loaded, f'Unexpectedly imported {{sorted(loaded)}}'"
        )
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

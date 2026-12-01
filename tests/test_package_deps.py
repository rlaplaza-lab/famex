from __future__ import annotations

import tomllib
from pathlib import Path


class TestPackageDependencies:
    def test_core_dependencies_importable(self):
        # Core dependencies: ase, numpy, click, requests, sella, molsymm
        import ase  # noqa: F401
        import click  # noqa: F401
        import molsymm  # noqa: F401
        import numpy  # noqa: F401
        import requests  # noqa: F401
        import sella  # noqa: F401

    def test_famex_package_importable(self):
        import famex

        # Verify basic package attributes exist
        assert hasattr(famex, "__version__")
        assert hasattr(famex, "Explorer")

    def test_version_matches_pyproject(self):
        import famex

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with pyproject.open("rb") as handle:
            project_version = tomllib.load(handle)["project"]["version"]

        assert famex.__version__ == project_version

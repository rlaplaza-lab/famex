from __future__ import annotations

import tomllib
from pathlib import Path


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

    def test_top_level_lazy_exports_resolve(self):
        import famex

        assert set(famex.__all__) == set(famex._LAZY_IMPORTS)
        for name in famex.__all__:
            assert getattr(famex, name) is not None

    def test_core_exports_resolve(self):
        import famex.core as famex_core

        for name in famex_core.__all__:
            assert getattr(famex_core, name) is not None

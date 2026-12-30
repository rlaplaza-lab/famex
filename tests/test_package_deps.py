from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import pytest

from tests.constants import CORE_IMPORT_MODULES


class TestPackageDependencies:
    def test_core_dependencies_and_version_match_pyproject(self):
        import importlib.metadata

        from packaging.requirements import Requirement

        import famex

        for pkg in CORE_IMPORT_MODULES:
            importlib.import_module(pkg)

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with pyproject.open("rb") as handle:
            project = tomllib.load(handle)["project"]

        assert famex.__version__ == project["version"]
        for raw_req in project["dependencies"]:
            req = Requirement(raw_req)
            if req.marker is not None and not req.marker.evaluate():
                continue
            installed = importlib.metadata.version(req.name)
            assert req.specifier.contains(installed, prereleases=True), (
                f"Installed {req.name}=={installed} does not satisfy declared '{raw_req}'"
            )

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
            "famex.dock",
            "famex.embed",
            "famex.interpolation",
            "famex.potentials",
            "famex.cli",
        ],
    )
    def test_subpackage_exports_resolve(self, package_name: str):
        mod = importlib.import_module(package_name)
        assert mod.__all__, f"{package_name}.__all__ should not be empty"
        for name in mod.__all__:
            assert getattr(mod, name) is not None
        with pytest.raises(AttributeError, match="has no attribute 'invalid_attr_xyz'"):
            _ = mod.invalid_attr_xyz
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


def test_no_cross_module_underscore_imports_in_famex() -> None:
    """Enforce #84: modules under famex/ must not import underscore-prefixed names from sibling modules."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "famex"
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("famex.")
            ):
                offenders.extend(
                    f"{path.relative_to(root)}:{node.lineno} from {node.module} import {alias.name}"
                    for alias in node.names
                    if alias.name.startswith("_")
                )
    assert offenders == [], "Cross-module underscore imports found:\n" + "\n".join(offenders)

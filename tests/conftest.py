from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from tests.constants import CORE_IMPORT_MODULES
from tests.helpers import h2_atoms, water_c2v_atoms

_REPO_ROOT = Path(__file__).resolve().parent.parent
_IGNORED_ROOT_ENTRIES = frozenset({".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache"})


@pytest.fixture(scope="session", autouse=True)
def _require_core_dependencies() -> None:
    """Fail fast if any declared core dependency is missing from the test environment."""
    import importlib.util

    missing = [mod for mod in CORE_IMPORT_MODULES if importlib.util.find_spec(mod) is None]
    if missing:
        pytest.fail(f"Missing declared core dependencies: {', '.join(missing)}")


# ============================================================================
# Common Test Fixtures
# ============================================================================


@pytest.fixture
def water_molecule():
    """Water molecule with distorted geometry."""
    return Atoms(
        ["O", "H", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [-0.3, 1.3, 0.0],
        ],
    )


@pytest.fixture
def water_c2v():
    """C2v water geometry centered on the z principal axis."""
    return water_c2v_atoms()


@pytest.fixture
def h2_molecule():
    """H2 molecule with stretched bond (equilibrium ~0.74 Å)."""
    return h2_atoms(2.0)


@pytest.fixture
def methane_molecule():
    """Methane molecule with realistic equilibrium tetrahedral geometry (C-H ~1.087 Å)."""
    return Atoms(
        ["C", "H", "H", "H", "H"],
        positions=[
            [0.0000000000, 0.0000000000, 0.0000000000],
            [1.0870000000, 0.0000000000, 0.0000000000],
            [-0.3623333220, -1.0248334322, -0.0000000000],
            [-0.3623333220, 0.5124167161, -0.8875317869],
            [-0.3623333220, 0.5124167161, 0.8875317869],
        ],
    )


@pytest.fixture
def h2_equilibrium_molecule():
    """H2 molecule at equilibrium geometry (bond length ~0.74 Å)."""
    return h2_atoms()


@pytest.fixture
def h2o_molecule():
    """Water molecule at equilibrium geometry."""
    from ase.build import molecule

    return molecule("H2O")


@pytest.fixture
def harmonic_atoms():
    """Return origin-centered H2 molecule for harmonic oscillator tests."""
    return h2_atoms(1.0, centered=True)


@pytest.fixture
def reactant_product_pair(water_molecule):
    """Pair of reactant and product structures for path testing."""
    reactant = water_molecule.copy()
    product = water_molecule.copy()
    pos = product.get_positions()
    pos[1, 0] += 0.2
    product.set_positions(pos)
    return reactant, product


@pytest.fixture
def water_dissociation_ts_guess():
    """Water dissociation TS guess (H2O -> H + OH)."""
    return Atoms(
        "H2O",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [-0.5, 0.8, 0.0],
        ],
    )


@pytest.fixture
def water_dissociation_ts_with_mock(water_dissociation_ts_guess, mock_backend):
    """Water dissociation TS guess with mock calculator attached."""
    atoms = water_dissociation_ts_guess.copy()
    atoms.calc = mock_backend
    return atoms


# ============================================================================
# Backend Fixtures
# ============================================================================


@pytest.fixture
def mock_backend():
    """Mock backend calculator fixture."""
    import famex

    return famex.MockCalculator(backend="mock")


# ============================================================================
# Helper Fixtures for Common Test Patterns
# ============================================================================


@pytest.fixture
def h2o_molecule_with_mock(h2o_molecule, mock_backend):
    """H2O molecule at equilibrium geometry with mock calculator."""
    atoms = h2o_molecule.copy()
    atoms.calc = mock_backend
    return atoms


@pytest.fixture
def h2o_molecule_perturbed_with_mock(h2o_molecule, mock_backend):
    """Perturbed H2O molecule with mock calculator (standard test setup)."""
    atoms = h2o_molecule.copy()
    rng = np.random.RandomState(42)
    atoms.positions += rng.normal(0, 0.05, atoms.positions.shape)
    atoms.calc = mock_backend
    return atoms


@pytest.fixture
def clear_famex_logger(_isolate_global_caches):
    """Clear FAMEX logger handlers before test; relies on ``_isolate_global_caches`` for restore."""
    import logging

    logger = logging.getLogger("famex")
    ase_logger = logging.getLogger("ase")
    original_ase_level = ase_logger.level
    logger.handlers.clear()

    try:
        yield logger
    finally:
        ase_logger.level = original_ase_level


@pytest.fixture(autouse=True)
def _isolate_global_caches(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate global logger, warning, caches, and repo-root hygiene across every test."""
    import logging

    import famex.backends.availability as avail_mod
    import famex.backends.cache as cache_mod
    import famex.backends.dependencies as deps_mod
    import famex.potentials.torchsim_batch as tsb_mod
    from famex.utils.ml_warnings import _apply_ml_runtime, _capture_ml_runtime

    root_before = {
        p.name
        for p in _REPO_ROOT.iterdir()
        if p.name not in _IGNORED_ROOT_ENTRIES and not p.name.startswith(".coverage")
    }
    ml_snapshot = _capture_ml_runtime()
    famex_logger = logging.getLogger("famex")
    saved_handlers = famex_logger.handlers[:]
    saved_level = famex_logger.level
    saved_propagate = famex_logger.propagate
    famex_logger.propagate = True

    monkeypatch.setattr(cache_mod, "_calculator_cache", cache_mod.CalculatorCache())
    monkeypatch.setattr(tsb_mod, "_SINGLE_FORWARD_BYTES_CACHE", tsb_mod.weakref.WeakKeyDictionary())
    monkeypatch.setattr(deps_mod.deps, "_availability_cache", {})
    deps_mod.deps.clear_failed_cache()
    avail_mod._checker.clear_cache()
    try:
        yield
    finally:
        famex_logger.handlers[:] = saved_handlers
        famex_logger.level = saved_level
        famex_logger.propagate = saved_propagate
        _apply_ml_runtime(ml_snapshot)
        root_after = {
            p.name
            for p in _REPO_ROOT.iterdir()
            if p.name not in _IGNORED_ROOT_ENTRIES and not p.name.startswith(".coverage")
        }
        stray = sorted(root_after - root_before)
        if stray:
            pytest.fail(f"Test left stray files/directories in repo root: {stray}")

"""FAMEX: Fast Mechanistic Explorer using machine learning potentials.

Command-line and Python API for geometry optimization with ASE,
machine-learning potentials, and optional TBLite or PySCF.

Key features:

- Minima, transition-state, and reaction-path workflows
- Path strategies: NEB, CI-NEB, IRC, and interpolation
- TS strategies: local, interpolate, CI-NEB, DHS, and growing string
- Frequency analysis and thermochemistry
- Backends: UMA, AIMNet2, MACE, Orb, SO3LR, PET; optional TBLite and PySCF
- Geometry I/O via ASE (XYZ, CIF, PDB, and others); SMILES and PubChem inputs
- Mock calculator for tests without ML dependencies

See the :doc:`/USER_GUIDE` and the :doc:`/TUTORIALS` for usage examples; the
main entry point is :class:`~famex.core.explorer.Explorer`.
"""

from __future__ import annotations

import importlib
from typing import Any

from famex.utils.ml_warnings import install_runtime_ml_filters as _install_ml_filters

__version__ = "0.7.0"
__author__ = "FAMEX Development Team"

# Ensure headless operation by default to avoid GUI popups from ASE/matplotlib
import os as _os

_os.environ.setdefault("MPLBACKEND", "Agg")
# Some environments still try to connect to X; empty DISPLAY helps prevent that
_os.environ.setdefault("DISPLAY", "")
# Qt-based backends should also be disabled
_os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Quiet FairChem/torch/triton noise as soon as famex is imported (verbosity < 2).
_install_ml_filters(verbosity=0)

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    # core
    "Explorer": (f"{__name__}.core", "Explorer"),
    "PerformanceProfiler": (f"{__name__}.utils.profiler", "PerformanceProfiler"),
    # backends
    "deps": (f"{__name__}.backends", "deps"),
    "is_backend_available": (f"{__name__}.backends", "is_backend_available"),
    "get_available_backends": (f"{__name__}.backends", "get_available_backends"),
    "calculator_registry": (f"{__name__}.backends", "calculator_registry"),
    "create_calculator": (f"{__name__}.backends", "create_calculator"),
    # core types / IO
    "Geometry": (f"{__name__}.io.geometry", "Geometry"),
    "read_geometry": (f"{__name__}.io.geometry", "read_geometry"),
    "smiles_to_atoms": (f"{__name__}.embed.api", "smiles_to_atoms"),
    "smiles_pair_to_atoms": (f"{__name__}.embed.api", "smiles_pair_to_atoms"),
    "embed_smiles": (f"{__name__}.embed.api", "embed_smiles"),
    "embed_smiles_pair": (f"{__name__}.embed.api", "embed_smiles_pair"),
    "fetch_pubchem": (f"{__name__}.io.pubchem", "fetch_pubchem"),
    "write_geometry": (f"{__name__}.io.geometry", "write_geometry"),
    "read_gaussian_input": (f"{__name__}.io.geometry", "read_gaussian_input"),
    "PathManager": (f"{__name__}.io.path_manager", "PathManager"),
    "align_endpoints": (f"{__name__}.io.reaction", "align_endpoints"),
    "load_complex": (f"{__name__}.io.reaction", "load_complex"),
    # frequency analysis
    "FrequencyAnalysis": (f"{__name__}.analysis.frequency", "FrequencyAnalysis"),
    "HessianCalculator": (f"{__name__}.analysis.hessian", "HessianCalculator"),
    "ThermodynamicProperties": (
        f"{__name__}.analysis.frequency",
        "ThermodynamicProperties",
    ),
    # potentials / calculators
    "BasePotential": (f"{__name__}.potentials", "BasePotential"),
    "MockCalculator": (f"{__name__}.potentials", "MockCalculator"),
    "UMAPotential": (f"{__name__}.potentials.uma_potential", "UMAPotential"),
    "get_uma_calculator": (f"{__name__}.potentials", "get_uma_calculator"),
    "SO3LRPotential": (f"{__name__}.potentials.so3lr_potential", "SO3LRPotential"),
    "get_so3lr_calculator": (f"{__name__}.potentials", "get_so3lr_calculator"),
    "AIMNet2Potential": (f"{__name__}.potentials.aimnet2_potential", "AIMNet2Potential"),
    "get_aimnet2_calculator": (f"{__name__}.potentials", "get_aimnet2_calculator"),
    "MACEPotential": (f"{__name__}.potentials.mace_potential", "MACEPotential"),
    "get_mace_calculator": (f"{__name__}.potentials", "get_mace_calculator"),
    "OrbPotential": (f"{__name__}.potentials.orb_potential", "OrbPotential"),
    "get_orb_calculator": (f"{__name__}.potentials", "get_orb_calculator"),
    "PETPotential": (f"{__name__}.potentials.pet_potential", "PETPotential"),
    "get_pet_calculator": (f"{__name__}.potentials", "get_pet_calculator"),
    "TBLitePotential": (f"{__name__}.potentials.tblite_potential", "TBLitePotential"),
    "get_tblite_calculator": (f"{__name__}.potentials", "get_tblite_calculator"),
    "PySCFPotential": (f"{__name__}.potentials.pyscf_potential", "PySCFPotential"),
    "get_pyscf_calculator": (f"{__name__}.potentials", "get_pyscf_calculator"),
    # errors
    "FAMEXError": (f"{__name__}.core.exceptions", "FAMEXError"),
    "DependencyError": (f"{__name__}.core.exceptions", "DependencyError"),
    "BackendError": (f"{__name__}.core.exceptions", "BackendError"),
    # expose the cli package as a module object
    "cli": (f"{__name__}.cli", None),
}


def __getattr__(name: str) -> Any:
    try:
        mod_name, attr = _LAZY_IMPORTS[name]
    except KeyError:
        msg = f"module '{__name__}' has no attribute '{name}'"
        raise AttributeError(msg)

    module = importlib.import_module(mod_name)
    value = module if attr is None else getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AIMNet2Potential",
    "BackendError",
    # Base classes and registry
    "BasePotential",
    "DependencyError",
    # Core classes
    "Explorer",
    # Frequency analysis
    "FrequencyAnalysis",
    "Geometry",
    "HessianCalculator",
    "MACEPotential",
    "OrbPotential",
    "PETPotential",
    "PySCFPotential",
    "TBLitePotential",
    # Mock calculators
    "MockCalculator",
    "PathManager",
    "PerformanceProfiler",
    # Error classes
    "FAMEXError",
    "SO3LRPotential",
    "ThermodynamicProperties",
    # ML Potentials
    "UMAPotential",
    "calculator_registry",
    "create_calculator",
    "cli",
    # Backend management
    "deps",
    "is_backend_available",
    "get_available_backends",
    "get_aimnet2_calculator",
    "get_mace_calculator",
    "get_orb_calculator",
    "get_pet_calculator",
    "get_pyscf_calculator",
    "get_so3lr_calculator",
    "get_tblite_calculator",
    "get_uma_calculator",
    # I/O functions
    "read_geometry",
    "read_gaussian_input",
    "write_geometry",
    "smiles_to_atoms",
    "smiles_pair_to_atoms",
    "embed_smiles",
    "embed_smiles_pair",
    "fetch_pubchem",
    "align_endpoints",
    "load_complex",
]

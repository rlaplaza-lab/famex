"""FAMEX: Fast Mechanistic Explorer using machine learning potentials.

Command-line and Python API for geometry optimization with ASE,
machine-learning potentials, and optional TBLite or PySCF.

Key features:

- Minima, transition-state, and reaction-path workflows
- Minima strategies: local, interpolate, global (conformer search), and dock (SE(3) rigid docking)
- Path strategies: NEB, CI-NEB, IRC, and interpolation
- TS strategies: local, interpolate, CI-NEB, DHS, and growing string
- Frequency analysis and thermochemistry
- Backends: UMA, AIMNet2, MACE, Orb, SO3LR, PET; optional TBLite and PySCF
- Geometry I/O via ASE (non-periodic molecular formats: XYZ, PDB, Gaussian, and others); SMILES (pysmiles, RDKit, or MLIP homotopy) and PubChem inputs
- Mock calculator for tests without ML dependencies

See the :doc:`/USER_GUIDE` and the :doc:`/TUTORIALS` for usage examples; the
main entry point is :class:`~famex.core.explorer.Explorer`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from famex import cli
    from famex.analysis.frequency import FrequencyAnalysis
    from famex.analysis.hessian import HessianCalculator
    from famex.analysis.thermodynamics import ThermodynamicProperties
    from famex.backends import (
        calculator_registry,
        create_calculator,
        deps,
        get_available_backends,
        is_backend_available,
    )
    from famex.core import Explorer
    from famex.core.exceptions import (
        BackendError,
        ConfigurationError,
        DependencyError,
        DownloadError,
        FAMEXError,
        StrategyError,
        StrategyNotFoundError,
        TSValidationError,
    )
    from famex.dock import (
        DockResult,
        RigidDockConfig,
        dock_complex_mlip,
        dock_reaction_mlip,
    )
    from famex.embed.api import embed_smiles, smiles_pair_to_atoms, smiles_to_atoms
    from famex.embed.conformers import ConformerConfig, ConformerEnsemble, generate_conformers
    from famex.embed.mlip_embed import MLIPEmbedConfig, embed_with_mlip
    from famex.io.geometry import Geometry, read_gaussian_input, read_geometry, write_geometry
    from famex.io.path_manager import PathManager
    from famex.io.pubchem import fetch_pubchem
    from famex.io.reaction import align_endpoints, load_complex
    from famex.potentials import BasePotential, MockCalculator
    from famex.potentials.aimnet2_potential import AIMNet2Potential
    from famex.potentials.mace_potential import MACEPotential
    from famex.potentials.orb_potential import OrbPotential
    from famex.potentials.pet_potential import PETPotential
    from famex.potentials.pyscf_potential import PySCFPotential
    from famex.potentials.so3lr_potential import SO3LRPotential
    from famex.potentials.tblite_potential import TBLitePotential
    from famex.potentials.uma_potential import UMAPotential
    from famex.utils.profiler import PerformanceProfiler

__version__ = "0.9.2"
__author__ = "FAMEX Development Team"

# Ensure headless operation by default to avoid GUI popups from ASE/matplotlib
import os as _os

_os.environ.setdefault("MPLBACKEND", "Agg")
# Qt-based backends should also be headless when unset without forcing DISPLAY=""
_os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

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
    "embed_with_mlip": (f"{__name__}.embed.mlip_embed", "embed_with_mlip"),
    "MLIPEmbedConfig": (f"{__name__}.embed.mlip_embed", "MLIPEmbedConfig"),
    "ConformerConfig": (f"{__name__}.embed.conformers", "ConformerConfig"),
    "ConformerEnsemble": (f"{__name__}.embed.conformers", "ConformerEnsemble"),
    "generate_conformers": (f"{__name__}.embed.conformers", "generate_conformers"),
    "DockResult": (f"{__name__}.dock.rigid_dock", "DockResult"),
    "RigidDockConfig": (f"{__name__}.dock.rigid_dock", "RigidDockConfig"),
    "dock_complex_mlip": (f"{__name__}.dock.rigid_dock", "dock_complex_mlip"),
    "dock_reaction_mlip": (f"{__name__}.dock.rigid_dock", "dock_reaction_mlip"),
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
        f"{__name__}.analysis.thermodynamics",
        "ThermodynamicProperties",
    ),
    # potentials / calculators
    "BasePotential": (f"{__name__}.potentials", "BasePotential"),
    "MockCalculator": (f"{__name__}.potentials", "MockCalculator"),
    "UMAPotential": (f"{__name__}.potentials.uma_potential", "UMAPotential"),
    "SO3LRPotential": (f"{__name__}.potentials.so3lr_potential", "SO3LRPotential"),
    "AIMNet2Potential": (f"{__name__}.potentials.aimnet2_potential", "AIMNet2Potential"),
    "MACEPotential": (f"{__name__}.potentials.mace_potential", "MACEPotential"),
    "OrbPotential": (f"{__name__}.potentials.orb_potential", "OrbPotential"),
    "PETPotential": (f"{__name__}.potentials.pet_potential", "PETPotential"),
    "TBLitePotential": (f"{__name__}.potentials.tblite_potential", "TBLitePotential"),
    "PySCFPotential": (f"{__name__}.potentials.pyscf_potential", "PySCFPotential"),
    # errors
    "FAMEXError": (f"{__name__}.core.exceptions", "FAMEXError"),
    "DependencyError": (f"{__name__}.core.exceptions", "DependencyError"),
    "DownloadError": (f"{__name__}.core.exceptions", "DownloadError"),
    "BackendError": (f"{__name__}.core.exceptions", "BackendError"),
    "ConfigurationError": (f"{__name__}.core.exceptions", "ConfigurationError"),
    "StrategyError": (f"{__name__}.core.exceptions", "StrategyError"),
    "StrategyNotFoundError": (f"{__name__}.core.exceptions", "StrategyNotFoundError"),
    "TSValidationError": (f"{__name__}.core.exceptions", "TSValidationError"),
    # expose the cli package as a module object
    "cli": (f"{__name__}.cli", None),
}


def __getattr__(name: str) -> Any:
    from famex.utils.validation import lazy_module_getattr

    return lazy_module_getattr(__name__, _LAZY_IMPORTS, name, globals())


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AIMNet2Potential",
    "BackendError",
    "BasePotential",
    "ConfigurationError",
    "ConformerConfig",
    "ConformerEnsemble",
    "DependencyError",
    "DockResult",
    "DownloadError",
    "Explorer",
    "FAMEXError",
    "FrequencyAnalysis",
    "Geometry",
    "HessianCalculator",
    "MACEPotential",
    "MLIPEmbedConfig",
    "MockCalculator",
    "OrbPotential",
    "PETPotential",
    "PathManager",
    "PerformanceProfiler",
    "PySCFPotential",
    "RigidDockConfig",
    "SO3LRPotential",
    "StrategyError",
    "StrategyNotFoundError",
    "TBLitePotential",
    "TSValidationError",
    "ThermodynamicProperties",
    "UMAPotential",
    "align_endpoints",
    "calculator_registry",
    "cli",
    "create_calculator",
    "deps",
    "dock_complex_mlip",
    "dock_reaction_mlip",
    "embed_smiles",
    "embed_with_mlip",
    "fetch_pubchem",
    "generate_conformers",
    "get_available_backends",
    "is_backend_available",
    "load_complex",
    "read_gaussian_input",
    "read_geometry",
    "smiles_pair_to_atoms",
    "smiles_to_atoms",
    "write_geometry",
]

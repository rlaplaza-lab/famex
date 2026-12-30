"""Declarative backend specifications and constants for FAMEX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Pure-stdlib defaults shared with CLI startup (avoiding eager numpy/ase/scipy imports).
DEFAULT_CHARGE: int = 0
DEFAULT_MULTIPLICITY: int = 1
DEFAULT_SYMMETRY_TOLERANCE: float = 1e-3
STANDARD_TEMPERATURE_K: float = 298.15

EmbedderName = Literal["pysmiles", "rdkit", "mlip"]
EMBEDDERS: tuple[EmbedderName, ...] = ("pysmiles", "rdkit", "mlip")
DEFAULT_EMBEDDER: EmbedderName = "pysmiles"

BACKEND_GENERIC = "generic"
BACKEND_MOCK = "mock"
BACKEND_AIMNET2 = "aimnet2"
BACKEND_UMA = "uma"
BACKEND_MACE = "mace"
BACKEND_SO3LR = "so3lr"
BACKEND_ORB = "orb"
BACKEND_TBLITE = "tblite"
BACKEND_PET = "pet"
BACKEND_PYSCF = "pyscf"

DEFAULT_MOCK_MODEL = "mock-model"
DEFAULT_AIMNET2_MODEL = "aimnet2"
DEFAULT_UMA_MODEL = "uma-s-1p2"
DEFAULT_UMA_TASK = "omol"
# oc22/oc25 need UMA-1.2+ checkpoints; fine-tunes use model_name (not allowlisted).
UMA_TASKS = ("omol", "omat", "omc", "oc20", "oc25", "odac", "oc22")
DEFAULT_MACE_MODEL = "mace-omol-0"
DEFAULT_MACE_SIZE = "medium"
DEFAULT_ORB_MODEL = "orb-v3-conservative-omol"
DEFAULT_SO3LR_MODEL = "so3lr-small"
DEFAULT_PET_MODEL = "pet-mad-s"
DEFAULT_PET_VERSION = "latest"
DEFAULT_TBLITE_MODEL = "GFN2-xTB"
DEFAULT_TBLITE_INITIAL_GUESS = "sad"
DEFAULT_PYSCF_MODEL = "b3lyp-d3bj/def2-svp"
FAIRCHEM_INSTALL = "fairchem-core>=2.27.0"
ORB_INSTALL = "orb-models>=0.7.0"


@dataclass(frozen=True)
class BackendSpec:
    """Declarative metadata for a FAMEX calculator backend."""

    name: str
    module: str
    cls_name: str
    default_model: str
    is_ml: bool = True
    cpu_only: bool = False
    supports_model_path: bool = False
    requirements: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    import_module: str = ""
    install_cmd: str = ""

    def __post_init__(self) -> None:
        for field_name in ("name", "module", "cls_name", "default_model"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"BackendSpec.{field_name} must be a non-empty string")
        if len(self.requirements) != len(self.packages):
            raise ValueError(
                f"BackendSpec '{self.name}' requirements ({len(self.requirements)}) and "
                f"packages ({len(self.packages)}) must have equal length"
            )
        if self.name != BACKEND_MOCK and not self.install_cmd.strip():
            raise ValueError(f"BackendSpec '{self.name}' must define a non-empty install_cmd")


BACKEND_SPECS: tuple[BackendSpec, ...] = (
    BackendSpec(
        name=BACKEND_MOCK,
        module="famex.potentials.mock_potential",
        cls_name="MockCalculator",
        default_model=DEFAULT_MOCK_MODEL,
        is_ml=False,
    ),
    BackendSpec(
        name=BACKEND_AIMNET2,
        module="famex.potentials.aimnet2_potential",
        cls_name="AIMNet2Potential",
        default_model=DEFAULT_AIMNET2_MODEL,
        supports_model_path=True,
        requirements=("aimnet", "torch"),
        packages=("aimnet", "torch"),
        import_module="aimnet",
        install_cmd="famex[aimnet]",
    ),
    BackendSpec(
        name=BACKEND_MACE,
        module="famex.potentials.mace_potential",
        cls_name="MACEPotential",
        default_model=DEFAULT_MACE_MODEL,
        requirements=("mace", "torch"),
        packages=("mace-torch", "torch"),
        import_module="mace.calculators",
        install_cmd="mace-torch",
    ),
    BackendSpec(
        name=BACKEND_UMA,
        module="famex.potentials.uma_potential",
        cls_name="UMAPotential",
        default_model=DEFAULT_UMA_MODEL,
        requirements=("fairchem", "torch"),
        packages=("fairchem-core", "torch"),
        import_module="fairchem.core",
        install_cmd=f'"{FAIRCHEM_INSTALL}"',
    ),
    BackendSpec(
        name=BACKEND_SO3LR,
        module="famex.potentials.so3lr_potential",
        cls_name="SO3LRPotential",
        default_model=DEFAULT_SO3LR_MODEL,
        requirements=("so3lr", "jax"),
        packages=("so3lr", "jax"),
        import_module="so3lr",
        install_cmd="so3lr",
    ),
    BackendSpec(
        name=BACKEND_ORB,
        module="famex.potentials.orb_potential",
        cls_name="OrbPotential",
        default_model=DEFAULT_ORB_MODEL,
        requirements=("orb_models", "torch"),
        packages=("orb-models", "torch"),
        import_module="orb_models.forcefield.inference.calculator",
        install_cmd=f'"{ORB_INSTALL}"',
    ),
    BackendSpec(
        name=BACKEND_TBLITE,
        module="famex.potentials.tblite_potential",
        cls_name="TBLitePotential",
        default_model=DEFAULT_TBLITE_MODEL,
        is_ml=False,
        cpu_only=True,
        requirements=("tblite",),
        packages=("tblite",),
        import_module="tblite.ase",
        install_cmd="tblite",
    ),
    BackendSpec(
        name=BACKEND_PET,
        module="famex.potentials.pet_potential",
        cls_name="PETPotential",
        default_model=DEFAULT_PET_MODEL,
        supports_model_path=True,
        requirements=("upet", "torch"),
        packages=("upet", "torch"),
        import_module="upet",
        install_cmd="upet",
    ),
    BackendSpec(
        name=BACKEND_PYSCF,
        module="famex.potentials.pyscf_potential",
        cls_name="PySCFPotential",
        default_model=DEFAULT_PYSCF_MODEL,
        is_ml=False,
        cpu_only=True,
        requirements=("pyscf",),
        packages=("pyscf",),
        import_module="pyscf",
        install_cmd="famex[pyscf]",
    ),
)

ALL_BACKENDS: tuple[str, ...] = tuple(spec.name for spec in BACKEND_SPECS)
ML_BACKENDS: tuple[str, ...] = tuple(spec.name for spec in BACKEND_SPECS if spec.is_ml)
CPU_ONLY_BACKENDS: frozenset[str] = frozenset(spec.name for spec in BACKEND_SPECS if spec.cpu_only)
FORBIDDEN_BACKENDS_FOR_TS: frozenset[str] = frozenset({BACKEND_MOCK})
MODEL_PATH_BACKENDS: frozenset[str] = frozenset(
    spec.name for spec in BACKEND_SPECS if spec.supports_model_path
)
DEFAULT_MODELS: dict[str, str] = {spec.name: spec.default_model for spec in BACKEND_SPECS}
BACKEND_CLASSES: dict[str, tuple[str, str]] = {
    spec.name: (spec.module, spec.cls_name) for spec in BACKEND_SPECS
}
BACKEND_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    spec.name: spec.requirements for spec in BACKEND_SPECS
}
BACKEND_PACKAGE_NAMES: dict[str, tuple[str, ...]] = {
    spec.name: spec.packages for spec in BACKEND_SPECS if spec.packages
}

# Pip install argument after ``pip install `` (package fragment).
INSTALL_COMMANDS: dict[str, str] = {
    "torch": "torch",
    "torch_sim": "torch-sim-atomistic",
    "torch-sim": "torch-sim-atomistic",
    "torch-sim-atomistic": "torch-sim-atomistic",
    "pysmiles": "pysmiles",
    "rdkit": "famex[rdkit]",
    "pyscf_dispersion": "pyscf-dispersion",
    **{
        key: spec.install_cmd
        for spec in BACKEND_SPECS
        if spec.install_cmd
        for key in (spec.name, *spec.requirements[:1])
    },
}

BACKEND_FULL_INSTALL_COMMANDS: dict[str, str] = {
    BACKEND_SO3LR: (
        "git clone https://github.com/general-molecular-simulations/so3lr.git"
        " && cd so3lr && pip install ."
    ),
}


def normalize_backend_name(name: str) -> str:
    """Return canonical lowercase stripped backend identifier."""
    return name.strip().lower()


def install_package_spec(name: str) -> str:
    """Return pip package spec for ``name``."""
    key = normalize_backend_name(name)
    return INSTALL_COMMANDS.get(key, key)


def format_install_command(name: str) -> str:
    """Format a user-facing install command for a backend or dependency."""
    key = normalize_backend_name(name)
    if key == BACKEND_MOCK:
        return "built-in (no installation required)"
    if key in BACKEND_FULL_INSTALL_COMMANDS:
        return BACKEND_FULL_INSTALL_COMMANDS[key]
    return f"pip install {install_package_spec(key)}"

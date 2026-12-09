"""AIMNET2 Machine Learning Potential integration for ASE.

This module implements a native AIMNet2 calculator without external dependencies
for legacy TorchScript checkpoints, plus an optional path through the official
``aimnet`` package for newer families (2025 / NSE / rxn).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, assert_never

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.cache import download_and_cache_model
from famex.backends.constants import BACKEND_AIMNET2, format_install_command
from famex.backends.dependencies import deps
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import (
    PathSecurityError,
    has_unsafe_components,
    is_safe_relative_path,
    validate_safe_path,
)

if TYPE_CHECKING:
    from ase import Atoms

logger = get_famex_logger(__name__)

# Lazy torch import - will be None until needed
_torch = None

# One-time warning when closed-shell models are used with mult > 1.
_CLOSED_SHELL_MULT_WARNED = False

Aimnet2BackendKind = Literal["torchscript", "aimnet"]

# HCNO only for aimnet2-rxn.
_RXN_ALLOWED_NUMBERS = frozenset({1, 6, 7, 8})

# Package-model aliases and ensemble-member prefixes (official aimnet package).
_AIMNET_PACKAGE_ALIASES: dict[str, str] = {
    "aimnet2-2025": "aimnet2-2025",
    "aimnet2_2025": "aimnet2-2025",
    "aimnet2-nse": "aimnet2-nse",
    "aimnet2nse": "aimnet2-nse",
    "aimnet2-rxn": "aimnet2-rxn",
    "aimnet2rxn": "aimnet2-rxn",
    "aimnet2_rxn": "aimnet2-rxn",
}

_AIMNET_PACKAGE_PREFIXES: tuple[str, ...] = (
    "aimnet2-nse_",
    "aimnet2-rxn_",
    "aimnet2-b973c-2025-",
    "aimnet2_b973c_2025_d3_",
    "aimnet2nse_",
    "aimnet2_rxn_",
)


def _get_torch() -> Any:
    """Get torch module, importing it lazily."""
    global _torch
    if _torch is None:
        _torch = deps.require("torch", purpose="AIMNet2 calculations")
    return _torch


# Create a module-level torch that's lazy
class _LazyTorch:
    """Lazy proxy for torch module to defer import until needed."""

    def __getattr__(self, name: str) -> Any:
        torch = _get_torch()
        return getattr(torch, name)


torch = _LazyTorch()

# Model registry - mapping model names to TorchScript zoo download paths
MODEL_REGISTRY = {
    "aimnet2": "aimnet2/aimnet2_wb97m_0",
    "aimnet2_wb97m": "aimnet2/aimnet2_wb97m_0",
    "aimnet2_b973c": "aimnet2/aimnet2_b973c_0",
    "aimnet2-qr": "aimnet2-qr/aimnet2-qr_b97md4_qzvp_2",
}


def _canonical_package_alias(model_name: str) -> str | None:
    """Return the canonical aimnet package alias, or None if not a package model."""
    if model_name in _AIMNET_PACKAGE_ALIASES:
        return _AIMNET_PACKAGE_ALIASES[model_name]
    for prefix in _AIMNET_PACKAGE_PREFIXES:
        if model_name.startswith(prefix):
            return model_name
    return None


def is_aimnet_package_model(model_name: str) -> bool:
    """Return True if *model_name* loads through the official aimnet package."""
    return _canonical_package_alias(model_name) is not None


def is_aimnet2_rxn_model(model_name: str) -> bool:
    """Return True if *model_name* is an AIMNet2-rxn family alias."""
    canonical = _canonical_package_alias(model_name)
    if canonical is None:
        return False
    lowered = canonical.lower()
    return lowered == "aimnet2-rxn" or lowered.startswith(("aimnet2-rxn_", "aimnet2_rxn_"))


def is_closed_shell_aimnet2_model(model_name: str) -> bool:
    """Return True for AIMNet2 families that lack open-shell (NSE) channels."""
    canonical = _canonical_package_alias(model_name)
    if canonical is None:
        return True  # TorchScript zoo models are closed-shell.
    lowered = canonical.lower()
    return not (lowered == "aimnet2-nse" or lowered.startswith(("aimnet2-nse_", "aimnet2nse")))


def resolve_aimnet2_backend(model_name: str) -> tuple[Aimnet2BackendKind, str]:
    """Resolve to ``("aimnet", alias)`` or ``("torchscript", path)``."""
    canonical = _canonical_package_alias(model_name)
    if canonical is not None:
        return "aimnet", canonical
    return "torchscript", get_model_path(model_name)


def validate_aimnet2_rxn_system(charge: float | int, atomic_numbers: Sequence[int]) -> None:
    """Raise ``ValueError`` if the system is outside AIMNet2-rxn scope."""
    if int(charge) != 0:
        msg = (
            "aimnet2-rxn only supports net-neutral systems (zwitterions OK). "
            "For ions, use --model-name aimnet2 or aimnet2-nse."
        )
        raise ValueError(msg)
    bad = sorted({int(z) for z in atomic_numbers if int(z) not in _RXN_ALLOWED_NUMBERS})
    if bad:
        msg = (
            "aimnet2-rxn only supports elements H, C, N, O "
            f"(atomic numbers {{1, 6, 7, 8}}); found unsupported numbers {bad}. "
            "For broader elements use --model-name aimnet2 or aimnet2-nse."
        )
        raise ValueError(msg)


def warn_closed_shell_mult(model_name: str, mult: int) -> None:
    """Warn once when a closed-shell AIMNet2 model is used with mult > 1."""
    global _CLOSED_SHELL_MULT_WARNED
    if mult <= 1 or _CLOSED_SHELL_MULT_WARNED or not is_closed_shell_aimnet2_model(model_name):
        return
    _CLOSED_SHELL_MULT_WARNED = True
    logger.warning(
        "AIMNet2 model '%s' is closed-shell and ignores spin channels; "
        "for open-shell systems (mult > 1) use --model-name aimnet2-nse.",
        model_name,
    )


def _validate_local_model_path(model_path: str) -> str:
    """Validate a user-supplied local AIMNet2 checkpoint path."""
    if has_unsafe_components(model_path):
        msg = f"Unsafe model path detected (path traversal attempt): {model_path}"
        raise PathSecurityError(msg)
    if not is_safe_relative_path(model_path):
        if os.path.isabs(model_path):
            msg = f"Absolute paths not allowed for model: {model_path}"
            raise PathSecurityError(msg)
        raise PathSecurityError(f"Unsafe relative model path: {model_path}")
    resolved = validate_safe_path(
        model_path,
        base_dir=os.getcwd(),
        must_exist=True,
        allow_absolute=False,
    )
    if not resolved.is_file():
        raise ValueError(f"Model path is not a file: {model_path}")
    return str(resolved)


def get_model_path(model_name: str) -> str:
    """Get the path to a model file, downloading if necessary.

    Parameters
    ----------
    model_name : str
        Name of the model or path to model file

    Returns
    -------
    str
        Path to the model file

    Notes
    -----
    If model_name is a file path, returns it directly. Otherwise, looks up
    the model in the registry and downloads it if necessary.

    """
    if has_unsafe_components(model_name):
        msg = f"Unsafe model path detected (path traversal attempt): {model_name}"
        raise PathSecurityError(msg)

    # Security check: reject path traversal attempts and absolute paths
    if not is_safe_relative_path(model_name):
        if os.path.isabs(model_name):
            msg = f"Absolute paths not allowed for model: {model_name}"
            raise PathSecurityError(msg)
        raise PathSecurityError(f"Unsafe relative model path: {model_name}")

    # Direct local file path (validated against cwd to reject escaping symlinks)
    if os.path.exists(model_name) or os.path.islink(model_name):
        resolved = validate_safe_path(
            model_name,
            base_dir=os.getcwd(),
            must_exist=True,
            allow_absolute=False,
        )
        if resolved.is_file():
            logger.info("Found model file: %s", resolved)
            return str(resolved)
        raise ValueError(f"Model path is not a file: {model_name}")

    package_alias = _canonical_package_alias(model_name)
    if package_alias is not None:
        install = format_install_command("aimnet")
        msg = (
            f"Model '{model_name}' requires the official aimnet package "
            f"(not the TorchScript model zoo). Install with: {install}."
        )
        raise ValueError(msg)

    # Restrict remote downloads to known MODEL_REGISTRY entries
    if model_name not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        msg = (
            f"Unknown AIMNet2 model '{model_name}'. "
            f"Valid TorchScript models: {valid} (or provide a local .jpt file)."
        )
        raise ValueError(msg)

    model_path = MODEL_REGISTRY[model_name]

    # Add .jpt extension if needed
    if not model_path.endswith(".jpt"):
        model_path = model_path + ".jpt"

    cache_key = f"aimnet2/{model_path}"
    model_url = f"https://github.com/zubatyuk/aimnet-model-zoo/raw/main/{model_path}"
    cached_path = download_and_cache_model(cache_key, model_url)
    logger.info("Using AIMNet2 model at %s", cached_path)
    return str(cached_path)


def maybe_pad_dim0(a: Any, n: int, value: float = 0.0) -> Any:
    """Pad tensor in dimension 0 if needed (from aimnet2calc)."""
    _shape_diff = n - a.shape[0]
    if _shape_diff not in {0, 1}:
        raise ValueError(f"Invalid shape difference for pad: {_shape_diff}")
    if _shape_diff == 1:
        a = pad_dim0(a, value=value)
    return a


def pad_dim0(a: Any, value: float = 0.0) -> Any:
    """Pad tensor in dimension 0 (from aimnet2calc)."""
    shapes = [0] * ((a.ndim - 1) * 2) + [0, 1]
    return torch.nn.functional.pad(a, shapes, mode="constant", value=value)


def maybe_unpad_dim0(a: Any, n: int) -> Any:
    """Unpad tensor in dimension 0 if needed (from aimnet2calc)."""
    _shape_diff = a.shape[0] - n
    if _shape_diff not in {0, 1}:
        raise ValueError(f"Invalid shape difference for unpad: {_shape_diff}")
    if _shape_diff == 1:
        a = a[:-1]
    return a


def generate_neighbor_list_numpy(
    positions: np.ndarray,
    cutoff: float,
    max_neighbors: int = 128,
    mol_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Fallback neighbor list generation using numpy."""
    n_atoms = len(positions)
    if n_atoms == 0:
        return np.full((1, 0), 0, dtype=np.int64)

    # Calculate pairwise distances
    distances = np.linalg.norm(positions[:, np.newaxis, :] - positions[np.newaxis, :, :], axis=2)

    # Find neighbors within cutoff, excluding self-interactions via diagonal mask
    neighbors = (distances < cutoff) & ~np.eye(n_atoms, dtype=bool)
    if mol_idx is not None:
        mol_arr = np.asarray(mol_idx)
        neighbors &= mol_arr[:, np.newaxis] == mol_arr[np.newaxis, :]

    # Count neighbors for each atom
    neighbor_counts = np.sum(neighbors, axis=1)
    max_nb_actual = int(np.max(neighbor_counts)) if len(neighbor_counts) > 0 else 0
    if max_nb_actual > max_neighbors:
        logger.warning(
            "Atom has %d neighbors within cutoff %.2f A (exceeds max_neighbors=%d); "
            "keeping closest %d neighbors.",
            max_nb_actual,
            cutoff,
            max_neighbors,
            max_neighbors,
        )
    max_nb = min(max_neighbors, max_nb_actual)

    # Create dense neighbor matrix with padding (N+1 x max_nb)
    nbmat = np.full((n_atoms + 1, max_nb), n_atoms, dtype=np.int64)

    for i in range(n_atoms):
        neighbor_indices = np.where(neighbors[i])[0]
        if len(neighbor_indices) > max_nb:
            order = np.argsort(distances[i, neighbor_indices])
            neighbor_indices = neighbor_indices[order[:max_nb]]
        n_neighbors = len(neighbor_indices)
        if n_neighbors > 0:
            nbmat[i, :n_neighbors] = neighbor_indices

    return nbmat


class NativeAIMNet2Calculator:
    """Native AIMNet2 calculator implementation."""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        deps.require("torch", purpose="AIMNet2 calculations")

        # torch is now available globally as a lazy import

        self.device = device
        self.model = torch.jit.load(model_path, map_location=device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.cutoff = self.model.cutoff

        # Check for long-range Coulomb support
        self.lr = hasattr(self.model, "cutoff_lr")
        self.cutoff_lr = getattr(self.model, "cutoff_lr", float("inf"))

        # Input/output key specifications
        self.keys_in = {
            "coord": torch.float,
            "numbers": torch.int,
            "charge": torch.float,
        }
        self.keys_in_optional = {
            "mult": torch.float,
            "mol_idx": torch.int,
            "nbmat": torch.int,
            "cell": torch.float,
        }
        self.keys_out = ["energy", "charges", "forces"]
        self.atom_feature_keys = ["coord", "numbers", "charges", "forces"]

    def to_input_tensors(self, data: dict[str, Any]) -> dict[str, Any]:
        """Convert input data to PyTorch tensors."""
        ret = {}

        # Required keys
        for k in self.keys_in:
            if k not in data:
                msg = f"Missing required key '{k}' in input data"
                raise ValueError(msg)
            ret[k] = torch.as_tensor(data[k], device=self.device, dtype=self.keys_in[k]).detach()

        # Optional keys
        for k in self.keys_in_optional:
            if k in data and data[k] is not None:
                ret[k] = torch.as_tensor(
                    data[k],
                    device=self.device,
                    dtype=self.keys_in_optional[k],
                ).detach()

        # Ensure scalar tensors have shape (1,)
        for k, v in ret.items():
            if v.ndim == 0:
                ret[k] = v.unsqueeze(0)

        return ret

    def make_nbmat(self, data: dict[str, Any]) -> dict[str, Any]:
        """Generate neighbor lists following AIMNet2 repo logic."""
        # No PBC support in our implementation.
        #
        # IMPORTANT: AIMNet2 must work on very new GPUs where optional CUDA extensions
        # (e.g., torch_cluster) may not ship compatible kernels yet. To keep the backend
        # robust, we default to a pure-NumPy neighbor list (O(N^2), but small molecules
        # make this fine for BH28). If torch_cluster is available and working, users can
        # still benefit elsewhere, but we won't require it for correctness.
        if "nbmat" not in data:
            coord_cpu = data["coord"].detach().cpu().numpy()
            mol_idx_cpu = data["mol_idx"].detach().cpu().numpy() if "mol_idx" in data else None
            nbmat_np = generate_neighbor_list_numpy(
                coord_cpu,
                float(self.cutoff),
                max_neighbors=128,
                mol_idx=mol_idx_cpu,
            )
            data["nbmat"] = torch.as_tensor(
                nbmat_np,
                device=self.device,
                dtype=torch.int32,
            )

            # Generate long-range neighbor list if model has long-range capabilities
            if self.lr:
                if "nbmat_lr" not in data:
                    nbmat_lr_np = generate_neighbor_list_numpy(
                        coord_cpu,
                        float(self.cutoff_lr),
                        max_neighbors=1024,
                        mol_idx=mol_idx_cpu,
                    )
                    data["nbmat_lr"] = torch.as_tensor(
                        nbmat_lr_np,
                        device=self.device,
                        dtype=torch.int32,
                    )
                data["cutoff_lr"] = torch.tensor(self.cutoff_lr, device=self.device)

        return data

    def prepare_mol_idx(self, data: dict[str, Any]) -> dict[str, Any]:
        """Prepare molecule index for single molecule."""
        if "mol_idx" not in data:
            n_atoms = data["coord"].shape[0]
            data["mol_idx"] = torch.zeros(n_atoms, device=self.device, dtype=torch.int64)
        return data

    def pad_input(self, data: dict[str, Any]) -> dict[str, Any]:
        """Pad input tensors to match neighbor matrix dimensions using AIMNet2 logic."""
        if "nbmat" in data:
            N = data["nbmat"].shape[0]  # This includes the padding row, so it's N+1
            # Pad coord, numbers, and mol_idx to match the neighbor matrix size
            data["coord"] = maybe_pad_dim0(data["coord"], N)
            data["numbers"] = maybe_pad_dim0(data["numbers"], N)
            # For mol_idx, pad with the last molecule index
            last_mol_idx = int(data["mol_idx"][-1].item()) if data["mol_idx"].numel() > 0 else 0
            data["mol_idx"] = maybe_pad_dim0(data["mol_idx"], N, value=last_mol_idx)

        return data

    def unpad_output(self, data: dict[str, Any], original_n_atoms: int) -> dict[str, Any]:
        """Remove padding from output tensors using AIMNet2 logic."""
        for k in self.atom_feature_keys:
            if k in data:
                data[k] = maybe_unpad_dim0(data[k], original_n_atoms)
        return data

    def _run_model(
        self,
        data: dict[str, Any],
        forces: bool = False,
        create_graph: bool = False,
    ) -> tuple[dict[str, Any], Any | None]:
        """Run the AIMNet2 inference pipeline and optionally compute forces."""
        # Store original number of atoms for unpadding later
        original_n_atoms = len(data["coord"]) if "coord" in data else 0

        data = self.to_input_tensors(data)
        data = self.prepare_mol_idx(data)
        data = self.make_nbmat(data)
        data = self.pad_input(data)

        padded_coord: Any | None = None
        if forces:
            data["coord"].requires_grad_(True)
            padded_coord = data["coord"]
            with torch.jit.optimized_execution(False):
                data = self.model(data)
            energy = data["energy"].sum()
            grad = torch.autograd.grad(energy, padded_coord, create_graph=create_graph)[0]
            data["forces"] = -grad
        else:
            with torch.no_grad(), torch.jit.optimized_execution(False):
                data = self.model(data)

        data = self.unpad_output(data, original_n_atoms)
        return data, padded_coord

    def calculate_hessian(self, data: dict[str, Any]) -> dict[str, Any]:
        """Calculate the analytical Hessian using double-backward autograd.

        Returns input dict updated with ``hessian`` (3N x 3N torch Tensor, eV/A^2).
        """
        data, padded_coord = self._run_model(data, forces=True, create_graph=True)

        forces = data["forces"]
        n = forces.shape[0]
        nf = 3 * n

        forces_flat = forces.reshape(-1)
        rows = []
        for i in range(nf):
            (g,) = torch.autograd.grad(
                forces_flat[i].sum(),
                padded_coord,
                retain_graph=(i < nf - 1),
                allow_unused=True,
            )
            if g is None:
                g = torch.zeros_like(padded_coord)
            rows.append((-g[:n]).detach().reshape(-1))

        data["hessian"] = torch.stack(rows).detach()
        return data

    def __call__(
        self,
        data: dict[str, Any],
        forces: bool = False,
        hessian: bool = False,
    ) -> dict[str, Any]:
        """Calculate energy and optionally forces / Hessian.

        Parameters
        ----------
        data : dict
            Input data with keys 'coord', 'numbers', 'charge', optionally 'mult'
        forces : bool
            Whether to calculate forces
        hessian : bool
            Whether to calculate the analytical Hessian (forces implied)

        Returns
        -------
        dict
            Results with 'energy' and optionally 'forces' and 'hessian'
        """
        if hessian:
            data = self.calculate_hessian(data)
        elif forces:
            data, _ = self._run_model(data, forces=True, create_graph=False)
        else:
            data, _ = self._run_model(data, forces=False, create_graph=False)

        out_keys = list(self.keys_out)
        if hessian:
            out_keys.append("hessian")

        result: dict[str, Any] = {}
        for k, v in data.items():
            if k in out_keys:
                result[k] = v.detach() if hasattr(v, "detach") else v

        return result


class AIMNet2Potential(BasePotential):
    """ASE Calculator interface for AIMNET2 neural network potential.

    AIMNET2 provides accurate and versatile neural network potentials for
    molecular property prediction and geometry optimization, excelling at
    modeling neutral, charged, organic, and elemental-organic systems.

    Legacy aliases (``aimnet2``, ``aimnet2_wb97m``, ``aimnet2_b973c``,
    ``aimnet2-qr``) load TorchScript checkpoints with torch only. Newer
    families (``aimnet2-2025``, ``aimnet2-nse``, ``aimnet2-rxn``) require the
    official ``aimnet`` package (``pip install famex[aimnet]``).

    Parameters
    ----------
    model_name : str, default "aimnet2"
        Name/path of AIMNET2 model to use
    device : str, optional
        Device for computations ('cpu', 'cuda'). Auto-detected if None.
    charge : int, default 0
        Total charge of the system
    mult : int, default 1
        Spin multiplicity (2S + 1)
    **kwargs
        Additional arguments passed to BasePotential

    """

    def __init__(
        self,
        model_name: str = "aimnet2",
        device: str | None = None,
        charge: int | None = None,
        mult: int | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
        model_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize AIMNET2 potential calculator.

        Parameters
        ----------
        model_name : str, default "aimnet2"
            Name/path of AIMNET2 model to use
        device : str, optional
            Device for computations ('cpu', 'cuda'). Auto-detected if None.
        charge : int, optional
            Explicit total molecular charge (overrides ``atoms.info``)
        mult : int, optional
            Explicit spin multiplicity (overrides ``atoms.info``)
        default_charge : int, default 0
            Fallback charge when neither explicit ``charge`` nor ``atoms.info`` is set
        default_spin : int, default 1
            Fallback spin multiplicity when neither explicit ``mult`` nor ``atoms.info`` is set
        model_path : str, optional
            Safe relative path to a local TorchScript checkpoint file (``.jpt``)
        **kwargs
            Additional arguments passed to parent Calculator

        """
        deps.require("torch", purpose="AIMNet2 potentials")

        if model_path is not None:
            if has_unsafe_components(model_path):
                raise PathSecurityError(
                    f"Unsafe model path detected (path traversal attempt): {model_path}"
                )
            if not is_safe_relative_path(model_path):
                if os.path.isabs(model_path):
                    raise PathSecurityError(f"Absolute paths not allowed for model: {model_path}")
                raise PathSecurityError(f"Unsafe relative model path: {model_path}")

        self._calc: Any | None = None
        self._uses_aimnet_package = False
        self._batch_probe_failed = False
        self.charge = charge
        self.mult = mult
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)
        self.model_path = model_path

        super().__init__(
            backend=BACKEND_AIMNET2,
            model_name=model_name,
            device=device,
            **kwargs,
        )

    # ASE-compatible properties (class attribute like other potentials)
    implemented_properties = ["energy", "forces", "hessian"]

    def _sync_package_charge_mult(self, atoms: Atoms | None = None) -> None:
        """Push resolved charge/mult onto atoms.info and AIMNet2ASE."""
        calc = self._calc
        if not self._uses_aimnet_package or calc is None:
            return
        target = atoms if atoms is not None else self.atoms
        charge, mult = self._resolve_charge_mult(target)
        if target is not None:
            target.info["charge"] = charge
            target.info["spin"] = mult
            target.info["mult"] = mult
        calc.set_charge(charge)
        calc.set_mult(mult)

    def _validate_system_for_model(self, atoms: Atoms) -> None:
        """Reject systems outside the selected model's scope (e.g. aimnet2-rxn)."""
        name = self.model_name or BACKEND_AIMNET2
        if is_aimnet2_rxn_model(name):
            charge, _mult = self._resolve_charge_mult(atoms)
            validate_aimnet2_rxn_system(charge, atoms.numbers)

    def _prepare_evaluation(self, atoms: Atoms | None = None) -> Atoms:
        """Load calculator, validate scope, sync charge/mult; return atoms."""
        if atoms is not None:
            self.atoms = atoms
        self.ensure_loaded()
        if self.atoms is None:
            msg = "No atoms provided for AIMNet2 calculation"
            raise ValueError(msg)
        self._validate_system_for_model(self.atoms)
        if self._uses_aimnet_package:
            self._sync_package_charge_mult(self.atoms)
        else:
            _charge, mult = self._resolve_charge_mult(self.atoms)
            warn_closed_shell_mult(self.model_name or BACKEND_AIMNET2, mult)
        return self.atoms

    def _load_calculator(self) -> None:
        """Load TorchScript or official aimnet package calculator."""
        if self.model_name is None:
            self.model_name = BACKEND_AIMNET2

        if getattr(self, "model_path", None) is not None:
            assert self.model_path is not None
            kind: Aimnet2BackendKind = "torchscript"
            identifier = _validate_local_model_path(self.model_path)
        else:
            kind, identifier = resolve_aimnet2_backend(self.model_name)
        with load_backend_calculator(
            BACKEND_AIMNET2,
            self.model_name,
            identifier,
            self.device,
            show_model_info=False,
        ):
            if kind == "aimnet":
                deps.require("aimnet", purpose=f"AIMNet2 model '{self.model_name}'")
                from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

                base = AIMNet2Calculator(identifier, device=self.device)
                init_charge, init_mult = self._resolve_charge_mult(self.atoms)
                self._calc = AIMNet2ASE(base, charge=init_charge, mult=init_mult)
                self._uses_aimnet_package = True
                return

            if kind == "torchscript":
                self._calc = NativeAIMNet2Calculator(identifier, device=self.device)
                self._uses_aimnet_package = False
                return

            assert_never(kind)

    @property
    def supports_batch_evaluation(self) -> bool:
        """Native TorchScript AIMNet2 can pack equal-topology images; package ASE cannot."""
        if self._batch_probe_failed:
            return False
        if self._uses_aimnet_package:
            return False
        # Lazy: true once the native calculator is loaded.
        try:
            self.ensure_loaded()
        except (ImportError, RuntimeError, OSError, ValueError):
            self._batch_probe_failed = True
            return False
        return not self._uses_aimnet_package and self._calc is not None

    def _native_pack_fits(self, atoms_list: list[Atoms]) -> bool:
        """Heuristic GPU-capacity gate for the native stacked forward."""
        from famex.potentials.torchsim_batch import (
            GPU_CAPACITY_SAFETY,
            free_cuda_memory_bytes,
        )

        if not str(self.device).lower().startswith("cuda"):
            return True
        free = free_cuda_memory_bytes(self.device)
        if free is None:
            return True
        # Conservative upper bound for activations / neighbor scratch (~2 MiB/atom).
        total_atoms = sum(len(atoms) for atoms in atoms_list)
        estimated = total_atoms * 2 * 1024 * 1024
        fits = estimated <= int(free * GPU_CAPACITY_SAFETY)
        if not fits:
            logger.info(
                "AIMNet2 packed forward of %d systems (~%.2f GiB estimate) exceeds "
                "free GPU memory; using serial evaluation.",
                len(atoms_list),
                estimated / (1024**3),
            )
        return fits

    def calculate_batch(
        self,
        atoms_list: list[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """One native AIMNet2 forward over a stacked band isolated by ``mol_idx``.

        Falls back to the serial ``calculate`` path when GPU capacity is
        insufficient, a packed forward OOMs, or Hessians are requested.
        """
        from famex.potentials.torchsim_batch import (
            apply_ase_force_constraints,
            is_cuda_oom,
            serial_calculate_batch,
        )

        if not self.supports_batch_evaluation:
            raise NotImplementedError(
                "Batch evaluation not supported by AIMNet2Potential "
                "(requires native TorchScript calculator)."
            )
        if not atoms_list:
            return []

        props = list(properties) if properties is not None else ["energy", "forces"]
        if "hessian" in props:
            return serial_calculate_batch(self, list(atoms_list), props)

        if not self._native_pack_fits(list(atoms_list)):
            return serial_calculate_batch(self, list(atoms_list), props)

        calc = self._require_calc()
        if not isinstance(calc, NativeAIMNet2Calculator):
            raise TypeError(
                f"Expected NativeAIMNet2Calculator for batch evaluation, got {type(calc).__name__}"
            )

        forces_needed = "forces" in props
        coords: list[np.ndarray] = []
        numbers: list[np.ndarray] = []
        mol_idx_parts: list[np.ndarray] = []
        charges: list[float] = []
        mults: list[float] = []
        atom_counts: list[int] = []

        for system_i, atoms in enumerate(atoms_list):
            self._validate_system_for_model(atoms)
            n_atoms = len(atoms)
            atom_counts.append(n_atoms)
            coords.append(np.asarray(atoms.positions, dtype=np.float64))
            numbers.append(np.asarray(atoms.numbers, dtype=np.int64))
            mol_idx_parts.append(np.full(n_atoms, system_i, dtype=np.int64))
            charge, mult = self._resolve_charge_mult(atoms)
            charges.append(float(charge))
            mults.append(float(mult))

        data = {
            "coord": np.concatenate(coords, axis=0),
            "numbers": np.concatenate(numbers, axis=0),
            "charge": np.asarray(charges, dtype=np.float64),
            "mult": np.asarray(mults, dtype=np.float64),
            "mol_idx": np.concatenate(mol_idx_parts, axis=0),
        }

        try:
            packed = calc(data, forces=forces_needed, hessian=False)
        except CALCULATION_ERRORS as exc:
            if is_cuda_oom(exc):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.warning(
                    "AIMNet2 packed forward OOM; falling back to serial for %d systems.",
                    len(atoms_list),
                )
                return serial_calculate_batch(self, list(atoms_list), props)
            self._batch_probe_failed = True
            raise RuntimeError(f"AIMNet2 packed batch forward failed: {exc}") from exc

        energy = packed.get("energy")
        forces = packed.get("forces")
        if energy is None or (forces_needed and forces is None):
            self._batch_probe_failed = True
            raise RuntimeError("AIMNet2 batch result missing energy or forces")

        energy_np = np.asarray(
            energy.detach().cpu().numpy() if hasattr(energy, "detach") else energy,
            dtype=np.float64,
        ).reshape(-1)
        forces_np = (
            np.asarray(
                forces.detach().cpu().numpy() if hasattr(forces, "detach") else forces,
                dtype=np.float64,
            ).reshape(-1, 3)
            if forces_needed and forces is not None
            else None
        )

        n_systems = len(atoms_list)
        if energy_np.size == 1 and n_systems > 1:
            logger.warning(
                "AIMNet2 batch returned a single energy for multiple systems; "
                "using serial evaluation."
            )
            return serial_calculate_batch(self, list(atoms_list), props)
        if energy_np.size not in (1, n_systems):
            self._batch_probe_failed = True
            raise RuntimeError(
                f"AIMNet2 batch returned {energy_np.size} energies for {n_systems} systems"
            )

        results: list[dict[str, Any]] = []
        start = 0
        for system_i, (atoms, n_atoms) in enumerate(zip(atoms_list, atom_counts, strict=True)):
            entry: dict[str, Any] = {}
            if "energy" in props:
                entry["energy"] = float(
                    energy_np[0] if energy_np.size == 1 else energy_np[system_i]
                )
            if forces_needed and forces_np is not None:
                forces_i = forces_np[start : start + n_atoms]
                entry["forces"] = apply_ase_force_constraints(atoms, forces_i)
            start += n_atoms
            results.append(entry)

        self.atoms = None
        self.results = {}
        self._results_atoms_copy = None
        return results

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate properties using AIMNET2 potential."""
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)
        target = self._prepare_evaluation(self.atoms)

        if self._uses_aimnet_package:
            calc = self._require_calc()
            calc.calculate(target, props, changes)
            self._record_results(target, **calc.results)
            return

        charge, mult = self._resolve_charge_mult(target)
        data = {
            "coord": target.positions,
            "numbers": target.numbers,
            "charge": float(charge),
            "mult": float(mult),
        }

        hessian_needed = "hessian" in props
        forces_needed = hessian_needed or "forces" in props
        results = self._require_calc()(data, forces=forces_needed, hessian=hessian_needed)

        recorded: dict[str, Any] = {}
        if "energy" in props:
            energy_arr = np.asarray(results["energy"].detach().cpu().numpy(), dtype=np.float64)
            energy_val = (
                float(energy_arr.item()) if energy_arr.size == 1 else float(energy_arr.flat[0])
            )
            recorded["energy"] = energy_val

        if "forces" in props and "forces" in results:
            recorded["forces"] = results["forces"].detach().cpu().numpy()

        if recorded:
            self._record_results(target, **recorded)

        if hessian_needed and "hessian" in results:
            hessian = results["hessian"].detach().cpu().numpy()
            self._finalize_hessian(np.asarray(hessian, dtype=np.float64))

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy."""
        atoms = self._prepare_evaluation(atoms)
        return float(super().get_potential_energy(atoms, force_consistent))

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces."""
        atoms = self._prepare_evaluation(atoms)
        forces = super().get_forces(atoms)
        if forces is None:
            msg = "Forces calculation returned None"
            raise RuntimeError(msg)
        return forces

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get analytical Hessian matrix (3N x 3N) in eV/Å²."""
        target = self._prepare_evaluation(atoms)
        calc = self._require_calc()

        if self._uses_aimnet_package:
            hessian_arr = np.asarray(calc.get_hessian(target), dtype=np.float64)
            return self._finalize_hessian(hessian_arr)

        charge, mult = self._resolve_charge_mult(target)
        data = {
            "coord": target.positions,
            "numbers": target.numbers,
            "charge": float(charge),
            "mult": float(mult),
        }
        results = calc(data, forces=True, hessian=True)
        hessian: np.ndarray = np.asarray(
            results["hessian"].detach().cpu().numpy(), dtype=np.float64
        )
        return self._finalize_hessian(hessian)

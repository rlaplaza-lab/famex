"""AIMNET2 Machine Learning Potential integration for ASE.

This module implements a native AIMNet2 calculator without external dependencies
for legacy TorchScript checkpoints, plus an optional path through the official
``aimnet`` package for newer families (2025 / NSE / rxn).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, assert_never

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.cache import download_and_cache_model
from famex.backends.constants import (
    BACKEND_AIMNET2,
    DEFAULT_AIMNET2_MODEL,
    format_install_command,
)
from famex.backends.dependencies import deps
from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.core.exceptions import DependencyError
from famex.potentials._load_utils import (
    load_backend_calculator,
    validate_local_checkpoint_path,
)
from famex.potentials.base_potential import BasePotential
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.device import BYTES_PER_GB, BYTES_PER_MB
from famex.utils.logging import get_famex_logger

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
        return True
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


def get_model_path(model_name: str) -> str:
    """Get the path to a model file, downloading if necessary."""
    validate_local_checkpoint_path(model_name, must_exist=False, allow_absolute=True)

    if os.path.exists(model_name) or os.path.islink(model_name):
        resolved = validate_local_checkpoint_path(model_name, must_exist=True, allow_absolute=True)
        logger.info("Found model file: %s", resolved)
        return resolved

    package_alias = _canonical_package_alias(model_name)
    if package_alias is not None:
        install = format_install_command("aimnet")
        msg = (
            f"Model '{model_name}' requires the official aimnet package "
            f"(not the TorchScript model zoo). Install with: {install}."
        )
        raise ValueError(msg)

    if model_name not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        msg = (
            f"Unknown AIMNet2 model '{model_name}'. "
            f"Valid TorchScript models: {valid} (or provide a local .jpt file)."
        )
        raise ValueError(msg)

    model_path = MODEL_REGISTRY[model_name]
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

    distances = np.linalg.norm(positions[:, np.newaxis, :] - positions[np.newaxis, :, :], axis=2)
    neighbors = (distances < cutoff) & ~np.eye(n_atoms, dtype=bool)
    if mol_idx is not None:
        mol_arr = np.asarray(mol_idx)
        neighbors &= mol_arr[:, np.newaxis] == mol_arr[np.newaxis, :]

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
    """Native AIMNet2 calculator implementation (gas-phase TorchScript)."""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        deps.require("torch", purpose="AIMNet2 calculations")

        self.device = device
        jit_load = getattr(getattr(torch, "jit", None), "load", None)
        if not callable(jit_load):
            raise DependencyError(
                "torch<2.16",
                "legacy TorchScript AIMNet2 (.jpt) checkpoints (torch.jit.load was removed in PyTorch 2.16)",
                f'pip install "torch<2.16"  # or use aimnet2-2025 via {format_install_command("aimnet")}',
            )
        self.model = jit_load(model_path, map_location=device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.cutoff = self.model.cutoff

        self.lr = hasattr(self.model, "cutoff_lr")
        self.cutoff_lr = getattr(self.model, "cutoff_lr", float("inf"))

        self.keys_in = {
            "coord": torch.float,
            "numbers": torch.int,
            "charge": torch.float,
        }
        self.keys_in_optional = {
            "mult": torch.float,
            "mol_idx": torch.int,
            "nbmat": torch.int,
        }
        self.keys_out = ["energy", "charges", "forces"]
        self.atom_feature_keys = ["coord", "numbers", "charges", "forces"]

    def to_input_tensors(self, data: dict[str, Any]) -> dict[str, Any]:
        """Convert input data to PyTorch tensors."""
        ret = {}

        for k in self.keys_in:
            if k not in data:
                msg = f"Missing required key '{k}' in input data"
                raise ValueError(msg)
            ret[k] = torch.as_tensor(data[k], device=self.device, dtype=self.keys_in[k]).detach()

        for k in self.keys_in_optional:
            if k in data and data[k] is not None:
                ret[k] = torch.as_tensor(
                    data[k],
                    device=self.device,
                    dtype=self.keys_in_optional[k],
                ).detach()

        for k, v in ret.items():
            if v.ndim == 0:
                ret[k] = v.unsqueeze(0)

        return ret

    def make_nbmat(self, data: dict[str, Any]) -> dict[str, Any]:
        """Generate neighbor lists following AIMNet2 repo logic."""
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
            N = data["nbmat"].shape[0]
            data["coord"] = maybe_pad_dim0(data["coord"], N)
            data["numbers"] = maybe_pad_dim0(data["numbers"], N)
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
        original_n_atoms = len(data["coord"]) if "coord" in data else 0

        data = self.to_input_tensors(data)
        data = self.prepare_mol_idx(data)
        data = self.make_nbmat(data)
        data = self.pad_input(data)

        opt_exec = getattr(getattr(torch, "jit", None), "optimized_execution", None)
        jit_ctx = opt_exec(False) if callable(opt_exec) else contextlib.nullcontext()
        padded_coord: Any | None = None
        if forces:
            data["coord"].requires_grad_(True)
            padded_coord = data["coord"]
            with jit_ctx:
                data = self.model(data)
            energy = data["energy"].sum()
            grad = torch.autograd.grad(energy, padded_coord, create_graph=create_graph)[0]
            data["forces"] = -grad
        else:
            with torch.no_grad(), jit_ctx:
                data = self.model(data)

        data = self.unpad_output(data, original_n_atoms)
        return data, padded_coord

    def calculate_hessian(self, data: dict[str, Any]) -> dict[str, Any]:
        """Calculate the analytical Hessian using double-backward autograd."""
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
        """Calculate energy and optionally forces / Hessian."""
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
    """ASE Calculator interface for AIMNET2 neural network potential."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str = DEFAULT_AIMNET2_MODEL,
        device: str | None = None,
        charge: int | None = None,
        mult: int | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        model_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        deps.require("torch", purpose="AIMNet2 potentials")

        if model_path is not None:
            validate_local_checkpoint_path(model_path, must_exist=False, allow_absolute=True)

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

    def _sync_package_charge_mult(self, atoms: Atoms | None = None) -> None:
        """Push resolved charge/mult onto atoms.info and AIMNet2ASE."""
        calc = self._calc
        if not self._uses_aimnet_package or calc is None:
            return
        target = atoms if atoms is not None else self.atoms
        charge, mult = self._resolve_charge_mult(target)
        if target is not None:
            self._reset_backend_if_electronic_state_changed(target, (charge, mult))
            target.info["charge"] = charge
            target.info["spin"] = mult
            target.info["mult"] = mult
            calc_atoms = getattr(calc, "atoms", None)
            if (
                calc_atoms is None
                or type(calc_atoms) is not type(target)
                or len(calc_atoms) != len(target)
                or not np.array_equal(calc_atoms.numbers, target.numbers)
            ):
                set_atoms = getattr(calc, "set_atoms", None)
                if callable(set_atoms):
                    set_atoms(target.copy())
                else:
                    calc.atoms = target.copy()
        calc.set_charge(charge)
        calc.set_mult(mult)

    def _validate_system_for_model(self, atoms: Atoms) -> None:
        """Reject systems outside the selected model's scope (e.g. aimnet2-rxn, PBC)."""
        if not getattr(self, "_uses_aimnet_package", False) and bool(np.any(atoms.pbc)):
            raise NotImplementedError(
                "Native TorchScript AIMNet2 does not support periodic boundary conditions (PBC); "
                "use aimnet2-2025 (pip install famex[aimnet]) or a periodic MLIP backend."
            )
        name = self.model_name or BACKEND_AIMNET2
        if is_aimnet2_rxn_model(name):
            charge, _mult = self._resolve_charge_mult(atoms)
            validate_aimnet2_rxn_system(charge, atoms.numbers)

    def _prepare_evaluation_atoms(self, atoms: Atoms | None = None) -> Atoms:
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
            charge, mult = self._resolve_charge_mult(self.atoms)
            self._reset_backend_if_electronic_state_changed(self.atoms, (charge, mult))
            warn_closed_shell_mult(self.model_name or BACKEND_AIMNET2, mult)
        return self.atoms

    def _load_calculator(self) -> None:
        """Load TorchScript or official aimnet package calculator."""
        if self.model_name is None:
            self.model_name = BACKEND_AIMNET2

        if getattr(self, "model_path", None) is not None:
            assert self.model_path is not None
            kind: Aimnet2BackendKind = "torchscript"
            identifier = validate_local_checkpoint_path(
                self.model_path, must_exist=True, allow_absolute=True
            )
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
        if self._calc is not None:
            return True
        if getattr(self, "model_path", None) is not None:
            return deps.has("torch")
        if is_aimnet_package_model(self.model_name or BACKEND_AIMNET2):
            return False
        return deps.has("torch")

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
        total_atoms = sum(len(atoms) for atoms in atoms_list)
        estimated = total_atoms * 2 * BYTES_PER_MB
        fits = estimated <= int(free * GPU_CAPACITY_SAFETY)
        if not fits:
            logger.info(
                "AIMNet2 packed forward of %d systems (~%.2f GiB estimate) exceeds "
                "free GPU memory; using serial evaluation.",
                len(atoms_list),
                estimated / BYTES_PER_GB,
            )
        return fits

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """One native AIMNet2 forward over a stacked band isolated by ``mol_idx``."""
        from famex.potentials.torchsim_batch import (
            is_cuda_oom,
            serial_calculate_batch,
        )

        if not self.supports_batch_evaluation:
            raise NotImplementedError(
                "Batch evaluation not supported by AIMNet2Potential "
                "(requires native TorchScript calculator)."
            )
        atoms_seq = list(atoms_list)
        if not atoms_seq:
            return []

        props = list(properties) if properties is not None else ["energy", "forces"]
        if "hessian" in props:
            return serial_calculate_batch(self, atoms_seq, props)

        if not self._native_pack_fits(atoms_seq):
            return serial_calculate_batch(self, atoms_seq, props)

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

        for system_i, atoms in enumerate(atoms_seq):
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
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.warning(
                    "AIMNet2 packed forward OOM; falling back to serial for %d systems.",
                    len(atoms_seq),
                )
                return serial_calculate_batch(self, atoms_seq, props)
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

        n_systems = len(atoms_seq)
        if energy_np.size == 1 and n_systems > 1:
            logger.warning(
                "AIMNet2 batch returned a single energy for multiple systems; "
                "using serial evaluation."
            )
            return serial_calculate_batch(self, atoms_seq, props)
        if energy_np.size not in (1, n_systems):
            self._batch_probe_failed = True
            raise RuntimeError(
                f"AIMNet2 batch returned {energy_np.size} energies for {n_systems} systems"
            )

        results: list[dict[str, Any]] = []
        start = 0
        for system_i, (_atoms, n_atoms) in enumerate(zip(atoms_seq, atom_counts, strict=True)):
            entry: dict[str, Any] = {}
            if "energy" in props:
                raw_e = float(energy_np[0] if energy_np.size == 1 else energy_np[system_i])
                entry["energy"] = raw_e
            if forces_needed and forces_np is not None:
                forces_i = forces_np[start : start + n_atoms]
                entry["forces"] = np.asarray(forces_i, dtype=np.float64).copy()
            start += n_atoms
            results.append(entry)

        self.atoms = None
        self.results = {}
        self._results_atoms_copy = None
        self._results_charge_mult = None
        return results

    def _package_analytical_hessian(self, target: Atoms) -> np.ndarray:
        """Compute Hessian via aimnet package ``base_calc(..., hessian=True)`` or FD fallback."""
        calc = self._require_calc()
        if hasattr(calc, "get_hessian"):
            return np.asarray(calc.get_hessian(target), dtype=np.float64)

        base_calc = getattr(calc, "base_calc", None)
        if callable(base_calc) and not bool(np.any(target.pbc)):
            charge, mult = self._resolve_charge_mult(target)

            def _compute_base_calc_hessian() -> np.ndarray:
                out = base_calc(
                    {
                        "coord": np.asarray(target.positions, dtype=np.float32),
                        "numbers": np.asarray(target.numbers, dtype=np.int64),
                        "charge": float(charge),
                        "mult": float(mult),
                    },
                    forces=True,
                    hessian=True,
                )
                if not isinstance(out, dict) or out.get("hessian") is None:
                    raise RuntimeError("aimnet package base_calc did not return a hessian")
                h_raw = out["hessian"]
                if hasattr(h_raw, "detach"):
                    h_raw = h_raw.detach().cpu().numpy()
                h_arr = np.asarray(h_raw, dtype=np.float64)
                n = len(target)
                if h_arr.shape in {(n, 3, n, 3), (1, n, 3, n, 3)}:
                    return h_arr.reshape(3 * n, 3 * n)
                return h_arr

            return self._compute_hessian_with_fd_fallback(
                target,
                _compute_base_calc_hessian,
                backend_label="AIMNet2 package",
                finalize=False,
            )

        hessian_fd = self._hessian_via_finite_differences()
        self.atoms = target
        return hessian_fd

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
        target = self._prepare_evaluation_atoms(self.atoms)

        if self._uses_aimnet_package:
            calc = self._require_calc()
            ef_props = [p for p in props if p != "hessian"]
            if ef_props:
                calc.calculate(target, ef_props, changes)
                self._record_results(target, **calc.results)
            if "hessian" in props:
                hessian_arr = self._package_analytical_hessian(target)
                self._finalize_hessian(hessian_arr)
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
        if "energy" in results:
            energy_arr = np.asarray(results["energy"].detach().cpu().numpy(), dtype=np.float64)
            recorded["energy"] = (
                float(energy_arr.item()) if energy_arr.size == 1 else float(energy_arr.flat[0])
            )

        if "forces" in results:
            recorded["forces"] = np.asarray(
                results["forces"].detach().cpu().numpy(),
                dtype=np.float64,
            )

        if recorded:
            self._record_results(target, **recorded)

        if hessian_needed and "hessian" in results:
            hessian = results["hessian"].detach().cpu().numpy()
            self._finalize_hessian(np.asarray(hessian, dtype=np.float64))

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get analytical Hessian matrix (3N x 3N) in eV/Å²."""
        target = self._prepare_evaluation_atoms(atoms)
        cached_hessian = self._get_cached_hessian(target)
        if cached_hessian is not None:
            return cached_hessian
        calc = self._require_calc()

        if self._uses_aimnet_package:
            hessian_arr = self._package_analytical_hessian(target)
            return self._finalize_hessian(hessian_arr)

        charge, mult = self._resolve_charge_mult(target)
        data = {
            "coord": target.positions,
            "numbers": target.numbers,
            "charge": float(charge),
            "mult": float(mult),
        }
        results = calc(data, forces=True, hessian=True)
        recorded: dict[str, Any] = {}
        if "energy" in results:
            e_arr = np.asarray(results["energy"].detach().cpu().numpy(), dtype=np.float64)
            recorded["energy"] = float(e_arr.item()) if e_arr.size == 1 else float(e_arr.flat[0])
        if "forces" in results:
            recorded["forces"] = np.asarray(
                results["forces"].detach().cpu().numpy(),
                dtype=np.float64,
            )
        if recorded:
            self._record_results(target, **recorded)
        hessian: np.ndarray = np.asarray(
            results["hessian"].detach().cpu().numpy(), dtype=np.float64
        )
        return self._finalize_hessian(hessian)

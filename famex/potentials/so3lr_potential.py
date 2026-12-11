"""SO3LR Neural Network Potential integration for ASE.

SO3LR is an open source neural network potential with SO(3) invariant architecture.
This module provides ASE Calculator interface for SO3LR models.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_SO3LR, DEFAULT_SO3LR_MODEL
from famex.backends.dependencies import deps
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.utils.logging import get_famex_logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ase import Atoms

logger = get_famex_logger(__name__)

_GAS_PHASE_LR_CUTOFF = 1000.0
_PERIODIC_LR_CUTOFF = 12.0


@contextlib.contextmanager
def _jax_device_context(device_spec: str) -> Iterator[None]:
    """Bind JAX execution to CPU or GPU matching ``device_spec`` when JAX is installed."""
    try:
        import jax
    except ImportError:
        yield
        return

    backend_name = "gpu" if str(device_spec).lower().startswith("cuda") else "cpu"
    try:
        devices = jax.devices(backend_name)
    except RuntimeError:
        devices = []
    if not devices:
        yield
        return

    index = 0
    if ":" in str(device_spec):
        try:
            index = int(str(device_spec).split(":", 1)[1])
        except ValueError:
            index = 0
    target_device = devices[min(max(index, 0), len(devices) - 1)]
    with jax.default_device(target_device):
        yield


class SO3LRPotential(BasePotential):
    """ASE Calculator interface for SO3LR neural network potential."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        charge: int | None = None,
        mult: int | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
        **kwargs: Any,
    ) -> None:
        self.charge = charge
        self.mult = mult
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)
        self._warned_open_shell = False

        if model_name is not None and model_name != DEFAULT_SO3LR_MODEL:
            logger.warning(
                "SO3LR uses its built-in pretrained model; custom model_name=%r is ignored.",
                model_name,
            )

        self._calc: Any | None = None
        self._calc_periodic: Any | None = None
        self._hessian_calc: Any | None = None
        self._hessian_calc_periodic: Any | None = None

        super().__init__(
            backend=BACKEND_SO3LR,
            model_name=model_name or DEFAULT_SO3LR_MODEL,
            device=device,
            **kwargs,
        )

    def _prepare_so3lr_atoms(self, atoms: Atoms) -> None:
        _charge, mult = self._prepare_atoms_charge_spin(atoms)
        if mult > 1 and not self._warned_open_shell:
            self._warned_open_shell = True
            logger.warning(
                "SO3LR does not model spin multiplicity (got mult=%d); "
                "evaluating closed-shell potential.",
                mult,
            )

    def _create_so3lr_calculator(
        self,
        *,
        calculate_hessian: bool,
        dtype: Any,
        lr_cutoff: float = _GAS_PHASE_LR_CUTOFF,
    ) -> Any:
        so3lr = deps.require(BACKEND_SO3LR, purpose="SO3LR potentials")
        with _jax_device_context(self.device):
            return so3lr.So3lrCalculator(
                calculate_stress=False,
                calculate_hessian=calculate_hessian,
                lr_cutoff=lr_cutoff,
                dtype=dtype,
            )

    def _load_calculator(self) -> None:
        """Load the gas-phase SO3LR ASE calculator."""
        if self._calc is not None:
            return

        with load_backend_calculator(
            BACKEND_SO3LR,
            self.model_name,
            None,
            self.device,
            show_model_info=False,
        ):
            self._calc = self._create_so3lr_calculator(
                calculate_hessian=False,
                dtype=np.float32,
                lr_cutoff=_GAS_PHASE_LR_CUTOFF,
            )

    def _active_calculator_for_atoms(self, atoms: Atoms, *, hessian: bool = False) -> Any:
        is_periodic = bool(np.any(atoms.pbc))
        if not hessian:
            if not is_periodic:
                return self._require_calc()
            if self._calc_periodic is None:
                with load_backend_calculator(
                    BACKEND_SO3LR,
                    self.model_name,
                    None,
                    self.device,
                    show_model_info=False,
                ):
                    self._calc_periodic = self._create_so3lr_calculator(
                        calculate_hessian=False,
                        dtype=np.float32,
                        lr_cutoff=_PERIODIC_LR_CUTOFF,
                    )
            return self._calc_periodic

        if not is_periodic:
            return self._ensure_hessian_calculator()
        if self._hessian_calc_periodic is None:
            with load_backend_calculator(
                BACKEND_SO3LR,
                self.model_name,
                None,
                self.device,
                show_model_info=False,
            ):
                self._hessian_calc_periodic = self._create_so3lr_calculator(
                    calculate_hessian=True,
                    dtype=np.float64,
                    lr_cutoff=_PERIODIC_LR_CUTOFF,
                )
        return self._hessian_calc_periodic

    def _ensure_hessian_calculator(self) -> Any:
        if self._hessian_calc is None:
            with load_backend_calculator(
                BACKEND_SO3LR,
                self.model_name,
                None,
                self.device,
                show_model_info=False,
            ):
                self._hessian_calc = self._create_so3lr_calculator(
                    calculate_hessian=True,
                    dtype=np.float64,
                    lr_cutoff=_GAS_PHASE_LR_CUTOFF,
                )
        return self._hessian_calc

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate properties using SO3LR potential."""
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)
        target = self._require_atoms()

        self._prepare_so3lr_atoms(target)
        want_hessian = "hessian" in props
        calc = self._active_calculator_for_atoms(target, hessian=want_hessian)
        with _jax_device_context(self.device):
            calc.calculate(target, props, changes)

        results = calc.results
        recorded: dict[str, Any] = {}
        if "energy" in props and "energy" in results:
            recorded["energy"] = results["energy"]
        if "forces" in props and "forces" in results:
            recorded["forces"] = results["forces"]
        if recorded:
            self._record_results(target, **recorded)
        if want_hessian and "hessian" in results:
            self._finalize_hessian(np.asarray(results["hessian"], dtype=np.float64))

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy with charge/spin prepared."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_so3lr_atoms(target)
        calc = self._active_calculator_for_atoms(target, hessian=False)
        with _jax_device_context(self.device):
            if hasattr(calc, "get_potential_energy"):
                energy = float(calc.get_potential_energy(target, force_consistent))
                self._record_results(target, energy=energy)
                return energy
        self.calculate(target, properties=["energy"], system_changes=all_changes)
        return float(self.results["energy"])

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces with charge/spin prepared."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_so3lr_atoms(target)
        calc = self._active_calculator_for_atoms(target, hessian=False)
        with _jax_device_context(self.device):
            if hasattr(calc, "get_forces"):
                forces = calc.get_forces(target)
                if forces is not None:
                    forces_arr = np.asarray(forces, dtype=np.float64)
                    self._record_results(target, forces=forces_arr)
                    return forces_arr
        self.calculate(target, properties=["forces"], system_changes=all_changes)
        forces = self.results.get("forces")
        if forces is None:
            raise RuntimeError("SO3LR calculator did not return forces")
        return np.asarray(forces, dtype=np.float64)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Analytical Hessian (3N x 3N, eV/Å²) from SO3LR's JAX second derivatives."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()

        self._prepare_so3lr_atoms(target)
        hessian_calc = self._active_calculator_for_atoms(target, hessian=True)
        with _jax_device_context(self.device):
            hessian_calc.calculate(target, ["energy", "forces", "hessian"], all_changes)
        return self._finalize_hessian(np.asarray(hessian_calc.results["hessian"], dtype=np.float64))

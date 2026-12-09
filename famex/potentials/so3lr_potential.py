"""SO3LR Neural Network Potential integration for ASE.

SO3LR is an open source neural network potential with SO(3) invariant architecture.
This module provides ASE Calculator interface for SO3LR models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from ase.calculators.calculator import all_changes

from famex.backends.constants import BACKEND_SO3LR, DEFAULT_SO3LR_MODEL
from famex.backends.dependencies import deps
from famex.core.charge_spin import ensure_atoms_charge_spin
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.utils.hessian_ops import symmetrize_hessian

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms


class SO3LRPotential(BasePotential):
    """ASE Calculator interface for SO3LR neural network potential.

    This is a wrapper around the native SO3LR ASE calculator to provide
    compatibility with the FAMEX interface.
    """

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
        """Initialize SO3LR potential calculator.

        Parameters
        ----------
        model_name : str, optional
            Label stored on the calculator (default ``"so3lr-small"``).
            Not passed to ``so3lr.So3lrCalculator``, which uses the library default.
        device : str, optional
            ``"cpu"`` or ``"cuda"``. CUDA when available if omitted.
        charge : int, optional
            Explicit total charge (overrides ``atoms.info`` when provided).
        mult : int, optional
            Explicit spin multiplicity (overrides ``atoms.info`` when provided).
        default_charge : int, default 0
            Fallback charge when neither explicit ``charge`` nor ``atoms.info`` is set.
        default_spin : int, default 1
            Fallback spin multiplicity when neither explicit ``mult`` nor ``atoms.info`` is set.

        """
        self.charge = charge
        self.mult = mult
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)

        # SO3LR-specific attributes
        self._calc: Any | None = None
        self._hessian_calc: Any | None = None

        super().__init__(
            backend=BACKEND_SO3LR,
            model_name=model_name or DEFAULT_SO3LR_MODEL,
            device=device,
            **kwargs,
        )

    def _prepare_atoms_charge_spin(self, atoms: Atoms) -> None:
        charge, mult = self._resolve_charge_mult(atoms)
        overwrite_charge = self.charge is not None
        overwrite_spin = self.mult is not None
        if overwrite_charge and overwrite_spin:
            ensure_atoms_charge_spin(atoms, charge, mult, overwrite=True)
        else:
            ensure_atoms_charge_spin(atoms, charge, mult, overwrite=False)
            if overwrite_charge:
                atoms.info["charge"] = charge
            if overwrite_spin:
                atoms.info["spin"] = mult

    def _create_so3lr_calculator(self, *, calculate_hessian: bool, dtype: Any) -> Any:
        deps.require(BACKEND_SO3LR, purpose="SO3LR potentials")

        so3lr = deps.get("so3lr")
        if so3lr is None:
            msg = "SO3LR module not available"
            raise RuntimeError(msg)

        # lr_cutoff=1000 Å is the SO3LR recommendation for gas-phase systems.
        return so3lr.So3lrCalculator(
            calculate_stress=False,
            calculate_hessian=calculate_hessian,
            lr_cutoff=1000.0,
            dtype=dtype,
        )

    def _load_calculator(self) -> None:
        """Load the SO3LR ASE calculator."""
        # Skip if already loaded
        if self._calc is not None:
            return
        # After this point, we know _calc is None, so we need to load it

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
            )

    def _ensure_hessian_calculator(self) -> Any:
        if self._hessian_calc is None:
            self._hessian_calc = self._create_so3lr_calculator(
                calculate_hessian=True,
                dtype=np.float64,
            )
        return self._hessian_calc

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate properties using SO3LR potential."""
        if properties is None:
            properties = ["energy", "forces"]
        super().calculate(atoms, properties, system_changes)
        target = self._require_atoms()

        self._prepare_atoms_charge_spin(target)
        calc = self._require_calc()
        calc.calculate(target, properties, system_changes)

        results = calc.results
        if "energy" in properties and "energy" in results:
            self.results["energy"] = results["energy"]
        if "forces" in properties and "forces" in results:
            self.results["forces"] = results["forces"]
        self._results_atoms_copy = target.copy()

    def get_potential_energy(
        self,
        atoms: Atoms | None = None,
        force_consistent: bool = False,
    ) -> float:
        """Get potential energy with charge/spin prepared."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)
        return float(super().get_potential_energy(target, force_consistent))

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces with charge/spin prepared."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        self._prepare_atoms_charge_spin(target)
        forces = super().get_forces(target)
        if forces is None:
            raise RuntimeError("SO3LR calculator did not return forces")
        return forces

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Analytical Hessian (3N x 3N, eV/Å²) from SO3LR's JAX second derivatives."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()

        self._prepare_atoms_charge_spin(target)

        hessian_calc = self._ensure_hessian_calculator()
        hessian_calc.calculate(target, ["energy", "forces", "hessian"], all_changes)
        n = 3 * len(target)
        hessian = symmetrize_hessian(
            np.asarray(hessian_calc.results["hessian"], dtype=np.float64).reshape(n, n)
        )

        self.results["hessian"] = hessian
        self._results_atoms_copy = target.copy()
        return hessian

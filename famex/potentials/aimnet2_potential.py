"""AIMNet2 Machine Learning Potential integration via the official ``aimnet`` package."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms

from famex.backends.constants import BACKEND_AIMNET2, DEFAULT_AIMNET2_MODEL
from famex.backends.dependencies import deps
from famex.backends.model_names import canonicalize_aimnet_model_name
from famex.potentials._load_utils import validate_local_checkpoint_path
from famex.potentials.base_potential import BasePotential
from famex.utils.device import tensor_to_numpy
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_CLOSED_SHELL_MULT_WARNING = (
    "AIMNet2 model '%s' is closed-shell and ignores spin channels; "
    "for open-shell systems (mult > 1) use --model-name aimnet2-nse."
)
_RXN_ALLOWED_NUMBERS = frozenset({1, 6, 7, 8})


def is_aimnet2_rxn_model(model_name: str) -> bool:
    """Return True if ``model_name`` is an AIMNet2-rxn family alias."""
    lowered = canonicalize_aimnet_model_name(model_name).lower()
    return lowered == "aimnet2-rxn" or lowered.startswith(("aimnet2-rxn_", "aimnet2_rxn_"))


def is_closed_shell_aimnet2_model(model_name: str) -> bool:
    """Return True for AIMNet2 families that lack open-shell (NSE) channels."""
    lowered = canonicalize_aimnet_model_name(model_name).lower()
    return not (lowered == "aimnet2-nse" or lowered.startswith(("aimnet2-nse_", "aimnet2nse")))


def validate_aimnet2_rxn_system(charge: float | int, atomic_numbers: Sequence[int]) -> None:
    """Raise ``ValueError`` if the system is outside AIMNet2-rxn scope (neutral HCNO)."""
    if int(charge) != 0:
        raise ValueError(
            "aimnet2-rxn only supports net-neutral systems (zwitterions OK). "
            "For ions, use --model-name aimnet2 or aimnet2-nse."
        )
    bad = sorted({int(z) for z in atomic_numbers if int(z) not in _RXN_ALLOWED_NUMBERS})
    if bad:
        raise ValueError(
            "aimnet2-rxn only supports elements H, C, N, O "
            f"(atomic numbers {{1, 6, 7, 8}}); found unsupported numbers {bad}. "
            "For broader elements use --model-name aimnet2 or aimnet2-nse."
        )


class AIMNet2Potential(BasePotential):
    """ASE Calculator interface for AIMNet2 via ``aimnet[ase]``."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_AIMNET2
    _default_model_name = DEFAULT_AIMNET2_MODEL
    _use_delegated_calculate = True

    def __init__(
        self,
        model_name: str = DEFAULT_AIMNET2_MODEL,
        model_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        if model_path is not None:
            validate_local_checkpoint_path(model_path, must_exist=False)
        self.model_path: str | None = model_path

        super().__init__(model_name=canonicalize_aimnet_model_name(model_name), **kwargs)

    def _should_compute_hessian_first(self) -> bool:
        return self._calc is None or (
            not callable(getattr(self._calc, "get_hessian", None))
            and callable(getattr(self._calc, "base_calc", None))
        )

    def _validate_system_for_model(self, target: Atoms) -> tuple[int, int]:
        """Validate charge/spin and element/charge guardrails for the active model."""
        charge, mult = self._prepare_atoms_charge_spin(target)
        if self.model_path is None:
            name = self.model_name or DEFAULT_AIMNET2_MODEL
            if is_aimnet2_rxn_model(name):
                validate_aimnet2_rxn_system(charge, target.numbers)
            if mult > 1 and is_closed_shell_aimnet2_model(name):
                self._warn_once("closed_shell_mult", _CLOSED_SHELL_MULT_WARNING, name)
        return charge, mult

    def _sync_calc_state(self, calc: Any, target: Atoms, charge: int, mult: int) -> None:
        calc_atoms = getattr(calc, "atoms", None)
        if (
            not isinstance(calc_atoms, Atoms)
            or len(calc_atoms) != len(target)
            or not np.array_equal(calc_atoms.numbers, target.numbers)
        ):
            set_atoms = getattr(calc, "set_atoms", None)
            if callable(set_atoms):
                set_atoms(target.copy())
            else:
                calc.atoms = target.copy()
        if getattr(calc, "charge", None) != charge:
            calc.set_charge(charge)
        if getattr(calc, "mult", None) != mult:
            calc.set_mult(mult)

    def _prepare_evaluation_atoms(self, target: Atoms) -> Atoms:
        self.atoms = target
        charge, mult = self._validate_system_for_model(target)
        calc = self._require_calc()
        self._sync_calc_state(calc, target, charge, mult)
        return target

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        identifier = (
            validate_local_checkpoint_path(self.model_path, must_exist=True)
            if self.model_path is not None
            else canonicalize_aimnet_model_name(self.model_name)
        )
        with self._load_context(label=self.model_path or self.model_name):
            deps.require("torch", purpose="AIMNet2 potentials")
            deps.require("aimnet", purpose="AIMNet2 potentials")
            from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

            base = AIMNet2Calculator(identifier, device=self.device)
            init_charge, init_mult = self._resolve_charge_mult(self.atoms)
            self._calc = AIMNet2ASE(base, charge=init_charge, mult=init_mult)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical Hessian (3N x 3N, eV/Å²), with FD fallback if unavailable."""
        target, cached, (charge, mult) = self._prepare_hessian_request(
            atoms, prepare_fn=self._validate_system_for_model
        )
        if cached is not None:
            return cached

        calc = self._require_calc()
        self._sync_calc_state(calc, target, charge, mult)
        if callable(getattr(calc, "get_hessian", None)):
            return self._compute_hessian_with_fd_fallback(
                target,
                lambda: tensor_to_numpy(calc.get_hessian(target)),
                backend_label="AIMNet2",
            )

        base_calc = getattr(calc, "base_calc", None)
        if callable(base_calc):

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
                    raise RuntimeError("aimnet base_calc did not return a hessian")
                self._record_optional_energy_forces(target, out.get("energy"), out.get("forces"))
                return tensor_to_numpy(out["hessian"])

            return self._compute_hessian_with_fd_fallback(
                target,
                _compute_base_calc_hessian,
                backend_label="AIMNet2",
            )

        hessian_fd = self._hessian_via_finite_differences()
        return self._finalize_hessian(hessian_fd)


__all__ = [
    "AIMNet2Potential",
    "is_aimnet2_rxn_model",
    "is_closed_shell_aimnet2_model",
    "validate_aimnet2_rxn_system",
]

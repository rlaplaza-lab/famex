"""PySCF DFT backend (default: B3LYP-D3BJ / def2-SVP with density fitting).

Energy, forces, and analytical nuclear Hessian via ``mf.Hessian()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.units import Bohr, Hartree

from famex.backends.constants import BACKEND_PYSCF, DEFAULT_PYSCF_MODEL
from famex.backends.dependencies import deps
from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.base_potential import BasePotential
from famex.utils.hessian_ops import symmetrize_hessian

DEFAULT_XC, DEFAULT_BASIS = DEFAULT_PYSCF_MODEL.split("/", 1)

_HA_PER_BOHR2_TO_EV_PER_A2 = Hartree / (Bohr**2)


def parse_pyscf_model_name(model_name: str | None = None) -> tuple[str, str]:
    """Parse ``xc/basis`` (e.g. ``b3lyp-d3bj/def2-svp``) into ``(xc, basis)``."""
    name = (model_name or DEFAULT_PYSCF_MODEL).strip()
    if "/" not in name:
        return name or DEFAULT_XC, DEFAULT_BASIS
    xc, basis = name.split("/", 1)
    return (xc.strip() or DEFAULT_XC), (basis.strip() or DEFAULT_BASIS)


def xc_needs_dispersion(xc: str) -> bool:
    """Return True if the XC string requests a D3/D4 correction."""
    lower = xc.lower()
    return "-d3" in lower or "-d4" in lower


def _atoms_fingerprint(atoms: Atoms, charge: int, mult: int) -> tuple[Any, ...]:
    return (
        tuple(atoms.get_chemical_symbols()),
        tuple(np.asarray(atoms.get_positions(), dtype=float).ravel()),
        charge,
        mult,
    )


class PySCFPotential(BasePotential):
    """PySCF DFT calculator. Override method with ``model_name="xc/basis"``."""

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str | None = None,
        density_fit: bool = True,
        charge: int | None = None,
        mult: int | None = None,
        default_charge: int = DEFAULT_CHARGE,
        default_spin: int = DEFAULT_MULTIPLICITY,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        self.xc, self.basis = parse_pyscf_model_name(model_name)
        self.density_fit = density_fit
        self.charge = charge
        self.mult = mult
        self.default_charge = int(default_charge)
        self.default_spin = int(default_spin)
        self.verbose = int(verbose)
        self._calc: Any | None = None
        self._pyscf_gto: Any | None = None
        self._pyscf_dft: Any | None = None
        self._last_mf: Any | None = None
        self._last_forces: np.ndarray | None = None
        self._last_scf_key: tuple[Any, ...] | None = None

        super().__init__(
            backend=BACKEND_PYSCF,
            model_name=f"{self.xc}/{self.basis}",
            **kwargs,
        )

    def reset(self) -> None:
        super().reset()
        self._last_mf = None
        self._last_forces = None
        self._last_scf_key = None

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        with load_backend_calculator(
            BACKEND_PYSCF,
            self.model_name,
            quiet=False,
        ):
            deps.require(BACKEND_PYSCF, purpose="pyscf backend")
            if xc_needs_dispersion(self.xc):
                deps.require("pyscf_dispersion", purpose=f"XC '{self.xc}' dispersion corrections")
            from pyscf import dft, gto

            self._pyscf_gto = gto
            self._pyscf_dft = dft
            self._calc = dft

    @staticmethod
    def _reject_periodic(atoms: Atoms) -> None:
        if bool(np.any(atoms.pbc)):
            raise NotImplementedError(
                "PySCFPotential only supports molecular (non-periodic) systems; "
                "use a periodic MLIP backend for crystals/slabs."
            )

    def _run_scf(self, atoms: Atoms, charge: int, mult: int) -> tuple[Any, float]:
        """Run SCF; return ``(mf, energy_eV)`` without computing nuclear gradients."""
        self._reject_periodic(atoms)
        gto = self._pyscf_gto
        dft = self._pyscf_dft
        if gto is None or dft is None:
            msg = "PySCF modules not loaded"
            raise RuntimeError(msg)

        key = _atoms_fingerprint(atoms, charge, mult)
        if self._last_mf is not None and self._last_scf_key == key:
            return self._last_mf, float(self._last_mf.e_tot) * Hartree

        spin = mult - 1
        verbose = 4 if self.verbose >= 3 else 0

        mol = gto.Mole()
        mol.atom = [
            (sym, tuple(float(x) for x in pos))
            for sym, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions(), strict=True)
        ]
        mol.basis = self.basis
        mol.charge = charge
        mol.spin = spin
        mol.unit = "Angstrom"
        mol.verbose = verbose
        mol.build()

        mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
        mf.xc = self.xc
        mf.verbose = verbose
        mf.chkfile = None
        if self.density_fit:
            mf = mf.density_fit()
            mf.chkfile = None

        energy_ha = float(mf.kernel())
        if not mf.converged:
            msg = f"PySCF SCF did not converge (xc={self.xc}, basis={self.basis})"
            raise RuntimeError(msg)

        energy = energy_ha * Hartree
        self._last_mf = mf
        self._last_forces = None
        self._last_scf_key = key
        return mf, energy

    def _compute_forces(self, mf: Any) -> np.ndarray:
        """Compute nuclear gradients lazily and return a defensive copy of forces."""
        if self._last_forces is None:
            grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
            self._last_forces = -grad * (Hartree / Bohr)
        return self._last_forces.copy()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        props = list(properties) if properties is not None else ["energy", "forces"]
        changes = all_changes if system_changes is None else system_changes
        super().calculate(atoms, props, changes)
        target = self._require_atoms()

        self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        mf, energy = self._run_scf(target, charge, mult)
        recorded: dict[str, Any] = {"energy": energy}
        if "forces" in props:
            recorded["forces"] = self._compute_forces(mf)
        self._record_results(target, **recorded)
        if "hessian" in props:
            hessian = self._hessian_from_mf(mf, len(target))
            self._finalize_hessian(hessian)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical Hessian ``(3N, 3N)`` in eV/Å²."""
        if atoms is not None:
            self.atoms = atoms
        target = self._require_atoms()
        cached_hessian = self._get_cached_hessian(target)
        if cached_hessian is not None:
            return cached_hessian

        self._require_calc()
        charge, mult = self._resolve_charge_mult(target)
        mf, energy = self._run_scf(target, charge, mult)
        hessian = self._hessian_from_mf(mf, len(target))
        self._record_results(target, energy=energy)
        return self._finalize_hessian(hessian)

    @staticmethod
    def _hessian_from_mf(mf: Any, n_atoms: int) -> np.ndarray:
        hess = np.asarray(mf.Hessian().kernel(), dtype=np.float64)
        if hess.shape != (n_atoms, n_atoms, 3, 3):
            msg = (
                f"Unexpected PySCF Hessian shape {hess.shape}, "
                f"expected ({n_atoms}, {n_atoms}, 3, 3)"
            )
            raise RuntimeError(msg)
        h = hess.transpose(0, 2, 1, 3).reshape(3 * n_atoms, 3 * n_atoms)
        h_ev = h * _HA_PER_BOHR2_TO_EV_PER_A2
        return symmetrize_hessian(h_ev)

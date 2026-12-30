"""PySCF DFT backend (default: B3LYP-D3BJ / def2-SVP with density fitting)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.units import Bohr, Hartree

from famex.backends.constants import BACKEND_PYSCF
from famex.backends.dependencies import deps
from famex.backends.model_names import parse_pyscf_model_name, resolve_pyscf_verbosity
from famex.potentials.base_potential import BasePotential
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)

_HA_PER_BOHR2_TO_EV_PER_A2 = Hartree / (Bohr**2)
__all__ = [
    "PySCFPotential",
    "parse_pyscf_model_name",
    "xc_needs_dispersion",
]


def xc_needs_dispersion(xc: str) -> bool:
    """Return True if the XC string requests a D3/D4 correction."""
    lower = xc.lower()
    return "-d3" in lower or "-d4" in lower


class PySCFPotential(BasePotential):
    """PySCF DFT calculator. Override method with ``model_name="xc/basis"``."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_PYSCF
    _extra_calc_attrs = ()
    _reload_clear_attrs = ("_pyscf_gto", "_pyscf_dft", "_last_mf", "_last_forces", "_last_scf_key")

    def __init__(
        self,
        model_name: str | None = None,
        density_fit: bool = True,
        verbose: int = 1,
        **kwargs: Any,
    ) -> None:
        self.xc, self.basis = parse_pyscf_model_name(model_name)
        if model_name is None and xc_needs_dispersion(self.xc) and not deps.has("pyscf_dispersion"):
            fallback_xc = self.xc.split("-d3", 1)[0].split("-d4", 1)[0]
            logger.warning(
                "pyscf-dispersion is not installed; falling back default PySCF method "
                "from '%s/%s' to '%s/%s'. Install with `pip install pyscf-dispersion` "
                "to enable D3/D4 dispersion corrections.",
                self.xc,
                self.basis,
                fallback_xc,
                self.basis,
            )
            self.xc = fallback_xc
        self.density_fit = density_fit
        self.verbose = int(verbose)
        self._pyscf_gto: Any | None = None
        self._pyscf_dft: Any | None = None
        self._last_mf: Any | None = None
        self._last_forces: np.ndarray | None = None
        self._last_scf_key: tuple[tuple[str, ...], bytes, int, int] | None = None

        super().__init__(model_name=f"{self.xc}/{self.basis}", **kwargs)

    def _reset_backend_calculators(self) -> None:
        self._last_mf = None
        self._last_forces = None
        self._last_scf_key = None
        super()._reset_backend_calculators()

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        with self._load_context(quiet=False):
            deps.require(BACKEND_PYSCF, purpose="pyscf backend")
            if xc_needs_dispersion(self.xc):
                deps.require("pyscf_dispersion", purpose=f"XC '{self.xc}' dispersion corrections")
            from pyscf import dft, gto

            self._pyscf_gto = gto
            self._pyscf_dft = dft
            self._calc = dft

    def _run_scf(self, atoms: Atoms, charge: int, mult: int) -> tuple[Any, float]:
        if self._pyscf_gto is None or self._pyscf_dft is None:
            raise RuntimeError("PySCF modules not loaded")

        symbols = tuple(atoms.get_chemical_symbols())
        positions = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
        key = (symbols, positions.tobytes(), charge, mult)
        if self._last_mf is not None and self._last_scf_key == key:
            return self._last_mf, float(self._last_mf.e_tot) * Hartree

        spin = mult - 1
        verbose = resolve_pyscf_verbosity(self.verbose)
        mol = self._pyscf_gto.Mole()
        mol.atom = [
            (sym, tuple(float(x) for x in pos)) for sym, pos in zip(symbols, positions, strict=True)
        ]
        mol.basis = self.basis
        mol.charge = charge
        mol.spin = spin
        mol.unit = "Angstrom"
        mol.verbose = verbose
        mol.build()

        mf = self._pyscf_dft.RKS(mol) if spin == 0 else self._pyscf_dft.UKS(mol)
        mf.xc = self.xc
        mf.verbose = verbose
        if self.density_fit:
            mf = mf.density_fit()
        mf.chkfile = None

        energy_ha = float(mf.kernel())
        if not mf.converged:
            raise RuntimeError(f"PySCF SCF did not converge (xc={self.xc}, basis={self.basis})")

        self._last_mf = mf
        self._last_forces = None
        self._last_scf_key = key
        return mf, energy_ha * Hartree

    def _backend_for_property(self, _target: Atoms) -> Any:
        return None

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        props = self._validate_requested_properties(properties)
        self._begin_calculate(atoms)
        target = self._require_atoms()
        self._require_calc()
        charge, mult = self._prepare_atoms_charge_spin(target)
        mf, energy = self._run_scf(target, charge, mult)
        recorded: dict[str, Any] = {"energy": energy}
        if "free_energy" in props:
            recorded["free_energy"] = energy
        if "forces" in props:
            if self._last_forces is None:
                grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
                self._last_forces = -grad * (Hartree / Bohr)
            recorded["forces"] = self._last_forces.copy()
        self._record_results(target, charge_mult=(charge, mult), **recorded)
        if "hessian" in props and self._get_cached_hessian(target) is None:
            self._finalize_hessian(self._hessian_from_mf(mf, len(target)))

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical Hessian ``(3N, 3N)`` in eV/Å²."""
        target, cached_hessian, (charge, mult) = self._prepare_hessian_request(atoms)
        if cached_hessian is not None:
            return cached_hessian
        self._require_calc()
        mf, energy = self._run_scf(target, charge, mult)
        self._record_results(target, charge_mult=(charge, mult), energy=energy)
        return self._finalize_hessian(self._hessian_from_mf(mf, len(target)))

    @staticmethod
    def _hessian_from_mf(mf: Any, n_atoms: int) -> np.ndarray:
        hess = np.asarray(mf.Hessian().kernel(), dtype=np.float64)
        if hess.shape != (n_atoms, n_atoms, 3, 3):
            raise RuntimeError(
                f"Unexpected PySCF Hessian shape {hess.shape}, expected ({n_atoms}, {n_atoms}, 3, 3)"
            )
        h = hess.transpose(0, 2, 1, 3).reshape(3 * n_atoms, 3 * n_atoms)
        return np.asarray(h * _HA_PER_BOHR2_TO_EV_PER_A2, dtype=np.float64)

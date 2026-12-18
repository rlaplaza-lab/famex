"""A lightweight MockCalculator for tests and CI.

Implements a minimal ASE Calculator-like interface to return simple
energies and harmonic forces so tests can run without heavy ML deps.
Enhanced with TinyFF-inspired pairwise interactions for more realistic behavior.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.data import covalent_radii

# Constants for mock potential calculations
from ase.units import Ang, eV

from famex.core.charge_spin import DEFAULT_CHARGE, DEFAULT_MULTIPLICITY
from famex.utils.device import normalize_device

BOND_TOLERANCE_FACTOR = 1.25  # Multiplier for covalent radius cutoff
MIN_BOND_CUTOFF = 2.0 * Ang  # Minimum bond cutoff distance
BOND_SWITCH_ON_RATIO = 0.90  # Quintic bond->LJ taper start fraction of cutoff
BOND_SWITCH_OFF_RATIO = 1.40  # Quintic bond->LJ taper end fraction of cutoff
LJ_SOFTCORE_RATIO = 0.80  # Soft-core radius fraction of sigma to avoid short-range LJ blow-up
LJ_TAPER_ON_RATIO = 0.85  # Quintic taper start fraction of lj_cutoff
DEFAULT_FORCE_CONSTANT = 1.0 * eV / Ang**2  # Default harmonic force constant
DEFAULT_ANGLE_FORCE_RATIO = 0.5  # Angle force constant as fraction of bond force constant

# Non-bonded interaction parameters (TinyFF-inspired)
DEFAULT_EPSILON = 0.1 * eV  # LJ well depth
DEFAULT_SIGMA = 3.4 * Ang  # LJ size parameter
LJ_CUTOFF = 10.0 * Ang  # Cutoff for non-bonded interactions


def _quintic_switch(dist: float, r_on: float, r_off: float) -> tuple[float, float]:
    """Return C² quintic switching weight ``w(r)`` and ``dw/dr`` over ``[r_on, r_off]``."""
    if dist <= r_on or r_off <= r_on:
        return 1.0, 0.0
    if dist >= r_off:
        return 0.0, 0.0
    inv_span = 1.0 / (r_off - r_on)
    t = (dist - r_on) * inv_span
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    weight = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5
    dweight_dr = (-30.0 * t2 + 60.0 * t3 - 30.0 * t4) * inv_span
    return weight, dweight_dr


class MockCalculator(Calculator):
    """Simple mock calculator for testing and CI.

    This calculator implements a minimal ASE Calculator-like interface to return
    simple energies and harmonic forces so tests can run without heavy ML dependencies.

    Parameters
    ----------
    backend : str, default "generic"
        Backend identifier for the mock calculator
    force_constant : float, default 1.0
        Force constant for harmonic potential calculations
    charge : int, default 0
        Total charge of the system
    mult : int, default 1
        Spin multiplicity (2S + 1)
    **kwargs
        Additional arguments passed to ASE Calculator

    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        backend: str = "generic",
        force_constant: float = DEFAULT_FORCE_CONSTANT,
        **kwargs: Any,
    ) -> None:
        """Initialize the mock calculator.

        Parameters
        ----------
        backend : str, default "generic"
            Backend identifier for the mock calculator
        force_constant : float, default 1.0
            Force constant for harmonic potential calculations
        **kwargs
            Additional arguments passed to ASE Calculator

        """
        raw_device = kwargs.get("device")
        resolved_device = (
            normalize_device(str(raw_device))
            if isinstance(raw_device, str) and raw_device.strip()
            else "cpu"
        )
        raw_model_name = kwargs.get("model_name")
        resolved_model_name = str(raw_model_name) if raw_model_name is not None else "mock-model"

        spin_candidates: list[tuple[str, Any]] = []
        for key in ("mult", "spin", "multiplicity"):
            val = kwargs.get(key)
            if val is not None:
                spin_candidates.append((key, val))
        if len(spin_candidates) > 1:
            first_key, first_val = spin_candidates[0]
            for other_key, other_val in spin_candidates[1:]:
                if other_val != first_val:
                    raise ValueError(
                        f"Conflicting spin values: {first_key}={first_val}, {other_key}={other_val}"
                    )

        super().__init__()
        self.backend = backend
        self.device: str = resolved_device
        self.model_name: str = resolved_model_name
        self.force_constant = float(force_constant)
        raw_charge = kwargs.get("charge")
        self.charge = DEFAULT_CHARGE if raw_charge is None else raw_charge
        self.mult = spin_candidates[0][1] if spin_candidates else DEFAULT_MULTIPLICITY
        self.default_charge = int(kwargs.get("default_charge", DEFAULT_CHARGE))
        self.default_spin = int(kwargs.get("default_spin", DEFAULT_MULTIPLICITY))
        # angle force constant (harmonic in angle space). Default is
        # moderately weaker than bond force to avoid over-constraining
        # small test systems.
        self.k_angle = float(kwargs.get("k_angle", DEFAULT_ANGLE_FORCE_RATIO * self.force_constant))

        # Non-bonded interaction parameters (TinyFF-inspired)
        self.epsilon = float(kwargs.get("epsilon", DEFAULT_EPSILON))
        self.sigma = float(kwargs.get("sigma", DEFAULT_SIGMA))
        self.lj_cutoff = float(kwargs.get("lj_cutoff", LJ_CUTOFF))
        self.use_nonbonded = kwargs.get("use_nonbonded", True)

    def copy(self) -> MockCalculator:
        """Return an independent calculator with the same physics parameters."""
        return MockCalculator(
            backend=self.backend,
            model_name=self.model_name,
            device=self.device,
            force_constant=self.force_constant,
            charge=self.charge,
            mult=self.mult,
            default_charge=self.default_charge,
            default_spin=self.default_spin,
            k_angle=self.k_angle,
            epsilon=self.epsilon,
            sigma=self.sigma,
            lj_cutoff=self.lj_cutoff,
            use_nonbonded=self.use_nonbonded,
        )

    def _lennard_jones_energy_force(
        self,
        dist: float,
        epsilon: float,
        sigma: float,
    ) -> tuple[float, float]:
        """Calculate smooth soft-core Lennard-Jones energy and force for a given distance."""
        if dist >= self.lj_cutoff or epsilon == 0.0 or sigma <= 0.0:
            return 0.0, 0.0

        s2 = sigma * sigma
        s6 = s2 * s2 * s2
        rc = LJ_SOFTCORE_RATIO * sigma
        rc2 = rc * rc
        rc6 = rc2 * rc2 * rc2

        r2 = dist * dist
        r5 = r2 * r2 * dist
        r6 = r5 * dist
        denom = r6 + rc6
        u = s6 / denom
        du_dr = -6.0 * u * (r5 / denom)

        raw_energy = 4.0 * epsilon * (u * u - u)
        draw_dr = 4.0 * epsilon * (2.0 * u - 1.0) * du_dr

        taper_on = LJ_TAPER_ON_RATIO * self.lj_cutoff
        w_lj, dw_lj = _quintic_switch(dist, taper_on, self.lj_cutoff)
        energy = w_lj * raw_energy
        denergy_dr = w_lj * draw_dr + dw_lj * raw_energy
        return energy, -denergy_dr

    def _harmonic_bond_energy_force(self, dist: float, r0: float, k: float) -> tuple[float, float]:
        """Calculate harmonic bond energy and force.

        Parameters
        ----------
        dist : float
            Current bond distance
        r0 : float
            Equilibrium bond distance
        k : float
            Force constant

        Returns
        -------
        tuple
            (energy, force_magnitude)

        """
        dr = dist - r0
        energy = 0.5 * k * dr * dr
        force_mag = -k * dr
        return energy, force_mag

    def _add_nonbonded_interactions(
        self,
        positions: np.ndarray,
        forces: np.ndarray,
        *,
        skip_pairs: set[tuple[int, int]] | None = None,
    ) -> float:
        """Accumulate Lennard-Jones energy and forces for non-bonded pairs."""
        skip = skip_pairs or set()
        natoms = len(positions)
        energy = 0.0
        for i in range(natoms):
            for j in range(i + 1, natoms):
                if (i, j) in skip:
                    continue
                rij = positions[i] - positions[j]
                dist = np.linalg.norm(rij)
                if dist <= self.lj_cutoff:
                    lj_energy, lj_force_mag = self._lennard_jones_energy_force(
                        float(dist),
                        self.epsilon,
                        self.sigma,
                    )
                    energy += lj_energy
                    fij = lj_force_mag * (rij / dist)
                    forces[i] += fij
                    forces[j] -= fij
        return energy

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        """Calculate energy and forces using harmonic potential.

        This method implements a simple harmonic potential based on covalent radii
        to provide realistic energies and forces for testing purposes.

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Atoms object to calculate properties for
        properties : list of str, optional
            Properties to calculate (energy, forces)
        system_changes : list, optional
            System changes since last calculation

        Notes
        -----
        The calculation uses pairwise harmonic bonds based on covalent radii
        and applies harmonic potential around equilibrium bond lengths.

        """
        if atoms is None and self.atoms is None:
            raise ValueError("atoms cannot be None")
        if properties is None:
            properties = self.implemented_properties
        if system_changes is None:
            system_changes = all_changes
        super().calculate(atoms, properties, system_changes)
        if self.atoms is None:
            raise ValueError("atoms cannot be None")
        atoms = self.atoms

        positions = atoms.get_positions()
        numbers = atoms.get_atomic_numbers()
        natoms = len(atoms)

        forces = np.zeros_like(positions)
        energy = 0.0

        k = float(self.force_constant)
        k_angle = float(self.k_angle)

        # Smooth C² bonded-to-nonbonded pairwise interactions + active bond tracking for angles.
        # Each active bond stores (neighbor_idx, weight, dweight_dr, unit_vec, dist).
        neighbors: dict[int, list[tuple[int, float, float, np.ndarray, float]]] = {
            idx: [] for idx in range(natoms)
        }
        active_bond_count = 0

        for i in range(natoms):
            for j in range(i + 1, natoms):
                r0 = float(covalent_radii[numbers[i]] + covalent_radii[numbers[j]])
                cutoff = max(r0 * BOND_TOLERANCE_FACTOR if r0 > 0 else 1.6, MIN_BOND_CUTOFF)
                r_eq = r0 if r0 > 0 else 1.0

                rij = positions[i] - positions[j]
                dist = float(np.linalg.norm(rij))
                if dist == 0.0:
                    rij = np.random.RandomState(0).normal(scale=1e-6, size=3)
                    dist = float(np.linalg.norm(rij))
                uij = rij / dist

                r_on = BOND_SWITCH_ON_RATIO * cutoff
                r_off = BOND_SWITCH_OFF_RATIO * cutoff
                w_bond, dw_bond = _quintic_switch(dist, r_on, r_off)

                if w_bond > 0.0:
                    active_bond_count += 1
                    neighbors[i].append((j, w_bond, dw_bond, -uij, dist))
                    neighbors[j].append((i, w_bond, dw_bond, uij, dist))
                    bond_energy, bond_force_mag = self._harmonic_bond_energy_force(dist, r_eq, k)
                else:
                    bond_energy, bond_force_mag = 0.0, 0.0

                if w_bond < 1.0 and self.use_nonbonded and dist < self.lj_cutoff:
                    nb_energy, nb_force_mag = self._lennard_jones_energy_force(
                        dist,
                        self.epsilon,
                        self.sigma,
                    )
                else:
                    nb_energy, nb_force_mag = 0.0, 0.0

                if w_bond == 1.0:
                    pair_energy = bond_energy
                    pair_force_mag = bond_force_mag
                elif w_bond == 0.0:
                    pair_energy = nb_energy
                    pair_force_mag = nb_force_mag
                else:
                    pair_energy = w_bond * bond_energy + (1.0 - w_bond) * nb_energy
                    denergy_dr = (
                        w_bond * (-bond_force_mag)
                        + (1.0 - w_bond) * (-nb_force_mag)
                        + dw_bond * (bond_energy - nb_energy)
                    )
                    pair_force_mag = -denergy_dr

                energy += pair_energy
                if pair_force_mag != 0.0:
                    fij = pair_force_mag * uij
                    forces[i] += fij
                    forces[j] -= fij

        if active_bond_count > 1 and k_angle != 0.0:
            for j in range(natoms):
                neigh = neighbors[j]
                if len(neigh) < 2:
                    continue
                for a in range(len(neigh)):
                    i, w1, dw1, r1_norm, n1 = neigh[a]
                    if n1 < 1e-8:
                        continue
                    for b in range(a + 1, len(neigh)):
                        k_idx, w2, dw2, r2_norm, n2 = neigh[b]
                        if n2 < 1e-8:
                            continue

                        cos_angle = float(np.dot(r1_norm, r2_norm))
                        cos_angle = max(-1.0, min(1.0, cos_angle))

                        cos_eq = 0.0
                        dcos = cos_angle - cos_eq
                        ang_energy_raw = 0.5 * k_angle * dcos * dcos
                        w_ang = w1 * w2
                        energy += w_ang * ang_energy_raw

                        force_mag = -w_ang * k_angle * dcos
                        fi = force_mag * (r2_norm - cos_angle * r1_norm) / n1
                        fk = force_mag * (r1_norm - cos_angle * r2_norm) / n2

                        if dw1 != 0.0 and ang_energy_raw != 0.0:
                            fi += -(dw1 * w2 * ang_energy_raw) * r1_norm
                        if dw2 != 0.0 and ang_energy_raw != 0.0:
                            fk += -(w1 * dw2 * ang_energy_raw) * r2_norm

                        fj = -(fi + fk)
                        forces[i] += fi
                        forces[j] += fj
                        forces[k_idx] += fk

        self.results = {"energy": float(energy), "forces": forces}
        return


__all__ = ["MockCalculator"]

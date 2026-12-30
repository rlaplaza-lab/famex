"""A lightweight MockCalculator for tests and CI.

Implements a minimal ASE Calculator-like interface to return simple
energies and harmonic forces so tests can run without heavy ML deps.
Enhanced with TinyFF-inspired pairwise interactions for more realistic behavior.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.data import covalent_radii

# Constants for mock potential calculations
from ase.units import Ang, eV

from famex.backends.constants import BACKEND_MOCK, DEFAULT_MOCK_MODEL
from famex.potentials.base_potential import BasePotential
from famex.utils.validation import require_non_periodic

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
_DEFAULT_FALLBACK_REQ = 1.0 * Ang  # Fallback r_eq if covalent radius sum is 0
_ZERO_DIST_JITTER_SCALE = 1e-6 * Ang  # Deterministic jitter for coincident atoms
_MIN_ANGLE_BOND_LENGTH = 1e-8 * Ang  # Floor bond length for angle evaluation
_EQ_ANGLE_COS = 0.0  # Equilibrium cosine for harmonic angle potential (90 deg)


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


class MockCalculator(BasePotential):
    """Lightweight harmonic + soft-core LJ ASE calculator for tests and CI."""

    implemented_properties = ["energy", "forces"]
    _default_backend = BACKEND_MOCK
    _default_model_name = DEFAULT_MOCK_MODEL
    _use_delegated_calculate = False

    def __init__(
        self,
        backend: str = BACKEND_MOCK,
        force_constant: float = DEFAULT_FORCE_CONSTANT,
        **kwargs: Any,
    ) -> None:
        self.force_constant = float(force_constant)
        # angle force constant (harmonic in angle space). Default is
        # moderately weaker than bond force to avoid over-constraining
        # small test systems.
        self.k_angle = float(kwargs.pop("k_angle", DEFAULT_ANGLE_FORCE_RATIO * self.force_constant))

        # Non-bonded interaction parameters (TinyFF-inspired)
        self.epsilon = float(kwargs.pop("epsilon", DEFAULT_EPSILON))
        self.sigma = float(kwargs.pop("sigma", DEFAULT_SIGMA))
        self.lj_cutoff = float(kwargs.pop("lj_cutoff", LJ_CUTOFF))
        self.use_nonbonded = bool(kwargs.pop("use_nonbonded", True))

        super().__init__(backend=backend, **kwargs)
        self._calc = object()

    def _load_calculator(self) -> None:
        if self._calc is None:
            self._calc = object()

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
        """Return harmonic bond ``(energy, force_magnitude)``."""
        dr = dist - r0
        return 0.5 * k * dr * dr, -k * dr

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        """Calculate pairwise bond, angle, and soft-core LJ energies and forces."""
        props = self._validate_requested_properties(properties)
        target = atoms if atoms is not None else self.atoms
        if target is None:
            raise ValueError("atoms cannot be None")
        require_non_periodic(target, "MockCalculator")
        cm = self._resolve_charge_mult(target)
        self._begin_calculate(target, charge_mult=cm)

        positions = target.get_positions()
        numbers = target.get_atomic_numbers()
        natoms = len(target)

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
                cutoff = max(r0 * BOND_TOLERANCE_FACTOR, MIN_BOND_CUTOFF)
                r_eq = r0 if r0 > 0 else _DEFAULT_FALLBACK_REQ

                rij = positions[i] - positions[j]
                dist = float(np.linalg.norm(rij))
                if dist == 0.0:
                    rij = np.random.default_rng(0).normal(scale=_ZERO_DIST_JITTER_SCALE, size=3)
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

                pair_energy = w_bond * bond_energy + (1.0 - w_bond) * nb_energy
                pair_force_mag = (
                    w_bond * bond_force_mag
                    + (1.0 - w_bond) * nb_force_mag
                    - dw_bond * (bond_energy - nb_energy)
                )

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
                    if n1 < _MIN_ANGLE_BOND_LENGTH:
                        continue
                    for b in range(a + 1, len(neigh)):
                        k_idx, w2, dw2, r2_norm, n2 = neigh[b]
                        if n2 < _MIN_ANGLE_BOND_LENGTH:
                            continue

                        cos_angle = float(np.dot(r1_norm, r2_norm))
                        cos_angle = max(-1.0, min(1.0, cos_angle))

                        dcos = cos_angle - _EQ_ANGLE_COS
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

        recorded: dict[str, Any] = {"energy": float(energy), "forces": forces}
        if "free_energy" in props:
            recorded["free_energy"] = float(energy)
        self._record_results(target, charge_mult=cm, **recorded)


__all__ = ["MockCalculator"]

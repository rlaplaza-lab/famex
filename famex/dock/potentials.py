"""Differentiable inter-fragment bias potentials for MLIP rigid docking (eV / eV·Å⁻¹)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from famex.dock.se3 import validate_fragments
from famex.embed.restraints import accumulate_pair_flat_bottom
from famex.io.reaction import covalent_radius_for_z
from famex.utils.kabsch import AXIS_NORM_TOL
from famex.utils.logging import get_famex_logger
from famex.utils.validation import bond_key

logger = get_famex_logger(__name__)

DEFAULT_CLASH_SCALE = 0.75
DEFAULT_K_CLASH = 25.0  # eV / Å^2
DEFAULT_K_REACTIVE = 2.0  # eV / Å^2
DEFAULT_K_CONFINE = 0.5  # eV / Å^2
DEFAULT_REACTIVE_WINDOW = (1.55, 2.15)
DEFAULT_CONFINE_PADDING = 4.0  # Å beyond sum of fragment radii


class DockingBiasPotential:
    """Smooth differentiable inter-fragment bias terms in eV and eV/Å.

    Combines inter-fragment soft clash walls, reactive-contact flat-bottom
    windows, outer centroid confinement walls, and an optional weak reference
    orientation tether.
    """

    def __init__(
        self,
        atomic_numbers: Sequence[int],
        fragments: Sequence[Sequence[int] | np.ndarray],
        *,
        reactive_pairs: Sequence[tuple[int, int]] = (),
        reactive_window_scale: tuple[float, float] = DEFAULT_REACTIVE_WINDOW,
        k_reactive: float = DEFAULT_K_REACTIVE,
        clash_scale: float = DEFAULT_CLASH_SCALE,
        k_clash: float = DEFAULT_K_CLASH,
        confinement_radii: Sequence[float] | None = None,
        k_confine: float = DEFAULT_K_CONFINE,
        reference_positions: np.ndarray | None = None,
        k_ref_tether: float = 0.0,
    ) -> None:
        self.n_atoms = len(atomic_numbers)
        self.fragments: tuple[np.ndarray, ...] = validate_fragments(
            fragments, self.n_atoms, min_fragments=0
        )
        radii = np.asarray([covalent_radius_for_z(int(z)) for z in atomic_numbers], dtype=float)
        frag_of = np.full(self.n_atoms, -1, dtype=int)
        for f_idx, f_atoms in enumerate(self.fragments):
            frag_of[f_atoms] = f_idx

        cross_parts = [
            (np.repeat(f_a, f_b.size), np.tile(f_b, f_a.size))
            for fa, f_a in enumerate(self.fragments)
            for f_b in self.fragments[fa + 1 :]
            if f_a.size and f_b.size
        ]
        empty_idx = np.empty(0, dtype=np.intp)
        self.clash_i = np.concatenate([p[0] for p in cross_parts]) if cross_parts else empty_idx
        self.clash_j = np.concatenate([p[1] for p in cross_parts]) if cross_parts else empty_idx
        self.clash_d = (
            float(clash_scale) * (radii[self.clash_i] + radii[self.clash_j])
            if self.clash_i.size
            else np.empty(0, dtype=float)
        )
        self.k_clash = float(k_clash)

        rxn_set: set[tuple[int, int]] = set()
        intra_pairs: list[tuple[int, int]] = []
        for a_raw, b_raw in reactive_pairs:
            a_i, b_i = int(a_raw), int(b_raw)
            if not (0 <= a_i < self.n_atoms and 0 <= b_i < self.n_atoms):
                raise ValueError(
                    f"Reactive pair {(a_i, b_i)} out of range for {self.n_atoms} atoms"
                )
            if frag_of[a_i] != frag_of[b_i]:
                rxn_set.add(bond_key(a_i, b_i))
            else:
                intra_pairs.append(bond_key(a_i, b_i))
        if intra_pairs:
            logger.warning(
                "Ignoring intra-fragment reactive_pairs %s (fragments are rigid).", intra_pairs
            )
        rxn = sorted(rxn_set)
        self.rxn_i = np.asarray([p[0] for p in rxn], dtype=np.intp)
        self.rxn_j = np.asarray([p[1] for p in rxn], dtype=np.intp)
        r0_rxn = radii[self.rxn_i] + radii[self.rxn_j] if rxn else np.empty(0, dtype=float)
        self.rxn_d_lo = float(reactive_window_scale[0]) * r0_rxn
        self.rxn_d_hi = float(reactive_window_scale[1]) * r0_rxn
        self.k_reactive = float(k_reactive)

        self.k_confine = float(k_confine)
        self.confinement_radii: np.ndarray | None = (
            np.asarray(confinement_radii, dtype=float) if confinement_radii is not None else None
        )
        expected_mob = max(len(self.fragments) - 1, 0)
        if self.confinement_radii is not None and self.confinement_radii.shape != (expected_mob,):
            raise ValueError(
                f"confinement_radii length {self.confinement_radii.size} does not match {expected_mob} mobile fragments"
            )
        self.k_ref_tether = float(k_ref_tether)
        if self.k_ref_tether > 0.0 and reference_positions is None:
            raise ValueError("k_ref_tether > 0 requires reference_positions")
        self.reference_positions: np.ndarray | None = (
            np.asarray(reference_positions, dtype=np.float64).copy()
            if reference_positions is not None and self.k_ref_tether > 0.0
            else None
        )
        if self.reference_positions is not None and self.reference_positions.shape != (
            self.n_atoms,
            3,
        ):
            raise ValueError(
                f"reference_positions shape {self.reference_positions.shape} does not match ({self.n_atoms}, 3)"
            )

    @classmethod
    def with_auto_confinement(
        cls,
        positions: np.ndarray,
        atomic_numbers: Sequence[int],
        fragments: Sequence[Sequence[int] | np.ndarray],
        *,
        padding: float = DEFAULT_CONFINE_PADDING,
        reactive_pairs: Sequence[tuple[int, int]] = (),
        reactive_window_scale: tuple[float, float] = DEFAULT_REACTIVE_WINDOW,
        k_reactive: float = DEFAULT_K_REACTIVE,
        clash_scale: float = DEFAULT_CLASH_SCALE,
        k_clash: float = DEFAULT_K_CLASH,
        k_confine: float = DEFAULT_K_CONFINE,
        reference_positions: np.ndarray | None = None,
        k_ref_tether: float = 0.0,
    ) -> DockingBiasPotential:
        """Build a :class:`DockingBiasPotential` computing confinement radii from fragment sizes."""
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape != (len(atomic_numbers), 3):
            raise ValueError(
                f"positions shape {pos.shape} does not match ({len(atomic_numbers)}, 3)"
            )
        bias = cls(
            atomic_numbers,
            fragments,
            reactive_pairs=reactive_pairs,
            reactive_window_scale=reactive_window_scale,
            k_reactive=k_reactive,
            clash_scale=clash_scale,
            k_clash=k_clash,
            k_confine=k_confine,
            reference_positions=reference_positions,
            k_ref_tether=k_ref_tether,
        )
        frag_radii = [
            float(np.max(np.linalg.norm((pts := pos[f]) - pts.mean(axis=0), axis=1)))
            if len(f) > 1
            else 1.5
            for f in bias.fragments
        ]
        r0 = frag_radii[0] if frag_radii else 1.5
        bias.confinement_radii = np.asarray(
            [r0 + rf + float(padding) for rf in frag_radii[1:]], dtype=float
        )
        return bias

    def energy_grad(
        self,
        coords: np.ndarray,
        *,
        include_reactive: bool = True,
        include_ref_tether: bool = True,
    ) -> tuple[float, np.ndarray]:
        """Return ``(bias_energy_eV, cart_grad_eV_per_Ang)`` of shape ``(N, 3)``."""
        pos = np.asarray(coords, dtype=np.float64).reshape(self.n_atoms, 3)
        grad = np.zeros_like(pos)
        energy = accumulate_pair_flat_bottom(
            pos, self.clash_i, self.clash_j, self.clash_d, None, self.k_clash, grad
        )
        if include_reactive:
            energy += accumulate_pair_flat_bottom(
                pos, self.rxn_i, self.rxn_j, self.rxn_d_lo, self.rxn_d_hi, self.k_reactive, grad
            )
        if self.k_confine > 0.0 and self.confinement_radii is not None and len(self.fragments) >= 2:
            f0 = self.fragments[0]
            c0, n0 = pos[f0].mean(axis=0), float(len(f0))
            for mob_i, f_atoms in enumerate(self.fragments[1:]):
                vec = pos[f_atoms].mean(axis=0) - c0
                dist = float(np.linalg.norm(vec))
                r_max = float(self.confinement_radii[mob_i])
                if dist > r_max and dist > AXIS_NORM_TOL:
                    over = dist - r_max
                    energy += 0.5 * self.k_confine * over * over
                    g_centroid = (self.k_confine * over / dist) * vec
                    grad[f_atoms] += g_centroid / float(len(f_atoms))
                    grad[f0] -= g_centroid / n0
        if include_ref_tether and self.k_ref_tether > 0.0 and self.reference_positions is not None:
            for f_atoms in self.fragments[1:]:
                diff = pos[f_atoms] - self.reference_positions[f_atoms]
                energy += 0.5 * self.k_ref_tether * float(np.sum(diff * diff))
                grad[f_atoms] += self.k_ref_tether * diff
        return float(energy), grad


__all__ = [
    "DEFAULT_CLASH_SCALE",
    "DEFAULT_CONFINE_PADDING",
    "DEFAULT_K_CLASH",
    "DEFAULT_K_CONFINE",
    "DEFAULT_K_REACTIVE",
    "DEFAULT_REACTIVE_WINDOW",
    "DockingBiasPotential",
]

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

    def _check_coords(self, arr: np.ndarray, name: str) -> np.ndarray:
        pos = np.asarray(arr, dtype=np.float64)
        if pos.shape != (self.n_atoms, 3):
            raise ValueError(f"{name} shape {pos.shape} does not match ({self.n_atoms}, 3)")
        return pos

    def _parse_reactive_pairs(
        self, reactive_pairs: Sequence[tuple[int, int]], frag_of: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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
        return (
            np.asarray([p[0] for p in rxn], dtype=np.intp),
            np.asarray([p[1] for p in rxn], dtype=np.intp),
        )

    def _resolve_confinement_radii(
        self,
        confinement_radii: Sequence[float] | None,
        positions: np.ndarray | None,
        confinement_padding: float,
    ) -> np.ndarray | None:
        if confinement_radii is not None:
            radii = np.asarray(confinement_radii, dtype=float)
        elif positions is not None:
            pos = self._check_coords(positions, "positions")
            frag_radii = [
                float(np.max(np.linalg.norm((pts := pos[f]) - pts.mean(axis=0), axis=1)))
                if len(f) > 1
                else 1.5
                for f in self.fragments
            ]
            r0 = frag_radii[0] if frag_radii else 1.5
            radii = np.asarray(
                [r0 + rf + float(confinement_padding) for rf in frag_radii[1:]], dtype=float
            )
        else:
            return None
        expected_mob = max(len(self.fragments) - 1, 0)
        if radii.shape != (expected_mob,):
            raise ValueError(
                f"confinement_radii length {radii.size} does not match {expected_mob} mobile fragments"
            )
        return radii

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
        positions: np.ndarray | None = None,
        confinement_padding: float = DEFAULT_CONFINE_PADDING,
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

        iu, ju = np.triu_indices(self.n_atoms, k=1)
        cross = (frag_of[iu] >= 0) & (frag_of[ju] >= 0) & (frag_of[iu] != frag_of[ju])
        self.clash_i = np.asarray(iu[cross], dtype=np.intp)
        self.clash_j = np.asarray(ju[cross], dtype=np.intp)
        self.clash_d = float(clash_scale) * (radii[self.clash_i] + radii[self.clash_j])
        self.k_clash = float(k_clash)

        self.rxn_i, self.rxn_j = self._parse_reactive_pairs(reactive_pairs, frag_of)
        r0_rxn = radii[self.rxn_i] + radii[self.rxn_j]
        self.rxn_d_lo = float(reactive_window_scale[0]) * r0_rxn
        self.rxn_d_hi = float(reactive_window_scale[1]) * r0_rxn
        self.k_reactive = float(k_reactive)

        self.k_confine = float(k_confine)
        self.confinement_radii = self._resolve_confinement_radii(
            confinement_radii, positions, confinement_padding
        )
        self.k_ref_tether = float(k_ref_tether)
        if self.k_ref_tether > 0.0 and reference_positions is None:
            raise ValueError("k_ref_tether > 0 requires reference_positions")
        self.reference_positions: np.ndarray | None = (
            self._check_coords(reference_positions, "reference_positions").copy()
            if reference_positions is not None and self.k_ref_tether > 0.0
            else None
        )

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

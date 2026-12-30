"""PathManager class for handling reaction pathways and path operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms

from famex.constraints import clone_constraint, linear_frozen_mask
from famex.core.charge_spin import (
    DEFAULT_CHARGE,
    DEFAULT_MULTIPLICITY,
    copy_atoms_preserving_charge_spin,
    extract_charge_spin_from_atoms,
    reconcile_electronic_states,
    sync_atoms_charge_spin,
)
from famex.core.constraint_manager import is_managed_constraint
from famex.core.exceptions import CALCULATION_ERRORS
from famex.interpolation.strategies import get_interpolation_strategy
from famex.io.geometry import Geometry
from famex.io.xyz_io import cached_atoms_energy, cached_calculator_energy
from famex.optimizers.constants import DEFAULT_PATH_INTERPOLATION, DEFAULT_PATH_NPOINTS
from famex.potentials.torchsim_batch import evaluate_atoms_batch_properties
from famex.utils.kabsch import kabsch_rmsd
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    require_compatible_structures,
    require_int_at_least,
    require_non_periodic,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = get_famex_logger(__name__)

DEFAULT_DEDUP_RMSD_THRESHOLD: float = 0.1
DEFAULT_DEDUP_ENERGY_THRESHOLD: float = 1e-3
_SHARED_FROZEN_DOF_TOL: float = 1e-5


def _linear_frozen_mask_for_segment(start: Atoms, end: Atoms) -> np.ndarray | None:
    """Return boolean ``(N, 3)`` mask of linear frozen DOFs shared by ``start`` and ``end``."""
    if not start.constraints:
        return None
    orig_mask = linear_frozen_mask(start)
    if not bool(np.any(orig_mask)):
        return None
    agrees = (
        np.abs(np.asarray(end.get_positions()) - np.asarray(start.get_positions()))
        <= _SHARED_FROZEN_DOF_TOL
    )
    dropped = orig_mask & ~agrees
    if bool(np.any(dropped)):
        dropped_atoms = sorted(int(i) for i in np.flatnonzero(np.any(dropped, axis=1)))
        logger.warning(
            "Segment endpoints differ by more than %.1e Å on frozen atom indices %s; "
            "unfreezing those DOFs along this interpolation segment.",
            _SHARED_FROZEN_DOF_TOL,
            dropped_atoms,
        )
    mask = orig_mask & agrees
    return mask if bool(np.any(mask)) else None


class PathManager:
    """Reaction path built from two or more structures."""

    def __init__(
        self,
        structures: Sequence[Atoms] | Atoms,
        calculator: Any = None,
    ) -> None:
        structures_list = [structures] if isinstance(structures, Atoms) else list(structures)
        if len(structures_list) < 2:
            raise ValueError("PathManager requires at least 2 structures")

        self.structures: list[Geometry] = []
        for struct in structures_list:
            if not isinstance(struct, Atoms):
                raise TypeError(f"PathManager expects Atoms objects, got {type(struct).__name__}")
            if isinstance(struct, Geometry):
                require_non_periodic(struct, context="PathManager")
                geom = cast(Geometry, copy_atoms_preserving_charge_spin(struct, copy_calc=True))
            else:
                geom = Geometry(ase_atoms=struct)
            self.structures.append(geom)

        require_compatible_structures(
            self.structures,
            [f"path structure {i}" for i in range(len(self.structures))],
        )

        self._electronic_state = reconcile_electronic_states(
            self.structures, [f"structure {i}" for i in range(len(self.structures))]
        )
        self.calculator = calculator
        self.last_converged: bool | None = None
        if calculator is not None:
            for struct in self.structures:
                struct.calc = calculator

    @property
    def reactant(self) -> Geometry:
        """First structure of the path."""
        return self.structures[0]

    @property
    def product(self) -> Geometry:
        """Last structure of the path."""
        return self.structures[-1]

    def interpolate(
        self,
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_PATH_INTERPOLATION,
    ) -> list[Geometry]:
        """Interpolate a path through all structures."""
        npoints = require_int_at_least("npoints", npoints, 2)
        n_structures = len(self.structures)
        if npoints < n_structures:
            raise ValueError(
                f"npoints ({npoints}) must be >= number of structures ({n_structures})"
            )

        segments = n_structures - 1
        base_intervals, remainder = divmod(npoints - 1, segments)
        stitched_path: list[Geometry] = []
        self.last_converged = None
        segment_statuses: list[bool] = []
        for i in range(segments):
            nseg = base_intervals + (1 if i < remainder else 0) + 1
            seg_path, seg_converged = self._interpolate_segment(
                self.structures[i], self.structures[i + 1], nseg, method
            )
            if seg_converged is not None:
                segment_statuses.append(seg_converged)
            stitched_path.extend(seg_path if i == 0 else seg_path[1:])
        if segment_statuses:
            self.last_converged = all(segment_statuses)
        return stitched_path

    def _interpolate_segment(
        self,
        start: Geometry,
        end: Geometry,
        npoints: int,
        method: str,
    ) -> tuple[list[Geometry], bool | None]:
        start_coords = start.coords3d
        frozen_mask = _linear_frozen_mask_for_segment(start, end)
        strategy = get_interpolation_strategy(method)
        path_coords = strategy.interpolate(
            start_coords, end.coords3d, npoints, frozen_mask=frozen_mask
        )
        segment_converged: bool | None = getattr(strategy, "last_converged", None)

        rec_charge, rec_spin, charge_present, spin_present = self._electronic_state
        charge = (
            (rec_charge if rec_charge is not None else DEFAULT_CHARGE) if charge_present else None
        )
        spin = (
            (rec_spin if rec_spin is not None else DEFAULT_MULTIPLICITY) if spin_present else None
        )
        eff_calc = self.calculator if self.calculator is not None else start.calc

        path_geometries: list[Geometry] = []
        last_idx = len(path_coords) - 1
        for frame_idx, coords in enumerate(path_coords):
            frame_coords = np.asarray(coords, dtype=float).copy()
            if frozen_mask is not None and 0 < frame_idx < last_idx:
                frame_coords[frozen_mask] = start_coords[frozen_mask]
            template = end if frame_idx == last_idx else start
            path_geometries.append(
                template.with_positions(frame_coords, charge=charge, spin=spin, calculator=eff_calc)
            )
        return path_geometries, segment_converged

    @staticmethod
    def _try_batch_energies(structures: Sequence[Atoms]) -> list[float] | None:
        from famex.analysis.symmetry import (
            molecular_symmetry_from_calculator,
            unwrap_symmetry_calculator,
        )

        calculator = structures[0].calc
        if calculator is None:
            return None
        base_key = (
            unwrap_symmetry_calculator(calculator),
            molecular_symmetry_from_calculator(calculator),
        )
        if not all(
            a.calc is not None
            and (
                unwrap_symmetry_calculator(a.calc),
                molecular_symmetry_from_calculator(a.calc),
            )
            == base_key
            for a in structures
        ):
            return None
        batch_entries = evaluate_atoms_batch_properties(
            structures, calculator, properties=("energy",)
        )
        if batch_entries is None:
            return None
        return [float(item["energy"]) for item in batch_entries]

    @staticmethod
    def path_energies(path: Sequence[Atoms], *, image_label: str = "path") -> list[float]:
        """Evaluate potential energies along ``path``, using batched inference when supported."""
        path_list = list(path)
        if not path_list:
            raise RuntimeError("Path is empty; cannot select extrema")

        batched = PathManager._try_batch_energies(path_list)
        if batched is not None:
            return batched

        energies: list[float] = []
        for index, atoms in enumerate(path_list):
            try:
                energies.append(float(atoms.get_potential_energy()))
            except CALCULATION_ERRORS as exc:
                raise RuntimeError(
                    f"Failed to evaluate energy for {image_label} image {index}"
                ) from exc
        return energies

    @staticmethod
    def rank_ts_candidate_indices(energies: Sequence[float]) -> list[tuple[int, float]]:
        """Rank interior image indices: local energy peaks first, then remaining interior."""
        nimages = len(energies)
        start, end = (1, nimages - 1) if nimages > 2 else (0, nimages)
        peaks: list[tuple[int, float]] = []
        non_peaks: list[tuple[int, float]] = []
        for idx in range(start, end):
            e_i = float(energies[idx])
            if not np.isfinite(e_i):
                continue
            is_peak = (
                0 < idx < nimages - 1
                and np.isfinite(energies[idx - 1])
                and np.isfinite(energies[idx + 1])
                and e_i >= energies[idx - 1]
                and e_i >= energies[idx + 1]
            )
            (peaks if is_peak else non_peaks).append((idx, e_i))
        peaks.sort(key=lambda item: item[1], reverse=True)
        non_peaks.sort(key=lambda item: item[1], reverse=True)
        ranked = peaks + non_peaks
        if not ranked and nimages > 0:
            mid = nimages // 2
            return [(mid, float(energies[mid]))]
        return ranked

    @staticmethod
    def find_ts_guess(path: Sequence[Atoms]) -> tuple[Atoms, int]:
        """Return the best TS guess image of a path (interior local peaks preferred)."""
        path_list = list(path)
        energies = PathManager.path_energies(path_list)
        for index, energy in enumerate(energies):
            if not np.isfinite(energy):
                raise RuntimeError(
                    f"Non-finite energy ({energy}) encountered for path image {index}"
                )
        ts_index = PathManager.rank_ts_candidate_indices(energies)[0][0]
        return path_list[ts_index], ts_index

    @staticmethod
    def _rmsd_from_arrays(
        n1: np.ndarray, p1: np.ndarray, n2: np.ndarray, p2: np.ndarray, *, align: bool
    ) -> float:
        if len(n1) != len(n2) or not np.array_equal(n1, n2):
            return float("inf")
        if len(n1) == 0:
            return float("nan")
        if not align:
            return float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=1))))
        return kabsch_rmsd(p1, p2)

    @staticmethod
    def _cached_or_eval_energies(structures: list[Atoms]) -> list[float | None]:
        """Resolve energies using valid cached values first, batch-evaluating only missing ones."""
        energies: list[float | None] = [None] * len(structures)
        missing_calc_indices: list[int] = []

        for i, atoms in enumerate(structures):
            if atoms.calc is not None:
                cached_calc = cached_calculator_energy(atoms)
                if cached_calc is not None:
                    energies[i] = cached_calc
                else:
                    missing_calc_indices.append(i)
            else:
                val = cached_atoms_energy(atoms)
                if val is not None:
                    energies[i] = val
                else:
                    logger.debug("Energy unavailable for structure %s", i + 1)

        if not missing_calc_indices:
            return energies

        missing_structures = [structures[i] for i in missing_calc_indices]
        batched = PathManager._try_batch_energies(missing_structures)
        if batched is not None:
            for idx, energy in zip(missing_calc_indices, batched, strict=True):
                energies[idx] = energy if np.isfinite(energy) else None
            return energies

        for idx in missing_calc_indices:
            atoms = structures[idx]
            try:
                energy = float(atoms.get_potential_energy())
                energies[idx] = energy if np.isfinite(energy) else None
                continue
            except CALCULATION_ERRORS:
                pass
            val = cached_atoms_energy(atoms)
            if val is not None:
                energies[idx] = val
            else:
                logger.debug("Energy unavailable for structure %s", idx + 1)
        return energies

    @staticmethod
    def filter_redundant_structures(
        structures: list[Atoms],
        input_structures: list[Atoms] | None = None,
        rmsd_threshold: float = DEFAULT_DEDUP_RMSD_THRESHOLD,
        energy_threshold: float = DEFAULT_DEDUP_ENERGY_THRESHOLD,
        strategy_name: str = "strategy",
        preserve_path_continuity: bool = False,
        align_rmsd: bool = True,
    ) -> tuple[list[Atoms], list[int], list[str]]:
        """Remove structures that duplicate an earlier one."""
        if not structures:
            return [], [], []

        filtered_structures: list[Atoms] = []
        removed_indices: list[int] = []
        warning_messages: list[str] = []

        energies = PathManager._cached_or_eval_energies(structures)
        struct_nums = [a.get_atomic_numbers() for a in structures]
        struct_pos = [a.get_positions() for a in structures]

        if input_structures:
            inp_nums = [a.get_atomic_numbers() for a in input_structures]
            inp_pos = [a.get_positions() for a in input_structures]
            if all(
                any(
                    PathManager._rmsd_from_arrays(
                        struct_nums[i], struct_pos[i], inp_nums[j], inp_pos[j], align=align_rmsd
                    )
                    < rmsd_threshold
                    for j in range(len(input_structures))
                )
                for i in range(len(structures))
            ):
                warning_messages.append(
                    f"{strategy_name} only found input structures. "
                    "No new optimized structures were discovered."
                )

        kept_indices: list[int] = []
        last_index = len(structures) - 1

        for i, atoms in enumerate(structures):
            match: tuple[float, float] | None = None
            energy_i = energies[i]
            is_protected_endpoint = preserve_path_continuity and i in (0, last_index)

            if energy_i is not None and not is_protected_endpoint:
                for kept_idx in kept_indices:
                    energy_j = energies[kept_idx]
                    if energy_j is None:
                        continue
                    energy_diff = abs(energy_i - energy_j)
                    if not (energy_diff < energy_threshold):
                        continue
                    rmsd = PathManager._rmsd_from_arrays(
                        struct_nums[i],
                        struct_pos[i],
                        struct_nums[kept_idx],
                        struct_pos[kept_idx],
                        align=align_rmsd,
                    )
                    if np.isfinite(rmsd) and rmsd < rmsd_threshold:
                        match = (rmsd, energy_diff)
                        break

            if match is not None:
                removed_indices.append(i)
                warning_messages.append(
                    f"Removed redundant structure {i + 1} "
                    f"(RMSD: {match[0]:.3f} Å, ΔE: {match[1]:.3f} eV)"
                )
            else:
                filtered_structures.append(atoms)
                kept_indices.append(i)

        if removed_indices:
            warning_messages.insert(
                0,
                f"{strategy_name} removed {len(removed_indices)} redundant structures "
                f"out of {len(structures)} total structures.",
            )
        return filtered_structures, removed_indices, warning_messages

    @staticmethod
    def _anchor_managed_constraints(explorer: Any, struct_list: Sequence[Atoms]) -> None:
        """Apply Explorer-managed constraints on index 0 and mirror them onto ``struct_list[1:]``."""
        apply_constraints_fn = getattr(explorer, "apply_constraints", None) if explorer else None
        if not struct_list or not callable(apply_constraints_fn):
            return
        apply_constraints_fn(struct_list[0])
        managed_first = [c for c in struct_list[0].constraints if is_managed_constraint(c)]
        for other in struct_list[1:]:
            if managed_first:
                user_only = [c for c in other.constraints if not is_managed_constraint(c)]
                other.set_constraint(user_only + [clone_constraint(c) for c in managed_first])
            else:
                apply_constraints_fn(other)

    @staticmethod
    def prepare_constrained_endpoints(
        explorer: Any,
        structures: Sequence[Atoms],
    ) -> list[Atoms]:
        """Anchor Explorer-managed constraints on endpoint 0 and clone across all endpoints."""
        prepared = [copy_atoms_preserving_charge_spin(a, copy_calc=True) for a in structures]
        PathManager._anchor_managed_constraints(explorer, prepared)
        return prepared

    @staticmethod
    def attach_calculators(
        explorer: Any,
        structures: Sequence[Atoms] | Atoms,
        *,
        needs_hessian: bool = False,
        use_manager_symmetry: bool = True,
    ) -> Any | None:
        """Attach the Explorer's calculator and constraints to structures."""
        struct_list = [structures] if isinstance(structures, Atoms) else list(structures)
        if not struct_list:
            return None

        default_charge = getattr(explorer, "default_charge", DEFAULT_CHARGE)
        default_spin = getattr(explorer, "default_spin", DEFAULT_MULTIPLICITY)
        for struct in struct_list:
            charge, spin, charge_present, spin_present = extract_charge_spin_from_atoms(
                struct,
                default_charge=default_charge,
                default_spin=default_spin,
                return_presence=True,
            )
            sync_atoms_charge_spin(
                struct, charge, spin, charge_present=charge_present, spin_present=spin_present
            )
            if use_manager_symmetry:
                explorer._create_and_attach_calculator(struct, needs_hessian=needs_hessian)
            else:
                explorer._create_and_attach_calculator(
                    struct, needs_hessian=needs_hessian, use_manager_symmetry=False
                )
        PathManager._anchor_managed_constraints(explorer, struct_list)
        return struct_list[0].calc

    def __str__(self) -> str:
        return f"PathManager({len(self.reactant)} atoms, {len(self.structures)} structures)"

    def __repr__(self) -> str:
        return self.__str__()

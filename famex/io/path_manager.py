"""PathManager class for handling reaction pathways and path operations."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms

from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.interpolation.strategies import get_interpolation_strategy
from famex.io.geometry import Geometry
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.kabsch import kabsch_rmsd
from famex.utils.logging import get_famex_logger
from famex.utils.validation import validate_atoms_compatibility

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = get_famex_logger(__name__)


def _additive_constraint_energy(atoms: Atoms) -> float:
    """Return total additive restraint energy from constraints on ``atoms``."""
    total = 0.0
    for constraint in getattr(atoms, "constraints", ()) or ():
        adjust_fn = getattr(constraint, "adjust_potential_energy", None)
        if callable(adjust_fn):
            total += float(adjust_fn(atoms))
    return total


class PathManager:
    """Reaction path built from two or more structures."""

    def __init__(
        self,
        structures: Sequence[Atoms] | Atoms,
        calculator: Any = None,
        name: str | None = None,
    ) -> None:
        self.name = name or "PathManager"

        if isinstance(structures, Atoms):
            structures_list = [structures]
        else:
            structures_list = list(structures)

        if len(structures_list) < 2:
            msg = "PathManager requires at least 2 structures"
            raise ValueError(msg)

        self.structures: list[Geometry] = []
        for struct in structures_list:
            if not isinstance(struct, Atoms):
                raise TypeError(f"PathManager expects Atoms objects, got {type(struct).__name__}")
            if isinstance(struct, Geometry):
                geom = struct.copy()
                geom.calc = struct.calc
            else:
                geom = Geometry(ase_atoms=struct)
            self.structures.append(geom)

        for i in range(len(self.structures) - 1):
            validate_atoms_compatibility(
                self.structures[i],
                self.structures[i + 1],
                f"path segment {i}",
            )

        self.calculator = calculator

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
        npoints: int = 10,
        method: str = "linear",
    ) -> list[Geometry]:
        """Interpolate a path through all structures."""
        if npoints < 2:
            msg = "Need at least 2 points for interpolation"
            raise ValueError(msg)

        n_structures = len(self.structures)
        if npoints < n_structures:
            raise ValueError(
                f"npoints ({npoints}) must be >= number of structures ({n_structures})"
            )

        if n_structures == 2:
            return self._interpolate_segment(
                self.reactant,
                self.product,
                npoints,
                method,
            )

        segments = len(self.structures) - 1
        total_intervals = npoints - 1
        base_intervals = total_intervals // segments
        remainder = total_intervals % segments

        per_segment_npoints = []
        for i in range(segments):
            intervals = base_intervals + (1 if i < remainder else 0)
            per_segment_npoints.append(intervals + 1)

        stitched_path = []
        for i in range(segments):
            start_struct = self.structures[i]
            end_struct = self.structures[i + 1]
            nseg = per_segment_npoints[i]

            seg_path = self._interpolate_segment(
                start_struct,
                end_struct,
                nseg,
                method,
            )

            if i == 0:
                stitched_path.extend(seg_path)
            else:
                stitched_path.extend(seg_path[1:])

        return stitched_path

    def _interpolate_segment(
        self,
        start: Geometry,
        end: Geometry,
        npoints: int,
        method: str,
    ) -> list[Geometry]:
        start_coords = start.coords3d
        end_coords = end.coords3d

        interpolator = get_interpolation_strategy(method)
        path_coords = interpolator.interpolate(start_coords, end_coords, npoints)

        path_geometries = []
        symbols = list(start.get_chemical_symbols())
        cell = start.get_cell()
        pbc = start.get_pbc()
        charge, spin, charge_present, spin_present = extract_charge_spin_from_atoms(
            start, return_presence=True
        )
        for coords in path_coords:
            geom = Geometry(
                atoms=symbols,
                positions=coords,
                charge=charge if charge_present else None,
                mult=spin if spin_present else None,
                cell=cell,
                pbc=pbc,
            )
            if charge_present or spin_present:
                ensure_atoms_charge_spin(
                    geom,
                    charge,
                    spin,
                    overwrite_charge=charge_present,
                    overwrite_spin=spin_present,
                )
            if start.constraints:
                geom.set_constraint([copy.deepcopy(c) for c in start.constraints])

            if self.calculator is not None:
                geom.calc = self.calculator
            path_geometries.append(geom)

        return path_geometries

    @staticmethod
    def path_energies(path: Sequence[Atoms], *, image_label: str = "path") -> list[float]:
        path_list = list(path)
        if not path_list:
            raise RuntimeError("Path is empty; cannot select extrema")

        calculator = path_list[0].calc
        same_calculator = calculator is not None and all(
            atoms.calc is calculator for atoms in path_list
        )
        supports_batch = (
            same_calculator
            and hasattr(calculator, "calculate_batch")
            and hasattr(calculator, "supports_batch_evaluation")
            and calculator.supports_batch_evaluation
        )
        if supports_batch and calculator is not None:
            try:
                batch_results = calculator.calculate_batch(path_list, properties=["energy"])
                batch_energies = [
                    float(result["energy"]) + _additive_constraint_energy(atoms)
                    for atoms, result in zip(path_list, batch_results, strict=False)
                ]
                if len(batch_energies) == len(path_list):
                    return batch_energies
            except CALCULATION_ERRORS as exc:
                logger.warning(
                    "Batch path energy evaluation failed; falling back to serial: %s",
                    exc,
                )

        energies: list[float] = []
        for index, atoms in enumerate(path_list):
            try:
                energies.append(float(atoms.get_potential_energy()))
            except CALCULATION_ERRORS as exc:
                msg = f"Failed to evaluate energy for {image_label} image {index}"
                raise RuntimeError(msg) from exc
        return energies

    @staticmethod
    def find_ts_guess(path: Sequence[Atoms]) -> tuple[Atoms, int]:
        """Return the best TS guess image of a path.

        When ``len(path) >= 3``, interior images ``path[1:-1]`` are searched first
        (preferring interior local maxima over monotonic endpoints) so an
        endothermic product minimum is not mistaken for a transition state.
        """
        path_list = list(path)
        energies = PathManager.path_energies(path_list)
        for index, energy in enumerate(energies):
            if not np.isfinite(energy):
                msg = f"Non-finite energy ({energy}) encountered for path image {index}"
                raise RuntimeError(msg)
        if len(path_list) >= 3:
            local_peaks = [
                idx
                for idx in range(1, len(path_list) - 1)
                if energies[idx] >= energies[idx - 1] and energies[idx] >= energies[idx + 1]
            ]
            if local_peaks:
                ts_index = max(local_peaks, key=lambda idx: energies[idx])
            else:
                ts_index = 1 + int(np.argmax(energies[1:-1]))
            return path_list[ts_index], ts_index
        ts_index = energies.index(max(energies))
        return path_list[ts_index], ts_index

    @staticmethod
    def calculate_rmsd(
        atoms1: Atoms,
        atoms2: Atoms,
        align: bool = True,
    ) -> float:
        """Root-mean-square deviation between two structures, in Å."""
        if len(atoms1) != len(atoms2):
            return float("inf")

        pos1 = atoms1.get_positions()
        pos2 = atoms2.get_positions()

        if not align:
            diff = pos1 - pos2
            return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))

        return kabsch_rmsd(pos1, pos2)

    @staticmethod
    def filter_redundant_structures(
        structures: list[Atoms],
        input_structures: list[Atoms] | None = None,
        rmsd_threshold: float = 0.1,
        energy_threshold: float = 0.001,
        strategy_name: str = "strategy",
        preserve_path_continuity: bool = False,
        min_spacing: int = 1,
        align_rmsd: bool = True,
    ) -> tuple[list[Atoms], list[int], list[str]]:
        """Remove structures that duplicate an earlier one."""
        if not structures:
            return [], [], []

        filtered_structures: list[Atoms] = []
        removed_indices: list[int] = []
        warning_messages: list[str] = []
        n_duplicate_removed = 0
        n_spacing_removed = 0

        energies: list[float | None] = []
        for i, atoms in enumerate(structures):
            try:
                energy = float(atoms.get_potential_energy())
                energies.append(energy if np.isfinite(energy) else None)
            except CALCULATION_ERRORS:
                energies.append(None)
                logger.debug("Energy unavailable for structure %s", i + 1)

        if input_structures is not None and input_structures:
            input_only = all(
                any(
                    PathManager.calculate_rmsd(struct, input_struct, align=align_rmsd)
                    <= rmsd_threshold
                    for input_struct in input_structures
                )
                for struct in structures
            )

            if input_only:
                warning_messages.append(
                    f"{strategy_name} only found input structures. "
                    f"No new optimized structures were discovered.",
                )

        kept_indices: list[int] = []
        last_index = len(structures) - 1

        for i, atoms in enumerate(structures):
            is_redundant = False
            best_match_idx: int | None = None
            best_rmsd: float = float("inf")
            best_energy_diff: float = 0.0
            energy_i = energies[i]
            is_protected_endpoint = preserve_path_continuity and i in (0, last_index)

            if energy_i is not None and not is_protected_endpoint:
                for filtered_idx in kept_indices:
                    energy_j = energies[filtered_idx]
                    if energy_j is None:
                        continue
                    energy_diff = abs(energy_i - energy_j)
                    if not (energy_diff < energy_threshold):
                        continue

                    rmsd = PathManager.calculate_rmsd(
                        atoms,
                        structures[filtered_idx],
                        align=align_rmsd,
                    )
                    if not (np.isfinite(rmsd) and rmsd < rmsd_threshold):
                        continue

                    is_redundant = True
                    best_match_idx = filtered_idx
                    best_rmsd = rmsd
                    best_energy_diff = energy_diff
                    break

            if (
                preserve_path_continuity
                and not is_redundant
                and not is_protected_endpoint
                and kept_indices
            ):
                last_kept = kept_indices[-1]
                spacing = i - last_kept
                if spacing < min_spacing:
                    is_redundant = True
                    removed_indices.append(i)
                    n_spacing_removed += 1
                    warning_messages.append(
                        f"Removed structure {i + 1} to maintain path continuity "
                        f"(spacing: {spacing}, minimum: {min_spacing})",
                    )
                    continue

            if is_redundant and best_match_idx is not None:
                removed_indices.append(i)
                n_duplicate_removed += 1
                warning_messages.append(
                    f"Removed redundant structure {i + 1} "
                    f"(RMSD: {best_rmsd:.3f} Å, ΔE: {best_energy_diff:.3f} eV)",
                )
            elif not is_redundant:
                filtered_structures.append(atoms)
                kept_indices.append(i)

        if removed_indices:
            if n_spacing_removed and not n_duplicate_removed:
                summary_label = "continuity-spaced structures"
            elif n_spacing_removed and n_duplicate_removed:
                summary_label = "redundant/continuity-spaced structures"
            else:
                summary_label = "redundant structures"
            warning_messages.insert(
                0,
                f"{strategy_name} removed {len(removed_indices)} {summary_label} "
                f"out of {len(structures)} total structures.",
            )

        return filtered_structures, removed_indices, warning_messages

    @staticmethod
    def attach_calculators(
        explorer: Any,
        structures: Sequence[Atoms] | Atoms,
        *,
        needs_hessian: bool = False,
    ) -> Any | None:
        """Attach the Explorer's calculator and constraints to structures."""
        struct_list = [structures] if isinstance(structures, Atoms) else list(structures)

        if not struct_list:
            return None

        for struct in struct_list:
            resolved_c, resolved_s = extract_charge_spin_from_atoms(
                struct,
                default_charge=explorer.default_charge,
                default_spin=explorer.default_spin,
            )
            ensure_atoms_charge_spin(struct, resolved_c, resolved_s, overwrite=False)

        for struct in struct_list:
            explorer._create_and_attach_calculator(struct, needs_hessian=needs_hessian)
            explorer._apply_constraints(struct)

        return struct_list[0].calc

    def __str__(self) -> str:
        return f"PathManager({len(self.reactant)} atoms, {len(self.structures)} structures)"

    def __repr__(self) -> str:
        return self.__str__()

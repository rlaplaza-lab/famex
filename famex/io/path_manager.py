"""PathManager class for handling reaction pathways and path operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms

from famex.interpolation.strategies import get_interpolation_strategy
from famex.io.geometry import Geometry
from famex.utils.hessian_ops import bond_key
from famex.utils.kabsch import kabsch_rmsd
from famex.utils.logging import get_famex_logger
from famex.utils.validation import validate_atoms_compatibility

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = get_famex_logger(__name__)


@dataclass
class StructureSimilarity:
    """Result of structure similarity comparison.

    Attributes
    ----------
    is_similar : bool
        Whether structures are considered similar
    rmsd : float
        RMSD value in Å
    energy_diff : float | None
        Energy difference in eV, or None if energy unavailable
    """

    is_similar: bool
    rmsd: float
    energy_diff: float | None


class PathManager:
    """Reaction path built from two or more structures.

    Holds the reactant, optional intermediates and product, generates
    interpolated paths between them, and provides helpers to pick a TS guess,
    compare structures and remove duplicates.

    Parameters
    ----------
    structures : Sequence[Atoms] or Atoms
        At least two structures with the same atoms, in path order.
    calculator : Any, optional
        Calculator attached to every structure and interpolated image.
    name : str, optional
        Label for the path; ``"PathManager"`` when omitted.

    Raises
    ------
    ValueError
        If fewer than two structures are given or they are not compatible.

    """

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
            if isinstance(struct, Atoms) and not isinstance(struct, Geometry):
                geom = Geometry(ase_atoms=struct)
            else:
                geom = struct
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
        """Interpolate a path through all structures.

        With intermediates, the points are split between the segments and the
        shared end points are not repeated.

        Parameters
        ----------
        npoints : int, default 10
            Total number of images, including the end points.
        method : {"linear", "geodesic", "idpp"}, default "linear"
            Interpolation method.

        Returns
        -------
        list[Geometry]
            Interpolated images from reactant to product.

        Raises
        ------
        ValueError
            If ``npoints`` is smaller than 2.

        """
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
        for coords in path_coords:
            geom = Geometry(
                atoms=list(start.get_chemical_symbols()),
                positions=coords,
                charge=start.charge,
                mult=start.mult,
            )

            if hasattr(geom, "info") and geom.info is not None:
                geom.info.setdefault("charge", start.charge)
                geom.info.setdefault("spin", start.mult)

            if self.calculator is not None:
                geom.calc = self.calculator
            path_geometries.append(geom)

        return path_geometries

    @staticmethod
    def path_energies(path: Sequence[Atoms], *, image_label: str = "path") -> list[float]:
        path_list = list(path)
        if not path_list:
            raise RuntimeError("Path is empty; cannot select extrema")

        from famex.strategies.utils import StrategyUtils

        calculator = next((atoms.calc for atoms in path_list if atoms.calc is not None), None)
        supports_batch = StrategyUtils.check_batch_support(calculator)
        if supports_batch and calculator is not None:
            try:
                batch_results = calculator.calculate_batch(
                    path_list, properties=["energy", "forces"]
                )
                energies = [float(result["energy"]) for result in batch_results]
                if len(energies) == len(path_list):
                    return energies
            except (RuntimeError, AttributeError, TypeError, KeyError, ValueError, OSError) as exc:
                logger.warning(
                    "Batch path energy evaluation failed; falling back to serial: %s",
                    exc,
                )

        energies = []
        for index, atoms in enumerate(path_list):
            try:
                energies.append(float(atoms.get_potential_energy()))
            except (RuntimeError, ValueError, OSError, TypeError) as exc:
                msg = f"Failed to evaluate energy for {image_label} image {index}"
                raise RuntimeError(msg) from exc
        return energies

    @staticmethod
    def find_ts_guess(path: Sequence[Atoms]) -> tuple[Atoms, int]:
        """Return the highest-energy image of a path as a TS guess.

        Parameters
        ----------
        path : Sequence[Atoms]
            Images with calculators attached.

        Returns
        -------
        tuple[Atoms, int]
            The highest-energy image and its index.

        Raises
        ------
        RuntimeError
            If the path is empty or an energy cannot be evaluated.

        """
        energies = PathManager.path_energies(path)
        ts_index = energies.index(max(energies))
        return path[ts_index], ts_index

    @staticmethod
    def calculate_rmsd(
        atoms1: Atoms,
        atoms2: Atoms,
        align: bool = True,
    ) -> float:
        """Root-mean-square deviation between two structures, in Å.

        Parameters
        ----------
        atoms1, atoms2 : Atoms
            Structures to compare, with atoms in the same order.
        align : bool, default True
            Superimpose the structures (Kabsch) before computing the RMSD.

        Returns
        -------
        float
            RMSD in Å, or ``inf`` if the atom counts differ.

        """
        if len(atoms1) != len(atoms2):
            return float("inf")

        pos1 = atoms1.get_positions()
        pos2 = atoms2.get_positions()

        if not align:
            diff = pos1 - pos2
            return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))

        return kabsch_rmsd(pos1, pos2)

    @staticmethod
    def calculate_structure_similarity(
        atoms1: Atoms,
        atoms2: Atoms,
        rmsd_threshold: float,
        energy_threshold: float,
        energy1: float | None = None,
        energy2: float | None = None,
        align: bool = True,
        rmsd: float | None = None,
        *,
        trust_energies: bool = False,
    ) -> StructureSimilarity:
        """Decide whether two structures are the same within thresholds.

        Parameters
        ----------
        atoms1, atoms2 : Atoms
            Structures to compare.
        rmsd_threshold : float
            Maximum RMSD in Å.
        energy_threshold : float
            Maximum energy difference in eV.
        energy1, energy2 : float, optional
            Known energies in eV; computed from the calculators when omitted
            unless ``trust_energies`` is True.
        align : bool, default True
            Superimpose the structures before computing the RMSD.
        rmsd : float, optional
            Precomputed RMSD; calculated when omitted.
        trust_energies : bool, default False
            When True, use the provided ``energy1``/``energy2`` as-is (including
            ``None``) and do not re-fetch from the calculators.

        Returns
        -------
        StructureSimilarity
            Whether they are similar, with the RMSD and energy difference.

        """
        if rmsd is None:
            rmsd = PathManager.calculate_rmsd(atoms1, atoms2, align=align)

        if not trust_energies:
            if energy1 is None:
                energy1 = atoms1.get_potential_energy()
            if energy2 is None:
                energy2 = atoms2.get_potential_energy()
        elif energy1 is None or energy2 is None:
            raise ValueError(
                "trust_energies=True requires both energy1 and energy2; "
                "cannot decide similarity on RMSD alone."
            )

        energy_diff = abs(energy1 - energy2)
        is_similar = rmsd < rmsd_threshold and energy_diff < energy_threshold

        return StructureSimilarity(
            is_similar=is_similar,
            rmsd=rmsd,
            energy_diff=energy_diff,
        )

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
        """Remove structures that duplicate an earlier one.

        A structure is redundant when it is within ``rmsd_threshold`` and
        ``energy_threshold`` of a structure already kept.

        Parameters
        ----------
        structures : list[Atoms]
            Structures to filter, in order.
        input_structures : list[Atoms], optional
            Original inputs; a warning is added if the results only reproduce them.
        rmsd_threshold : float, default 0.1
            RMSD in Å below which structures may be duplicates.
        energy_threshold : float, default 0.001
            Energy difference in eV below which structures may be duplicates.
        strategy_name : str, default "strategy"
            Name used in warning messages.
        preserve_path_continuity : bool, default False
            Also drop structures closer than ``min_spacing`` positions to the last
            kept one.
        min_spacing : int, default 1
            Minimum index spacing when ``preserve_path_continuity`` is set.
        align_rmsd : bool, default True
            Superimpose structures before computing the RMSD.

        Returns
        -------
        tuple[list[Atoms], list[int], list[str]]
            Kept structures, indices of removed structures, and warning messages.

        """
        if not structures:
            return [], [], []

        filtered_structures: list[Atoms] = []
        removed_indices = []
        warning_messages = []

        energies: list[float | None] = []
        for i, atoms in enumerate(structures):
            try:
                energy = atoms.get_potential_energy()
                energies.append(energy)
            except (RuntimeError, ValueError, AttributeError):
                energies.append(None)
                logger.debug("Energy unavailable for structure %s", i + 1)

        if input_structures is not None and input_structures:
            input_only = True
            key_indices = [0, len(structures) - 1] if len(structures) > 1 else [0]
            for struct_idx in key_indices:
                struct = structures[struct_idx]
                for input_struct in input_structures:
                    rmsd = PathManager.calculate_rmsd(struct, input_struct, align=align_rmsd)
                    if rmsd > rmsd_threshold:
                        input_only = False
                        break
                if not input_only:
                    break

            if input_only:
                warning_messages.append(
                    f"{strategy_name} only found input structures. "
                    f"No new optimized structures were discovered.",
                )

        rmsd_cache: dict[tuple[int, int], float] = {}

        def get_cached_rmsd(idx1: int, idx2: int) -> float:
            key = bond_key(idx1, idx2)
            if key not in rmsd_cache:
                rmsd_cache[key] = PathManager.calculate_rmsd(
                    structures[idx1],
                    structures[idx2],
                    align=align_rmsd,
                )
            return rmsd_cache[key]

        kept_indices: list[int] = []

        for i, atoms in enumerate(structures):
            is_redundant = False
            best_match_idx: int | None = None
            best_rmsd: float = float("inf")
            best_energy_diff: float | None = None

            for filtered_idx in kept_indices:
                rmsd = get_cached_rmsd(i, filtered_idx)
                if rmsd >= rmsd_threshold:
                    continue

                energy_i = energies[i]
                energy_j = energies[filtered_idx]

                if energy_i is None or energy_j is None:
                    continue

                similarity = PathManager.calculate_structure_similarity(
                    atoms,
                    structures[filtered_idx],
                    rmsd_threshold,
                    energy_threshold,
                    energy1=energy_i,
                    energy2=energy_j,
                    align=align_rmsd,
                    rmsd=rmsd,
                    trust_energies=True,
                )

                if similarity.is_similar:
                    is_redundant = True
                    best_match_idx = filtered_idx
                    best_rmsd = similarity.rmsd
                    best_energy_diff = similarity.energy_diff
                    break

            if preserve_path_continuity and not is_redundant and kept_indices:
                last_kept = kept_indices[-1]
                spacing = i - last_kept
                if spacing < min_spacing:
                    is_redundant = True
                    removed_indices.append(i)
                    warning_messages.append(
                        f"Removed structure {i + 1} to maintain path continuity "
                        f"(spacing: {spacing}, minimum: {min_spacing})",
                    )
                    continue

            if is_redundant and best_match_idx is not None:
                removed_indices.append(i)
                energy_str = (
                    f"ΔE: {best_energy_diff:.3f} eV"
                    if best_energy_diff is not None
                    else "energy unavailable"
                )
                warning_messages.append(
                    f"Removed redundant structure {i + 1} (RMSD: {best_rmsd:.3f} Å, {energy_str})",
                )
            elif not is_redundant:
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
    def attach_calculators(explorer: Any, structures: Sequence[Atoms] | Atoms) -> Any | None:
        """Attach the Explorer's calculator and constraints to structures.

        Missing ``charge``/``spin`` entries in ``info`` are filled from the
        Explorer defaults.

        Parameters
        ----------
        explorer : Explorer
            Explorer that creates the calculators.
        structures : Sequence[Atoms] or Atoms
            Structures to set up (modified in place).

        Returns
        -------
        Any or None
            Calculator of the first structure, or ``None`` if there are none.

        """
        struct_list = [structures] if isinstance(structures, Atoms) else list(structures)

        if not struct_list:
            return None

        for struct in struct_list:
            if hasattr(struct, "info") and struct.info is not None:
                struct.info.setdefault("charge", explorer.default_charge)
                struct.info.setdefault("spin", explorer.default_spin)

        for struct in struct_list:
            explorer._create_and_attach_calculator(struct)
            explorer._apply_constraints(struct)

        return struct_list[0].calc

    def __str__(self) -> str:
        return f"PathManager({len(self.reactant)} atoms, {len(self.structures)} structures)"

    def __repr__(self) -> str:
        return self.__str__()

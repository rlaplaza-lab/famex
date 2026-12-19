"""Vibrational frequency analysis for FAMEX."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from numpy.typing import NDArray

from famex.analysis.hessian import HessianCalculator
from famex.analysis.molecular_properties import determine_degrees_of_freedom
from famex.analysis.normal_modes import convert_frequency_unit
from famex.analysis.physics_constants import (
    DEFAULT_FD_HESSIAN_DELTA,
    DEFAULT_FREQ_CUTOFF,
    DEFAULT_HESSIAN_BATCH_CHUNK_SIZE,
    DEFAULT_NOISE_SAMPLES,
    DEFAULT_TARGET_FORCE_NOISE,
    ENERGY_FD_MAX_ATOMS,
    FORCE_NOISE_ENERGY_FD_THRESHOLD,
    HESSIAN_ASYMMETRY_WARN_THRESHOLD,
    IMAGINARY_MODE_THRESHOLD_CM,
    SMALL_NEGATIVE_FREQ_CUTOFF_CM,
    STANDARD_TEMPERATURE_K,
    filter_positive_frequencies,
    normalize_frequencies_cm1,
)
from famex.analysis.quasiharmonic import harmonic_zero_point_energy_ev
from famex.analysis.symmetry import finalize_assembled_hessian, unwrap_symmetry_calculator
from famex.analysis.thermodynamics import ThermodynamicProperties
from famex.analysis.utils import (
    compute_soft_constraint_hessian,
    displaced_atoms,
    get_calculator_property,
    has_calculator_property,
    validate_indices,
)
from famex.analysis.validation import validate_hessian
from famex.constraints import has_external_lab_tether
from famex.utils.calculation_errors import CALCULATION_ERRORS
from famex.utils.hessian_ops import (
    build_residual_tr_basis,
    coerce_square_hessian_shape,
    frequencies_from_hessian,
    project_hessian,
    symmetrize_hessian,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import FAMEXError

logger = get_famex_logger(__name__)


def select_vibrational_indices(
    frequencies: np.ndarray,
    nfree: int,
    imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
) -> np.ndarray:
    """Return indices of vibrational modes after dropping ``nfree`` rigid-body modes.

    Modes below ``-imag_threshold`` are never discarded as translational or
    rotational degrees of freedom.
    """
    idx_by_abs = np.argsort(np.abs(frequencies))
    keep = idx_by_abs[nfree:].tolist()

    for drop_i in idx_by_abs[:nfree]:
        if frequencies[drop_i] >= -imag_threshold:
            continue
        nonnegative = [k for k in keep if frequencies[k] >= 0.0]
        if not nonnegative:
            continue
        swap = min(nonnegative, key=lambda k: abs(frequencies[k]))
        keep[keep.index(swap)] = drop_i

    return np.asarray(keep, dtype=int)


class FrequencyAnalysis:
    """Vibrational frequency analysis from the Cartesian Hessian.

    Builds or receives the Hessian, projects out translations and rotations,
    diagonalizes the mass-weighted Hessian, and derives frequencies, normal
    modes, zero-point energy, stationary-point checks and thermochemistry.
    The Hessian is computed on first use.

    Parameters
    ----------
    atoms : Atoms
        Structure to analyze. ``calculator`` is attached to it.
    calculator : Any
        ASE-compatible calculator providing forces (and, if available, an
        analytical Hessian).
    delta : float, default 0.01
        Finite-difference displacement in Å.
    richardson : bool, default False
        Use Richardson extrapolation for finite-difference Hessians.
    delta2 : float, optional
        Second displacement in Å for Richardson extrapolation.
    nfree : int, optional
        Number of translational and rotational modes to remove; detected from
        the geometry when omitted.
    indices : list[int], optional
        Atoms included in the Hessian; all atoms when omitted.
    verbose : int, default 1
        Verbosity level.

    """

    def __init__(
        self,
        atoms: Atoms,
        calculator: Any,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        richardson: bool = False,
        delta2: float | None = None,
        nfree: int | None = None,
        indices: list[int] | None = None,
        verbose: int = 1,
        *,
        respect_constraints: bool = False,
        include_soft_constraints: bool | None = None,
    ) -> None:
        if len(atoms) == 0:
            msg = "Atoms object must contain at least one atom"
            raise ValueError(msg)
        if isinstance(delta, bool) or not np.isfinite(delta) or delta <= 0:
            msg = f"delta must be positive and finite, got {delta}"
            raise ValueError(msg)

        self._orig_constraints = list(atoms.constraints)
        self._respect_constraints = bool(respect_constraints)
        self._include_soft_constraints = (
            bool(respect_constraints)
            if include_soft_constraints is None
            else bool(include_soft_constraints)
        )
        self._has_lab_tether = self._include_soft_constraints and has_external_lab_tether(
            self._orig_constraints
        )
        self._explicit_nfree = nfree
        self._projected_rot_dofs = 0
        self.atoms = atoms.copy()
        self.calculator = calculator
        self.atoms.calc = calculator
        self.delta = float(delta)
        self.richardson = richardson
        self.delta2 = delta2
        if self._respect_constraints and indices is None and self._orig_constraints:
            fixed_set: set[int] = set()
            for constraint in self._orig_constraints:
                if isinstance(constraint, FixAtoms):
                    for idx in np.asarray(constraint.get_indices(), dtype=int).ravel():
                        if 0 <= int(idx) < len(atoms):
                            fixed_set.add(int(idx))
            if len(fixed_set) == len(atoms):
                self.indices = []
            elif 0 < len(fixed_set) < len(atoms):
                free_indices = [i for i in range(len(atoms)) if i not in fixed_set]
                self.indices = validate_indices(atoms, free_indices)
            else:
                self.indices = validate_indices(atoms, None)
        else:
            self.indices = validate_indices(atoms, indices)
        self.verbose = verbose
        max_nfree = 3 * len(self.indices)
        if nfree is not None:
            if (
                isinstance(nfree, bool)
                or not isinstance(nfree, (int, np.integer))
                or int(nfree) < 0
                or int(nfree) > max_nfree
            ):
                msg = f"nfree must be an integer in [0, {max_nfree}], got {nfree!r}"
                raise ValueError(msg)
            self.nfree = int(nfree)
        elif len(self.indices) < len(atoms) or self._has_lab_tether:
            self.nfree = 0
        else:
            self.nfree = determine_degrees_of_freedom(atoms, self.indices)

        self._hessian: np.ndarray | None = None
        self._frequencies: np.ndarray | None = None
        self._normal_modes: np.ndarray | None = None
        self._zero_point_energy: float | None = None
        self._is_calculated = False
        self._direct_frequencies: np.ndarray | None = None
        self._keep_indices: np.ndarray | None = None
        self._hessian_validation_warned = False

    def _reset_cached_results(self) -> None:
        self._frequencies = None
        self._normal_modes = None
        self._zero_point_energy = None
        self._is_calculated = False
        self._direct_frequencies = None
        self._keep_indices = None
        self._hessian_validation_warned = False
        self._projected_rot_dofs = 0

    def set_hessian(self, hessian: np.ndarray) -> NDArray[np.float64]:
        """Use a precomputed Cartesian Hessian instead of calculating one.

        Parameters
        ----------
        hessian : np.ndarray
            Hessian in eV/Å², shaped (3N, 3N) for the N selected atoms.

        Returns
        -------
        np.ndarray
            The Hessian as a float array.

        Raises
        ------
        ValueError
            If the shape does not match the selected atoms.

        """
        h = np.asarray(hessian, dtype=np.float64)
        n = 3 * len(self.indices)
        if h.shape != (n, n):
            msg = f"Hessian shape {h.shape} does not match expected ({n}, {n})"
            raise ValueError(msg)
        self._hessian = h
        self._reset_cached_results()
        return h

    def require_hessian(self, method: str = "auto") -> np.ndarray:
        """Like ``calculate_hessian``, but raise if no matrix is produced."""
        hessian = self.calculate_hessian(method=method)
        if hessian is None:
            raise RuntimeError(
                "No Hessian matrix available (method resolved to direct_frequencies). "
                "Use a method that computes a Hessian."
            )
        return hessian

    def calculate_hessian(self, method: str = "auto") -> np.ndarray | None:
        """Calculate the Cartesian Hessian.

        Parameters
        ----------
        method : str, default "auto"
            How to obtain the Hessian:

            - ``auto``: analytical frequencies or Hessian from the calculator if
              available, then batch evaluation, then finite differences
            - ``autoselect``: analytical Hessian if it is valid; otherwise
              energy-based or force-based finite differences, chosen from the
              estimated force noise
            - ``direct``: analytical Hessian from the calculator
            - ``direct_frequencies``: frequencies taken directly from the calculator
              (returns ``None``; frequencies are stored on the instance)
            - ``batch``: finite differences evaluated as one batch
            - ``finite_differences``: central finite differences of the forces

        Returns
        -------
        np.ndarray or None
            Hessian in eV/Å², shaped (3N, 3N) for the selected atoms, or
            ``None`` when ``method`` is ``direct_frequencies``.

        Raises
        ------
        ValueError
            If ``method`` is unknown.

        """
        valid_methods = {
            "auto",
            "autoselect",
            "direct",
            "direct_frequencies",
            "batch",
            "finite_differences",
        }
        if method not in valid_methods:
            msg = f"Unknown Hessian method: {method}"
            raise ValueError(msg)

        self._reset_cached_results()
        if not self.indices:
            self._hessian = np.zeros((0, 0), dtype=np.float64)
            return self._hessian

        if method == "autoselect":
            self._hessian = self._calculate_hessian_autoselect()
        else:
            if method == "auto":
                raw_calc = unwrap_symmetry_calculator(self.calculator)
                if len(self.indices) == len(self.atoms) and has_calculator_property(
                    self.calculator, "frequencies"
                ):
                    method = "direct_frequencies"
                elif has_calculator_property(self.calculator, "hessian"):
                    method = "direct"
                elif (
                    not self.richardson
                    and getattr(raw_calc, "supports_batch_evaluation", False) is True
                ):
                    method = "batch"
                else:
                    method = "finite_differences"

            if method == "direct_frequencies":
                self._hessian = None
                self._direct_frequencies = self._calculate_direct_frequencies()
                self._frequencies = normalize_frequencies_cm1(self._direct_frequencies)
                self._is_calculated = True
                return None

            if method == "direct":
                self._hessian = self._calculate_direct_hessian()
            elif method == "batch":
                self._hessian = self._calculate_hessian_batch()
            else:
                hessian_calc = HessianCalculator(
                    self.atoms,
                    self.calculator,
                    self.delta,
                    method="central",
                    richardson=self.richardson,
                    delta2=self.delta2,
                    indices=self.indices,
                    verbose=self.verbose,
                )
                self._hessian = hessian_calc.calculate_numerical_hessian()

        assert self._hessian is not None
        if self._include_soft_constraints:
            active_constraints = self.atoms.constraints or self._orig_constraints
            soft_h = compute_soft_constraint_hessian(
                self.atoms,
                indices=self.indices,
                constraints=active_constraints,
            )
            if soft_h is not None:
                self._hessian = self._hessian + soft_h
        warn = not self._hessian_validation_warned
        if warn:
            kwargs: dict[str, Any] = {
                "warn_on_issues": True,
                "tolerance_symmetry": HESSIAN_ASYMMETRY_WARN_THRESHOLD,
            }
            if (
                not self._has_lab_tether
                and len(self.indices) == len(self.atoms)
                and self._hessian.shape == (3 * len(self.atoms), 3 * len(self.atoms))
            ):
                kwargs["positions"] = self.atoms.get_positions()[self.indices]
                kwargs["masses"] = self.atoms.get_masses()[self.indices]

            results = validate_hessian(self._hessian, **kwargs)
            if not results["is_valid"]:
                self._hessian_validation_warned = True
                logger.warning(
                    "Hessian validation detected issues. Results may be unreliable. Validation results: %s",
                    results,
                )

        return self._hessian

    def _calculate_hessian_batch(self) -> np.ndarray:
        """Calculate Hessian using batch evaluation for improved performance."""
        raw_calculator = unwrap_symmetry_calculator(self.calculator)
        if getattr(raw_calculator, "supports_batch_evaluation", False) is not True:
            msg = "Calculator does not support batch evaluation"
            raise RuntimeError(msg)

        logger.info("Using batch evaluation for Hessian calculation...")

        from famex.analysis.symmetry_fd import (
            build_symmetry_displacement_set,
            evaluate_symmetry_reduced_hessian,
            unique_displacement_count,
        )

        displacement_set = build_symmetry_displacement_set(
            self.atoms,
            delta=self.delta,
            calculator=self.calculator,
            indices=list(self.indices),
        )
        if displacement_set is not None:
            logger.info(
                "Symmetry-reduced batch FD Hessian: %d unique ± displacements",
                unique_displacement_count(displacement_set),
            )
            return evaluate_symmetry_reduced_hessian(
                self.atoms,
                displacement_set,
                calculator=self.calculator,
                batch=True,
            )

        batch_results: list[dict[str, Any]] = []
        for chunk in self._iter_displaced_structure_chunks(
            chunk_size=DEFAULT_HESSIAN_BATCH_CHUNK_SIZE
        ):
            batch_results.extend(
                raw_calculator.calculate_batch(
                    chunk,
                    properties=["forces"],
                )
            )

        return self._construct_hessian_from_batch(batch_results)

    def _iter_displaced_structure_chunks(
        self, chunk_size: int = DEFAULT_HESSIAN_BATCH_CHUNK_SIZE
    ) -> list[list[Atoms]]:
        chunks: list[list[Atoms]] = []
        current: list[Atoms] = []
        for i in self.indices:
            for j in range(3):
                for sign in (1.0, -1.0):
                    current.append(displaced_atoms(self.atoms, i, j, sign * self.delta))
                    if len(current) >= chunk_size:
                        chunks.append(current)
                        current = []
        if current:
            chunks.append(current)
        logger.debug(
            "Generated %s structures across %s batch chunk(s)",
            6 * len(self.indices),
            len(chunks),
        )
        return chunks

    def _construct_hessian_from_batch(self, batch_results: list[dict[str, Any]]) -> np.ndarray:
        n_atoms = len(self.indices)
        n_coords = 3 * n_atoms
        hessian = np.zeros((n_coords, n_coords))

        expected_results = 2 * n_coords
        if len(batch_results) < expected_results:
            msg = (
                f"Insufficient batch results: expected {expected_results}, got {len(batch_results)}"
            )
            raise RuntimeError(msg)

        result_idx = 0
        selected = np.asarray(self.indices, dtype=np.intp)

        for i in range(n_atoms):
            for j in range(3):
                pos_forces = batch_results[result_idx].get("forces")
                if pos_forces is None:
                    msg = f"Missing forces in batch result {result_idx}"
                    raise RuntimeError(msg)
                result_idx += 1

                neg_forces = batch_results[result_idx].get("forces")
                if neg_forces is None:
                    msg = f"Missing forces in batch result {result_idx}"
                    raise RuntimeError(msg)
                result_idx += 1

                pos_arr = np.asarray(pos_forces, dtype=np.float64)[selected]
                neg_arr = np.asarray(neg_forces, dtype=np.float64)[selected]
                if not (np.all(np.isfinite(pos_arr)) and np.all(np.isfinite(neg_arr))):
                    msg = f"Non-finite forces in batch results for Hessian row {3 * i + j}"
                    raise RuntimeError(msg)

                hessian_row = 3 * i + j
                force_diff = (neg_arr - pos_arr) / (2 * self.delta)
                hessian[hessian_row, :] = force_diff.reshape(-1)

        symmetrized = finalize_assembled_hessian(
            self.atoms,
            hessian,
            calculator=self.calculator,
            indices=self.indices,
        )

        logger.debug("Hessian constructed from batch results")

        return symmetrized

    def _finalize_assembled_hessian(self, hessian: np.ndarray) -> np.ndarray:
        return finalize_assembled_hessian(
            self.atoms,
            hessian,
            calculator=self.calculator,
            indices=self.indices,
        )

    def _calculate_direct_frequencies(self) -> np.ndarray:
        return cast(
            NDArray[np.float64],
            get_calculator_property(self.calculator, "frequencies", self.atoms),
        )

    def _calculate_raw_direct_hessian(self) -> np.ndarray:
        hessian = np.asarray(
            get_calculator_property(self.calculator, "hessian", self.atoms),
            dtype=np.float64,
        )
        n_atoms = len(self.atoms)
        n_subset = len(self.indices)
        expected_full = (3 * n_atoms, 3 * n_atoms)
        expected_subset = (3 * n_subset, 3 * n_subset)

        if n_subset < n_atoms and hessian.size == expected_subset[0] * expected_subset[1]:
            try:
                return np.asarray(
                    coerce_square_hessian_shape(hessian, n_subset),
                    dtype=np.float64,
                )
            except ValueError:
                pass

        try:
            hessian = np.asarray(
                coerce_square_hessian_shape(hessian, n_atoms),
                dtype=np.float64,
            )
        except ValueError as exc:
            msg = (
                f"Analytical Hessian shape {hessian.shape} does not match "
                f"full {expected_full} or subset {expected_subset}"
            )
            raise ValueError(msg) from exc

        if list(self.indices) == list(range(n_atoms)):
            return hessian

        coords = np.asarray(
            [3 * int(i) + c for i in self.indices for c in range(3)],
            dtype=int,
        )
        return np.asarray(hessian[np.ix_(coords, coords)], dtype=np.float64)

    def _calculate_direct_hessian(self) -> np.ndarray:
        raw_hessian = self._calculate_raw_direct_hessian()
        return self._finalize_assembled_hessian(raw_hessian)

    def _calculate_hessian_autoselect(self) -> np.ndarray:
        if has_calculator_property(self.calculator, "hessian"):
            try:
                analytical_hessian = self._calculate_raw_direct_hessian()
                if np.any(np.isnan(analytical_hessian)) or np.any(np.isinf(analytical_hessian)):
                    logger.warning(
                        "Analytical Hessian contains NaN/Inf, falling back to finite differences"
                    )
                else:
                    asymmetry = np.max(np.abs(analytical_hessian - analytical_hessian.T))
                    if asymmetry >= HESSIAN_ASYMMETRY_WARN_THRESHOLD:
                        logger.warning(
                            "Analytical Hessian has high asymmetry (%.2e), "
                            "falling back to finite differences",
                            asymmetry,
                        )
                    else:
                        logger.info("Using analytical Hessian")
                        return self._finalize_assembled_hessian(analytical_hessian)
            except CALCULATION_ERRORS as e:
                logger.warning("Analytical Hessian failed: %s, falling back to FD", e)

        try:
            from famex.analysis.noise_estimation import estimate_force_noise

            force_noise = estimate_force_noise(
                self.atoms,
                self.calculator,
                n_samples=DEFAULT_NOISE_SAMPLES,
                indices=self.indices,
            )
            logger.debug("Force noise: %.2e eV/Å", force_noise)
        except CALCULATION_ERRORS as e:
            logger.warning("Force noise estimation failed: %s, assuming moderate noise", e)
            force_noise = DEFAULT_TARGET_FORCE_NOISE

        if (
            force_noise > FORCE_NOISE_ENERGY_FD_THRESHOLD
            and len(self.indices) <= ENERGY_FD_MAX_ATOMS
        ):
            try:
                from famex.analysis.hessian_energy import EnergyBasedHessianCalculator

                energy_calc = EnergyBasedHessianCalculator(
                    self.atoms,
                    self.calculator,
                    delta=self.delta,
                    indices=self.indices,
                    verbose=0 if self.verbose < 2 else self.verbose,
                )
                energy_hessian = energy_calc.calculate_energy_hessian()
                if np.any(np.isnan(energy_hessian)) or np.any(np.isinf(energy_hessian)):
                    logger.warning("Energy-based FD failed: invalid Hessian, falling back")
                else:
                    logger.info("Using energy-based finite-difference Hessian")
                    return energy_hessian
            except CALCULATION_ERRORS as e:
                logger.warning("Energy-based FD failed: %s, falling back to force-based FD", e)
        elif force_noise > FORCE_NOISE_ENERGY_FD_THRESHOLD:
            logger.warning(
                "High force noise (%.2e eV/Å) detected, but system has %d selected atoms (> %d); "
                "skipping O(N²) energy-based FD and using force-based FD.",
                force_noise,
                len(self.indices),
                ENERGY_FD_MAX_ATOMS,
            )

        hessian_calc = HessianCalculator(
            self.atoms,
            self.calculator,
            self.delta,
            method="5point",
            richardson=True,
            delta2=self.delta / 2.0 if self.delta2 is None else self.delta2,
            indices=self.indices,
            verbose=self.verbose,
            adaptive_delta=False,
        )
        force_hessian = hessian_calc.calculate_numerical_hessian()
        logger.info("Using force-based finite-difference Hessian")
        return force_hessian

    def _residual_free_rotation_basis(self) -> np.ndarray:
        """Return verified residual rigid-rotation basis on ``self.indices`` under partial FixAtoms."""
        if (
            not self._respect_constraints
            or self._explicit_nfree is not None
            or self._has_lab_tether
            or bool(np.any(self.atoms.pbc))
            or not (0 < len(self.indices) < len(self.atoms))
            or self._hessian is None
        ):
            return np.zeros((3 * len(self.indices), 0), dtype=np.float64)

        n_atoms = len(self.atoms)
        free_set = set(self.indices)
        frozen_dofs = np.asarray(
            [3 * i + c for i in range(n_atoms) if i not in free_set for c in range(3)],
            dtype=int,
        )
        free_dofs = np.asarray([3 * i + c for i in self.indices for c in range(3)], dtype=int)
        residual_full = build_residual_tr_basis(
            self.atoms.get_positions(),
            self.atoms.get_masses(),
            frozen_dofs,
        )
        if residual_full.size == 0:
            return np.zeros((free_dofs.size, 0), dtype=np.float64)

        q_rot, r_rot = np.linalg.qr(residual_full[free_dofs, :])
        q_rot = np.asarray(q_rot[:, np.abs(np.diag(r_rot)) > 1e-10], dtype=np.float64)
        if q_rot.size == 0:
            return np.zeros((free_dofs.size, 0), dtype=np.float64)

        # Reject external lab-frame fields: require near-zero rotational Hessian curvature
        # (and zero net rotational torque when forces can be evaluated).
        rot_curv = float(np.max(np.linalg.norm(self._hessian @ q_rot, axis=0)))
        if rot_curv > 0.25:
            return np.zeros((free_dofs.size, 0), dtype=np.float64)

        if self.calculator is not None:
            try:
                probe = self.atoms.copy()
                probe.calc = self.calculator
                forces_free = np.asarray(probe.get_forces(), dtype=np.float64).ravel()[free_dofs]
                f_norm = float(np.linalg.norm(forces_free))
                if f_norm > 1e-8:
                    torque_norm = float(np.linalg.norm(q_rot.T @ forces_free))
                    if torque_norm > 1e-3 * max(f_norm, 1.0):
                        return np.zeros((free_dofs.size, 0), dtype=np.float64)
            except CALCULATION_ERRORS:
                pass

        return q_rot

    def diagonalize_hessian(self) -> tuple[np.ndarray, np.ndarray]:
        """Diagonalize mass-weighted Hessian to get normal modes and frequencies.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Frequencies (in cm⁻¹) and normal mode eigenvectors.
            Frequencies are signed real values: negative for imaginary modes.

        """
        if not self.indices:
            self._frequencies = np.zeros(0, dtype=np.float64)
            self._normal_modes = np.zeros((0, 0), dtype=np.float64)
            self._projected_rot_dofs = 0
            self._is_calculated = True
            return self._frequencies, self._normal_modes

        if self._hessian is None:
            if self._frequencies is not None or self._direct_frequencies is not None:
                if self._frequencies is None:
                    self._frequencies = normalize_frequencies_cm1(
                        cast(np.ndarray, self._direct_frequencies)
                    )
                self._is_calculated = True
                modes_fallback = (
                    self._normal_modes
                    if self._normal_modes is not None
                    else np.zeros((0, len(self.atoms), 3), dtype=np.float64)
                )
                return self._frequencies, modes_fallback
            msg = "Hessian not calculated. Call calculate_hessian() first."
            raise FAMEXError(msg)

        working_hessian = self._hessian
        self._projected_rot_dofs = 0
        q_rot_sub = self._residual_free_rotation_basis()
        if q_rot_sub.size > 0:
            masses = self.atoms.get_masses()[self.indices]
            if np.all(masses > 0.0):
                sqrt_m = np.repeat(np.sqrt(masses), 3)
                inv_sqrt_m = 1.0 / sqrt_m
                q_mw, r_mw = np.linalg.qr(sqrt_m[:, None] * q_rot_sub)
                mw_basis = q_mw[:, np.abs(np.diag(r_mw)) > 1e-12]
                mw_h = (working_hessian * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
                mw_proj = project_hessian(mw_h, mw_basis)
                working_hessian = symmetrize_hessian((mw_proj * sqrt_m[:, None]) * sqrt_m[None, :])
                self._projected_rot_dofs = int(mw_basis.shape[1])
            else:
                working_hessian = project_hessian(working_hessian, q_rot_sub)
                self._projected_rot_dofs = int(q_rot_sub.shape[1])

        project_tr = len(self.indices) == len(self.atoms) and not self._has_lab_tether
        self._frequencies, self._normal_modes = frequencies_from_hessian(
            working_hessian, self.atoms, self.indices, project_tr=project_tr
        )
        self._is_calculated = True

        return self._frequencies, self._normal_modes

    def _ensure_calculated(self) -> None:
        if self._is_calculated:
            return
        if self._hessian is None and self._direct_frequencies is None:
            self.calculate_hessian()
        if self._direct_frequencies is not None and self._hessian is None:
            self._is_calculated = True
            return
        self.diagonalize_hessian()

    def get_frequencies(
        self,
        unit: str = "cm-1",
        imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    ) -> np.ndarray:
        """Get vibrational frequencies in specified units.

        Parameters
        ----------
        unit : {"cm-1", "meV", "THz"}, default "cm-1"
            Unit of the returned frequencies.
        imag_threshold : float, default 50.0
            Frequencies below ``-imag_threshold`` (in cm⁻¹) are never discarded as
            translational/rotational modes.

        Returns
        -------
        np.ndarray
            Vibrational frequencies, excluding translational and rotational modes,
            in the requested unit. Signed real values (negative for imaginary
            modes).

        """
        if self._direct_frequencies is None:
            self._ensure_calculated()

        effective_nfree = self.nfree + self._projected_rot_dofs
        if self._direct_frequencies is not None:
            freq_all = normalize_frequencies_cm1(self._direct_frequencies)
            if not np.all(np.isfinite(freq_all)):
                raise FAMEXError("Calculator returned non-finite direct frequencies")
            expected_vib = 3 * len(self.indices) - effective_nfree
            if len(freq_all) == expected_vib and effective_nfree > 0:
                keep_idx = np.arange(len(freq_all), dtype=int)
            else:
                keep_idx = select_vibrational_indices(freq_all, effective_nfree, imag_threshold)
        else:
            if self._frequencies is None:
                msg = "Frequencies not calculated"
                raise FAMEXError(msg)

            freq_all = self._frequencies
            keep_idx = select_vibrational_indices(freq_all, effective_nfree, imag_threshold)

        self._keep_indices = keep_idx
        frequencies = freq_all[keep_idx]

        return convert_frequency_unit(frequencies, unit)

    def get_normal_modes(
        self,
        imag_threshold: float | None = None,
    ) -> np.ndarray:
        """Get normal mode vectors.

        Parameters
        ----------
        imag_threshold : float, optional
            Frequencies below ``-imag_threshold`` (in cm⁻¹) are never discarded as
            translational/rotational modes. When omitted, reuses the indices
            selected by the most recent ``get_frequencies()`` call (or the
            default threshold if ``get_frequencies()`` has not been called).

        Returns
        -------
        np.ndarray
            Normal mode vectors (3N x 3N-6/5 for vibrational modes only)

        """
        self._ensure_calculated()

        if self._direct_frequencies is not None and self._hessian is None:
            msg = (
                "Normal modes are unavailable for direct_frequencies "
                "(calculator provided frequencies without a Hessian)."
            )
            raise FAMEXError(msg)

        if self._normal_modes is None or self._frequencies is None:
            msg = "Normal modes not calculated"
            raise FAMEXError(msg)

        effective_nfree = self.nfree + self._projected_rot_dofs
        if imag_threshold is not None:
            keep_idx = select_vibrational_indices(
                self._frequencies, effective_nfree, imag_threshold
            )
            return self._normal_modes[:, keep_idx]

        if self._keep_indices is None:
            keep_idx = select_vibrational_indices(
                self._frequencies, effective_nfree, IMAGINARY_MODE_THRESHOLD_CM
            )
            return self._normal_modes[:, keep_idx]

        return self._normal_modes[:, self._keep_indices]

    def _get_frequencies_preserving_keep_indices(
        self,
        *,
        imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    ) -> np.ndarray:
        saved_keep = self._keep_indices
        try:
            return self.get_frequencies(imag_threshold=imag_threshold)
        finally:
            self._keep_indices = saved_keep

    def is_transition_state(
        self,
        threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    ) -> dict[str, bool | int | list[float] | str]:
        """Check if structure is a transition state (exactly one imaginary frequency).

        Parameters
        ----------
        threshold : float
            Minimum frequency magnitude in cm⁻¹ to consider significant

        Returns
        -------
        dict[str, bool | int | list[float] | str]
            Dictionary with TS verification results containing:

            - ``is_transition_state``: Whether structure is a TS (bool)
            - ``n_imaginary_frequencies``: Number of imaginary frequencies (int)
            - ``imaginary_frequencies``: List of imaginary frequencies (list[float])
            - ``n_near_zero_frequencies``: Number of near-zero frequencies (int)
            - ``all_frequencies``: Vibrational frequencies (list[float])

              Note: This contains vibrational frequencies (trans/rot modes removed).
              For all frequencies including trans/rot, use the top-level ``all_frequencies``
              from ``explorer.calculate_frequencies()``.

            - ``threshold``: Threshold used (float)
            - ``assessment``: Assessment string (str)

        """
        frequencies = self._get_frequencies_preserving_keep_indices(imag_threshold=threshold)

        # Negative frequencies indicate imaginary modes
        imaginary_freqs = frequencies[frequencies < -threshold]
        n_imaginary = len(imaginary_freqs)

        freq_magnitudes = np.abs(frequencies)
        near_zero = freq_magnitudes < threshold
        n_near_zero = int(np.sum(near_zero))

        is_ts = n_imaginary == 1

        return {
            "is_transition_state": is_ts,
            "n_imaginary_frequencies": n_imaginary,
            "imaginary_frequencies": imaginary_freqs.tolist(),
            "n_near_zero_frequencies": n_near_zero,
            "all_frequencies": frequencies.tolist(),  # Note: vibrational frequencies (trans/rot removed)
            "threshold": threshold,
            "assessment": self._assess_stationary_point(n_imaginary),
        }

    def _assess_stationary_point(self, n_imaginary: int) -> str:
        """Assess type of stationary point based on frequency analysis."""
        if n_imaginary == 0:
            return "Minimum (no imaginary frequencies)"
        if n_imaginary == 1:
            return "First-order transition state (one imaginary frequency)"
        return f"Higher-order saddle point ({n_imaginary} imaginary frequencies)"

    def is_minima(
        self,
        threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
        small_negative_cutoff: float = SMALL_NEGATIVE_FREQ_CUTOFF_CM,
    ) -> dict[str, bool | int | list[float] | str]:
        """Check if structure is a minimum (no significant imaginary frequencies).

        Parameters
        ----------
        threshold : float
            Minimum frequency magnitude in cm⁻¹ to consider significant
        small_negative_cutoff : float
            Maximum negative frequency in cm⁻¹ to consider as "small negative"
            (likely numerical noise, not a true imaginary frequency)

        Returns
        -------
        dict[str, bool | int | list[float] | str]
            Dictionary with minima verification results containing:

            - ``is_minimum``: Whether structure is a minimum (bool)
            - ``n_significant_imaginary_frequencies``: Number of significant imaginary frequencies (int)
            - ``n_moderate_negative_frequencies``: Number of negative frequencies in ``[-threshold, small_negative_cutoff]`` (int)
            - ``n_small_negative_frequencies``: Number of small negative frequencies (int)
            - ``significant_imaginary_frequencies``: List of significant imaginary frequencies (list[float])
            - ``moderate_negative_frequencies``: List of negative frequencies in ``[-threshold, small_negative_cutoff]`` (list[float])
            - ``small_negative_frequencies``: List of small negative frequencies (list[float])
            - ``n_near_zero_frequencies``: Number of near-zero frequencies (int)
            - ``all_frequencies``: Vibrational frequencies (list[float])

              Note: This contains vibrational frequencies (trans/rot modes removed).
              For all frequencies including trans/rot, use the top-level ``all_frequencies``
              from ``explorer.calculate_frequencies()``.

            - ``threshold``: Threshold used (float)
            - ``small_negative_cutoff``: Small negative cutoff used (float)
            - ``assessment``: Assessment string (str)

        """
        frequencies = self._get_frequencies_preserving_keep_indices(imag_threshold=threshold)

        # Partition all negative frequencies exhaustively without gaps or overlap:
        #   (-inf, -threshold)                         -> significant_imaginary
        #   [-threshold, max(-threshold, cutoff)] ∩ <0 -> moderate_negative
        #   (max(-threshold, cutoff), 0)               -> small_negative
        significant_imaginary = frequencies[frequencies < -threshold]
        n_significant_imaginary = len(significant_imaginary)

        effective_small_cutoff = max(-threshold, small_negative_cutoff)
        moderate_negative = frequencies[
            (frequencies < 0)
            & (frequencies >= -threshold)
            & (frequencies <= effective_small_cutoff)
        ]
        n_moderate_negative = len(moderate_negative)

        small_negative = frequencies[(frequencies < 0) & (frequencies > effective_small_cutoff)]
        n_small_negative = len(small_negative)

        near_zero = np.abs(frequencies) < threshold
        n_near_zero = int(np.sum(near_zero))

        is_minimum = n_significant_imaginary == 0

        return {
            "is_minimum": is_minimum,
            "n_significant_imaginary_frequencies": n_significant_imaginary,
            "n_moderate_negative_frequencies": n_moderate_negative,
            "n_small_negative_frequencies": n_small_negative,
            "significant_imaginary_frequencies": significant_imaginary.tolist(),
            "moderate_negative_frequencies": moderate_negative.tolist(),
            "small_negative_frequencies": small_negative.tolist(),
            "n_near_zero_frequencies": n_near_zero,
            "all_frequencies": frequencies.tolist(),  # Note: vibrational frequencies (trans/rot removed)
            "threshold": threshold,
            "small_negative_cutoff": small_negative_cutoff,
            "assessment": self._assess_stationary_point_minima(
                n_significant_imaginary,
                n_small_negative,
                n_moderate_negative,
            ),
        }

    def _assess_stationary_point_minima(
        self,
        n_significant_imaginary: int,
        n_small_negative: int,
        n_moderate_negative: int = 0,
    ) -> str:
        """Assess type of stationary point for minima validation."""
        if n_significant_imaginary == 0:
            if n_moderate_negative > 0:
                mod_noun = "frequency" if n_moderate_negative == 1 else "frequencies"
                details = [f"{n_moderate_negative} moderate negative {mod_noun} below cutoff"]
                if n_small_negative > 0:
                    small_noun = "frequency" if n_small_negative == 1 else "frequencies"
                    details.append(
                        f"{n_small_negative} small negative {small_noun} likely numerical noise"
                    )
                return f"Minimum (no significant imaginary frequencies, {'; '.join(details)})"
            if n_small_negative > 0:
                return (
                    f"Minimum (no significant imaginary frequencies, "
                    f"{n_small_negative} small negative frequencies likely numerical noise)"
                )
            return "Minimum (no imaginary frequencies)"
        if n_significant_imaginary == 1:
            return "First-order transition state (one significant imaginary frequency)"
        return (
            f"Higher-order saddle point "
            f"({n_significant_imaginary} significant imaginary frequencies)"
        )

    def get_zero_point_energy(self) -> float:
        """Calculate zero-point vibrational energy.

        Returns
        -------
        float
            Zero-point energy in eV

        """
        if self._zero_point_energy is not None:
            return self._zero_point_energy

        frequencies = self._get_frequencies_preserving_keep_indices()
        real_frequencies = filter_positive_frequencies(frequencies)
        zpe = harmonic_zero_point_energy_ev(real_frequencies)

        self._zero_point_energy = zpe
        return zpe

    def get_thermodynamic_properties(
        self,
        temperature: float = STANDARD_TEMPERATURE_K,
        *,
        # Quasi-harmonic parameters
        method: str = "rrho",
        freq_cutoff: float = DEFAULT_FREQ_CUTOFF,
        freq_scale_factor: float = 1.0,
        # Statistical thermodynamics parameters
        rotational_temperatures: np.ndarray | None = None,
        rotational_constants: np.ndarray | None = None,
        symmetry_number: int | None = None,
        point_group: str | None = None,
        linear: bool | None = None,
        multiplicity: int = 1,
        # Solvation parameters
        solvent: str = "none",
        concentration: float | None = None,
    ) -> dict[str, Any]:
        """Calculate thermodynamic properties from the vibrational frequencies.

        Parameters
        ----------
        temperature : float, default STANDARD_TEMPERATURE_K
            Temperature in K
        method : {"rrho", "grimme", "truhlar"}, default "rrho"
            Method for vibrational corrections
        freq_cutoff : float, default 100.0
            Cutoff frequency in cm⁻¹ for quasi-harmonic corrections
        freq_scale_factor : float, default 1.0
            Frequency scaling factor
        rotational_temperatures : array-like, optional
            Rotational temperatures in Kelvin
        rotational_constants : array-like, optional
            Rotational constants in GHz
        symmetry_number : int, optional
            Symmetry number. When omitted, molsymm detects σ from the geometry.
        point_group : str, optional
            Point group symbol for symmetry number lookup
        linear : bool, optional
            Whether molecule is linear (auto-detected if None)
        multiplicity : int, default 1
            Spin multiplicity 2S+1
        solvent : str, default "none"
            Solvent name; "none" means gas phase.
        concentration : float, optional
            Concentration in mol/L. When omitted, use the GoodVibes 1 atm
            ideal-gas molarity.

        Returns
        -------
        dict[str, Any]
            Energies in eV, entropies and heat capacity in eV/K:

            - ``temperature``: Temperature used (K)
            - ``zero_point_energy``: Harmonic zero-point energy
            - ``internal_energy``: Vibrational internal energy, including the
              zero-point energy
            - ``heat_capacity``: Harmonic vibrational heat capacity
            - ``entropy``: Vibrational entropy
            - ``enthalpy_total``: Total enthalpy H, including the electronic energy
            - ``entropy_total``: Total entropy S
            - ``free_energy_correction``: G − E
            - ``energy``, ``method``, ``freq_cutoff``, ``freq_scale_factor``
            - ``enthalpy_trans``, ``enthalpy_rot``, ``enthalpy_vib``
            - ``entropy_trans``, ``entropy_rot``, ``entropy_vib``, ``entropy_elec``
            - ``gibbs_free_energy``, ``contributions``
            - ``n_vibrational_modes``: Number of real vibrational modes used
            - ``frequencies_cm_1``: Those frequencies in cm⁻¹

        """
        frequencies = self._get_frequencies_preserving_keep_indices()
        real_frequencies = filter_positive_frequencies(frequencies)

        thermo_props = ThermodynamicProperties(
            real_frequencies,
            self.atoms,
            temperature=temperature,
            method=method,
            freq_cutoff=freq_cutoff,
            freq_scale_factor=freq_scale_factor,
            rotational_temperatures=rotational_temperatures,
            rotational_constants=rotational_constants,
            symmetry_number=symmetry_number,
            point_group=point_group,
            linear=linear,
            multiplicity=multiplicity,
            solvent=solvent,
            concentration=concentration,
        )
        complete = thermo_props.calculate_complete_thermodynamics()
        internal_energy = complete["enthalpy_vib"] + complete["contributions"]["zero_point"]
        zero_point_energy = (
            thermo_props.calculate_zero_point_energy() if method == "grimme" else complete["zpe"]
        )

        report: dict[str, Any] = {
            "temperature": temperature,
            "zero_point_energy": zero_point_energy,
            "internal_energy": internal_energy,
            "heat_capacity": thermo_props.heat_capacity_vibrational(),
            "entropy": complete["entropy_vib"],
            "n_vibrational_modes": len(real_frequencies),
            "frequencies_cm_1": real_frequencies.tolist(),
        }
        for key in (
            "energy",
            "method",
            "freq_cutoff",
            "freq_scale_factor",
            "enthalpy_trans",
            "enthalpy_rot",
            "enthalpy_vib",
            "enthalpy_total",
            "entropy_trans",
            "entropy_rot",
            "entropy_vib",
            "entropy_elec",
            "entropy_total",
            "gibbs_free_energy",
            "free_energy_correction",
            "contributions",
        ):
            report[key] = complete[key]
        return report


__all__ = [
    "FrequencyAnalysis",
    "HessianCalculator",
    "ThermodynamicProperties",
    "select_vibrational_indices",
]

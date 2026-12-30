"""Vibrational frequency analysis for FAMEX."""

from __future__ import annotations

from typing import Any, Unpack

import numpy as np
from ase import Atoms, units
from numpy.typing import NDArray

from famex.analysis.hessian import (
    EnergyBasedHessianCalculator,
    HessianCalculator,
    is_valid_richardson_delta2,
    validate_richardson_delta2,
)
from famex.analysis.physics_constants import (
    DEFAULT_FD_HESSIAN_DELTA,
    DEFAULT_NOISE_SAMPLES,
    DEFAULT_TARGET_FORCE_NOISE,
    ENERGY_FD_MAX_ATOMS,
    EV_TO_MEV,
    FORCE_NOISE_ENERGY_FD_THRESHOLD,
    HESSIAN_ASYMMETRY_WARN_THRESHOLD,
    HZ_PER_THZ,
    IMAGINARY_MODE_THRESHOLD_CM,
    SMALL_NEGATIVE_FREQ_CUTOFF_CM,
    SPEED_OF_LIGHT,
    STANDARD_TEMPERATURE_K,
    normalize_frequencies_cm1,
)
from famex.analysis.quasiharmonic import harmonic_zero_point_energy_ev
from famex.analysis.symmetry import finalize_assembled_hessian, unwrap_symmetry_calculator
from famex.analysis.thermodynamics import ThermochemistryOptions, ThermodynamicProperties
from famex.analysis.utils import (
    assemble_hessian_with_soft_constraints,
    atom_indices_to_dofs,
    get_calculator_property,
    has_calculator_property,
    validate_hessian,
    validate_indices,
)
from famex.constraints import SOFT_CONSTRAINT_TYPES, has_external_lab_tether
from famex.core.exceptions import CALCULATION_ERRORS, FAMEXError
from famex.potentials.torchsim_batch import check_calculator_batch_support
from famex.utils.hessian_ops import (
    build_residual_tr_basis,
    build_translation_rotation_basis,
    coerce_square_hessian_shape,
    determine_degrees_of_freedom,
    frequencies_from_hessian,
    is_residual_tr_symmetry_preserved,
    max_hessian_asymmetry,
)
from famex.utils.logging import get_famex_logger
from famex.utils.validation import (
    is_finite_number,
    require_int_at_least,
    require_non_empty_molecular_atoms,
    require_non_negative_float,
    require_positive_float,
)

logger = get_famex_logger(__name__)

_VALID_HESSIAN_METHODS = frozenset(
    {"auto", "autoselect", "direct", "direct_frequencies", "batch", "finite_differences"}
)


def select_vibrational_indices(
    frequencies: np.ndarray,
    nfree: int,
    imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
) -> np.ndarray:
    """Return indices of vibrational modes after dropping ``nfree`` rigid-body modes."""
    nfree_val = require_int_at_least("nfree", nfree, 0)
    thresh = require_non_negative_float("imag_threshold", imag_threshold)
    idx_by_abs = np.argsort(np.abs(frequencies))
    keep = idx_by_abs[nfree_val:].tolist()

    for drop_i in reversed(idx_by_abs[:nfree_val]):
        if frequencies[drop_i] >= -thresh:
            continue
        nonnegative = [k for k in keep if frequencies[k] >= 0.0]
        if not nonnegative:
            continue
        swap = min(nonnegative, key=lambda k: abs(frequencies[k]))
        keep[keep.index(swap)] = drop_i

    keep.sort(key=lambda idx: (float(frequencies[idx]), idx))
    return np.asarray(keep, dtype=int)


class FrequencyAnalysis:
    """Vibrational frequency analysis from the Cartesian Hessian.

    Builds or receives the Hessian, projects out translations and rotations,
    diagonalizes the mass-weighted Hessian, and derives frequencies, normal
    modes, zero-point energy, stationary-point checks, and thermochemistry.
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
        validate_conditioning: bool = True,
    ) -> None:
        require_non_empty_molecular_atoms(atoms, "FrequencyAnalysis")
        delta = require_positive_float("delta", delta)
        if delta2 is not None:
            if richardson:
                delta2 = validate_richardson_delta2(delta, delta2)
            elif not is_finite_number(delta2):
                raise ValueError(f"delta2 must be a finite number, got {delta2!r}")
        self._validate_conditioning = bool(validate_conditioning)

        self._orig_constraints = list(atoms.constraints)
        self._respect_constraints = bool(respect_constraints)
        has_soft_constraints = any(
            isinstance(c, SOFT_CONSTRAINT_TYPES) for c in self._orig_constraints
        )
        self._include_soft_constraints = has_soft_constraints and (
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
        if self._orig_constraints:
            kept_constraints = [
                c
                for c in self._orig_constraints
                if (
                    self._include_soft_constraints
                    if isinstance(c, SOFT_CONSTRAINT_TYPES)
                    else self._respect_constraints
                )
            ]
            self.atoms.set_constraint(kept_constraints)
        else:
            self.atoms.set_constraint()
        self.calculator = calculator
        self.atoms.calc = calculator
        self.delta = float(delta)
        self.richardson = richardson
        self.delta2 = float(delta2) if delta2 is not None else None

        if self._respect_constraints and indices is None and self._orig_constraints:
            from ase.constraints import FixBondLengths, FixCartesian, FixInternals

            from famex.utils.normal_mode_atoms import fixed_atom_indices

            fixed_set = {int(i) for i in fixed_atom_indices(atoms)}
            for constraint in self._orig_constraints:
                if isinstance(constraint, (FixCartesian, FixInternals, FixBondLengths)):
                    logger.warning(
                        "FrequencyAnalysis(respect_constraints=True) does not reduce "
                        "coordinate subspace for %s; computing full-atom frequencies.",
                        type(constraint).__name__,
                    )
            if len(fixed_set) == len(atoms):
                self.indices: list[int] = []
            elif 0 < len(fixed_set) < len(atoms):
                self.indices = validate_indices(
                    atoms, [i for i in range(len(atoms)) if i not in fixed_set]
                )
            else:
                self.indices = validate_indices(atoms, None)
        else:
            self.indices = validate_indices(atoms, indices)

        self.verbose = verbose
        max_nfree = 3 * len(self.indices)
        if nfree is not None:
            parsed_nfree = require_int_at_least("nfree", nfree, 0)
            if parsed_nfree > max_nfree:
                raise ValueError(f"nfree must be an integer in [0, {max_nfree}], got {nfree!r}")
            self.nfree = parsed_nfree
        elif len(self.indices) < len(atoms) or self._has_lab_tether:
            self.nfree = 0
        else:
            self.nfree = determine_degrees_of_freedom(atoms, self.indices)

        self._hessian: np.ndarray | None = None
        self._reset_cached_results()

    @property
    def last_method_used(self) -> str | None:
        """Resolved Hessian/frequency method used by the most recent calculation."""
        return self._last_method_used

    def _reset_cached_results(self) -> None:
        self._frequencies: np.ndarray | None = None
        self._normal_modes: np.ndarray | None = None
        self._zero_point_energy: float | None = None
        self._is_calculated = False
        self._direct_frequencies: np.ndarray | None = None
        self._keep_indices: np.ndarray | None = None
        self._full_tr_basis_cache: np.ndarray | None = None
        self._residual_rot_basis_cache: np.ndarray | None = None
        self._projected_rot_dofs = 0
        self._last_raw_asymmetry: float | None = None
        self._last_estimated_noise: float | None = None
        self._last_force_noise_estimate: float | None = None
        self._last_method_used: str | None = None

    def set_hessian(self, hessian: np.ndarray) -> NDArray[np.float64]:
        """Use a precomputed Cartesian Hessian instead of calculating one."""
        h = np.array(hessian, dtype=np.float64, copy=True)
        n = 3 * len(self.indices)
        if h.shape != (n, n):
            raise ValueError(f"Hessian shape {h.shape} does not match expected ({n}, {n})")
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
        """Calculate the Cartesian Hessian using ``auto``, ``autoselect``, ``direct``, ``direct_frequencies``, ``batch``, or ``finite_differences``."""
        if method not in _VALID_HESSIAN_METHODS:
            raise ValueError(f"Unknown Hessian method: {method}")

        self._reset_cached_results()
        if method == "direct_frequencies" and (
            self._include_soft_constraints or len(self.indices) < len(self.atoms)
        ):
            raise ValueError(
                "direct_frequencies requires full-atom analysis without soft constraints"
            )
        if not self.indices:
            self._last_method_used = method
            self._hessian = np.zeros((0, 0), dtype=np.float64)
            return self._hessian

        if method == "autoselect":
            hessian = self._calculate_hessian_autoselect()
        else:
            if method == "auto":
                raw_calc = unwrap_symmetry_calculator(self.calculator)
                if (
                    not self._include_soft_constraints
                    and len(self.indices) == len(self.atoms)
                    and has_calculator_property(self.calculator, "frequencies")
                ):
                    method = "direct_frequencies"
                elif has_calculator_property(self.calculator, "hessian"):
                    method = "direct"
                elif not self.richardson and check_calculator_batch_support(raw_calc):
                    method = "batch"
                else:
                    method = "finite_differences"

            self._last_method_used = method

            if method == "direct_frequencies":
                self._hessian = None
                raw_direct = get_calculator_property(self.calculator, "frequencies", self.atoms)
                self._direct_frequencies = np.atleast_1d(np.asarray(raw_direct)).ravel()
                self._frequencies = normalize_frequencies_cm1(self._direct_frequencies)
                self._is_calculated = True
                return None

            if method == "direct":
                raw_hessian = self._calculate_raw_direct_hessian()
                self._last_raw_asymmetry = max_hessian_asymmetry(raw_hessian)
                hessian = finalize_assembled_hessian(
                    self.atoms, raw_hessian, calculator=self.calculator, indices=self.indices
                )
            else:
                hessian = self._run_fd_hessian(
                    fd_method="central",
                    richardson=self.richardson,
                    delta2=self.delta2,
                    use_batch=(method == "batch"),
                )

        if self._include_soft_constraints:
            hessian = assemble_hessian_with_soft_constraints(
                self.atoms,
                hessian,
                indices=self.indices,
                constraints=self.atoms.constraints,
            )
        self._hessian = hessian

        val_kwargs: dict[str, Any] = {
            "warn_on_issues": True,
            "tolerance_symmetry": HESSIAN_ASYMMETRY_WARN_THRESHOLD,
            "pre_symmetrization_asymmetry": self._last_raw_asymmetry,
            "estimated_noise": self._last_estimated_noise,
            "force_noise_estimate": (
                None
                if self._last_method_used == "energy_finite_differences"
                else self._last_force_noise_estimate
            ),
            "check_conditioning": self._validate_conditioning,
        }
        if self._should_project_full_tr() and self._hessian.shape == (
            3 * len(self.atoms),
            3 * len(self.atoms),
        ):
            val_kwargs["positions"] = self.atoms.get_positions()[self.indices]
            val_kwargs["masses"] = self.atoms.get_masses()[self.indices]
            if self._validate_conditioning:
                tr_basis = self._full_tr_basis()
                if tr_basis.size > 0:
                    val_kwargs["null_basis"] = tr_basis
        elif self._validate_conditioning:
            q_rot_sub = self._residual_free_rotation_basis()
            if q_rot_sub.size > 0:
                val_kwargs["null_basis"] = q_rot_sub
        results = validate_hessian(self._hessian, **val_kwargs)
        if not results["is_valid"]:
            logger.warning(
                "Hessian validation detected issues. Results may be unreliable. Validation results: %s",
                results,
            )

        return self._hessian

    def _run_fd_hessian(
        self,
        *,
        fd_method: str,
        richardson: bool,
        delta2: float | None,
        use_batch: bool = False,
    ) -> np.ndarray:
        hessian_calc = HessianCalculator(
            self.atoms,
            self.calculator,
            self.delta,
            method=fd_method,
            richardson=richardson,
            delta2=delta2,
            indices=self.indices,
            verbose=self.verbose,
            adaptive_delta=False,
        )
        hessian = (
            hessian_calc.calculate_batch_hessian()
            if use_batch
            else hessian_calc.calculate_numerical_hessian(allow_batch=False)
        )
        self._last_raw_asymmetry = hessian_calc.last_raw_asymmetry
        self._last_estimated_noise = hessian_calc.last_estimated_noise
        return hessian

    def _calculate_raw_direct_hessian(self) -> np.ndarray:
        raw_calc = unwrap_symmetry_calculator(self.calculator)
        hessian = np.asarray(
            get_calculator_property(raw_calc, "hessian", self.atoms), dtype=np.float64
        )
        n_atoms = len(self.atoms)
        n_subset = len(self.indices)
        try:
            if n_subset < n_atoms and hessian.size == (3 * n_subset) ** 2:
                return np.asarray(coerce_square_hessian_shape(hessian, n_subset), dtype=np.float64)
            hessian = np.asarray(coerce_square_hessian_shape(hessian, n_atoms), dtype=np.float64)
        except ValueError as exc:
            raise ValueError(
                f"Analytical Hessian shape {hessian.shape} does not match "
                f"full {(3 * n_atoms, 3 * n_atoms)} or subset {(3 * n_subset, 3 * n_subset)}"
            ) from exc
        if list(self.indices) == list(range(n_atoms)):
            return hessian
        coords = atom_indices_to_dofs(self.indices)
        return np.asarray(hessian[np.ix_(coords, coords)], dtype=np.float64)

    def _calculate_hessian_autoselect(self) -> np.ndarray:
        if has_calculator_property(self.calculator, "hessian"):
            try:
                analytical = self._calculate_raw_direct_hessian()
                if not np.all(np.isfinite(analytical)):
                    logger.warning(
                        "Analytical Hessian contains NaN/Inf, falling back to finite differences"
                    )
                else:
                    asymmetry = max_hessian_asymmetry(analytical)
                    if asymmetry is not None and asymmetry > HESSIAN_ASYMMETRY_WARN_THRESHOLD:
                        logger.warning(
                            "Analytical Hessian has high asymmetry (%.2e), "
                            "falling back to finite differences",
                            asymmetry,
                        )
                    else:
                        self._last_raw_asymmetry = asymmetry
                        self._last_method_used = "direct"
                        logger.info("Using analytical Hessian")
                        return finalize_assembled_hessian(
                            self.atoms, analytical, calculator=self.calculator, indices=self.indices
                        )
            except CALCULATION_ERRORS as exc:
                logger.warning("Analytical Hessian failed: %s, falling back to FD", exc)

        try:
            from famex.analysis.noise_estimation import estimate_force_noise

            force_noise = estimate_force_noise(
                self.atoms, self.calculator, n_samples=DEFAULT_NOISE_SAMPLES, indices=self.indices
            )
            self._last_force_noise_estimate = float(force_noise)
            logger.debug("Force noise: %.2e eV/Å", force_noise)
        except CALCULATION_ERRORS as exc:
            logger.warning("Force noise estimation failed: %s, assuming moderate noise", exc)
            force_noise = DEFAULT_TARGET_FORCE_NOISE

        if (
            force_noise > FORCE_NOISE_ENERGY_FD_THRESHOLD
            and len(self.indices) <= ENERGY_FD_MAX_ATOMS
        ):
            try:
                energy_calc = EnergyBasedHessianCalculator(
                    self.atoms,
                    self.calculator,
                    delta=self.delta,
                    indices=self.indices,
                    verbose=0 if self.verbose < 2 else self.verbose,
                )
                energy_hessian = energy_calc.calculate_energy_hessian()
                if not np.all(np.isfinite(energy_hessian)):
                    logger.warning("Energy-based FD failed: invalid Hessian, falling back")
                else:
                    self._last_raw_asymmetry = energy_calc.last_raw_asymmetry
                    self._last_method_used = "energy_finite_differences"
                    logger.info("Using energy-based finite-difference Hessian")
                    return energy_hessian
            except CALCULATION_ERRORS as exc:
                logger.warning("Energy-based FD failed: %s, falling back to force-based FD", exc)
        elif force_noise > FORCE_NOISE_ENERGY_FD_THRESHOLD:
            logger.warning(
                "High force noise (%.2e eV/Å) detected, but system has %d selected atoms (> %d); "
                "skipping O(N²) energy-based FD and using force-based FD.",
                force_noise,
                len(self.indices),
                ENERGY_FD_MAX_ATOMS,
            )

        eff_delta2 = self.delta / 2.0
        if self.delta2 is not None:
            if is_valid_richardson_delta2(self.delta, self.delta2):
                eff_delta2 = self.delta2
            else:
                logger.warning(
                    "Ignoring invalid delta2=%.4g (require 0 < delta2 < delta=%.4g) in autoselect; "
                    "using %.4g",
                    self.delta2,
                    self.delta,
                    eff_delta2,
                )

        force_hessian = self._run_fd_hessian(
            fd_method="5point",
            richardson=True,
            delta2=eff_delta2,
        )
        self._last_method_used = "finite_differences"
        logger.info("Using force-based finite-difference Hessian")
        return force_hessian

    def _residual_free_rotation_basis(self) -> np.ndarray:
        """Return verified residual rigid-rotation basis on ``self.indices`` under partial FixAtoms."""
        if self._residual_rot_basis_cache is not None:
            return self._residual_rot_basis_cache
        empty = np.zeros((3 * len(self.indices), 0), dtype=np.float64)
        if (
            not self._respect_constraints
            or self._explicit_nfree is not None
            or self._has_lab_tether
            or not (0 < len(self.indices) < len(self.atoms))
            or self._hessian is None
        ):
            return empty

        free_set = set(self.indices)
        frozen_dofs = atom_indices_to_dofs([i for i in range(len(self.atoms)) if i not in free_set])
        free_dofs = atom_indices_to_dofs(self.indices)
        residual_full = build_residual_tr_basis(
            self.atoms.get_positions(), self.atoms.get_masses(), frozen_dofs
        )
        if residual_full.size == 0:
            self._residual_rot_basis_cache = empty
            return empty

        q_rot = np.asarray(residual_full[free_dofs, :], dtype=np.float64)
        # Keep Hessian curvature check uninflated by ||F|| so non-invariant or strongly
        # non-stationary modes (e.g. lab-frame harmonic wells) are not falsely projected out.
        if not is_residual_tr_symmetry_preserved(q_rot, hessian=self._hessian):
            self._residual_rot_basis_cache = empty
            return empty

        if self.calculator is not None:
            try:
                probe = self.atoms.copy()
                if self._include_soft_constraints:
                    probe.set_constraint(
                        [c for c in self._orig_constraints if isinstance(c, SOFT_CONSTRAINT_TYPES)]
                    )
                else:
                    probe.set_constraint()
                probe.calc = unwrap_symmetry_calculator(self.calculator)
                forces_free = np.asarray(probe.get_forces(), dtype=np.float64).ravel()[free_dofs]
            except CALCULATION_ERRORS:
                self._residual_rot_basis_cache = empty
                return empty
            if not is_residual_tr_symmetry_preserved(q_rot, forces=forces_free):
                self._residual_rot_basis_cache = empty
                return empty
        self._residual_rot_basis_cache = q_rot
        return q_rot

    def _should_project_full_tr(self) -> bool:
        if len(self.indices) != len(self.atoms) or self._has_lab_tether or self.nfree <= 0:
            return False
        if self._explicit_nfree is not None:
            return self.nfree >= determine_degrees_of_freedom(self.atoms, self.indices)
        return True

    def _full_tr_basis(self) -> np.ndarray:
        """Return cached Cartesian translation/rotation basis on ``self.indices``."""
        if self._full_tr_basis_cache is None:
            self._full_tr_basis_cache = build_translation_rotation_basis(
                self.atoms.get_positions()[self.indices],
                self.atoms.get_masses()[self.indices],
            )
        return self._full_tr_basis_cache

    def diagonalize_hessian(self) -> tuple[np.ndarray, np.ndarray]:
        """Diagonalize mass-weighted Hessian to obtain signed frequencies (cm⁻¹) and modes."""
        if not self.indices:
            self._frequencies = np.zeros(0, dtype=np.float64)
            self._normal_modes = np.zeros((0, 0), dtype=np.float64)
            self._projected_rot_dofs = 0
            self._is_calculated = True
            return self._frequencies, self._normal_modes

        if self._hessian is None:
            if self._direct_frequencies is not None and self._frequencies is not None:
                return self._frequencies, np.zeros((3 * len(self.indices), 0), dtype=np.float64)
            raise FAMEXError("Hessian not calculated. Call calculate_hessian() first.")

        if self._should_project_full_tr():
            self._projected_rot_dofs = 0
            tr_basis = self._full_tr_basis()
            proj_basis = tr_basis if tr_basis.size > 0 else None
        else:
            q_rot_sub = self._residual_free_rotation_basis()
            self._projected_rot_dofs = int(q_rot_sub.shape[1]) if q_rot_sub.size > 0 else 0
            proj_basis = q_rot_sub if q_rot_sub.size > 0 else None

        self._frequencies, self._normal_modes = frequencies_from_hessian(
            self._hessian,
            self.atoms,
            self.indices,
            project_tr=False,
            extra_basis=proj_basis,
        )
        self._is_calculated = True
        return self._frequencies, self._normal_modes

    def _ensure_calculated(self) -> None:
        if self._is_calculated:
            return
        if self._hessian is None and self._direct_frequencies is None:
            self.calculate_hessian()
        if self._hessian is None:
            return
        self.diagonalize_hessian()

    def get_frequencies(
        self,
        unit: str = "cm-1",
        imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
    ) -> np.ndarray:
        """Get vibrational frequencies (excluding rigid-body modes) in ``cm-1``, ``meV``, or ``THz``."""
        self._ensure_calculated()

        effective_nfree = self.nfree + self._projected_rot_dofs
        if self._frequencies is None:
            raise FAMEXError("Frequencies not calculated")
        freq_all = self._frequencies
        if not np.all(np.isfinite(freq_all)):
            src = (
                "Calculator returned non-finite direct frequencies"
                if self._direct_frequencies is not None
                else "Hessian diagonalization produced non-finite frequencies"
            )
            raise FAMEXError(src)

        expected_vib = 3 * len(self.indices) - effective_nfree
        if (
            self._direct_frequencies is not None
            and len(freq_all) == expected_vib
            and effective_nfree > 0
        ):
            keep_idx = np.argsort(freq_all, kind="stable")
        else:
            keep_idx = select_vibrational_indices(freq_all, effective_nfree, imag_threshold)

        vib_freqs = np.asarray(freq_all[keep_idx], dtype=np.float64)
        if unit == "cm-1":
            scale = 1.0
        elif unit == "meV":
            scale = float(units.invcm * EV_TO_MEV)
        elif unit == "THz":
            scale = float(SPEED_OF_LIGHT / HZ_PER_THZ)
        else:
            raise ValueError(f"Unknown frequency unit: {unit} (supported units: cm-1, meV, THz)")
        self._keep_indices = keep_idx
        return np.asarray(vib_freqs * scale, dtype=np.float64) if scale != 1.0 else vib_freqs

    def get_normal_modes(self, imag_threshold: float | None = None) -> np.ndarray:
        """Get vibrational normal mode vectors ``(3 * len(self.indices), n_vib)``."""
        self._ensure_calculated()
        if self._direct_frequencies is not None and self._hessian is None:
            raise FAMEXError(
                "Normal modes are unavailable for direct_frequencies "
                "(calculator provided frequencies without a Hessian)."
            )
        if self._normal_modes is None or self._frequencies is None:
            raise FAMEXError("Normal modes not calculated")
        if not np.all(np.isfinite(self._frequencies)):
            raise FAMEXError("Hessian diagonalization produced non-finite frequencies")

        effective_nfree = self.nfree + self._projected_rot_dofs
        if imag_threshold is None and self._keep_indices is not None:
            keep_idx = self._keep_indices
        else:
            keep_idx = select_vibrational_indices(
                self._frequencies,
                effective_nfree,
                IMAGINARY_MODE_THRESHOLD_CM if imag_threshold is None else imag_threshold,
            )
        return self._normal_modes[:, keep_idx]

    def _get_frequencies_preserving_keep_indices(
        self, *, imag_threshold: float = IMAGINARY_MODE_THRESHOLD_CM
    ) -> np.ndarray:
        saved_keep = self._keep_indices
        try:
            return self.get_frequencies(imag_threshold=imag_threshold)
        finally:
            self._keep_indices = saved_keep

    def _stationary_point_summary(self, threshold: float) -> tuple[np.ndarray, np.ndarray, int]:
        frequencies = self._get_frequencies_preserving_keep_indices(imag_threshold=threshold)
        imaginary = frequencies[frequencies < -threshold]
        n_near_zero = int(np.sum(np.abs(frequencies) < threshold))
        return frequencies, imaginary, n_near_zero

    def _classify_negative_frequencies(
        self,
        threshold: float,
        small_negative_cutoff: float,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        thresh = require_non_negative_float("threshold", threshold)
        if not is_finite_number(small_negative_cutoff) or float(small_negative_cutoff) > 0.0:
            raise ValueError(
                f"small_negative_cutoff must be finite and <= 0, got {small_negative_cutoff!r}"
            )
        cutoff = float(small_negative_cutoff)
        frequencies, significant_imaginary, n_near_zero = self._stationary_point_summary(thresh)
        eff_cutoff = max(-thresh, cutoff)
        moderate = frequencies[
            (frequencies < 0) & (frequencies >= -thresh) & (frequencies <= eff_cutoff)
        ]
        small = frequencies[(frequencies < 0) & (frequencies > eff_cutoff)]
        return thresh, cutoff, frequencies, significant_imaginary, moderate, small, n_near_zero

    def is_transition_state(
        self,
        threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
        small_negative_cutoff: float = SMALL_NEGATIVE_FREQ_CUTOFF_CM,
    ) -> dict[str, bool | int | float | list[float] | str]:
        """Check if structure is a first-order transition state (exactly one imaginary mode)."""
        (
            thresh,
            cutoff,
            frequencies,
            imaginary_freqs,
            moderate,
            small,
            n_near_zero,
        ) = self._classify_negative_frequencies(threshold, small_negative_cutoff)
        n_imaginary = len(imaginary_freqs)
        return {
            "is_transition_state": n_imaginary == 1,
            "n_imaginary_frequencies": n_imaginary,
            "imaginary_frequencies": imaginary_freqs.tolist(),
            "n_moderate_negative_frequencies": len(moderate),
            "n_small_negative_frequencies": len(small),
            "moderate_negative_frequencies": moderate.tolist(),
            "small_negative_frequencies": small.tolist(),
            "n_near_zero_frequencies": n_near_zero,
            "all_frequencies": frequencies.tolist(),
            "threshold": thresh,
            "small_negative_cutoff": cutoff,
            "assessment": self._assess_stationary_point(n_imaginary, len(small), len(moderate)),
        }

    def _assess_stationary_point(
        self,
        n_imaginary: int,
        n_small_negative: int = 0,
        n_moderate_negative: int = 0,
        *,
        significant_label: bool = False,
    ) -> str:
        adj = "significant imaginary" if significant_label else "imaginary"
        if n_imaginary == 0:
            details: list[str] = []
            if n_moderate_negative > 0:
                noun = "frequency" if n_moderate_negative == 1 else "frequencies"
                details.append(f"{n_moderate_negative} moderate negative {noun} below cutoff")
            if n_small_negative > 0:
                noun = "frequency" if n_small_negative == 1 else "frequencies"
                details.append(f"{n_small_negative} small negative {noun} likely numerical noise")
            if details:
                return f"Minimum (no significant imaginary frequencies, {'; '.join(details)})"
            return "Minimum (no imaginary frequencies)"
        if n_imaginary == 1:
            return f"First-order transition state (one {adj} frequency)"
        return f"Higher-order saddle point ({n_imaginary} {adj} frequencies)"

    def is_minima(
        self,
        threshold: float = IMAGINARY_MODE_THRESHOLD_CM,
        small_negative_cutoff: float = SMALL_NEGATIVE_FREQ_CUTOFF_CM,
    ) -> dict[str, bool | int | float | list[float] | str]:
        """Check if structure is a minimum (no significant imaginary frequencies)."""
        (
            thresh,
            cutoff,
            frequencies,
            significant_imaginary,
            moderate,
            small,
            n_near_zero,
        ) = self._classify_negative_frequencies(threshold, small_negative_cutoff)
        n_sig = len(significant_imaginary)
        return {
            "is_minimum": n_sig == 0,
            "n_significant_imaginary_frequencies": n_sig,
            "n_moderate_negative_frequencies": len(moderate),
            "n_small_negative_frequencies": len(small),
            "significant_imaginary_frequencies": significant_imaginary.tolist(),
            "moderate_negative_frequencies": moderate.tolist(),
            "small_negative_frequencies": small.tolist(),
            "n_near_zero_frequencies": n_near_zero,
            "all_frequencies": frequencies.tolist(),
            "threshold": thresh,
            "small_negative_cutoff": cutoff,
            "assessment": self._assess_stationary_point(
                n_sig, len(small), len(moderate), significant_label=True
            ),
        }

    def get_zero_point_energy(self) -> float:
        """Calculate harmonic zero-point vibrational energy in eV."""
        if self._zero_point_energy is None:
            self._zero_point_energy = harmonic_zero_point_energy_ev(
                self._get_frequencies_preserving_keep_indices()
            )
        return self._zero_point_energy

    def get_thermodynamic_properties(
        self,
        temperature: float = STANDARD_TEMPERATURE_K,
        *,
        linear: bool | None = None,
        include_translation: bool | None = None,
        include_rotation: bool | None = None,
        energy: float | None = None,
        **options: Unpack[ThermochemistryOptions],
    ) -> dict[str, Any]:
        """Calculate complete thermodynamic properties from the vibrational frequencies."""
        frequencies = self._get_frequencies_preserving_keep_indices()
        is_trapped = len(self.indices) < len(self.atoms) or self._has_lab_tether
        effective_linear = (
            self.nfree == 5
            if (
                linear is None
                and not is_trapped
                and len(self.atoms) >= 2
                and self._explicit_nfree is None
            )
            else linear
        )
        eff_include_translation = (
            not is_trapped if include_translation is None else include_translation
        )
        eff_include_rotation = not is_trapped if include_rotation is None else include_rotation
        thermo_props = ThermodynamicProperties(
            frequencies,
            self.atoms,
            temperature=temperature,
            linear=effective_linear,
            include_translation=eff_include_translation,
            include_rotation=eff_include_rotation,
            **options,
        )
        complete = thermo_props.calculate_complete_thermodynamics(energy=energy)
        report = {k: v for k, v in complete.items() if k != "zpe"}
        report.update(
            {
                "zero_point_energy": thermo_props.calculate_zero_point_energy(),
                "heat_capacity_vib": thermo_props.heat_capacity_vibrational(),
                "n_vibrational_modes": len(thermo_props.frequencies),
                "frequencies_cm_1": thermo_props.frequencies.tolist(),
            }
        )
        return report


__all__ = [
    "FrequencyAnalysis",
    "select_vibrational_indices",
]

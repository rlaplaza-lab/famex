"""Hessian calculation using finite differences.

This module provides the HessianCalculator class for numerical Hessian
calculation using finite difference methods.

The finite difference schemes are implemented in famex.analysis.finite_differences.
Richardson extrapolation can be combined with 3-point or 5-point schemes
for additional accuracy improvements.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np
from ase import Atoms
from numpy.typing import NDArray
from scipy.spatial.distance import pdist

from famex.analysis.ase_integration import can_use_ase, hessian_via_ase
from famex.analysis.finite_differences import (
    CentralDifferenceScheme,
    FiniteDifferenceScheme,
    FivePointCentralDifferenceScheme,
    ForwardDifferenceScheme,
    SevenPointCentralDifferenceScheme,
)
from famex.analysis.symmetry import finalize_assembled_hessian, unwrap_symmetry_calculator
from famex.analysis.utils import (
    COORD_NAMES,
    displaced_atoms,
    hessian_column_failure_message,
    validate_indices,
)
from famex.utils.logging import get_famex_logger

DEFAULT_FD_HESSIAN_DELTA = 0.01

# Optional progress bar support
HAS_TQDM: bool
if TYPE_CHECKING:
    from tqdm import tqdm

    HAS_TQDM = True
else:
    try:
        from tqdm import tqdm

        HAS_TQDM = True
    except ImportError:
        HAS_TQDM = False

        # Dummy tqdm for when not available
        def tqdm(iterable: Any, *args: Any, **kwargs: Any) -> Any:
            return iterable


logger = get_famex_logger(__name__)


class CalculatorProtocol(Protocol):
    """Protocol for calculator objects compatible with ASE Atoms.

    Any object that can be assigned to ``atoms.calc`` and provides
    ``get_forces()`` / ``get_potential_energy()`` is compatible. This includes:

    - FAMEX calculators (BasePotential subclasses)
    - ASE Calculator instances
    - Any object with compatible interface
    """

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Compute forces for the given atoms structure.

        Parameters
        ----------
        atoms : Atoms, optional
            Atoms structure. If None, uses previously set atoms.

        Returns
        -------
        np.ndarray
            Forces array of shape (N, 3) where N is number of atoms.

        """
        ...

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> float:
        """Compute potential energy for the given atoms structure.

        Parameters
        ----------
        atoms : Atoms, optional
            Atoms structure. If None, uses previously set atoms.
        force_consistent : bool, default False
            If True, request a force-consistent energy.

        Returns
        -------
        float
            Potential energy of the structure.

        """
        ...


@runtime_checkable
class CopyableCalculator(CalculatorProtocol, Protocol):
    """Calculator that can produce an independent instance for parallel FD."""

    def copy(self) -> CalculatorProtocol: ...


class HessianCalculator:
    """Numerical Hessian calculation using finite differences.

    This class computes the Hessian matrix (second derivative of energy with
    respect to atomic coordinates) using finite difference methods. The Hessian
    is essential for vibrational frequency analysis, transition state verification,
    and thermodynamic property calculations.

    The Hessian matrix H has elements H_ij = ∂²E/(∂x_i ∂x_j), where E is the
    potential energy and x_i, x_j are atomic coordinates (flattened: atom 0 x,y,z,
    atom 1 x,y,z, ...).

    Available finite difference methods (for N selected atoms):

    - ``forward`` (2-point): Fast, 1st order accuracy, requires 3N+1 calculations
    - ``central`` (3-point): Standard choice, 2nd order accuracy, requires 6N calculations
    - ``5point``: High accuracy, 4th order accuracy, requires 12N calculations
    - ``7point``: Very high accuracy, 6th order accuracy, requires 18N calculations

    Richardson extrapolation can improve accuracy by combining results from two
    different step sizes, effectively canceling leading error terms.

    Parameters
    ----------
    atoms : Atoms
        ASE Atoms object
    calculator : CalculatorProtocol
        Calculator compatible with ASE (FAMEX calculator, ASE Calculator, etc.)
    delta : float, default 0.01
        Displacement for finite differences (Å). Must be positive.
    method : {"forward", "central", "5point", "7point"}, default "central"
        Finite-difference scheme (see above).
    richardson : bool, default False
        Whether to use Richardson extrapolation for improved accuracy
    delta2 : float, optional
        Second displacement for Richardson extrapolation (Å).
        If None and richardson=True, defaults to delta/2.
        Must be positive and strictly less than delta.
    indices : list[int], optional
        Indices of atoms to include. If None, all atoms included.
        Indices must be unique, within bounds, and valid atom indices.
    verbose : int, default 1
        Verbosity level for Hessian calculation output:

        - 0: Quiet (minimal output)
        - 1: Normal (shows progress)
        - 2: Verbose (detailed information)
        - 3: Very verbose (includes progress bar if tqdm available)
    adaptive_delta : bool, default False
        Whether to automatically select optimal delta based on noise estimation.
        Uses Richardson extrapolation error to find best delta.
    delta_range : tuple[float, float], default (0.001, 0.05)
        (min_delta, max_delta) search range for adaptive delta selection.
    target_noise : float, default 1e-5
        Target noise level in eV/Å² for adaptive delta selection.
    max_iterations : int, default 5
        Maximum iterations for adaptive delta selection.
    n_workers : int, optional
        Number of thread workers for force calculations.
        If None or 1, uses sequential computation. If > 1, parallelizes
        independent displacements with a ThreadPoolExecutor. Each worker
        needs an independent calculator with ``copy()``;
        otherwise evaluation stays serial.

    Raises
    ------
    ValueError
        If delta <= 0, indices are invalid, or other parameters are inconsistent

    Examples
    --------
    >>> from ase import Atoms
    >>> from famex.potentials.mock_potential import MockCalculator
    >>> # Create a simple system
    >>> atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]])
    >>> calc = MockCalculator()
    >>> # Standard central difference Hessian
    >>> hessian_calc = HessianCalculator(atoms, calc, delta=0.01)
    >>> hessian = hessian_calc.calculate_numerical_hessian()
    >>> # High-accuracy with Richardson extrapolation
    >>> hessian_calc_rich = HessianCalculator(
    ...     atoms, calc, delta=0.02, richardson=True, delta2=0.01, method='central'
    ... )
    >>> hessian = hessian_calc_rich.calculate_numerical_hessian()

    Notes
    -----
    - The Hessian is automatically symmetrized: H = (H + H^T) / 2
    - For N atoms, the Hessian has shape (3N, 3N)
    - When using `indices`, only specified atoms contribute to the Hessian
    - Large `delta` values (>10% of typical bond length) may cause inaccurate results
    - Very small `delta` values (<1e-5 Å) may suffer from numerical precision issues

    See Also
    --------
    famex.analysis.frequency.FrequencyAnalysis : Higher-level interface for frequency calculations

    """

    def __init__(
        self,
        atoms: Atoms,
        calculator: CalculatorProtocol,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        method: str = "central",
        richardson: bool = False,
        delta2: float | None = None,
        indices: list[int] | None = None,
        verbose: int = 1,
        adaptive_delta: bool = False,
        delta_range: tuple[float, float] = (0.001, 0.05),
        target_noise: float = 1e-5,
        max_iterations: int = 5,
        n_workers: int | None = None,
    ) -> None:
        # Validate atoms
        if len(atoms) == 0:
            msg = "Atoms object must contain at least one atom"
            raise ValueError(msg)

        # Validate delta
        if not np.isfinite(delta) or delta <= 0:
            msg = f"delta must be positive, got {delta}"
            raise ValueError(msg)

        if adaptive_delta:
            min_delta, max_delta = delta_range
            if (
                not np.isfinite(min_delta)
                or not np.isfinite(max_delta)
                or min_delta <= 0
                or max_delta <= 0
                or min_delta >= max_delta
            ):
                msg = (
                    f"Invalid delta_range: require 0 < min_delta < max_delta, "
                    f"got ({min_delta}, {max_delta})"
                )
                raise ValueError(msg)
            if (
                isinstance(max_iterations, bool)
                or not isinstance(max_iterations, (int, np.integer))
                or int(max_iterations) < 1
            ):
                raise ValueError(f"max_iterations must be >= 1, got {max_iterations!r}")
            if not np.isfinite(target_noise) or target_noise < 0:
                raise ValueError(
                    f"target_noise must be non-negative and finite, got {target_noise}"
                )

        self.indices = validate_indices(atoms, indices)

        self.atoms = atoms
        self.calculator = calculator
        self.atoms.calc = calculator

        self.delta = delta
        self.richardson = richardson
        self.delta2 = delta2
        self.verbose = verbose
        self.adaptive_delta = adaptive_delta
        self.delta_range = delta_range
        self.target_noise = target_noise
        self.max_iterations = max_iterations

        # Parallelization settings
        if n_workers is not None and n_workers < 1:
            msg = f"n_workers must be >= 1, got {n_workers}"
            raise ValueError(msg)
        self.n_workers = n_workers
        self._in_parallel_execution: bool | None = None

        # Cache for reference forces (computed once, reused)
        self._reference_forces: np.ndarray | None = None

        # Richardson extrapolation order (None if not using Richardson)
        self._richardson_order: int | None = None

        # Error recovery settings
        self.max_retries = 3

        if len(self.indices) > 1:
            positions = atoms.positions[self.indices]
            if len(positions) > 50:
                from scipy.spatial import cKDTree

                tree = cKDTree(positions)
                dists, _ = tree.query(positions, k=2)
                min_distance = float(np.min(dists[:, 1]))
            else:
                pair_distances = pdist(positions)
                min_distance = (
                    float(np.min(pair_distances)) if pair_distances.size else float("inf")
                )
            if delta > 0.1 * min_distance:
                logger.warning(
                    "delta (%.4f Å) is large compared to minimum interatomic distance (%.4f Å). Consider using delta < %.4f Å",
                    delta,
                    min_distance,
                    0.1 * min_distance,
                )
        if self.indices and delta < 1e-5:
            logger.warning(
                "delta (%.4f Å) is very small. Numerical precision may be limited.", delta
            )

        if method == "central":
            self.scheme: FiniteDifferenceScheme = cast(
                FiniteDifferenceScheme, CentralDifferenceScheme()
            )
        elif method == "forward":
            self.scheme = cast(FiniteDifferenceScheme, ForwardDifferenceScheme())
        elif method == "5point":
            self.scheme = cast(FiniteDifferenceScheme, FivePointCentralDifferenceScheme())
        elif method == "7point":
            self.scheme = cast(FiniteDifferenceScheme, SevenPointCentralDifferenceScheme())
        else:
            msg = f"Unknown finite difference method: {method}. Use 'forward', 'central', '5point', or '7point'."
            raise ValueError(msg)

        if self.richardson:
            if isinstance(self.scheme, SevenPointCentralDifferenceScheme):
                self._richardson_order = 6
            elif isinstance(self.scheme, FivePointCentralDifferenceScheme):
                self._richardson_order = 4
            elif isinstance(self.scheme, CentralDifferenceScheme):
                self._richardson_order = 2
            else:
                msg = "Richardson extrapolation currently supported only for 'central', '5point', or '7point' methods."
                raise ValueError(msg)
            if self.delta2 is None:
                self.delta2 = self.delta / 2.0
            if not np.isfinite(self.delta2) or self.delta2 <= 0:
                msg = f"delta2 must be positive when using Richardson extrapolation, got {self.delta2}"
                raise ValueError(msg)
            if np.isclose(self.delta2, self.delta, rtol=1e-10) or self.delta2 >= self.delta:
                msg = (
                    f"Richardson requires 0 < delta2 < delta; "
                    f"got delta={self.delta}, delta2={self.delta2}"
                )
                raise ValueError(msg)
        else:
            self._richardson_order = None
            if delta2 is not None:
                logger.warning("delta2 provided but richardson=False. delta2 will be ignored.")

    def calculate_numerical_hessian(self) -> np.ndarray:
        """Calculate Hessian matrix using finite differences.

        This method computes the complete Hessian matrix by displacing each
        coordinate and computing the derivative of forces with respect to that
        displacement. The computation is done column by column for efficiency.

        For basic cases (central differences, no advanced features), this method
        delegates to ASE's Vibrations class. For advanced cases (5-point, 7-point,
        Richardson extrapolation, adaptive delta), uses custom implementation.

        Returns
        -------
        np.ndarray
            Hessian matrix of shape (3N, 3N) where N is the number of atoms
            in `indices`. Units are eV/Å². The matrix is symmetric and includes
            all selected atoms.

        Raises
        ------
        RuntimeError
            If force calculations fail at any displacement step

        Notes
        -----
        - For basic central differences: delegates to ASE's Vibrations class
        - For central differences with N atoms: performs 2*3*N force calculations
        - For 5-point scheme: performs 4*3*N force calculations
        - For Richardson extrapolation: doubles the number of calculations
        - The final Hessian is symmetrized to ensure H = H^T (required by theory)
        - Progress information is logged if verbose >= 2
        - With adaptive_delta=True, performs additional calculations to optimize delta

        Examples
        --------
        >>> from ase import Atoms
        >>> from famex.potentials.mock_potential import MockCalculator
        >>> atoms = Atoms('H2O', positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        >>> calc = MockCalculator()
        >>> hessian_calc = HessianCalculator(atoms, calc, delta=0.01, verbose=1)
        >>> hessian = hessian_calc.calculate_numerical_hessian()
        >>> print(f"Hessian shape: {hessian.shape}")  # (9, 9) for 3 atoms
        >>> # Check symmetry (should be very close to symmetric)
        >>> symmetry_error = np.max(np.abs(hessian - hessian.T))
        >>> print(f"Symmetry error: {symmetry_error:.2e}")  # Should be ~0

        """
        # Check if ASE can handle this case
        # Determine method string from scheme type
        method_str = "central"
        if isinstance(self.scheme, ForwardDifferenceScheme):
            method_str = "forward"
        elif isinstance(self.scheme, CentralDifferenceScheme):
            method_str = "central"
        else:
            # 5-point, 7-point, etc. - not supported by ASE
            method_str = "unknown"

        if method_str == "central" and not self.richardson and not self.adaptive_delta:
            symmetry_hessian = self._try_symmetry_reduced_hessian()
            if symmetry_hessian is not None:
                return symmetry_hessian

        # ASE central path is serial; skip it when parallel workers are requested.
        want_parallel = self.n_workers is not None and self.n_workers > 1
        if (
            not want_parallel
            and method_str == "central"
            and can_use_ase(
                method=method_str,
                richardson=self.richardson,
                adaptive_delta=self.adaptive_delta,
            )
        ):
            logger.info("Using ASE Vibrations for Hessian calculation")
            ase_hessian = hessian_via_ase(
                atoms=self.atoms,
                calculator=self.calculator,
                delta=self.delta,
                indices=self.indices,
                verbose=self.verbose,
            )
            return finalize_assembled_hessian(
                self.atoms,
                ase_hessian,
                calculator=self.calculator,
            )

        # Reset cache at start of calculation
        self._reference_forces = None

        if self.adaptive_delta:
            return self._calculate_hessian_adaptive()
        return self._calculate_hessian_fixed()

    def _compute_derivative_at_delta(
        self,
        atom_index: int,
        direction: int,
        delta: float,
        forces_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute derivative at a given delta using the configured scheme.

        This is a helper method that handles the common logic for computing
        a Hessian column using the configured finite difference scheme.

        Parameters
        ----------
        atom_index : int
            Index of atom to displace
        direction : int
            Coordinate direction (0=x, 1=y, 2=z)
        delta : float
            Displacement step size
        forces_ref : np.ndarray, optional
            Forces at reference geometry (for forward differences)

        Returns
        -------
        np.ndarray
            Hessian column

        """
        if isinstance(self.scheme, SevenPointCentralDifferenceScheme):
            return self._compute_seven_point_derivative(atom_index, direction, delta)
        elif isinstance(self.scheme, FivePointCentralDifferenceScheme):
            return self._compute_five_point_derivative(atom_index, direction, delta)
        else:
            forces_plus = self._get_forces_displaced_with_retry(atom_index, direction, delta)
            forces_minus = None
            if isinstance(self.scheme, CentralDifferenceScheme):
                forces_minus = self._get_forces_displaced_with_retry(atom_index, direction, -delta)
            return self.scheme.compute_derivative(forces_plus, forces_minus, forces_ref, delta)

    def _compute_richardson_extrapolated_derivative(
        self,
        atom_index: int,
        direction: int,
    ) -> np.ndarray:
        """Compute Richardson extrapolated derivative for improved accuracy.

        Richardson extrapolation combines derivatives computed at two different
        step sizes to cancel leading error terms, resulting in higher accuracy.

        Formula: D_extrapolated ≈ (r^p * D(delta2) - D(delta)) / (r^p - 1)
        with r = delta / delta2 and p the order of the FD scheme.

        Parameters
        ----------
        atom_index : int
            Index of atom to displace
        direction : int
            Coordinate direction (0=x, 1=y, 2=z)

        Returns
        -------
        np.ndarray
            Richardson extrapolated Hessian column

        """
        if self._richardson_order is None:
            msg = "Richardson order not set. Cannot perform extrapolation."
            raise RuntimeError(msg)

        richardson_order = self._richardson_order
        derivative_at_delta = self._compute_derivative_at_delta(
            atom_index, direction, self.delta, forces_ref=None
        )
        d2 = float(self.delta2)  # type: ignore[arg-type]
        if not (0.0 < d2 < self.delta):
            raise ValueError(
                f"Richardson requires 0 < delta2 < delta; got delta={self.delta}, delta2={d2}"
            )
        derivative_at_delta2 = self._compute_derivative_at_delta(
            atom_index, direction, d2, forces_ref=None
        )
        extrapolation_factor = (self.delta / d2) ** richardson_order
        extrapolated_derivative = (
            extrapolation_factor * derivative_at_delta2 - derivative_at_delta
        ) / (extrapolation_factor - 1.0)

        return cast(NDArray[np.float64], extrapolated_derivative)

    def _get_reference_forces(self) -> np.ndarray:
        """Get forces at reference geometry.

        Caches the result after first computation to avoid redundant calculations.

        Returns
        -------
        np.ndarray
            Forces on atoms in indices, flattened

        """
        if self._reference_forces is not None:
            return self._reference_forces

        atoms_ref = self.atoms.copy()
        atoms_ref.calc = unwrap_symmetry_calculator(self.calculator)
        forces = np.asarray(atoms_ref.get_forces(), dtype=np.float64)
        if not np.all(np.isfinite(forces)):
            raise RuntimeError("Calculator returned non-finite reference forces.")
        self._reference_forces = cast(NDArray[np.float64], forces[self.indices].flatten())
        return self._reference_forces

    def _get_forces_displaced_with_retry(
        self,
        atom_index: int,
        direction: int,
        displacement: float,
    ) -> np.ndarray:
        """Get forces for displaced geometry with retry logic.

        Parameters
        ----------
        atom_index : int
            Index of atom to displace
        direction : int
            Coordinate direction (0=x, 1=y, 2=z)
        displacement : float
            Displacement in Å

        Returns
        -------
        np.ndarray
            Forces on atoms in indices, flattened

        Raises
        ------
        RuntimeError
            If force calculation fails after all retries

        """
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._get_forces_displaced(atom_index, direction, displacement)
            except (RuntimeError, ValueError, OSError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    coord_name = COORD_NAMES[direction]
                    logger.debug(
                        "Retry %s/%s for atom %s, %s-displacement %s Å: %s",
                        attempt + 1,
                        self.max_retries,
                        atom_index,
                        coord_name,
                        displacement,
                        e,
                    )
        assert last_error is not None
        coord_name = COORD_NAMES[direction]
        msg = (
            f"Force calculation failed after {self.max_retries} attempts "
            f"for atom {atom_index}, {coord_name}-displacement {displacement:+.4f} Å: {last_error}"
        )
        raise RuntimeError(msg) from (last_error.__cause__ or last_error)

    def _try_symmetry_reduced_hessian(self) -> np.ndarray | None:
        """Build a Hessian from libmolsymm unique displacements when applicable."""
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
        if displacement_set is None:
            return None

        logger.info(
            "Symmetry-reduced FD Hessian via libmolsymm: %d unique ± displacements",
            unique_displacement_count(displacement_set),
        )

        return evaluate_symmetry_reduced_hessian(
            self.atoms,
            displacement_set,
            calculator=self.calculator,
            attach_calc=lambda: self._calculator_for_displacement(in_parallel=False),
        )

    def _supports_parallel_workers(self) -> bool:
        return isinstance(unwrap_symmetry_calculator(self.calculator), CopyableCalculator)

    def _calculator_for_displacement(
        self, *, in_parallel: bool | None = None
    ) -> CalculatorProtocol:
        """Return a calculator instance safe for one force evaluation."""
        raw_calculator = unwrap_symmetry_calculator(self.calculator)
        if in_parallel is not None:
            clone = in_parallel
        elif self._in_parallel_execution is not None:
            clone = self._in_parallel_execution
        else:
            clone = self.n_workers is not None and self.n_workers > 1
        if clone and isinstance(raw_calculator, CopyableCalculator):
            return raw_calculator.copy()
        return cast(CalculatorProtocol, raw_calculator)

    def _get_forces_displaced(
        self,
        atom_index: int,
        direction: int,
        displacement: float,
    ) -> np.ndarray:
        """Get forces for displaced geometry.

        Parameters
        ----------
        atom_index : int
            Index of atom to displace
        direction : int
            Coordinate direction (0=x, 1=y, 2=z)
        displacement : float
            Displacement in Å

        Returns
        -------
        np.ndarray
            Forces on atoms in indices, flattened

        Raises
        ------
        RuntimeError
            If force calculation fails or returns invalid results

        """
        coord_name = COORD_NAMES[direction]

        atoms_displaced = displaced_atoms(self.atoms, atom_index, direction, displacement)
        atoms_displaced.calc = self._calculator_for_displacement()

        try:
            forces = atoms_displaced.get_forces()
        except (RuntimeError, ValueError, OSError) as e:
            msg = (
                f"Force calculation failed for atom {atom_index}, "
                f"{coord_name}-displacement {displacement:+.4f} Å: {e}"
            )
            raise RuntimeError(msg) from e

        if np.any(np.isnan(forces)) or np.any(np.isinf(forces)):
            nan_count = np.sum(np.isnan(forces))
            inf_count = np.sum(np.isinf(forces))
            msg = (
                f"Calculator returned invalid forces for atom {atom_index}, "
                f"{coord_name}-displacement {displacement:+.4f} Å: "
                f"{nan_count} NaN, {inf_count} Inf values"
            )
            raise RuntimeError(msg)

        return np.asarray(forces[self.indices].flatten())

    def _compute_five_point_derivative(
        self,
        atom_index: int,
        direction: int,
        delta: float,
    ) -> np.ndarray:
        """Compute 5-point finite difference derivative.

        The 5-point scheme requires forces at ±delta and ±2delta displacements,
        but not at the reference geometry. This method computes all required
        forces and uses the scheme's compute_derivative method.

        Parameters
        ----------
        atom_index : int
            Index of atom to displace
        direction : int
            Coordinate direction (0=x, 1=y, 2=z)
        delta : float
            Displacement step size

        Returns
        -------
        np.ndarray
            Hessian column using 5-point stencil

        """
        forces_minus2 = self._get_forces_displaced_with_retry(atom_index, direction, -2 * delta)
        forces_minus = self._get_forces_displaced_with_retry(atom_index, direction, -delta)
        forces_plus = self._get_forces_displaced_with_retry(atom_index, direction, delta)
        forces_plus2 = self._get_forces_displaced_with_retry(atom_index, direction, 2 * delta)

        return self.scheme.compute_derivative(
            forces_plus,
            forces_minus,
            None,  # forces_ref not used for 5-point
            delta,
            forces_plus2=forces_plus2,
            forces_minus2=forces_minus2,
        )

    def _compute_seven_point_derivative(
        self,
        atom_index: int,
        direction: int,
        delta: float,
    ) -> np.ndarray:
        """Compute 7-point finite difference derivative.

        The 7-point scheme requires forces at ±delta, ±2delta, and ±3delta displacements.

        Parameters
        ----------
        atom_index : int
            Index of atom to displace
        direction : int
            Coordinate direction (0=x, 1=y, 2=z)
        delta : float
            Displacement step size

        Returns
        -------
        np.ndarray
            Hessian column using 7-point stencil

        """
        forces_minus3 = self._get_forces_displaced_with_retry(atom_index, direction, -3 * delta)
        forces_minus2 = self._get_forces_displaced_with_retry(atom_index, direction, -2 * delta)
        forces_minus = self._get_forces_displaced_with_retry(atom_index, direction, -delta)
        forces_plus = self._get_forces_displaced_with_retry(atom_index, direction, delta)
        forces_plus2 = self._get_forces_displaced_with_retry(atom_index, direction, 2 * delta)
        forces_plus3 = self._get_forces_displaced_with_retry(atom_index, direction, 3 * delta)

        return self.scheme.compute_derivative(
            forces_plus,
            forces_minus,
            None,  # forces_ref not used for 7-point
            delta,
            forces_plus2=forces_plus2,
            forces_minus2=forces_minus2,
            forces_plus3=forces_plus3,
            forces_minus3=forces_minus3,
        )

    def _calculate_hessian_adaptive(self) -> np.ndarray:
        """Calculate Hessian with adaptive delta selection.

        Uses binary search from :func:`~famex.analysis.noise_estimation._search_optimal_delta`
        to balance truncation and roundoff errors, reusing the best evaluated
        Hessian directly without recomputing an extra full Hessian.

        Returns
        -------
        np.ndarray
            Hessian matrix optimized for low noise

        """
        from famex.analysis.noise_estimation import _RICHARDSON_ORDERS, _search_optimal_delta

        if isinstance(self.scheme, SevenPointCentralDifferenceScheme):
            method = "7point"
        elif isinstance(self.scheme, FivePointCentralDifferenceScheme):
            method = "5point"
        elif isinstance(self.scheme, ForwardDifferenceScheme):
            method = "forward"
        else:
            method = "central"

        best_delta, best_noise, best_hessian, best_hessian_half = _search_optimal_delta(
            self.atoms,
            self.calculator,
            delta_range=self.delta_range,
            method=method,
            target_noise=self.target_noise,
            max_iterations=self.max_iterations,
            indices=self.indices,
            verbose=self.verbose,
            n_workers=self.n_workers,
        )
        logger.info("Adaptive delta selected: %.4f Å (noise %.2e eV/Å²)", best_delta, best_noise)
        if self.richardson:
            order = self._richardson_order or _RICHARDSON_ORDERS[method]
            factor = float(2**order)
            extrapolated = (factor * best_hessian_half - best_hessian) / (factor - 1.0)
            return finalize_assembled_hessian(
                self.atoms,
                extrapolated,
                calculator=self.calculator,
            )
        return best_hessian

    def _compute_hessian_column(
        self, j: int, forces_ref: np.ndarray | None
    ) -> tuple[int, np.ndarray]:
        """Compute a single Hessian column (helper for parallelization).

        Parameters
        ----------
        j : int
            Column index (0 to n_coords-1)
        forces_ref : np.ndarray | None
            Reference forces (for forward differences)

        Returns
        -------
        tuple[int, np.ndarray]
            (column_index, hessian_column)

        """
        atom_j = self.indices[j // 3]
        coord_j = j % 3

        if self.richardson:
            column = self._compute_richardson_extrapolated_derivative(atom_j, coord_j)
        else:
            column = self._compute_derivative_at_delta(atom_j, coord_j, self.delta, forces_ref)

        return (j, column)

    def _calculate_hessian_fixed(self) -> np.ndarray:
        """Original fixed-delta Hessian calculation (non-adaptive path).

        This is the core Hessian computation logic extracted from
        calculate_numerical_hessian to support adaptive delta selection.

        Returns
        -------
        np.ndarray
            Hessian matrix
        """
        n_atoms = len(self.indices)
        n_coords = 3 * n_atoms
        hessian = np.zeros((n_coords, n_coords))

        logger.debug(
            "Calculating Hessian for %s atoms using %s", n_atoms, type(self.scheme).__name__
        )
        if self.n_workers and self.n_workers > 1:
            logger.debug("Using %s parallel workers", self.n_workers)

        forces_ref = None
        if isinstance(self.scheme, ForwardDifferenceScheme):
            forces_ref = self._get_reference_forces()

        want_parallel = self.n_workers is not None and self.n_workers > 1 and not self.richardson
        use_parallel = want_parallel and self._supports_parallel_workers()
        if want_parallel and not use_parallel:
            logger.warning("Calculator has no copy() method; computing Hessian serially")

        use_progress_bar = self.verbose >= 3 and HAS_TQDM and not use_parallel
        start_time = time.perf_counter()

        self._in_parallel_execution = use_parallel
        try:
            if use_parallel:
                assert self.n_workers is not None
                effective_workers = max(1, min(self.n_workers, n_coords))
                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    # Submit all column computations
                    futures = {
                        executor.submit(self._compute_hessian_column, j, forces_ref): j
                        for j in range(n_coords)
                    }

                    # Collect results as they complete with progress tracking
                    completed = 0
                    logger.info("Computing %s columns in parallel...", n_coords)

                    for future in as_completed(futures):
                        j = futures[future]  # Get column index from future mapping
                        try:
                            _, column = future.result()
                            hessian[:, j] = column
                            completed += 1
                            elapsed = time.perf_counter() - (start_time or 0)
                            rate = completed / elapsed if elapsed > 0 else 0
                            eta = (n_coords - completed) / rate if rate > 0 else 0
                            logger.debug(
                                "Completed %s/%s columns (%.1f cols/s, ETA: %.1fs)",
                                completed,
                                n_coords,
                                rate,
                                eta,
                            )
                        except RuntimeError as e:
                            msg = hessian_column_failure_message(j, self.indices, n_coords, e)
                            raise RuntimeError(msg) from e
            else:
                # Sequential computation (original approach)
                coord_iter = tqdm(
                    range(n_coords), desc="Computing Hessian", disable=not use_progress_bar
                )
                for j in coord_iter:
                    try:
                        _, column = self._compute_hessian_column(j, forces_ref)
                        hessian[:, j] = column
                    except RuntimeError as e:
                        msg = hessian_column_failure_message(j, self.indices, n_coords, e)
                        raise RuntimeError(msg) from e

                    if not use_progress_bar:
                        elapsed = time.perf_counter() - (start_time or 0) if start_time else 0
                        rate = (j + 1) / elapsed if elapsed > 0 else 0
                        eta = (n_coords - j - 1) / rate if rate > 0 else 0
                        logger.debug(
                            "Completed coordinate %s/%s (%.2f cols/s, ETA: %.1fs)",
                            j + 1,
                            n_coords,
                            rate,
                            eta,
                        )
        finally:
            self._in_parallel_execution = None

        symmetrized = finalize_assembled_hessian(
            self.atoms,
            hessian,
            calculator=self.calculator,
        )

        elapsed = time.perf_counter() - (start_time or 0) if start_time else 0
        logger.info("Hessian calculation completed in %.2f seconds", elapsed)
        return symmetrized

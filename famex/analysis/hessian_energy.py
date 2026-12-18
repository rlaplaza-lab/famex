"""Energy-based Hessian calculation using finite differences.

This module implements Hessian calculations using energy-based finite differences
instead of force-based. This can be more stable when energy evaluations are more
accurate than force evaluations, or when forces have systematic errors.

Energy-based FD computes second derivatives directly:
    H_ij = [E(r + δ_i + δ_j) - E(r + δ_i - δ_j) - E(r - δ_i + δ_j) + E(r - δ_i - δ_j)] / (4δ²)
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

from famex.analysis.hessian import CalculatorProtocol
from famex.analysis.physics_constants import DEFAULT_FD_HESSIAN_DELTA, ENERGY_FD_MAX_ATOMS
from famex.analysis.symmetry import finalize_assembled_hessian, unwrap_symmetry_calculator
from famex.analysis.utils import validate_indices
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class EnergyBasedHessianCalculator:
    """Hessian calculation using energy-based finite differences.

    This class computes the Hessian matrix using energy evaluations instead of
    force evaluations. This can be more accurate when:

    - Energy evaluations have higher precision than force evaluations
    - Forces have systematic errors or discontinuities
    - Computational cost is acceptable (~18N² energy evals vs 6N force evals)

    The Hessian matrix H has elements:
        H_ij = ∂²E/(∂x_i ∂x_j)
    where E is potential energy and x_i, x_j are atomic coordinates.

    Note:
    -----
    Energy-based FD is **much slower** than force-based FD for large systems.
    For a system with N atoms (n=3N coordinates):
    - Force-based: O(6N) force evaluations
    - Energy-based: 2n² + 1 energy evaluations (upper triangle; diagonal
      reuses one cached equilibrium energy)

    Use only when force-based methods fail or produce inaccurate results.

    Examples
    --------
    >>> from ase import Atoms
    >>> from famex.potentials.mock_potential import MockCalculator
    >>> atoms = Atoms('H2O', positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
    >>> calc = MockCalculator()
    >>> hessian_calc = EnergyBasedHessianCalculator(atoms, calc, delta=0.01)
    >>> hessian = hessian_calc.calculate_energy_hessian()
    """

    def __init__(
        self,
        atoms: Atoms,
        calculator: CalculatorProtocol,
        delta: float = DEFAULT_FD_HESSIAN_DELTA,
        indices: list[int] | None = None,
        verbose: int = 1,
    ) -> None:
        """Initialize energy-based Hessian calculator.

        Parameters
        ----------
        atoms : Atoms
            ASE Atoms object
        calculator : CalculatorProtocol
            Calculator compatible with ASE (FAMEX calculator, ASE Calculator, etc.)
        delta : float, default 0.01
            Displacement for finite differences (Å). Must be positive.
        indices : list[int], optional
            Indices of atoms to include. If None, all atoms included.
        verbose : int, default 1
            Verbosity level for output:
            - 0: Quiet (minimal output)
            - 1: Normal (default, shows progress)
            - 2: Verbose (detailed information)

        Raises
        ------
        ValueError
            If delta <= 0 or indices are invalid

        Examples
        --------
        >>> from ase import Atoms
        >>> atoms = Atoms('H2O', positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        >>> calc = SomeCalculator()  # Your calculator here
        >>> hessian_calc = EnergyBasedHessianCalculator(atoms, calc, delta=0.01)
        >>> hessian = hessian_calc.calculate_energy_hessian()
        """
        # Validate atoms
        if len(atoms) == 0:
            msg = "Atoms object must contain at least one atom"
            raise ValueError(msg)

        # Validate delta
        if isinstance(delta, bool) or not np.isfinite(delta) or delta <= 0:
            msg = f"delta must be positive, got {delta!r}"
            raise ValueError(msg)

        self.indices = validate_indices(atoms, indices)

        self.atoms = atoms.copy()
        self.calculator = calculator
        self.atoms.calc = calculator

        self.delta = float(delta)
        self.verbose = verbose
        self._reference_energy = 0.0
        self._scratch_atoms: Atoms | None = None
        self._base_positions: np.ndarray | None = None

    def calculate_energy_hessian(self) -> np.ndarray:
        """Calculate Hessian matrix using energy-based finite differences.

        Computes second derivatives directly from energy evaluations using
        a 4-point cross-derivative stencil.

        Returns
        -------
        np.ndarray
            Hessian matrix of shape (3N, 3N) where N is the number of atoms
            in `indices`. Units are eV/Å². The matrix is symmetric and includes
            all selected atoms.

        Raises
        ------
        RuntimeError
            If energy calculations fail at any displacement step

        Notes
        -----
        - For n=3N coordinates: 2n² + 1 energy calculations (diagonal reuses E0)
        - Progress information is logged if verbose >= 2
        - The final Hessian is symmetrized to ensure H = H^T

        Examples
        --------
        >>> from ase import Atoms
        >>> atoms = Atoms('H2O', positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        >>> calc = SomeCalculator()  # Your calculator here
        >>> hessian_calc = EnergyBasedHessianCalculator(atoms, calc, delta=0.01)
        >>> hessian = hessian_calc.calculate_energy_hessian()
        >>> print(f"Hessian shape: {hessian.shape}")  # (9, 9) for 3 atoms
        """
        n_atoms = len(self.indices)
        n_coords = 3 * n_atoms
        hessian = np.zeros((n_coords, n_coords))
        # Off-diagonal: 4 * n*(n-1)/2 = 2n² - 2n; diagonal: 2n; plus 1 shared E0 => 2n² + 1.
        expected_evals = 2 * n_coords * n_coords + 1
        scratch = self.atoms.copy()
        scratch.set_constraint()
        scratch.calc = unwrap_symmetry_calculator(self.calculator)
        self._scratch_atoms = scratch
        self._base_positions = np.asarray(self.atoms.positions, dtype=np.float64).copy()
        try:
            self._reference_energy = self._get_reference_energy()

            if n_atoms > ENERGY_FD_MAX_ATOMS:
                logger.warning(
                    "Energy-based Hessian for %s atoms will require ~%.0f energy evaluations. This may be slow.",
                    n_atoms,
                    expected_evals,
                )

            if self.verbose >= 1:
                logger.info(
                    "Calculating energy-based Hessian for %s atoms (%s energy evaluations)",
                    n_atoms,
                    expected_evals,
                )

            # Compute upper triangle (Hessian is symmetric)
            total_elements = n_coords * (n_coords + 1) // 2
            completed = 0

            for i in range(n_coords):
                for j in range(i, n_coords):
                    try:
                        val = self._compute_cross_derivative(i, j)
                        hessian[i, j] = val
                        hessian[j, i] = val
                        completed += 1

                        if self.verbose >= 2 and completed % 10 == 0:
                            logger.debug("Completed %s/%s elements", completed, total_elements)

                    except (
                        RuntimeError,
                        ValueError,
                        OSError,
                        np.linalg.LinAlgError,
                        FloatingPointError,
                    ) as e:
                        coord_i_name = f"atom {self.indices[i // 3]}, coord {i % 3}"
                        coord_j_name = f"atom {self.indices[j // 3]}, coord {j % 3}"
                        msg = (
                            f"Failed to compute Hessian element H[{i},{j}] "
                            f"({coord_i_name} <-> {coord_j_name}): {e}"
                        )
                        raise RuntimeError(msg) from e
        finally:
            self._scratch_atoms = None
            self._base_positions = None

        symmetrized = finalize_assembled_hessian(
            self.atoms,
            hessian,
            calculator=self.calculator,
            indices=self.indices,
        )

        if self.verbose >= 1:
            logger.info("Energy-based Hessian calculation completed")

        return symmetrized

    def _get_reference_energy(self) -> float:
        """Equilibrium energy used for diagonal stencil reuse."""
        if self._scratch_atoms is not None and self._base_positions is not None:
            atoms = self._scratch_atoms
            atoms.positions[:] = self._base_positions
        else:
            atoms = self.atoms.copy()
            atoms.set_constraint()
            atoms.calc = unwrap_symmetry_calculator(self.calculator)
        energy = float(atoms.get_potential_energy())
        if not np.isfinite(energy):
            msg = "Calculator returned non-finite reference energy"
            raise RuntimeError(msg)
        return energy

    def _compute_cross_derivative(self, i: int, j: int) -> float:
        """Compute H_ij via 4-point cross stencil (off-diagonal) or ±δ central stencil (diagonal)."""
        atom_i = self.indices[i // 3]
        coord_i = i % 3
        if i == j:
            energy_p = self._get_energy_displaced(atom_i, coord_i, atom_i, coord_i, +1, 0)
            energy_m = self._get_energy_displaced(atom_i, coord_i, atom_i, coord_i, -1, 0)
            return (energy_p - 2.0 * self._reference_energy + energy_m) / (self.delta * self.delta)

        atom_j = self.indices[j // 3]
        coord_j = j % 3
        denom = 4.0 * self.delta * self.delta
        energy_pp = self._get_energy_displaced(atom_i, coord_i, atom_j, coord_j, +1, +1)
        energy_mm = self._get_energy_displaced(atom_i, coord_i, atom_j, coord_j, -1, -1)
        energy_pm = self._get_energy_displaced(atom_i, coord_i, atom_j, coord_j, +1, -1)
        energy_mp = self._get_energy_displaced(atom_i, coord_i, atom_j, coord_j, -1, +1)
        return (energy_pp - energy_pm - energy_mp + energy_mm) / denom

    def _get_energy_displaced(
        self,
        atom_i: int,
        coord_i: int,
        atom_j: int,
        coord_j: int,
        disp_i: int,
        disp_j: int,
    ) -> float:
        """Energy at ±δ displacements along coordinates i and j."""
        if self._scratch_atoms is not None and self._base_positions is not None:
            atoms_displaced = self._scratch_atoms
            atoms_displaced.positions[:] = self._base_positions
        else:
            atoms_displaced = self.atoms.copy()
            atoms_displaced.set_constraint()
            atoms_displaced.calc = unwrap_symmetry_calculator(self.calculator)
        if disp_i != 0:
            atoms_displaced.positions[atom_i, coord_i] += disp_i * self.delta
        if disp_j != 0:
            atoms_displaced.positions[atom_j, coord_j] += disp_j * self.delta
        energy = float(atoms_displaced.get_potential_energy())
        if not np.isfinite(energy):
            msg = "Calculator returned non-finite energy at displacement"
            raise RuntimeError(msg)
        return energy


__all__ = [
    "EnergyBasedHessianCalculator",
]

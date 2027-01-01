# Analysis, Constraints & Interpolation

## Frequency Analysis

```{eval-rst}
.. automodule:: famex.analysis.frequency
   :members:
```

## Numerical Hessians & Noise Estimation

```{eval-rst}
.. automodule:: famex.analysis.hessian
   :members: HessianCalculator, EnergyBasedHessianCalculator

.. automodule:: famex.analysis.noise_estimation
   :members: RICHARDSON_ORDERS, AdaptiveDeltaResult, estimate_force_noise, search_optimal_delta

.. automodule:: famex.analysis.utils
   :members: validate_hessian, validate_adaptive_delta_params

.. automodule:: famex.utils.hessian_ops
   :members: symmetrize_hessian
```

## Molecular Symmetry

```{eval-rst}
.. automodule:: famex.analysis.symmetry
   :members: MolecularSymmetry, MolecularSymmetryPolicy, resolve_symmetry
```

## Thermochemistry

```{eval-rst}
.. automodule:: famex.analysis.thermodynamics
   :members:
```

## Constraints

```{eval-rst}
.. automodule:: famex.constraints.constraints
   :members: HarmonicBondASEConstraint, HarmonicAngleASEConstraint, parse_constraints, clone_constraint, fixed_atom_indices, free_atom_indices, remap_constraints, apply_holonomic_force_constraints
```

## Path Interpolation

```{eval-rst}
.. automodule:: famex.interpolation.strategies
   :members:
   :exclude-members: idpp_energy_and_forces
```

# Core & Optimizers

## Top-Level Package

```{eval-rst}
.. automodule:: famex
   :no-members:
```

## Explorer

```{eval-rst}
.. automodule:: famex.core.explorer
   :members:
```

## Strategy Base Classes & Config

```{eval-rst}
.. automodule:: famex.core.base_strategy
   :members:

.. automodule:: famex.strategies.local
   :members: LocalOptimizationConfig
```

## Optimizers & Batched Relaxation

```{eval-rst}
.. automodule:: famex.optimizers.hessian_optimizer_base
   :members: HessianOptimizerBase

.. automodule:: famex.optimizers.ase_wrappers
   :members: create_ase_optimizer, VerboseOptimizerWrapper, ProfilerCalculatorWrapper, SymmetryCalculatorWrapper, make_analytical_hessian_function

.. automodule:: famex.optimizers.batched_opt
   :members: BatchedMLIPEvaluator, run_batched_fire, relax_batch_unrestrained
```

## Exceptions

```{eval-rst}
.. automodule:: famex.core.exceptions
   :members:
   :exclude-members: CALCULATION_ERRORS
   :show-inheritance:
```

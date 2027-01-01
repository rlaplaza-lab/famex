# Backends, Potentials & Utilities

## Calculator Registry & Availability

```{eval-rst}
.. automodule:: famex.backends.registry
   :members: CalculatorRegistry, create_calculator, calculator_registry

.. automodule:: famex.backends.availability
   :members: is_backend_available, get_available_backends, get_availability_reason, clear_availability_cache

.. automodule:: famex.backends.cache
   :members: DEFAULT_CALCULATOR_CACHE_SIZE, CalculatorCache, get_or_create_cached_calculator, evict_cached_calculator, clear_all_caches
```

## Potentials

Top-level `famex` lazily exports all concrete potential classes (`UMAPotential`,
`AIMNet2Potential`, `MACEPotential`, `OrbPotential`, `PETPotential`,
`SO3LRPotential`, `TBLitePotential`, `PySCFPotential`, and `MockCalculator`);
prefer `famex.create_calculator()` for backend-agnostic instantiation.

```{eval-rst}
.. automodule:: famex.potentials.base_potential
   :members: BasePotential

.. automodule:: famex.potentials.mock_potential
   :members: MockCalculator
```

## Profiling & Logging

```{eval-rst}
.. automodule:: famex.utils.profiler
   :members: PerformanceProfiler

.. automodule:: famex.utils.logging
   :members: setup_famex_logging, get_famex_logger, print_model_info
```

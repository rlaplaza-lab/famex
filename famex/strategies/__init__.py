"""Strategy implementations for FAMEX.

This module contains all optimization strategies including local optimization,
transition state searches, and path optimization methods.
"""

# Import strategy modules to register them.
import famex.strategies.growing_string  # noqa: F401
import famex.strategies.irc  # noqa: F401
import famex.strategies.minima  # noqa: F401
import famex.strategies.minima_interpolate  # noqa: F401
import famex.strategies.neb  # noqa: F401
import famex.strategies.path_interpolate  # noqa: F401
import famex.strategies.ts  # noqa: F401
import famex.strategies.ts_cineb  # noqa: F401
import famex.strategies.ts_dhs  # noqa: F401
import famex.strategies.ts_interpolate  # noqa: F401

__all__: list[str] = []

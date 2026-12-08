"""Backend availability checking for FAMEX.

This module provides fast, dependency-based backend availability checking
that avoids expensive calculator instantiation while still catching most
compatibility issues. It combines the core availability logic with
convenience functions for logging and user-friendly interfaces.
"""

from __future__ import annotations

from famex.backends.constants import (
    ALL_BACKENDS,
    BACKEND_MACE,
    BACKEND_MOCK,
    BACKEND_PACKAGE_NAMES,
    BACKEND_REQUIREMENTS,
    format_install_command,
)
from famex.backends.dependencies import deps
from famex.backends.mace_compat import (
    E3NN_FAIRCHEM_CONFLICT_PREFIXES,
    MACE_BUILT_E3NN_VERSION,
    get_e3nn_version,
)
from famex.core.exceptions import BackendError
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


def _candidate_backends(include_mock: bool = True) -> list[str]:
    if include_mock:
        return list(ALL_BACKENDS)
    return [b for b in ALL_BACKENDS if b != BACKEND_MOCK]


def _check_e3nn_conflict() -> str | None:
    """Check for e3nn version conflicts between MACE and FairChem.

    Returns
    -------
        Error message if conflict detected, None otherwise

    """
    if not (deps.has(BACKEND_MACE) and deps.has("fairchem")):
        return None

    e3nn_version = get_e3nn_version()
    if e3nn_version == "unknown":
        return None

    if e3nn_version.startswith(E3NN_FAIRCHEM_CONFLICT_PREFIXES):
        return (
            f"e3nn version conflict: MACE requires e3nn=={MACE_BUILT_E3NN_VERSION} but "
            f"e3nn {e3nn_version} is installed (required by FairChem)"
        )

    return None


class BackendAvailabilityChecker:
    """Fast, dependency-based backend availability checker."""

    def __init__(self) -> None:
        """Initialize the availability checker with empty caches."""
        self._cache: dict[str, bool] = {}
        self._conflict_cache: dict[str, str | None] = {}

    def _check_basic_dependencies(self, backend: str) -> bool:
        """Check basic package dependencies for a backend."""
        required = BACKEND_REQUIREMENTS.get(backend, ())
        return all(deps.has(pkg) for pkg in required)

    def _check_import_compatibility(self, backend: str) -> str | None:
        """Check if backend modules can be imported without errors."""
        # Only MACE has a complex import chain worth probing here.
        if backend != BACKEND_MACE:
            return None

        try:
            import mace.calculators  # noqa: F401

            return None
        except Exception as e:
            return f"Import error: {e}"

    def _check_known_conflicts(self, backend: str) -> str | None:
        """Check for known package version conflicts."""
        if backend in self._conflict_cache:
            return self._conflict_cache[backend]

        conflict = None

        if backend == BACKEND_MACE:
            conflict = _check_e3nn_conflict()

        self._conflict_cache[backend] = conflict
        return conflict

    def _unavailable_reason(self, backend: str) -> str | None:
        """Return an unavailability reason, or ``None`` when the backend is usable."""
        if backend == BACKEND_MOCK:
            return None

        if backend not in ALL_BACKENDS:
            return f"Unknown backend: {backend}"

        if not self._check_basic_dependencies(backend):
            required = BACKEND_PACKAGE_NAMES.get(backend, ())
            return f"Missing dependencies: {', '.join(required)}"

        conflict = self._check_known_conflicts(backend)
        if conflict:
            return f"Known conflict: {conflict}"

        import_error = self._check_import_compatibility(backend)
        if import_error:
            return f"Import issue: {import_error}"

        return None

    def is_backend_available(self, backend: str) -> bool:
        """Check if a backend is available using fast dependency and import checks.

        This avoids expensive calculator instantiation while catching most
        compatibility issues through dependency analysis.
        """
        if backend in self._cache:
            return self._cache[backend]

        available = self._unavailable_reason(backend) is None
        self._cache[backend] = available
        return available

    def get_availability_reason(self, backend: str) -> str:
        """Get detailed reason why a backend is or isn't available."""
        if backend == BACKEND_MOCK:
            return "Always available"

        reason = self._unavailable_reason(backend)
        return "Available" if reason is None else reason

    def get_available_backends(self, include_mock: bool = True) -> list[str]:
        """Get list of all available backends."""
        return [b for b in _candidate_backends(include_mock) if self.is_backend_available(b)]

    def clear_cache(self) -> None:
        """Clear the availability cache (useful for testing)."""
        self._cache.clear()
        self._conflict_cache.clear()


# Global instance
_checker = BackendAvailabilityChecker()


# Core convenience functions
def is_backend_available(backend: str) -> bool:
    """Check whether a backend can be used in this environment.

    Parameters
    ----------
    backend : str
        Backend name.

    Returns
    -------
    bool
        ``True`` if its dependencies are installed and importable.

    """
    return _checker.is_backend_available(backend)


def get_availability_reason(backend: str) -> str:
    """Explain why a backend is or isn't available.

    Parameters
    ----------
    backend : str
        Backend name.

    Returns
    -------
    str
        Human-readable reason, such as a missing dependency.

    """
    return _checker.get_availability_reason(backend)


def get_available_backends(include_mock: bool = True) -> list[str]:
    """List the backends that can be used in this environment.

    Parameters
    ----------
    include_mock : bool, default True
        Include the built-in ``mock`` backend.

    Returns
    -------
    list[str]
        Names of the available backends (ML and non-ML).

    """
    return _checker.get_available_backends(include_mock)


def clear_availability_cache() -> None:
    """Clear the availability cache."""
    _checker.clear_cache()
    deps._availability_cache.clear()


def get_backend_error_message(backend: str) -> str:
    """Get a clear error message for why backend is unavailable.

    Parameters
    ----------
    backend : str
        Backend name.

    Returns
    -------
    str
        Human-readable error message with installation instructions.

    """
    reason = get_availability_reason(backend)

    if backend == BACKEND_MOCK:
        return f"Backend '{backend}': {reason}"

    cmd = format_install_command(backend)

    return f"Backend '{backend}' is not available.\nReason: {reason}\nInstall with: {cmd}"


def get_available_backends_with_logging(
    include_mock: bool = True,
    verbose: bool = False,
) -> list[str]:
    """Get list of backends that are actually available in the current environment.

    Parameters
    ----------
    include_mock : bool, default True
        Whether to include the mock backend.
    verbose : bool, default False
        Whether to log availability status for each backend.

    Returns
    -------
    list[str]
        Available backend names.

    """
    available = get_available_backends(include_mock=include_mock)

    if verbose:
        for backend in _candidate_backends(include_mock):
            is_available = backend in available
            if is_available:
                logger.info("  %s", backend)
            else:
                logger.info("  %s (%s)", backend, get_availability_reason(backend))

    return available


def get_available_ml_backends(verbose: bool = False) -> list[str]:
    """Get list of ML backends that are available (excludes mock)."""
    return get_available_backends_with_logging(
        include_mock=False,
        verbose=verbose,
    )


def filter_available_backends(requested_backends: list[str], verbose: bool = False) -> list[str]:
    """Filter a list of requested backends to only include those that are available.

    Parameters
    ----------
    requested_backends : list[str]
        Backend names to check.
    verbose : bool, default False
        Whether to print status messages.

    Returns
    -------
    list[str]
        Available backends from the requested list.

    """
    available = []
    unavailable = []

    for backend in requested_backends:
        if is_backend_available(backend):
            available.append(backend)
        else:
            unavailable.append(backend)

    if verbose and unavailable:
        logger.info("Unavailable backends (skipped): %s", unavailable)

    if verbose and available:
        logger.info("Available backends: %s", available)

    return available


def require_backend(backend: str) -> None:
    """Skip the current test unless a backend is available.

    Call this inside a test. If the backend is unavailable and pytest is
    installed, the test is skipped. If pytest is absent, an ImportError is
    raised instead.

    Parameters
    ----------
    backend : str
        Backend name that the test requires.

    Raises
    ------
    ImportError
        If pytest is not installed and the backend is unavailable.

    """
    try:
        import pytest
    except ImportError:
        # If pytest not available, just check availability
        if not is_backend_available(backend):
            raise BackendError(
                backend,
                get_available_backends(),
                "testing",
            )
        return

    if not is_backend_available(backend):
        pytest.skip(f"Backend '{backend}' is not available in this environment")

"""Shared exception types caught when calculator evaluation fails."""

from __future__ import annotations

CALCULATION_ERRORS = (RuntimeError, AttributeError, TypeError, KeyError, ValueError, OSError)

__all__ = ["CALCULATION_ERRORS"]

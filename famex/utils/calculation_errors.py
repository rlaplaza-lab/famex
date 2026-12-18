"""Shared exception types caught when calculator evaluation fails."""

from __future__ import annotations

import numpy as np

CALCULATION_ERRORS = (RuntimeError, ValueError, OSError, np.linalg.LinAlgError)

__all__ = ["CALCULATION_ERRORS"]

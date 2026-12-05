"""Numerical matching module."""

from __future__ import annotations

import numpy as np


def within_absolute_threshold(
    actual: np.ndarray,
    target: np.ndarray,
    threshold: float,
) -> bool:
    """Check whether each absolute error is below the threshold."""
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")
    actual_array = np.asarray(actual)
    target_array = np.asarray(target)
    if actual_array.shape != target_array.shape:
        return False
    return bool(np.all(np.abs(actual_array - target_array) < threshold))

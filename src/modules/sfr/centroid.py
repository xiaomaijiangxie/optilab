"""
Centroid location of a vector.

Equivalent to MATLAB's centroid.m by Peter Burns.
Returns the centroid (center of mass) of a 1D array.
"""

import numpy as np


def centroid(x: np.ndarray) -> float:
    """
    Compute centroid (center of mass) of a 1D array.

    Args:
        x: 1D input vector.

    Returns:
        Centroid location in units of array index (1-based convention).
        Returns 0 if sum(x) < 1e-4 (avoids division by zero).
    """
    n = np.arange(1, len(x) + 1, dtype=np.float64)
    sumx = np.sum(x)

    if sumx < 1e-4:
        return 0.0
    else:
        return float(np.sum(n * x) / sumx)

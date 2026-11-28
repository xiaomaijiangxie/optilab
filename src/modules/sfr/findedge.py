"""
Fit linear equation to edge centroid data.

Equivalent to MATLAB's findedge.m by Peter Burns.
Fits a line to centroid positions to determine edge angle and offset.
"""

import numpy as np


def findedge(cent: np.ndarray, nlin: int):
    """
    Fit linear equation to edge centroid data.

    Args:
        cent: Array of centroid values (1D, length nlin).
        nlin: Length of cent array (number of rows).

    Returns:
        slope: Slope from polyfit (edge angle parameter).
        intercept: Intercept from polyfit (edge offset).
    """
    index = np.arange(0, nlin, dtype=np.float64)
    coeffs = np.polyfit(index, cent, 1)
    slope = coeffs[0]
    intercept = coeffs[1]
    return slope, intercept

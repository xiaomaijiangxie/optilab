"""
Asymmetric Hamming window function.

Equivalent to MATLAB's ahamming.m by Peter Burns.
Generates a general asymmetric Hamming-type window array.
If mid = (n+1)/2, a symmetric Hamming window is returned.
"""

import numpy as np


def ahamming(n: int, mid: float) -> np.ndarray:
    """
    Generate an asymmetric Hamming window.

    Args:
        n: Length of the window array.
        mid: Midpoint (maximum) of the window function.

    Returns:
        Window array of length n as a column vector (n, 1).
    """
    data = np.zeros((n, 1))
    wid1 = mid - 1
    wid2 = n - mid
    wid = max(wid1, wid2)

    for i in range(1, n + 1):
        arg = i - mid
        data[i - 1, 0] = np.cos(np.pi * arg / wid)

    data = 0.54 + 0.46 * data
    return data

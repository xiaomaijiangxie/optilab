"""
Center-shift a 1D array.

Equivalent to MATLAB's cent.m by Peter Burns.
Shifts array so that a[center] is located at b[round((n+1)/2)].
Used to center a line-spread function array before applying a window.
"""

import numpy as np


def cent(a: np.ndarray, center: float) -> np.ndarray:
    """
    Shift 1D array so that a[center] is at index mid = round((n+1)/2).

    Args:
        a: Input 1D array.
        center: Index (0-based) of the signal center to be shifted.

    Returns:
        Shifted array of same length.
    """
    n = len(a)
    b = np.zeros(n)
    mid = round((n + 1) / 2) - 1  # Convert to 0-based
    center_0based = center

    del_val = round(center_0based - mid)

    if del_val > 0:
        for i in range(n - del_val):
            b[i] = a[i + del_val]
    elif del_val < 0:
        for i in range(-del_val, n):
            b[i] = a[i + del_val]
    else:
        b = a.copy()

    return b

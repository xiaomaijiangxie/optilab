"""
Auto-rotate edge array to vertical orientation.

Equivalent to MATLAB's rotatev2.m by Peter Burns.
Tests whether the dominant edge feature is horizontal or vertical,
and rotates the image so the edge is vertical.
"""

import numpy as np
from .rotate90 import rotate90


def rotatev2(a: np.ndarray):
    """
    Rotate array so that the edge feature is in the vertical orientation.

    Args:
        a: Input image array (H, W) or (H, W, C).

    Returns:
        a_out: Rotated array.
        nlin: Number of rows after rotation.
        npix: Number of columns after rotation.
        rflag: 0 = no rotation, 1 = rotation was performed.
    """
    dims = a.shape
    nlin = dims[0]
    npix_val = dims[1]
    a = a.astype(np.float64)

    # Use green channel (index 1) for edge direction test
    if len(dims) == 3 and dims[2] >= 3:
        mm = 1  # 0-based: channel 1 is green (R=0, G=1, B=2)
    else:
        mm = 0

    nn = 3  # Test area near edges
    if a.ndim == 2:
        testv = abs(np.mean(a[-nn:, :]) - np.mean(a[:nn, :]))
        testh = abs(np.mean(a[:, -nn:]) - np.mean(a[:, :nn]))
    else:
        testv = abs(np.mean(a[-nn:, :, mm]) - np.mean(a[:nn, :, mm]))
        testh = abs(np.mean(a[:, -nn:, mm]) - np.mean(a[:, :nn, mm]))

    rflag = 0
    if testv > testh:
        rflag = 1
        a = rotate90(a)
        temp = nlin
        nlin = npix_val
        npix_val = temp

    return a, nlin, npix_val, rflag

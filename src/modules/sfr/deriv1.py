"""
First derivative via FIR (1xn) filter.

Equivalent to MATLAB's deriv1.m by Peter Burns.
Edge effects are suppressed and vector size is preserved.
Filter is applied along the npix (horizontal) direction.
"""

import numpy as np


def deriv1(a: np.ndarray, nlin: int, npix: int, fil: np.ndarray) -> np.ndarray:
    """
    Compute first derivative via FIR filter convolution.

    Args:
        a: Input array (nlin, npix).
        nlin: Number of rows.
        npix: Number of columns.
        fil: Array of filter coefficients, e.g., np.array([-0.5, 0, 0.5]).

    Returns:
        Output array (nlin, npix), same size as input.
    """
    b = np.zeros((nlin, npix))
    nn = len(fil)

    for i in range(nlin):
        temp = np.convolve(fil, a[i, :])
        end_idx = min(len(temp), npix)
        b[i, nn - 1:npix] = temp[nn - 1:end_idx]
        if nn - 2 >= 0:
            b[i, nn - 2] = b[i, nn - 1]

    return b

"""
90-degree counterclockwise rotations of an image array.

Equivalent to MATLAB's rotate90.m by Peter Burns.
Supports multi-channel (3D) arrays.
"""

import numpy as np


def r90(in_array: np.ndarray) -> np.ndarray:
    """
    Single 90-degree counterclockwise rotation.

    Args:
        in_array: Input array (H, W) or (H, W, C).

    Returns:
        Rotated array (W, H) or (W, H, C).
    """
    if in_array.ndim == 2:
        return np.flipud(in_array.T)
    elif in_array.ndim == 3:
        nlin, npix, nc = in_array.shape
        out = np.zeros((npix, nlin, nc), dtype=in_array.dtype)
        for c in range(nc):
            temp = in_array[:, :, c]
            out[:, :, c] = np.flipud(temp.T)
        return np.squeeze(out)
    else:
        raise ValueError(f"Unsupported array dimensions: {in_array.ndim}")


def rotate90(in_array: np.ndarray, n: int = 1) -> np.ndarray:
    """
    Perform n 90-degree counterclockwise rotations.

    Args:
        in_array: Input array (H, W) or (H, W, C).
        n: Number of 90-degree rotations (default: 1).

    Returns:
        Rotated array.
    """
    out = in_array.copy()
    for _ in range(n):
        out = r90(out)
    return out

"""
Correction for MTF of derivative (difference) FIR filter.

Equivalent to MATLAB's fir2fix.m by Peter Burns.
Computes an MTF correction array for the frequency response
of a finite difference filter used for differentiation.
"""

import numpy as np


def fir2fix(n: int, m: int, clip_max: float = 10.0) -> np.ndarray:
    """
    Compute correction for MTF of derivative (difference) filter.

    Args:
        n: Frequency data length [0 to half-sampling (Nyquist) frequency].
        m: Length of difference filter.
           e.g., 2-point difference m=2, 3-point difference m=3.
        clip_max: Maximum correction value to prevent noise amplification
                  near Nyquist. Default 10.0 (matches MATLAB).

    Returns:
        correct: (n,) array of MTF correction values, limited to [1, clip_max].
    """
    correct = np.ones(n)
    m = m - 1
    scale = 1.0

    for i in range(2, n + 1):
        idx = i - 1
        numerator = np.pi * i * m / (2 * (n + 1))
        denominator = np.sin(np.pi * i * m / (2 * (n + 1)))
        correct[idx] = abs(numerator / denominator)
        correct[idx] = 1 + scale * (correct[idx] - 1)

        if correct[idx] > clip_max:
            correct[idx] = clip_max

    return correct

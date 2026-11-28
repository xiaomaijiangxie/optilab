"""
Find frequency at specified MTF value by interpolation.

Equivalent to MATLAB's mtf_eff.m.
Given frequency and MTF arrays, finds the frequency corresponding
to specified MTF thresholds (e.g., 0.5 for MTF50, 0.3 for MTF30).
"""

import numpy as np


def mtf_eff(freq: np.ndarray, mtf: np.ndarray,
            mtf_val: np.ndarray) -> np.ndarray:
    """
    Find frequencies at specified MTF values via linear interpolation.

    Args:
        freq: 1D array of frequency values.
        mtf: 2D array of MTF values, shape (len(freq), ncol).
        mtf_val: 1D array of MTF threshold values (e.g., [0.5, 0.3]).

    Returns:
        freq_val: 2D array of shape (len(mtf_val), ncol) with interpolated
                  frequency values.
    """
    num = len(mtf_val)
    if mtf.ndim == 1:
        ncol = 1
        mtf = mtf.reshape(-1, 1)
    else:
        ncol = mtf.shape[1]

    freq_val = np.zeros((num, ncol))

    for n in range(num):
        for m in range(ncol):
            indices = np.where(mtf[:, m] < mtf_val[n])[0]
            if len(indices) == 0:
                freq_val[n, m] = freq[-1]
                continue

            n1 = indices[0]
            if n1 == 0:
                freq_val[n, m] = freq[0]
                continue

            n2 = n1 - 1
            f1, f2 = freq[n1], freq[n2]
            y1, y2 = mtf[n1, m], mtf[n2, m]

            if abs(y2 - y1) < 1e-10:
                freq_val[n, m] = f1
            else:
                freq_val[n, m] = f1 + (f2 - f1) * (mtf_val[n] - y1) / (y2 - y1)

    return freq_val

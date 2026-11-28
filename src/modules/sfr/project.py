"""
Oversampled binning projection along edge direction.

Equivalent to MATLAB's project.m by Peter Burns.
Projects image data along the edge direction using binned accumulation,
producing a supersampled edge spread function (ESF).
"""

import numpy as np
import warnings


def project(bb: np.ndarray, loc: float, slope: float, fac: int = 4):
    """
    Project image data along edge direction to produce oversampled ESF.

    Each pixel is assigned to a bin based on its perpendicular distance
    from the fitted edge line. Bin width = 1/fac pixels (4x oversampling).

    Args:
        bb: Input image array (nlin, npix).
        loc: Edge location at first row (from centroid fit).
        slope: Edge slope (from polyfit, x = intercept + slope * y).
        fac: Oversampling (binning) factor, default = 4.

    Returns:
        point: Oversampled edge spread function vector.
        status: 1 = OK, 0 = zero counts encountered during binning.
    """
    nlin, npix = bb.shape
    nn = npix * fac

    slope_orig = slope

    # offset handles negative bin indices that arise from edge position offset
    offset = round(fac * (0.0 - (nlin - 1) * slope_orig))
    del_val = int(abs(offset))
    if offset > 0:
        offset = 0

    # Allocate bin array: row 0 = counts, row 1 = sum of values
    barray = np.zeros((2, nn + del_val + 100), dtype=np.float64)

    # Projection and binning
    for n in range(npix):
        x = float(n)
        for m in range(nlin):
            y = float(m)
            # Perpendicular bin index from the fitted edge line
            ling = int(np.ceil((x - y * slope_orig) * fac)) - offset

            if 0 <= ling < barray.shape[1]:
                barray[0, ling] += 1.0
                barray[1, ling] += float(bb[m, n])

    point = np.zeros(nn)
    start = int(1 + round(0.5 * del_val)) - 1  # Convert MATLAB 1-based to 0-based

    # Check for zero counts and interpolate from neighbors
    status = 1
    nz = 0
    for i in range(start, start + nn):
        if i >= barray.shape[1]:
            break
        if barray[0, i] == 0:
            nz += 1
            status = 0
            if i == 0:
                barray[0, i] = barray[0, i + 1]
            elif i >= barray.shape[1] - 1:
                barray[0, i] = barray[0, i - 1]
            else:
                barray[0, i] = (barray[0, i - 1] + barray[0, i + 1]) / 2.0

    if status == 0:
        warnings.warn(
            f"Zero count(s) found during projection binning ({nz} bins). "
            "Edge angle may be large, or you may need more lines of data."
        )

    # Compute averaged ESF
    for i in range(nn):
        idx = start + i
        if idx < barray.shape[1] and barray[0, idx] > 0:
            point[i] = barray[1, idx] / barray[0, idx]

    return point, status

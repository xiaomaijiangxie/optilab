"""
Spatial Frequency Response (SFR/MTF) computation.

Equivalent to MATLAB's sfr_cal.m by Peter Burns.
Implements the ISO 12233 slanted-edge SFR method.

Algorithm steps:
1. Gamma correction and luminance computation
2. Auto-rotate edge to vertical orientation
3. Edge detection via FIR derivative and sub-pixel centroid (iterative)
4. Row trimming for integer edge crossings
5. Oversampled binning projection along the edge -> ESF
6. Derivative of ESF -> LSF, windowing, FFT -> MTF
7. FIR derivative correction and MTF50/MTF30 computation
"""

import numpy as np
from numpy.fft import fft
import warnings

from ...core.utils import luminance_from_rgb
from .ahamming import ahamming
from .centroid import centroid
from .cent import cent
from .deriv1 import deriv1
from .findedge import findedge
from .fir2fix import fir2fix
from .mtf_eff import mtf_eff
from .project import project
from .rotatev2 import rotatev2


def sfr_cal(
    roi: np.ndarray,
    gamma: float = 0.5,
    weight: tuple = (0.213, 0.715, 0.072),
    nbin: int = 4,
    freqlim: float = 1.0,
    esf_smoothing: int = 0,
    lsf_clip: bool = True,
    lsf_peak_center: bool = True,
    mtf_monotonic: bool = True,
    return_diagnostic: bool = False,
) -> dict:
    """
    Compute SFR/MTF from a single ROI containing a slanted edge.

    Args:
        roi: Input ROI image (H, W) or (H, W, 3), uint8.
        gamma: Gamma correction value (default 0.5).
        weight: RGB to luminance weights (default ITU-R BT.709).
        nbin: Oversampling factor (default 4).
        freqlim: Frequency limit as fraction of Nyquist (default 1.0).
        esf_smoothing: ESF median filter size before LSF derivative.
            0 = off (ISO 12233 standard, default).
            3, 5, 7 = increasing smoothing for noisy images.
        lsf_clip: If True, clip extreme LSF outliers before FFT (default True).
        lsf_peak_center: If True, center LSF by peak (argmax) instead of
            centroid. More robust for noisy edges (default True).
        mtf_monotonic: If True, enforce monotonically decreasing MTF
            (default True).
        return_diagnostic: If True, include intermediate data for visualization.

    Returns:
        dict with keys:
            freq: Frequency array (cycles/pixel).
            mtf: MTF array, shape (len(freq), ncol) for R/G/B/Lum channels.
            esf: Edge spread function array.
            mtf50: MTF50 values per channel (ncol,).
            mtf30: MTF30 values per channel (ncol,).
            edge_angle: Edge angle in degrees.
            edge_contrast: Edge contrast ratio.
            diagnostic: (only if return_diagnostic=True) dict of intermediate data.
    """
    a = roi.astype(np.float64)
    orig_dtype = roi.dtype

    # Determine smax based on dtype
    if orig_dtype == np.uint16:
        smax = 65535.0
    elif orig_dtype == np.uint8:
        smax = 255.0
    else:
        smax = 255.0

    # Normalize, apply gamma, scale back
    a = a / smax
    a = np.power(a, gamma)
    a = a * smax

    nlin, npix = a.shape[0], a.shape[1]

    # Handle color channels: compute luminance and stack as [R, G, B, Lum]
    if a.ndim == 3 and a.shape[2] >= 3:
        ncol = a.shape[2]
        lum = luminance_from_rgb(a[:, :, :3].astype(np.float64), weight)
        cc = np.zeros((nlin, npix, 4), dtype=np.float64)
        cc[:, :, 0] = a[:, :, 0]
        cc[:, :, 1] = a[:, :, 1]
        cc[:, :, 2] = a[:, :, 2]
        cc[:, :, 3] = lum
        a = cc
        ncol = 4
    else:
        if a.ndim == 3:
            a = a[:, :, 0]
        ncol = 1
        a = a.reshape(nlin, npix, 1)

    # Auto-rotate edge to vertical orientation
    a, nlin, npix, rflag = rotatev2(a)

    # Determine edge orientation (light->dark or dark->light)
    fil1 = np.array([0.5, -0.5])
    fil2 = np.array([0.5, 0.0, -0.5])

    tleft = np.sum(np.sum(a[:, 0:5, 0]))
    tright = np.sum(np.sum(a[:, -5:, 0]))

    if tleft > tright:
        fil1 = np.array([-0.5, 0.5])
        fil2 = np.array([-0.5, 0.0, 0.5])

    # Edge contrast check
    test = abs(tleft - tright) / (abs(tleft + tright) + 1e-10)
    edge_contrast = test
    if test < 0.2:
        warnings.warn(
            "Edge contrast is less than 20%, which can lead to "
            "high error in the SFR measurement."
        )

    # Symmetric Hamming window for initial edge detection
    win1 = ahamming(npix, (npix + 1) / 2.0).flatten()

    loc = np.zeros((ncol, nlin))
    fitme_slope = np.zeros(ncol)
    fitme_intercept = np.zeros(ncol)

    for color in range(ncol):
        # Compute gradient via FIR filter
        c = deriv1(a[:, :, color], nlin, npix, fil1)

        # Pass 1: Initial edge detection with symmetric Hamming window
        for n in range(nlin):
            row_data = c[n, :npix].flatten()
            loc[color, n] = centroid(row_data * win1) - 0.5

        # Fit line to edge locations
        slope, intercept = findedge(loc[color, :], nlin)

        # Pass 2: Refine with edge-guided Hamming window
        place = np.zeros(nlin)
        for n in range(nlin):
            place[n] = intercept + slope * n
            win2 = ahamming(npix, place[n]).flatten()
            row_data = c[n, :npix].flatten()
            loc[color, n] = centroid(row_data * win2) - 0.5

        # Pass 3: Final fit
        fitme_slope[color], fitme_intercept[color] = findedge(
            loc[color, :], nlin
        )

    # Use first channel's slope for geometry (row trimming, angle)
    vslope = fitme_slope[0]

    # Trim rows to maintain integer edge crossing
    nlin1 = int(round(np.floor(nlin * abs(vslope)) / abs(vslope)))
    if nlin1 > nlin:
        nlin1 = nlin
    a = a[:nlin1, :, :ncol]

    # Edge angle in degrees
    slope_deg = 180.0 * np.arctan(abs(vslope)) / np.pi
    if slope_deg < 3.5:
        warnings.warn(
            f"Edge angle is {slope_deg:.3f} degrees (< 3.5 deg). "
            "Measurement may have higher error."
        )

    # Frequency scaling factor (slant-edge correction)
    delfac = np.cos(np.arctan(vslope))
    del_val = 1.0 * delfac

    # DFT parameters
    nn = int(np.floor(npix * nbin))
    nn2 = int(np.floor(nn / 2)) + 1
    nn2out = int(round(nn2 * freqlim / 2.0))

    # Frequency axis (cycles/pixel)
    freq = np.zeros(nn)
    for n in range(1, nn + 1):
        freq[n - 1] = nbin * (n - 1) / (del_val * nn)

    # FIR derivative correction
    dcorr = fir2fix(nn2, 3)

    # Symmetric Hamming window for MTF computation
    win_mtf = ahamming(nbin * npix, (nbin * npix + 1) / 2.0).flatten()

    # Initialize output arrays
    mtf = np.zeros((nn, ncol))
    esf = np.zeros((nn, ncol))

    # Per-channel diagnostic storage
    lsf_raw_all = np.zeros((nn, ncol))
    lsf_windowed_all = np.zeros((nn, ncol))

    for color in range(ncol):
        # FIX: pass per-channel slope to project() instead of vslope
        # (Matlab passes fitme(color,1), not always channel 0's slope)
        point, status = project(
            a[:, :, color], loc[color, 0], fitme_slope[color], nbin
        )
        esf[:, color] = point[:nn]

        # Optional ESF smoothing
        if esf_smoothing >= 3:
            from scipy.ndimage import median_filter
            point_smooth = median_filter(point[:nn], size=esf_smoothing)
        else:
            point_smooth = point[:nn]

        # Derivative of ESF -> LSF
        c = deriv1(point_smooth.reshape(1, -1), 1, nn, fil2).flatten()
        lsf_raw_all[:, color] = c.copy()

        # Center the LSF
        if lsf_peak_center:
            mid = float(np.argmax(np.abs(c)))
        else:
            mid = centroid(c)
        c = cent(c, round(mid))

        # LSF outlier clipping
        if lsf_clip:
            abs_c = np.abs(c)
            c_peak = np.max(abs_c)
            c_median = np.median(abs_c)
            c_iqr = np.percentile(abs_c, 75) - np.percentile(abs_c, 25)
            iqr_threshold = c_median + 8.0 * max(c_iqr, 1e-6)
            peak_threshold = c_peak * 0.99
            clip_threshold = max(min(iqr_threshold, peak_threshold), c_peak * 0.5)
            c = np.clip(c, -clip_threshold, clip_threshold)

        # Apply Hamming window
        c = win_mtf * c
        lsf_windowed_all[:, color] = c.copy()

        # FFT, normalize, apply FIR correction
        ft = fft(c, nn)
        dc = np.abs(ft[0])
        if dc > 1e-10:
            mtf_val = np.abs(ft[:nn2]) / dc
        else:
            mtf_val = np.zeros(nn2)
        mtf_val = mtf_val * dcorr

        # Enforce monotonic decreasing MTF
        if mtf_monotonic:
            for k in range(1, len(mtf_val)):
                if mtf_val[k] > mtf_val[k - 1]:
                    mtf_val[k] = mtf_val[k - 1]

        mtf[:nn2, color] = mtf_val

    # Truncate freq/mtf to output range
    freq_out = freq[:nn2out]
    mtf_out = mtf[:nn2out, :]
    esf_out = esf

    # Compute MTF50 and MTF30
    mtf50 = np.zeros(ncol)
    mtf30 = np.zeros(ncol)
    try:
        freq_vals = mtf_eff(freq_out, mtf_out, np.array([0.5, 0.3]))
        mtf50 = freq_vals[0, :]
        mtf30 = freq_vals[1, :]
    except Exception:
        pass

    result = {
        'freq': freq_out,
        'mtf': mtf_out,
        'esf': esf_out,
        'mtf50': mtf50,
        'mtf30': mtf30,
        'edge_angle': slope_deg,
        'edge_contrast': edge_contrast,
    }

    if return_diagnostic:
        result['diagnostic'] = {
            'loc': loc[:, :nlin1],          # per-row centroid positions
            'fitme_slope': fitme_slope,      # per-channel edge slope
            'fitme_intercept': fitme_intercept,
            'vslope': vslope,                # channel-0 slope used for geometry
            'nlin': nlin1,
            'npix': npix,
            'nn': nn,
            'nn2': nn2,
            'nn2out': nn2out,
            'rflag': rflag,                  # rotation flag
            'slope_deg': slope_deg,
            'delfac': delfac,
            'fil1': fil1,
            'fil2': fil2,
            'win_mtf': win_mtf,
            'dcorr': dcorr,
            'lsf_raw': lsf_raw_all,
            'lsf_windowed': lsf_windowed_all,
            'freq_full': freq,               # full frequency axis
            'mtf_full': mtf,                 # full MTF before truncation
        }

    return result

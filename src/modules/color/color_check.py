"""
24-patch ColorChecker color accuracy analysis.

Equivalent to MATLAB's ColorCheck.m.
Computes delta_E, delta_C, saturation, and white balance errors
for a 24-patch Macbeth ColorChecker chart.

Bug fix vs MATLAB/qq_try1: saturation denominator uses a²+b² (correct),
not a²+a² (the original bug).
"""

import numpy as np
from skimage.color import rgb2xyz, xyz2lab

# X-Rite ColorChecker Classic reference Lab values, D50 / 2° observer.
LAB_REFERENCE = np.array([
    [37.986, 13.555, 14.059],   # 1  Dark skin
    [65.711, 18.130, 17.810],   # 2  Light skin
    [49.927, -4.880, -21.925],  # 3  Blue sky
    [43.139, -13.095, 21.905],  # 4  Foliage
    [55.112, 8.844, -25.399],   # 5  Blue flower
    [70.719, -33.397, -0.199],  # 6  Bluish green
    [62.661, 36.067, 57.096],   # 7  Orange
    [40.020, 10.410, -45.964],  # 8  Purplish blue
    [51.124, 48.239, 16.248],   # 9  Moderate red
    [30.325, 22.976, -21.587],  # 10 Purple
    [72.532, -23.709, 57.255],  # 11 Yellow green
    [71.941, 19.363, 67.857],   # 12 Orange yellow
    [28.778, 14.179, -50.297],  # 13 Blue
    [55.261, -38.342, 31.370],  # 14 Green
    [42.101, 53.378, 28.190],   # 15 Red
    [81.733, 4.039, 79.819],    # 16 Yellow
    [51.935, 49.986, -14.574],  # 17 Magenta
    [51.038, -28.631, -28.638], # 18 Cyan
    [96.539, -0.425, 1.186],    # 19 White
    [81.257, -0.638, -0.335],   # 20 Neutral 8
    [66.766, -0.734, -0.504],   # 21 Neutral 6.5
    [50.867, -0.153, -0.270],   # 22 Neutral 5
    [35.656, -0.421, -1.231],   # 23 Neutral 3.5
    [20.461, -0.079, -0.973],   # 24 Black
])

PATCH_NAMES = [
    "Dark Skin", "Light Skin", "Blue Sky", "Foliage",
    "Blue Flower", "Bluish Green", "Orange", "Purplish Blue",
    "Moderate Red", "Purple", "Yellow Green", "Orange Yellow",
    "Blue", "Green", "Red", "Yellow",
    "Magenta", "Cyan", "White", "Neutral 8",
    "Neutral 6.5", "Neutral 5", "Neutral 3.5", "Black",
]


def _rgb_to_lab(rgb_255):
    """
    Convert RGB values [0,255] to CIE Lab.

    Decode sRGB to XYZ D65, adapt with Bradford to D50, then convert
    to Lab D50 so that the measured values match the reference white.

    Args:
        rgb_255: Array-like of shape (..., 3), values in [0, 255].

    Returns:
        Lab array of same shape.
    """
    rgb = np.asarray(rgb_255, dtype=np.float64)
    orig_shape = rgb.shape

    if rgb.ndim == 1:
        rgb = rgb.reshape(1, 1, 3)
    elif rgb.ndim == 2:
        rgb = rgb.reshape(-1, 1, 3)

    rgb_norm = np.clip(rgb / 255.0, 0.0, 1.0)
    xyz_d65 = rgb2xyz(rgb_norm)
    bradford_d65_to_d50 = np.array([
        [1.0478112, 0.0228866, -0.0501270],
        [0.0295424, 0.9904844, -0.0170491],
        [-0.0092345, 0.0150436, 0.7521316],
    ])
    xyz_d50 = xyz_d65 @ bradford_d65_to_d50.T
    lab = xyz2lab(xyz_d50, illuminant='D50', observer='2')

    return lab.reshape(orig_shape)


def color_check(patches, return_diagnostic=False):
    """
    Perform color accuracy analysis on 24 ColorChecker patches.

    Args:
        patches: List of 24 image patches (each is H_i x W_i x 3 RGB uint8).
        return_diagnostic: If True, include extra intermediate data.

    Returns:
        dict with metrics and optional diagnostic data.
    """
    if len(patches) != 24:
        raise ValueError(f"Expected 24 patches, got {len(patches)}")

    # Compute mean RGB for each patch
    mean_rgb = np.zeros((24, 3), dtype=np.float64)
    for i, patch in enumerate(patches):
        if patch.ndim == 3:
            mean_rgb[i, 0] = np.mean(patch[:, :, 0])
            mean_rgb[i, 1] = np.mean(patch[:, :, 1])
            mean_rgb[i, 2] = np.mean(patch[:, :, 2])
        else:
            mean_rgb[i, 0] = np.mean(patch)
            mean_rgb[i, 1] = np.mean(patch)
            mean_rgb[i, 2] = np.mean(patch)

    # Convert to CIE Lab
    lab_measured = np.zeros((24, 3))
    for i in range(24):
        lab_measured[i] = _rgb_to_lab(mean_rgb[i])

    # Compute per-patch metrics
    delta_l = np.zeros(24)
    delta_a = np.zeros(24)
    delta_b = np.zeros(24)
    delta_e = np.zeros(24)
    delta_c = np.zeros(24)
    saturation = np.zeros(24)

    for i in range(24):
        delta_l[i] = abs(lab_measured[i, 0] - LAB_REFERENCE[i, 0])
        delta_a[i] = abs(lab_measured[i, 1] - LAB_REFERENCE[i, 1])
        delta_b[i] = abs(lab_measured[i, 2] - LAB_REFERENCE[i, 2])
        delta_e[i] = np.sqrt(delta_l[i]**2 + delta_a[i]**2 + delta_b[i]**2)
        # C*ab is the distance from the neutral axis, not the distance
        # between the two a*b* points (which also includes hue difference).
        chroma_meas = np.hypot(lab_measured[i, 1], lab_measured[i, 2])
        chroma_ref = np.hypot(LAB_REFERENCE[i, 1], LAB_REFERENCE[i, 2])
        delta_c[i] = abs(chroma_meas - chroma_ref)

        # Saturation ratio (FIXED: denominator uses a²+b², not a²+a²)
        if chroma_ref > 0.5:
            saturation[i] = chroma_meas / chroma_ref
        else:
            saturation[i] = 0.0  # Near-achromatic, saturation undefined

    # Summary statistics
    delta_e_mean = np.mean(delta_e)
    delta_e_max = np.max(delta_e)
    delta_c_mean = np.mean(delta_c)
    delta_c_max = np.max(delta_c)
    delta_l_mean = np.mean(delta_l)
    delta_a_mean = np.mean(delta_a)
    delta_b_mean = np.mean(delta_b)
    saturation_mean = np.mean(saturation[:18])  # Only color patches (1-18)

    # White balance analysis for gray patches (19-24)
    white_balance_errors = np.zeros(6)
    dominant_channel = np.zeros(6, dtype=int)
    for i in range(6):
        idx = 18 + i
        rgb_vals = mean_rgb[idx]
        white_balance_errors[i] = np.max(rgb_vals) - np.min(rgb_vals)
        dominant_channel[i] = np.argmax(rgb_vals)  # 0=R, 1=G, 2=B

    result = {
        'delta_e_mean': float(delta_e_mean),
        'delta_e_max': float(delta_e_max),
        'delta_c_mean': float(delta_c_mean),
        'delta_c_max': float(delta_c_max),
        'delta_l_mean': float(delta_l_mean),
        'delta_a_mean': float(delta_a_mean),
        'delta_b_mean': float(delta_b_mean),
        'saturation_mean': float(saturation_mean),
        'delta_l': delta_l,
        'delta_a': delta_a,
        'delta_b': delta_b,
        'delta_e': delta_e,
        'delta_c': delta_c,
        'saturation': saturation,
        'lab_measured': lab_measured,
        'mean_rgb': mean_rgb,
        'white_balance_errors': white_balance_errors,
        'dominant_channel': dominant_channel,
    }

    if return_diagnostic:
        result['diagnostic'] = {
            'lab_reference': LAB_REFERENCE,
            'patch_names': PATCH_NAMES,
            'hue_diffs': None,  # Filled by caller if using color_detector
        }

    return result

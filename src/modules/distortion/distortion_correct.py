"""
Distortion correction module.

Equivalent to MATLAB's distortion_correct.m.
Corrects radial lens distortion using the estimated k1 parameter.
"""

import numpy as np
from scipy.ndimage import map_coordinates


def invert_distortion_poly(inverse_coeffs: np.ndarray) -> np.ndarray:
    """
    Invert the distortion polynomial numerically.

    Equivalent to MATLAB's invert_distortion_poly.m (Imatest, GPL v3).

    Args:
        inverse_coeffs: Polynomial coefficients for r_u = P(r_d),
                       e.g. [k1, 0, 1, 0] for r_u = r_d + k1*r_d^3.

    Returns:
        forward_coeffs: 5th-order polynomial coefficients for r_d = f(r_u).
    """
    r_distorted = np.linspace(0, 1, 10)
    r_undistorted = np.polyval(inverse_coeffs, r_distorted)
    forward_coeffs = np.polyfit(r_undistorted, r_distorted, 5)
    return forward_coeffs


def distortion_correct(k1: float, img: np.ndarray) -> np.ndarray:
    """
    Correct radial distortion in an image.

    Uses the inverse polynomial method from Imatest:
    r_u = r_d + k1*r_d^3 is inverted numerically to get r_d = f(r_u),
    then pixels are resampled.

    Args:
        k1: Radial distortion coefficient.
        img: Distorted input image (H, W) or (H, W, 3), uint8 or float.

    Returns:
        img_u: Corrected image, same dtype as input.
    """
    if abs(k1) < 1e-10:
        return img.copy()

    inverse_coeffs = np.array([k1, 0, 1, 0])  # r_u = k1*r_d^3 + 0*r_d^2 + 1*r_d + 0
    forward_coeffs = invert_distortion_poly(inverse_coeffs)

    img_float = img.astype(np.float64)
    height, width = img_float.shape[:2]
    channels = img_float.shape[2] if img_float.ndim == 3 else 1

    # Meshgrid of pixel coordinates relative to center
    xs = np.arange(1, width + 1) - (width + 1) / 2.0
    ys = np.arange(1, height + 1) - (height + 1) / 2.0
    X, Y = np.meshgrid(xs, ys)

    # Convert to polar
    RHO_d = np.sqrt(X ** 2 + Y ** 2)
    THETA = np.arctan2(Y, X)

    # Normalize
    norm_factor = RHO_d[0, 0] if RHO_d[0, 0] > 1e-12 else 1.0
    scale_factor = np.polyval(inverse_coeffs, 1.0)
    RHO_d_norm = RHO_d / norm_factor * scale_factor

    # Apply forward (undistorted → distorted mapping)
    RHO_u = np.polyval(forward_coeffs, RHO_d_norm)

    # Convert back to Cartesian
    X_d = RHO_u * norm_factor * np.cos(THETA)
    Y_d = RHO_u * norm_factor * np.sin(THETA)

    # Convert to pixel coordinates for map_coordinates
    row_coords = Y_d + (height + 1) / 2.0 - 1
    col_coords = X_d + (width + 1) / 2.0 - 1

    # Resample each channel
    coords = np.array([row_coords, col_coords])
    if img_float.ndim == 3:
        img_u = np.zeros_like(img_float)
        for c in range(channels):
            img_u[:, :, c] = map_coordinates(
                img_float[:, :, c], coords, order=1, mode='constant', cval=0.0
            )
    else:
        img_u = map_coordinates(
            img_float, coords, order=1, mode='constant', cval=0.0
        )

    # Restore dtype
    if img.dtype == np.uint8:
        img_u = np.clip(img_u, 0, 255).astype(np.uint8)
    else:
        img_u = img_u.astype(img.dtype)

    return img_u

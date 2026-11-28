"""
Utility functions for image processing.

Provides gamma correction and luminance computation used across modules.
"""

import numpy as np


def gamma_adjust(img: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """
    Apply gamma correction to an image.

    Equivalent to MATLAB's imadjust(I, [], [], gamma).

    Args:
        img: Input image (uint8, uint16, or float in [0, 1]).
        gamma: Gamma correction value.

    Returns:
        Gamma-corrected image, same dtype as input.
    """
    if img.dtype == np.uint8:
        normalized = img.astype(np.float32) / 255.0
        corrected = np.power(normalized, gamma)
        return (corrected * 255).astype(np.uint8)
    elif img.dtype == np.uint16:
        normalized = img.astype(np.float32) / 65535.0
        corrected = np.power(normalized, gamma)
        return (corrected * 65535).astype(np.uint16)
    else:
        return np.power(img, gamma).astype(img.dtype)


def luminance_from_rgb(
    img: np.ndarray,
    weights: tuple = (0.213, 0.715, 0.072),
) -> np.ndarray:
    """
    Compute luminance from RGB image using specified weights.

    Default weights are ITU-R BT.709 (0.213, 0.715, 0.072).
    Note: MATLAB sfr_cal uses BT.601 (0.299, 0.587, 0.114) by default
    but the Python port standardized on BT.709.

    Args:
        img: RGB image array (H, W, 3).
        weights: Tuple of (R, G, B) weights.

    Returns:
        Luminance array (H, W), float64.
    """
    return (
        weights[0] * img[:, :, 0].astype(np.float64)
        + weights[1] * img[:, :, 1].astype(np.float64)
        + weights[2] * img[:, :, 2].astype(np.float64)
    )


def imadjust_image(
    img: np.ndarray,
    gamma: float = 0.5,
    smax: float = 255.0,
) -> np.ndarray:
    """
    Full equivalent of MATLAB imadjust(I, [], [], gamma).

    Normalizes by smax, applies gamma, scales back.
    Used in sfr_cal for the initial gamma linearization step.

    Args:
        img: Input image array.
        gamma: Gamma value.
        smax: Maximum pixel value (255 for uint8, 65535 for uint16).

    Returns:
        Adjusted image as float64 array.
    """
    img_norm = img.astype(np.float64) / smax
    img_gamma = np.power(img_norm, gamma)
    return img_gamma * smax

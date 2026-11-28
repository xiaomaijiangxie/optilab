"""
Image I/O utilities.

Supports reading/writing common image formats (jpg, png, bmp, tif, dcm).
Uses cv2.imdecode/imencode to handle non-ASCII (Chinese) file paths.
All images are returned as RGB numpy arrays (H, W, 3) uint8.
"""

import os
import numpy as np
import cv2


def read_image(filepath: str, grayscale: bool = False) -> np.ndarray:
    """
    Read an image file. Supports jpg, png, bmp, tif, dcm.

    Args:
        filepath: Path to the image file.
        grayscale: If True, return single-channel grayscale.

    Returns:
        Image as numpy array (H, W, 3) in RGB order, or (H, W) for grayscale.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If format is unsupported or read fails.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Image file not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()

    # DICOM support
    if ext in ('.dcm', '.dicom'):
        try:
            import pydicom
            ds = pydicom.dcmread(filepath)
            img = ds.pixel_array.astype(np.float32)
            if img.max() > 255:
                img = (img / img.max() * 255).astype(np.uint8)
            if grayscale:
                return img
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        except ImportError:
            raise ImportError(
                "pydicom is required to read DICOM files. "
                "Install with: pip install pydicom"
            )

    # Standard formats via OpenCV (imdecode handles non-ASCII paths)
    img = cv2.imdecode(
        np.fromfile(filepath, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    if img is None:
        raise ValueError(f"Failed to read image: {filepath}")
    if img.ndim == 3 and img.shape[2] == 4:
        opaque = 65535 if img.dtype == np.uint16 else 255
        if np.any(img[:, :, 3] != opaque):
            raise ValueError('测量图像包含透明像素，请先按已知背景合成并保存为不透明图像。')
        img = img[:, :, :3]

    # Handle different bit depths
    if img.dtype == np.uint16:
        img = (img.astype(np.float32) / 65535 * 255).astype(np.uint8)

    # Handle single-channel
    if len(img.shape) == 2:
        if grayscale:
            return img
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # OpenCV loads as BGR -> convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if grayscale:
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return img_rgb


def save_image(filepath: str, img: np.ndarray) -> None:
    """
    Save an image to disk.

    Args:
        filepath: Output path (extension determines format).
        img: Image array (RGB or grayscale).
    """
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img

    ext = os.path.splitext(filepath)[1]
    success, buf = cv2.imencode(ext, img_bgr)
    if not success:
        raise RuntimeError(f"Failed to encode image for: {filepath}")
    buf.tofile(filepath)

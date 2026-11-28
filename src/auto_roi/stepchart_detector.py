"""Step chart auto-ROI detection."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image.copy()


def _find_strip_y_ranges(
    gray: np.ndarray,
    min_strip_height: int = 100,
    top_border_skip: int = 30,
    bot_border_skip: int = 30,
) -> list[tuple[int, int]]:
    """Find the two horizontal gray-scale strips."""
    h, _ = gray.shape
    row_std = gray.std(axis=1).astype(np.float64)
    row_std_s = uniform_filter1d(row_std, size=31, mode="nearest")

    thr = float(np.median(row_std_s) * 0.6)
    in_strip = row_std_s > thr
    in_strip[:top_border_skip] = False
    in_strip[h - bot_border_skip:] = False

    d = np.diff(in_strip.astype(np.int32))
    starts = np.where(d == 1)[0] + 1
    ends = np.where(d == -1)[0] + 1
    if in_strip[0]:
        starts = np.concatenate([[0], starts])
    if in_strip[-1]:
        ends = np.concatenate([ends, [len(in_strip)]])

    runs = [(int(a), int(b)) for a, b in zip(starts, ends) if (b - a) >= min_strip_height]
    runs.sort(key=lambda r: r[1] - r[0], reverse=True)
    runs = runs[:2]
    runs.sort(key=lambda r: r[0])

    refined: list[tuple[int, int]] = []
    for a, b in runs:
        a2 = a + 8
        b2 = b - 8
        if b2 - a2 >= min_strip_height // 2:
            refined.append((a2, b2))
    return refined


def _find_strip_x_range(col_smooth: np.ndarray, width: int, grad_frac: float = 0.15) -> tuple[int, int]:
    """Find the useful x-range inside one strip, trimming side artifacts."""
    grad = np.abs(np.diff(col_smooth))
    edge_guard = max(10, width // 50)
    if len(grad) > 2 * edge_guard:
        grad = grad.copy()
        grad[:edge_guard] = 0
        grad[-edge_guard:] = 0

    gmax = float(grad.max()) + 1e-6
    thr = grad_frac * gmax

    big = np.where(grad > thr)[0]
    if len(big) == 0:
        return 0, width - 1

    left = int(big[0])
    for i in range(1, len(big)):
        if big[i] - big[i - 1] <= 2:
            left = int(big[i])
        else:
            break

    right = int(big[-1])
    for i in range(len(big) - 2, -1, -1):
        if big[i + 1] - big[i] <= 2:
            right = int(big[i])
        else:
            break

    return left, right


def _detect_step_boundaries(
    strip_img: np.ndarray,
    num_steps: int = 11,
    smooth_kernel: int = 31,
    edge_inset: int = 10,
    snap_window: int = 50,
) -> tuple[np.ndarray, str, np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect N+1 vertical boundaries inside one strip.

    Strategy:
    1. Smooth column mean profile.
    2. Trim left/right border artifacts.
    3. Equal-split the remaining range.
    4. Snap each interior boundary to a strong nearby gradient peak.
    """
    gray = _to_gray(strip_img)
    _, width = gray.shape

    col_mean = gray.mean(axis=0).astype(np.float64)
    kernel = max(3, smooth_kernel | 1)
    col_smooth = uniform_filter1d(col_mean, size=kernel, mode="nearest")

    inner_l, inner_r = _find_strip_x_range(col_smooth, width, grad_frac=0.15)
    inner_l = max(int(inner_l), edge_inset)
    inner_r = min(int(inner_r), width - edge_inset - 1)
    if inner_r <= inner_l:
        inner_l, inner_r = edge_inset, max(edge_inset + 1, width - edge_inset - 1)

    candidates = np.linspace(inner_l, inner_r, num_steps + 1).astype(np.int32)
    grad = np.abs(np.diff(col_smooth))
    global_max = float(grad.max()) + 1e-6

    boundaries = candidates.copy()
    for i in range(1, len(candidates) - 1):
        center = int(candidates[i])
        lo = max(0, center - snap_window)
        hi = min(len(grad) - 1, center + snap_window)
        if hi <= lo:
            continue

        local = grad[lo:hi + 1]
        peak_local = int(np.argmax(local))
        peak_x = lo + peak_local
        local_max = float(local.max()) + 1e-6
        if local[peak_local] >= 0.30 * local_max and local[peak_local] >= 0.10 * global_max:
            boundaries[i] = peak_x

    for i in range(1, len(boundaries) - 1):
        if boundaries[i] <= boundaries[i - 1] or boundaries[i] >= boundaries[i + 1]:
            boundaries[i] = candidates[i]

    return boundaries.astype(np.int32), "equal_split+gradient_snap", col_mean, col_smooth, grad


def _extract_patches(
    strip_img: np.ndarray,
    boundaries: np.ndarray,
    inner_margin_frac: float = 0.05,
) -> list[np.ndarray]:
    """Slice one strip into patches using boundary positions."""
    patches: list[np.ndarray] = []
    for i in range(len(boundaries) - 1):
        x1 = int(boundaries[i])
        x2 = int(boundaries[i + 1])
        width = x2 - x1
        margin = int(width * inner_margin_frac)
        x1m = x1 + margin
        x2m = x2 - margin
        if x2m > x1m:
            patch = strip_img[:, x1m:x2m]
        else:
            patch = strip_img[:, x1:x2]
        patches.append(patch)
    return patches


def locate_stepchart(
    image: np.ndarray,
    num_steps: int = 11,
    smooth_kernel: int = 31,
    return_diagnostic: bool = False,
) -> dict:
    """Locate the two step-chart strips and their patches."""
    gray = _to_gray(image)
    h, _ = gray.shape

    y_ranges = _find_strip_y_ranges(gray)
    if len(y_ranges) < 2:
        y_ranges = [
            (int(h * 0.10), int(h * 0.45)),
            (int(h * 0.55), int(h * 0.90)),
        ]

    strips = []
    for y1, y2 in y_ranges[:2]:
        strip_img = image[y1:y2]
        boundaries, method, col_mean, col_smooth, col_grad = _detect_step_boundaries(
            strip_img,
            num_steps=num_steps,
            smooth_kernel=smooth_kernel,
        )
        patches = _extract_patches(strip_img, boundaries)

        strip = {
            "y_range": (int(y1), int(y2)),
            "boundaries": boundaries.tolist(),
            "patches": patches,
            "method": method,
        }
        if return_diagnostic:
            strip.update({
                "col_mean": col_mean,
                "col_smooth": col_smooth,
                "col_grad": col_grad,
            })
        else:
            strip.update({
                "col_mean": col_mean,
                "col_smooth": col_smooth,
                "col_grad": col_grad,
            })
        strips.append(strip)

    return {
        "strips": strips,
        "top_strip": strips[0],
        "bot_strip": strips[1],
    }

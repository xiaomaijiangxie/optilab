"""
Auto-ROI: Automatic slanted edge detection for SFR/MTF.

v5 multi-scale tile scanning with:
- Scale-adaptive tile sizes
- Gradient direction ratio checking (corner rejection)
- Quadrant corner rejection
- Multi-segment texture filtering
- SNR quality check
- Distance-from-center scoring
- v3 fallback detector for difficult images
"""

import numpy as np
import cv2


def _hamming(n, mid):
    """Asymmetric Hamming window for centroid weighting."""
    data = np.zeros(n)
    wid = max(mid - 1, n - mid)
    for i in range(1, n + 1):
        data[i - 1] = np.cos(np.pi * (i - mid) / wid)
    return 0.54 + 0.46 * data


def _to_grayscale(image):
    """Convert image to float64 grayscale."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
    return image.astype(np.float64)


def _measure_angle(tile, is_vert_edge):
    """
    Measure edge angle using centroid-based line fitting.

    Returns:
        (angle, r2, contrast) or (None, 0, 0) if not a valid edge.
    """
    t = tile if is_vert_edge else tile.T
    nlin, npix = t.shape
    q = max(1, npix // 8)

    tleft = np.sum(t[:, :q])
    tright = np.sum(t[:, -q:])
    contrast = abs(tleft - tright) / (abs(tleft + tright) + 1e-10)
    if contrast < 0.06:
        return None, 0, 0

    fil = np.array([0.5, -0.5]) if tleft <= tright else np.array([-0.5, 0.5])
    win = _hamming(npix, (npix + 1) / 2.0)

    centroids = np.zeros(nlin)
    for row in range(nlin):
        grad = np.convolve(fil, t[row, :npix])[:npix]
        gw = grad * win
        s = np.sum(gw)
        if s > 1e-6:
            centroids[row] = np.sum(np.arange(1, npix + 1) * gw) / s - 0.5
        else:
            centroids[row] = npix / 2

    x = np.arange(nlin, dtype=np.float64)
    try:
        coeffs = np.polyfit(x, centroids, 1)
    except Exception:
        return None, 0, 0

    slope = coeffs[0]
    pred = slope * x + coeffs[1]
    ss_res = np.sum((centroids - pred) ** 2)
    ss_tot = np.sum((centroids - np.mean(centroids)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-10)
    angle = abs(np.arctan(slope)) * 180 / np.pi
    return angle, r2, contrast


def _check_edge_quality_along_line(gray, region_y, region_x, region_h, region_w,
                                    slope, intercept, is_vert):
    """
    Check edge quality at a small patch centered on the fitted edge line.

    Evaluates whether the edge at a given position along the line is still
    "clean" (no corners, intersections, or texture). Used by _refine_roi to
    find the clean extent of an edge.

    Args:
        gray: Full grayscale image (float64).
        region_y, region_x: Top-left of the region to check.
        region_h, region_w: Size of the region.
        slope, intercept: Fitted edge line parameters (row -> col position).
        is_vert: True if edge is roughly vertical.

    Returns:
        True if the edge at this position appears clean.
    """
    h, w = gray.shape
    ry = max(0, int(region_y))
    rx = max(0, int(region_x))
    ry2 = min(h, int(region_y + region_h))
    rx2 = min(w, int(region_x + region_w))
    if ry2 - ry < 10 or rx2 - rx < 10:
        return False

    patch = gray[ry:ry2, rx:rx2]
    ph, pw = patch.shape

    # Check contrast: edge should still have significant brightness difference
    q = max(1, pw // 8)
    if is_vert:
        left_mean = np.mean(patch[:, :q])
        right_mean = np.mean(patch[:, -q:])
        contrast = abs(left_mean - right_mean) / (left_mean + right_mean + 1e-10)
    else:
        top_mean = np.mean(patch[:q, :])
        bot_mean = np.mean(patch[-q:, :])
        contrast = abs(top_mean - bot_mean) / (top_mean + bot_mean + 1e-10)

    if contrast < 0.08:
        return False

    # Check quadrant uniformity (same logic as the main detector)
    half_h, half_w = ph // 2, pw // 2
    if half_h < 3 or half_w < 3:
        return True  # Too small to judge, assume OK

    tl = np.mean(patch[:half_h, :half_w])
    bl = np.mean(patch[half_h:, :half_w])
    tr = np.mean(patch[:half_h, half_w:])
    br = np.mean(patch[half_h:, half_w:])

    if is_vert:
        left_diff = abs(tl - bl) / (tl + bl + 1e-10)
        right_diff = abs(tr - br) / (tr + br + 1e-10)
        if left_diff > 0.15 or right_diff > 0.15:
            return False
    else:
        top_diff = abs(tl - tr) / (tl + tr + 1e-10)
        bot_diff = abs(bl - br) / (bl + br + 1e-10)
        if top_diff > 0.15 or bot_diff > 0.15:
            return False

    return True


def _refine_roi(gray, candidate, tile_roi):
    """
    Refine ROI position by detecting the clean extent of the edge.

    After a candidate tile is found, this function expands the search along
    the edge direction to find where the edge starts and ends cleanly (no
    corners or intersections). The ROI center is then shifted to the middle
    of the clean segment.

    Algorithm:
    1. Extract a 2.5x expanded region around the tile center
    2. Fit the edge line (centroid per row + linear fit) in the expanded region
    3. Walk along the edge from the tile center, checking quality at each step
    4. Find the clean upper and lower bounds
    5. Shift the ROI center to the midpoint of the clean segment

    Args:
        gray: Full grayscale image (float64).
        candidate: Dict with 'tx', 'ty', 'tile', 'angle', 'is_vert'.
        tile_roi: The initial ROI (x1, y1, x2, y2) from the tile.

    Returns:
        Refined (x1, y1, x2, y2) bounding box.
    """
    tx, ty = candidate['tx'], candidate['ty']
    tile = candidate['tile']
    is_vert = candidate['is_vert']
    h, w = gray.shape

    # Expanded region: 2.5x tile size centered on tile center
    expand = int(tile * 1.25)
    cx_tile = tx + tile // 2
    cy_tile = ty + tile // 2

    if is_vert:
        # Edge runs vertically — expand along rows (vertical)
        ry1 = max(0, cy_tile - expand)
        ry2 = min(h, cy_tile + expand)
        rx1 = max(0, cx_tile - tile)
        rx2 = min(w, cx_tile + tile)
    else:
        # Edge runs horizontally — expand along columns (horizontal)
        ry1 = max(0, cy_tile - tile)
        ry2 = min(h, cy_tile + tile)
        rx1 = max(0, cx_tile - expand)
        rx2 = min(w, cx_tile + expand)

    region = gray[ry1:ry2, rx1:rx2]
    reg_h, reg_w = region.shape
    if reg_h < 20 or reg_w < 20:
        return tile_roi  # Region too small, keep original

    # If horizontal edge, transpose so we always work with vertical edges
    if not is_vert:
        region = region.T
        reg_h, reg_w = reg_w, reg_h

    # Fit edge line in the expanded region (same centroid method as _measure_angle)
    q = max(1, reg_w // 8)
    tleft = np.sum(region[:, :q])
    tright = np.sum(region[:, -q:])
    if abs(tleft + tright) < 1e-10:
        return tile_roi

    fil = np.array([0.5, -0.5]) if tleft <= tright else np.array([-0.5, 0.5])
    win = _hamming(reg_w, (reg_w + 1) / 2.0)

    centroids = np.zeros(reg_h)
    for row in range(reg_h):
        grad = np.convolve(fil, region[row, :reg_w])[:reg_w]
        gw = grad * win
        s = np.sum(gw)
        if s > 1e-6:
            centroids[row] = np.sum(np.arange(1, reg_w + 1) * gw) / s - 0.5
        else:
            centroids[row] = reg_w / 2

    # Fit line to centroids
    x = np.arange(reg_h, dtype=np.float64)
    try:
        coeffs = np.polyfit(x, centroids, 1)
    except Exception:
        return tile_roi
    slope, intercept = coeffs

    # Tile center in region coordinates
    if is_vert:
        center_row = cy_tile - ry1
    else:
        center_row = cx_tile - rx1

    center_row = int(np.clip(center_row, 0, reg_h - 1))

    # Walk along the edge from center, checking quality
    # Step size: check every tile//4 rows
    step = max(tile // 4, 8)
    check_half = max(tile // 3, 16)  # Size of quality-check patch along edge
    check_w = max(tile // 3, 16)     # Size perpendicular to edge

    # Find upper bound (walk towards row 0)
    upper_bound = center_row
    for offset in range(step, reg_h, step):
        test_row = center_row - offset
        if test_row < 0:
            upper_bound = 0
            break

        # Compute the edge column at this row
        edge_col = int(slope * test_row + intercept)
        edge_col = int(np.clip(edge_col, 0, reg_w - 1))

        # Map back to image coordinates for quality check
        if is_vert:
            img_y = ry1 + test_row - check_half // 2
            img_x = rx1 + edge_col - check_w // 2
            ok = _check_edge_quality_along_line(
                gray, img_y, img_x, check_half, check_w,
                slope, intercept, is_vert
            )
        else:
            img_x = rx1 + test_row - check_half // 2
            img_y = ry1 + edge_col - check_w // 2
            ok = _check_edge_quality_along_line(
                gray, img_y, img_x, check_w, check_half,
                slope, intercept, is_vert
            )

        if ok:
            upper_bound = test_row
        else:
            break
    else:
        upper_bound = 0

    # Find lower bound (walk towards last row)
    lower_bound = center_row
    for offset in range(step, reg_h, step):
        test_row = center_row + offset
        if test_row >= reg_h:
            lower_bound = reg_h - 1
            break

        edge_col = int(slope * test_row + intercept)
        edge_col = int(np.clip(edge_col, 0, reg_w - 1))

        if is_vert:
            img_y = ry1 + test_row - check_half // 2
            img_x = rx1 + edge_col - check_w // 2
            ok = _check_edge_quality_along_line(
                gray, img_y, img_x, check_half, check_w,
                slope, intercept, is_vert
            )
        else:
            img_x = rx1 + test_row - check_half // 2
            img_y = ry1 + edge_col - check_w // 2
            ok = _check_edge_quality_along_line(
                gray, img_y, img_x, check_w, check_half,
                slope, intercept, is_vert
            )

        if ok:
            lower_bound = test_row
        else:
            break
    else:
        lower_bound = reg_h - 1

    # Clean segment midpoint (in region coords)
    clean_mid_row = (upper_bound + lower_bound) // 2

    # Map back to image coordinates
    if is_vert:
        new_cy = ry1 + clean_mid_row
        new_cx = cx_tile  # Don't shift horizontally
    else:
        new_cx = rx1 + clean_mid_row
        new_cy = cy_tile

    # Reconstruct ROI with same size as original, centered on new position
    roi_w = tile_roi[2] - tile_roi[0]
    roi_h = tile_roi[3] - tile_roi[1]

    new_x1 = int(np.clip(new_cx - roi_w // 2, 0, w - roi_w))
    new_y1 = int(np.clip(new_cy - roi_h // 2, 0, h - roi_h))
    new_x2 = new_x1 + roi_w
    new_y2 = new_y1 + roi_h

    return (new_x1, new_y1, new_x2, new_y2)


def _detect_v3(gray, width, height, max_rois=4, min_contrast=0.10):
    """v3 fallback detector (simpler, more relaxed criteria)."""
    h, w = gray.shape
    tile = 64
    step = max(tile // 2, 16)
    q = max(1, tile // 4)
    candidates = []

    for ty in range(0, h - tile + 1, step):
        for tx in range(0, w - tile + 1, step):
            t = gray[ty:ty + tile, tx:tx + tile]
            lm, rm = np.mean(t[:, :q]), np.mean(t[:, -q:])
            hc = abs(lm - rm) / (lm + rm + 1e-10)
            if hc < min_contrast:
                continue
            a, r, _ = _measure_angle(t, True)
            if a is None or r < 0.2:
                continue
            ascore = 1.0 if 2 <= a <= 15 else 0.3
            candidates.append({
                'tx': tx, 'ty': ty, 'tile': tile,
                'angle': a, 'contrast': hc, 'r2': r,
                'score': hc * ascore * r, 'is_vert': True,
            })

    candidates.sort(key=lambda c: c['score'], reverse=True)

    rois = []
    for c in candidates:
        if len(rois) >= max_rois:
            break
        pad = int(min(h, w) * 0.008)
        half = min(c['tile'] // 2 + pad, 90)
        cx, cy = c['tx'] + c['tile'] // 2, c['ty'] + c['tile'] // 2
        x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
        x2, y2 = min(w, int(cx + half)), min(h, int(cy + half))
        overlap = any(
            x1 < r[2] and x2 > r[0] and y1 < r[3] and y2 > r[1]
            for r in rois
        )
        if not overlap and (x2 - x1) >= 60 and (y2 - y1) >= 60:
            rois.append((x1, y1, x2, y2))
    return rois



def _has_single_dominant_edge(gray_roi):
    """Reject line-pair patterns; slanted-edge SFR needs one edge."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    if min(gray_roi.shape[:2]) < 12:
        return False
    g = gray_roi.astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).sum()
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).sum()
    profile = g.mean(axis=0 if gx > gy else 1)
    gradient = np.abs(np.gradient(gaussian_filter1d(profile, 1)))
    peak = float(gradient.max())
    if peak <= 1e-8:
        return False
    peaks, _ = find_peaks(gradient, height=peak*.18, prominence=peak*.08,
                          distance=max(3, len(profile)//35))
    return len(peaks) <= 2

def find_slanted_edges(image, max_rois=6, min_contrast=0.15):
    """
    v5 multi-scale slanted edge auto-detection.

    Scale-adaptive tile sizes, gradient direction ratio checking,
    quadrant corner rejection, multi-segment texture filtering,
    SNR quality check, and distance-from-center scoring.

    Args:
        image: Input image (H, W, 3) RGB or (H, W) grayscale, uint8.
        max_rois: Maximum number of ROIs to return.
        min_contrast: Minimum contrast threshold.

    Returns:
        List of (x1, y1, x2, y2) bounding boxes.
    """
    gray = _to_grayscale(image)
    height, width = gray.shape
    img_h, img_w = height, width
    min_dim = min(height, width)

    # Scale-adaptive tile sizes
    base_tile = min(256, max(64, min_dim // 6))
    tile_sizes = sorted(set([
        max(48, min_dim // 20),       # ultra-small
        max(64, min_dim // 10),       # small
        max(80, base_tile * 3 // 4),  # medium
        base_tile,                    # primary
    ]))
    tile_sizes = sorted(set(tile_sizes))

    candidates = []

    for tile in tile_sizes:
        step = max(tile // 2, 16)
        margin = int(min(width, height) * 0.06)

        for ty in range(margin, height - tile - margin + 1, step):
            for tx in range(margin, width - tile - margin + 1, step):
                t = gray[ty:ty + tile, tx:tx + tile]

                # Contrast detection (narrow-strip sampling)
                q = max(1, tile // 8)
                left_mean = np.mean(t[:, :q])
                right_mean = np.mean(t[:, -q:])
                top_mean = np.mean(t[:q, :])
                bot_mean = np.mean(t[-q:, :])

                h_con = abs(left_mean - right_mean) / (left_mean + right_mean + 1e-10)
                v_con = abs(top_mean - bot_mean) / (top_mean + bot_mean + 1e-10)
                is_vert = h_con > v_con
                best_con = max(h_con, v_con)
                if best_con < min_contrast:
                    continue

                half = tile // 2

                # Gradient direction ratio checking (corner rejection)
                gx = np.abs(cv2.Sobel(t.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
                gy = np.abs(cv2.Sobel(t.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
                total_gx = np.sum(gx)
                total_gy = np.sum(gy)
                grad_total = total_gx + total_gy + 1e-10
                if is_vert:
                    edge_direction_ratio = total_gx / grad_total
                else:
                    edge_direction_ratio = total_gy / grad_total
                if edge_direction_ratio < 0.55:
                    continue

                # Quadrant corner rejection
                tl = np.mean(t[:half, :half])
                bl = np.mean(t[half:, :half])
                tr = np.mean(t[:half, half:])
                br = np.mean(t[half:, half:])
                if is_vert:
                    left_diff = abs(tl - bl) / (tl + bl + 1e-10)
                    right_diff = abs(tr - br) / (tr + br + 1e-10)
                    if left_diff > 0.12 or right_diff > 0.12:
                        continue
                else:
                    top_diff = abs(tl - tr) / (tl + tr + 1e-10)
                    bot_diff = abs(bl - br) / (bl + br + 1e-10)
                    if top_diff > 0.12 or bot_diff > 0.12:
                        continue

                # Multi-segment texture filtering
                seg_count = 3
                seg_h = half // seg_count
                seg_w = half // seg_count
                texture_ok = True
                if is_vert:
                    for seg in range(seg_count):
                        sy = seg * seg_h
                        # Check left half segments
                        seg_std = np.std(t[sy:sy + seg_h, 0:seg_w])
                        seg_mean = np.mean(t[sy:sy + seg_h, 0:seg_w]) + 1e-10
                        if seg_std / seg_mean > 0.25:
                            texture_ok = False
                            break
                        # Check right half segments
                        seg_std = np.std(t[sy:sy + seg_h, half:half + seg_w])
                        seg_mean = np.mean(t[sy:sy + seg_h, half:half + seg_w]) + 1e-10
                        if seg_std / seg_mean > 0.25:
                            texture_ok = False
                            break
                else:
                    for seg in range(seg_count):
                        sx = seg * seg_w
                        seg_std = np.std(t[0:seg_h, sx:sx + seg_w])
                        seg_mean = np.mean(t[0:seg_h, sx:sx + seg_w]) + 1e-10
                        if seg_std / seg_mean > 0.25:
                            texture_ok = False
                            break
                        seg_std = np.std(t[half:half + seg_h, sx:sx + seg_w])
                        seg_mean = np.mean(t[half:half + seg_h, sx:sx + seg_w]) + 1e-10
                        if seg_std / seg_mean > 0.25:
                            texture_ok = False
                            break
                if not texture_ok:
                    continue

                # SNR check
                if is_vert:
                    bright_mean = np.mean(t[:, :half])
                    dark_mean = np.mean(t[:, half:])
                    bright_std = np.std(t[:, :half])
                    dark_std = np.std(t[:, half:])
                else:
                    bright_mean = np.mean(t[:half, :])
                    dark_mean = np.mean(t[half:, :])
                    bright_std = np.std(t[:half, :])
                    dark_std = np.std(t[half:, :])
                combined_std = (bright_std + dark_std) / 2 + 1e-10
                snr = abs(bright_mean - dark_mean) / combined_std
                if snr < 2.0:
                    continue

                # Angle measurement
                angle, r2, con = _measure_angle(t, is_vert)
                if angle is None:
                    continue
                if angle < 3 or angle > 12:
                    continue
                if r2 < 0.5:
                    continue

                # Scoring
                ascore = 1.0 if 3 <= angle <= 10 else 0.5
                score = con * ascore * r2 * snr

                # Distance-from-center weighting
                cx, cy = tx + tile / 2, ty + tile / 2
                dist = np.sqrt((cx - width / 2) ** 2 + (cy - height / 2) ** 2)
                score *= (1 - 0.1 * dist / (width / 2))

                candidates.append({
                    'tx': tx, 'ty': ty, 'tile': tile,
                    'angle': angle, 'contrast': con, 'r2': r2,
                    'snr': snr, 'score': score, 'is_vert': is_vert,
                })

    # Fallback to v3 if no candidates found
    if not candidates:
        fallback = _detect_v3(gray, width, height, max_rois, min_contrast=min_contrast * 0.6)
        return [r for r in fallback if _has_single_dominant_edge(gray[r[1]:r[3], r[0]:r[2]])]

    # Sort by score descending
    candidates.sort(key=lambda c: c['score'], reverse=True)

    # Greedy non-overlapping ROI selection with refinement
    rois = []
    for c in candidates:
        if len(rois) >= max_rois:
            break
        pad = int(c['tile'] * 0.12)
        half_roi = min(c['tile'] // 2 + pad, c['tile'])
        cx, cy = c['tx'] + c['tile'] // 2, c['ty'] + c['tile'] // 2
        x1 = max(0, int(cx - half_roi))
        y1 = max(0, int(cy - half_roi))
        x2 = min(img_w, int(cx + half_roi))
        y2 = min(img_h, int(cy + half_roi))
        initial_roi = (x1, y1, x2, y2)

        # Refine: shift ROI center to the midpoint of the clean edge segment
        x1, y1, x2, y2 = _refine_roi(gray, c, initial_roi)

        # Minimum size check
        min_roi_size = max(40, int(min_dim * 0.06))
        if (x2 - x1) < min_roi_size or (y2 - y1) < min_roi_size:
            continue

        # Aspect ratio check: reject overly elongated ROIs
        roi_w = x2 - x1
        roi_h = y2 - y1
        aspect_ratio = max(roi_w, roi_h) / (min(roi_w, roi_h) + 1e-10)
        if aspect_ratio > 3.0:
            continue

        # Overlap check
        overlap = any(
            x1 < r[2] and x2 > r[0] and y1 < r[3] and y2 > r[1]
            for r in rois
        )
        if not overlap and _has_single_dominant_edge(gray[y1:y2, x1:x2]):
            rois.append((x1, y1, x2, y2))

    return rois


def find_slanted_edge(image, min_contrast=0.08):
    """
    Find the single best slanted edge ROI.

    Args:
        image: Input image (H, W, 3) RGB or (H, W) grayscale, uint8.
        min_contrast: Minimum contrast threshold (lower than multi-ROI).

    Returns:
        (x1, y1, x2, y2) bounding box, or None if no edge found.
    """
    rois = find_slanted_edges(image, max_rois=1, min_contrast=min_contrast)
    return rois[0] if rois else None

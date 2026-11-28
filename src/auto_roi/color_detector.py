"""
Auto-ROI: ColorChecker card detection and patch extraction.

Patch-first approach with row-spacing-based grid estimation:

1. Detect individual rectangular patch candidates via multi-method
   thresholding + morphological erosion + contour detection
2. Cluster candidates by area to find the ~24 similar-size group
3. Deduplicate overlapping candidates
4. Cluster y-coordinates into 4 row groups → compute row y-positions
5. Use row_spacing as column_spacing reference (patches are ~square)
   — this avoids 2× overestimation when only a subset of columns
   is detected
6. Compute grid origin from leftmost detected center
7. Generate all 24 grid positions with uniform spacing
8. Refine each position by local variance minimum (find actual
   patch center inside each uniform-color region)
9. Extract patch sub-images and verify by hue matching

The local-variance refinement step is key: it adjusts each grid
position to the nearest center of a uniform-color region, ensuring
precise alignment even when the initial grid estimate is slightly off.
"""

import numpy as np
import cv2

# X-Rite ColorChecker D65/2 degree reference Lab values (rows=4, cols=6)
LAB_REFERENCE = np.array([
    [37.986, 13.555, 14.059],   # 1  Dark skin
    [65.711, 18.130, 17.810],   # 2  Light skin
    [49.927, -4.880, -21.925],  # 3  Blue sky
    [43.139, -13.095, 21.905],  # 4  Foliage
    [55.112, 8.844, -25.339],   # 5  Blue flower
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
    [20.461, -0.079, -0.093],   # 24 Black
])

GRAY_PATCH_INDICES = tuple(range(18, 24))


def shrink_coords(coords, shrink=1.0):
    """Shrink ROI rectangles around their centers by a scale factor."""
    shrink = float(shrink)
    if shrink <= 0:
        raise ValueError('shrink must be positive')

    shrunk = []
    for x1, y1, x2, y2 in coords:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        width = max(1.0, (x2 - x1) * shrink)
        height = max(1.0, (y2 - y1) * shrink)
        nx1 = int(round(cx - width / 2.0))
        ny1 = int(round(cy - height / 2.0))
        nx2 = int(round(cx + width / 2.0))
        ny2 = int(round(cy + height / 2.0))
        if nx2 <= nx1:
            nx2 = nx1 + 1
        if ny2 <= ny1:
            ny2 = ny1 + 1
        shrunk.append((nx1, ny1, nx2, ny2))
    return shrunk


def extract_patches_from_coords(image, coords):
    """Extract RGB patch images from ROI coordinates."""
    h, w = image.shape[:2]
    patches = []
    clipped_coords = []
    for x1, y1, x2, y2 in coords:
        px1 = max(0, min(int(x1), w - 1))
        py1 = max(0, min(int(y1), h - 1))
        px2 = max(px1 + 1, min(int(x2), w))
        py2 = max(py1 + 1, min(int(y2), h))
        clipped_coords.append((px1, py1, px2, py2))
        patches.append(image[py1:py2, px1:px2])
    return patches, clipped_coords


def select_patch_coords(coords, indices, shrink=1.0):
    """Select a subset of ColorChecker patch ROIs by index."""
    selected = [coords[i] for i in indices]
    return shrink_coords(selected, shrink=shrink) if abs(shrink - 1.0) > 1e-6 else list(selected)


def get_gray_patch_coords(coords, shrink=1.0):
    """Return ROIs for the six neutral ColorChecker patches (#19-24)."""
    return select_patch_coords(coords, GRAY_PATCH_INDICES, shrink=shrink)


def _extract_uniform_grid_from_box(image, bbox, rows=4, cols=6, margin_ratio=0.18):
    """Extract uniform-grid patches from a bbox for color-only refinement."""
    x, y, bw, bh = bbox
    cell_h = bh / rows
    cell_w = bw / cols
    coords = []
    for r in range(rows):
        for c in range(cols):
            py0 = int(round(y + r * cell_h + cell_h * margin_ratio))
            py1 = int(round(y + (r + 1) * cell_h - cell_h * margin_ratio))
            px0 = int(round(x + c * cell_w + cell_w * margin_ratio))
            px1 = int(round(x + (c + 1) * cell_w - cell_w * margin_ratio))
            coords.append((px0, py0, px1, py1))
    return extract_patches_from_coords(image, coords)


def _score_patches_by_lab(patches):
    """Return mean Lab distance to the 24-patch ColorChecker reference."""
    if len(patches) != 24:
        return float('inf'), np.full(24, np.inf, dtype=np.float64)

    distances = np.zeros(24, dtype=np.float64)
    for i, patch in enumerate(patches):
        if patch.ndim != 3 or patch.size == 0:
            distances[i] = np.inf
            continue
        mean_rgb = np.array([np.mean(patch[:, :, c]) for c in range(3)], dtype=np.float64)
        lab = _rgb_to_lab_single(mean_rgb)
        distances[i] = np.sqrt(np.sum((lab - LAB_REFERENCE[i]) ** 2))
    return float(np.mean(distances)), distances


def _find_central_valid_segment(profile, center_idx, min_len):
    """Find a high-response 1D segment near the center."""
    profile = np.asarray(profile, dtype=np.float32).reshape(-1)
    if profile.size == 0:
        return None
    peak = float(np.max(profile))
    if peak < 0.05:
        return None
    threshold = max(peak * 0.55, float(np.mean(profile)) * 1.05)
    mask = profile >= threshold

    segments = []
    start = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            segments.append((start, idx - 1))
            start = None
    if start is not None:
        segments.append((start, len(mask) - 1))
    if not segments:
        return None

    best = None
    best_key = None
    for seg in segments:
        seg_len = seg[1] - seg[0] + 1
        if seg_len < min_len:
            continue
        contains_center = seg[0] <= center_idx <= seg[1]
        dist = 0 if contains_center else min(abs(center_idx - seg[0]), abs(center_idx - seg[1]))
        key = (0 if contains_center else 1, dist, -seg_len)
        if best is None or key < best_key:
            best = seg
            best_key = key
    return best


def _refine_single_color_roi(
    image,
    coord,
    expand_ratio=0.12,
    fallback_shrink=0.88,
    max_center_shift_ratio=0.12,
):
    """Refine one patch ROI inward using local non-gap profiles."""
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in coord]
    roi_w = max(1, x2 - x1)
    roi_h = max(1, y2 - y1)
    ex = max(2, int(round(roi_w * expand_ratio)))
    ey = max(2, int(round(roi_h * expand_ratio)))
    sx1 = max(0, x1 - ex)
    sy1 = max(0, y1 - ey)
    sx2 = min(w_img, x2 + ex)
    sy2 = min(h_img, y2 + ey)
    region = image[sy1:sy2, sx1:sx2]
    if region.size == 0:
        return shrink_coords([coord], shrink=fallback_shrink)[0]

    hsv = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY).astype(np.float32)
    non_gap = ((sat > 18) | (gray > 28)).astype(np.float32)

    row_profile = cv2.GaussianBlur(non_gap.mean(axis=1).reshape(-1, 1), (1, 7), 0).reshape(-1)
    col_profile = cv2.GaussianBlur(non_gap.mean(axis=0).reshape(1, -1), (7, 1), 0).reshape(-1)

    center_x = int(round((x1 + x2) / 2.0)) - sx1
    center_y = int(round((y1 + y2) / 2.0)) - sy1
    col_seg = _find_central_valid_segment(col_profile, center_x, min_len=max(8, int(roi_w * 0.45)))
    row_seg = _find_central_valid_segment(row_profile, center_y, min_len=max(8, int(roi_h * 0.45)))

    if col_seg is None or row_seg is None:
        return shrink_coords([coord], shrink=fallback_shrink)[0]

    nx1 = sx1 + col_seg[0]
    nx2 = sx1 + col_seg[1] + 1
    ny1 = sy1 + row_seg[0]
    ny2 = sy1 + row_seg[1] + 1

    refined_w = nx2 - nx1
    refined_h = ny2 - ny1
    if refined_w < roi_w * 0.55 or refined_h < roi_h * 0.55:
        return shrink_coords([coord], shrink=fallback_shrink)[0]

    orig_cx = (x1 + x2) / 2.0
    orig_cy = (y1 + y2) / 2.0
    refined_cx = (nx1 + nx2) / 2.0
    refined_cy = (ny1 + ny2) / 2.0
    max_shift_x = roi_w * max_center_shift_ratio
    max_shift_y = roi_h * max_center_shift_ratio
    if abs(refined_cx - orig_cx) > max_shift_x or abs(refined_cy - orig_cy) > max_shift_y:
        return shrink_coords([coord], shrink=fallback_shrink)[0]

    inset_x = max(1, int(round(refined_w * 0.03)))
    inset_y = max(1, int(round(refined_h * 0.03)))
    nx1 += inset_x
    nx2 -= inset_x
    ny1 += inset_y
    ny2 -= inset_y
    if nx2 <= nx1 or ny2 <= ny1:
        return shrink_coords([coord], shrink=fallback_shrink)[0]
    return (nx1, ny1, nx2, ny2)


def _refine_patch_coords_locally(image, coords):
    """Refine all color patch ROIs inward while preserving grid order."""
    refined = [_refine_single_color_roi(image, coord) for coord in coords]
    patches, clipped_coords = extract_patches_from_coords(image, refined)
    return patches, clipped_coords


def _bbox_within_refine_limits(base_bbox, candidate_bbox, max_edge_shift_ratio=0.05):
    """Return True if a refined bbox stays reasonably close to the base bbox."""
    bx, by, bw, bh = [float(v) for v in base_bbox]
    cx, cy, cw, ch = [float(v) for v in candidate_bbox]
    if bw <= 1 or bh <= 1:
        return True

    base_left = bx
    base_top = by
    base_right = bx + bw
    base_bottom = by + bh

    cand_left = cx
    cand_top = cy
    cand_right = cx + cw
    cand_bottom = cy + ch

    max_dx = bw * max_edge_shift_ratio
    max_dy = bh * max_edge_shift_ratio

    if abs(cand_left - base_left) > max_dx:
        return False
    if abs(cand_right - base_right) > max_dx:
        return False
    if abs(cand_top - base_top) > max_dy:
        return False
    if abs(cand_bottom - base_bottom) > max_dy:
        return False
    return True


def refine_detection_for_color(image, detection, rows=4, cols=6):
    """Color-only refinement: Lab-guided bbox search + per-patch local edge tightening."""
    patches = detection.get('patches', [])
    coords = detection.get('coords', [])
    bbox = detection.get('bbox', None)
    if bbox is None or len(patches) != rows * cols:
        return detection

    base_score, base_lab_diffs = _score_patches_by_lab(patches)
    base_hue = int(detection.get('hue_match_count', 0))
    base_local_patches, base_local_coords = _refine_patch_coords_locally(image, coords)
    base_local_score, base_local_lab_diffs = _score_patches_by_lab(base_local_patches)
    base_local_hue, base_local_hue_diffs = _verify_hue(base_local_patches)

    best = {
        'bbox': tuple(int(v) for v in bbox),
        'coords': list(coords),
        'patches': list(patches),
        'score': float(base_score),
        'lab_diffs': base_lab_diffs,
        'hue_match': base_hue,
        'hue_diffs': detection.get('hue_diffs'),
        'margin_ratio': 0.18,
        'method': 'base',
    }
    if np.isfinite(base_local_score) and (
        base_local_score + 0.15 < best['score']
        or (base_local_hue > best['hue_match'] and base_local_score <= best['score'] + 0.5)
    ):
        best = {
            'bbox': tuple(int(v) for v in bbox),
            'coords': base_local_coords,
            'patches': base_local_patches,
            'score': float(base_local_score),
            'lab_diffs': base_local_lab_diffs,
            'hue_match': int(base_local_hue),
            'hue_diffs': base_local_hue_diffs,
            'margin_ratio': 0.18,
            'method': 'local_roi_refine',
        }

    x, y, bw, bh = tuple(int(v) for v in bbox)
    h_img, w_img = image.shape[:2]
    margin_candidates = [0.16, 0.18, 0.20, 0.22]
    shift_fracs = [-0.05, -0.025, 0.0, 0.025, 0.05]
    scale_fracs = [0.95, 0.98, 1.00, 1.02, 1.05]
    aspect_fracs = [0.98, 1.00, 1.02]
    min_hue = max(14, base_hue - 1)
    base_bbox = tuple(int(v) for v in bbox)

    def try_bbox(bx, by, bww, bhh, margin_ratio, method):
        nonlocal best
        if bww < cols * 20 or bhh < rows * 20:
            return
        if bx < 0 or by < 0 or bx + bww > w_img or by + bhh > h_img:
            return
        uniform_patches, uniform_coords = _extract_uniform_grid_from_box(
            image, (bx, by, bww, bhh), rows=rows, cols=cols, margin_ratio=margin_ratio,
        )
        refined_patches, refined_coords = _refine_patch_coords_locally(image, uniform_coords)
        cand_hue, cand_hue_diffs = _verify_hue(refined_patches)
        if cand_hue < min_hue:
            return
        cand_score, cand_lab_diffs = _score_patches_by_lab(refined_patches)
        if not np.isfinite(cand_score):
            return
        candidate_bbox = (int(bx), int(by), int(bww), int(bhh))
        if not _bbox_within_refine_limits(base_bbox, candidate_bbox):
            return
        if (cand_score + 0.35 < best['score']) or (
            abs(cand_score - best['score']) <= 0.25 and cand_hue > best['hue_match']
        ):
            best = {
                'bbox': candidate_bbox,
                'coords': refined_coords,
                'patches': refined_patches,
                'score': float(cand_score),
                'lab_diffs': cand_lab_diffs,
                'hue_match': int(cand_hue),
                'hue_diffs': cand_hue_diffs,
                'margin_ratio': float(margin_ratio),
                'method': method,
            }

    for margin_ratio in margin_candidates:
        for shift_y in shift_fracs:
            for shift_x in shift_fracs:
                for scale in scale_fracs:
                    for aspect in aspect_fracs:
                        cand_w = int(round(bw * scale))
                        cand_h = int(round(bh * scale * aspect))
                        cand_x = int(round(x + bw * shift_x - (cand_w - bw) / 2))
                        cand_y = int(round(y + bh * shift_y - (cand_h - bh) / 2))
                        try_bbox(cand_x, cand_y, cand_w, cand_h, margin_ratio, 'lab_search_coarse')

    x, y, bw, bh = best['bbox']
    fine_shift_fracs = [-0.015, 0.0, 0.015]
    fine_scale_fracs = [0.99, 1.00, 1.01]
    fine_margin = sorted(set([best['margin_ratio'] - 0.015, best['margin_ratio'], best['margin_ratio'] + 0.015]))
    fine_margin = [m for m in fine_margin if 0.12 <= m <= 0.26]
    for margin_ratio in fine_margin:
        for shift_y in fine_shift_fracs:
            for shift_x in fine_shift_fracs:
                for scale_y in fine_scale_fracs:
                    for scale_x in fine_scale_fracs:
                        cand_w = int(round(bw * scale_x))
                        cand_h = int(round(bh * scale_y))
                        cand_x = int(round(x + bw * shift_x - (cand_w - bw) / 2))
                        cand_y = int(round(y + bh * shift_y - (cand_h - bh) / 2))
                        try_bbox(cand_x, cand_y, cand_w, cand_h, margin_ratio, 'lab_search_fine')

    improved = (best['score'] + 0.5 < base_score) or (best['hue_match'] > base_hue)
    updated = dict(detection)
    updated['base_color_lab_score'] = float(base_score)
    updated['base_color_hue_match'] = int(base_hue)
    updated['base_local_color_lab_score'] = float(base_local_score)
    updated['base_local_color_hue_match'] = int(base_local_hue)
    updated['color_lab_score'] = float(base_score)
    updated['color_lab_diffs'] = base_lab_diffs
    updated['color_refinement'] = 'base'
    if improved:
        updated['patches'] = best['patches']
        updated['coords'] = best['coords']
        updated['bbox'] = best['bbox']
        updated['hue_match_count'] = best['hue_match']
        updated['hue_diffs'] = best['hue_diffs']
        updated['verified'] = best['hue_match'] >= 18
        updated['color_lab_score'] = best['score']
        updated['color_lab_diffs'] = best['lab_diffs']
        updated['color_refinement'] = best['method']
        updated['color_margin_ratio'] = best['margin_ratio']
    return updated


# ---------------------------------------------------------------------------
# Color-space helpers
# ---------------------------------------------------------------------------

def _rgb_to_lab_single(rgb_255):
    """Convert a single RGB [0,255] triplet to CIE Lab using OpenCV."""
    rgb_float = np.array(rgb_255, dtype=np.float32).reshape(1, 1, 3) / 255.0
    lab = cv2.cvtColor(rgb_float, cv2.COLOR_RGB2Lab)
    return lab.flatten()


def _compute_hue_angle(a, b):
    """Compute hue angle in degrees from CIE Lab a*, b*."""
    return np.degrees(np.arctan2(b, a)) % 360


def _hue_distance(h1, h2):
    """Circular distance between two hue angles (degrees)."""
    d = abs(h1 - h2) % 360
    return min(d, 360 - d)


def _verify_hue(patches, lab_ref=LAB_REFERENCE, hue_threshold=15.0):
    """
    Verify that measured patch hue angles match reference values.

    Returns (num_match, hue_diffs) where num_match is the count of
    patches whose hue angle is within hue_threshold degrees of reference.
    """
    hue_diffs = np.zeros(24)
    num_match = 0
    for i, patch in enumerate(patches):
        if patch.ndim != 3 or patch.size == 0:
            continue
        mean_rgb = np.array([np.mean(patch[:, :, c]) for c in range(3)])
        lab = _rgb_to_lab_single(mean_rgb)

        chroma_meas = np.sqrt(lab[1]**2 + lab[2]**2)
        chroma_ref = np.sqrt(lab_ref[i, 1]**2 + lab_ref[i, 2]**2)

        # Achromatic patches (low chroma) pass by default
        if chroma_ref < 3.0 or chroma_meas < 3.0:
            hue_diffs[i] = 0
            num_match += 1
            continue

        diff = _hue_distance(
            _compute_hue_angle(lab[1], lab[2]),
            _compute_hue_angle(lab_ref[i, 1], lab_ref[i, 2]),
        )
        hue_diffs[i] = diff
        if diff < hue_threshold:
            num_match += 1

    return num_match, hue_diffs


# ---------------------------------------------------------------------------
# Step 1: Detect rectangular patch candidates
# ---------------------------------------------------------------------------

def _find_rect_contours(binary, img_area, erosion_kernel=None, expand=0,
                        min_area_frac=0.003, max_area_frac=0.04,
                        max_aspect_ratio=1.8, min_rectangularity=0.70):
    """
    Find rectangular contours in a binary image.

    Applies morphological opening (erosion then dilation) if an
    erosion_kernel is provided — this separates adjacent patches
    that merge into one connected region in the thresholded image.

    After contour detection, expands bounding rects by `expand`
    pixels on each side to compensate for erosion shrinkage.
    """
    if erosion_kernel is not None:
        processed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, erosion_kernel)
    else:
        processed = binary

    contours, _ = cv2.findContours(
        processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * min_area_frac or area > img_area * max_area_frac:
            continue

        x, y, rw, rh = cv2.boundingRect(cnt)
        if min(rw, rh) < 10:
            continue

        # Expand bounding rect to compensate for erosion
        if expand > 0:
            x -= expand
            y -= expand
            rw += 2 * expand
            rh += 2 * expand

        # Aspect ratio filter (patches are roughly square)
        if max(rw, rh) / min(rw, rh) > max_aspect_ratio:
            continue

        # Shape check: must be approximately rectangular
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) > 8:
            continue

        # Rectangularity: contour area vs bounding rect area
        rect_area = rw * rh
        if area / rect_area < min_rectangularity:
            continue

        candidates.append({
            'cx': float(x + rw / 2),
            'cy': float(y + rh / 2),
            'w': rw,
            'h': rh,
            'area': rw * rh,
            'rectangularity': area / rect_area,
        })

    return candidates


def _find_candidates(gray, rgb, erosion_kernel, expand):
    """
    Find rectangular patch candidates using Otsu + Adaptive thresholding.

    Uses Otsu (bright + dark) and Adaptive (both polarities).
    Per-channel Otsu intentionally excluded — creates excessive duplicates
    that degrade downstream clustering.
    """
    h, w = gray.shape
    img_area = h * w
    all_candidates = []

    def _add_from(binary):
        all_candidates.extend(
            _find_rect_contours(binary, img_area, erosion_kernel, expand)
        )

    # Otsu threshold — bright patches
    _, binary_otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _add_from(binary_otsu)

    # Otsu threshold — dark patches
    _, binary_otsu_inv = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    _add_from(binary_otsu_inv)

    # Adaptive threshold (handles illumination gradients across card)
    block_size = max(min(w, h) // 12, 21)
    if block_size % 2 == 0:
        block_size += 1
    binary_adapt = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, 5
    )
    _add_from(binary_adapt)
    _add_from(255 - binary_adapt)

    return all_candidates


# ---------------------------------------------------------------------------
# Step 2: Cluster by size
# ---------------------------------------------------------------------------

def _cluster_by_size(candidates, target_count=24):
    """
    Find the cluster of candidates with similar areas closest to
    target_count.

    Scans sorted areas with a sliding window (ratio tolerance 0.65–1.55),
    then refines to ±35% of the cluster median.
    """
    if len(candidates) < target_count * 0.5:
        return candidates

    areas = np.array([c['area'] for c in candidates])
    sorted_indices = np.argsort(areas)
    sorted_areas = areas[sorted_indices]

    best_indices = None
    best_cv = float('inf')
    best_count_diff = float('inf')

    for i in range(len(sorted_areas)):
        ref_area = sorted_areas[i]
        cluster = []
        for j in range(i, len(sorted_areas)):
            ratio = sorted_areas[j] / ref_area
            if ratio > 1.25:
                break
            if ratio >= 0.75:
                cluster.append(sorted_indices[j])

        if len(cluster) < target_count * 0.6:
            continue

        cluster_areas = areas[cluster]
        cv = np.std(cluster_areas) / np.mean(cluster_areas) \
            if np.mean(cluster_areas) > 0 else float('inf')
        count_diff = abs(len(cluster) - target_count)

        if count_diff < best_count_diff or \
           (count_diff == best_count_diff and cv < best_cv):
            best_cv = cv
            best_count_diff = count_diff
            best_indices = cluster

    if best_indices is None:
        return candidates

    # Refine to ±25% of cluster median
    median_area = np.median(areas[best_indices])
    refined = [
        idx for idx in best_indices
        if abs(areas[idx] - median_area) / median_area < 0.25
    ]
    return [candidates[i] for i in refined]


# ---------------------------------------------------------------------------
# Step 3: Deduplicate overlapping candidates
# ---------------------------------------------------------------------------

def _deduplicate(candidates, iou_threshold=0.3):
    """
    Remove overlapping candidates, keeping the more rectangular one.
    Uses IoU (Intersection over Union) to detect overlaps.
    """
    if len(candidates) <= 1:
        return candidates

    # Sort by area (largest first — real patches tend to be larger
    # and more consistent; background noise is typically smaller)
    sorted_cands = sorted(
        candidates, key=lambda c: c['area'], reverse=True
    )

    kept = []
    for cand in sorted_cands:
        is_duplicate = False
        for existing in kept:
            # Compute IoU between bounding rects
            x1 = max(cand['cx'] - cand['w'] / 2,
                     existing['cx'] - existing['w'] / 2)
            y1 = max(cand['cy'] - cand['h'] / 2,
                     existing['cy'] - existing['h'] / 2)
            x2 = min(cand['cx'] + cand['w'] / 2,
                     existing['cx'] + existing['w'] / 2)
            y2 = min(cand['cy'] + cand['h'] / 2,
                     existing['cy'] + existing['h'] / 2)

            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = cand['area'] + existing['area'] - inter

            if union > 0 and inter / union > iou_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            kept.append(cand)

    return kept


# ---------------------------------------------------------------------------
# Step 4: Cluster y-coordinates into rows
# ---------------------------------------------------------------------------

def _cluster_rows(candidates, rows):
    """
    Cluster candidates by y-coordinate into rows.

    Sorts by cy, finds the (rows-1) largest gaps in y, and splits
    into row groups. Returns (groups, row_y) where groups is a list
    of index arrays and row_y is a list of mean y for each row.
    """
    n = len(candidates)
    if n < rows:
        return None

    cy = np.array([c['cy'] for c in candidates])
    y_order = np.argsort(cy)
    y_sorted = cy[y_order]
    y_diffs = np.diff(y_sorted)

    if len(y_diffs) < rows - 1:
        return None

    # Find the (rows-1) largest y-gaps → row boundaries.
    # Try multiple split strategies: if the largest-gap split produces
    # rows with too few candidates, try the next-best split.
    gap_order = np.argsort(y_diffs)[::-1]  # largest gaps first
    best_groups, best_row_y = None, None
    best_min_row_size = 0

    for attempt in range(min(rows, len(gap_order) - rows + 2)):
        gap_indices = np.sort(gap_order[attempt:attempt + rows - 1])
        splits = [0]
        for gi in gap_indices:
            splits.append(gi + 1)
        splits.append(n)

        groups = []
        row_y_cand = []
        for i in range(len(splits) - 1):
            group_indices = y_order[splits[i]:splits[i + 1]]
            groups.append(group_indices)
            row_y_cand.append(float(np.mean(cy[group_indices])))

        # Validate: each row should have at least 2 candidates
        min_row = min(len(g) for g in groups)
        if min_row >= 2 and min_row > best_min_row_size:
            best_groups = groups
            best_row_y = row_y_cand
            best_min_row_size = min_row
            if min_row >= 3:  # good enough
                break

    if best_groups is None:
        return None
    return best_groups, best_row_y


# ---------------------------------------------------------------------------
# Step 5: Local variance refinement
# ---------------------------------------------------------------------------

def _refine_by_variance(gray, cx, cy, search_radius):
    """
    Refine a grid position by finding the nearest local minimum of
    color variance — the center of a uniform-color patch.

    Computes a local variance map, then within a search radius
    around (cx, cy), finds the minimum-variance point and computes
    a weighted centroid around it for sub-pixel accuracy.
    """
    h, w = gray.shape

    gray_float = gray.astype(np.float32)
    var_kernel_size = max(min(w, h) // 40, 5)
    if var_kernel_size % 2 == 0:
        var_kernel_size += 1

    local_mean = cv2.blur(gray_float, (var_kernel_size, var_kernel_size))
    local_mean_sq = cv2.blur(
        gray_float * gray_float, (var_kernel_size, var_kernel_size)
    )
    local_var = local_mean_sq - local_mean * local_mean

    # Search window
    x1 = max(0, int(cx - search_radius))
    x2 = min(w, int(cx + search_radius + 1))
    y1 = max(0, int(cy - search_radius))
    y2 = min(h, int(cy + search_radius + 1))

    if x2 <= x1 or y2 <= y1:
        return cx, cy

    region = local_var[y1:y2, x1:x2]
    if region.size == 0:
        return cx, cy

    # Weighted centroid around minimum variance
    min_val = np.min(region)
    weights = np.maximum(1.0 - (region - min_val) / (min_val + 1.0), 0.01)
    total_weight = np.sum(weights)
    if total_weight < 1.0:
        return cx, cy

    wy = np.arange(y1, y2).reshape(-1, 1)
    wx = np.arange(x1, x2).reshape(1, -1)

    refined_cx = float(np.sum(wx * weights) / total_weight)
    refined_cy = float(np.sum(wy * weights) / total_weight)

    return refined_cx, refined_cy



def _estimate_origin_1d(centers, spacing, num_slots, image_extent):
    """Estimate grid origin from candidate centers via densest origin hypotheses."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.size == 0 or spacing <= 1e-6:
        return 0.0

    low = -0.6 * spacing
    high = image_extent - (num_slots - 0.4) * spacing
    if high < low:
        high = low + spacing

    hypotheses = []
    for center in centers:
        for idx in range(num_slots):
            origin = center - idx * spacing
            if low <= origin <= high + 0.6 * spacing:
                hypotheses.append(origin)

    if not hypotheses:
        return float(np.min(centers))

    hypotheses = np.sort(np.asarray(hypotheses, dtype=np.float64))
    tol = max(spacing * 0.18, 8.0)
    best_start = best_end = 0
    start = 0

    for end in range(len(hypotheses)):
        while hypotheses[end] - hypotheses[start] > tol:
            start += 1
        if (end - start) > (best_end - best_start):
            best_start, best_end = start, end

    cluster = hypotheses[best_start:best_end + 1]
    return float(np.median(cluster))


def _score_periodic_origin_1d(origin, centers, spacing, num_slots, image_extent):
    """Score one periodic origin hypothesis by coverage, overflow, and fit."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.size == 0 or spacing <= 1e-6:
        return 0, float('inf'), float('inf')

    slot_idx = np.rint((centers - origin) / spacing).astype(np.int32)
    pred = origin + slot_idx * spacing
    residual = np.abs(centers - pred)
    tol = max(spacing * 0.42, 8.0)
    matched = ((slot_idx >= 0) & (slot_idx < num_slots) & (residual <= tol))
    coverage = int(np.count_nonzero(matched))
    mean_err = float(np.mean(residual[matched])) if coverage else float('inf')

    patch_half = spacing * 0.46
    left_edge = origin - patch_half
    right_edge = origin + (num_slots - 1) * spacing + patch_half
    overflow = max(0.0, -left_edge) + max(0.0, right_edge - image_extent)
    return coverage, float(overflow), mean_err


def _resolve_periodic_origin_1d(origin, centers, spacing, num_slots, image_extent):
    """Shift an ambiguous origin by whole-cell steps when it clearly improves framing."""
    if spacing <= 1e-6:
        return float(origin)

    base_cov, base_overflow, base_err = _score_periodic_origin_1d(
        origin, centers, spacing, num_slots, image_extent,
    )
    if base_cov <= 0:
        return float(origin)

    best_origin = float(origin)
    best_key = (base_cov, -base_overflow, -base_err)

    for shift in range(-num_slots, num_slots + 1):
        cand_origin = float(origin + shift * spacing)
        cov, overflow, err = _score_periodic_origin_1d(
            cand_origin, centers, spacing, num_slots, image_extent,
        )
        key = (cov, -overflow, -err)
        if key > best_key:
            best_key = key
            best_origin = cand_origin

    best_cov, best_overflow, _ = _score_periodic_origin_1d(
        best_origin, centers, spacing, num_slots, image_extent,
    )
    overflow_gain = base_overflow - best_overflow
    if best_cov >= base_cov and overflow_gain > spacing * 0.15:
        return best_origin
    return float(origin)


def _assign_candidates_to_cells(candidates, row_groups, origin_x, origin_y,
                                col_spacing, row_spacing, rows, cols):
    """Assign detected patch candidates to the nearest logical grid cells."""
    assignments = {}
    if col_spacing <= 1e-6 or row_spacing <= 1e-6:
        return assignments

    for row_idx, group in enumerate(row_groups):
        pred_row_y = origin_y + row_idx * row_spacing
        for cand_idx in group:
            cand = candidates[int(cand_idx)]
            col_idx = int(round((cand['cx'] - origin_x) / col_spacing))
            if col_idx < 0 or col_idx >= cols:
                continue

            pred_x = origin_x + col_idx * col_spacing
            x_err = abs(cand['cx'] - pred_x)
            y_err = abs(cand['cy'] - pred_row_y)

            if x_err > max(col_spacing * 0.42, cand['w'] * 0.85):
                continue
            if y_err > max(row_spacing * 0.40, cand['h'] * 0.85):
                continue

            score = (x_err / max(col_spacing, 1.0)
                     + y_err / max(row_spacing, 1.0))
            key = (row_idx, col_idx)
            prev = assignments.get(key)
            if prev is None or score < prev['score']:
                assignments[key] = {'candidate': cand, 'score': score}

    return assignments


def _refit_grid_from_assignments(assignments, origin_x, origin_y,
                                 col_spacing, row_spacing, rows, cols):
    """Refit origin/spacing from assigned candidates and derive patch size."""
    if not assignments:
        return (origin_x, origin_y, col_spacing, row_spacing,
                col_spacing * 0.82, row_spacing * 0.82)

    col_steps = []
    row_steps = []

    for row_idx in range(rows):
        row_cells = sorted(
            ((col_idx, data['candidate'])
             for (rr, col_idx), data in assignments.items() if rr == row_idx),
            key=lambda item: item[0],
        )
        for i in range(len(row_cells)):
            for j in range(i + 1, len(row_cells)):
                dc = row_cells[j][0] - row_cells[i][0]
                if dc > 0:
                    col_steps.append(
                        (row_cells[j][1]['cx'] - row_cells[i][1]['cx']) / dc
                    )

    for col_idx in range(cols):
        col_cells = sorted(
            ((row_idx, data['candidate'])
             for (row_idx, cc), data in assignments.items() if cc == col_idx),
            key=lambda item: item[0],
        )
        for i in range(len(col_cells)):
            for j in range(i + 1, len(col_cells)):
                dr = col_cells[j][0] - col_cells[i][0]
                if dr > 0:
                    row_steps.append(
                        (col_cells[j][1]['cy'] - col_cells[i][1]['cy']) / dr
                    )

    col_spacing_final = float(np.median(col_steps)) if col_steps else col_spacing
    row_spacing_final = float(np.median(row_steps)) if row_steps else row_spacing

    origin_x_samples = [
        data['candidate']['cx'] - col_idx * col_spacing_final
        for (row_idx, col_idx), data in assignments.items()
    ]
    origin_y_samples = [
        data['candidate']['cy'] - row_idx * row_spacing_final
        for (row_idx, col_idx), data in assignments.items()
    ]
    origin_x_final = float(np.median(origin_x_samples)) if origin_x_samples else origin_x
    origin_y_final = float(np.median(origin_y_samples)) if origin_y_samples else origin_y

    widths = [data['candidate']['w'] for data in assignments.values()]
    heights = [data['candidate']['h'] for data in assignments.values()]
    patch_w = float(np.median(widths)) if widths else col_spacing_final * 0.82
    patch_h = float(np.median(heights)) if heights else row_spacing_final * 0.82
    patch_w = min(patch_w, col_spacing_final * 0.92)
    patch_h = min(patch_h, row_spacing_final * 0.92)

    return (origin_x_final, origin_y_final,
            col_spacing_final, row_spacing_final, patch_w, patch_h)



def _refine_boundaries_from_profile(profile, approx_positions, search_radius, min_sep):
    """Refine separator positions by searching local minima near predictions."""
    profile = np.asarray(profile, dtype=np.float32).reshape(-1)
    if profile.size == 0:
        return None

    k = max(3, profile.size // 60)
    if k % 2 == 0:
        k += 1
    smooth = cv2.GaussianBlur(profile.reshape(-1, 1), (1, k), 0).reshape(-1)

    bounds = []
    prev = -min_sep
    for pos in approx_positions:
        lo = max(prev + min_sep, int(round(pos - search_radius)))
        hi = min(len(smooth) - min_sep - 1, int(round(pos + search_radius)))
        if hi < lo:
            return None
        idx = lo + int(np.argmin(smooth[lo:hi + 1]))
        if bounds and idx <= bounds[-1]:
            idx = bounds[-1] + min_sep
        if idx >= len(smooth):
            return None
        bounds.append(idx)
        prev = idx

    for i in range(len(bounds) - 1):
        if bounds[i + 1] - bounds[i] < min_sep:
            return None
    return bounds


def _extract_patches_from_edges(image, bbox, x_edges, y_edges, margin_ratio=0.18):
    """Extract 4x6 patch ROIs from explicit grid edges inside a bbox."""
    x, y, bw, bh = bbox
    coords = []
    for r in range(len(y_edges) - 1):
        for c in range(len(x_edges) - 1):
            cell_x0 = x + x_edges[c]
            cell_x1 = x + x_edges[c + 1]
            cell_y0 = y + y_edges[r]
            cell_y1 = y + y_edges[r + 1]
            cell_w = cell_x1 - cell_x0
            cell_h = cell_y1 - cell_y0
            px0 = int(round(cell_x0 + cell_w * margin_ratio))
            px1 = int(round(cell_x1 - cell_w * margin_ratio))
            py0 = int(round(cell_y0 + cell_h * margin_ratio))
            py1 = int(round(cell_y1 - cell_h * margin_ratio))
            coords.append((px0, py0, px1, py1))
    patches, coords = extract_patches_from_coords(image, coords)
    return patches, coords


def _projection_refine_patches(image, bbox, coords, rows, cols, margin_ratio=0.18):
    """Use non-gap projection profiles to refine grid boundaries inside the bbox."""
    if len(coords) != rows * cols:
        return None

    h_img, w_img = image.shape[:2]
    x, y, bw, bh = bbox
    x = max(0, min(int(x), w_img - 1))
    y = max(0, min(int(y), h_img - 1))
    bw = max(1, min(int(bw), w_img - x))
    bh = max(1, min(int(bh), h_img - y))
    if bw < cols * 10 or bh < rows * 10:
        return None

    if image.ndim == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        sat = np.zeros((h_img, w_img), dtype=np.uint8)
        gray = image.copy()

    sub_gray = gray[y:y + bh, x:x + bw]
    sub_sat = sat[y:y + bh, x:x + bw]
    non_gap_mask = ((sub_sat > 20) | (sub_gray > 30)).astype(np.float32)

    row_profile = non_gap_mask.mean(axis=1)
    col_profile = non_gap_mask.mean(axis=0)

    coord_grid = np.asarray(coords, dtype=np.float64).reshape(rows, cols, 4)
    approx_row_bounds = [
        ((np.median(coord_grid[r, :, 3]) + np.median(coord_grid[r + 1, :, 1])) / 2.0) - y
        for r in range(rows - 1)
    ]
    approx_col_bounds = [
        ((np.median(coord_grid[:, c, 2]) + np.median(coord_grid[:, c + 1, 0])) / 2.0) - x
        for c in range(cols - 1)
    ]

    cell_h = bh / rows
    cell_w = bw / cols
    row_bounds = _refine_boundaries_from_profile(
        row_profile, approx_row_bounds,
        search_radius=max(int(cell_h * 0.30), 4),
        min_sep=max(int(cell_h * 0.45), 6),
    )
    col_bounds = _refine_boundaries_from_profile(
        col_profile, approx_col_bounds,
        search_radius=max(int(cell_w * 0.30), 4),
        min_sep=max(int(cell_w * 0.45), 6),
    )
    if row_bounds is None or col_bounds is None:
        return None

    y_edges = [0] + row_bounds + [bh]
    x_edges = [0] + col_bounds + [bw]
    if min(np.diff(y_edges)) < max(8, int(cell_h * 0.45)):
        return None
    if min(np.diff(x_edges)) < max(8, int(cell_w * 0.45)):
        return None

    refined_patches, refined_coords = _extract_patches_from_edges(
        image, (x, y, bw, bh), x_edges, y_edges, margin_ratio=margin_ratio,
    )
    hue_match, hue_diffs = _verify_hue(refined_patches)

    rx1 = min(c[0] for c in refined_coords)
    ry1 = min(c[1] for c in refined_coords)
    rx2 = max(c[2] for c in refined_coords)
    ry2 = max(c[3] for c in refined_coords)
    refined_bbox = (rx1, ry1, rx2 - rx1, ry2 - ry1)

    return {
        'patches': refined_patches,
        'coords': refined_coords,
        'bbox': refined_bbox,
        'hue_match_count': hue_match,
        'hue_diffs': hue_diffs,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def locate_colorchecker(image, rows=4, cols=6):
    """
    Auto-detect and extract 24 ColorChecker patches.

    Algorithm:
    1. Detect rectangular candidates via multi-method thresholding + erosion
    2. Cluster by size and deduplicate
    3. Cluster y-coordinates into 4 row groups
    4. Estimate col_spacing ≈ row_spacing (patches are ~square)
    5. Compute grid origin from detected positions
    6. Generate 24 grid positions with uniform spacing
    7. Refine each position by local variance minimum
    8. Extract patches and verify by hue matching

    Args:
        image: Input image (H, W, 3) RGB uint8.
        rows, cols: Card grid layout (default 4×6).

    Returns:
        dict with patches, coords, bbox, hue_match_count, hue_diffs,
        verified, grid_params, detected_count.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) \
        if image.ndim == 3 else image.copy()

    # --- Downsample for speed ---
    max_dim = 1500
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        small_gray = cv2.resize(
            gray, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )
        small_image = cv2.resize(
            image, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )
    else:
        small_gray = gray
        small_image = image

    # --- Erosion parameters ---
    estimated_spacing = min(small_gray.shape[1] / 10, small_gray.shape[0] / 8)
    border_estimate = max(int(estimated_spacing * 0.04), 3)
    erosion_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (border_estimate * 2 + 1, border_estimate * 2 + 1)
    )
    expand_px = border_estimate  # expand bounding rects after erosion

    # === Step 1: Find candidates ===
    candidates = _find_candidates(small_gray, small_image, erosion_kernel, expand_px)
    print(f"  [Step1] {len(candidates)} raw candidates")

    # === Step 2: Cluster by size ===
    size_cluster = _cluster_by_size(candidates, rows * cols)
    print(f"  [Step2] {len(size_cluster)} in size cluster")

    # === Step 3: Deduplicate ===
    deduped = _deduplicate(size_cluster)
    print(f"  [Step3] {len(deduped)} after deduplication")

    if len(deduped) < rows * 2:
        print("  [Fallback] Too few unique candidates, using geometric grid")
        return _fallback_geometric(image, rows, cols)

    # --- Convert to original image coordinates ---
    inv_scale = 1.0 / scale
    original_candidates = []
    for c in deduped:
        original_candidates.append({
            'cx': c['cx'] * inv_scale,
            'cy': c['cy'] * inv_scale,
            'w': c['w'] * inv_scale,
            'h': c['h'] * inv_scale,
            'area': c['area'] * inv_scale * inv_scale,
            'rectangularity': c['rectangularity'],
        })

    # === Step 4: Cluster into rows ===
    row_result = _cluster_rows(original_candidates, rows)
    if row_result is None:
        print("  [Fallback] Row clustering failed, using geometric grid")
        return _fallback_geometric(image, rows, cols)

    row_groups, row_y = row_result

    # Compute row spacing from detected row y-positions
    row_spacings = [row_y[i + 1] - row_y[i] for i in range(len(row_y) - 1)]
    row_spacing = float(np.median(row_spacings)) \
        if row_spacings else float(h / rows)

    # === Step 5: Determine column spacing ===
    cx_all = np.array([c['cx'] for c in original_candidates])

    # Collect all within-row x-gaps
    x_gaps = []
    for grp in row_groups:
        row_cx = np.sort(cx_all[grp])
        if len(row_cx) >= 2:
            x_gaps.extend(np.diff(row_cx).tolist())

    # Default: patches are roughly square → col_spacing ≈ row_spacing
    col_spacing = row_spacing

    if x_gaps:
        x_gaps_arr = np.array(x_gaps)
        # Look for small gaps (< 1.5× row_spacing) — these indicate
        # actually adjacent columns were detected
        small_gaps = x_gaps_arr[x_gaps_arr < row_spacing * 1.5]
        if len(small_gaps) >= 3:
            col_spacing = float(np.median(small_gaps))
            print(f"  [Step5] Small x-gaps found: col_spacing={col_spacing:.0f} "
                  f"(vs row_spacing={row_spacing:.0f})")
        else:
            # Only large gaps detected → every-other-column pattern
            # Use row_spacing as column spacing reference
            print(f"  [Step5] No small x-gaps: using row_spacing={row_spacing:.0f}")

    # === Step 6: Compute grid origin ===
    cx_all = np.array([c['cx'] for c in original_candidates], dtype=np.float64)
    cy_all = np.array([c['cy'] for c in original_candidates], dtype=np.float64)

    origin_x = _estimate_origin_1d(cx_all, col_spacing, cols, w)
    origin_y = _estimate_origin_1d(cy_all, row_spacing, rows, h)
    origin_x = _resolve_periodic_origin_1d(origin_x, cx_all, col_spacing, cols, w)
    origin_y = _resolve_periodic_origin_1d(origin_y, cy_all, row_spacing, rows, h)

    assignments = _assign_candidates_to_cells(
        original_candidates, row_groups, origin_x, origin_y,
        col_spacing, row_spacing, rows, cols,
    )

    (origin_x, origin_y,
     col_spacing_final, row_spacing_final,
     patch_w_base, patch_h_base) = _refit_grid_from_assignments(
        assignments, origin_x, origin_y, col_spacing, row_spacing, rows, cols,
    )

    adjusted_origin_x = _resolve_periodic_origin_1d(
        origin_x, cx_all, col_spacing_final, cols, w,
    )
    adjusted_origin_y = _resolve_periodic_origin_1d(
        origin_y, cy_all, row_spacing_final, rows, h,
    )
    if (abs(adjusted_origin_x - origin_x) > col_spacing_final * 0.35
            or abs(adjusted_origin_y - origin_y) > row_spacing_final * 0.35):
        origin_x = adjusted_origin_x
        origin_y = adjusted_origin_y
        assignments = _assign_candidates_to_cells(
            original_candidates, row_groups, origin_x, origin_y,
            col_spacing_final, row_spacing_final, rows, cols,
        )
        (origin_x, origin_y,
         col_spacing_final, row_spacing_final,
         patch_w_base, patch_h_base) = _refit_grid_from_assignments(
            assignments,
            origin_x,
            origin_y,
            col_spacing_final,
            row_spacing_final,
            rows,
            cols,
        )

    origin_x = float(np.clip(origin_x, -0.2 * col_spacing_final,
                             w - (cols - 0.8) * col_spacing_final))
    origin_y = float(np.clip(origin_y, -0.2 * row_spacing_final,
                             h - (rows - 0.8) * row_spacing_final))

    print(f"  [Step6] Origin: ({origin_x:.0f}, {origin_y:.0f})")
    print(f"  [Step6] Spacing: col={col_spacing_final:.0f}, row={row_spacing_final:.0f}")
    print(f"  [Step6] Assigned cells: {len(assignments)}/{rows * cols}")

    # === Step 7: Generate grid and refine positions ===
    search_radius = min(col_spacing_final, row_spacing_final) * 0.12

    grid_positions = {}
    for r in range(rows):
        for c in range(cols):
            pred_cx = origin_x + c * col_spacing_final
            pred_cy = origin_y + r * row_spacing_final
            assigned = assignments.get((r, c))

            if assigned is not None:
                cand = assigned['candidate']
                refined_cx = float(cand['cx'])
                refined_cy = float(cand['cy'])
                cell_w = min(float(cand['w']), patch_w_base * 1.05)
                cell_h = min(float(cand['h']), patch_h_base * 1.05)
                interpolated = False
            else:
                refined_cx, refined_cy = _refine_by_variance(
                    gray, pred_cx, pred_cy, search_radius
                )
                cell_w = patch_w_base
                cell_h = patch_h_base
                interpolated = True

            grid_positions[(r, c)] = {
                'cx': refined_cx,
                'cy': refined_cy,
                'w': cell_w,
                'h': cell_h,
                'interpolated': interpolated,
            }

    # === Bounding box ===
    all_x1 = [grid_positions[(r, c)]['cx'] - grid_positions[(r, c)]['w'] / 2
              for r in range(rows) for c in range(cols)]
    all_y1 = [grid_positions[(r, c)]['cy'] - grid_positions[(r, c)]['h'] / 2
              for r in range(rows) for c in range(cols)]
    all_x2 = [grid_positions[(r, c)]['cx'] + grid_positions[(r, c)]['w'] / 2
              for r in range(rows) for c in range(cols)]
    all_y2 = [grid_positions[(r, c)]['cy'] + grid_positions[(r, c)]['h'] / 2
              for r in range(rows) for c in range(cols)]

    bbox = (
        int(min(all_x1)), int(min(all_y1)),
        int(max(all_x2) - min(all_x1)),
        int(max(all_y2) - min(all_y1)),
    )

    # === Step 8: Extract patches ===
    margin = 0.18
    patches = []
    coords = []
    for r in range(rows):
        for c in range(cols):
            pos = grid_positions[(r, c)]
            pw_extract = int(pos['w'] * (1 - margin))
            ph_extract = int(pos['h'] * (1 - margin))
            px = max(0, int(pos['cx'] - pw_extract / 2))
            py = max(0, int(pos['cy'] - ph_extract / 2))
            pw = max(1, min(pw_extract, w - px))
            ph = max(1, min(ph_extract, h - py))
            patches.append(image[py:py + ph, px:px + pw])
            coords.append((px, py, px + pw, py + ph))

    # === Hue verification ===
    num_match, hue_diffs = _verify_hue(patches)

    projection_result = _projection_refine_patches(
        image, bbox, coords, rows, cols, margin_ratio=0.18,
    )
    refinement_method = 'candidate'
    if projection_result is not None:
        proj_match = projection_result['hue_match_count']
        current_mean = float(np.mean(hue_diffs[:18]))
        projected_mean = float(np.mean(projection_result['hue_diffs'][:18]))
        if (proj_match > num_match
                or (proj_match == num_match and projected_mean + 1e-6 < current_mean)):
            print(f"  [Refine] Projection grid: {proj_match}/24 vs {num_match}/24")
            patches = projection_result['patches']
            coords = projection_result['coords']
            bbox = projection_result['bbox']
            num_match = proj_match
            hue_diffs = projection_result['hue_diffs']
            refinement_method = 'projection'

    origin_final = (
        grid_positions[(0, 0)]['cx'],
        grid_positions[(0, 0)]['cy'],
    )
    print(f"  [Result] Hue: {num_match}/24")
    print(f"  [Result] Grid: origin=({origin_final[0]:.0f}, "
          f"{origin_final[1]:.0f}), "
          f"spacing=({col_spacing_final:.0f},{row_spacing_final:.0f}), "
          f"patch=({patch_w_base:.0f},{patch_h_base:.0f})")

    # If candidate-based result is poor, use candidate bbox + geometric grid
    # within it (bbox is usually correct even when individual spacing fails).
    if num_match < 18 and all_x1:
        bbox_x1 = int(np.percentile(all_x1, 5))
        bbox_y1 = int(np.percentile(all_y1, 5))
        bbox_x2 = int(np.percentile(all_x2, 95))
        bbox_y2 = int(np.percentile(all_y2, 95))
        bbox_w, bbox_h = bbox_x2 - bbox_x1, bbox_y2 - bbox_y1

        if bbox_w > 60 and bbox_h > 40:
            cell_w, cell_h = bbox_w / cols, bbox_h / rows
            margin = 0.15
            geo_patches, geo_coords = [], []
            for r in range(rows):
                for c in range(cols):
                    cx = bbox_x1 + (c + 0.5) * cell_w
                    cy = bbox_y1 + (r + 0.5) * cell_h
                    pw = int(cell_w * (1 - 2 * margin))
                    ph = int(cell_h * (1 - 2 * margin))
                    px = max(0, int(cx - pw/2))
                    py = max(0, int(cy - ph/2))
                    pw = max(1, min(pw, w - px))
                    ph = max(1, min(ph, h - py))
                    geo_patches.append(image[py:py+ph, px:px+pw])
                    geo_coords.append((px, py, px+pw, py+ph))
            geo_match, geo_diffs = _verify_hue(geo_patches)
            if geo_match > num_match:
                print(f"  [Fallback] Bbox geometric grid: "
                      f"{geo_match}/24 vs {num_match}/24")
                return {
                    'patches': geo_patches, 'coords': geo_coords,
                    'bbox': (bbox_x1, bbox_y1, bbox_w, bbox_h),
                    'hue_match_count': geo_match, 'hue_diffs': geo_diffs,
                    'verified': geo_match >= 18,
                    'grid_params': {
                        'origin': (bbox_x1 + cell_w/2, bbox_y1 + cell_h/2),
                        'col_spacing': cell_w, 'row_spacing': cell_h,
                        'patch_size': (cell_w, cell_h),
                    },
                    'detected_count': rows * cols,
                    'refinement': 'geometric_fallback',
                }

    return {
        'patches': patches,
        'coords': coords,
        'bbox': bbox,
        'hue_match_count': num_match,
        'hue_diffs': hue_diffs,
        'verified': num_match >= 18,
        'grid_params': {
            'origin': origin_final,
            'col_spacing': col_spacing_final,
            'row_spacing': row_spacing_final,
            'patch_size': (patch_w_base, patch_h_base),
        },
        'detected_count': rows * cols,
        'refinement': refinement_method,
    }


# ---------------------------------------------------------------------------
# Fallback: geometric grid from whole image
# ---------------------------------------------------------------------------

def _fallback_geometric(image, rows, cols):
    """Fallback: divide whole image into a rows×cols grid."""
    h, w = image.shape[:2]
    margin = int(min(w, h) * 0.04)
    bbox = (margin, margin, w - 2 * margin, h - 2 * margin)

    patch_h = (h - 2 * margin) // rows
    patch_w = (w - 2 * margin) // cols
    shrink = 0.20

    patches = []
    coords = []
    for r in range(rows):
        for c in range(cols):
            py = margin + r * patch_h + int(patch_h * shrink)
            px = margin + c * patch_w + int(patch_w * shrink)
            ph = int(patch_h * (1 - 2 * shrink))
            pw = int(patch_w * (1 - 2 * shrink))
            patches.append(image[py:py + ph, px:px + pw])
            coords.append((px, py, px + pw, py + ph))

    num_match, hue_diffs = _verify_hue(patches)
    return {
        'patches': patches,
        'coords': coords,
        'bbox': bbox,
        'hue_match_count': num_match,
        'hue_diffs': hue_diffs,
        'verified': num_match >= 18,
        'grid_params': {
            'origin': (float(margin + patch_w / 2), float(margin + patch_h / 2)),
            'col_spacing': float(patch_w),
            'row_spacing': float(patch_h),
            'patch_size': (patch_w, patch_h),
        },
        'detected_count': 0,
    }

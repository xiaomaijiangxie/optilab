"""
ColorChecker detection optimized for color accuracy analysis.

Separated from white-balance detector (color_detector.py). Key difference:
- Color detection (this file): saturation-weighted centroid refinement
  ensures each patch ROI is centered on the actual color block.
- White-balance (color_detector.py): geometric grid + local-variance,
  which works well for the 6 neutral gray patches.

Algorithm: reuses Steps 1-6 from color_detector.py, then replaces
Step 7 with saturation-weighted centering for each grid position.
"""

import cv2
import numpy as np

from .color_detector import (
    _find_candidates,
    _cluster_by_size,
    _deduplicate,
    _cluster_rows,
    _estimate_origin_1d,
    _assign_candidates_to_cells,
    _refit_grid_from_assignments,
    _refine_by_variance,
    _refine_single_color_roi,
    _verify_hue,
    _score_patches_by_lab,
    _projection_refine_patches,
    _fallback_geometric,
    extract_patches_from_coords,
)


def _refine_patch_coords_locally(image, coords):
    """Per-patch inward refinement (independent of color_detector module)."""
    refined = [_refine_single_color_roi(image, coord) for coord in coords]
    patches, clipped_coords = extract_patches_from_coords(image, refined)
    return patches, clipped_coords


def _saturation_weighted_center(sat_map, cx, cy, radius, h, w):
    """
    Refine (cx, cy) by computing the saturation-weighted centroid
    inside a local window. For achromatic patches (low sat sum),
    returns the original center unchanged.
    """
    y1 = max(0, int(cy - radius))
    y2 = min(h, int(cy + radius))
    x1 = max(0, int(cx - radius))
    x2 = min(w, int(cx + radius))
    if y2 <= y1 or x2 <= x1:
        return cx, cy

    region = sat_map[y1:y2, x1:x2].astype(np.float64)
    mean_sat = region.mean()
    total = region.sum()
    if mean_sat < 15.0 or total < 100.0:
        # Near-achromatic patch (gray/black/white) — saturation too
        # low to guide reliably, keep geometric center
        return cx, cy

    yy = np.arange(y1, y2, dtype=np.float64).reshape(-1, 1)
    xx = np.arange(x1, x2, dtype=np.float64).reshape(1, -1)
    new_cx = float(np.sum(xx * region) / total)
    new_cy = float(np.sum(yy * region) / total)

    # Clamp to avoid extreme jumps
    new_cx = float(np.clip(new_cx, cx - radius * 0.8, cx + radius * 0.8))
    new_cy = float(np.clip(new_cy, cy - radius * 0.8, cy + radius * 0.8))
    return new_cx, new_cy


def locate_colorchecker_color(image, rows=4, cols=6):
    """
    Auto-detect 24 ColorChecker patches with saturation-guided centering.

    Steps 1-6: identical to color_detector.locate_colorchecker
    Step 7: saturation-weighted centroid refinement (key improvement)
    Step 8: extract patches with 0.22 margin (tighter center crop)

    Returns same dict format as color_detector.locate_colorchecker.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()

    # Precompute saturation map for Step 7
    if image.ndim == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        sat_map = hsv[:, :, 1]
    else:
        sat_map = np.zeros((h, w), dtype=np.uint8)

    # --- Downsample for speed ---
    max_dim = 1500
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        small_gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                                interpolation=cv2.INTER_AREA)
        small_image = cv2.resize(image, (int(w * scale), int(h * scale)),
                                 interpolation=cv2.INTER_AREA)
    else:
        small_gray = gray
        small_image = image

    # --- Erosion parameters ---
    estimated_spacing = min(small_gray.shape[1] / 10, small_gray.shape[0] / 8)
    border_estimate = max(int(estimated_spacing * 0.04), 3)
    erosion_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (border_estimate * 2 + 1, border_estimate * 2 + 1))
    expand_px = border_estimate

    # === Step 1-3: Candidates ===
    candidates = _find_candidates(small_gray, small_image, erosion_kernel, expand_px)
    size_cluster = _cluster_by_size(candidates, rows * cols)
    deduped = _deduplicate(size_cluster)

    if len(deduped) < rows * 2:
        return _fallback_geometric(image, rows, cols)

    # --- Scale back to original coords ---
    inv_scale = 1.0 / scale
    original_candidates = [{
        'cx': c['cx'] * inv_scale, 'cy': c['cy'] * inv_scale,
        'w': c['w'] * inv_scale, 'h': c['h'] * inv_scale,
        'area': c['area'] * inv_scale * inv_scale,
        'rectangularity': c['rectangularity'],
    } for c in deduped]

    # === Step 4: Row clustering ===
    row_result = _cluster_rows(original_candidates, rows)
    if row_result is None:
        return _fallback_geometric(image, rows, cols)
    row_groups, row_y = row_result
    row_spacings = [row_y[i + 1] - row_y[i] for i in range(len(row_y) - 1)]
    row_spacing = float(np.median(row_spacings)) if row_spacings else float(h / rows)

    # === Step 5: Column spacing ===
    cx_all = np.array([c['cx'] for c in original_candidates])
    x_gaps = []
    for grp in row_groups:
        row_cx = np.sort(cx_all[grp])
        if len(row_cx) >= 2:
            x_gaps.extend(np.diff(row_cx).tolist())
    col_spacing = row_spacing
    if x_gaps:
        x_gaps_arr = np.array(x_gaps)
        small_gaps = x_gaps_arr[x_gaps_arr < row_spacing * 1.5]
        if len(small_gaps) >= 3:
            col_spacing = float(np.median(small_gaps))

    # === Step 6: Grid origin ===
    cx_all = np.array([c['cx'] for c in original_candidates], dtype=np.float64)
    cy_all = np.array([c['cy'] for c in original_candidates], dtype=np.float64)
    origin_x = _estimate_origin_1d(cx_all, col_spacing, cols, w)
    origin_y = _estimate_origin_1d(cy_all, row_spacing, rows, h)

    assignments = _assign_candidates_to_cells(
        original_candidates, row_groups, origin_x, origin_y,
        col_spacing, row_spacing, rows, cols)
    (origin_x, origin_y, col_spacing_final, row_spacing_final,
     patch_w_base, patch_h_base) = _refit_grid_from_assignments(
        assignments, origin_x, origin_y, col_spacing, row_spacing, rows, cols)

    # --- Fix grid shift: if col 0 / row 0 is off-screen but room exists on
    #     the other side, the candidates were wrongly offset by one slot.
    #     Correct origin and redo assignment so column indices match. ---
    need_reassign = False
    rightmost_x = origin_x + (cols - 1) * col_spacing_final
    if origin_x < -0.15 * col_spacing_final and (rightmost_x + col_spacing_final) < w * 0.98:
        origin_x += col_spacing_final
        need_reassign = True
    bottommost_y = origin_y + (rows - 1) * row_spacing_final
    if origin_y < -0.15 * row_spacing_final and (bottommost_y + row_spacing_final) < h * 0.98:
        origin_y += row_spacing_final
        need_reassign = True

    if need_reassign:
        # Redo assignment with corrected origin so cell indices are consistent
        assignments = _assign_candidates_to_cells(
            original_candidates, row_groups, origin_x, origin_y,
            col_spacing_final, row_spacing_final, rows, cols)
        # Refit again to refine origin from new assignments
        (origin_x, origin_y, col_spacing_final, row_spacing_final,
         patch_w_base, patch_h_base) = _refit_grid_from_assignments(
            assignments, origin_x, origin_y, col_spacing_final, row_spacing_final, rows, cols)

    origin_x = float(np.clip(origin_x, -0.1 * col_spacing_final,
                             w - (cols - 0.9) * col_spacing_final))
    origin_y = float(np.clip(origin_y, -0.1 * row_spacing_final,
                             h - (rows - 0.9) * row_spacing_final))

    # === Step 7: Saturation-weighted grid centering ===
    variance_radius = min(col_spacing_final, row_spacing_final) * 0.12
    sat_radius = int(0.30 * min(col_spacing_final, row_spacing_final))

    grid_positions = {}
    for r in range(rows):
        for c in range(cols):
            pred_cx = origin_x + c * col_spacing_final
            pred_cy = origin_y + r * row_spacing_final
            assigned = assignments.get((r, c))

            if assigned is not None:
                cand = assigned['candidate']
                base_cx = float(cand['cx'])
                base_cy = float(cand['cy'])
                cell_w = min(float(cand['w']), patch_w_base * 1.05)
                cell_h = min(float(cand['h']), patch_h_base * 1.05)
            else:
                base_cx, base_cy = _refine_by_variance(
                    gray, pred_cx, pred_cy, variance_radius)
                cell_w = patch_w_base
                cell_h = patch_h_base

            # Key: pull center toward saturated region
            refined_cx, refined_cy = _saturation_weighted_center(
                sat_map, base_cx, base_cy, sat_radius, h, w)

            grid_positions[(r, c)] = {
                'cx': refined_cx, 'cy': refined_cy,
                'w': cell_w, 'h': cell_h,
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
    bbox = (int(min(all_x1)), int(min(all_y1)),
            int(max(all_x2) - min(all_x1)), int(max(all_y2) - min(all_y1)))

    # === Step 8: Extract patches (tighter margin for color accuracy) ===
    margin = 0.22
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

    # Try projection refinement as well
    projection_result = _projection_refine_patches(
        image, bbox, coords, rows, cols, margin_ratio=0.22)
    refinement = 'saturation'
    if projection_result is not None:
        proj_match = projection_result['hue_match_count']
        if proj_match > num_match:
            patches = projection_result['patches']
            coords = projection_result['coords']
            bbox = projection_result['bbox']
            num_match = proj_match
            hue_diffs = projection_result['hue_diffs']
            refinement = 'saturation+projection'

    # Geometric fallback if hue still poor
    if num_match < 18 and all_x1:
        bbox_x1 = int(np.percentile(all_x1, 5))
        bbox_y1 = int(np.percentile(all_y1, 5))
        bbox_x2 = int(np.percentile(all_x2, 95))
        bbox_y2 = int(np.percentile(all_y2, 95))
        bbox_w, bbox_h = bbox_x2 - bbox_x1, bbox_y2 - bbox_y1
        if bbox_w > 60 and bbox_h > 40:
            cell_w, cell_h = bbox_w / cols, bbox_h / rows
            geo_patches, geo_coords = [], []
            for rr in range(rows):
                for cc in range(cols):
                    gcx = bbox_x1 + (cc + 0.5) * cell_w
                    gcy = bbox_y1 + (rr + 0.5) * cell_h
                    gpw = int(cell_w * 0.66)
                    gph = int(cell_h * 0.66)
                    gpx = max(0, int(gcx - gpw / 2))
                    gpy = max(0, int(gcy - gph / 2))
                    gpw = max(1, min(gpw, w - gpx))
                    gph = max(1, min(gph, h - gpy))
                    geo_patches.append(image[gpy:gpy + gph, gpx:gpx + gpw])
                    geo_coords.append((gpx, gpy, gpx + gpw, gpy + gph))
            geo_match, geo_diffs = _verify_hue(geo_patches)
            if geo_match > num_match:
                return {
                    'patches': geo_patches, 'coords': geo_coords,
                    'bbox': (bbox_x1, bbox_y1, bbox_w, bbox_h),
                    'hue_match_count': geo_match, 'hue_diffs': geo_diffs,
                    'verified': geo_match >= 18,
                    'grid_params': {
                        'origin': (bbox_x1 + cell_w / 2, bbox_y1 + cell_h / 2),
                        'col_spacing': cell_w, 'row_spacing': cell_h,
                        'patch_size': (cell_w, cell_h),
                    },
                    'detected_count': rows * cols,
                }

    origin_final = (grid_positions[(0, 0)]['cx'], grid_positions[(0, 0)]['cy'])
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
        'refinement': refinement,
    }


def refine_detection_for_color(image, detection, rows=4, cols=6):
    """Color-only refinement using the detected grid (preserves spacing).

    Unlike the bbox-uniform search in color_detector.refine_detection_for_color,
    this version only shifts the origin of the detected grid by small amounts
    and adjusts the extraction margin, so it cannot move patches far from
    their candidate-detected positions.
    """
    patches = detection.get('patches', [])
    coords = detection.get('coords', [])
    bbox = detection.get('bbox', None)
    grid_params = detection.get('grid_params')
    if bbox is None or len(patches) != rows * cols or grid_params is None:
        return detection

    base_score, base_lab_diffs = _score_patches_by_lab(patches)
    base_hue = int(detection.get('hue_match_count', 0))
    base_local_patches, base_local_coords = _refine_patch_coords_locally(image, coords)
    base_local_score, base_local_lab_diffs = _score_patches_by_lab(base_local_patches)
    base_local_hue, base_local_hue_diffs = _verify_hue(base_local_patches)

    h_img, w_img = image.shape[:2]
    origin_x, origin_y = grid_params['origin']
    col_sp = grid_params['col_spacing']
    row_sp = grid_params['row_spacing']
    pw, ph = grid_params['patch_size']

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
    # Local-refined initial might already be better
    if np.isfinite(base_local_score) and (
        base_local_score + 0.10 < best['score']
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

    # Grid-aware search: only shift origin, keep detected spacing
    shift_fractions = [-0.025, -0.012, 0.0, 0.012, 0.025]
    margin_ratios = [0.16, 0.18, 0.20, 0.22, 0.25]
    min_hue = max(14, base_hue - 1)

    for dx_frac in shift_fractions:
        for dy_frac in shift_fractions:
            for margin in margin_ratios:
                dx = int(round(col_sp * dx_frac))
                dy = int(round(row_sp * dy_frac))
                ox = origin_x + dx
                oy = origin_y + dy
                cand_coords = []
                valid = True
                for r in range(rows):
                    for c in range(cols):
                        cx = ox + c * col_sp
                        cy = oy + r * row_sp
                        half_w = int(pw * (1 - margin) / 2)
                        half_h = int(ph * (1 - margin) / 2)
                        px0 = int(round(cx)) - half_w
                        py0 = int(round(cy)) - half_h
                        px1 = int(round(cx)) + half_w
                        py1 = int(round(cy)) + half_h
                        if px0 < 0 or py0 < 0 or px1 > w_img or py1 > h_img:
                            valid = False
                            break
                        cand_coords.append((px0, py0, px1, py1))
                    if not valid:
                        break
                if not valid or len(cand_coords) != rows * cols:
                    continue

                cand_patches, cand_clipped = extract_patches_from_coords(image, cand_coords)
                ref_patches, ref_coords = _refine_patch_coords_locally(image, cand_clipped)
                cand_hue, cand_hue_diffs = _verify_hue(ref_patches)
                if cand_hue < min_hue:
                    continue
                cand_score, cand_lab_diffs = _score_patches_by_lab(ref_patches)
                if not np.isfinite(cand_score):
                    continue
                if (cand_score + 0.30 < best['score']) or (
                    abs(cand_score - best['score']) <= 0.25 and cand_hue > best['hue_match']
                ):
                    grid_bbox = (
                        int(ox - pw / 2),
                        int(oy - ph / 2),
                        int((cols - 1) * col_sp + pw),
                        int((rows - 1) * row_sp + ph),
                    )
                    best = {
                        'bbox': grid_bbox,
                        'coords': ref_coords,
                        'patches': ref_patches,
                        'score': float(cand_score),
                        'lab_diffs': cand_lab_diffs,
                        'hue_match': int(cand_hue),
                        'hue_diffs': cand_hue_diffs,
                        'margin_ratio': float(margin),
                        'method': 'grid_refine',
                    }

    improved = (best['score'] + 0.3 < base_score) or (best['hue_match'] > base_hue)
    updated = dict(detection)
    updated['base_color_lab_score'] = float(base_score)
    updated['base_color_hue_match'] = int(base_hue)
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

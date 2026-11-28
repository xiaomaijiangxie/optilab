"""
White-balance ColorChecker detection.

Separated from color_detector.locate_colorchecker (used by color analysis).
Same candidate/contour detection pipeline, but with the origin-shift fix
needed for images where only 5 of 6 columns are detected as candidates
(common when the 6th column has low contrast against its border).

The white-balance module only needs the 6 neutral gray patches (#19-24),
so this detector focuses on returning a robust 4x6 grid origin and spacing
without the Lab-guided refinement used by the color module.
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
    _verify_hue,
    _projection_refine_patches,
    _fallback_geometric,
)


def locate_colorchecker_wb(image, rows=4, cols=6):
    """
    Auto-detect 24 ColorChecker patches for white-balance analysis.

    Pipeline:
      1. Detect rectangular candidates via multi-method thresholding + erosion
      2. Cluster by size, deduplicate
      3. Cluster y-coordinates into 4 row groups
      4. Estimate col_spacing (preferring detected small x-gaps)
      5. Compute grid origin; fix off-screen origins by shifting in
         a valid direction
      6. Re-assign candidates to cells with the corrected origin
      7. Generate 24 grid positions, refine unassigned cells by variance
      8. Extract patches and verify by hue matching
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) \
        if image.ndim == 3 else image.copy()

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

    # === Step 6: Grid origin (with off-screen shift correction) ===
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

    # --- Fix off-screen origin: if col 0 / row 0 is off-screen but room
    #     exists on the other side, the candidates were wrongly offset
    #     by one slot. Shift origin and re-assign. ---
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
        assignments = _assign_candidates_to_cells(
            original_candidates, row_groups, origin_x, origin_y,
            col_spacing_final, row_spacing_final, rows, cols)
        (origin_x, origin_y, col_spacing_final, row_spacing_final,
         patch_w_base, patch_h_base) = _refit_grid_from_assignments(
            assignments, origin_x, origin_y, col_spacing_final,
            row_spacing_final, rows, cols)

    origin_x = float(np.clip(origin_x, -0.1 * col_spacing_final,
                             w - (cols - 0.9) * col_spacing_final))
    origin_y = float(np.clip(origin_y, -0.1 * row_spacing_final,
                             h - (rows - 0.9) * row_spacing_final))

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
                    gray, pred_cx, pred_cy, search_radius)
                cell_w = patch_w_base
                cell_h = patch_h_base
                interpolated = True
            grid_positions[(r, c)] = {
                'cx': refined_cx, 'cy': refined_cy,
                'w': cell_w, 'h': cell_h, 'interpolated': interpolated,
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
            int(max(all_x2) - min(all_x1)),
            int(max(all_y2) - min(all_y1)))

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
        image, bbox, coords, rows, cols, margin_ratio=0.18)
    refinement_method = 'candidate'
    if projection_result is not None:
        proj_match = projection_result['hue_match_count']
        if proj_match > num_match:
            patches = projection_result['patches']
            coords = projection_result['coords']
            bbox = projection_result['bbox']
            num_match = proj_match
            hue_diffs = projection_result['hue_diffs']
            refinement_method = 'candidate+projection'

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
        'refinement': refinement_method,
    }

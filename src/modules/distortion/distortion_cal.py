"""
Distortion measurement module (grid method).

Equivalent to MATLAB's distortion.m.
Measures radial distortion parameter k1 and SMIA TV distortion
from an image containing a grid pattern (black lines on white background).

Algorithm pipeline:
  1. Grayscale conversion
  2. Binarization (MATLAB-compatible: threshold = 0.5*(max + min))
  3. Morphological cleanup (dilate → erode → remove small objects)
  4. Grid intersection detection (vertical + horizontal line centers)
  5. Coordinate centering
  6. Bounded straightness optimization for k1
  7. SMIA TV distortion calculation
"""

import numpy as np
import cv2
from scipy.optimize import brentq, minimize_scalar
from skimage.morphology import remove_small_objects


def _findcenter(data: np.ndarray, val: float, tol: int = 2) -> np.ndarray:
    """
    Find center indices of contiguous segments equal to val.

    Equivalent to MATLAB's findcenter.m.
    Scans a 1D array for runs of the specified value, computes the midpoint,
    filters runs shorter than tol, and suppresses noise (spurious close centers).

    Args:
        data: 1D input array.
        val: Value to search for.
        tol: Minimum run length (default: 2).

    Returns:
        centers: Array of integer center indices.
    """
    flag = False
    centers = []
    n1 = 0
    n = 0

    for n in range(len(data)):
        if data[n] == val:
            if not flag:
                flag = True
                n1 = n
        else:
            if flag:
                n2 = n - 1
                loc = round((n1 + n2) / 2)
                if n2 - n1 >= tol:
                    centers.append(int(loc))
                    # Noise suppression: remove if too close to previous
                    if len(centers) > 2:
                        dis1 = centers[-1] - centers[-2]
                        dis2 = centers[-2] - centers[-3]
                        if dis1 < dis2 * 0.6:
                            centers.pop(-1)
                flag = False

    # Handle trailing run
    if flag:
        n2 = n
        loc = round((n1 + n2) / 2)
        if n2 - n1 >= tol:
            centers.append(int(loc))

    return np.array(centers, dtype=int)


def _detect_grid_points(binary: np.ndarray):
    """
    Detect vertical and horizontal grid line intersection points.

    Equivalent to MATLAB distortion.m grid detection section (lines 39-99).

    Approach:
      - Sum columns → threshold > mean → find columns with dark lines
      - For each such column, find centers of 0-runs (dark gaps)
      - Same for rows → horizontal lines

    Returns:
        ver_x: (n_rows, n_cols) intersection x-coordinates in ROI coords
        ver_y: (n_cols,) column positions
        hor_x: (n_rows,) row positions  
        hor_y: (n_rows, n_cols) intersection y-coordinates in ROI coords
        None for each if detection fails.
    """
    temp = binary.astype(np.float64)

    # --- Vertical lines ---
    # dark=1, white=0. Dark columns → HIGH sum.
    # Find gaps BETWEEN dark columns: blin > mean gives True for dark columns,
    # then _findcenter(blin, 0) finds centers of white gaps between them.
    col_sums = np.sum(temp, axis=0)
    blin = col_sums > np.mean(col_sums)      # True = dark columns
    ver_y_candidates = _findcenter(blin.astype(float), 0)  # centers of 0-runs (white gaps)

    ver_x = None
    ver_y = []
    for col_idx in ver_y_candidates:
        if col_idx >= temp.shape[1]:
            continue
        col_data = temp[:, col_idx]
        # In a white-gap column, look for 0-runs (gaps between horizontal dark line crossings)
        points = _findcenter(col_data, 0)
        if len(points) == 0:
            continue

        if ver_x is None:
            ver_x = points.reshape(-1, 1).astype(np.float64)
        else:
            # Match point counts: trim extra / remove missing
            while len(points) < ver_x.shape[0]:
                dup = abs(np.mean(ver_x[0, :]) - points[0])
                ddown = abs(np.mean(ver_x[-1, :]) - points[-1])
                if dup > ddown:
                    ver_x = ver_x[1:, :]
                else:
                    ver_x = ver_x[:-1, :]

            while len(points) > ver_x.shape[0]:
                dup = abs(np.mean(ver_x[0, :]) - points[0])
                ddown = abs(np.mean(ver_x[-1, :]) - points[-1])
                if dup > ddown:
                    points = points[1:]
                else:
                    points = points[:-1]

            ver_x = np.hstack([ver_x, points.reshape(-1, 1)])
        ver_y.append(float(col_idx))

    ver_y = np.array(ver_y)

    # --- Horizontal lines ---
    # dark=1, white=0. Dark rows → HIGH sum.
    # Find gaps BETWEEN dark rows.
    row_sums = np.sum(temp, axis=1)
    bcol = row_sums > np.mean(row_sums)       # True = dark rows
    hor_x_candidates = _findcenter(bcol.astype(float), 0)  # centers of 0-runs (white gaps)

    hor_y = None
    hor_x = []
    for row_idx in hor_x_candidates:
        if row_idx >= temp.shape[0]:
            continue
        row_data = temp[row_idx, :]
        # In a white-gap row, look for 0-runs (gaps between vertical dark line crossings)
        points = _findcenter(row_data, 0)
        if len(points) == 0:
            continue

        if hor_y is None:
            hor_y = points.reshape(1, -1).astype(np.float64)
        else:
            while len(points) < hor_y.shape[1]:
                dleft = abs(np.mean(hor_y[:, 0]) - points[0])
                dright = abs(np.mean(hor_y[:, -1]) - points[-1])
                if dleft > dright:
                    hor_y = hor_y[:, 1:]
                else:
                    hor_y = hor_y[:, :-1]

            while len(points) > hor_y.shape[1]:
                dleft = abs(np.mean(hor_y[:, 0]) - points[0])
                dright = abs(np.mean(hor_y[:, -1]) - points[-1])
                if dleft > dright:
                    points = points[1:]
                else:
                    points = points[:-1]

            hor_y = np.vstack([hor_y, points.reshape(1, -1)])
        hor_x.append(float(row_idx))

    hor_x = np.array(hor_x)

    # --- Filter edge-incomplete lines ---
    if ver_x is not None and len(ver_y) > 0:
        min_pts = max(3, ver_x.shape[0] // 3)
        valid = []
        for i in range(ver_x.shape[1]):
            col_pts = ver_x[:, i]
            nz = np.count_nonzero(col_pts)
            # Check not all zero and enough non-zero points
            if nz >= min_pts and not np.all(col_pts == 0):
                valid.append(i)
        if valid:
            ver_x = ver_x[:, valid]
            ver_y = ver_y[valid]
        else:
            ver_x = None
            ver_y = np.array([])

    if hor_y is not None and len(hor_x) > 0:
        min_pts = max(3, hor_y.shape[1] // 3)
        valid = []
        for i in range(hor_y.shape[0]):
            row_pts = hor_y[i, :]
            nz = np.count_nonzero(row_pts)
            if nz >= min_pts and not np.all(row_pts == 0):
                valid.append(i)
        if valid:
            hor_y = hor_y[valid, :]
            hor_x = hor_x[valid]
        else:
            hor_y = None
            hor_x = np.array([])

    return ver_x, ver_y, hor_x, hor_y


def _apply_distance_weighting(ver_x, ver_y, hor_x, hor_y, decay=0.8):
    """
    Apply distance-based weighting (outer lines weighted less).

    Equivalent to MATLAB distortion.m weighting (lines 119-135).
    Weight starts at 1 at center, decays by `decay` per layer outward.

    Modifies arrays in-place; returns them for convenience.
    """
    if ver_x is not None and ver_x.size > 0:
        n_rows, n_cols = ver_x.shape
        for j in range(n_cols):
            w = 1.0
            for m in range(n_rows // 2):
                ver_x[m, j] *= w
                ver_x[n_rows - 1 - m, j] *= w
                w *= decay

    if hor_y is not None and hor_y.size > 0:
        n_rows, n_cols = hor_y.shape
        for i in range(n_rows):
            w = 1.0
            for m in range(n_cols // 2):
                hor_y[i, m] *= w
                hor_y[i, n_cols - 1 - m] *= w
                w *= decay

    return ver_x, ver_y, hor_x, hor_y


def _e_cal(k1, xd, yd, xm, ym):
    """
    Compute straightness error for a single line after distortion correction.

    Equivalent to MATLAB's e_cal.m.

    Model: scale = 1 + 4*k1*(xd² + yd²)/(xm² + ym²)
    Corrected: xu = scale * xd, yu = scale * yd
    Then fit an orthogonal least-squares line and compute squared perpendicular distances.

    Args:
        k1: Radial distortion coefficient.
        xd, yd: Coordinates of points on the distorted line (1D arrays, same length).
        xm, ym: Full image dimensions (width, height).

    Returns:
        e: Sum of squared perpendicular distances, normalized by (k²+1).
    """
    if len(xd) != len(yd):
        raise ValueError(f"xd ({len(xd)}) and yd ({len(yd)}) must have same length")

    # Apply distortion correction
    scale = 1 + 4 * k1 * (xd ** 2 + yd ** 2) / (xm ** 2 + ym ** 2)
    xu = scale * xd
    yu = scale * yd

    # Orthogonal line fit treats vertical and horizontal lines equally.
    points = np.column_stack((xu, yu))
    if len(points) < 3 or not np.all(np.isfinite(points)):
        raise ValueError("网格点不足或包含无效值")
    centered = points - points.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(centered.T @ centered)
    if eigenvalues[-1] < 1e-10:
        raise ValueError("网格点重合，直线拟合退化")
    return max(float(eigenvalues[0]), 0.0)


def _e_all(k1, ver_x, ver_y, hor_x, hor_y, xm, ym):
    """
    Compute total distortion error across all grid lines.

    Equivalent to MATLAB's e_all.m.

    Returns:
        e_global: Sum of straightness errors across all lines.
    """
    e_global = 0.0

    # Horizontal lines (using vertical detection data)
    if ver_x is not None:
        nlin = ver_x.shape[0]
        yd = ver_y
        for num in range(nlin):
            xd = ver_x[num, :]
            e_global += _e_cal(k1, xd, yd, xm, ym)

    # Vertical lines (using horizontal detection data)
    if hor_y is not None:
        ncol = hor_y.shape[1]
        xd = hor_x
        for num in range(ncol):
            yd = hor_y[:, num]
            e_global += _e_cal(k1, xd, yd, xm, ym)

    return e_global


def _solve_cubic_real(k1, rhs):
    """Return the positive root on the branch continuous from k1=0.

    For negative k1 the cubic can have two positive roots. Only the
    smaller root belongs to the increasing, physically continuous branch.
    """
    if not np.isfinite(k1) or not np.isfinite(rhs) or rhs < 0:
        return None
    if rhs == 0:
        return 0.0
    if k1 == 0:
        return float(rhs)
    f = lambda x: k1 * x**3 + x - rhs
    if k1 < 0:
        turning = np.sqrt(-1.0 / (3.0 * k1))
        if f(turning) < -1e-12:
            return None
        if abs(f(turning)) <= 1e-12:
            return float(turning)
        return float(brentq(f, 0.0, turning))
    return float(brentq(f, 0.0, rhs))


def _compute_tv_distortion(k1):
    """Return SMIA TV distortion, or None if the model has no valid root."""
    r1 = _solve_cubic_real(k1, 1.0)
    r2 = _solve_cubic_real(k1, np.sqrt(0.5))
    if r1 is None or r2 is None or r2 <= 0:
        return None
    return float((r1 * np.sqrt(0.5) - r2) / r2)


def _measure_distortion_projection(img: np.ndarray, roi: tuple = None) -> dict:
    """
    Measure lens distortion from a grid pattern image.

    Args:
        img: Input RGB image, (H, W, 3) uint8.
        roi: Optional (x, y, w, h) in full-image coords. If None, uses full image.

    Returns:
        dict:
            success: bool
            message: str
            metrics:
                k1: float — radial distortion coefficient
                tv_distortion: float — SMIA TV distortion (fraction)
                reprojection_rms: float — RMS reprojection error (pixels)
            intermediate: dict of debug data for visualization
                gray, binary, binary_cleaned, ver_x/ver_y/hor_x/hor_y (centered+weighted),
                ver_x_raw/ver_y_raw/hor_x_raw/hor_y_raw (full-image coords),
                roi_offset, xm, ym
            error: str (on failure)
    """
    xm = img.shape[1]  # width  
    ym = img.shape[0]  # height

    # 1. Extract ROI
    if roi is not None:
        rx, ry, rw, rh = roi
        I = img[ry:ry+rh, rx:rx+rw].copy()
        roi_offset = (rx, ry)
    else:
        I = img.copy()
        roi_offset = (0, 0)

    # 2. Convert to grayscale
    if I.ndim == 3:
        gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)
    else:
        gray = I.copy()

    # 3. Binarize: MATLAB uses threshold = 0.5*(max + min)
    #    Black lines = 1, White background = 0
    gray_f = gray.astype(np.float64)
    th = 0.5 * (np.max(gray_f) + np.min(gray_f))
    binary = (gray_f < th).astype(np.uint8)
    binary_bool = binary.astype(bool)

    # 4. Morphological cleanup: dilate → erode → remove small objects
    kernel = np.array([[0, 1, 0],
                       [1, 1, 1],
                       [0, 1, 0]], dtype=np.uint8)
    cleaned = cv2.dilate(binary, kernel)
    cleaned = cv2.erode(cleaned, kernel)
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=FutureWarning)
        cleaned_bool = remove_small_objects(cleaned.astype(bool), min_size=10)
    cleaned = cleaned_bool.astype(np.uint8)

    # 5. Crop to center region if ROI not provided (avoids border/scene edges)
    if roi is None:
        # Take central 80% of image (grid target is typically centered)
        margin_x = int(xm * 0.10)
        margin_y = int(ym * 0.10)
        rx, ry = margin_x, margin_y
        rw, rh = xm - 2 * margin_x, ym - 2 * margin_y
        I = I[ry:ry+rh, rx:rx+rw].copy()
        roi_offset = (roi_offset[0] + rx, roi_offset[1] + ry)
        gray = gray[ry:ry+rh, rx:rx+rw]
        binary = binary[ry:ry+rh, rx:rx+rw]
        cleaned_bool = cleaned_bool[ry:ry+rh, rx:rx+rw]
        cleaned = cleaned_bool.astype(np.uint8)

    # 6. Detect grid points
    ver_x, ver_y, hor_x, hor_y = _detect_grid_points(cleaned_bool)

    if ver_x is None or hor_y is None:
        return {
            'success': False,
            'message': '无法检测到网格图案',
            'error': '无法检测到网格图案。请确保图像包含黑色网格线在白色背景上的标准网格测试图。',
            'metrics': {'k1': None, 'smia_tv_pct': None, 'tv_distortion': None,
                        'distortion_type': None, 'reprojection_rms': None,
                        'n_vertical_lines': 0, 'n_horizontal_lines': 0, 'n_points': 0},
            'intermediate': {
                'gray': gray,
                'binary_raw': binary,
                'binary': cleaned,
                'xm': xm, 'ym': ym,
                'roi_offset': roi_offset,
            },
        }

    # 6. Save raw coordinates (full-image coords, for visualization)
    ver_x_raw = ver_x.copy() + roi_offset[1]
    ver_y_raw = ver_y.copy() + roi_offset[0]
    hor_x_raw = hor_x.copy() + roi_offset[1]
    hor_y_raw = hor_y.copy() + roi_offset[0]

    # 7. Center coordinates relative to full image center
    # Detector names follow matrix coordinates: *_x are row (y) values,
    # *_y are column (x) values. Center each on its own image axis.
    row_center = 0.5 * ym - roi_offset[1]
    col_center = 0.5 * xm - roi_offset[0]

    ver_x_c = ver_x - row_center
    ver_y_c = ver_y - col_center
    hor_x_c = hor_x - row_center
    hor_y_c = hor_y - col_center

    # Coordinate values must not be weighted: doing so bends straight lines.
    ver_x_w, ver_y_w, hor_x_w, hor_y_w = ver_x_c, ver_y_c, hor_x_c, hor_y_c
    n_pts = ver_x_w.size + hor_y_w.size

    def failed(reason):
        return {
            'success': False, 'message': reason, 'error': reason,
            'metrics': {'k1': None, 'smia_tv_pct': None, 'tv_distortion': None,
                        'distortion_type': None, 'reprojection_rms': None,
                        'n_vertical_lines': len(ver_y_w),
                        'n_horizontal_lines': len(hor_x_w), 'n_points': int(n_pts)},
            'intermediate': {'gray': gray, 'binary_raw': binary, 'binary': cleaned,
                             'xm': xm, 'ym': ym, 'roi_offset': roi_offset},
        }

    # At least three sampled points per line and several lines in both directions
    # are needed to identify curvature rather than merely connect two points.
    if min(ver_x_w.shape + hor_y_w.shape) < 3:
        return failed('网格点不足，无法可靠拟合畸变')
    try:
        def objective(k):
            return _e_all(k, ver_x_w, ver_y_w, hor_x_w, hor_y_w, xm, ym)

        result = minimize_scalar(objective, bounds=(-1.0, 1.0), method='bounded',
                                 options={'xatol': 1e-10})
        k1 = float(result.x)
        if (not result.success or not np.isfinite(k1) or
                not np.isfinite(result.fun) or abs(k1) >= 0.999):
            return failed('畸变拟合失败或超出拟合范围')
        # A flat objective carries no information about distortion.
        if max(objective(k1 - 0.01), objective(k1 + 0.01)) - result.fun < 1e-8:
            return failed('网格拟合退化，无法确定畸变')
        tv = _compute_tv_distortion(k1)
        if tv is None or not np.isfinite(tv):
            return failed('拟合结果无法计算有效的电视畸变')
        rms_error = np.sqrt(result.fun / n_pts)
    except (ValueError, FloatingPointError, OverflowError):
        return failed('网格拟合无效，无法计算畸变')

    return {
        'success': True,
        'message': f'畸变测量完成: k1={k1:.6f}, TV={tv*100:.3f}%',
        'metrics': {
            'k1': k1,
            'smia_tv_pct': tv * 100,
            'tv_distortion': tv,
            'distortion_type': 'pincushion' if tv > 1e-6 else ('barrel' if tv < -1e-6 else 'none'),
            'reprojection_rms': float(rms_error),
            'n_vertical_lines': len(ver_y_w) if ver_y_w is not None else 0,
            'n_horizontal_lines': len(hor_x_w) if hor_x_w is not None else 0,
            'n_points': int(n_pts),
        },
        'intermediate': {
            'gray': gray,
            'binary_raw': binary,
            'binary': cleaned,
            # Centered + weighted points
            'ver_x': ver_x_w,
            'ver_y': ver_y_w,
            'hor_x': hor_x_w,
            'hor_y': hor_y_w,
            # Centered but UN-weighted (for correction display)
            'ver_x_c': ver_x_c,
            'ver_y_c': ver_y_c,
            'hor_x_c': hor_x_c,
            'hor_y_c': hor_y_c,
            # Full-image raw coordinates
            'ver_x_raw': ver_x_raw,
            'ver_y_raw': ver_y_raw,
            'hor_x_raw': hor_x_raw,
            'hor_y_raw': hor_y_raw,
            'roi_offset': roi_offset,
            'xm': xm,
            'ym': ym,
            'k1': k1,
        },
    }




def measure_distortion(img: np.ndarray, roi: tuple = None) -> dict:
    result = _measure_distortion_projection(img, roi=roi)
    if result['success'] or roi is not None:
        return result
    from .cell_grid import measure_cells
    candidate = measure_cells(img)
    return candidate if candidate is not None else result

def analyze(image, output_dir=None, **params):
    """Unified interface for distortion measurement.

    Args:
        image: np.ndarray, (H,W,3) RGB uint8.
        output_dir: str or None, directory for diagnostic plots.
        **params: passed through (e.g. roi=tuple).

    Returns:
        {'success', 'message', 'metrics', 'plots'}
        metrics: {k1, smia_tv_pct, distortion_type, reprojection_rms,
                  n_vertical_lines, n_horizontal_lines, n_points}
    """
    roi = params.pop('roi', None)
    result = measure_distortion(image, roi=roi)

    plots = {}
    if output_dir and result['success'] and result['metrics'].get('grid_method') == 'cell_centers':
        from .cell_grid import visualize_cells
        plots = visualize_cells(result, output_dir)
    elif output_dir and result['success']:
        from .visualize import visualize_distortion
        visualize_distortion(result, output_dir)
        plots = {
            '01_binarization': f'{output_dir}/01_binarization.png',
            '02_grid_detection': f'{output_dir}/02_grid_detection.png',
            '03_correction': f'{output_dir}/03_correction_comparison.png',
            '04_diagnostic': f'{output_dir}/04_diagnostic_panel.png',
        }

    return {
        'success': result['success'],
        'message': result.get('message', ''),
        'metrics': result['metrics'],
        'plots': plots,
    }

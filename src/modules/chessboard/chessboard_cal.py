"""
Chessboard camera calibration module.

Based on MATLAB's figure_CaliProcess.m (Zhang's method).
Uses OpenCV's built-in calibration to detect chessboard corners,
estimate camera intrinsics, and undistort images.
"""

import numpy as np
import cv2


def normalize_board_size(board_size):
    """Return board_size as a validated (cols, rows) tuple of ints."""
    cols, rows = board_size
    return int(cols), int(rows)


def _detect_chessboard(gray, board_size):
    cols, rows = board_size
    flags = 0
    if hasattr(cv2, "CALIB_CB_ADAPTIVE_THRESH"):
        flags |= cv2.CALIB_CB_ADAPTIVE_THRESH
    if hasattr(cv2, "CALIB_CB_NORMALIZE_IMAGE"):
        flags |= cv2.CALIB_CB_NORMALIZE_IMAGE
    if hasattr(cv2, "CALIB_CB_FAST_CHECK"):
        flags |= cv2.CALIB_CB_FAST_CHECK

    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        try:
            sb_flags = 0
            if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
                sb_flags |= cv2.CALIB_CB_EXHAUSTIVE
            if hasattr(cv2, "CALIB_CB_ACCURACY"):
                sb_flags |= cv2.CALIB_CB_ACCURACY
            found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), sb_flags)
        except Exception:
            found = False
            corners = None
    return found, corners


def _try_board_sizes(gray, board_size):
    cols, rows = board_size
    candidates = [
        (cols, rows),
        (rows, cols),
        (max(cols - 1, 1), rows),
        (cols, max(rows - 1, 1)),
        (max(rows - 1, 1), cols),
        (rows, max(cols - 1, 1)),
    ]
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        found, corners = _detect_chessboard(gray, candidate)
        if found and corners is not None:
            return candidate, corners
    return None, None


def calibrate_camera(images, board_size=(9, 6), square_size_mm=30.0):
    """
    Perform camera calibration from multiple chessboard images.

    Uses Zhang's method via OpenCV's cv2.calibrateCamera.

    Args:
        images: list of np.ndarray, each (H, W, 3) RGB uint8.
        board_size: tuple (inner_cols, inner_rows) of the chessboard.
        square_size_mm: physical size of each square in mm.

    Returns:
        dict with keys:
            success: bool
            message: str
            camera_matrix: 3x3 np.ndarray (fx, fy, cx, cy) or None
            dist_coeffs: np.ndarray [k1, k2, p1, p2, k3] or None
            rms_error: float or None
            rvecs: list of rotation vectors or None
            tvecs: list of translation vectors or None
            obj_points: list of 3D world points
            img_points: list of 2D image points
            used_images: int - number of images where chessboard was found
            total_images: int - number of images provided
            image_size: tuple (width, height) or None
    """
    cols, rows = normalize_board_size(board_size)

    obj_points = []
    img_points = []
    img_shape = None
    detection_debug = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for index, img in enumerate(images):
        if img is None or img.size == 0:
            detection_debug.append(f"image {index + 1}: empty")
            continue

        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        img_shape = gray.shape[::-1]
        found_size, corners = _try_board_sizes(gray, (cols, rows))
        if found_size and corners is not None:
            found_cols, found_rows = found_size
            if corners.dtype != np.float32:
                corners = corners.astype(np.float32)
            if corners.ndim == 2:
                corners = corners.reshape(-1, 1, 2)
            if corners.shape[0] == found_cols * found_rows:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objp = np.zeros((found_cols * found_rows, 3), np.float32)
            objp[:, :2] = np.mgrid[0:found_cols, 0:found_rows].T.reshape(-1, 2)
            objp *= square_size_mm
            obj_points.append(objp)
            img_points.append(corners)
            detection_debug.append(f"image {index + 1}: found {found_cols}x{found_rows}")
        else:
            detection_debug.append(f"image {index + 1}: not found")

    total = len(images)
    if len(obj_points) < 2:
        return {
            'success': False,
            'message': (
                f'Only {len(obj_points)}/{total} images had detectable '
                f'chessboards (need >= 2). Check board_size and image quality.'
            ),
            'camera_matrix': None,
            'dist_coeffs': None,
            'rms_error': None,
            'rvecs': None,
            'tvecs': None,
            'obj_points': obj_points,
            'img_points': img_points,
            'used_images': len(obj_points),
            'total_images': total,
            'image_size': img_shape,
            'board_cols': cols,
            'board_rows': rows,
            'detection_debug': detection_debug,
        }

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_shape, None, None
    )

    return {
        'success': True,
        'message': (
            f'Calibration successful. Used {len(obj_points)}/{total} images, '
            f'RMS reprojection error = {rms:.4f} pixels.'
        ),
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs,
        'rms_error': rms,
        'rvecs': rvecs,
        'tvecs': tvecs,
        'obj_points': obj_points,
        'img_points': img_points,
        'used_images': len(obj_points),
        'total_images': total,
        'image_size': img_shape,
        'board_cols': cols,
        'board_rows': rows,
        'detection_debug': detection_debug,
    }


def undistort_image(img, camera_matrix, dist_coeffs):
    """
    Remove lens distortion from an image.

    Args:
        img: np.ndarray (H, W, 3) RGB uint8.
        camera_matrix: 3x3 intrinsic matrix.
        dist_coeffs: distortion coefficients [k1, k2, p1, p2, k3].

    Returns:
        Undistorted image, same shape, RGB uint8.
    """
    # OpenCV expects BGR
    if img.ndim == 3 and img.shape[2] == 3:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        bgr = img.copy()

    # Get optimal new camera matrix for undistortion
    # alpha=0: crop to valid region (no black borders)
    # alpha=1: keep all source pixels (black borders where mapping goes OOB)
    h, w = bgr.shape[:2]
    new_cam_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 0, (w, h)
    )

    undistorted = cv2.undistort(bgr, camera_matrix, dist_coeffs, None, new_cam_matrix)

    # Crop to valid region if roi is non-empty
    if roi[2] > 0 and roi[3] > 0:
        x, y, rw, rh = roi
        undistorted = undistorted[y:y+rh, x:x+rw]

    if undistorted.ndim == 3 and undistorted.shape[2] == 3:
        return cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB)
    return undistorted


def analyze(images, output_dir=None, **params):
    """
    Unified interface for chessboard camera calibration.

    Args:
        images: list of np.ndarray, each (H, W, 3) RGB uint8.
        output_dir: str or None, directory for diagnostic plots.
        **params:
            board_size: tuple (inner_cols, inner_rows), default (9, 6).
            square_size_mm: float, default 30.0.

    Returns:
        {'success', 'message', 'metrics', 'plots'}
    """
    board_size = params.pop('board_size', (9, 6))
    square_size_mm = params.pop('square_size_mm', 30.0)

    result = calibrate_camera(images, board_size=board_size,
                              square_size_mm=square_size_mm)

    if not result['success']:
        return {
            'success': False,
            'message': result['message'],
            'metrics': {
                'used_images': result['used_images'],
                'total_images': result['total_images'],
            },
            'plots': {},
        }

    # Extract metrics from camera matrix and distortion coefficients
    cm = result['camera_matrix']
    dc = result['dist_coeffs'].flatten()

    metrics = {
        'fx': float(cm[0, 0]),
        'fy': float(cm[1, 1]),
        'cx': float(cm[0, 2]),
        'cy': float(cm[1, 2]),
        'k1': float(dc[0]) if len(dc) > 0 else 0.0,
        'k2': float(dc[1]) if len(dc) > 1 else 0.0,
        'p1': float(dc[2]) if len(dc) > 2 else 0.0,
        'p2': float(dc[3]) if len(dc) > 3 else 0.0,
        'k3': float(dc[4]) if len(dc) > 4 else 0.0,
        'rms_error': float(result['rms_error']),
        'used_images': result['used_images'],
        'total_images': result['total_images'],
        'image_width': result['image_size'][0] if result['image_size'] else 0,
        'image_height': result['image_size'][1] if result['image_size'] else 0,
        'board_cols': board_size[0],
        'board_rows': board_size[1],
        'square_size_mm': square_size_mm,
    }

    plots = {}
    if output_dir and result['success']:
        from .visualize import visualize_chessboard
        plots = visualize_chessboard(result, output_dir, images=images)

    return {
        'success': True,
        'message': result['message'],
        'metrics': metrics,
        'plots': plots,
    }

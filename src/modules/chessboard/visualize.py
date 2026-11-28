"""
Chessboard calibration diagnostic visualizations.

All plot text is in English. Uses Agg backend for headless operation.
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_corner_detection(images, img_points, board_size, save_path):
    """
    Montage showing detected chessboard corners drawn on each image.

    Shows up to 6 images in a 2x3 grid layout.

    Args:
        images: list of original RGB images (only those with detected corners).
        img_points: list of detected corner arrays (from calibrate_camera result).
        board_size: tuple (cols, rows).
        save_path: output file path.

    Returns:
        save_path
    """
    n_show = min(len(images), 6)
    cols, rows = 2, 3

    fig, axes = plt.subplots(rows, cols, figsize=(14, 10))
    fig.suptitle(f'Chessboard Corner Detection ({board_size[0]}x{board_size[1]} inner corners)',
                 fontsize=14, fontweight='bold')

    for idx in range(rows * cols):
        ax = axes.flat[idx]
        if idx < n_show and idx < len(images):
            img = images[idx].copy()
            # Draw corners on image (RGB)
            corners = img_points[idx]
            # Convert RGB to BGR for OpenCV drawing
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.drawChessboardCorners(img_bgr, board_size, corners, True)
            img_with_corners = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Downscale if too large for display
            h, w = img_with_corners.shape[:2]
            max_dim = 800
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                img_with_corners = cv2.resize(img_with_corners, (new_w, new_h),
                                              interpolation=cv2.INTER_AREA)

            ax.imshow(img_with_corners)
            n_corners = len(corners)
            ax.set_title(f'Image {idx+1}: {n_corners} corners', fontsize=10)
        else:
            ax.axis('off')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path


def save_reprojection_errors(result, save_path):
    """
    Bar chart of per-image reprojection errors.

    Args:
        result: dict from calibrate_camera().
        save_path: output file path.

    Returns:
        save_path
    """
    img_points = result['img_points']
    obj_points = result['obj_points']
    camera_matrix = result['camera_matrix']
    dist_coeffs = result['dist_coeffs']
    rvecs = result['rvecs']
    tvecs = result['tvecs']
    rms = result['rms_error']

    errors = []
    for i in range(len(obj_points)):
        projected, _ = cv2.projectPoints(
            obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        err = cv2.norm(img_points[i], projected, cv2.NORM_L2) / len(projected)
        errors.append(err)

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ['#4C72B0' if e <= rms else '#DD8452' for e in errors]
    bars = ax.bar(range(len(errors)), errors, color=colors, edgecolor='black', linewidth=0.5)

    # Add RMS line
    ax.axhline(y=rms, color='red', linestyle='--', linewidth=1.5, label=f'RMS = {rms:.4f} px')

    # Add value labels on bars
    for bar, err in zip(bars, errors):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{err:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Image Index', fontsize=12)
    ax.set_ylabel('Mean Reprojection Error (pixels)', fontsize=12)
    ax.set_title('Per-Image Reprojection Errors', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(errors)))
    ax.set_xticklabels([f'{i+1}' for i in range(len(errors))])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path


def save_undistort_comparison(img, camera_matrix, dist_coeffs, save_path):
    """
    Side-by-side comparison of original vs undistorted image.

    Args:
        img: np.ndarray (H, W, 3) RGB uint8.
        camera_matrix: 3x3 intrinsic matrix.
        dist_coeffs: distortion coefficients.
        save_path: output file path.

    Returns:
        save_path
    """
    from .chessboard_cal import undistort_image

    undistorted = undistort_image(img, camera_matrix, dist_coeffs)

    # Downscale if too large
    h, w = img.shape[:2]
    max_dim = 1200
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        undistorted = cv2.resize(undistorted, (new_w, new_h), interpolation=cv2.INTER_AREA)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.imshow(img)
    ax1.set_title('Original', fontsize=12, fontweight='bold')
    ax1.axis('off')

    ax2.imshow(undistorted)
    ax2.set_title('Undistorted', fontsize=12, fontweight='bold')
    ax2.axis('off')

    fig.suptitle('Distortion Correction Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return save_path


def save_calibration_summary(result, save_path):
    """
    Text panel showing all calibration parameters.

    Args:
        result: dict from calibrate_camera() or analyze().
        save_path: output file path.

    Returns:
        save_path
    """
    cm = result['camera_matrix']
    dc = result['dist_coeffs'].flatten()
    rms = result['rms_error']

    fx, fy = cm[0, 0], cm[1, 1]
    cx, cy = cm[0, 2], cm[1, 2]
    skew = cm[0, 1]

    k1 = float(dc[0]) if len(dc) > 0 else 0.0
    k2 = float(dc[1]) if len(dc) > 1 else 0.0
    p1 = float(dc[2]) if len(dc) > 2 else 0.0
    p2 = float(dc[3]) if len(dc) > 3 else 0.0
    k3 = float(dc[4]) if len(dc) > 4 else 0.0

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis('off')

    lines = [
        ('CAMERA CALIBRATION RESULTS', True),
        ('', False),
        ('--- Intrinsic Parameters ---', False),
        (f'  Focal Length:  fx = {fx:.2f} px,  fy = {fy:.2f} px', False),
        (f'  Principal Point:  cx = {cx:.2f} px,  cy = {cy:.2f} px', False),
        (f'  Skew:  {skew:.4f}', False),
        ('', False),
        ('--- Distortion Coefficients ---', False),
        (f'  Radial:    k1 = {k1:+.6f}', False),
        (f'             k2 = {k2:+.6f}', False),
        (f'             k3 = {k3:+.6f}', False),
        (f'  Tangential: p1 = {p1:+.6f}', False),
        (f'             p2 = {p2:+.6f}', False),
        ('', False),
        ('--- Quality ---', False),
        (f'  RMS Reprojection Error:  {rms:.4f} px', False),
        (f'  Images Used:  {result["used_images"]} / {result["total_images"]}', False),
    ]

    img_size = result.get('image_size')
    if img_size:
        lines.append((f'  Image Size:  {img_size[0]} x {img_size[1]} px', False))

    y = 0.95
    for text, is_title in lines:
        if is_title:
            ax.text(0.5, y, text, transform=ax.transAxes, fontsize=16,
                    fontweight='bold', ha='center', va='top',
                    fontfamily='monospace')
        elif text:
            ax.text(0.1, y, text, transform=ax.transAxes, fontsize=11,
                    ha='left', va='top', fontfamily='monospace')
        y -= 0.055

    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return save_path


def visualize_chessboard(result, output_dir, images=None):
    """
    Orchestrate all chessboard calibration visualizations.

    Args:
        result: dict from calibrate_camera().
        output_dir: directory to save plots.
        images: list of original images (for corner detection montage).

    Returns:
        dict mapping plot name to file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    plots = {}
    board_size = (result.get('board_cols', 9), result.get('board_rows', 6))

    # 1. Corner detection montage
    if images and result.get('img_points'):
        detected_images = []
        for img in images:
            if img is None or img.size == 0:
                continue
            detected_images.append(img)
            if len(detected_images) >= len(result['img_points']):
                break

        detected_points = result['img_points'][:len(detected_images)]

        if detected_images:
            path = os.path.join(output_dir, '01_corner_detection.png')
            save_corner_detection(detected_images, detected_points, board_size, path)
            plots['corner_detection'] = path

    if result.get('detection_debug'):
        path = os.path.join(output_dir, '00_detection_debug.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(result['detection_debug']))
        plots['detection_debug'] = path

    # 2. Reprojection error bar chart
    if result.get('rvecs') is not None:
        path = os.path.join(output_dir, '02_reprojection_errors.png')
        save_reprojection_errors(result, path)
        plots['reprojection_errors'] = path

    # 3. Undistort comparison (using first image)
    if images and result.get('camera_matrix') is not None:
        # Find the first valid image
        sample = None
        for img in images:
            if img is not None and img.size > 0:
                sample = img
                break
        if sample is not None:
            path = os.path.join(output_dir, '03_undistort_comparison.png')
            save_undistort_comparison(sample, result['camera_matrix'],
                                      result['dist_coeffs'], path)
            plots['undistort_comparison'] = path

    # 4. Calibration summary text panel
    if result.get('camera_matrix') is not None:
        path = os.path.join(output_dir, '04_calibration_summary.png')
        save_calibration_summary(result, path)
        plots['calibration_summary'] = path

    return plots

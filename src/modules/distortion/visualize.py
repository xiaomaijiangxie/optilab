"""
Visualization utilities for distortion measurement module.

Generates diagnostic images at every step of the pipeline:
  1. Preprocessing: grayscale → binarization → morphological cleanup
  2. Grid detection: detected line centers overlaid on processed image
  3. Optimization: corrected vs distorted grid comparison
  4. Full diagnostic panel
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .distortion_cal import _solve_cubic_real
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches


# ── Style constants ──
_FIG_DPI = 120
_BG_COLOR = 'white'
_FG_COLOR = '#333333'
_POINT_COLOR_DISTORTED = '#E74C3C'   # red for distorted points
_POINT_COLOR_CORRECTED = '#2ECC71'   # green for corrected points
_LINE_COLOR = '#3498DB'              # blue for fitted lines
_GRID_COLOR = '#555555'


def _setup_style():
    """Set matplotlib style for consistent output."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'figure.facecolor': _BG_COLOR,
        'axes.facecolor': '#FAFAFA',
        'axes.edgecolor': _FG_COLOR,
        'axes.labelcolor': _FG_COLOR,
        'text.color': _FG_COLOR,
        'xtick.color': _FG_COLOR,
        'ytick.color': _FG_COLOR,
    })


def save_image(img: np.ndarray, path: str):
    """Save image, creating directory if needed. Auto-handles BGR/RGB."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if img.dtype == bool:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 2:
        cv2.imwrite(path, img)
    else:
        # Assume RGB, convert to BGR for cv2
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"  -> {path}")


def step00_input_image(img: np.ndarray, output_dir: str) -> str:
    """Save a downscaled copy of the input image for reference."""
    h, w = img.shape[:2]
    max_dim = 800
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img_small = cv2.resize(img, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
    else:
        img_small = img.copy()
    path = os.path.join(output_dir, '00_input.png')
    save_image(img_small, path)
    return path


def step01_binarization(gray: np.ndarray, binary_raw: np.ndarray,
                         binary_cleaned: np.ndarray, output_dir: str) -> str:
    """
    Show: grayscale → raw binary → cleaned binary side by side.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(gray, cmap='gray')
    axes[0].set_title('1) 灰度图', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(binary_raw, cmap='gray')
    axes[1].set_title('2) 二值化 (阈值=0.5*(max+min))', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(binary_cleaned, cmap='gray')
    axes[2].set_title('3) 形态学清理 (膨胀→腐蚀→去小物体)', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    plt.tight_layout(pad=1.0)
    path = os.path.join(output_dir, '01_binarization.png')
    fig.savefig(path, dpi=_FIG_DPI, bbox_inches='tight', facecolor=_BG_COLOR)
    plt.close(fig)
    print(f"  -> {path}")
    return path


def step02_grid_detection(cleaned_binary: np.ndarray,
                          ver_x_raw, ver_y_raw,
                          hor_x_raw, hor_y_raw,
                          roi_offset: tuple,
                          output_dir: str) -> str:
    """
    Overlay detected grid intersection points on the cleaned binary image.

    Shows all detected grid line centers as colored dots.
    """
    _setup_style()
    # Create color overlay (binary as RGB)
    cmap = cleaned_binary.astype(np.float64)
    cmap = np.stack([cmap, cmap, cmap], axis=2)  # gray RGB
    cmap = (cmap * 0.7 + 0.15).clip(0, 1)  # dim gray background

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    h, w = cleaned_binary.shape
    ax.imshow(np.zeros((h, w, 3)), extent=[0, w, h, 0])  # empty base

    # Draw a dimmed version of the binary
    overlay = cleaned_binary.astype(float)
    overlay_rgb = np.stack([overlay * 0.3, overlay * 0.3, overlay * 0.3], axis=-1)
    ax.imshow(overlay_rgb, extent=[0, w, h, 0])

    # Plot vertical line intersections (points along horizontal gaps)
    if ver_x_raw is not None and len(ver_y_raw) > 0:
        for j in range(len(ver_y_raw)):
            y_pos = ver_y_raw[j] - roi_offset[0]  # scalar column position
            x_pts = ver_x_raw[:, j] - roi_offset[1]  # n_rows points
            y_pts = np.full_like(x_pts, y_pos)  # repeat scalar n_rows times
            ax.scatter(y_pts, x_pts, c=_POINT_COLOR_DISTORTED, s=15, marker='o',
                      alpha=0.7, zorder=10, label='列向采样点' if j == 0 else '')

    # Plot horizontal line intersections (points along vertical gaps)
    if hor_y_raw is not None and len(hor_x_raw) > 0:
        for i in range(len(hor_x_raw)):
            y_pts = hor_y_raw[i, :] - roi_offset[0]  # n_cols points (column positions)
            x_pos = hor_x_raw[i] - roi_offset[1]  # scalar row position
            x_pts = np.full_like(y_pts, x_pos)  # repeat scalar n_cols times
            ax.scatter(y_pts, x_pts, c=_POINT_COLOR_CORRECTED, s=15, marker='s',
                      alpha=0.7, zorder=10, label='行向采样点' if i == 0 else '')

    ax.set_title(f'网格检测: {len(ver_y_raw) if ver_y_raw is not None else 0} 条竖线 x '
                 f'{len(hor_x_raw) if hor_x_raw is not None else 0} 条横线',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis('off')

    plt.tight_layout(pad=0.5)
    path = os.path.join(output_dir, '02_grid_detection.png')
    fig.savefig(path, dpi=_FIG_DPI, bbox_inches='tight', facecolor=_BG_COLOR)
    plt.close(fig)
    print(f"  -> {path}")
    return path


def step03_correction_comparison(ver_x_c, ver_y_c, hor_x_c, hor_y_c,
                                 ver_x_w, hor_y_w,
                                 k1, xm, ym, output_dir: str) -> str:
    """
    Show before/after distortion correction.

    Left: raw centered points
    Right: corrected points (distortion reversed) with fitted straight lines.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # --- Left: Distorted (centered but un-weighted) ---
    ax = axes[0]
    if ver_x_c is not None:
        for j in range(ver_x_c.shape[1]):
            ax.scatter(ver_y_c[j] * np.ones(ver_x_c.shape[0]), ver_x_c[:, j],
                       c=_POINT_COLOR_DISTORTED, s=10, alpha=0.6, marker='o',
                       label='竖线 (distorted)' if j == 0 else '')
    if hor_y_c is not None:
        for i in range(hor_y_c.shape[0]):
            ax.scatter(hor_y_c[i, :], hor_x_c[i] * np.ones(hor_y_c.shape[1]),
                       c=_POINT_COLOR_CORRECTED, s=10, alpha=0.6, marker='s',
                       label='横线 (distorted)' if i == 0 else '')
    ax.set_title('校正前 (网格线弯曲)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Y (列方向)', fontsize=10)
    ax.set_ylabel('X (行方向)', fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)

    # --- Right: Corrected ---
    ax = axes[1]

    # Correct vertical line intersections (ver_x is x, ver_y is y=constant along each row)
    if ver_x_c is not None:
        for j in range(ver_x_c.shape[1]):
            xd = ver_x_c[:, j]
            yd = np.full_like(xd, ver_y_c[j])
            scale = 1 + 4 * k1 * (xd ** 2 + yd ** 2) / (xm ** 2 + ym ** 2)
            xu = scale * xd
            yu = scale * yd
            ax.scatter(yu, xu, c=_POINT_COLOR_DISTORTED, s=10, alpha=0.6,
                      marker='o', label='竖线 (corrected)' if j == 0 else '')

            # Fit and draw straight line
            if len(xu) >= 3:
                points = np.column_stack((yu, xu))
                center = points.mean(axis=0)
                _, _, vh = np.linalg.svd(points - center, full_matrices=False)
                direction = vh[0]
                positions = (points - center) @ direction
                line = center + np.outer([positions.min(), positions.max()], direction)
                ax.plot(line[:, 0], line[:, 1], c=_LINE_COLOR, alpha=0.4, linewidth=1)

    # Correct horizontal line intersections
    if hor_y_c is not None:
        for i in range(hor_y_c.shape[0]):
            yd = hor_y_c[i, :]
            xd = np.full_like(yd, hor_x_c[i])
            scale = 1 + 4 * k1 * (xd ** 2 + yd ** 2) / (xm ** 2 + ym ** 2)
            xu = scale * xd
            yu = scale * yd
            ax.scatter(yu, xu, c=_POINT_COLOR_CORRECTED, s=10, alpha=0.6,
                      marker='s', label='横线 (corrected)' if i == 0 else '')

            if len(xu) >= 3:
                points = np.column_stack((yu, xu))
                center = points.mean(axis=0)
                _, _, vh = np.linalg.svd(points - center, full_matrices=False)
                direction = vh[0]
                positions = (points - center) @ direction
                line = center + np.outer([positions.min(), positions.max()], direction)
                ax.plot(line[:, 0], line[:, 1], c=_LINE_COLOR, alpha=0.4, linewidth=1)

    ax.set_title(f'校正后 (k1={k1:.6f}, 线被拉直)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Y (列方向)', fontsize=10)
    ax.set_ylabel('X (行方向)', fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)

    plt.suptitle('畸变校正前后对比', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(pad=2.0)
    path = os.path.join(output_dir, '03_correction_comparison.png')
    fig.savefig(path, dpi=_FIG_DPI, bbox_inches='tight', facecolor=_BG_COLOR)
    plt.close(fig)
    print(f"  -> {path}")
    return path


def step04_diagnostic_panel(result: dict, output_dir: str) -> str:
    """
    Generate a comprehensive diagnostic panel showing:
    - Key metrics summary
    - Grid detection stats
    - Error curve info
    """
    _setup_style()
    inter = result.get('intermediate', {})
    metrics = result.get('metrics', {})

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)

    # ── Panel 1: Key metrics ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)

    k1 = metrics.get('k1', 0)
    tv = metrics.get('tv_distortion', 0)
    rms = metrics.get('reprojection_rms', 0)
    n_v = metrics.get('n_vertical_lines', 0)
    n_h = metrics.get('n_horizontal_lines', 0)

    lines = [
        '━━ 畸变测量结果 ━━',
        '',
        f'k1 (径向畸变系数)',
        f'    {k1:+.6f}',
        '',
        f'TV 畸变 (SMIA)',
        f'    {tv*100:+.3f}%',
        '',
        f'网格直线拟合RMS',
        f'    {rms:.3f} 像素',
        '',
        f'网格线: 竖 {n_v} / 横 {n_h}',
    ]
    for i, line in enumerate(lines):
        y = 9.5 - i * 0.5
        if line.startswith('━━'):
            ax1.text(5, y, line, ha='center', va='center', fontsize=13,
                    fontweight='bold', color=_FG_COLOR)
        elif line.startswith('k1') or line.startswith('TV') or line.startswith('网格直线'):
            ax1.text(1, y, line, ha='left', va='center', fontsize=11,
                    fontweight='semibold', color='#555555')
        elif line.startswith('    '):
            ax1.text(5, y, line.strip(), ha='center', va='center', fontsize=12,
                    fontweight='bold', color=_FG_COLOR)
        else:
            ax1.text(1, y, line, ha='left', va='center', fontsize=10, color='#777777')

    # ── Panel 2: Binarization overview ──
    ax2 = fig.add_subplot(gs[0, 1])
    binary_raw = inter.get('binary_raw')
    binary = inter.get('binary')
    gray_img = inter.get('gray')
    if gray_img is not None:
        # Show a small composite: gray + binary overlay
        h, w = gray_img.shape
        small_gray = cv2.resize(gray_img, (200, int(200 * h / w)))
        ax2.imshow(small_gray, cmap='gray')
    ax2.set_title('灰度图 (ROI)', fontsize=11, fontweight='bold')
    ax2.axis('off')

    # ── Panel 3: Binary after cleanup ──
    ax3 = fig.add_subplot(gs[0, 2])
    if binary is not None:
        h, w = binary.shape
        small_bin = cv2.resize(binary.astype(np.uint8) * 255, (200, int(200 * h / w)))
        ax3.imshow(small_bin, cmap='gray')
    ax3.set_title('形态学清理后', fontsize=11, fontweight='bold')
    ax3.axis('off')

    # ── Panel 4: Grid detection detail ──
    ax4 = fig.add_subplot(gs[1, 0])
    if binary is not None:
        h, w = binary.shape
        # Overlay grid points on binary
        ax4.imshow(binary, cmap='gray')
        ver_x_r = inter.get('ver_x_raw')
        ver_y_r = inter.get('ver_y_raw')
        hor_x_r = inter.get('hor_x_raw')
        hor_y_r = inter.get('hor_y_raw')
        roi_off = inter.get('roi_offset', (0, 0))

        if ver_x_r is not None and len(ver_y_r) > 0:
            for j in range(len(ver_y_r)):
                y_pos = ver_y_r[j] - roi_off[0]
                x_pts = ver_x_r[:, j] - roi_off[1]
                y_pts = np.full_like(x_pts, y_pos)
                ax4.scatter(y_pts, x_pts, c='red', s=8, marker='o', alpha=0.6)

        if hor_y_r is not None and len(hor_x_r) > 0:
            for i in range(len(hor_x_r)):
                y_pts = hor_y_r[i, :] - roi_off[0]
                x_pos = hor_x_r[i] - roi_off[1]
                x_pts = np.full_like(y_pts, x_pos)
                ax4.scatter(y_pts, x_pts, c='lime', s=8, marker='s', alpha=0.6)

    ax4.set_title('网格采样点检测', fontsize=11, fontweight='bold')
    ax4.axis('off')

    # ── Panel 5: observed radial distortion relative to ideal radius ──
    ax5 = fig.add_subplot(gs[1, 1])
    xm, ym = inter['xm'], inter['ym']
    max_r = np.hypot(xm / 2, ym / 2)
    r_vals = np.linspace(0, max_r, 200)
    # The fit maps observed radius r_d to r_u = r_d*(1+k1*(r_d/R)^2).
    # Plot (r_d-r_u)/r_u, with its limiting value zero at the center.
    scale = 1 + k1 * (r_vals / max_r)**2
    distortion_pct = (1 / scale - 1) * 100
    ax5.plot(r_vals, distortion_pct, c='#E74C3C', linewidth=2)
    ax5.axhline(y=0, c='gray', linestyle='--', alpha=0.5)
    ax5.set_xlabel('实测径向距离 (像素)', fontsize=9)
    ax5.set_ylabel('相对理想半径偏差 (%)', fontsize=9)
    ax5.set_title('径向畸变曲线', fontsize=11, fontweight='bold')
    ax5.grid(True, alpha=0.3)

    # ── Panel 6: actual inverse mapping of an ideal square ──
    ax6 = fig.add_subplot(gs[1, 2])
    edge = np.linspace(-1 / np.sqrt(2), 1 / np.sqrt(2), 100)
    side = 1 / np.sqrt(2)
    ideal_x = np.r_[edge, np.full_like(edge, side), edge[::-1], np.full_like(edge, -side)]
    ideal_y = np.r_[np.full_like(edge, -side), edge, np.full_like(edge, side), edge[::-1]]
    ideal_radius = np.hypot(ideal_x, ideal_y)
    observed_radius = np.array([_solve_cubic_real(k1, float(r)) for r in ideal_radius])
    ratio = observed_radius / ideal_radius
    ax6.plot(ideal_x, ideal_y, 'b--', linewidth=1.5, label='理想')
    ax6.plot(ideal_x * ratio, ideal_y * ratio, 'r-', linewidth=2, label='模型映射')
    ax6.set_aspect('equal', adjustable='datalim')
    ax6.axis('off')
    ax6.legend(fontsize=9)
    dist_type = {'barrel': '桶形畸变', 'pincushion': '枕形畸变',
                 'none': '无显著畸变'}.get(metrics.get('distortion_type'), '畸变')
    ax6.set_title(f'畸变示意 ({dist_type})', fontsize=11, fontweight='bold')

    plt.suptitle(f'畸变诊断面板 | k1={k1:+.6f} | TV={tv*100:+.3f}%',
                 fontsize=15, fontweight='bold', y=0.99)

    path = os.path.join(output_dir, '04_diagnostic_panel.png')
    fig.savefig(path, dpi=_FIG_DPI, bbox_inches='tight', facecolor=_BG_COLOR)
    plt.close(fig)
    print(f"  -> {path}")
    return path


def visualize_distortion(result: dict, output_dir: str) -> None:
    """
    Generate all diagnostic visualizations for a distortion measurement result.

    Args:
        result: Dict returned by measure_distortion().
        output_dir: Directory to save images to.
    """
    os.makedirs(output_dir, exist_ok=True)
    inter = result.get('intermediate', {})

    if not result.get('success', False):
        # Still output what we have
        binary = inter.get('binary')
        binary_raw = inter.get('binary_raw')
        gray = inter.get('gray')
        if gray is not None:
            save_image(gray, os.path.join(output_dir, 'debug_gray.png'))
        if binary_raw is not None:
            save_image((binary_raw * 255).astype(np.uint8),
                       os.path.join(output_dir, 'debug_binary_raw.png'))
        if binary is not None:
            save_image((binary * 255).astype(np.uint8),
                       os.path.join(output_dir, 'debug_binary_cleaned.png'))
        return

    print("\n[DISTORTION VISUALIZATION]")

    # Step 1: Binarization
    step01_binarization(
        inter.get('gray'),
        inter.get('binary_raw'),
        inter.get('binary'),
        output_dir
    )

    # Step 2: Grid detection
    step02_grid_detection(
        inter.get('binary'),
        inter.get('ver_x_raw'),
        inter.get('ver_y_raw'),
        inter.get('hor_x_raw'),
        inter.get('hor_y_raw'),
        inter.get('roi_offset', (0, 0)),
        output_dir
    )

    # Step 3: Correction comparison
    step03_correction_comparison(
        inter.get('ver_x_c'),
        inter.get('ver_y_c'),
        inter.get('hor_x_c'),
        inter.get('hor_y_c'),
        inter.get('ver_x'),
        inter.get('hor_y'),
        inter.get('k1', 0.0),
        inter.get('xm', 1),
        inter.get('ym', 1),
        output_dir
    )

    # Step 4: Diagnostic panel
    step04_diagnostic_panel(result, output_dir)

    print("  Done.")

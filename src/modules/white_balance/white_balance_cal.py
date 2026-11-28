"""
White balance analysis module.

Uses locate_colorchecker from color_detector.py to find the 6 gray
patches (#19-24), then computes RGB channel imbalance.

Algorithm:
  1. Extract mean sRGB per patch
  2. Gamma-decode sRGB -> linear RGB
  3. Compute WB gains: R_gain = G_lin / R_lin, B_gain = G_lin / B_lin
  4. wb_error_pct = max(|R_gain-1|, |B_gain-1|) * 100
  5. dominant_channel = argmax(R_lin, G_lin, B_lin) -> raw channel bias
"""

import os
import numpy as np

from ...auto_roi.color_detector import get_gray_patch_coords
from ...auto_roi.color_detection_wb import locate_colorchecker_wb


def _srgb_to_linear(rgb_255):
    """Gamma-decode sRGB [0,255] to linear [0,1]."""
    rgb = np.asarray(rgb_255, dtype=np.float64) / 255.0
    mask = rgb <= 0.04045
    out = np.where(mask, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    return out


def white_balance_cal(image, rois, return_diagnostic=False):
    """Compute white balance metrics for given neutral regions."""
    n = len(rois)
    rgb_means = np.zeros((n, 3), dtype=np.float64)
    r_gains = np.zeros(n, dtype=np.float64)
    b_gains = np.zeros(n, dtype=np.float64)
    wb_errors = np.zeros(n, dtype=np.float64)
    dominant_channel = np.zeros(n, dtype=int)

    for i, (x1, y1, x2, y2) in enumerate(rois):
        region = image[y1:y2, x1:x2]
        if region.size == 0:
            r_gains[i] = 1.0
            b_gains[i] = 1.0
            continue

        r_srgb = np.mean(region[:, :, 0])
        g_srgb = np.mean(region[:, :, 1])
        b_srgb = np.mean(region[:, :, 2])
        rgb_means[i] = [r_srgb, g_srgb, b_srgb]

        r_lin, g_lin, b_lin = _srgb_to_linear([r_srgb, g_srgb, b_srgb])

        r_gains[i] = g_lin / r_lin if r_lin > 1e-10 else 1.0
        b_gains[i] = g_lin / b_lin if b_lin > 1e-10 else 1.0
        wb_errors[i] = max(abs(r_gains[i] - 1.0), abs(b_gains[i] - 1.0)) * 100.0
        dominant_channel[i] = int(np.argmax([r_lin, g_lin, b_lin]))

    xyz_white = _rgb_to_xyz(rgb_means[0])
    X, Y, Z = xyz_white
    total = X + Y + Z
    if total > 1e-10:
        wx_chr, wy_chr = X / total, Y / total
        d65_dist = np.sqrt((wx_chr - 0.3127) ** 2 + (wy_chr - 0.3290) ** 2)
        best_cct, best_dist = 4000.0, 999.0
        for T in range(1500, 15000, 10):
            if T <= 4000:
                xb = -0.2661239e9 / T**3 - 0.2343589e6 / T**2 + 0.8776956e3 / T + 0.179910
            else:
                xb = -3.0258469e9 / T**3 + 2.1070379e6 / T**2 + 0.2226347e3 / T + 0.240390
            if T <= 2222:
                yb = -1.1063814 * xb**3 - 1.34811020 * xb**2 + 2.18555832 * xb - 0.20219683
            elif T <= 4000:
                yb = -0.9549476 * xb**3 - 1.37418593 * xb**2 + 2.09137015 * xb - 0.16748867
            else:
                yb = 3.0817580 * xb**3 - 5.87338670 * xb**2 + 3.75112997 * xb - 0.37001483
            d = (wx_chr - xb) ** 2 + (wy_chr - yb) ** 2
            if d < best_dist:
                best_dist = d
                best_cct = float(T)
        color_temp_k = best_cct
        cct_reliable = bool(best_dist < 1e-4 and np.all(rgb_means[0] > 5)
                            and np.all(rgb_means[0] < 250))
    else:
        color_temp_k = 0.0
        d65_dist = 0.0
        cct_reliable = False

    result = {
        'wb_errors': wb_errors,
        'dominant_channel': dominant_channel,
        'color_temp_k': color_temp_k,
        'r_gains': r_gains,
        'b_gains': b_gains,
        'd65_distance': d65_dist,
        'cct_reliable': cct_reliable,
    }
    if return_diagnostic:
        result['diagnostic'] = {
            'rgb_means': rgb_means,
            'num_regions': n,
            'r_gains': r_gains,
            'b_gains': b_gains,
        }
    return result


_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])


def _rgb_to_xyz(rgb_255):
    rgb = np.asarray(rgb_255, dtype=np.float64) / 255.0
    mask = rgb <= 0.04045
    rgb_linear = np.where(mask, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    return rgb_linear @ _SRGB_TO_XYZ.T


def analyze(image, output_dir=None, **params):
    """White balance analysis unified module interface."""
    rois = params.get('rois', None)
    roi_shrink = float(params.get('roi_shrink', 0.90))
    detection_method = 'manual' if rois is not None else 'auto'

    if rois is None:
        det = locate_colorchecker_wb(image)
        if len(det.get('coords', [])) >= 24:
            rois = get_gray_patch_coords(det['coords'], shrink=roi_shrink)
            detection_method = f'colorchecker+gray-shrink({roi_shrink:.2f})'
        else:
            return {
                'success': False,
                'message': f'ColorChecker not found ({len(det.get("coords", []))} patches)',
                'metrics': {
                    'wb_errors': np.zeros(6),
                    'dominant_channel': np.zeros(6, dtype=int),
                    'color_temp_k': 0.0,
                },
                'plots': {},
            }

    result = white_balance_cal(image, rois, return_diagnostic=True)

    plots = {}
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        from .visualize import save_gray_patch_boxes, save_neutral_overlay, save_rgb_deviation, save_color_temp

        gray_boxes_path = os.path.join(output_dir, '00_gray_patch_boxes.png')
        save_gray_patch_boxes(image, rois, gray_boxes_path)
        plots['gray_patch_boxes'] = gray_boxes_path

        neutral_overlay_path = os.path.join(output_dir, '00_neutral_overlay.png')
        save_neutral_overlay(image, rois, result['wb_errors'], result['dominant_channel'], neutral_overlay_path)
        plots['neutral_overlay'] = neutral_overlay_path

        rgb_means = result.get('diagnostic', {}).get('rgb_means', np.zeros((len(rois), 3)))
        rgb_deviation_path = os.path.join(output_dir, '01_rgb_deviation.png')
        save_rgb_deviation(rgb_means, result['wb_errors'], result['dominant_channel'], rgb_deviation_path)
        plots['rgb_deviation'] = rgb_deviation_path

        color_temp_path = os.path.join(output_dir, '02_color_temp.png')
        save_color_temp(rgb_means, result['color_temp_k'], color_temp_path)
        plots['color_temp'] = color_temp_path

    return {
        'success': True,
        'message': f'Analyzed {len(rois)} neutral regions (detection: {detection_method})',
        'metrics': {
            'wb_errors': result['wb_errors'],
            'dominant_channel': result['dominant_channel'],
            'color_temp_k': result['color_temp_k'],
            'r_gains': result['r_gains'],
            'b_gains': result['b_gains'],
            'd65_distance': result['d65_distance'],
            'cct_reliable': result['cct_reliable'],
        },
        'plots': plots,
        'rois': rois,
        'patch_labels': ['#19', '#20', '#21', '#22', '#23', '#24'],
        'patch_names': ['W', 'N8', 'N6.5', 'N5', 'N3.5', 'Bk'],
        'diagnostic': result.get('diagnostic', {}),
    }

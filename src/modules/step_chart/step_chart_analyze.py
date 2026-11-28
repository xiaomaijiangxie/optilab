"""
Unified step chart / OECF analyze() interface for the Agent layer.

Auto-detects step chart strips and patches, runs OECF analysis,
aggregates results across both strips.
Conforms to: analyze(image, output_dir=None, **params) -> dict
"""

import os
import numpy as np

from ...auto_roi.stepchart_detector import locate_stepchart
from .step_chart import step_chart
from .visualize import (
    save_strips_overlay,
    save_step_response,
    save_oecf_curve,
    save_summary,
)


def analyze(image, output_dir=None, **params):
    """
    Unified step chart / OECF analysis interface.

    Auto-detects two gray-step strips, extracts patches, runs OECF
    analysis (mean gray, log response, gamma fit) per strip, and
    aggregates metrics.

    Args:
        image: np.ndarray (H, W) or (H, W, 3), uint8.
        output_dir: str or None, directory for diagnostic plots.
        **params:
            num_steps: int (default 11) — Number of patches per strip.
            smooth_kernel: int (default 31) — Smoothing kernel size.

    Returns:
        {success, message, metrics, plots}
    """
    num_steps = params.get('num_steps', 11)
    smooth_kernel = params.get('smooth_kernel', 31)
    manual_rois = params.get('rois', None)

    # --- Detect step chart ---
    if manual_rois and len(manual_rois) > 0:
        # Manual ROI: crop region and run detection inside it
        roi = [int(v) for v in manual_rois[0]]
        x1, y1, x2, y2 = roi
        cropped = image[y1:y2, x1:x2]
        detection = locate_stepchart(
            cropped, num_steps=num_steps, smooth_kernel=smooth_kernel
        )
    else:
        detection = locate_stepchart(
            image, num_steps=num_steps, smooth_kernel=smooth_kernel
        )

    # Extract strips (handle both detection return shapes)
    if 'strips' in detection:
        strips = detection['strips']
        top_strip = strips[0] if len(strips) > 0 else None
        bot_strip = strips[1] if len(strips) > 1 else None
    else:
        top_strip = detection.get('top_strip')
        bot_strip = detection.get('bot_strip')

    top_patches = top_strip.get('patches', []) if top_strip else []
    bot_patches = bot_strip.get('patches', []) if bot_strip else []

    if not top_patches and not bot_patches:
        return {
            'success': False,
            'message': (
                'No step chart strips detected. Ensure the image contains '
                'a gray-step wedge with clear patch boundaries.'
            ),
            'metrics': {
                'num_steps': 0.0,
                'gamma': 0.0,
                'gamma_r2': 0.0,
                'contrast_ratio': 0.0,
                'dynamic_range_db': 0.0,
            },
            'plots': {},
        }

    # The current detector models two monotonic horizontal wedges.  A ring
    # chart or an unrelated image must not be reported as eleven fake patches.
    def is_wedge(patches):
        if len(patches) < 5 or any(p.size == 0 for p in patches):
            return False
        values = np.asarray([float(np.mean(p)) for p in patches])
        changes = np.diff(values)
        consistent = max(np.sum(changes > 2), np.sum(changes < -2))
        return np.ptp(values) >= 30 and consistent >= .6 * len(changes)
    if not (is_wedge(top_patches) and is_wedge(bot_patches)):
        return {'success': False,
                'message': '未识别到两条连续灰阶条。环形 OECF 测试卡的自动选区暂不支持，请更换双灰阶条图片。',
                'metrics': {}, 'plots': {}}

    # --- Create output directory ---
    plots = {}
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # --- Save detection overlay ---
    if output_dir:
        overlay_path = os.path.join(output_dir, '00_strips_overlay.png')
        save_strips_overlay(image, detection, overlay_path)
        plots['strips_overlay'] = overlay_path

    # --- Run OECF analysis ---
    patches_per_strip = []
    if top_patches:
        patches_per_strip.append(top_patches)
    if bot_patches:
        patches_per_strip.append(bot_patches)

    result = step_chart(patches_per_strip, return_diagnostic=True)
    per_strip = result.get('per_strip', [])

    # --- Save analysis plots ---
    if output_dir and per_strip:
        step_path = os.path.join(output_dir, '01_step_response.png')
        save_step_response(result, step_path)
        plots['step_response'] = step_path

        oecf_path = os.path.join(output_dir, '02_oecf_curve.png')
        save_oecf_curve(result, oecf_path)
        plots['oecf_curve'] = oecf_path

        summary_path = os.path.join(output_dir, '03_summary.png')
        save_summary(result, summary_path)
        plots['summary'] = summary_path

    # --- Aggregate metrics across strips ---
    gamma_vals = []
    r2_vals = []
    contrast_vals = []
    step_counts = []

    for strip in per_strip:
        step_counts.append(strip.get('num_steps', 0))
        contrast_vals.append(strip.get('contrast_ratio', 0.0))

        oecf_fit = strip.get('oecf_fit')
        if oecf_fit and oecf_fit.get('gamma') is not None:
            gamma_vals.append(oecf_fit['gamma'])
            r2_vals.append(oecf_fit.get('r_squared', 0.0))

    mean_steps = float(np.mean(step_counts)) if step_counts else 0.0
    mean_gamma = float(np.mean(gamma_vals)) if gamma_vals else 0.0
    mean_r2 = float(np.mean(r2_vals)) if r2_vals else 0.0
    mean_contrast = float(np.mean(contrast_vals)) if contrast_vals else 0.0

    # Dynamic range: 20 * log10(contrast_ratio)
    if mean_contrast > 1.0:
        dynamic_range_db = float(20.0 * np.log10(mean_contrast))
    elif per_strip:
        all_levels = []
        for strip in per_strip:
            levels = strip.get('pixel_levels')
            if levels is not None and len(levels) > 0:
                all_levels.extend(levels)
        if all_levels:
            min_lvl = max(float(np.min(all_levels)), 1e-6)
            max_lvl = float(np.max(all_levels))
            if max_lvl > min_lvl:
                dynamic_range_db = float(20.0 * np.log10(max_lvl / min_lvl))
            else:
                dynamic_range_db = 0.0
        else:
            dynamic_range_db = 0.0
    else:
        dynamic_range_db = 0.0

    metrics = {
        'num_steps': round(mean_steps, 1),
        'gamma': round(mean_gamma, 3),
        'gamma_r2': round(mean_r2, 4),
        'contrast_ratio': round(mean_contrast, 3),
        'dynamic_range_db': round(dynamic_range_db, 1),
    }

    message = (
        f'Analyzed {len(per_strip)} strip(s), '
        f'{mean_steps:.0f} steps/strip, '
        f'gamma={mean_gamma:.2f} (R²={mean_r2:.3f}), '
        f'contrast={mean_contrast:.1f}:1, '
        f'DR={dynamic_range_db:.1f} dB'
    )

    return {
        'success': True,
        'message': message,
        'metrics': metrics,
        'plots': plots,
    }

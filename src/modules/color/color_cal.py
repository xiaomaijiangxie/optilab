"""
Unified ColorChecker analysis module.

Uses a dedicated saturation-guided detector (color_detection.py) for
accurate 24-patch color analysis.  White-balance continues to use the
original geometric-grid detector (color_detector.py).
"""

from __future__ import annotations

import os
import numpy as np

from ...auto_roi.color_detection import locate_colorchecker_color, refine_detection_for_color
from .color_check import PATCH_NAMES, color_check
from .visualize import (
    save_ab_scatter,
    save_colorcard_overlay,
    save_delta_bar,
    save_saturation_bar,
    save_summary,
    save_white_balance,
)


def _to_int_list(values):
    return [int(v) for v in values]


def analyze(image, output_dir=None, **params):
    """Color module unified interface.

    Uses locate_colorchecker_color (saturation-guided) then applies
    refine_detection_for_color (Lab-guided bbox search) for maximum
    accuracy.
    """
    detection = params.get('detection')
    manual_rois = params.get('rois', None)

    if detection is None:
        if manual_rois and len(manual_rois) > 0:
            # Manual ROI: crop to the specified region and detect within it
            roi = [int(v) for v in manual_rois[0]]
            x1, y1, x2, y2 = roi
            cropped = image[y1:y2, x1:x2]
            detection = locate_colorchecker_color(cropped)
            detection = refine_detection_for_color(cropped, detection)
            # Offset coords back to full image
            for coord in detection.get('coords', []):
                if coord is not None:
                    coord[0] += x1
                    coord[1] += y1
            bbox = detection.get('bbox', (0, 0, 0, 0))
            if bbox:
                detection['bbox'] = (bbox[0] + x1, bbox[1] + y1, bbox[2] + x1, bbox[3] + y1)
        else:
            detection = locate_colorchecker_color(image)
            detection = refine_detection_for_color(image, detection)

    patches = detection.get('patches', [])
    coords = detection.get('coords', [])
    bbox = detection.get('bbox', (0, 0, 0, 0))
    hue_match = int(detection.get('hue_match_count', 0))
    verified = bool(detection.get('verified', False))
    hue_diffs = detection.get('hue_diffs', None)

    plots = {}
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        overlay_path = os.path.join(output_dir, '00_colorcard_overlay.png')
        save_colorcard_overlay(image, coords, bbox, overlay_path, hue_diffs=hue_diffs)
        plots['colorcard_overlay'] = overlay_path

    if len(patches) != 24:
        return {
            'success': False,
            'message': f'ColorChecker detection incomplete ({len(patches)}/24 patches)',
            'metrics': {
                'patch_count': int(len(patches)),
                'hue_match': hue_match,
                'hue_verified': verified,
            },
            'plots': plots,
            'detection': {
                'bbox': _to_int_list(bbox) if bbox is not None else [0, 0, 0, 0],
                'hue_match_count': hue_match,
                'verified': verified,
                'color_refinement': detection.get('color_refinement', 'base'),
                'color_lab_score': detection.get('color_lab_score', None),
                'grid_params': detection.get('grid_params', None),
            },
            'diagnostic': {
                'hue_diffs': hue_diffs,
            },
        }

    result = color_check(patches, return_diagnostic=True)
    result['diagnostic']['hue_diffs'] = hue_diffs

    if output_dir is not None:
        ab_path = os.path.join(output_dir, '01_ab_scatter.png')
        save_ab_scatter(result['lab_measured'], save_path=ab_path)
        plots['ab_scatter'] = ab_path

        delta_path = os.path.join(output_dir, '02_delta_bar.png')
        save_delta_bar(result['delta_e'], result['delta_l'], result['delta_c'], delta_path)
        plots['delta_bar'] = delta_path

        sat_path = os.path.join(output_dir, '03_saturation_bar.png')
        save_saturation_bar(result['saturation'], sat_path)
        plots['saturation_bar'] = sat_path

        wb_path = os.path.join(output_dir, '04_white_balance.png')
        save_white_balance(result['mean_rgb'], result['white_balance_errors'], result['dominant_channel'], wb_path)
        plots['white_balance'] = wb_path

        summary_path = os.path.join(output_dir, '05_summary.png')
        save_summary(result, summary_path)
        plots['summary'] = summary_path

    metrics = {
        'delta_e_mean': result['delta_e_mean'],
        'delta_e_max': result['delta_e_max'],
        'delta_c_mean': result['delta_c_mean'],
        'delta_c_max': result['delta_c_max'],
        'delta_l_mean': result['delta_l_mean'],
        'delta_a_mean': result['delta_a_mean'],
        'delta_b_mean': result['delta_b_mean'],
        'saturation_mean': result['saturation_mean'],
        'clipped_patch_count': sum(float(np.mean(np.any(np.asarray(p) >= 254, axis=2))) > .05 for p in patches if p.ndim == 3),
        'delta_l': result['delta_l'],
        'delta_a': result['delta_a'],
        'delta_b': result['delta_b'],
        'delta_e': result['delta_e'],
        'delta_c': result['delta_c'],
        'saturation': result['saturation'],
        'lab_measured': result['lab_measured'],
        'mean_rgb': result['mean_rgb'],
        'white_balance_errors': result['white_balance_errors'],
        'dominant_channel': result['dominant_channel'],
    }

    return {
        'success': True,
        'message': (
            f'Analyzed 24 ColorChecker patches '
            f'(hue verify {hue_match}/24, refinement: {detection.get("color_refinement", "base")})'
        ),
        'metrics': metrics,
        'plots': plots,
        'patch_labels': [f'#{i+1}' for i in range(24)],
        'patch_names': PATCH_NAMES,
        'detection': {
            'bbox': _to_int_list(bbox) if bbox is not None else [0, 0, 0, 0],
            'hue_match_count': hue_match,
            'verified': verified,
            'color_refinement': detection.get('color_refinement', 'base'),
            'color_lab_score': detection.get('color_lab_score', None),
            'base_color_lab_score': detection.get('base_color_lab_score', None),
            'grid_params': detection.get('grid_params', None),
        },
        'diagnostic': result.get('diagnostic', {}),
        'coords': coords,
    }


def build_summary(image_path: str, analysis: dict) -> dict:
    detection = analysis.get('detection', {})
    metrics = analysis.get('metrics', {})
    diagnostic = analysis.get('diagnostic', {})
    ch_names = ['R', 'G', 'B']
    hue_diffs = diagnostic.get('hue_diffs', None)

    summary = {
        'image': image_path,
        'success': bool(analysis.get('success', False)),
        'message': analysis.get('message', ''),
        'plots': analysis.get('plots', {}),
        'bbox': detection.get('bbox', None),
        'grid_params': detection.get('grid_params', None),
        'hue_match': detection.get('hue_match_count', 0),
        'hue_verified': detection.get('verified', False),
        'color_refinement': detection.get('color_refinement', 'base'),
        'color_lab_score': detection.get('color_lab_score', None),
    }

    if not analysis.get('success', False):
        summary['patch_count'] = metrics.get('patch_count', 0)
        return summary

    summary.update({
        'delta_e_mean': metrics['delta_e_mean'],
        'delta_e_max': metrics['delta_e_max'],
        'delta_c_mean': metrics['delta_c_mean'],
        'delta_c_max': metrics['delta_c_max'],
        'saturation_mean': metrics['saturation_mean'],
        'white_balance_errors': metrics['white_balance_errors'],
        'white_balance_dominant': [ch_names[int(d)] for d in metrics['dominant_channel']],
        'per_patch': [
            {
                'patch': i + 1,
                'name': PATCH_NAMES[i],
                'delta_e': metrics['delta_e'][i],
                'delta_l': metrics['delta_l'][i],
                'delta_c': metrics['delta_c'][i],
                'saturation': metrics['saturation'][i] if i < 18 else None,
                'hue_diff': hue_diffs[i] if hue_diffs is not None else None,
            }
            for i in range(24)
        ],
    })
    return summary

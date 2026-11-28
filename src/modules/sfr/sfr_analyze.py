"""
Unified SFR/MTF analyze() interface for the Agent layer.

Auto-detects slanted-edge ROIs, runs sfr_cal on each, aggregates results.
Conforms to: analyze(image, output_dir=None, **params) -> dict
"""

import os
import numpy as np

from ...auto_roi.edge_detector import find_slanted_edges
from .sfr_cal import sfr_cal
from .visualize import (
    save_roi_overlay,
    save_roi_crop,
    save_edge_fit_plot,
    save_esf_plot,
    save_lsf_plot,
    save_mtf_plot,
    save_fir_correction_plot,
    save_full_diagnostic,
    save_summary_plot,
)


def analyze(image, output_dir=None, **params):
    """
    Unified SFR/MTF analysis interface.

    Auto-detects slanted edges, runs the SFR/MTF pipeline on each detected
    ROI, picks the best ROI (highest contrast * mtf50_lum) for primary
    metrics, and saves diagnostic plots if output_dir is given.

    Args:
        image: np.ndarray (H, W, 3) RGB uint8.
        output_dir: str or None, directory for diagnostic plots.
        **params:
            gamma: float (default 0.5)
            nbin: int (default 4)
            max_rois: int (default 6)
            min_contrast: float (default 0.15)
            esf_smoothing: int (default 0)
            lsf_clip: bool (default True)
            lsf_peak_center: bool (default True)
            mtf_monotonic: bool (default True)

    Returns:
        {success, message, metrics, plots, rois, per_roi}
    """
    # --- Extract params with defaults ---
    gamma = params.get('gamma', 0.5)
    nbin = params.get('nbin', 4)
    max_rois = params.get('max_rois', 6)
    min_contrast = params.get('min_contrast', 0.15)
    esf_smoothing = params.get('esf_smoothing', 0)
    lsf_clip = params.get('lsf_clip', True)
    lsf_peak_center = params.get('lsf_peak_center', True)
    mtf_monotonic = params.get('mtf_monotonic', True)

    # --- Step 1: Detect ROIs ---
    manual_rois = params.get('rois', None)
    if manual_rois and len(manual_rois) > 0:
        rois = [[int(v) for v in r] for r in manual_rois]
    else:
        rois = find_slanted_edges(
            image, max_rois=max_rois, min_contrast=min_contrast
        )

    if not rois:
        return {
            'success': False,
            'message': (
                'No slanted edges detected. Try lowering min_contrast '
                '(e.g., 0.05) or increasing max_rois.'
            ),
            'metrics': _empty_metrics(0, 0),
            'plots': {},
            'rois': [],
            'per_roi': [],
        }

    # --- Step 2: Create output directory ---
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # --- Step 3: Save ROI overlay ---
    plots = {}
    if output_dir:
        overlay_path = os.path.join(output_dir, '00_roi_overlay.png')
        save_roi_overlay(image, rois, overlay_path)
        plots['roi_overlay'] = overlay_path

    # --- Step 4: Per-ROI SFR analysis ---
    per_roi = []
    roi_scores = []

    for i, roi in enumerate(rois):
        x1, y1, x2, y2 = roi
        roi_img = image[y1:y2, x1:x2]

        if roi_img.size == 0:
            continue

        result = sfr_cal(
            roi_img,
            gamma=gamma,
            nbin=nbin,
            esf_smoothing=esf_smoothing,
            lsf_clip=lsf_clip,
            lsf_peak_center=lsf_peak_center,
            mtf_monotonic=mtf_monotonic,
            return_diagnostic=True,
        )
        # Score ROI by edge_contrast * mtf50_lum (channel index 3)
        mtf50_vals = result['mtf50']
        mtf50_lum = float(mtf50_vals[3]) if mtf50_vals.shape[0] >= 4 \
            else float(mtf50_vals[0])
        # The SFR routine warns below 20% contrast; do not call such a
        # measurement valid or let it contribute to the summary.
        if (not np.isfinite(result['edge_contrast']) or result['edge_contrast'] < 0.2
                or not np.isfinite(mtf50_lum) or mtf50_lum <= 0):
            continue
        per_roi.append({'roi': roi, 'roi_index': i + 1, **result})
        roi_scores.append(result['edge_contrast'] * mtf50_lum)

        # --- Save per-ROI plots ---
        if output_dir:
            save_roi_crop(image, roi, i, output_dir)

            diag = result.get('diagnostic', {})
            if diag:
                save_edge_fit_plot(diag, i, output_dir)

            ncol = result['mtf'].shape[1]
            nn = diag.get('nn', result['esf'].shape[0])

            save_esf_plot(result['esf'], nn, ncol, i, output_dir)

            lsf_raw = diag.get('lsf_raw', np.zeros((1, ncol)))
            lsf_win = diag.get('lsf_windowed', np.zeros((1, ncol)))
            win_mtf = diag.get('win_mtf', np.ones(1))
            save_lsf_plot(lsf_raw, lsf_win, win_mtf, nn, ncol, i, output_dir)

            save_mtf_plot(
                result['freq'], result['mtf'],
                result['mtf50'], result['mtf30'],
                ncol, i, output_dir,
            )

            save_full_diagnostic(result, i, output_dir)

            if i == 0 and 'dcorr' in diag:
                save_fir_correction_plot(
                    diag['dcorr'],
                    diag.get('freq_full', np.array([])),
                    output_dir,
                )
                plots['fir_correction'] = os.path.join(
                    output_dir, 'fir_correction.png'
                )

    valid_count = len(per_roi)

    # --- Step 5: Summary plot ---
    if output_dir and per_roi:
        save_summary_plot(per_roi, rois, output_dir)
        plots['summary'] = os.path.join(output_dir, '99_all_rois_summary.png')

    # --- Step 6: Pick best ROI ---
    if per_roi and roi_scores:
        best_idx = int(np.argmax(roi_scores))
        best = per_roi[best_idx]
        if output_dir:
            plots['best_mtf'] = os.path.join(
                output_dir, f"roi_{best['roi_index']:02d}_mtf.png"
            )
    else:
        best = None

    # --- Step 7: Build metrics ---
    if best:
        mtf50 = best['mtf50']
        mtf30 = best['mtf30']
        nch = mtf50.shape[0]

        mtf50_lum = float(mtf50[3]) if nch >= 4 else float(mtf50[0])
        mtf30_lum = float(mtf30[3]) if nch >= 4 else float(mtf30[0])

        mtf50_rgb = [float(mtf50[c]) for c in range(min(nch, 3))]
        mtf30_rgb = [float(mtf30[c]) for c in range(min(nch, 3))]
        while len(mtf50_rgb) < 3:
            mtf50_rgb.append(0.0)
        while len(mtf30_rgb) < 3:
            mtf30_rgb.append(0.0)

        sharpness_score = max(0.0, min(100.0, mtf50_lum * 250.0))

        metrics = {
            'rois_detected': len(rois),
            'rois_valid': valid_count,
            'mtf50_lum': round(mtf50_lum, 5),
            'mtf30_lum': round(mtf30_lum, 5),
            'mtf50_rgb': [round(v, 5) for v in mtf50_rgb],
            'mtf30_rgb': [round(v, 5) for v in mtf30_rgb],
            'edge_angle': float(round(best['edge_angle'], 2)),
            'edge_contrast': float(round(best['edge_contrast'], 4)),
            'sharpness_score': round(sharpness_score, 1),
        }
        message = (
            f'Analyzed {valid_count}/{len(rois)} ROIs. '
            f"Best ROI (#{best['roi_index']}): MTF50(Lum)="
            f'{mtf50_lum:.4f} cy/px, angle={best["edge_angle"]:.1f}°, '
            f'contrast={best["edge_contrast"]:.3f}'
        )
    else:
        metrics = _empty_metrics(len(rois), 0)
        message = f'Detected {len(rois)} ROIs but all SFR analysis failed.'

    return {
        'success': valid_count > 0,
        'message': message,
        'metrics': metrics,
        'plots': plots,
        'rois': rois,
        'per_roi': per_roi,
    }


def _empty_metrics(rois_detected, rois_valid):
    """Return a zeroed metrics dict for failure cases."""
    return {
        'rois_detected': rois_detected,
        'rois_valid': rois_valid,
        'mtf50_lum': 0.0,
        'mtf30_lum': 0.0,
        'mtf50_rgb': [0.0, 0.0, 0.0],
        'mtf30_rgb': [0.0, 0.0, 0.0],
        'edge_angle': 0.0,
        'edge_contrast': 0.0,
        'sharpness_score': 0.0,
    }

"""
Debug visualization for step chart analysis.

All matplotlib text in English.

Saved files:
  00_strips_overlay.png  — both strips with patch boundaries overlaid
  01_step_response.png   — log10(pixel/255) response curve per strip
  02_oecf_curve.png      — OECF fit (linearized log-log)
  03_summary.png         — metrics summary
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _iter_detection_strips(detection_result):
    """Support both new and legacy detection result shapes."""
    if 'strips' in detection_result:
        return detection_result['strips']
    return [
        detection_result['top_strip'],
        detection_result['bot_strip'],
    ]


def save_strips_overlay(image, detection_result, save_path):
    """
    Draw both strips + patch boundaries on the original image.

    Args:
        image: H x W x 3 RGB uint8 (original).
        detection_result: dict from `locate_stepchart`.
        save_path: output PNG path.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(image)
    colors = [(0, 255, 0), (0, 255, 255)]  # green, cyan
    for i, strip in enumerate(_iter_detection_strips(detection_result)):
        y1, y2 = strip['y_range']
        bx, by, bw, bh = 0, y1, image.shape[1], y2 - y1
        c = colors[i]
        # Patch boundaries
        for x in strip.get('boundaries', []):
            ax.plot([x, x], [y1, y2], color=(c[0] / 255, c[1] / 255, c[2] / 255),
                    linewidth=1.5, alpha=0.9)
        # Strip frame
        rect = plt.Rectangle((bx, by), bw, bh, linewidth=2.5,
                              edgecolor=(c[0] / 255, c[1] / 255, c[2] / 255),
                              facecolor='none', linestyle='--')
        ax.add_patch(rect)
        # Strip label
        ax.text(20, (y1 + y2) // 2, f"Strip {i+1}",
                color=(c[0] / 255, c[1] / 255, c[2] / 255), fontsize=11,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))
    ax.set_title('Step Chart Detection — 2 strips × 11 patches', fontsize=13)
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_step_response(analysis_result, save_path):
    """
    Plot log10(pixel/255) for each strip (sorted ascending — matches
    MATLAB's `LOG1 = sort(LOG)`).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for i, strip in enumerate(analysis_result['per_strip']):
        ax = axes[i]
        log_sorted = np.sort(strip['log_values'])
        x = np.arange(1, len(log_sorted) + 1)
        ax.plot(x, log_sorted, 's-', markersize=7, linewidth=1.2,
                color='#2c3e50')
        ax.set_xlabel('Sorted patch index', fontsize=11)
        ax.set_ylabel('log10(pixel / 255)', fontsize=11)
        ax.set_title(f"Strip {i+1} ({strip['label']}) — "
                     f"steps={strip['num_steps']}, "
                     f"contrast={strip['contrast_ratio']:.2f}",
                     fontsize=12)
        ax.grid(True, alpha=0.3)
        # Annotate detected steps
        for j, is_step in enumerate(strip['detected_step_mask']):
            if is_step:
                ax.axvline(j + 1, color='#e74c3c', alpha=0.15, linewidth=0.5)
    plt.suptitle('Step Response (sorted log10 values)', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_oecf_curve(analysis_result, save_path):
    """
    OECF fit: pixel level vs synthetic exposure, with log-log
    linearization plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for i, strip in enumerate(analysis_result['per_strip']):
        ax = axes[i]
        exposure = (strip['oecf_fit']['exposure_levels'] if strip['oecf_fit'] is not None
                    else np.arange(len(strip['pixel_levels']), dtype=np.float64))
        ax.plot(exposure, strip['pixel_levels'], 'o', markersize=8,
                color='#2c3e50', label='Measured')
        if strip['oecf_fit'] is not None:
            fit = strip['oecf_fit']
            ax.plot(fit['exposure_levels'], fit['fitted_pixel'], '-',
                    color='#e74c3c', linewidth=1.8,
                    label=f"Fit γ={fit['gamma']:.2f}  R²={fit['r_squared']:.3f}")
        ax.set_xlabel('Exposure (step index)', fontsize=11)
        ax.set_ylabel('Pixel level (0-1)', fontsize=11)
        ax.set_title(f"Strip {i+1} ({strip['label']}) OECF", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
    plt.suptitle('OECF (Opto-Electronic Conversion Function)', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_summary(analysis_result, save_path):
    """Summary panel: metrics for both strips."""
    s = analysis_result['summary']
    top = analysis_result['top_strip']
    bot = analysis_result['bot_strip']

    info = (
        f"STEP CHART / OECF REPORT\n"
        f"{'=' * 50}\n\n"
        f"Detectable steps (top):    {s['num_steps_top']:3d}\n"
        f"Detectable steps (bot):    {s['num_steps_bot']:3d}\n"
        f"Detectable steps (mean):   {s['num_steps_mean']:3d}\n\n"
        f"Contrast ratio (top):      {s['contrast_top']:.3f}\n"
        f"Contrast ratio (bot):      {s['contrast_bot']:.3f}\n"
        f"Contrast ratio (mean):     {s['contrast_mean']:.3f}\n\n"
        f"OECF gamma (top):          "
        f"{s['oecf_gamma_top']:.2f}\n" if s['oecf_gamma_top'] else
        f"OECF gamma (top):          N/A\n"
    )
    info += (
        f"OECF R^2 (top):            "
        f"{s['oecf_r2_top']:.3f}\n" if s['oecf_r2_top'] else
        f"OECF R^2 (top):            N/A\n"
    )
    info += (
        f"OECF gamma (bot):          "
        f"{s['oecf_gamma_bot']:.2f}\n\n" if s['oecf_gamma_bot'] else
        f"OECF gamma (bot):          N/A\n\n"
    )

    info += (
        f"PER-PATCH MEAN GRAY (top strip, L→R):\n"
        f"  {top['mean_gray'].round(1).tolist()}\n\n"
        f"PER-PATCH MEAN GRAY (bot strip, L→R):\n"
        f"  {bot['mean_gray'].round(1).tolist()}\n"
    )

    fig, ax = plt.subplots(1, 1, figsize=(11, 8))
    ax.axis('off')
    ax.text(0.02, 0.98, info, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace')
    ax.set_title('Step Chart Analysis Summary', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

"""
Debug visualization for SFR/MTF pipeline.

Saves all intermediate step images to the chosen output directory for debugging:
- ROI overlay on original image
- Individual ROI crops
- Edge detection (centroid positions + linear fit)
- Edge Spread Function (ESF)
- Line Spread Function (LSF, raw and windowed)
- MTF curves with MTF50/MTF30 annotations
- Full multi-panel diagnostic per ROI
- Summary of all ROIs

All matplotlib text is in English.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Color scheme for channels
COLORS = {
    'R': '#e74c3c',
    'G': '#2ecc71',
    'B': '#3498db',
    'Lum': '#2c3e50',
}
CHANNEL_NAMES = ['R', 'G', 'B', 'Lum']


def _ensure_dir(path):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def save_roi_overlay(image, rois, save_path, candidates_info=None):
    """
    Draw colored ROI bounding boxes on the original image.

    Args:
        image: Original image (H, W, 3) RGB uint8.
        rois: List of (x1, y1, x2, y2) bounding boxes.
        save_path: Output file path.
        candidates_info: Optional list of dicts with 'angle', 'score' per ROI.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(image)
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12',
              '#9b59b6', '#1abc9c', '#e67e22', '#34495e']

    for i, (x1, y1, x2, y2) in enumerate(rois):
        color = colors[i % len(colors)]
        rect = plt.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        label = f"ROI #{i+1}"
        if candidates_info and i < len(candidates_info):
            info = candidates_info[i]
            if 'angle' in info:
                label += f" ({info['angle']:.1f} deg)"
        ax.text(
            x1, y1 - 5, label,
            color=color, fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)
        )

    ax.set_title(
        f"Auto-detected Slanted Edge ROIs ({len(rois)} found)",
        fontsize=14
    )
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_roi_crop(image, roi, roi_index, output_dir):
    """Save individual ROI crop as PNG."""
    x1, y1, x2, y2 = roi
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.imshow(crop)
    ax.set_title(f"ROI #{roi_index+1} Crop ({x2-x1}x{y2-y1})", fontsize=12)
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"roi_{roi_index+1:02d}_crop.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_edge_fit_plot(diagnostic, roi_index, output_dir):
    """
    Plot per-row centroid positions and linear fit for each channel.

    Args:
        diagnostic: Dict from sfr_cal(return_diagnostic=True).
        roi_index: ROI index (0-based).
        output_dir: Directory to save the plot.
    """
    loc = diagnostic['loc']
    slopes = diagnostic['fitme_slope']
    intercepts = diagnostic['fitme_intercept']
    nlin = diagnostic['nlin']
    ncol = loc.shape[0]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    rows = np.arange(nlin)

    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES[c] if c < 4 else f"Ch{c}"
        color = COLORS.get(name, '#888888')
        ax.scatter(
            rows, loc[c, :nlin],
            s=8, alpha=0.5, color=color, label=f'{name} centroids'
        )
        # Linear fit line
        fit_line = slopes[c] * rows + intercepts[c]
        ax.plot(rows, fit_line, color=color, linewidth=1.5, linestyle='--')

    ax.set_xlabel('Row index', fontsize=11)
    ax.set_ylabel('Edge position (pixel)', fontsize=11)
    ax.set_title(
        f"ROI #{roi_index+1} Edge Detection — "
        f"Angle: {diagnostic['slope_deg']:.2f} deg",
        fontsize=12
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"roi_{roi_index+1:02d}_edge_fit.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_esf_plot(esf, nn, ncol, roi_index, output_dir):
    """Plot Edge Spread Function for all channels."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    x = np.arange(esf.shape[0])

    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES[c] if c < 4 else f"Ch{c}"
        color = COLORS.get(name, '#888888')
        ax.plot(x, esf[:, c], color=color, linewidth=1.2, label=name)

    ax.set_xlabel('Oversampled position (1/4 pixel)', fontsize=11)
    ax.set_ylabel('Signal level', fontsize=11)
    ax.set_title(f"ROI #{roi_index+1} Edge Spread Function (ESF)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"roi_{roi_index+1:02d}_esf.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_lsf_plot(lsf_raw, lsf_windowed, win_mtf, nn, ncol, roi_index,
                  output_dir):
    """
    Plot LSF before and after windowing.

    Two subplots: raw LSF and windowed LSF with Hamming window overlay.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(win_mtf))

    # Raw LSF
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES[c] if c < 4 else f"Ch{c}"
        color = COLORS.get(name, '#888888')
        ax1.plot(x[:len(lsf_raw[:, c])], lsf_raw[:, c],
                 color=color, linewidth=1.0, label=name)
    ax1.set_title("LSF (raw, before windowing)", fontsize=12)
    ax1.set_xlabel('Position', fontsize=11)
    ax1.set_ylabel('Amplitude', fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Windowed LSF + Hamming window
    ax2_twin = ax2.twinx()
    ax2_twin.fill_between(
        x, win_mtf, alpha=0.15, color='gray', label='Hamming window'
    )
    ax2_twin.set_ylabel('Window amplitude', fontsize=10, color='gray')
    ax2_twin.tick_params(axis='y', labelcolor='gray')

    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES[c] if c < 4 else f"Ch{c}"
        color = COLORS.get(name, '#888888')
        ax2.plot(x[:len(lsf_windowed[:, c])], lsf_windowed[:, c],
                 color=color, linewidth=1.0, label=name)

    ax2.set_title("LSF (after Hamming windowing)", fontsize=12)
    ax2.set_xlabel('Position', fontsize=11)
    ax2.set_ylabel('Amplitude', fontsize=11)

    # Combine legends from both axes
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"roi_{roi_index+1:02d}_lsf.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_mtf_plot(freq, mtf, mtf50, mtf30, ncol, roi_index, output_dir):
    """
    Plot MTF curves with MTF50/MTF30 annotations.

    Includes horizontal reference lines at MTF=0.5 and MTF=0.3.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Reference lines
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.axhline(y=0.3, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.text(freq[-1] * 0.02, 0.51, 'MTF50', fontsize=8, color='gray')
    ax.text(freq[-1] * 0.02, 0.31, 'MTF30', fontsize=8, color='gray')

    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES[c] if c < 4 else f"Ch{c}"
        color = COLORS.get(name, '#888888')
        ax.plot(freq, mtf[:, c], color=color, linewidth=1.5, label=name)

        # MTF50 annotation
        if mtf50[c] > 0 and mtf50[c] <= freq[-1]:
            ax.axvline(x=mtf50[c], color=color, linestyle='--',
                       linewidth=0.7, alpha=0.5)
            ax.plot(mtf50[c], 0.5, 'o', color=color, markersize=5)
            ax.annotate(
                f"MTF50={mtf50[c]:.3f}",
                xy=(mtf50[c], 0.5),
                xytext=(mtf50[c] + freq[-1] * 0.02, 0.5 + 0.05 * (c + 1)),
                fontsize=8, color=color,
            )

    ax.set_xlabel('Frequency (cycles/pixel)', fontsize=11)
    ax.set_ylabel('MTF (SFR)', fontsize=11)
    ax.set_title(f"ROI #{roi_index+1} MTF Curve", fontsize=12)
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"roi_{roi_index+1:02d}_mtf.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_fir_correction_plot(dcorr, freq_full, output_dir):
    """Plot the FIR derivative correction factor."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.plot(dcorr, linewidth=1.5)
    ax.set_xlabel('Frequency bin', fontsize=11)
    ax.set_ylabel('Correction factor', fontsize=11)
    ax.set_title('FIR Derivative Filter Correction', fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "fir_correction.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_full_diagnostic(result, roi_index, output_dir):
    """
    Save a multi-panel diagnostic figure for one ROI.

    Panels: ROI crop info, edge fit, ESF, LSF, MTF, Hamming window.
    """
    diagnostic = result.get('diagnostic', {})
    if not diagnostic:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ncol = result['mtf'].shape[1]
    CHANNEL_NAMES_local = ['R', 'G', 'B', 'Lum']

    # Panel 1: Info text
    ax = axes[0, 0]
    info_text = (
        f"ROI #{roi_index+1}\n"
        f"Edge angle: {diagnostic.get('slope_deg', 0):.2f} deg\n"
        f"Edge contrast: {result['edge_contrast']:.3f}\n"
        f"Rotation: {'Yes' if diagnostic.get('rflag', 0) else 'No'}\n"
        f"ROI size: {diagnostic.get('nlin', '?')} x {diagnostic.get('npix', '?')}\n"
        f"FFT length: {diagnostic.get('nn', '?')}\n"
    )
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES_local[c] if c < 4 else f"Ch{c}"
        info_text += (
            f"MTF50[{name}]: {result['mtf50'][c]:.4f} cy/px\n"
            f"MTF30[{name}]: {result['mtf30'][c]:.4f} cy/px\n"
        )
    ax.text(0.05, 0.95, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace')
    ax.axis('off')
    ax.set_title('Summary', fontsize=12)

    # Panel 2: Edge fit
    ax = axes[0, 1]
    loc = diagnostic['loc']
    nlin = diagnostic['nlin']
    rows = np.arange(nlin)
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES_local[c]
        color = COLORS.get(name, '#888888')
        ax.scatter(rows, loc[c, :nlin], s=5, alpha=0.4, color=color)
        fit_line = diagnostic['fitme_slope'][c] * rows + diagnostic['fitme_intercept'][c]
        ax.plot(rows, fit_line, color=color, linewidth=1.5)
    ax.set_title('Edge Detection', fontsize=12)
    ax.set_xlabel('Row')
    ax.set_ylabel('Position')
    ax.grid(True, alpha=0.3)

    # Panel 3: ESF
    ax = axes[0, 2]
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES_local[c]
        color = COLORS.get(name, '#888888')
        ax.plot(result['esf'][:, c], color=color, linewidth=1.0, label=name)
    ax.set_title('Edge Spread Function', fontsize=12)
    ax.set_xlabel('Position')
    ax.set_ylabel('Level')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: LSF raw
    ax = axes[1, 0]
    lsf_raw = diagnostic['lsf_raw']
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES_local[c]
        color = COLORS.get(name, '#888888')
        ax.plot(lsf_raw[:, c], color=color, linewidth=0.8)
    ax.set_title('LSF (raw)', fontsize=12)
    ax.set_xlabel('Position')
    ax.set_ylabel('Amplitude')
    ax.grid(True, alpha=0.3)

    # Panel 5: LSF windowed
    ax = axes[1, 1]
    lsf_win = diagnostic['lsf_windowed']
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES_local[c]
        color = COLORS.get(name, '#888888')
        ax.plot(lsf_win[:, c], color=color, linewidth=0.8)
    ax.set_title('LSF (windowed)', fontsize=12)
    ax.set_xlabel('Position')
    ax.set_ylabel('Amplitude')
    ax.grid(True, alpha=0.3)

    # Panel 6: MTF
    ax = axes[1, 2]
    freq = result['freq']
    mtf = result['mtf']
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=0.6, alpha=0.5)
    ax.axhline(y=0.3, color='gray', linestyle=':', linewidth=0.6, alpha=0.5)
    for c in range(min(ncol, 4)):
        name = CHANNEL_NAMES_local[c]
        color = COLORS.get(name, '#888888')
        ax.plot(freq, mtf[:, c], color=color, linewidth=1.5, label=name)
    ax.set_title('MTF', fontsize=12)
    ax.set_xlabel('Frequency (cy/px)')
    ax.set_ylabel('MTF')
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"ROI #{roi_index+1} Full Diagnostic — "
        f"Angle: {diagnostic.get('slope_deg', 0):.2f} deg",
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"roi_{roi_index+1:02d}_full_diagnostic.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)


def save_summary_plot(results, rois, output_dir):
    """
    Plot all ROI MTF curves overlaid for comparison, plus a results table.
    """
    n_rois = len(results)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7),
                                    gridspec_kw={'width_ratios': [2, 1]})

    # Left: MTF curves
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12',
              '#9b59b6', '#1abc9c', '#e67e22', '#34495e']
    ax1.axhline(y=0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax1.axhline(y=0.3, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax1.text(0.01, 0.51, 'MTF50', fontsize=8, color='gray',
             transform=ax1.get_yaxis_transform())
    ax1.text(0.01, 0.31, 'MTF30', fontsize=8, color='gray',
             transform=ax1.get_yaxis_transform())

    for i, result in enumerate(results):
        roi_number = result.get('roi_index', i + 1)
        color = colors[(roi_number - 1) % len(colors)]
        # Plot luminance MTF (channel 3 if available, else channel 0)
        if result['mtf'].shape[1] >= 4:
            ch = 3  # Luminance
            ch_name = 'Lum'
        else:
            ch = 0
            ch_name = 'Ch0'
        ax1.plot(
            result['freq'], result['mtf'][:, ch],
            color=color, linewidth=1.5,
            label=f"ROI #{roi_number} ({ch_name}) MTF50={result['mtf50'][ch]:.3f}"
        )

    ax1.set_xlabel('Frequency (cycles/pixel)', fontsize=11)
    ax1.set_ylabel('MTF', fontsize=11)
    ax1.set_title('Valid ROIs MTF Comparison (Luminance)', fontsize=12)
    ax1.set_ylim(-0.05, 1.1)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right: Results table
    ax2.axis('off')
    table_data = []
    col_labels = ['ROI', 'Angle (deg)', 'Contrast',
                  'MTF50(R)', 'MTF50(G)', 'MTF50(B)', 'MTF50(Lum)']
    for i, result in enumerate(results):
        row = [
            f"#{result.get('roi_index', i + 1)}",
            f"{result['edge_angle']:.2f}",
            f"{result['edge_contrast']:.3f}",
        ]
        for c in range(min(result['mtf50'].shape[0], 4)):
            row.append(f"{result['mtf50'][c]:.4f}")
        # Pad if fewer than 4 channels
        while len(row) < len(col_labels):
            row.append('—')
        table_data.append(row)

    if table_data:
        table = ax2.table(
            cellText=table_data,
            colLabels=col_labels,
            loc='center',
            cellLoc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.4)
        # Header styling
        for j in range(len(col_labels)):
            table[0, j].set_facecolor('#3498db')
            table[0, j].set_text_props(color='white', fontweight='bold')

    ax2.set_title('Results Summary', fontsize=12)

    plt.suptitle('SFR/MTF Analysis Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "99_all_rois_summary.png"),
        dpi=150, bbox_inches='tight'
    )
    plt.close(fig)

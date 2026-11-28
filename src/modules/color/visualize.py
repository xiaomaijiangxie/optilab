"""
Debug visualization for 24-patch ColorChecker analysis.

Saves all intermediate step images to output directory for debugging:
1. Colorcard overlay with grid and patch numbers
2. a*-b* chromaticity scatter plot
3. Delta-E / Delta-C bar chart
4. Saturation bar chart (18 color patches)
5. White balance RGB component chart
6. Summary panel

All matplotlib text in English.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .color_check import LAB_REFERENCE, PATCH_NAMES


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# Color for each patch row in the ColorChecker
ROW_COLORS = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71']


def save_colorcard_overlay(image, coords, bbox, save_path, hue_diffs=None):
    """
    Draw color card bounding box and 4x6 grid with patch numbers.

    Args:
        image: Original image (H, W, 3) RGB.
        coords: List of 24 (x1, y1, x2, y2) patch coordinates.
        bbox: (x, y, w, h) bounding box of the card.
        save_path: Output file path.
        hue_diffs: Optional array of hue differences for coloring.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(image)

    # Card bounding box
    bx, by, bw, bh = bbox
    rect = Rectangle((bx, by), bw, bh, linewidth=2,
                      edgecolor='white', facecolor='none', linestyle='--')
    ax.add_patch(rect)

    # Patch grid
    for i, (x1, y1, x2, y2) in enumerate(coords):
        color = 'lime'
        if hue_diffs is not None and i < len(hue_diffs):
            if hue_diffs[i] > 45:
                color = 'red'
            elif hue_diffs[i] > 30:
                color = 'yellow'

        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                          linewidth=1, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 2, str(i + 1), fontsize=7, color=color,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.6))

    verified_text = "Hue verified" if hue_diffs is not None else ""
    ax.set_title(f"ColorChecker Card Detection — 24 patches {verified_text}",
                 fontsize=13)
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_ab_scatter(lab_measured, lab_ref=LAB_REFERENCE, save_path=None):
    """
    a*-b* chromaticity scatter plot with measured vs reference.

    Green circles = measured, cyan squares = reference,
    black lines connect corresponding patches.
    """
    fig, ax = plt.subplots(1, 1, figsize=(9, 9))

    # Reference markers
    ax.scatter(lab_ref[:, 1], lab_ref[:, 2], marker='s', s=80,
               c='cyan', edgecolors='black', linewidths=0.8,
               label='Reference', zorder=3)

    # Measured markers
    ax.scatter(lab_measured[:, 1], lab_measured[:, 2], marker='o', s=60,
               c='lime', edgecolors='black', linewidths=0.8,
               label='Measured', zorder=4)

    # Connect measured to reference
    for i in range(24):
        ax.plot([lab_measured[i, 1], lab_ref[i, 1]],
                [lab_measured[i, 2], lab_ref[i, 2]],
                'k-', linewidth=0.5, zorder=2)
        ax.text(lab_measured[i, 1] + 1.5, lab_measured[i, 2] + 1.5,
                str(i + 1), fontsize=6, alpha=0.7)

    ax.set_xlim(-100, 100)
    ax.set_ylim(-100, 100)
    ax.set_xlabel('a*', fontsize=11)
    ax.set_ylabel('b*', fontsize=11)
    ax.set_title('a*-b* Chromaticity Diagram', fontsize=13)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_delta_bar(delta_e, delta_l, delta_c, save_path):
    """Bar chart of delta-E, delta-L, delta-C for all 24 patches."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 5))
    x = np.arange(24)
    width = 0.25

    ax.bar(x - width, delta_e, width, label='dE', color='#e74c3c', alpha=0.8)
    ax.bar(x, delta_l, width, label='dL', color='#3498db', alpha=0.8)
    ax.bar(x + width, delta_c, width, label='dC', color='#2ecc71', alpha=0.8)

    ax.set_xlabel('Patch #', fontsize=11)
    ax.set_ylabel('Error', fontsize=11)
    ax.set_title('Color Error by Patch', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in range(24)], fontsize=8)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # Add mean line
    mean_de = np.mean(delta_e)
    ax.axhline(y=mean_de, color='#e74c3c', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(23.5, mean_de + 0.3, f'Mean dE={mean_de:.2f}', fontsize=8,
            ha='right', color='#e74c3c')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_saturation_bar(saturation, save_path):
    """Bar chart of saturation ratio for 18 color patches."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    x = np.arange(18)
    colors = ['#e74c3c' if s > 1.2 or s < 0.8 else '#2ecc71' for s in saturation[:18]]

    ax.bar(x, saturation[:18], color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1)
    ax.text(17.3, 1.02, '100%', fontsize=9, color='gray', ha='right')

    # Mean saturation
    mean_sat = np.mean(saturation[:18])
    ax.axhline(y=mean_sat, color='#3498db', linestyle=':', linewidth=1)
    ax.text(17.3, mean_sat + 0.02, f'Mean={mean_sat:.2f}', fontsize=9,
            ha='right', color='#3498db')

    ax.set_xlabel('Color Patch #', fontsize=11)
    ax.set_ylabel('Saturation Ratio', fontsize=11)
    ax.set_title('Saturation Ratio (Color Patches 1-18)', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in range(18)], fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_white_balance(mean_rgb, wb_errors, dominant_ch, save_path):
    """
    White balance visualization for 6 gray patches.

    Shows RGB component values and per-patch deviation.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

    gray_names = ['White', 'Neutral 8', 'Neutral 6.5',
                  'Neutral 5', 'Neutral 3.5', 'Black']
    x = np.arange(6)
    width = 0.25

    # Top: RGB values per gray patch
    for i in range(6):
        rgb = mean_rgb[18 + i]
        ax1.bar(i - width, rgb[0], width, color='#e74c3c', alpha=0.8)
        ax1.bar(i, rgb[1], width, color='#2ecc71', alpha=0.8)
        ax1.bar(i + width, rgb[2], width, color='#3498db', alpha=0.8)

    # Legend
    ax1.bar([], [], color='#e74c3c', label='R')
    ax1.bar([], [], color='#2ecc71', label='G')
    ax1.bar([], [], color='#3498db', label='B')
    ax1.legend(fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gray_names, fontsize=9)
    ax1.set_ylabel('Mean Value (0-255)', fontsize=11)
    ax1.set_title('White Balance: RGB Values (Patches 19-24)', fontsize=13)
    ax1.grid(True, alpha=0.3, axis='y')

    # Bottom: RGB error per gray patch
    ch_names = ['R', 'G', 'B']
    bar_colors = ['#e74c3c' if d == 0 else '#2ecc71' if d == 1 else '#3498db'
                  for d in dominant_ch]
    ax2.bar(x, wb_errors, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    for i in range(6):
        ax2.text(i, wb_errors[i] + 0.5,
                 f'{ch_names[dominant_ch[i]]} dominant',
                 ha='center', fontsize=8, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(gray_names, fontsize=9)
    ax2.set_ylabel('RGB Error (max-min)', fontsize=11)
    ax2.set_title('White Balance Error', fontsize=13)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_summary(result, save_path):
    """Summary panel: key metrics + grading table."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7),
                                    gridspec_kw={'width_ratios': [1.2, 1]})

    # Left: grading and key metrics
    ax1.axis('off')

    de_mean = result['delta_e_mean']
    de_max = result['delta_e_max']
    dc_mean = result['delta_c_mean']
    sat_mean = result['saturation_mean']

    # Grade delta_E
    if de_mean < 3:
        de_grade = "Excellent"
    elif de_mean < 5:
        de_grade = "Good"
    elif de_mean < 8:
        de_grade = "Fair"
    else:
        de_grade = "Poor"

    info = (
        f"COLOR ACCURACY REPORT\n"
        f"{'=' * 40}\n\n"
        f"Mean delta-E:  {de_mean:.2f}  ({de_grade})\n"
        f"Max  delta-E:  {de_max:.2f}\n"
        f"Mean delta-C:  {dc_mean:.2f}\n"
        f"Mean saturation: {sat_mean:.1%}\n\n"
        f"WHITE BALANCE (Gray Patches)\n"
        f"{'-' * 40}\n"
    )
    ch_names = ['R', 'G', 'B']
    for i in range(6):
        info += f"  Patch {19+i}: error={result['white_balance_errors'][i]:.1f}"
        info += f"  ({ch_names[result['dominant_channel'][i]]} dominant)\n"

    info += f"\nGRADING SCALE (delta-E)\n"
    info += f"  < 3: Excellent\n  < 5: Good\n  < 8: Fair\n  >= 8: Poor\n"

    ax1.text(0.05, 0.95, info, transform=ax1.transAxes,
             fontsize=11, verticalalignment='top', fontfamily='monospace')
    ax1.set_title('Summary', fontsize=13, fontweight='bold')

    # Right: per-patch delta-E table
    ax2.axis('off')
    table_data = []
    col_labels = ['#', 'Name', 'dE', 'dL', 'dC', 'Sat']
    for i in range(24):
        name = PATCH_NAMES[i][:12]
        table_data.append([
            str(i + 1), name,
            f"{result['delta_e'][i]:.2f}",
            f"{result['delta_l'][i]:.2f}",
            f"{result['delta_c'][i]:.2f}",
            f"{result['saturation'][i]:.2f}" if i < 18 else "—",
        ])

    table = ax2.table(
        cellText=table_data,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.25)
    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#3498db')
        table[0, j].set_text_props(color='white', fontweight='bold')
    # Highlight high dE patches
    for i in range(24):
        if result['delta_e'][i] > 8:
            for j in range(len(col_labels)):
                table[i + 1, j].set_facecolor('#ffebee')
    ax2.set_title('Per-Patch Results', fontsize=13, fontweight='bold')

    plt.suptitle('ColorChecker Analysis Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

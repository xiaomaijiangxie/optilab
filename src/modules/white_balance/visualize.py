"""
White balance visualization functions.
All plot text in English.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

_CHANNEL_COLORS = {0: '#E74C3C', 1: '#2ECC71', 2: '#3498DB'}
_CHANNEL_NAMES = {0: 'R', 1: 'G', 2: 'B'}
_PATCH_DISPLAY_NAMES = ['W', 'N8', 'N6.5', 'N5', 'N3.5', 'Bk']
_PATCH_LABELS = ['#19', '#20', '#21', '#22', '#23', '#24']


def save_neutral_overlay(image, rois, wb_errors, dominant_channel, save_path):
    """Image with colored ROI rectangles (R-dominant=red, G=green, B=blue)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image)
    ax.set_title('Neutral Region Detection')
    for i, ((x1, y1, x2, y2), err, dom) in enumerate(
        zip(rois, wb_errors, dominant_channel)):
        color = _CHANNEL_COLORS.get(int(dom), '#FFF')
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                     linewidth=2, edgecolor=color, facecolor='none'))
        ax.text(x1, y1 - 5, f'#{i+1} err={err:.1f}',
                color=color, fontsize=8, fontweight='bold', va='bottom')
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], color=_CHANNEL_COLORS[c], lw=2, label=f'{_CHANNEL_NAMES[c]} dominant')
        for c in range(3)], loc='lower right', fontsize=8)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def save_gray_patch_boxes(image, rois, save_path):
    """Debug overlay with the six neutral patch boxes and labels #19-24."""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image)
    ax.set_title('Gray Patch Boxes (#19-24)')

    debug_colors = ['#3498DB', '#2ECC71', '#9B59B6', '#F1C40F', '#1ABC9C', '#E74C3C']
    for i, (x1, y1, x2, y2) in enumerate(rois):
        color = debug_colors[i % len(debug_colors)]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                     linewidth=2.5, edgecolor=color, facecolor='none'))
        patch_label = _PATCH_LABELS[i] if i < len(_PATCH_LABELS) else f'#{19+i}'
        patch_name = _PATCH_DISPLAY_NAMES[i] if i < len(_PATCH_DISPLAY_NAMES) else str(i + 1)
        ax.text(x1 + 4, y1 + 18, f'{patch_label} {patch_name}',
                color=color, fontsize=9, fontweight='bold', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.65, pad=1.5))

    ax.axis('off')
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def save_rgb_deviation(rgb_means, wb_errors, dominant_channel, save_path):
    """Grouped bar chart: R/G/B per patch vs ideal gray."""
    n = rgb_means.shape[0]
    x = np.arange(n)
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    ideal = np.mean(rgb_means)
    ax.axhline(y=ideal, color='gray', linestyle='--', linewidth=1,
               label=f'Ideal gray ({ideal:.0f})')
    for ch in range(3):
        ax.bar(x + (ch - 1) * width, rgb_means[:, ch], width,
               color=_CHANNEL_COLORS[ch], label=_CHANNEL_NAMES[ch])
    ax.set_xlabel('Patch #')
    ax.set_ylabel('Mean Pixel Value')
    ax.set_title('RGB Channel Balance on Neutral Patches')
    ax.set_xticks(x)
    ax.set_xticklabels([f'#{19+i}' for i in range(n)])
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def save_color_temp(rgb_means, color_temp_k, save_path):
    """CIE 1931 chromaticity diagram with blackbody locus + measured points."""
    sRGB_to_XYZ = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    fig, ax = plt.subplots(figsize=(8, 8))
    cie_x = np.array([0.1756,0.1755,0.1754,0.1753,0.1751,0.1750,0.1748,0.1746,0.1744,0.1742,0.1741,0.1739,0.1740,0.1743,0.1748,0.1756,0.1770,0.1790,0.1820,0.1860,0.1915,0.1985,0.2070,0.2170,0.2290,0.2430,0.2590,0.2770,0.2980,0.3210,0.3470,0.3760,0.4080,0.4430,0.4810,0.5220,0.5650,0.6100,0.6550,0.7000,0.7350,0.7340,0.7330,0.7320,0.7310,0.7300,0.7280,0.7260,0.7220,0.7170,0.7100,0.7000,0.6850,0.6650,0.6400,0.6100,0.5750,0.5350,0.4900,0.4400,0.3850,0.3250,0.2600,0.2050,0.1600,0.1240,0.0957,0.0739,0.0577,0.0455,0.0362,0.0291,0.0236,0.0194,0.0162,0.0137,0.0118,0.0103,0.0091,0.0082,0.0075,0.0070,0.0066,0.0063,0.0061,0.0060,0.0059,0.0059,0.0059,0.0059,0.0060,0.0061,0.0062,0.0064,0.0067,0.0071,0.0076,0.0083,0.0092,0.0103,0.0117,0.0135,0.0157,0.0185,0.0222,0.0270,0.0335,0.0420,0.0530,0.0670,0.0850,0.1080,0.1380,0.1756])
    cie_y = np.array([0.0053,0.0054,0.0055,0.0056,0.0057,0.0058,0.0059,0.0060,0.0062,0.0064,0.0065,0.0067,0.0070,0.0073,0.0078,0.0084,0.0092,0.0102,0.0115,0.0130,0.0148,0.0170,0.0196,0.0227,0.0263,0.0305,0.0353,0.0409,0.0475,0.0550,0.0638,0.0740,0.0858,0.0995,0.1155,0.1340,0.1555,0.1800,0.2080,0.2400,0.2650,0.3000,0.3200,0.3500,0.3800,0.4000,0.4200,0.4400,0.4600,0.4800,0.5000,0.5200,0.5400,0.5600,0.5800,0.6000,0.6200,0.6400,0.6600,0.6800,0.7000,0.7200,0.7350,0.7380,0.7200,0.6900,0.6500,0.6050,0.5550,0.5000,0.4420,0.3810,0.3200,0.2620,0.2100,0.1644,0.1260,0.0944,0.0690,0.0495,0.0350,0.0244,0.0168,0.0114,0.0077,0.0052,0.0035,0.0023,0.0016,0.0011,0.0007,0.0005,0.0004,0.0002,0.0002,0.0001,0.00008,0.00005,0.00002,0.00001,0.00000,0.00000,0.00000,0.00000,0.00001,0.00004,0.0001,0.0003,0.0007,0.0014,0.0024,0.0036,0.0047,0.0053])
    ax.plot(cie_x, cie_y, 'k-', linewidth=1.0, alpha=0.6)
    ax.plot([cie_x[0], cie_x[-1]], [cie_y[0], cie_y[-1]], 'k-', linewidth=1.0, alpha=0.4)
    temps = np.array([1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,8000,10000,15000,25000])
    bb_x, bb_y = [], []
    for T in temps:
        if T <= 4000:
            xb = -0.2661239e9/T**3 - 0.2343589e6/T**2 + 0.8776956e3/T + 0.179910
        else:
            xb = -3.0258469e9/T**3 + 2.1070379e6/T**2 + 0.2226347e3/T + 0.240390
        if T <= 2222:
            yb = -1.1063814*xb**3 - 1.34811020*xb**2 + 2.18555832*xb - 0.20219683
        elif T <= 4000:
            yb = -0.9549476*xb**3 - 1.37418593*xb**2 + 2.09137015*xb - 0.16748867
        else:
            yb = 3.0817580*xb**3 - 5.87338670*xb**2 + 3.75112997*xb - 0.37001483
        bb_x.append(xb)
        bb_y.append(yb)
    ax.plot(bb_x, bb_y, 'orange', linewidth=1.5, alpha=0.8, label='Blackbody locus')
    ax.plot(0.3127, 0.3290, 'k+', markersize=10, label='D65 white point')
    for i in range(rgb_means.shape[0]):
        rgb = rgb_means[i].copy() / 255.0
        mask = rgb <= 0.04045
        rgb[mask] /= 12.92
        rgb[~mask] = np.power((rgb[~mask] + 0.055) / 1.055, 2.4)
        X, Y, Z = rgb @ sRGB_to_XYZ.T
        total = X + Y + Z
        if total > 1e-10:
            ax.plot(X / total, Y / total, 'o', markersize=8, label=f'#{19+i}')
            ax.annotate(f'{19+i}', (X / total, Y / total), textcoords='offset points', xytext=(5, 5), fontsize=8)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'CIE 1931 Chromaticity\nEstimated CCT: {color_temp_k:.0f} K')
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)

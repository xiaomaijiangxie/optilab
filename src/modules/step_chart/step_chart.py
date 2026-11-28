"""
Step chart / OECF analysis.

Equivalent to MATLAB's stepdart.m plus an OECF fit.
Computes per-patch mean gray level, log10 response, detectable
step count, contrast ratio, and fits an OECF curve.

Output dict:
  {
    'per_strip': [
        {  # strip 1
            'mean_gray': (N,) ndarray,
            'log_values': (N,) ndarray,  # log10(mean_gray/255)
            'num_steps': int,
            'contrast_ratio': float,
            'pixel_levels': (N,) ndarray,  # mean_gray/255
            'oecf_fit': {
                'gamma': float,           # fitted OECF gamma
                'mid': float,             # exposure mid-point
                'r_squared': float,       # fit quality
                'exposure_levels': (M,) ndarray,  # synthetic log exposure
                'fitted_pixel': (M,) ndarray,
            },
            'step_diffs': (N-1,) ndarray,  # raw mean_gray diffs
            'detected_step_mask': (N-1,) ndarray of bool,  # which
                                    # adjacent diffs are "real" steps
        },
        ...
    ],
    'top_strip': ..., 'bot_strip': ...,  # aliases
    'summary': { ...aggregate metrics... },
  }
"""
import numpy as np
import cv2


def _mean_gray(patch):
    """Mean gray value of a patch (RGB or gray uint8)."""
    if patch.ndim == 3:
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    else:
        gray = patch
    return float(gray.mean())


def _fit_oecf(pixel_levels):
    """
    Fit a simple OECF model: pixel = (E / (E + mid))^(1/gamma)
    where E is the relative exposure (the "step number" or "density
    level").  We solve for gamma and mid by least-squares on the
    log-log linearization.

    Inputs:
        pixel_levels: 1D array of values in [0, 1] (clipped if needed).

    Returns dict with gamma, mid, r_squared, exposure_levels, fitted_pixel.
    Returns None if fit fails.
    """
    pixel_levels = np.asarray(pixel_levels, dtype=np.float64)
    n = len(pixel_levels)
    if n < 3:
        return None

    # Clip tiny values to avoid log10(-inf)
    p = np.clip(pixel_levels, 1e-3, 1 - 1e-3)

    # We assume the input patches are indexed by exposure
    # (0, 1, 2, ..., n-1). Map them to a synthetic log exposure:
    exposure = np.arange(n, dtype=np.float64)
    # Some charts print the density wedge in the opposite direction.
    # Preserve patch order, but map the brightest end to higher exposure.
    if np.median(pixel_levels[:max(1, n // 3)]) > np.median(pixel_levels[-max(1, n // 3):]):
        exposure = exposure[::-1].copy()

    # Linearize: log(pixel) = (1/gamma) * log(E / (E + mid))
    # This is messy, so we use a direct parametric fit:
    #   model: p = (e / (e + mid)) ** (1/gamma)
    # log(p) = (1/gamma) * log(e / (e + mid))
    #         = (1/gamma) * (log(e) - log(e + mid))
    # We use scipy.optimize.least_squares (already in scipy, no extra deps).
    from scipy.optimize import least_squares

    def resid(params, exposure, p):
        gamma, mid = params
        if gamma <= 0.05 or mid <= 0:
            return np.full_like(p, 1e6)
        pred = (exposure / (exposure + mid)) ** (1.0 / gamma)
        return pred - p

    # Initial guess: gamma=1, mid = n/2
    x0 = [1.0, max(1.0, n / 2.0)]
    bounds = ([0.1, 0.1], [5.0, n * 5.0])
    try:
        result = least_squares(resid, x0, args=(exposure, p), bounds=bounds)
        gamma, mid = result.x
    except Exception:
        return None

    # Compute R^2
    pred = (exposure / (exposure + mid)) ** (1.0 / gamma)
    ss_res = float(((p - pred) ** 2).sum())
    ss_tot = float(((p - p.mean()) ** 2).sum())
    r_sq = 1.0 - ss_res / (ss_tot + 1e-12)

    return {
        'gamma': float(gamma),
        'mid': float(mid),
        'r_squared': float(r_sq),
        'exposure_levels': exposure,
        'fitted_pixel': pred,
    }


def _step_count(mean_gray, abs_thr=1.0, rel_thr=0.05):
    """
    Count detectable steps among adjacent patches.

    A "step" is an adjacent difference that exceeds BOTH:
      - abs_thr (raw gray-level), AND
      - rel_thr * mean of the two patches (relative).

    MATLAB's `stepdart.m` only checks abs (1.0), which over-counts
    on noisy images. Adding the relative threshold removes spurious
    detections near saturation.
    """
    diffs = np.diff(mean_gray)
    if len(diffs) == 0:
        return 0, diffs, np.zeros(0, dtype=bool)
    means = (mean_gray[:-1] + mean_gray[1:]) / 2.0
    mask = (np.abs(diffs) > abs_thr) & (np.abs(diffs) > rel_thr * (means + 1e-6))
    return int(mask.sum()), diffs, mask


def _analyze_one_strip(patches, label='top'):
    """
    Analyze a single strip's 11 patches.

    Args:
        patches: list of 11 image arrays (RGB or gray uint8).
        label: 'top' or 'bot' (just for diagnostics).

    Returns:
        dict with per-strip metrics.
    """
    n = len(patches)
    mean_gray = np.array([_mean_gray(p) for p in patches])
    pixel = mean_gray / 255.0
    log_vals = np.log10(np.clip(pixel, 1e-4, 1.0))

    num_steps, step_diffs, step_mask = _step_count(mean_gray)

    # Contrast ratio: (max - min) / 255
    contrast = float((mean_gray.max() - mean_gray.min()) / 255.0)

    # OECF fit (skip if pixels are flat)
    oecf = None
    if pixel.max() - pixel.min() > 0.05:
        oecf = _fit_oecf(pixel)

    return {
        'label': label,
        'mean_gray': mean_gray,
        'pixel_levels': pixel,
        'log_values': log_vals,
        'num_steps': num_steps,
        'contrast_ratio': contrast,
        'step_diffs': step_diffs,
        'detected_step_mask': step_mask,
        'oecf_fit': oecf,
    }


def step_chart(patches_per_strip, return_diagnostic=False):
    """
    Analyze a step chart with two strips of N patches each.

    Args:
        patches_per_strip: list of 2 lists, each list has N image
            patches (RGB or gray uint8).
        return_diagnostic: include extra fields for debugging.

    Returns:
        dict with per_strip (list of 2 dicts) and summary.
    """
    if len(patches_per_strip) != 2:
        raise ValueError(
            f"Expected 2 strips, got {len(patches_per_strip)}"
        )

    top = _analyze_one_strip(patches_per_strip[0], label='top')
    bot = _analyze_one_strip(patches_per_strip[1], label='bot')

    # Summary: average of the two strips' step count, contrast, etc.
    summary = {
        'num_steps_top': top['num_steps'],
        'num_steps_bot': bot['num_steps'],
        'num_steps_mean': (top['num_steps'] + bot['num_steps']) // 2,
        'contrast_top': top['contrast_ratio'],
        'contrast_bot': bot['contrast_ratio'],
        'contrast_mean': (top['contrast_ratio'] + bot['contrast_ratio']) / 2.0,
        'oecf_gamma_top': top['oecf_fit']['gamma'] if top['oecf_fit'] else None,
        'oecf_gamma_bot': bot['oecf_fit']['gamma'] if bot['oecf_fit'] else None,
        'oecf_r2_top': top['oecf_fit']['r_squared'] if top['oecf_fit'] else None,
        'oecf_r2_bot': bot['oecf_fit']['r_squared'] if bot['oecf_fit'] else None,
    }

    result = {
        'per_strip': [top, bot],
        'top_strip': top,
        'bot_strip': bot,
        'summary': summary,
    }
    return result

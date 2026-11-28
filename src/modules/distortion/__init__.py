"""Distortion measurement module (radial lens distortion via grid pattern).

Based on MATLAB's distortion.m (grid method).
Measures radial distortion coefficient k1 and SMIA TV distortion.

Module structure:
  distortion_cal.py — core algorithm (measurement + correction + analyze wrapper)
  visualize.py      — diagnostic visualization at every pipeline step
"""

from .distortion_cal import measure_distortion, analyze
from .distortion_correct import distortion_correct
from .visualize import visualize_distortion

__all__ = ["measure_distortion", "analyze", "visualize_distortion", "distortion_correct"]

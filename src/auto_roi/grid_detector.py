"""
Grid pattern detector for distortion measurement.

The distortion module currently uses a simple center-crop strategy
(central 80% of image) rather than explicit grid detection.
Grid detection is handled internally by distortion_cal.py:
  - Binarization + morphological cleanup
  - Column/row projection to find grid line gaps
  - Intersection point extraction

This file is reserved for future improvements such as:
  - Automatic grid region localization via FFT / autocorrelation
  - Grid orientation detection and rotation correction
  - Multi-grid detection for composite test charts
"""

# No public API yet — grid detection is embedded in distortion_cal.py

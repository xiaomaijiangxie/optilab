"""Chessboard camera calibration module (Zhang's method via OpenCV).

Detects chessboard corners in multiple images, estimates camera intrinsic
parameters (fx, fy, cx, cy) and distortion coefficients (k1, k2, k3, p1, p2).

Module structure:
  chessboard_cal.py  -- core algorithm (calibration + undistortion + analyze wrapper)
  visualize.py       -- diagnostic visualizations
"""

from .chessboard_cal import calibrate_camera, undistort_image, analyze
from .visualize import visualize_chessboard

__all__ = ["calibrate_camera", "undistort_image", "analyze", "visualize_chessboard"]

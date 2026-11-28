"""Synthetic image entry-point and invalid-model tests for grid distortion."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from src.modules.distortion import distortion_cal as dc


def make_grid(k, size=800, spacing=50):
    # For every observed pixel, sample an ideal grid at its corrected position.
    # The chosen model exactly matches the correction convention used in _e_cal.
    y, x = np.mgrid[:size, :size].astype(np.float32)
    dx, dy = x - size / 2, y - size / 2
    scale = 1 + 4 * k * (dx * dx + dy * dy) / (2 * size * size)
    x_ideal, y_ideal = dx * scale + size / 2, dy * scale + size / 2
    on_x = np.abs((x_ideal + spacing / 2) % spacing - spacing / 2) < 2
    on_y = np.abs((y_ideal + spacing / 2) % spacing - spacing / 2) < 2
    gray = np.where(on_x | on_y, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


class DistortionTests(unittest.TestCase):
    def test_image_entry_grids(self):
        # Rasterization and grid-cell center detection impose finite error.
        for k, tolerance in [(0, .003), (-.03, .01), (.03, .01),
                             (-.12, .012), (.12, .035)]:
            with self.subTest(k=k):
                result = dc.measure_distortion(make_grid(k))
                self.assertTrue(result['success'], result['message'])
                self.assertAlmostEqual(result['metrics']['k1'], k, delta=tolerance)
                self.assertGreater(result['metrics']['n_points'], 100)
                if k:
                    self.assertEqual(np.sign(result['metrics']['k1']), np.sign(k))
                    self.assertEqual(np.sign(result['metrics']['tv_distortion']), -np.sign(k))

    def test_rectangular_image_with_off_center_roi(self):
        height, width, k = 700, 1000, 0.08
        y, x = np.mgrid[:height, :width].astype(np.float32)
        dx, dy = x-width/2, y-height/2
        scale = 1 + 4*k*(dx*dx+dy*dy)/(width*width+height*height)
        xi, yi = dx*scale+width/2, dy*scale+height/2
        on_x = np.abs((xi+25)%50-25)<2
        on_y = np.abs((yi+25)%50-25)<2
        image=cv2.cvtColor(np.where(on_x|on_y,0,255).astype(np.uint8),cv2.COLOR_GRAY2RGB)
        result=dc.measure_distortion(image, roi=(80, 40, 780, 580))
        self.assertTrue(result['success'], result['message'])
        self.assertAlmostEqual(result['metrics']['k1'],k,delta=0.025)

    def test_root_continuous_from_zero_and_no_solution(self):
        root = dc._solve_cubic_real(-.1, 1.)
        self.assertLess(root, np.sqrt(1 / .3))
        self.assertAlmostEqual(-.1 * root**3 + root, 1.)
        self.assertIsNone(dc._solve_cubic_real(-.2, 1.))
        self.assertIsNone(dc._compute_tv_distortion(-.2))
        self.assertAlmostEqual(dc._compute_tv_distortion(0), 0)

    def test_missing_grid_is_not_zero_measurement(self):
        result = dc.measure_distortion(np.full((200, 200, 3), 255, np.uint8))
        self.assertFalse(result['success'])
        self.assertIsNone(result['metrics']['tv_distortion'])
        self.assertIsNone(result['metrics']['k1'])

    def test_invalid_fit_is_not_zero_measurement(self):
        with patch.object(dc, '_compute_tv_distortion', return_value=None):
            result = dc.measure_distortion(make_grid(0))
        self.assertFalse(result['success'])
        self.assertIsNone(result['metrics']['tv_distortion'])
        with self.assertRaises(ValueError):
            dc._e_cal(0, np.ones(4), np.ones(4), 800, 800)


if __name__ == '__main__':
    unittest.main()

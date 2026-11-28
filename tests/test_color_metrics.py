import unittest
from unittest.mock import patch
import numpy as np
from src.modules.color.color_check import LAB_REFERENCE, color_check, _rgb_to_lab


class ColorMetricTests(unittest.TestCase):
    def test_srgb_is_converted_to_d50_reference_white(self):
        np.testing.assert_allclose(_rgb_to_lab([255, 255, 255]), [100, 0, 0], atol=0.01)
        # X-Rite's rounded sRGB approximation to the first reference patch.
        np.testing.assert_allclose(_rgb_to_lab([115, 82, 68]), LAB_REFERENCE[0], atol=1.0)

    def test_chroma_difference_excludes_hue_rotation(self):
        measured = LAB_REFERENCE.copy()
        measured[0, 1:] *= -1  # Same chroma, opposite hue.
        patches = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(24)]
        with patch('src.modules.color.color_check._rgb_to_lab', side_effect=list(measured)):
            result = color_check(patches)
        self.assertAlmostEqual(result['delta_c'][0], 0.0)
        self.assertGreater(result['delta_e'][0], 30.0)


if __name__ == '__main__':
    unittest.main()

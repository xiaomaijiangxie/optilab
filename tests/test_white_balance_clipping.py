import unittest
import numpy as np
from src.modules.white_balance.white_balance_cal import white_balance_cal


class WhiteBalanceClippingTest(unittest.TestCase):
    def test_clipped_white_does_not_prove_color_temperature(self):
        image = np.full((40, 40, 3), 255, np.uint8)
        result = white_balance_cal(image, [[0, 0, 40, 40]])
        self.assertFalse(result['cct_reliable'])

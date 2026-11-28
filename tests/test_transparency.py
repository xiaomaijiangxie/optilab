import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.core.image_io import read_image


class TransparencyTest(unittest.TestCase):
    def test_transparent_is_rejected_and_opaque_is_preserved(self):
        pixels = np.full((4, 4, 4), 255, dtype=np.uint8)
        pixels[0, 0, 3] = 0
        with patch('src.core.image_io.os.path.isfile', return_value=True), \
             patch('src.core.image_io.np.fromfile', return_value=np.array([1], dtype=np.uint8)), \
             patch('src.core.image_io.cv2.imdecode', return_value=pixels):
            with self.assertRaisesRegex(ValueError, '透明'):
                read_image('test.png')
            pixels[0, 0, 3] = 255
            self.assertEqual(read_image('test.png').shape, (4, 4, 3))

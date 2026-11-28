import unittest
from unittest.mock import patch
import numpy as np
from src.agent import config, image_type
from src.agent.router import route

class ModelReliabilityTests(unittest.TestCase):
    def test_client_settings(self):
        with patch.object(config, 'OpenAI') as client:
            config._build_client('test', 'https://example.com')
        self.assertEqual(client.call_args.kwargs['max_retries'], 1)
        self.assertEqual(client.call_args.kwargs['timeout'], 20.0)
    def test_gray_false_color(self):
        image = np.tile(np.linspace(0,255,120,dtype=np.uint8), (60,1))
        with patch.object(image_type, 'ask_vlm', return_value='{"features":["colorchecker"],"confidence":0.95}'):
            result = image_type._vlm_detect(image)
        self.assertEqual(result['features'], [])
        self.assertEqual(route({'intents': []}, result)['tools'], [])
    def test_gray_chart(self):
        image = np.zeros((30,30,3), dtype=np.uint8)
        with patch.object(image_type, 'ask_vlm', return_value='{"features":["step_chart"],"confidence":0.9}'):
            result = image_type._vlm_detect(image)
        self.assertEqual(route({'intents': []}, result)['tools'], ['step_chart'])
    def test_low_confidence(self):
        image = np.zeros((30,30,3), dtype=np.uint8)
        with patch.object(image_type, 'ask_vlm', return_value='{"features":["step_chart"],"confidence":0.3}'):
            result = image_type._vlm_detect(image)
        self.assertEqual(route({'intents': []}, result)['tools'], [])
    def test_failure_fallback(self):
        with patch.object(image_type, 'is_vlm_available', return_value=True), patch.object(image_type, 'ask_vlm', side_effect=TimeoutError()):
            result = image_type.detect_image_type(np.zeros((10,10,3),dtype=np.uint8))
        self.assertEqual(result['features'], [])

if __name__ == '__main__': unittest.main()

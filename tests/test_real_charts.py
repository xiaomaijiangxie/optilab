import unittest
from unittest.mock import patch
from pathlib import Path
from src.core.image_io import read_image
from src.agent.image_type import detect_image_type

ASSETS=Path(__file__).resolve().parents[3]/'tests'/'assets'
@unittest.skipUnless(ASSETS.is_dir(), "workspace sample images are not included in this copy")
class RealChartTests(unittest.TestCase):
 def test_color_card_corrects_false_gray_prediction(self):
  image=read_image(str(ASSETS/'color_colorD65.bmp'))
  with patch('src.agent.image_type.is_vlm_available',return_value=True), patch('src.agent.image_type.ask_vlm',return_value='{"features":["step_chart"],"confidence":0.95}'):
   result=detect_image_type(image)
  self.assertEqual(result['features'],['colorchecker'])
 def test_grayscale_not_replaced_by_color(self):
  image=read_image(str(ASSETS/'step_stepchartT.bmp'))
  with patch('src.agent.image_type.is_vlm_available',return_value=True), patch('src.agent.image_type.ask_vlm',return_value='{"features":["step_chart"],"confidence":0.9}'):
   result=detect_image_type(image)
  self.assertEqual(result['features'],['step_chart'])
 def test_composite_sfr_card_does_not_auto_run_fake_color_or_gray(self):
  image=read_image(str(ASSETS/'mtf_iphone.jpg'))
  with patch('src.agent.image_type.is_vlm_available',return_value=True), patch('src.agent.image_type.ask_vlm',return_value='{"features":["step_chart","colorchecker","slanted_edge"],"confidence":0.95}'):
   result=detect_image_type(image)
  self.assertEqual(result['features'],['slanted_edge'])
 def test_grid_lines_do_not_trigger_sfr(self):
  image=read_image(str(ASSETS/'distortion_DIS180R1.jpg'))
  with patch('src.agent.image_type.is_vlm_available',return_value=True), patch('src.agent.image_type.ask_vlm',return_value='{"features":["grid_pattern","slanted_edge"],"confidence":0.95}'):
   result=detect_image_type(image)
  self.assertEqual(result['features'],['grid_pattern'])
 def test_color_fallback_when_vlm_unavailable(self):
  image=read_image(str(ASSETS/'wb_colorD65HW.jpg'))
  with patch('src.agent.image_type.is_vlm_available',return_value=False): result=detect_image_type(image)
  self.assertEqual(result['features'],['colorchecker'])
if __name__=='__main__': unittest.main()
